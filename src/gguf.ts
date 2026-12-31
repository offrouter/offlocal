// Reads the first part of a model file to learn how much memory a conversation takes.
//
// The weights are only half the story: the engine also sets aside memory for every token of the
// conversation, and on small models that is more than the model itself.
import { open } from 'node:fs/promises';

const HEAD = 4 * 1024 * 1024; // the settings come first, before the long word lists
const SIZES: Record<number, number> = { 0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8 };

type Value = number | boolean | string | (number | boolean)[] | undefined;

/** The settings at the start of a GGUF file. Stops quietly where the part we were given ends. */
export function readSettings(b: Buffer): Map<string, Value> {
  const out = new Map<string, Value>();
  if (b.length < 24 || b.toString('latin1', 0, 4) !== 'GGUF') return out;
  let at = 24;
  const need = (n: number) => {
    if (n < 0 || at + n > b.length) throw new RangeError('end');
    at += n;
    return at - n;
  };
  const u64 = () => Number(b.readBigUInt64LE(need(8)));
  const u32 = () => b.readUInt32LE(need(4));
  const str = () => {
    const n = u64();
    const i = need(n);
    return b.toString('utf8', i, i + n);
  };
  const value = (type: number): Value => {
    if (type === 8) return str();
    if (type === 9) {
      const of = u32();
      const n = u64();
      if (of === 8 || of === 9 || n > 1024) {
        if (of === 8) for (let i = 0; i < n; i++) str();
        else if (SIZES[of]) need(SIZES[of] * n);
        else throw new RangeError('unknown');
        return undefined;
      }
      return Array.from({ length: n }, () => value(of) as number | boolean);
    }
    const size = SIZES[type];
    if (!size) throw new RangeError('unknown');
    const i = need(size);
    if (type === 7) return b[i] !== 0;
    if (type === 6) return b.readFloatLE(i);
    if (type === 12) return b.readDoubleLE(i);
    if (type === 10) return Number(b.readBigUInt64LE(i));
    if (type === 11) return Number(b.readBigInt64LE(i));
    return type === 1 ? b.readInt8(i) : type === 3 ? b.readInt16LE(i) : type === 5 ? b.readInt32LE(i) : b.readUIntLE(i, size);
  };
  try {
    const count = Number(b.readBigUInt64LE(16));
    for (let i = 0; i < count; i++) {
      const key = str();
      out.set(key, value(u32()));
    }
  } catch (e) {
    if (!(e instanceof RangeError)) throw e;
  }
  return out;
}

export type Talk = { perToken: number; fixed: number };

/** Memory for the conversation: so much per token, plus a fixed part for layers that only look back a short way. Rounds up. */
export function talkMemory(s: Map<string, Value>): Talk | null {
  const arch = s.get('general.architecture');
  const get = (k: string) => s.get(`${arch}.${k}`);
  const num = (k: string) => (typeof get(k) === 'number' ? (get(k) as number) : undefined);
  const layers = num('block_count');
  const heads = get('attention.head_count');
  const each = (v: Value, i: number) => Number(Array.isArray(v) ? (v[i] ?? v[0]) : v);
  if (!layers || layers > 1024 || heads == null) return null;
  const headsKv = get('attention.head_count_kv') ?? heads;
  const window = num('attention.sliding_window');
  const pattern = get('attention.sliding_window_pattern');
  // Mixed models: most layers carry a small fixed memory, and only every few keep the whole conversation.
  const recurrent = get('attention.recurrent_layers');
  const interval = num('full_attention_interval');
  const extra = layers - (num('nextn_predict_layers') ?? 0);
  let perToken = 0;
  let fixed = 0;
  for (let i = 0; i < layers; i++) {
    if (Array.isArray(recurrent) ? recurrent[i] : interval && i < extra && (i + 1) % interval !== 0) continue;
    const width = (num('embedding_length') ?? 0) / (each(heads, i) || 1);
    const bytes = each(headsKv, i) * ((num('attention.key_length') ?? width) + (num('attention.value_length') ?? width)) * 2;
    const short = window && (Array.isArray(pattern) ? !!pattern[i % pattern.length] : typeof pattern === 'number' && pattern > 1 && (i + 1) % pattern !== 0);
    if (short) fixed += bytes * window!;
    else perToken += bytes;
  }
  return Number.isFinite(perToken + fixed) && perToken + fixed > 0 ? { perToken, fixed } : null;
}

export async function talkMemoryOf(path: string): Promise<Talk | null> {
  const f = await open(path, 'r').catch(() => null);
  if (!f) return null;
  try {
    const b = Buffer.alloc(HEAD);
    const { bytesRead } = await f.read(b, 0, HEAD, 0);
    return talkMemory(readSettings(b.subarray(0, bytesRead)));
  } catch {
    return null;
  } finally {
    await f.close();
  }
}
