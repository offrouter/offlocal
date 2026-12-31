// OffLocal against a fake Hugging Face and a fake engine: nothing here downloads a real model.
import { createHash } from 'node:crypto';
import { execFileSync } from 'node:child_process';
import { existsSync, mkdtempSync, rmSync } from 'node:fs';
import { mkdir, readFile, readdir, writeFile } from 'node:fs/promises';
import { createServer, request, type Server } from 'node:http';
import type { AddressInfo } from 'node:net';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { Client } from '@modelcontextprotocol/sdk/client/index.js';
import { InMemoryTransport } from '@modelcontextprotocol/sdk/inMemory.js';
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from 'vitest';
import { download, LocalStore, pickVariant, SUGGESTED, variants } from '../src/store.js';
import { contextFor, engine, ENGINE, LocalRuntime, memoryWith } from '../src/engine.js';
import { readSettings, talkMemory } from '../src/gguf.js';
import { createApi, listen } from '../src/serve.js';
import { createMcp } from '../src/tools.js';

const SHA = 'a'.repeat(40);
const FAKE = join(__dirname, 'fixtures', 'fake-llama.mjs');
const sha = (b: Buffer | string) => createHash('sha256').update(b).digest('hex');
const file = (path: string, body: Buffer) => ({ type: 'file', path, size: body.length, lfs: { oid: sha(body), size: body.length } });

const A = Buffer.from('model-a '.repeat(20_000));
const B1 = Buffer.from('part-one '.repeat(500));
const B2 = Buffer.from('part-two '.repeat(500));
const BROKEN = Buffer.from('BROKEN');
const repos: Record<string, Record<string, Buffer>> = {
  'maker/alpha-GGUF': { 'alpha-Q4_K_M.gguf': A, 'alpha-Q8_0.gguf': Buffer.concat([A, A]), 'mmproj-alpha-Q8_0.gguf': B1 },
  'maker/split-GGUF': { 'Q4/split-Q4_K_M-00001-of-00002.gguf': B1, 'Q4/split-Q4_K_M-00002-of-00002.gguf': B2 },
  'maker/broken-GGUF': { 'broken-Q4_0.gguf': BROKEN },
  'other/alpha-GGUF': { 'alpha-Q4_0.gguf': B1 },
};
let mode: 'ok' | 'cut' | 'tamper' | 'norange' = 'ok';
const hits: { url: string; range?: string }[] = [];
let hub: Server;
let hubUrl = '';
let home = '';
const urlOf = (s: Server) => `http://127.0.0.1:${(s.address() as AddressInfo).port}`;

beforeAll(async () => {
  hub = createServer((req, res) => {
    const url = decodeURIComponent(req.url!);
    hits.push({ url, range: req.headers.range });
    const send = (v: unknown, status = 200) => res.writeHead(status, { 'content-type': 'application/json' }).end(JSON.stringify(v));
    if (url.startsWith('/api/models?')) return send([{ id: 'maker/alpha-GGUF', downloads: 1200 }, { id: SUGGESTED[1].repo, downloads: 5 }, { id: '../evil', downloads: 9 }]);
    const m = /^\/(api\/models\/)?([^/]+\/[^/]+)(?:\/(tree|resolve)\/([^/?]+)\/?([^?]*))?/.exec(url);
    const repo = repos[m?.[2] ?? ''];
    if (!repo) return send({ error: 'no' }, 404);
    if (m![1] && !m![3]) return send({ sha: SHA, cardData: { license: 'apache-2.0' }, gguf: { context_length: 4096 } });
    if (m![1]) return send(Object.entries(repo).map(([p, b]) => file(p, b)));
    let body = repo[m![5]];
    if (mode === 'tamper') body = Buffer.from(body).fill('x');
    const from = mode === 'norange' ? 0 : Number(/bytes=(\d+)-/.exec(req.headers.range ?? '')?.[1] ?? 0);
    res.writeHead(from ? 206 : 200, { 'content-length': body.length - from });
    if (mode === 'cut') {
      res.write(body.subarray(from, from + Math.floor((body.length - from) / 2)));
      return void setTimeout(() => res.destroy(), 50);
    }
    res.end(body.subarray(from));
  });
  await listen(hub, 0);
  hubUrl = urlOf(hub);
});
afterAll(() => void hub.close());
beforeEach(() => {
  mode = 'ok';
  hits.length = 0;
  home = mkdtempSync(join(tmpdir(), 'offlocal-'));
});
afterEach(() => rmSync(home, { recursive: true, force: true }));

const store = (memory = 64e9) => new LocalStore({ home, hf: hubUrl, memory });
const runtime = (s: LocalStore, idleMs?: number) => new LocalRuntime(s, { engine: async () => FAKE, via: process.execPath, idleMs, startMs: 10_000 });
const ask = (r: LocalRuntime, model: string, q: string) => r.chat({ model, messages: [{ role: 'user', content: q }] }, (x) => x.json()).then((j: any) => j.choices[0].message.content as string);

describe('choosing a file', () => {
  const f = (path: string, size: number) => ({ path, size, sha256: '0'.repeat(64) });
  it('reads real file names, and leaves out helpers and incomplete splits', () => {
    const v = variants([f('gemma-4-26B_q4_0-it.gguf', 14e9), f('gemma-4-26B-it-mmproj.gguf', 1e9), f('MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf', 2e8), f('eagle3-gpt-oss-20b-Q8_0.gguf', 9e8), f('gpt-oss-20b-MXFP4.gguf', 12e9), f('x-UD-IQ2_XXS-00001-of-00002.gguf', 1e9), f('README.md', 1)]);
    expect(v.map((x) => x.quant).sort()).toEqual(['MXFP4', 'Q4_0']);
  });
  it('picks 4 bit when it fits, steps down when it does not, and never picks 1 or 2 bit by itself', () => {
    const v = variants([f('m-UD-Q4_K_M.gguf', 16.56e9), f('m-UD-Q3_K_XL.gguf', 13.15e9), f('m-Q8_0.gguf', 29e9), f('m-UD-IQ1_M.gguf', 6.7e9)]);
    expect(pickVariant(v, undefined, 40e9).quant).toBe('UD-Q4_K_M');
    expect(pickVariant(v, undefined, 18e9).quant).toBe('UD-Q3_K_XL');
    expect(pickVariant(v, undefined, 9e9).quant).toBe('UD-Q3_K_XL'); // too big, and the plan says so
    expect(pickVariant(v, 'iq1_m', 9e9).quant).toBe('UD-IQ1_M');
    expect(() => pickVariant(v, 'Q9', 9e9)).toThrow(/no Q9 version/);
  });
  it('reads how much memory a conversation takes from the file itself', () => {
    const str = (t: string) => { const b = Buffer.alloc(8); b.writeBigUInt64LE(BigInt(t.length)); return Buffer.concat([b, Buffer.from(t)]); };
    const u32 = (n: number) => { const b = Buffer.alloc(4); b.writeUInt32LE(n); return b; };
    const u64 = (n: number) => { const b = Buffer.alloc(8); b.writeBigUInt64LE(BigInt(n)); return b; };
    const make = (kv: [string, number | string][]) => Buffer.concat([Buffer.from('GGUF'), u32(3), u64(0), u64(kv.length + 1), ...kv.flatMap(([k, v]) => [str(k), ...(typeof v === 'string' ? [u32(8), str(v)] : [u32(4), u32(v)])]), str('tokenizer.ggml.tokens'), u32(9), u32(8), u64(2), str('a'), str('b')]);
    const base: [string, number | string][] = [['general.architecture', 'q'], ['q.block_count', 28], ['q.embedding_length', 1024], ['q.attention.head_count', 16], ['q.attention.head_count_kv', 16], ['q.attention.key_length', 64], ['q.attention.value_length', 64]];
    const talk = talkMemory(readSettings(make(base)))!;
    expect(talk).toEqual({ perToken: 28 * 16 * 128 * 2, fixed: 0 });
    expect(memoryWith(639e6, 32768, talk) / 1e9).toBeCloseTo(5, 0); // the real one was measured at 4.4 GB
    expect(contextFor({ size: 639e6, context: 40960 }, 3e9, talk)).toBe(8192);
    const slide = talkMemory(readSettings(make([...base, ['q.attention.sliding_window', 1024], ['q.attention.sliding_window_pattern', 4]])))!;
    expect(slide).toEqual({ perToken: 7 * 16 * 128 * 2, fixed: 21 * 16 * 128 * 2 * 1024 });
    expect(talkMemory(readSettings(make([...base, ['q.full_attention_interval', 4]])))!.perToken).toBe(7 * 16 * 128 * 2);
    expect(talkMemory(readSettings(make(base).subarray(0, 60)))).toBeNull(); // cut short
    expect(talkMemory(readSettings(Buffer.from('not a model file at all, really')))).toBeNull();
  });
  it('gives the conversation less room on a full machine, never more than the model takes', () => {
    expect(contextFor({ size: 3e9, context: 262144 }, 18e9)).toBe(32768);
    expect(contextFor({ size: 15.5e9, context: 262144 }, 18e9)).toBe(8192);
    expect(contextFor({ size: 3e9, context: 4096 }, 18e9)).toBe(4096);
  });
});

describe('installing', () => {
  it('plans, downloads the exact revision, checks it and lists it', async () => {
    const s = store();
    const plan = await s.plan('maker/alpha-GGUF');
    expect(plan).toMatchObject({ id: 'alpha', revision: SHA, license: 'apache-2.0', fits: true, variant: { quant: 'Q4_K_M', size: A.length } });
    const m = await s.install(plan);
    expect(await readFile(join(s.modelDir('alpha'), 'alpha-Q4_K_M.gguf'))).toEqual(A);
    expect(hits.at(-1)!.url).toBe(`/maker/alpha-GGUF/resolve/${SHA}/alpha-Q4_K_M.gguf`);
    expect((await s.list()).map((x) => x.id)).toEqual(['alpha']);
    expect(m.files[0].sha256).toBe(sha(A));
    expect((await readdir(s.modelDir('alpha'))).sort()).toEqual(['alpha-Q4_K_M.gguf', 'model.json']);
  });
  it('resumes an interrupted download', async () => {
    const s = store();
    const plan = await s.plan('maker/alpha-GGUF');
    mode = 'cut';
    await expect(s.install(plan)).rejects.toThrow(/continues from there/);
    expect(await s.list()).toEqual([]);
    expect(s.progress.get('alpha')!.state).toBe('failed');
    mode = 'ok';
    await s.install(plan);
    expect(Number(/bytes=(\d+)/.exec(hits.at(-1)!.range!)![1])).toBeGreaterThan(0);
    expect(await readFile(join(s.modelDir('alpha'), 'alpha-Q4_K_M.gguf'))).toEqual(A);
  });
  it('starts over when the server cannot resume', async () => {
    const s = store();
    const plan = await s.plan('maker/alpha-GGUF');
    mode = 'cut';
    await s.install(plan).catch(() => {});
    mode = 'norange';
    await s.install(plan);
    expect(await readFile(join(s.modelDir('alpha'), 'alpha-Q4_K_M.gguf'))).toEqual(A);
  });
  it('deletes a file that does not match its fingerprint', async () => {
    const s = store();
    mode = 'tamper';
    await expect(s.install(await s.plan('maker/alpha-GGUF'))).rejects.toThrow(/fingerprint/);
    expect((await readdir(s.modelDir('alpha'))).filter((f) => f.includes('gguf'))).toEqual([]);
  });
  it('stops a download larger than announced', async () => {
    const p = join(home, 'big.gguf');
    await expect(download(`${hubUrl}/maker/alpha-GGUF/resolve/${SHA}/alpha-Q4_K_M.gguf`, p, { size: 100, sha256: sha('x') }, () => {})).rejects.toThrow(/larger/);
    expect(existsSync(p) || existsSync(`${p}.part`)).toBe(false);
  });
  it('handles split files, name clashes, a changed version, and removal', async () => {
    const s = store();
    const split = await s.install(await s.plan('maker/split-GGUF'));
    expect(split.files.map((f) => f.name)).toEqual(['split-Q4_K_M-00001-of-00002.gguf', 'split-Q4_K_M-00002-of-00002.gguf']);
    await s.install(await s.plan('maker/alpha-GGUF'));
    expect((await s.plan('other/alpha-GGUF')).id).toBe('other-alpha');
    await s.install(await s.plan('maker/alpha-GGUF:Q8_0'));
    expect((await readdir(s.modelDir('alpha'))).sort()).toEqual(['alpha-Q8_0.gguf', 'model.json']);
    expect(await s.remove('local/alpha')).toBeGreaterThan(A.length);
    expect((await s.list()).map((x) => x.id)).toEqual(['split']);
    await expect(s.remove('alpha')).rejects.toThrow(/not installed/);
  });
  it('refuses paths, unknown names and a busy folder', async () => {
    const s = store();
    await expect(s.remove('../../etc')).rejects.toThrow(/not a model name/);
    await expect(s.plan('../../etc')).rejects.toThrow();
    await expect(s.plan('nope')).rejects.toThrow(/Search for it/);
    await expect(s.plan('maker/none')).rejects.toThrow(/no such model/);
    const plan = await s.plan('maker/alpha-GGUF');
    await mkdir(s.modelDir('alpha'), { recursive: true });
    await writeFile(join(s.modelDir('alpha'), 'install.lock'), String(process.ppid));
    await expect(s.install(plan)).rejects.toThrow(/Another OffLocal window/);
    await writeFile(join(s.modelDir('alpha'), 'install.lock'), '999999');
    await s.install(plan); // the process that held it is gone
  });
  it('says when a model is too big', async () => {
    expect((await store(1e9).plan('maker/alpha-GGUF')).fits).toBe(false);
  });
});

describe('the engine', () => {
  it('pins every build by SHA-256', () => {
    for (const b of Object.values(ENGINE.builds)) expect(b.sha256).toMatch(/^[0-9a-f]{64}$/);
  });
  it.skipIf(process.platform === 'win32')('unpacks a checked download once, and refuses a wrong one', async () => {
    const src = join(home, 'src', 'llama-x');
    await mkdir(src, { recursive: true });
    await writeFile(join(src, 'llama-server'), '#!/bin/sh\n');
    execFileSync('tar', ['-czf', join(home, 'e.tar.gz'), '-C', join(home, 'src'), 'llama-x']);
    const bytes = await readFile(join(home, 'e.tar.gz'));
    let served = 0;
    const gh = createServer((_q, r) => (served++, r.end(bytes)));
    await listen(gh, 0);
    const key = `${process.platform}-${process.arch}`;
    const spec = (h: string) => ({ tag: 't1', base: urlOf(gh), builds: { [key]: { file: 'e.tar.gz', size: bytes.length, sha256: h } } });
    const s = store();
    await expect(engine(s, undefined, spec(sha('other')))).rejects.toThrow(/fingerprint/);
    const exe = await engine(s, undefined, spec(sha(bytes)));
    expect(exe).toContain('llama-server');
    expect(await engine(s, undefined, spec(sha(bytes)))).toBe(exe);
    expect(served).toBe(2);
    await expect(engine(s, undefined, { tag: 't2', base: '', builds: {} })).rejects.toThrow(/no ready-made engine/);
    gh.close();
  });
});

describe('running', () => {
  let s: LocalStore;
  let r: LocalRuntime;
  beforeEach(async () => {
    s = store();
    await s.install(await s.plan('maker/alpha-GGUF'));
    await s.install(await s.plan('maker/split-GGUF'));
    r = runtime(s, 200);
  });
  afterEach(() => r.close());

  it('answers, switches models, and goes away when idle', async () => {
    expect(await ask(r, 'local/alpha', 'hi')).toBe('alpha heard: hi');
    expect(r.current?.id).toBe('alpha');
    expect(await ask(r, 'split', 'yo')).toBe('split heard: yo');
    expect(r.current?.id).toBe('split');
    await new Promise((x) => setTimeout(x, 500));
    expect(r.current).toBeNull();
    expect(await readdir(join(s.dir, 'run'))).toEqual([]);
  });
  it('listens on this machine only, and gives the engine none of our keys', async () => {
    process.env.MY_SECRET_KEY = 'secret';
    process.env.LLAMA_ARG_HOST = '0.0.0.0';
    try {
      const env = await ask(r, 'alpha', 'env');
      expect(env).not.toContain('SECRET');
      expect(env).not.toContain('LLAMA_ARG');
      const args = await ask(r, 'alpha', 'args');
      expect(args).toContain('--host 127.0.0.1');
      expect(args).toContain('--offline');
    } finally {
      delete process.env.MY_SECRET_KEY;
      delete process.env.LLAMA_ARG_HOST;
    }
  });
  it.skipIf(process.platform !== 'darwin')('cannot reach the internet on a Mac', async () => {
    expect(await ask(r, 'alpha', 'net')).toBe('EPERM');
    expect(r.current?.sandboxed).toBe(true);
  });
  it('will not drop an answer to load another model', async () => {
    const slow = ask(r, 'alpha', 'slow');
    await new Promise((x) => setTimeout(x, 50));
    await expect(ask(r, 'split', 'hi')).rejects.toThrow(/still answering/);
    expect(await slow).toBe('alpha heard: slow');
  });
  it('explains a crash, a model that cannot load and one that is not here, and recovers', async () => {
    await s.install(await s.plan('maker/broken-GGUF'));
    await expect(ask(r, 'broken', 'hi')).rejects.toThrow(/could not start: error: failed to load model/);
    await expect(ask(r, 'alpha', 'crash')).rejects.toThrow(/stopped while answering/);
    await expect(ask(r, 'nothing', 'hi')).rejects.toThrow(/not installed on this machine/);
    expect(await ask(r, 'alpha', 'again')).toBe('alpha heard: again');
  });
});

describe('for apps and agents', () => {
  it('answers apps on this computer, and nothing else', async () => {
    const s = store();
    await s.install(await s.plan('maker/alpha-GGUF'));
    const r = runtime(s);
    const api = createApi(r, () => {});
    await listen(api, 0);
    const base = urlOf(api);
    const post = (body: unknown, headers = {}) => fetch(`${base}/v1/chat/completions`, { method: 'POST', headers: { 'content-type': 'application/json', ...headers }, body: JSON.stringify(body) });
    const messages = [{ role: 'user', content: 'secret plan' }];
    const withHost = (host: string) => new Promise<number>((ok) => request(`${base}/v1/models`, { headers: { host } }, (x) => (x.resume(), ok(x.statusCode!))).end());
    try {
      expect(((await (await fetch(`${base}/v1/models`)).json()) as any).data.map((m: any) => m.id)).toEqual(['alpha']);
      expect(((await (await post({ model: 'alpha', messages })).json()) as any).choices[0].message.content).toBe('alpha heard: secret plan');
      expect(await (await post({ model: 'alpha', messages, stream: true })).text()).toContain('[DONE]');
      expect((await post({ model: 'gpt-9', messages })).status).toBe(404); // not here: an error, never a cloud model
      expect((await post({ model: 'alpha' })).status).toBe(400);
      expect((await post({ model: 'alpha', messages }, { 'content-type': 'text/plain' })).status).toBe(415);
      expect(await withHost('evil.example')).toBe(403);
      expect((await fetch(`${base}/v1/chat/completions`, { method: 'OPTIONS' })).status).toBe(403);
    } finally {
      api.close();
      await r.close();
    }
  });

  it('lets an agent search, ask first, install, use and remove', async () => {
    const s = store();
    const r = runtime(s);
    const server = createMcp(r);
    const client = new Client({ name: 't', version: '1' });
    const [x, y] = InMemoryTransport.createLinkedPair();
    await Promise.all([server.connect(x), client.connect(y)]);
    const call = async (name: string, args = {}) => ((await client.callTool({ name, arguments: args })) as any).content[0].text as string;
    try {
      expect(await call('local_search')).toContain('qwen3.5-4b');
      const found = await call('local_search', { query: 'alpha' });
      expect(found).toContain('maker/alpha-GGUF');
      expect(found).not.toContain('evil');
      expect(await call('local_install', { model: 'maker/alpha-GGUF' })).toContain('Nothing has been downloaded');
      expect(await s.list()).toEqual([]);
      expect(await call('local_install', { model: 'maker/alpha-GGUF', confirm: true })).toContain('in the background');
      for (let i = 0; i < 50 && !(await s.list()).length; i++) await new Promise((q) => setTimeout(q, 20));
      expect(await call('local_install', { model: 'maker/alpha-GGUF', confirm: true })).toMatch(/already (installed|downloading)/);
      const answer = await call('local_ask', { model: 'alpha', prompt: 'hello' });
      expect(answer).toContain('alpha heard: hello');
      expect(answer).toContain('ran on this computer');
      expect(await call('local_models')).toContain('loaded now');
      expect(await call('local_remove', { model: 'alpha' })).toContain('Removed alpha');
      expect(await call('local_ask', { model: 'alpha', prompt: 'hello' })).toContain('not installed');
    } finally {
      await client.close();
      await r.close();
    }
  });
});
