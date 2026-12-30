// OffLocal: find an open model, download it, and keep it on this machine.
//
// Models are GGUF files on Hugging Face. Looking one up and downloading it tells Hugging Face which
// model this machine wants, like any download. Nothing you ever ask a model goes there: see engine.ts.
// Every file is checked against the SHA-256 Hugging Face lists for that exact revision before it is used.
import { createHash } from 'node:crypto';
import { createReadStream, createWriteStream, readFileSync } from 'node:fs';
import { mkdir, readdir, readFile, rename, rm, stat, statfs, writeFile } from 'node:fs/promises';
import { homedir, totalmem } from 'node:os';
import { join } from 'node:path';
import { Readable, Transform } from 'node:stream';
import { pipeline } from 'node:stream/promises';

export const PREFIX = 'local/';
export const HF = 'https://huggingface.co';
/** Where everything lives: ~/.offlocal, or OFFLOCAL_HOME. */
export const localDir = (home = homedir()) => process.env.OFFLOCAL_HOME?.trim() || join(home, '.offlocal');

export type Suggested = { id: string; repo: string; about: string };
/** A short list to start from, each from the model's maker or a publisher known for these files. */
export const SUGGESTED: Suggested[] = [
  { id: 'qwen3-0.6b', repo: 'Qwen/Qwen3-0.6B-GGUF', about: 'Tiny. Good for checking that everything works.' },
  { id: 'qwen3.5-4b', repo: 'ggml-org/Qwen3.5-4B-GGUF', about: 'Small and quick, for most laptops.' },
  { id: 'gemma-4-e4b', repo: 'google/gemma-4-E4B-it-qat-q4_0-gguf', about: "Google's small everyday model." },
  { id: 'gemma-4-12b', repo: 'google/gemma-4-12B-it-qat-q4_0-gguf', about: 'A good balance for 16 GB machines.' },
  { id: 'gpt-oss-20b', repo: 'ggml-org/gpt-oss-20b-GGUF', about: "OpenAI's open model. Reasons well, for 24 GB and up." },
  { id: 'gemma-4-26b', repo: 'google/gemma-4-26B-A4B-it-qat-q4_0-gguf', about: 'Strong and fast for its size, for 24 GB and up.' },
  { id: 'qwen3.8-27b', repo: 'unsloth/Qwen3.8-27B-GGUF', about: 'Strong at code. Best with 32 GB.' },
  { id: 'qwen4-35b', repo: 'ggml-org/Qwen4-35B-A3B-GGUF', about: 'The strongest here. Needs 64 GB.' },
];

export type GgufFile = { path: string; size: number; sha256: string };
export type Variant = { quant: string; files: GgufFile[]; size: number };
export type Plan = { id: string; repo: string; revision: string; license: string | null; context: number | null; variant: Variant; needBytes: number; fits: boolean };
export type Installed = { id: string; repo: string; revision: string; license: string | null; context: number | null; quant: string; size: number; files: { name: string; size: number; sha256: string }[]; at: number };
export type Progress = { id: string; done: number; total: number; state: 'downloading' | 'checking' | 'ready' | 'failed'; error?: string };

export class LocalError extends Error {
  constructor(
    message: string,
    public status = 400,
    public code = 'local_error',
  ) {
    super(message);
  }
}

export const gb = (n: number) => (n >= 1e9 ? `${(n / 1e9).toFixed(1)} GB` : `${Math.max(1, Math.round(n / 1e6))} MB`);

const REPO = /^[A-Za-z0-9][\w.-]*\/[A-Za-z0-9][\w.-]*$/;
const ID = /^[a-z0-9][a-z0-9._-]{0,99}$/;
// Helpers that ship next to a model but are not one: image readers, draft models, calibration data.
const NOT_A_MODEL = /(^|[/._-])(mmproj|mtp|dflash|eagle\d*|draft|imatrix|vocab)([._-]|$)/i;
const SHARD = /-(\d{5})-of-(\d{5})\.gguf$/i;
const QUANT = /(?:UD-|QAD-)?(?:I?Q\d(?:_[A-Z0-9]+)*|MXFP4(?:_MOE)?|NVFP4|BF16|F16|F32)(?=$|[-_.])/i;

// How we pick when several fit: 4 bit first (the usual balance), then its neighbours. Anything not
// here (1 and 2 bit, full precision) is only used when asked for by name.
const ORDER = [/^Q4_K_M$/, /^Q4_K_XL$/, /^Q4_K_S$/, /^Q4_K$/, /^MXFP4/, /^Q4_0$/, /^Q5_K_M$/, /^IQ4/, /^Q4_1$/, /^Q6_K$/, /^Q8_0$/, /^Q5/, /^Q3_K/, /^IQ3/];
const rank = (q: string) => {
  const i = ORDER.findIndex((r) => r.test(q.toUpperCase().replace(/^(UD|QAD)-/, '')));
  return i === -1 ? ORDER.length : i;
};

/** Group a repo's files into the versions of the model it offers, the parts of a split file together. */
export function variants(files: GgufFile[]): Variant[] {
  const groups = new Map<string, GgufFile[]>();
  for (const f of files) {
    if (!/\.gguf$/i.test(f.path) || NOT_A_MODEL.test(f.path)) continue;
    const key = f.path.replace(SHARD, '.gguf');
    groups.set(key, [...(groups.get(key) ?? []), f]);
  }
  const out: Variant[] = [];
  for (const [key, parts] of groups) {
    parts.sort((a, b) => a.path.localeCompare(b.path));
    const of = SHARD.exec(parts[0].path)?.[2];
    if (of && parts.length !== Number(of)) continue; // a part is missing: it could never load
    const base = key.split('/').pop()!.replace(/\.gguf$/i, '');
    const found = [...base.matchAll(new RegExp(QUANT, 'gi'))].at(-1)?.[0];
    out.push({ quant: (found ?? 'default').toUpperCase(), files: parts, size: parts.reduce((n, f) => n + f.size, 0) });
  }
  return out.sort((a, b) => rank(a.quant) - rank(b.quant) || b.size - a.size);
}

/** Memory a model can use here without starving everything else. */
export const memoryBudget = (total = totalmem()) => total * 0.7;
/** What running it takes: the weights, plus room for the conversation. */
export const memoryNeed = (size: number) => size * 1.05 + 1.5e9;

export function pickVariant(list: Variant[], wanted: string | undefined, budget: number): Variant {
  if (!list.length) throw new LocalError('That repository has no model files OffLocal can run (GGUF).', 404, 'no_gguf');
  if (wanted) {
    const w = wanted.toUpperCase();
    const v = list.find((x) => x.quant === w) ?? list.find((x) => x.quant.replace(/^(UD|QAD)-/, '') === w);
    if (!v) throw new LocalError(`There is no ${wanted} version. It has: ${[...new Set(list.map((x) => x.quant))].join(', ')}.`, 404, 'no_variant');
    return v;
  }
  const usable = list.filter((v) => rank(v.quant) < ORDER.length);
  const pool = usable.length ? usable : list;
  return pool.find((v) => memoryNeed(v.size) <= budget) ?? [...pool].sort((a, b) => a.size - b.size)[0];
}

const slug = (repo: string) =>
  repo
    .split('/')[1]
    .toLowerCase()
    .replace(/[-_.]gguf$/, '')
    .replace(/[^a-z0-9._-]/g, '-');

export type LocalOptions = { home?: string; hf?: string; memory?: number };

export class LocalStore {
  readonly dir: string;
  readonly hf: string;
  readonly budget: number;
  readonly progress = new Map<string, Progress>();
  private readonly running = new Map<string, Promise<Installed>>();

  constructor(opts: LocalOptions = {}) {
    this.dir = localDir(opts.home);
    this.hf = opts.hf ?? HF;
    this.budget = memoryBudget(opts.memory);
  }

  modelDir(id: string): string {
    if (!ID.test(id)) throw new LocalError(`"${id}" is not a model name.`);
    return join(this.dir, 'models', id);
  }

  private async api(path: string): Promise<any> {
    let res: Response;
    try {
      res = await fetch(`${this.hf}${path}`, { headers: { accept: 'application/json' }, signal: AbortSignal.timeout(20_000) });
    } catch {
      throw new LocalError('Hugging Face could not be reached. Installing needs the internet; models already installed do not.', 502, 'offline');
    }
    if (res.status === 401 || res.status === 403) throw new LocalError('That model is private, needs you to accept terms on Hugging Face first, or does not exist.', 403, 'gated');
    if (res.status === 404) throw new LocalError('There is no such model on Hugging Face.', 404, 'model_not_found');
    if (!res.ok) throw new LocalError(`Hugging Face answered ${res.status}. Try again in a moment.`, 502);
    return res.json();
  }

  /** Models that match, most downloaded first. Popularity is not a safety check, and callers say so. */
  async search(query: string, limit = 10): Promise<{ repo: string; downloads: number; suggested?: Suggested }[]> {
    const q = new URLSearchParams({ search: query, filter: 'gguf', sort: 'downloads', limit: String(limit) });
    const list = (await this.api(`/api/models?${q}`)) as any[];
    return list
      .filter((m) => REPO.test(String(m?.id)))
      .map((m) => ({ repo: String(m.id), downloads: Number(m.downloads) || 0, suggested: SUGGESTED.find((s) => s.repo === m.id) }));
  }

  /** Turn "gemma-4-12b", "owner/repo" or "owner/repo:Q4_K_M" into exactly what would be downloaded. */
  async plan(name: string): Promise<Plan> {
    const [ref, quant] = name.trim().replace(new RegExp(`^${PREFIX}`), '').split(':');
    const s = SUGGESTED.find((x) => x.id === ref.toLowerCase() || x.repo === ref);
    const repo = s?.repo ?? ref;
    if (!REPO.test(repo)) throw new LocalError(`"${name}" is not in the short list. Search for it, then use the full name, like owner/model-GGUF.`, 404, 'model_not_found');
    const info = await this.api(`/api/models/${repo}`);
    const revision = String(info?.sha ?? '');
    if (!/^[0-9a-f]{40}$/.test(revision)) throw new LocalError('Hugging Face did not say which version this is, so it was not downloaded.', 502);
    const tree = (await this.api(`/api/models/${repo}/tree/${revision}?recursive=true`)) as any[];
    const files = tree
      .filter((f) => f?.type === 'file' && /^[0-9a-f]{64}$/.test(String(f?.lfs?.oid)))
      .map((f) => ({ path: String(f.path), size: Number(f.lfs.size ?? f.size), sha256: String(f.lfs.oid) }));
    const variant = pickVariant(variants(files), quant, this.budget);
    let id = s?.id ?? slug(repo);
    const taken = await this.get(id);
    if (taken && taken.repo !== repo) id = `${repo.split('/')[0].toLowerCase()}-${id}`;
    const needBytes = memoryNeed(variant.size);
    const license = info?.cardData?.license_name ?? info?.cardData?.license ?? null;
    return { id, repo, revision, license: license == null ? null : String(license), context: Number(info?.gguf?.context_length) || null, variant, needBytes, fits: needBytes <= this.budget };
  }

  /** Download a planned model. Safe to call again: it picks up where it stopped. */
  install(plan: Plan, onProgress?: (p: Progress) => void): Promise<Installed> {
    const now = this.running.get(plan.id);
    if (now) return now;
    const job = this.run(plan, onProgress).finally(() => this.running.delete(plan.id));
    this.running.set(plan.id, job);
    return job;
  }

  private async run(plan: Plan, onProgress?: (p: Progress) => void): Promise<Installed> {
    const p: Progress = { id: plan.id, done: 0, total: plan.variant.size, state: 'downloading' };
    this.progress.set(plan.id, p);
    const tell = () => onProgress?.({ ...p });
    const dir = this.modelDir(plan.id);
    await mkdir(dir, { recursive: true, mode: 0o700 });
    const unlock = await lock(join(dir, 'install.lock'));
    try {
      const before = await this.get(plan.id);
      const names = plan.variant.files.map((f) => f.path.split('/').pop()!);
      if (names.some((n) => !/^[\w][\w .+-]*\.gguf$/i.test(n))) throw new LocalError('A file in that repository has an unsafe name, so nothing was downloaded.');
      let left = plan.variant.size;
      for (const n of names) for (const f of [n, `${n}.part`]) left -= (await sizeOf(join(dir, f))) ?? 0;
      const disk = await statfs(dir);
      if (disk.bavail * disk.bsize < left + 1e9) throw new LocalError(`Not enough disk space: it needs ${gb(left)} and ${gb(disk.bavail * disk.bsize)} is free.`, 507, 'disk_full');

      let base = 0;
      for (const [i, f] of plan.variant.files.entries()) {
        const url = `${this.hf}/${plan.repo}/resolve/${plan.revision}/${f.path.split('/').map(encodeURIComponent).join('/')}`;
        await download(url, join(dir, names[i]), f, (done, state) => {
          p.done = base + done;
          p.state = state;
          tell();
        });
        base += f.size;
      }
      const done: Installed = {
        id: plan.id,
        repo: plan.repo,
        revision: plan.revision,
        license: plan.license,
        context: plan.context,
        quant: plan.variant.quant,
        size: plan.variant.size,
        files: plan.variant.files.map((f, i) => ({ name: names[i], size: f.size, sha256: f.sha256 })),
        at: Date.now(),
      };
      await writeFile(join(dir, 'model.json'), JSON.stringify(done, null, 2) + '\n', { mode: 0o600 });
      // Another version of the same model was here: its files are no longer named by model.json.
      for (const old of before?.files ?? []) if (!names.includes(old.name)) await rm(join(dir, old.name), { force: true });
      Object.assign(p, { state: 'ready', done: p.total });
      tell();
      return done;
    } catch (e) {
      Object.assign(p, { state: 'failed', error: (e as Error).message });
      tell();
      throw e;
    } finally {
      await unlock();
    }
  }

  async get(id: string): Promise<Installed | null> {
    try {
      const m = JSON.parse(await readFile(join(this.modelDir(id), 'model.json'), 'utf8')) as Installed;
      for (const f of m.files) if ((await sizeOf(join(this.modelDir(id), f.name))) !== f.size) return null;
      return m;
    } catch {
      return null;
    }
  }

  async list(): Promise<Installed[]> {
    const names = await readdir(join(this.dir, 'models')).catch(() => [] as string[]);
    const all = await Promise.all(names.filter((n) => ID.test(n)).map((n) => this.get(n)));
    return all.filter((m): m is Installed => !!m).sort((a, b) => a.id.localeCompare(b.id));
  }

  async remove(id: string): Promise<number> {
    const name = id.replace(new RegExp(`^${PREFIX}`), '');
    const dir = this.modelDir(name);
    if (this.running.has(name)) throw new LocalError(`${name} is still downloading.`, 409, 'busy');
    const files = await readdir(dir).catch(() => null);
    if (!files) throw new LocalError(`${name} is not installed.`, 404, 'model_not_found');
    const unlock = await lock(join(dir, 'install.lock'));
    let freed = 0;
    try {
      for (const f of files) freed += (await sizeOf(join(dir, f))) ?? 0;
    } finally {
      await unlock();
    }
    await rm(dir, { recursive: true, force: true });
    this.progress.delete(name);
    return freed;
  }
}

const sizeOf = async (path: string): Promise<number | null> => (await stat(path).catch(() => null))?.size ?? null;

const alive = (pid: number) => {
  try {
    process.kill(pid, 0);
    return true;
  } catch (e) {
    return (e as NodeJS.ErrnoException).code === 'EPERM';
  }
};

/** One process at a time per folder. A lock left by a process that is gone is taken over. */
export async function lock(path: string): Promise<() => Promise<void>> {
  for (let i = 0; i < 2; i++) {
    try {
      await writeFile(path, String(process.pid), { flag: 'wx', mode: 0o600 });
      return () => rm(path, { force: true });
    } catch (e) {
      if ((e as NodeJS.ErrnoException).code !== 'EEXIST') throw e;
      let pid = 0;
      try {
        pid = Number(readFileSync(path, 'utf8'));
      } catch {}
      if (pid && alive(pid)) throw new LocalError('Another OffLocal window is already downloading this.', 409, 'busy');
      await rm(path, { force: true });
    }
  }
  throw new LocalError('Another OffLocal window is already downloading this.', 409, 'busy');
}

/**
 * Download one file to `path`, resuming a partial one, and only put it in place once its size and
 * SHA-256 are the ones expected.
 */
export async function download(url: string, path: string, want: { size: number; sha256: string }, on: (done: number, state: 'downloading' | 'checking') => void): Promise<void> {
  if ((await sizeOf(path)) === want.size) return on(want.size, 'downloading');
  const part = `${path}.part`;
  const hash = createHash('sha256');
  let have = (await sizeOf(part)) ?? 0;
  if (have > want.size) {
    await rm(part, { force: true });
    have = 0;
  }
  if (have) {
    on(have, 'checking');
    for await (const c of createReadStream(part)) hash.update(c as Buffer);
  }
  if (have < want.size) {
    let res: Response;
    try {
      res = await fetch(url, { headers: have ? { range: `bytes=${have}-` } : {}, redirect: 'follow' });
    } catch {
      throw new LocalError('The download could not start. Check your connection and install again.', 502, 'offline');
    }
    if (have && res.status === 200) {
      // The server ignored the range: start this file over.
      await res.body?.cancel().catch(() => {});
      await rm(part, { force: true });
      return download(url, path, want, on);
    }
    if (!res.ok || !res.body) throw new LocalError(`The download was refused (${res.status}).`, 502);
    let last = 0;
    const meter = new Transform({
      transform(chunk: Buffer, _enc, next) {
        have += chunk.length;
        if (have > want.size) return next(new LocalError('The download is larger than it should be, so it was stopped.', 502, 'bad_download'));
        hash.update(chunk);
        if (Date.now() - last > 250) {
          last = Date.now();
          on(have, 'downloading');
        }
        next(null, chunk);
      },
    });
    try {
      await pipeline(Readable.fromWeb(res.body as any), meter, createWriteStream(part, { flags: 'a', mode: 0o600 }));
    } catch (e) {
      if (e instanceof LocalError) {
        await rm(part, { force: true });
        throw e;
      }
      throw new LocalError('The download stopped early. Install again and it continues from there.', 502, 'interrupted');
    }
    if (have < want.size) throw new LocalError('The download stopped early. Install again and it continues from there.', 502, 'interrupted');
  }
  if (hash.digest('hex') !== want.sha256) {
    await rm(part, { force: true });
    throw new LocalError('The downloaded file does not match its published fingerprint, so it was deleted.', 502, 'bad_download');
  }
  await rename(part, path);
  on(want.size, 'downloading');
}
