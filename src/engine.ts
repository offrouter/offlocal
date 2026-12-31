// OffLocal's engine: llama.cpp's own server, started on this machine for one installed model.
//
// It listens on 127.0.0.1 only, behind a key made for that one run. On a Mac it also runs inside a
// system sandbox that refuses it every network connection except from this machine, so even a bad
// model file could not send anything out. There is no path from here to a cloud model: a local call
// that fails, fails.
import { spawn, execFile, type ChildProcess } from 'node:child_process';
import { randomBytes } from 'node:crypto';
import { existsSync, rmSync } from 'node:fs';
import { chmod, mkdir, readdir, readFile, rename, rm, writeFile } from 'node:fs/promises';
import { createServer } from 'node:net';
import { homedir, tmpdir } from 'node:os';
import { join } from 'node:path';
import { promisify } from 'node:util';
import { talkMemoryOf, type Talk } from './gguf.js';
import { download, LocalError, lock, memoryNeed, PREFIX, type Installed, type LocalStore } from './store.js';

const run = promisify(execFile);

/** The engine build we install, by name and SHA-256, from llama.cpp's own GitHub releases. */
export const ENGINE = {
  tag: 'b13813',
  base: 'https://github.com/ggml-org/llama.cpp/releases/download',
  builds: {
    'darwin-arm64': { file: 'llama-b13813-bin-macos-arm64.tar.gz', size: 17971750, sha256: '4f8ed3be5577d5786174625b6bb956fed4ed70d5ff8ec0857afaf4b2f3621bcb' },
    'linux-x64': { file: 'llama-b13813-bin-ubuntu-x64.tar.gz', size: 24880639, sha256: '7bd102073c70aeab1e6e41907ce7a1399815dc4d68c764978d57fb8c763cc584' },
    'linux-arm64': { file: 'llama-b13813-bin-ubuntu-arm64.tar.gz', size: 20311688, sha256: '48ffefb486e44faf722ad381576da316fdc400993ebb0282d837f46c1637d9ef' },
    'win32-x64': { file: 'llama-b13813-bin-win-cpu-x64.zip', size: 27823716, sha256: '8de45d14a523988996d0558b33aa59746df8174e3034f913c37608de28fd9cc1' },
    'win32-arm64': { file: 'llama-b13813-bin-win-cpu-arm64.zip', size: 15645182, sha256: '19eb0291577035c62ea1adfb6589437e7e28113f7cf342912d92fe1b1e4cc439' },
  } as Record<string, { file: string; size: number; sha256: string }>,
};

const EXE = process.platform === 'win32' ? 'llama-server.exe' : 'llama-server';
const SANDBOX = '/usr/bin/sandbox-exec';
// Everything on the network is refused, then only being called from this machine is allowed.
export const SANDBOX_PROFILE = '(version 1)(allow default)(deny network*)(allow network-bind (local ip "localhost:*"))(allow network-inbound (local ip "localhost:*"))';

async function find(dir: string, name: string): Promise<string | null> {
  for (const e of await readdir(dir, { withFileTypes: true, recursive: true }).catch(() => [])) if (e.name === name && !e.isDirectory()) return join(e.parentPath ?? (e as any).path, e.name);
  return null;
}

/** The engine's program, installed on first use. OFFLOCAL_LLAMA_SERVER points at your own build instead. */
export async function engine(store: LocalStore, on?: (done: number, total: number) => void, spec = ENGINE): Promise<string> {
  const own = process.env.OFFLOCAL_LLAMA_SERVER?.trim();
  if (own) {
    if (!existsSync(own)) throw new LocalError(`OFFLOCAL_LLAMA_SERVER points at ${own}, which is not there.`, 500, 'no_engine');
    return own;
  }
  const dir = join(store.dir, 'engine', spec.tag);
  if (existsSync(join(dir, 'ok'))) {
    const exe = await find(dir, EXE);
    if (exe) return exe;
  }
  const build = spec.builds[`${process.platform}-${process.arch}`];
  if (!build) throw new LocalError(`There is no ready-made engine for this machine (${process.platform} ${process.arch}). Install llama.cpp yourself and set OFFLOCAL_LLAMA_SERVER to its llama-server.`, 501, 'no_engine');
  const root = join(store.dir, 'engine');
  await mkdir(root, { recursive: true, mode: 0o700 });
  const unlock = await lock(join(root, 'install.lock'));
  try {
    const archive = join(root, build.file);
    await download(`${spec.base}/${spec.tag}/${build.file}`, archive, build, (done) => on?.(done, build.size));
    const tmp = `${dir}.new`;
    await rm(tmp, { recursive: true, force: true });
    await mkdir(tmp, { recursive: true });
    await run('tar', ['-xf', archive, '-C', tmp]); // bsdtar on Windows and macOS reads zip too
    const exe = await find(tmp, EXE);
    if (!exe) throw new LocalError('The engine download did not contain llama-server.', 500, 'no_engine');
    await chmod(exe, 0o755).catch(() => {});
    await writeFile(join(tmp, 'ok'), build.sha256 + '\n');
    await rm(dir, { recursive: true, force: true });
    await rename(tmp, dir);
    await rm(archive, { force: true });
    return (await find(dir, EXE))!;
  } finally {
    await unlock();
  }
}

const freePort = () =>
  new Promise<number>((resolve, reject) => {
    const s = createServer();
    s.once('error', reject);
    s.listen(0, '127.0.0.1', () => {
      const { port } = s.address() as { port: number };
      s.close(() => resolve(port));
    });
  });

const ROOM = [32768, 16384, 8192, 4096];

/** What a loaded model takes: the weights, some working space, and room for a conversation of `context` tokens. */
export const memoryWith = (size: number, context: number, talk: Talk) => size * 1.05 + 0.6e9 + talk.fixed + talk.perToken * context;

/** Room for the conversation, in tokens: the longest that fits comfortably next to the weights. */
export function contextFor(m: Pick<Installed, 'size' | 'context'>, budget: number, talk: Talk | null = null): number {
  const asked = Number(process.env.OFFLOCAL_CTX);
  const spare = budget - memoryNeed(m.size);
  const guess = spare > 4e9 ? 32768 : spare > 1e9 ? 16384 : 8192;
  const fits = talk ? (ROOM.find((c) => memoryWith(m.size, Math.min(c, m.context ?? c), talk) <= budget) ?? ROOM.at(-1)!) : guess;
  const want = Number.isInteger(asked) && asked >= 512 ? asked : fits;
  return m.context ? Math.min(want, m.context) : want;
}

/** How an installed model will run here: the conversation it has room for, and the memory it takes. */
export async function footprint(store: LocalStore, m: Installed): Promise<{ context: number; memory: number | null }> {
  const talk = await talkMemoryOf(join(store.modelDir(m.id), m.files[0].name));
  const context = contextFor(m, store.budget, talk);
  return { context, memory: talk && memoryWith(m.size, context, talk) };
}

type Up = { id: string; child: ChildProcess; url: string; key: string; sandboxed: boolean; log: string[] };

export type RuntimeOptions = { idleMs?: number; startMs?: number; engine?: () => Promise<string>; /** a program that runs the engine, for a scripted one */ via?: string; onEngine?: (done: number, total: number) => void };

/** Runs one local model at a time, starts it on the first question and stops it when it sits idle. */
export class LocalRuntime {
  private up: Up | null = null;
  private busy = 0;
  private turn: Promise<unknown> = Promise.resolve();
  private idle: NodeJS.Timeout | undefined;
  private readonly onExit = () => this.kill();

  constructor(
    readonly store: LocalStore,
    private readonly opts: RuntimeOptions = {},
  ) {
    process.once('exit', this.onExit);
  }

  /** The model loaded right now, if any. */
  get current(): { id: string; sandboxed: boolean } | null {
    return this.up ? { id: this.up.id, sandboxed: this.up.sandboxed } : null;
  }

  private runFile(pid = process.pid) {
    return join(this.store.dir, 'run', `${pid}.json`);
  }

  private kill() {
    clearTimeout(this.idle);
    const up = this.up;
    this.up = null;
    if (up && up.child.exitCode == null) up.child.kill('SIGKILL');
    rmSync(this.runFile(), { force: true });
  }

  async stop(): Promise<void> {
    const child = this.up?.child;
    const gone = child && child.exitCode == null && child.signalCode == null ? new Promise((r) => child.once('exit', r)) : null;
    this.kill();
    await gone;
  }

  /** Close once nothing is being answered. */
  async finish(): Promise<void> {
    await this.turn;
    while (this.busy) await new Promise((r) => setTimeout(r, 100));
    await this.close();
  }

  async close(): Promise<void> {
    process.removeListener('exit', this.onExit);
    await this.stop();
  }

  /** An engine whose parent was killed outright is still holding memory: stop it. */
  private async sweep(): Promise<void> {
    if (process.platform === 'win32') return;
    const dir = join(this.store.dir, 'run');
    for (const f of await readdir(dir).catch(() => [] as string[])) {
      const parent = Number(f.replace('.json', ''));
      if (!parent || parent === process.pid) continue;
      try {
        process.kill(parent, 0);
        continue;
      } catch (e) {
        if ((e as NodeJS.ErrnoException).code === 'EPERM') continue;
      }
      try {
        const { pid } = JSON.parse(await readFile(join(dir, f), 'utf8'));
        // The number may belong to something else by now: only stop it if it is our engine.
        const { stdout } = await run('ps', ['-o', 'command=', '-p', String(Number(pid))]);
        if (stdout.includes(join(this.store.dir, 'models'))) process.kill(Number(pid), 'SIGKILL');
      } catch {}
      await rm(join(dir, f), { force: true });
    }
  }

  /** Get the engine ready, so an installed model needs no internet at all. */
  async prepare(): Promise<void> {
    await (this.opts.engine ?? (() => engine(this.store, this.opts.onEngine)))();
  }

  private async start(m: Installed): Promise<Up> {
    await this.sweep();
    const exe = await (this.opts.engine ?? (() => engine(this.store, this.opts.onEngine)))();
    const { context } = await footprint(this.store, m);
    const port = await freePort();
    const key = randomBytes(24).toString('hex');
    const model = join(this.store.modelDir(m.id), m.files[0].name);
    const args = ['-m', model, '--alias', m.id, '--host', '127.0.0.1', '--port', String(port), '-c', String(context), '-np', '1', '--offline', '--no-ui', '--no-slots'];
    const sandboxed = process.platform === 'darwin' && existsSync(SANDBOX);
    // A clean environment: none of your keys, and no LLAMA_ setting that could change what it does.
    const env: NodeJS.ProcessEnv = { PATH: process.env.PATH, HOME: homedir(), TMPDIR: tmpdir(), LLAMA_API_KEY: key };
    for (const k of ['SystemRoot', 'TEMP', 'TMP', 'USERPROFILE', 'LOCALAPPDATA', 'LD_LIBRARY_PATH']) if (process.env[k]) env[k] = process.env[k];
    const [cmd, ...rest] = [...(sandboxed ? [SANDBOX, '-p', SANDBOX_PROFILE] : []), ...(this.opts.via ? [this.opts.via] : []), exe, ...args];
    let child: ChildProcess;
    try {
      child = spawn(cmd, rest, { env, stdio: ['ignore', 'ignore', 'pipe'], windowsHide: true });
    } catch (e) {
      throw new LocalError(`The engine could not start on this machine (${(e as NodeJS.ErrnoException).code ?? (e as Error).message}). If you set OFFLOCAL_LLAMA_SERVER, check that it is the right program.`, 500, 'start_failed');
    }
    const up: Up = { id: m.id, child, url: `http://127.0.0.1:${port}`, key, sandboxed, log: [] };
    this.up = up;
    let failed: Error | null = null;
    child.once('error', (e) => (failed = e));
    child.stderr!.on('data', (d: Buffer) => {
      up.log.push(...d.toString('utf8').split('\n').filter(Boolean));
      if (up.log.length > 40) up.log.splice(0, up.log.length - 40);
    });
    child.once('exit', () => {
      if (this.up === up) this.up = null;
    });
    await mkdir(join(this.store.dir, 'run'), { recursive: true, mode: 0o700 });
    await writeFile(this.runFile(), JSON.stringify({ pid: child.pid, id: m.id }), { mode: 0o600 });

    const until = Date.now() + (this.opts.startMs ?? 180_000);
    while (Date.now() < until) {
      if (failed || child.exitCode != null || child.signalCode != null) {
        this.kill();
        const why = up.log.filter((l) => /error|fail|unknown|unable/i.test(l)).at(-1) ?? up.log.at(-1) ?? (failed as Error | null)?.message ?? 'no reason given';
        throw new LocalError(`${m.id} could not start: ${why.trim().slice(0, 300)}`, 500, 'start_failed');
      }
      const ok = await fetch(`${up.url}/health`, { signal: AbortSignal.timeout(2_000) }).then(
        (r) => r.ok,
        () => false,
      );
      if (ok) return up;
      await new Promise((r) => setTimeout(r, 150));
    }
    this.kill();
    throw new LocalError(`${m.id} took too long to load. It may be too big for this machine.`, 504, 'start_timeout');
  }

  private ensure(id: string): Promise<Up> {
    const next = this.turn.then(async () => {
      if (this.up?.id === id) {
        this.busy++;
        return this.up;
      }
      if (this.busy) throw new LocalError(`${this.up?.id ?? 'Another model'} is still answering. Only one local model runs at a time.`, 409, 'busy');
      const m = await this.store.get(id);
      if (!m) throw new LocalError(`${PREFIX}${id} is not installed on this machine. Nothing was sent anywhere.`, 404, 'model_not_found');
      await this.stop();
      const up = await this.start(m);
      this.busy++;
      return up;
    });
    this.turn = next.catch(() => {});
    return next;
  }

  private done() {
    this.busy = Math.max(0, this.busy - 1);
    clearTimeout(this.idle);
    if (!this.busy) {
      this.idle = setTimeout(() => !this.busy && this.kill(), this.opts.idleMs ?? 10 * 60_000);
      this.idle.unref();
    }
  }

  /** Send an OpenAI chat request to a local model. `use` reads the answer; the model stays loaded until it is done. */
  async chat<T>(body: any, use: (res: Response) => Promise<T>, signal?: AbortSignal): Promise<T> {
    const id = String(body?.model ?? '').replace(new RegExp(`^${PREFIX}`), '');
    const up = await this.ensure(id);
    try {
      const res = await fetch(`${up.url}/v1/chat/completions`, {
        method: 'POST',
        headers: { 'content-type': 'application/json', authorization: `Bearer ${up.key}` },
        body: JSON.stringify({ ...body, model: id }),
        signal,
      }).catch(async (e) => {
        if (signal?.aborted) throw e;
        if (this.up === up) await this.stop(); // it is going down: the next question gets a fresh one
        throw new LocalError(`${id} stopped while answering. It may have run out of memory.`, 502, 'crashed');
      });
      if (!res.ok) {
        const e: any = await res.json().catch(() => null);
        throw new LocalError(String(e?.error?.message ?? `The local model answered ${res.status}.`).slice(0, 500), res.status, 'local_error');
      }
      return await use(res);
    } finally {
      this.done();
    }
  }
}
