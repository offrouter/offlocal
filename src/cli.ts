// OffLocal from a terminal. No key, no account, no cost.
import { createInterface } from 'node:readline/promises';
import { gb, LocalError, LocalStore, PREFIX, SUGGESTED, type Plan, type Progress } from './store.js';
import { engine, footprint, LocalRuntime } from './engine.js';

export const HELP = `OffLocal: open models that run on your own computer. Free, no key, no account.

  offlocal search [words]      find a model (no words: a short list to start from)
  offlocal install <model>     download it, like qwen3.5-4b, owner/repo or owner/repo:Q4_K_M
  offlocal list                see what is installed
  offlocal chat <model>        talk to it here
  offlocal serve [--port n]    an OpenAI-compatible address for your apps and coding agents
  offlocal remove <model>      delete it and free the space
  offlocal mcp                 run as an MCP server, for Claude, Cursor and others

install options:  --yes (no questions)  --force (even if it looks too big for this computer)

Without installing OffLocal itself, put "npx -y @offrouter/offlocal" in place of "offlocal".
Searching and installing use Hugging Face, which sees what you look up and download.
Your chats stay on this computer.`;

const out = (s = ''): void => void process.stdout.write(s + '\n');
const bar = (label: string, done: number, total: number) => {
  const pct = total ? Math.min(100, Math.floor((done / total) * 100)) : 0;
  const line = `${label} ${String(pct).padStart(3)}%  ${gb(done)} of ${gb(total)}`;
  if (process.stderr.isTTY) process.stderr.write(`\r${line}   `);
  return pct;
};

export function describePlan(p: Plan, budget: number): string {
  return [
    `${p.id}  (${p.repo}, ${p.variant.quant})`,
    `  Download: ${gb(p.variant.size)}${p.variant.files.length > 1 ? ` in ${p.variant.files.length} files` : ''}, from Hugging Face`,
    `  Memory:   from ${gb(p.needBytes)} while running, more for long chats; this computer can spare about ${gb(budget)}${p.fits ? '' : '  <- TOO BIG'}`,
    `  License:  ${p.license ?? 'not stated, check the model page'}`,
  ].join('\n');
}

/** Read an OpenAI event stream from a local model, piece by piece. */
export async function readStream(body: AsyncIterable<Uint8Array>, on: (kind: 'text' | 'thinking', piece: string) => void): Promise<string> {
  const dec = new TextDecoder();
  let buf = '';
  let text = '';
  for await (const part of body) {
    buf += dec.decode(part, { stream: true });
    let nl: number;
    while ((nl = buf.indexOf('\n')) !== -1) {
      const line = buf.slice(0, nl).trim();
      buf = buf.slice(nl + 1);
      if (!line.startsWith('data:') || line === 'data: [DONE]') continue;
      const chunk = JSON.parse(line.slice(5));
      if (chunk.error) throw new LocalError(String(chunk.error.message ?? 'The local model stopped.'), 502);
      const d = chunk.choices?.[0]?.delta;
      if (d?.reasoning_content) on('thinking', d.reasoning_content);
      if (d?.content) {
        text += d.content;
        on('text', d.content);
      }
    }
  }
  return text;
}

async function chat(store: LocalStore, id: string) {
  if (!(await store.get(id))) throw new Error(`${id} is not installed. Run: npx -y @offrouter/offlocal install ${id}`);
  const runtime = new LocalRuntime(store, { onEngine: (d, t) => void bar('Setting up the engine (first time only)', d, t) });
  const rl = createInterface({ input: process.stdin, output: process.stdout });
  const messages: { role: string; content: string }[] = [];
  out(`${id}, on this computer. Nothing you type here is sent anywhere. Ctrl+C or /exit to leave, /new to start over.`);
  let open = true;
  const leave = new AbortController();
  rl.once('close', () => {
    open = false;
    leave.abort();
  });
  try {
    while (open) {
      const q = (await rl.question('\nYou: ').catch(() => '/exit')).trim();
      if (q === '/exit') break;
      if (q === '/new') {
        messages.length = 0;
        out('New chat.');
        continue;
      }
      if (!q) continue;
      messages.push({ role: 'user', content: q });
      if (!runtime.current) out('Loading the model…');
      try {
        let phase: 'start' | 'thinking' | 'text' = 'start';
        const text = await runtime.chat({ model: id, messages, stream: true }, (res) =>
          readStream(res.body as unknown as AsyncIterable<Uint8Array>, (kind, piece) => {
            if (kind !== phase) process.stdout.write(kind === 'thinking' ? '\n(thinking…)' : `\n${id}: `);
            phase = kind;
            if (kind === 'text') process.stdout.write(piece);
          }),
          leave.signal,
        );
        out();
        messages.push({ role: 'assistant', content: text });
      } catch (e) {
        messages.pop();
        if (open) out(`\n${(e as Error).message}`);
      }
    }
  } finally {
    rl.close();
    await runtime.close();
  }
}

export type Serve = (store: LocalStore) => Promise<void>;

export async function runCli(args: string[], serve: Serve): Promise<void> {
  const [cmd, ...rest] = args;
  const flags = rest.filter((a) => a.startsWith('-'));
  const words = rest.filter((a) => !a.startsWith('-'));
  const store = new LocalStore();
  const name = (words[0] ?? '').replace(new RegExp(`^${PREFIX}`), '');
  const needName = () => {
    if (!name) throw new Error(`Say which model, like: offlocal ${cmd} qwen3.5-4b`);
    return name;
  };

  if (!cmd || cmd === 'help' || cmd === '--help' || cmd === '-h') return out(HELP);

  if (cmd === 'search') {
    if (!words.length) {
      out('To start from:\n');
      for (const s of SUGGESTED) out(`  ${s.id.padEnd(14)} ${s.about}`);
      out('\nInstall one:  npx -y @offrouter/offlocal install qwen3.5-4b\nOr search all of Hugging Face:  offlocal search coder');
      return;
    }
    const found = await store.search(words.join(' '), 15);
    if (!found.length) return out('Nothing found. Try fewer words.');
    for (const m of found) out(`  ${m.repo.padEnd(58)} ${m.downloads.toLocaleString('en-US').padStart(12)} downloads${m.suggested ? `   (${m.suggested.id}, on our short list)` : ''}`);
    out('\nAnyone can publish on Hugging Face, and many downloads do not make a model safe. Prefer publishers you know.');
    return;
  }

  if (cmd === 'install') {
    const plan = await store.plan(needName());
    out(describePlan(plan, store.budget));
    if (!plan.fits && !flags.includes('--force')) throw new Error('This model is too big for this computer. Pick a smaller one, or add --force to try anyway.');
    if (!flags.includes('--yes') && !flags.includes('-y')) {
      if (!process.stdin.isTTY) throw new Error('Add --yes to install without being asked.');
      const rl = createInterface({ input: process.stdin, output: process.stdout });
      const a = (await rl.question('\nDownload it? (Y/n) ')).trim().toLowerCase();
      rl.close();
      if (a && !a.startsWith('y')) return out('Nothing was downloaded.');
    }
    // The engine first: once this command is done, nothing else needs the internet.
    await engine(store, (d, t) => void bar('Engine     ', d, t));
    if (process.stderr.isTTY) process.stderr.write('\n');
    let shown = -10;
    const m = await store.install(plan, (p: Progress) => {
      if (p.state === 'failed') return;
      const pct = bar(p.state === 'checking' ? 'Checking   ' : 'Downloading', p.done, p.total);
      if (!process.stderr.isTTY && pct >= shown + 10) process.stderr.write(`${(shown = pct)}%\n`);
    });
    const { context, memory } = await footprint(store, m);
    out(`\nInstalled ${m.id}, and its fingerprint matches. It works offline from here.`);
    out(`It has room for about ${Math.round((context * 0.75) / 1000)},000 words of conversation${memory ? `, and takes about ${gb(memory)} of memory while it runs` : ''}.`);
    out(`Talk to it:  npx -y @offrouter/offlocal chat ${m.id}`);
    return;
  }

  if (cmd === 'list') {
    const all = await store.list();
    if (!all.length) return out('Nothing installed yet. See: npx -y @offrouter/offlocal search');
    for (const m of all) out(`  ${m.id.padEnd(24)} ${gb(m.size).padStart(8)}  ${m.quant.padEnd(12)} ${m.repo}`);
    return;
  }

  if (cmd === 'remove') return out(`Removed ${needName()} and freed ${gb(await store.remove(name))}.`);
  if (cmd === 'chat') return chat(store, needName());
  if (cmd === 'serve') return serve(store);
  throw new Error(`Unknown command "${cmd}".\n\n${HELP}`);
}
