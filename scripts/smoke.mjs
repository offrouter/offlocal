// The real thing, end to end: install the smallest model, ask it something, and remove it again.
// Usage: npm run build && node scripts/smoke.mjs   (downloads about 660 MB into a temporary folder)
import { execFileSync } from 'node:child_process';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

process.env.OFFLOCAL_HOME ||= mkdtempSync(join(tmpdir(), 'offlocal-smoke-'));
const { LocalRuntime } = await import('../dist/engine.js');
const { LocalStore } = await import('../dist/store.js');
const cli = (...args) => execFileSync(process.execPath, ['dist/index.js', ...args], { stdio: 'inherit' });

cli('install', 'qwen3-0.6b', '--yes');
cli('list');
const runtime = new LocalRuntime(new LocalStore());
const answer = await runtime.chat({ model: 'qwen3-0.6b', messages: [{ role: 'user', content: 'What is the capital of Japan? One word. /no_think' }] }, (r) => r.json());
const text = answer.choices[0].message.content;
console.log(`${process.platform} ${process.arch} | sandboxed: ${runtime.current?.sandboxed} | ${text}`);
await runtime.close();
cli('remove', 'qwen3-0.6b');
rmSync(process.env.OFFLOCAL_HOME, { recursive: true, force: true });
if (!/tokyo/i.test(text)) process.exit(1);
