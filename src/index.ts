#!/usr/bin/env node
import { StdioServerTransport } from '@modelcontextprotocol/sdk/server/stdio.js';
import { runCli } from './cli.js';
import { LocalRuntime } from './engine.js';
import { createApi, DEFAULT_PORT, listen } from './serve.js';
import { LocalStore } from './store.js';
import { createMcp, VERSION } from './tools.js';

function portFrom(args: string[]): number {
  const i = args.indexOf('--port');
  const v = i !== -1 ? args[i + 1] : (args.find((a) => a.startsWith('--port='))?.slice(7) ?? process.env.OFFLOCAL_PORT);
  if (v == null || v === '') return DEFAULT_PORT;
  const n = Number(v);
  if (!Number.isInteger(n) || n < 1 || n > 65535) throw new Error('--port should be a number from 1 to 65535');
  return n;
}

async function serve(store: LocalStore, args: string[]) {
  const port = portFrom(args);
  const models = await store.list();
  if (!models.length) throw new Error('Nothing is installed yet. Run: npx -y @offrouter/offlocal install qwen3.5-4b');
  await listen(createApi(new LocalRuntime(store)), port);
  console.error(`OffLocal is ready at http://127.0.0.1:${port}/v1`);
  console.error(`Models: ${models.map((m) => m.id).join(', ')}`);
  console.error('Point your app or coding agent here, with any text as the key. Ctrl+C to stop.');
}

async function mcp() {
  const runtime = new LocalRuntime(new LocalStore());
  await createMcp(runtime).connect(new StdioServerTransport());
  process.stdin.once('end', () => void runtime.finish()); // the app is gone: answer what is open, then unload
  console.error(`OffLocal ${VERSION} is running as an MCP server.`); // stdout belongs to the protocol
}

async function main() {
  const args = process.argv.slice(2);
  if (args[0] === '--version' || args[0] === '-v') return console.log(VERSION);
  if (args[0] === 'mcp') return mcp();
  return runCli(args, (store) => serve(store, args));
}

// Leave through exit, so a loaded model is stopped with us.
for (const s of ['SIGINT', 'SIGTERM', 'SIGHUP'] as const) process.once(s, () => process.exit(s === 'SIGINT' ? 130 : 143));

main().catch((e) => {
  console.error(`offlocal: ${(e as Error).message}`);
  process.exit(1);
});
