// OffLocal as MCP tools, so an agent can find, install and use a model on this machine.
import { McpServer } from '@modelcontextprotocol/sdk/server/mcp.js';
import { z } from 'zod';
import { gb, PREFIX, SUGGESTED } from './store.js';
import { describePlan } from './cli.js';
import type { LocalRuntime } from './engine.js';

export const VERSION = '0.1.0';

const text = (t: string) => ({ content: [{ type: 'text' as const, text: t }] });
const fail = (e: unknown) => ({ content: [{ type: 'text' as const, text: (e as Error).message }], isError: true });

export const INSTRUCTIONS =
  'OffLocal runs open models on this computer, free and without an account: local_search finds one, local_install downloads it (several GB: show the user the size and get their yes first), local_ask uses it, local_models shows what is here. No cloud model is involved in answering. You do see the question and the answer, because they pass through this chat, so do not tell the user a local_ask is hidden from you or your provider.';

export function createMcp(runtime: LocalRuntime): McpServer {
  const server = new McpServer({ name: 'offlocal', title: 'OffLocal', version: VERSION, websiteUrl: 'https://offrouter.org' }, { instructions: INSTRUCTIONS });
  const { store } = runtime;

  server.registerTool(
    'local_search',
    {
      title: 'Find a model to run locally',
      description: 'Find open models that can run on this computer. With no query it returns a short list to start from. With one it searches Hugging Face, which sees the search words.',
      inputSchema: { query: z.string().max(100).optional().describe('Words to look for, like "coder" or "gemma".') },
      annotations: { readOnlyHint: true, openWorldHint: true },
    },
    async ({ query }) => {
      try {
        if (!query?.trim()) return text(`This computer can spare about ${gb(store.budget)} of memory for a model.\n\n${SUGGESTED.map((s) => `${s.id} | ${s.repo} | ${s.about}`).join('\n')}`);
        const found = await store.search(query.trim());
        if (!found.length) return text('Nothing found. Try fewer words.');
        return text(`${found.map((m) => `${m.repo} | ${m.downloads.toLocaleString('en-US')} downloads${m.suggested ? ` | on the short list as ${m.suggested.id}` : ''}`).join('\n')}\n\nAnyone can publish on Hugging Face, and many downloads do not make a model safe. Prefer publishers the user knows.`);
      } catch (e) {
        return fail(e);
      }
    },
  );

  server.registerTool(
    'local_install',
    {
      title: 'Install a local model',
      description:
        'Download a model to this computer. The first call only shows its size, memory use and license. Ask the user, and call again with confirm: true to start. It downloads in the background while this server runs, resumes if interrupted, and is checked against its published SHA-256.',
      inputSchema: {
        model: z.string().min(1).max(200).describe('An id from local_search, like "qwen3.5-4b", or "owner/repo", or "owner/repo:Q4_K_M" for one version.'),
        confirm: z.boolean().optional().describe('true once the user has agreed to the download.'),
        force: z.boolean().optional().describe('Install even if it looks too big for this computer.'),
      },
      annotations: { readOnlyHint: false, destructiveHint: false, idempotentHint: true, openWorldHint: true },
    },
    async ({ model, confirm, force }) => {
      try {
        const plan = await store.plan(model);
        const about = describePlan(plan, store.budget);
        if (!plan.fits && !force) return text(`${about}\n\nThis is too big for this computer. Suggest a smaller one.`);
        const now = store.progress.get(plan.id);
        if (now && (now.state === 'downloading' || now.state === 'checking')) return text(`${plan.id} is already downloading: ${gb(now.done)} of ${gb(now.total)}.`);
        const have = await store.get(plan.id);
        if (have && have.quant === plan.variant.quant && have.revision === plan.revision) return text(`${plan.id} is already installed. Use it with local_ask.`);
        if (!confirm) return text(`${about}\n\nNothing has been downloaded. Ask the user, then call again with confirm: true.`);
        // The engine first: once the model is here, nothing else needs the internet. local_models reports how it went.
        store.progress.set(plan.id, { id: plan.id, done: 0, total: plan.variant.size, state: 'downloading' });
        runtime
          .prepare()
          .then(() => store.install(plan))
          .catch((e: Error) => store.progress.set(plan.id, { id: plan.id, done: 0, total: plan.variant.size, state: 'failed', error: e.message }));
        return text(`${about}\n\nDownloading in the background. Check on it with local_models. If this app closes, install it again later and it continues from there.`);
      } catch (e) {
        return fail(e);
      }
    },
  );

  server.registerTool(
    'local_models',
    {
      title: 'Local models here',
      description: 'List the models installed on this computer, which one is loaded, and how any download is going.',
      inputSchema: {},
      annotations: { readOnlyHint: true, openWorldHint: false },
    },
    async () => {
      const all = await store.list();
      const lines = all.map((m) => `${m.id} | ${gb(m.size)} | ${m.quant} | ${m.repo}${runtime.current?.id === m.id ? ' | loaded now' : ''}`);
      for (const p of store.progress.values()) {
        if (p.state === 'failed') lines.push(`${p.id} | download failed: ${p.error}`);
        else if (p.state !== 'ready') lines.push(`${p.id} | ${p.state}, ${gb(p.done)} of ${gb(p.total)}`);
      }
      return text(lines.length ? lines.join('\n') : 'Nothing is installed yet. Use local_search to find a model.');
    },
  );

  server.registerTool(
    'local_ask',
    {
      title: 'Ask a local model',
      description: 'Ask a model that runs on this computer. Free, no account, works offline, and no cloud model is involved. The question and answer are still visible in this chat. The first call loads the model, which can take a minute.',
      inputSchema: {
        model: z.string().min(1).describe('An installed model from local_models.'),
        prompt: z.string().min(1).describe('The user message.'),
        system: z.string().optional().describe('Optional system prompt.'),
        max_tokens: z.number().int().min(1).optional().describe('Cap on output tokens. Models that think first need a generous one.'),
        temperature: z.number().min(0).max(2).optional(),
      },
      annotations: { readOnlyHint: true, openWorldHint: false },
    },
    async ({ model, prompt, system, max_tokens, temperature }, extra) => {
      try {
        const started = Date.now();
        const messages = [...(system ? [{ role: 'system', content: system }] : []), { role: 'user', content: prompt }];
        const r: any = await runtime.chat({ model, messages, stream: false, max_tokens: max_tokens ?? 4096, ...(temperature == null ? {} : { temperature }) }, (res) => res.json(), extra?.signal);
        const c = r.choices?.[0];
        const answer = c?.message?.content || (c?.finish_reason === 'length' ? '(it ran out of tokens while thinking: raise max_tokens)' : '(the model returned no text)');
        const foot = [model.replace(PREFIX, ''), 'ran on this computer', `${r.usage?.prompt_tokens ?? '?'} in / ${r.usage?.completion_tokens ?? '?'} out tokens`, 'free', `${((Date.now() - started) / 1000).toFixed(1)} s`];
        if (runtime.current?.sandboxed) foot.push('its internet access was blocked by macOS');
        return text(`${answer}\n\n${foot.join(' · ')}`);
      } catch (e) {
        return fail(e);
      }
    },
  );

  server.registerTool(
    'local_remove',
    {
      title: 'Delete a local model',
      description: 'Delete an installed model, or a partly downloaded one, from this computer and free its space. Ask the user first.',
      inputSchema: { model: z.string().min(1).describe('An installed model from local_models.') },
      annotations: { readOnlyHint: false, destructiveHint: true, openWorldHint: false },
    },
    async ({ model }) => {
      try {
        const id = model.replace(PREFIX, '');
        if (runtime.current?.id === id) await runtime.stop();
        return text(`Removed ${id} and freed ${gb(await store.remove(id))}.`);
      } catch (e) {
        return fail(e);
      }
    },
  );

  return server;
}
