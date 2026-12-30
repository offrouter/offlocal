// An OpenAI-compatible address on this machine for apps and coding agents.
//
// There is no other server behind it. A request is answered by a model on this computer, or it fails.
import { createServer, type IncomingMessage, type Server, type ServerResponse } from 'node:http';
import type { LocalRuntime } from './engine.js';
import { LocalError } from './store.js';

export const DEFAULT_PORT = 7403;
const MAX_BODY = 32 * 1024 * 1024;
// Only a local client, by name: a web page that rebinds a DNS name to 127.0.0.1 must not reach us.
const LOCAL_HOST = /^(127\.0\.0\.1|localhost|\[::1\])(:\d+)?$/i;

const json = (res: ServerResponse, status: number, body: unknown) => res.writeHead(status, { 'content-type': 'application/json' }).end(JSON.stringify(body));
const fail = (res: ServerResponse, status: number, message: string, code: string) => json(res, status, { error: { message, type: status >= 500 ? 'api_error' : 'invalid_request_error', code } });

async function readBody(req: IncomingMessage): Promise<string> {
  const chunks: Buffer[] = [];
  let size = 0;
  for await (const c of req) {
    size += (c as Buffer).length;
    if (size > MAX_BODY) throw new LocalError('The request is too large.', 413, 'too_large');
    chunks.push(c as Buffer);
  }
  return Buffer.concat(chunks).toString('utf8');
}

export function createApi(runtime: LocalRuntime, log: (line: string) => void = (l) => console.error(l)): Server {
  return createServer(async (req, res) => {
    const path = new URL(req.url ?? '/', 'http://local').pathname.replace(/\/+$/, '').replace(/^\/v1(?=\/|$)/, '');
    try {
      if (!LOCAL_HOST.test(req.headers.host ?? '')) return fail(res, 403, 'OffLocal only answers apps on this computer.', 'not_local');
      // A web page on another site can't send JSON without asking first with OPTIONS, and we say no.
      if (req.method === 'OPTIONS') return fail(res, 403, 'Not available to web pages.', 'not_local');
      if (req.method === 'GET' && (path === '' || path === '/health')) return json(res, 200, { ok: true, local: true });
      if (req.method === 'GET' && path === '/models') {
        const data = (await runtime.store.list()).map((m) => ({ id: m.id, object: 'model', owned_by: 'this-computer', context_length: m.context }));
        return json(res, 200, { object: 'list', data });
      }
      if (req.method === 'POST' && path === '/chat/completions') {
        if (!/application\/json/i.test(req.headers['content-type'] ?? '')) return fail(res, 415, 'Send JSON.', 'unsupported_media_type');
        let body: any;
        try {
          body = JSON.parse(await readBody(req));
        } catch (e) {
          if (e instanceof LocalError) throw e;
          return fail(res, 400, 'The body is not valid JSON.', 'invalid_json');
        }
        if (!body || !Array.isArray(body.messages)) return fail(res, 400, '`messages` is required.', 'invalid_request');
        const started = Date.now();
        const gone = new AbortController();
        res.once('close', () => gone.abort());
        await runtime.chat(
          body,
          async (up) => {
            res.writeHead(200, { 'content-type': up.headers.get('content-type') ?? 'application/json', 'cache-control': 'no-cache' });
            for await (const part of up.body as unknown as AsyncIterable<Uint8Array>) res.write(part);
            res.end();
          },
          gone.signal,
        );
        log(`${body.model} · ${Date.now() - started} ms`);
        return;
      }
      return fail(res, 404, `OffLocal serves GET /v1/models and POST /v1/chat/completions, not ${req.method} ${req.url}.`, 'not_found');
    } catch (e) {
      const err = e as LocalError;
      if (res.destroyed) return log('The app hung up before the answer was done.');
      log(`error: ${err.message}`);
      if (res.headersSent) return void res.end();
      return void fail(res, err.status >= 400 ? err.status : 500, err.message || 'Something went wrong.', err.code ?? 'local_error');
    }
  });
}

export function listen(server: Server, port: number): Promise<void> {
  return new Promise((resolve, reject) => {
    server.once('error', (e: NodeJS.ErrnoException) => reject(e.code === 'EADDRINUSE' ? new Error(`Port ${port} is taken. Is OffLocal already running? Pick another with --port.`) : e));
    server.listen(port, '127.0.0.1', () => resolve());
  });
}
