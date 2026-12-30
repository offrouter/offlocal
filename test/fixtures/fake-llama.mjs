#!/usr/bin/env node
// Stands in for llama-server in tests: same address, key and answers, no model.
import { createServer } from 'node:http';
import { readFileSync } from 'node:fs';
import { connect } from 'node:net';
const arg = (n) => process.argv[process.argv.indexOf(n) + 1];
const model = readFileSync(arg('-m'), 'utf8');
if (model.includes('BROKEN')) {
  console.error('error: failed to load model');
  process.exit(1);
}
// Can this process reach another host? 192.0.2.1 is reserved for documentation: a sandbox refuses it at once.
const probe = () =>
  new Promise((r) => {
    const s = connect(80, '192.0.2.1');
    s.once('error', (e) => r(e.code));
    s.once('connect', () => r('connected'));
    setTimeout(() => (s.destroy(), r('no answer')), 400);
  });
createServer(async (req, res) => {
  if (req.url === '/health') return res.end('{"status":"ok"}');
  if (req.headers.authorization !== `Bearer ${process.env.LLAMA_API_KEY}`) return res.writeHead(401).end('{"error":{"message":"bad key"}}');
  let raw = '';
  for await (const c of req) raw += c;
  const body = JSON.parse(raw);
  const q = body.messages.at(-1).content;
  if (q === 'slow') await new Promise((r) => setTimeout(r, 600));
  if (q === 'crash') process.exit(1);
  const answer = q === 'env' ? Object.keys(process.env).join(',') : q === 'net' ? await probe() : q === 'args' ? process.argv.slice(2).join(' ') : `${body.model} heard: ${q}`;
  if (body.stream) {
    res.writeHead(200, { 'content-type': 'text/event-stream' });
    res.write(`data: ${JSON.stringify({ choices: [{ delta: { reasoning_content: 'hmm' } }] })}\n\n`);
    for (const w of answer.split(/(?= )/)) res.write(`data: ${JSON.stringify({ choices: [{ delta: { content: w } }] })}\n\n`);
    return res.end('data: [DONE]\n\n');
  }
  res.writeHead(200, { 'content-type': 'application/json' });
  res.end(JSON.stringify({ choices: [{ message: { role: 'assistant', content: answer }, finish_reason: 'stop' }], usage: { prompt_tokens: 3, completion_tokens: 4 } }));
}).listen(Number(arg('--port')), arg('--host'));
