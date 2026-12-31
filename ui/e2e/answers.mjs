// Several answers to one message in a real headless browser, against a small stand-in server that streams the chunks of
// `/v1/chat/completions` with `n` as the real one writes them (server/prompt_run.rs). No gaudium binary, no model, no card.
//
//   node ui/e2e/answers.mjs [--chrome <binary>] [--shots <folder>]
//
// Checks (exit status 0 when all pass): one answer is the default and asks for no `n`; three answers stream interleaved into
// three branches that can be read while they are written; the chat goes on from the one on the screen; a reload keeps all of them;
// no tool runs before the chat goes on with the answer that asks for it, then only that one's, and the next request asks for one
// answer; Stop keeps what was written, also with a gap in the tool calls; ends that only the last event names reach every answer; the
// card's record is shown with the first answer alone; a refused request leaves one reply with the reason; the panel says what does not go together.
import { createServer } from 'node:http';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, extname, join, normalize, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { attach, findChrome, launch, sleep } from './browser.mjs';

const UI = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const arg = (name) => { const i = process.argv.indexOf('--' + name); return i < 0 ? '' : process.argv[i + 1]; };
const MODEL = 'Alpha-12B', MOST = 4;
const s = { chats: [], cut: 0, hold: false, events: new Set() };   // the bodies of the chat requests; how many streams the page closed; a stream that waits
const engine = { type: 'engine', available: true, state: 'ready', resident: MODEL, state_for_s: 1, models: [{ id: MODEL, state: 'ready', resident: true, precision: 'bf16', n_ctx: 32768 }] };
const hello = { type: 'hello', model: MODEL, state: 'ready', n_ctx: 32768, precision: 'bf16', api: {}, supports_inject: false };
const timings = (n) => ({ prompt_n: 20, cache_n: 0, prompt_ms: 9, predicted_n: n, predicted_ms: 10 * n, launches: n });

async function chat(body, res) {
  s.chats.push(body);
  const n = body.n || 1, seed = 100, asked = body.messages.at(-1);
  if (n > MOST) { res.writeHead(400, { 'Content-Type': 'application/json' }); res.end(JSON.stringify({ error: { message: `'n' = ${n} choices: this server returns 1 to ${MOST} choices per request (--max-choices)`, type: 'invalid_request_error', code: 400 } })); return; }
  res.writeHead(200, { 'Content-Type': 'text/event-stream' });
  let open = true; res.on('close', () => { if (open) { open = false; s.cut++; } });
  const say = (index, delta, more = {}, finish = null) => { if (open) res.write(`data: ${JSON.stringify({ id: `chatcmpl-${s.chats.length}`, object: 'chat.completion.chunk', model: MODEL, choices: [{ index, delta, finish_reason: finish }], ...more })}\n\n`); };
  const gap = /gap/.test(asked.content), bare = /bare/.test(asked.content);   // a second tool call without the first; ends and numbers in the last event alone
  const job = s.chats.length, publish = (e) => { for (const r of s.events) r.write(`data: ${JSON.stringify(e)}\n\n`); };
  publish({ type: 'request', id: `chatcmpl-${job}`, job, phase: 'decode' });
  const wantsTool = asked.role === 'user' && /tool/.test(asked.content);
  const words = (i) => (asked.role === 'tool' ? ['The', ' tool', ' said', ' so.'] : ['Answer', ` ${seed + i}`, ' is', ' here.']);
  for (let i = 0; i < n; i++) say(i, { role: 'assistant', content: '' });
  for (let i = 0; i < n; i++) say(i, { reasoning_content: `Thought ${seed + i}.` }, bare ? {} : { timings: timings(1) });
  publish({ type: 'live', job, record: { profile: { step_ms: 10, hbm: { gbps: 1234, read_gbps: 1000, write_gbps: 234 }, split_ms: { verify: 9, drafts: 0, readout: 1, other: 0 } } } });
  if (gap) say(1, { tool_calls: [{ index: 1, id: 'late', type: 'function', function: { name: 'get_datetime', arguments: '{' } }] });
  for (let k = 0; k < 4 && open; k++) {
    for (let i = n - 1; i >= 0; i--) if (!(wantsTool && i > 0)) say(i, { content: words(i)[k] }, bare ? {} : { timings: timings(k + 2) });
    if (k === 1) while (s.hold && open) await sleep(20);
    await sleep(30);
  }
  if (wantsTool) for (let i = 1; i < n; i++) say(i, { tool_calls: [{ index: 0, id: `call_${i}`, type: 'function', function: { name: 'get_datetime', arguments: '{}' } }] }, { timings: timings(5) });
  const finish = (i) => (bare && i === 1 ? 'length' : wantsTool && i > 0 ? 'tool_calls' : 'stop');
  if (!bare) for (let i = 0; i < n - 1; i++) say(i, {}, {}, finish(i));
  const details = { method: '0', sampling: { greedy: false, temperature: 0.7, seed }, ...(n > 1 ? { n, generations: n, choices: Array.from({ length: n }, (_, i) => ({ index: i, seed: seed + i, completion_tokens: 5, finish_reason: finish(i), prompt_ms: 9, reused_tokens: 0, decode_tok_s: 100 })) } : {}) };
  say(n - 1, {}, { usage: { prompt_tokens: 20, completion_tokens: 5 * n, total_tokens: 20 + 5 * n }, timings: timings(5), gaudium: details }, bare ? null : finish(n - 1));
  if (open) { open = false; res.end('data: [DONE]\n\n'); }
}

const server = createServer(async (req, res) => {
  const path = new URL(req.url, 'http://x').pathname;
  const json = (body, code = 200) => { res.writeHead(code, { 'Content-Type': 'application/json' }); res.end(JSON.stringify(body)); };
  const file = path === '/' ? 'index.html' : path.startsWith('/ui/') ? path.slice(4) || 'index.html' : '';
  if (file) {
    try {
      const data = readFileSync(join(UI, normalize('/' + file)));
      res.writeHead(200, { 'Content-Type': { '.js': 'text/javascript', '.mjs': 'text/javascript', '.css': 'text/css', '.html': 'text/html', '.svg': 'image/svg+xml' }[extname(file)] || 'application/octet-stream' });
      res.end(data);
    } catch { json({ error: { message: 'no such file' } }, 404); }
    return;
  }
  if (path === '/gaudium/events') { res.writeHead(200, { 'Content-Type': 'text/event-stream' }); for (const e of [hello, engine]) res.write(`data: ${JSON.stringify(e)}\n\n`); s.events.add(res); res.on('close', () => s.events.delete(res)); return; }
  if (path === '/props') return json({ model_alias: MODEL, max_choices: MOST, default_generation_settings: { n_ctx: 32768, params: { temperature: 0.7 } } });
  if (path === '/gaudium/engine') return json(engine);
  let text = ''; for await (const c of req) text += c;
  if (path === '/v1/chat/completions') return chat(JSON.parse(text), res);
  return json({ tokens: [], n_prompt_tokens: 1 });
});

await new Promise((ok) => server.listen(0, '127.0.0.1', ok));
const base = `http://127.0.0.1:${server.address().port}`;
const work = mkdtempSync(join(process.env.TMPDIR || tmpdir(), 'ui-answers-'));
const browser = launch(findChrome(arg('chrome')), join(work, 'profile'), ['--disable-gpu']);
let failed = 0;
try {
  const { cdp, sessionId, page } = await attach(browser);
  const errors = [];
  cdp.on((m) => { if (m.sessionId === sessionId && m.method === 'Runtime.exceptionThrown') errors.push(m.params.exceptionDetails.exception?.description || m.params.exceptionDetails.text); });
  for (const d of ['Runtime', 'Page', 'DOM']) await page.send(d + '.enable');
  const shot = async (name) => { if (arg('shots')) writeFileSync(join(arg('shots'), name + '.png'), Buffer.from((await page.send('Page.captureScreenshot', { format: 'png' })).data, 'base64')); };
  const same = (got, want, what) => { if (JSON.stringify(got) !== JSON.stringify(want)) throw new Error(`${what}: ${JSON.stringify(got)}, not ${JSON.stringify(want)}`); };
  const check = async (what, fn) => { try { await fn(); console.log('  ok   ' + what); } catch (e) { failed++; console.log(`  FAIL ${what}: ${e.message}`); await shot(`fail-${failed}`); s.hold = false; } };
  const LAST = `[...document.querySelectorAll('.msg.assistant')].at(-1)`;
  const branch = () => page.eval(`${LAST}.querySelector('.branch')?.textContent.trim() || ''`);
  const text = () => page.eval(`${LAST}.querySelector(':scope > .answer')?.textContent.trim() || ''`);
  const next = async (want) => { await page.eval(`${LAST}.querySelector('.branch [title="Next branch"]').click()`); await page.until(`${LAST}.querySelector('.branch')?.textContent.trim() === '${want}'`, `branch ${want}`, 3000); };
  const visit = async () => { await page.send('Page.navigate', { url: base + '/' }); await page.until(`document.querySelector('.cardpill')?.textContent.includes('card ready')`, 'the page'); };
  const newChat = () => page.eval(`document.querySelector('.topbar [aria-label="New chat"]').click()`).then(() => page.until(`!document.querySelector('.msg')`, 'an empty chat'));
  const set = async (values) => {
    await page.eval(`document.dispatchEvent(new KeyboardEvent('keydown', { key: ',', ctrlKey: true }))`);
    await page.until(`!!document.querySelector('[role=dialog]')`, 'the settings');
    if (!await page.eval(`!!document.querySelector('#s-answers')`)) await page.eval(`[...document.querySelectorAll('[role=dialog] button')].find((b) => b.textContent.trim() === 'Replies').click()`);
    await page.until(`!!document.querySelector('#s-answers')`, 'the replies panel');
    for (const [id, v] of values) { await page.eval(`{ const x = document.querySelector('#${id}'); x.value = '${v}'; x.dispatchEvent(new Event('input', { bubbles: true })); }`); await sleep(80); }
    const said = await page.eval(`(() => { const x = document.querySelector('#s-answers'); return { off: x.disabled, says: x.closest('.field').textContent }; })()`);
    await page.eval(`document.querySelector('#s-answers').scrollIntoView({ block: 'center' })`);
    await shot('panel-' + values.map((v) => v.join('-')).join('-'));
    await page.eval(`document.querySelector('.dlg-close').click()`);
    return said;
  };
  const LIVE = `document.querySelectorAll('.msg.assistant').length`;

  await visit();
  await check('one answer is the default and asks for no number', async () => {
    await page.send_message('Hi'); await page.idle();
    same([s.chats.at(-1).n, await branch(), await text()], [undefined, '', 'Answer 100 is here.'], 'the reply');
  });
  await check('three answers stream into three branches that can be read while they are written', async () => {
    const said = await set([['s-answers', '3']]);
    if (said.off || !/only after you continue with that answer/.test(said.says)) throw new Error(said.says);
    await newChat(); s.hold = true;
    await page.send_message('Hello there');
    await page.until(`${LIVE} === 1 && ${LAST}.querySelector('.branch')?.textContent.trim() === '1/3'`, 'the branches');
    await next('2/3'); await page.until(`${LAST}.textContent.includes('Answer 101')`, 'the second answer');
    if (await page.eval(`${LAST}.textContent.includes('Answer 100')`)) throw new Error('two answers in one branch');
    await shot('streaming'); s.hold = false; await page.idle();
    same([s.chats.at(-1).n, await branch(), await text()], [3, '2/3', 'Answer 101 is here.'], 'the second answer');
    await next('3/3'); same(await text(), 'Answer 102 is here.', 'the third answer');
    if (!await page.eval(`${LAST}.textContent.includes('tok/s')`)) throw new Error('no numbers under the third answer');
  });
  await check('the chat goes on from the answer on the screen, and a reload keeps all of them', async () => {
    await page.send_message('Go on'); await page.idle();
    same(s.chats.at(-1).messages.filter((m) => m.role !== 'system').map((m) => m.content), ['Hello there', 'Answer 102 is here.', 'Go on'], 'the messages sent');
    await sleep(700); await visit(); await page.until(`document.querySelectorAll('.msg.assistant').length === 2`, 'the chat');
    same(await page.eval(`[...document.querySelectorAll('.msg.assistant .branch')].map((b) => b.textContent.trim())`), ['3/3', '1/3'], 'the branches');
  });
  await check('no tool runs before the chat goes on with the answer that asks for it', async () => {
    await newChat(); const before = s.chats.length;
    await page.send_message('Use a tool'); await page.idle(); await sleep(300);
    same([s.chats.length - before, await page.eval(`document.querySelectorAll('.tool').length`), await branch()], [1, 0, '1/3'], 'after the answers');
    await next('2/3');
    if (!/not run yet/.test(await page.eval(`${LAST}.textContent`))) throw new Error('the waiting tool is not named');
    await shot('held');
    await sleep(700); await visit(); await page.until(`!!document.querySelector('.tool-ask.held .btn')`, 'the waiting tool after a reload');
    await page.eval(`document.querySelector('.tool-ask.held .btn').click()`);
    await page.until(`[...document.querySelectorAll('.tool-ask .btn.primary')].some((b) => b.textContent === 'Run')`, 'the question before the tool');
    same(s.chats.length - before, 1, 'requests before the tool was allowed');
    await page.eval(`[...document.querySelectorAll('.tool-ask .btn.primary')].find((b) => b.textContent === 'Run').click()`);
    await page.until(`${LAST}.textContent.includes('The tool said so.')`, 'the answer after the tool'); await page.idle();
    const body = s.chats.at(-1);
    same([s.chats.length - before, body.n, body.messages.filter((m) => m.role === 'tool').map((m) => m.tool_call_id), await branch()], [2, undefined, ['call_1'], '2/3'], 'the request after the tool');
    await next('3/3');
    if (!await page.eval(`!!document.querySelector('.tool-ask.held .btn')`)) throw new Error('the other answer does not wait any more');
  });
  await check('Stop keeps what every answer has', async () => {
    await newChat(); s.hold = true; const cut = s.cut;
    await page.send_message('Stop me');
    await page.until(`${LAST}?.textContent.includes('Answer 100')`, 'the first words');
    await page.eval(`document.querySelector('button.send[title^="Stop"]').click()`); await page.idle(); s.hold = false;
    for (let i = 0; s.cut === cut && i < 50; i++) await sleep(20);
    same([s.cut - cut, await branch(), await text()], [1, '1/3', 'Answer 100'], 'the first answer');
    await next('2/3'); same([await text(), await page.eval(`${LAST}.textContent.includes('Stopped.')`)], ['Answer 101', true], 'the second answer');
  });
  await check('Stop with a gap in the tool calls of one answer still saves all of them', async () => {
    await newChat(); s.hold = true;
    await page.send_message('Mind the gap');
    await page.until(`${LAST}?.textContent.includes('Answer 100')`, 'the first words');
    await page.eval(`document.querySelector('button.send[title^="Stop"]').click()`); await page.idle(); s.hold = false;
    await next('2/3'); same(await page.eval(`[${LAST}.querySelectorAll('.tool').length, ${LAST}.textContent.includes('Stopped.')]`), [1, true], 'the answer with the gap');
    await next('3/3'); same(await text(), 'Answer 102', 'the answer behind it');
  });
  await check('ends and numbers that only the last event names reach every answer', async () => {
    await newChat(); await page.send_message('A bare stream'); await page.idle();
    const seen = () => page.eval(`[!!${LAST}.querySelector('.err'), /Stopped at the token limit/.test(${LAST}.textContent), /5 tokens/.test(${LAST}.textContent)]`);
    same(await seen(), [false, false, true], 'the first answer'); await next('2/3'); same(await seen(), [false, true, true], 'the second answer');
  });
  await check('the record of the card is shown with the first answer alone', async () => {
    await newChat(); s.hold = true; await page.send_message('Measure');
    const READOUT = `(document.querySelector('.dock .ro-bars')?.textContent || '')`;
    await page.until(`${READOUT}.includes('1.23 TB/s')`, 'the live record of the first answer');
    await next('2/3'); await page.until(`${READOUT}.includes('measured with the first answer')`, 'the reason beside the second answer', 3000);
    s.hold = false; await page.idle();
    const past = async () => { await page.eval(`{ const b = ${LAST}.querySelector('.stats-line .more'); if (b.getAttribute('aria-expanded') !== 'true') b.click(); }`); await page.until(`!!${LAST}.querySelector('.ro-bars')`, 'the readout'); return page.eval(`${LAST}.querySelector('.ro-bars').textContent.includes('1.23 TB/s')`); };
    same(await past(), false, 'the second answer has the record'); await next('3/3'); same(await past(), false, 'the third answer has the record');
    await page.eval(`${LAST}.querySelector('.branch [title="Previous branch"]').click()`); await page.until(`${LAST}.querySelector('.branch').textContent.trim() === '2/3'`, 'the way back');
    await page.eval(`${LAST}.querySelector('.branch [title="Previous branch"]').click()`); await page.until(`${LAST}.querySelector('.branch').textContent.trim() === '1/3'`, 'the first answer');
    same(await past(), true, 'the first answer has the record');
  });
  await check('a number the server refuses is marked, and leaves one reply with the reason', async () => {
    const said = await set([['s-answers', '9']]);
    if (!/whole number from 1 to 4/.test(said.says)) throw new Error(said.says);
    await newChat(); await page.send_message('Too many'); await page.idle();
    same([await branch(), await page.eval(`/1 to 4 choices per request/.test(${LAST}.textContent)`)], ['', true], 'the reply');
  });
  await check('with a longest thinking the panel says why there is one answer', async () => {
    const said = await set([['s-answers', '3'], ['s-thinking_budget', '64']]);
    if (!said.off || !/Not together with “Longest thinking”/.test(said.says)) throw new Error(said.says);
    await newChat(); await page.send_message('One'); await page.idle();
    same([s.chats.at(-1).n, s.chats.at(-1).thinking_budget_tokens, await branch()], [undefined, 64, ''], 'the request');
  });
  await check('no script error on the page', async () => same(errors, [], 'errors'));
} catch (e) { failed++; console.error(e); } finally {
  browser.kill(); server.closeAllConnections(); server.close(); await sleep(300);
  rmSync(work, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 });
}
console.log(failed ? `${failed} failed` : 'all passed');
process.exit(failed ? 1 : 0);
