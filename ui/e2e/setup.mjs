// The Engine & Model screen in a real headless browser against a small stand-in server: slow loads, loads that somebody else
// starts, a server that goes away behind a proxy (502). No gaudium binary, no model, no card.
//
//   node ui/e2e/setup.mjs [--chrome <binary>] [--shots <folder>] [--address local|public]
//
// Checks (exit status 0 when all pass): no choice in the screen posts anything but reads, nor changes the engine; the context set
// and the model's maximum are two numbers; the screen closes while a model loads and the header follows it; a load started
// elsewhere is named as such; after a load the button offers no second one; a 502 keeps the choices, says so in plain words and
// goes on by itself. All of it with and without the right to change the server (local network, public address).
import { spawn } from 'node:child_process';
import { createServer } from 'node:http';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, extname, join, normalize, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { attach, findChrome, launch, sleep } from './browser.mjs';

const UI = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const arg = (name) => { const i = process.argv.indexOf('--' + name); return i < 0 ? '' : process.argv[i + 1]; };
// each address in a process of its own, both at once
if (!arg('address')) {
  const run = (a) => new Promise((ok) => spawn(process.execPath, [...process.argv.slice(1), '--address', a], { stdio: 'inherit' }).on('close', ok));
  const codes = await Promise.all([run('local'), run('public')]);
  process.exit(codes.some(Boolean) ? 1 : 0);
}
const READS = ['setup', 'management', 'heads', 'context_limits'];
const profile = (id, more) => ({ id, path: `/models/${id}`, drafter: 'dflash2', draftPath: `/models/${id}-draft`, direct: true, embedding: false, fusion: false,
  taps: 7, disabled: 0, context: 262144, contextMax: 262144, modelMax: 262144, slots: 1, ...more });
const profiles = [profile('Alpha-12B-Direct'), profile('Glimmer-30B', { contextMax: 1048576, modelMax: 1048576 }),
  profile('Glimmer-30B-FP8', { contextMax: 1048576, modelMax: 1048576 }), profile('Glimmer-30B-Long', { direct: false, drafter: '' })];

const s = { trusted: true, away: false, state: 'ready', resident: profiles[0].id, target: '', load: null, posts: [], timer: null, streams: new Set() };
const engine = () => ({ type: 'engine', available: true, mock: true, state: s.state, resident: s.resident, switching_to: s.target || null, state_for_s: 1,
  load: s.load && { ...s.load, at: undefined, for_s: Math.round((Date.now() - s.load.at) / 1000) },
  models: profiles.map((p) => ({ id: p.id, state: 'parked', resident: s.state === 'ready' && p.id === s.resident, precision: p.id.includes('FP8') ? 'fp8' : 'bf16', n_ctx: p.context })) });
const hello = () => ({ type: 'hello', model: s.resident, state: s.state, n_ctx: 262144, precision: 'bf16', api: {} });
const publish = () => { for (const r of s.streams) for (const e of [hello(), engine()]) r.write(`data: ${JSON.stringify(e)}\n\n`); };
// a load of `ms` milliseconds
function begin(model, by, client, ms) {
  clearTimeout(s.timer);
  s.load = { model, by, client, active: true, error: '', at: Date.now() }; s.state = 'loading'; s.target = model; publish();
  s.timer = setTimeout(() => { s.load = { ...s.load, active: false, at: Date.now() }; s.state = 'ready'; s.resident = model; s.target = ''; publish(); }, ms);
}
let loadMs = 2500;
function goAway(on) { s.away = on; if (on) { for (const r of s.streams) r.destroy(); s.streams.clear(); } }

const server = createServer(async (req, res) => {
  const path = new URL(req.url, 'http://x').pathname;
  const json = (body, code = 200) => { res.writeHead(code, { 'Content-Type': 'application/json' }); res.end(JSON.stringify(body)); };
  const file = path === '/' ? 'index.html' : path.startsWith('/ui/') ? path.slice(4) || 'index.html' : '';
  if (s.away) { res.writeHead(502, { 'Content-Type': 'text/html' }); res.end('<html>502 Bad gateway</html>'); return; }
  if (file) {
    try {
      const data = readFileSync(join(UI, normalize('/' + file)));
      res.writeHead(200, { 'Content-Type': { '.js': 'text/javascript', '.mjs': 'text/javascript', '.css': 'text/css', '.html': 'text/html', '.svg': 'image/svg+xml' }[extname(file)] || 'application/octet-stream' });
      res.end(data);
    } catch { json({ error: { message: 'no such file' } }, 404); }
    return;
  }
  if (path === '/gaudium/events') { res.writeHead(200, { 'Content-Type': 'text/event-stream' }); s.streams.add(res); res.on('close', () => s.streams.delete(res)); publish(); return; }
  if (path === '/props') return json({ model_alias: s.resident, default_generation_settings: { n_ctx: 262144 } });
  if (path === '/gaudium/dfusion' && req.method === 'GET') return json({ enabled: false });
  if (path === '/gaudium/engine' && req.method === 'GET') return json(engine());
  let text = ''; for await (const c of req) text += c;
  const body = text ? JSON.parse(text) : {};
  if (path === '/tokenize' || path === '/gaudium/count_tokens') return json({ tokens: [], n_prompt_tokens: 1 });
  s.posts.push([path, body.action || '', body.model || '']);
  if (path !== '/gaudium/engine') return json({ error: { message: 'unexpected' } }, 400);
  if (body.action === 'setup') return json({ profiles, spareNic: 7, management: true, storage: true, instance: 1 });
  if (READS.includes(body.action) && !s.trusted) return json({ error: { message: 'Not allowed from this address.' } }, 403);
  if (body.action === 'management') return json({ ok: true, folders: ['/models/new'] });
  if (body.action === 'heads') return json({ heads: [{ name: 'one.dfusion', current: false, steps: 3, active: true, readonly: false }] });
  if (body.action === 'context_limits') { const p = profiles.find((x) => x.id === body.id); return json({ id: p.id, step: 4096, model: p.contextMax, stops: [65536, 262144, p.contextMax], fits: 262144, planned: true, reason: 'more needs 120 GiB of 95 GiB' }); }
  if (body.action === 'load') {
    if (s.load && s.load.active) return json({ error: { message: 'Engine busy.' } }, 409);
    begin(body.model, body.client ? 'screen' : 'program', body.client || '', loadMs);
    return json({ ok: true, message: 'loading', status: engine() });
  }
  return json({ error: { message: 'unexpected action' } }, 400);
});

await new Promise((ok) => server.listen(0, '127.0.0.1', ok));
const base = `http://127.0.0.1:${server.address().port}`;
const work = mkdtempSync(join(process.env.TMPDIR || tmpdir(), 'ui-setup-'));
const browser = launch(findChrome(arg('chrome')), join(work, 'profile'), ['--disable-gpu']);
let failed = 0;
try {
  const { cdp, sessionId, page } = await attach(browser);
  const errors = [];
  cdp.on((m) => { if (m.sessionId === sessionId && m.method === 'Runtime.exceptionThrown') errors.push(m.params.exceptionDetails.exception?.description || m.params.exceptionDetails.text); });
  for (const d of ['Runtime', 'Page', 'DOM']) await page.send(d + '.enable');
  const shot = async (name) => { if (arg('shots')) writeFileSync(join(arg('shots'), name + '.png'), Buffer.from((await page.send('Page.captureScreenshot', { format: 'png' })).data, 'base64')); };
  const ok = (cond, what) => { if (!cond) throw new Error(what); };
  const check = async (what, fn) => { try { await fn(); console.log('  ok   ' + what); } catch (e) { failed++; console.log(`  FAIL ${what}: ${e.message}`); await shot(`${arg('address')}-fail-${failed}`); } };
  const T = `(document.querySelector('.setup')?.textContent || '')`, PILL = `document.querySelector('.cardpill').textContent`;
  const BUTTON = `document.querySelector('.setup-load .btn.primary')`;
  const open = () => page.eval(`document.querySelector('.cardpill').click()`).then(() => page.until(`!!${BUTTON}`, 'the screen'));
  const shut = async () => { await page.eval(`document.querySelector('.dlg-close').click()`); await page.until(`!document.querySelector('.setup')`, 'the screen to close', 2000); };
  const change = (sel, value) => page.eval(`{ const x = ${sel}; x.value = ${JSON.stringify(value)}; x.dispatchEvent(new Event('change', { bubbles:true })); }`);
  const NAME = `document.querySelector('.setup-grid select')`;
  const visit = async () => {
    await page.send('Page.navigate', { url: base + '/' });
    try { await page.until(`${PILL}.includes('card ready')`, 'the page'); } catch (e) { throw new Error([e.message, ...errors].join('\n')); }
  };

  {
    const lan = arg('address') === 'local';
    const where = lan ? 'local network' : 'public address';
    s.trusted = lan; s.state = 'ready'; s.resident = profiles[0].id; s.load = null; s.target = ''; s.posts = []; loadMs = 1500;
    await visit(); await open();

    await check(`${where}: no choice in the screen loads or changes anything`, async () => {
      ok(await page.eval(`${BUTTON}.disabled && ${BUTTON}.textContent === 'Running now'`), 'nothing to load at first');
      await change(NAME, 'Glimmer-30B');
      await page.until(`${BUTTON}.textContent.includes('Load Glimmer')`, 'the load button');
      for (const [i, v] of [[1, 'FP8'], [1, 'BF16'], [2, 'Wave'], [2, 'Direct']]) await change(`document.querySelectorAll('.setup-grid select')[${i}]`, v);
      await change(`document.querySelector('.setup-draft select')`, 'None'); await change(`document.querySelector('.setup-draft select')`, 'DFlash2');
      await change(`document.querySelector('#path')`, '/models/Glimmer-30B-FP8');
      await page.eval(`document.querySelectorAll('.setup nav button')[1].click()`);
      await page.until(`!!document.querySelector('.setup-check input')`, 'the features');
      await page.eval(`document.querySelector('.setup-check input').click()`);
      await page.eval(`document.querySelectorAll('.setup nav button')[2].click()`);
      if (lan) { await page.until(`!document.querySelector('.setup-switch').disabled`, 'the DFusion switch'); await page.eval(`document.querySelector('.setup-switch').click()`); }
      await sleep(400);
      const other = s.posts.filter(([p, a]) => p !== '/gaudium/engine' || !READS.includes(a));
      ok(!other.length, `only reads, got ${JSON.stringify(other)}`);
      ok(s.load === null && s.resident === profiles[0].id && s.state === 'ready', 'the engine is as before');
      await page.eval(`document.querySelectorAll('.setup nav button')[0].click()`);
    });

    await check(`${where}: the context set and the model's maximum are two numbers`, async () => {
      const text = await page.until(`${T}.includes('own maximum is') && ${T}`, 'the maximum');
      ok(text.includes('Set to 262,144 tokens.') && text.includes('own maximum is 1,048,576 tokens'), text.slice(0, 400));
      const scale = await page.until(`(() => { const r = document.querySelector('.setup-context input[type=range]'); return Number(r.value) < Number(r.max) && r.max; })()`, 'a scale that goes on past the set size');
      ok(scale, 'scale');
      if (!lan) ok(text.includes('cannot be changed over this address') && await page.eval(`document.querySelector('.setup-context input[type=range]').disabled`), 'the reason beside the slider');
      await shot(`${lan ? 'lan' : 'public'}-choice`);
    });

    await check(`${where}: the screen closes while its model loads, and the header follows the load`, async () => {
      await visit(); await open(); s.posts = [];
      await change(NAME, 'Glimmer-30B');
      await page.until(`!${BUTTON}.disabled`, 'the button'); await page.eval(`${BUTTON}.click()`);
      await page.until(`${T}.includes('Loading Glimmer-30B') && ${T}.includes('started here')`, 'what loads, and that it was started here');
      await shot(`${lan ? 'lan' : 'public'}-loading`);
      await shut();
      ok((await page.eval(PILL)).includes('loading Glimmer-30B'), 'the header names the load');
      await page.until(`${PILL}.includes('card ready')`, 'the end of the load');
      await open();
      await page.until(`${BUTTON}.textContent === 'Running now' && ${BUTTON}.disabled && ${T}.includes('is running with these settings')`, 'the truth on the button');
      ok(s.posts.filter(([, a]) => a === 'load').length === 1, 'one load');
      await shot(`${lan ? 'lan' : 'public'}-running`);
    });

    await check(`${where}: a load started elsewhere is named as that, and the choice is kept`, async () => {
      begin(profiles[0].id, 'request', '', 2500);
      await page.until(`${T}.includes('Loading Alpha-12B-Direct') && ${T}.includes('not by this screen')`, 'who started it');
      await change(NAME, 'Glimmer-30B');
      await page.until(`${BUTTON}.textContent === 'Load Glimmer next' && !${BUTTON}.disabled`, 'the offer to load next');
      await shot(`${lan ? 'lan' : 'public'}-elsewhere`);
      await page.eval(`${BUTTON}.click()`);
      await page.until(`${T}.includes('The engine is busy with another load')`, 'the wait');
      await page.until(`${BUTTON}.textContent === 'Running now'`, 'the load after the wait');
      ok(s.resident === 'Glimmer-30B', s.resident);
    });

    await check(`${where}: a 502 keeps the choice, is said in plain words and ends by itself`, async () => {
      await change(NAME, 'Alpha-12B'); await page.until(`${BUTTON}.textContent.includes('Load Alpha')`, 'the button');
      goAway(true);
      await page.eval(`${BUTTON}.click()`);
      await page.until(`${T}.includes('The server is not reachable') && ${T}.includes('Waiting for the server')`, 'plain words');
      ok(!(await page.eval(`document.body.textContent`)).includes('HTTP 50'), 'no bare code');
      ok(await page.eval(`${NAME}.value`) === 'Alpha-12B', 'the choice is kept');
      await page.until(`${PILL}.includes('waiting to load') || ${PILL}.includes('not reachable')`, 'the header');
      await shot(`${lan ? 'lan' : 'public'}-away`);
      await shut();
      await sleep(4000);
      ok((await page.eval(PILL)).includes('server not reachable'), 'the header says it: ' + await page.eval(PILL));
      goAway(false);
      await page.until(`${PILL}.includes('card ready')`, 'the return');
      for (let i = 0; s.resident !== profiles[0].id && i < 80; i++) await sleep(100);
      ok(s.resident === profiles[0].id, 'loaded by itself after the return');
    });
  }
  await check(arg('address') + ': no script error', async () => ok(!errors.length, errors.join('\n')));
} finally {
  browser.kill(); clearTimeout(s.timer); goAway(true); server.close(); server.closeAllConnections();
  await sleep(300); rmSync(work, { recursive: true, force: true, maxRetries: 5 });
}
console.log(failed ? `${failed} failed` : `${arg('address')}: all checks passed`);
process.exit(failed ? 1 : 0);
