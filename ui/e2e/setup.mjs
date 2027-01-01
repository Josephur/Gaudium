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
const READS = ['setup', 'management', 'heads', 'context_limits', 'load_options'];
const profile = (id, more = {}) => {
  const drafter = more.drafter !== undefined ? more.drafter : 'dflash2';
  const views = drafter ? 7 : 5;
  return { id, path: `/models/${id}`, drafter, draftPath: `/models/${id}-draft`, direct: true, embedding: false, fusion: false,
    taps: 7, disabled: 0, tapWhy: [null, null, null], views, viewsOn: 0, viewsStart: 0,
    viewWhy: [null, drafter ? null : 'This model is loaded without a drafter.', null],
    context: 262144, contextMax: 262144, modelMax: 262144, slots: 1, slotsSet: null, imagesSet: null, keptStart: 'auto', keptSet: null, pleSet: null, draftsStart: 'auto', draftsSet: null, formats: { weights: id.includes('FP8') ? 'fp8' : 'bf16', values: 'bf16' },
    formatsLabel: 'BF16 cache', formatsChanged: false, formatsLost: null, ...more };
};
const profiles = [profile('Alpha-12B-Direct'), profile('Glimmer-30B', { contextMax: 1048576, modelMax: 1048576 }),
  profile('Glimmer-30B-FP8', { contextMax: 1048576, modelMax: 1048576 }), profile('Glimmer-30B-Long', { direct: false, drafter: '', formats: null, formatsLabel: null })];
// What a model can be loaded in, as the server describes it: weights that belong to two served names, values that can be FP8 only
// beside FP8 weights, one format that is not built and one that is not possible.
function describe(p, asked) {
  const now = asked || p.formats, twin = profiles.some((x) => x.id === p.id.replace('-FP8', '') + '-FP8');
  const to = (weights, values) => ({ state: 'ok', why: null, also: values === now.values ? [] : ['values ' + values.toUpperCase()], formats: { weights, values },
    entry: twin ? p.id.replace('-FP8', '') + (weights === 'fp8' ? '-FP8' : '') : p.id });
  const grey = (state, why, issue) => ({ state, why, issue });
  const bytes = (now.weights === 'fp8' ? 40 : 70) * 2 ** 30;
  return { id: p.id, formats: now, set: p.formats, changed: false, label: `${now.weights.toUpperCase()} weights, ${now.values.toUpperCase()} values`, limit: 95 * 2 ** 30,
    plan: { bytes, refused: null, images: null }, untested: now.values === 'fp8' ? 'No card run of this combination is on record for this model family.' : null,
    parts: [{ key: 'weights', label: 'Weights', note: 'The matrices of the layers.', value: now.weights, options: [
      { value: 'bf16', label: 'BF16', detail: '', ...to('bf16', 'bf16') },
      { value: 'fp8', label: 'FP8', detail: '', ...(twin ? to('fp8', now.values) : grey('never', 'FP8 needs a table of scales, and it is not on this machine.')) },
      { value: 'low', label: 'Low-bit file', detail: '', ...grey('later', 'It runs on the old engine only.', 447) }] },
    { key: 'values', label: 'Cache: values', value: now.values, options: [
      { value: 'bf16', label: 'BF16', detail: '', ...to(now.weights, 'bf16') },
      { value: 'fp8', label: 'FP8', detail: '', ...(now.weights === 'fp8' ? { ...to('fp8', 'fp8'), also: [] } : grey('later', 'FP8 values need FP8 weights so far.', 447)) }] }] };
}

// The slots and the images of that answer: started with one slot and no images; 6 slots fit, 4 with images on the card.
function room(p, asked) {
  const slotsNow = asked.slots ?? p.slots;
  const images = asked.images === undefined ? p.imagesSet : asked.images, fits = images === 'on' ? 4 : 6;
  const kept = asked.kept === undefined ? p.keptSet : asked.kept, ple = asked.ple === undefined ? p.pleSet : asked.ple;
  const drafts = asked.drafts === undefined ? p.draftsSet : asked.drafts;
  const full = slotsNow > 4 ? 'the images need 1.20 GiB more than the card has left' : null;
  const keptFits = images === 'on' ? 4 : 8;
  const draftMax = !p.drafter || slotsNow > 1 ? 0 : 15;
  const draftReason = !p.drafter ? 'This model has no drafter selected.' : slotsNow > 1 ? `With ${slotsNow} slots this model runs without a drafter.` : null;
  const draftRefused = drafts && drafts !== 'auto' && drafts !== 'off' && (!draftMax || Number(String(drafts).replace(/^max:/, '')) > draftMax)
    ? (draftMax ? `must be 1 to ${draftMax}, got ${drafts}` : 'this model is loaded without a drafter') : null;
  return { slots: { value: asked.slots === undefined ? p.slotsSet : asked.slots, start: 1, most: 64, fits, reason: `${fits + 1} slots need 98.20 GiB of 95.00 GiB` },
    draftTokens: { value: drafts ?? null, start: p.draftsStart || 'auto', max: draftMax, drafter: draftMax ? p.drafter : null, widths: draftMax ? [15] : [], sampled: false, lookup: null, reason: draftReason, refused: draftRefused },
    vision: p.id.startsWith('Glimmer') ? { start: 'off', value: images, options: [null, 'on', 'host', 'off'].map((value) => ({ value, refused: value === 'on' ? full : null })) } : null,
    kept: { value: kept, start: 'auto', default: 8, most: 16, fits: keptFits, auto: Math.min(8, keptFits) },
    ple: p.id.startsWith('Alpha') ? { start: 'auto', value: ple, bytes: 11 * 2 ** 30, options: [null, 'auto', 'ram', 'nvme', 'hbm'].map((value) => ({ value, refused: value === 'hbm' ? '--ple-tier HBM placement is not supported on Direct Qwen4' : null })) } : null,
    cacheRam: { budget: 16 * 2 ** 30, used: 2 * 2 ** 30, entries: 3, named: false } };
}

const s = { trusted: true, mock: false, instance: 1, away: false, state: 'ready', resident: profiles[0].id, target: '', load: null, posts: [], timer: null, streams: new Set(), stops: null, asked: 0, long: 0 };
const engine = () => ({ type: 'engine', available: true, mock: s.mock, state: s.state, resident: s.resident, switching_to: s.target || null, state_for_s: 1,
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

// A restart as the server does it: it says that it stops, for a while or until it was asked `s.long` times; then the port is closed; then
// the next one is there.
async function restart(change, id, client) {
  s.asked = 0; s.stops = { at: Date.now(), asks: s.long }; s.long = 0;
  for (let i = 0; s.stops.asks ? s.asked < s.stops.asks : i < 12; i++) await sleep(100);
  const { port } = server.address();
  s.stops = null; s.streams.clear(); server.closeAllConnections(); await new Promise((ok) => { server.close(ok); server.closeAllConnections(); });
  await sleep(1200);
  change(); s.instance++; s.state = 'parked'; s.load = null; begin(id, 'screen', client, loadMs);   // (it loads the model of the change by itself)
  await new Promise((ok) => server.listen(port, '127.0.0.1', ok));
}

const server = createServer(async (req, res) => {
  const path = new URL(req.url, 'http://x').pathname;
  const json = (body, code = 200) => { res.writeHead(code, { 'Content-Type': 'application/json' }); res.end(JSON.stringify(body)); };
  const file = path === '/' ? 'index.html' : path.startsWith('/ui/') ? path.slice(4) || 'index.html' : '';
  if (s.stops) {   // as the server stops (server/mod.rs): it still answers, /health says what it waits for, everything else is refused
    if (path === '/gaudium/engine') s.asked++;
    const waited = s.stops.asks ? Math.round(s.asked * 1.5) : Math.round((Date.now() - s.stops.at) / 1000);
    return json(path === '/health' ? { status: 'stopping', reason: 'card_closing', waited_s: waited, limit_s: 320, error: { message: 'the server was asked to stop and waits until its worker has closed the card', type: 'server_error', code: 503 } }
      : { error: { message: 'the server is stopping', type: 'server_error', code: 503 } }, 503);
  }
  if (path === '/health') return json({ status: 'ok' });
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
  if (body.action === 'setup') {
    const entries = s.mock ? profiles.map(p => ({ ...p, direct: false, formats: null, formatsLabel: null })) : profiles;
    return json({ profiles: entries, spareNic: 7, management: true, storage: true, instance: s.instance });
  }
  if (READS.includes(body.action) && !s.trusted) return json({ error: { message: 'Not allowed from this address.' } }, 403);
  if (body.action === 'management') return json({ ok: true, folders: ['/models/new'] });
  if (body.action === 'heads') return json({ heads: [{ name: 'one.dfusion', current: false, steps: 3, active: true, readonly: false }] });
  if (body.action === 'load_options') { const p = profiles.find((x) => x.id === body.id); return json({ ...describe(p, body.formats), ...room(p, body) }); }
  if (body.action === 'set_formats') { // the server restarts with the choice
    json({ restarting: true, notice: null });
    restart(() => { if (s.refuse) s.refuse = false; else profiles.find((x) => x.id === body.id).formats = body.formats; }, body.id, body.client || '');   // (`refuse`: once it cannot start with it)
    return;
  }
  if (body.action === 'set_context') {
    json({ restarting: true, notice: null }); s.sent = body;
    restart(() => Object.assign(profiles.find((x) => x.id === body.id), { context: body.context, slots: body.slots ?? 1, slotsSet: body.slots ?? null, imagesSet: body.images ?? null, keptSet: body.kept ?? null, pleSet: body.ple ?? null, draftsSet: body.drafts ?? null }), body.id, body.client || '');
    return;
  }
  if (body.action === 'context_limits') { const p = profiles.find((x) => x.id === body.id); return json({ id: p.id, step: 4096, model: p.contextMax, stops: [65536, 262144, p.contextMax], fits: 262144, planned: true, reason: 'more needs 120 GiB of 95 GiB' }); }
  if (body.action === 'load') {
    if (s.load && s.load.active) return json({ error: { message: 'Engine busy.' } }, 409);
    const p = profiles.find((x) => x.id === body.model);
    if (p && body.disabled_taps !== undefined) p.disabled = body.disabled_taps & p.taps;
    if (p && body.live_views !== undefined) p.viewsOn = body.live_views & p.views;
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
  const BACKEND = `document.querySelectorAll('.setup-grid select')[1]`;
  const FORMAT = (part, label) => `[...(document.querySelector('[aria-labelledby=format-${part}]')?.querySelectorAll('button') || [])].find((b) => b.querySelector('b').textContent === '${label}')`;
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
      if (lan) {
        await page.until(`!!${FORMAT('weights', 'FP8')} && !document.querySelector('.formats[aria-busy=true]')`, 'the formats');
        await page.eval(`${FORMAT('weights', 'FP8')}.click()`);
        await page.until(`${FORMAT('weights', 'FP8')}.getAttribute('aria-checked') === 'true' && !document.querySelector('.formats[aria-busy=true]')`, 'the FP8 name of the model');
        await page.eval(`${FORMAT('weights', 'BF16')}.click()`);
        await page.until(`${FORMAT('weights', 'BF16')}.getAttribute('aria-checked') === 'true'`, 'back to BF16');
      } else for (const v of ['FP8', 'BF16']) await change(`document.querySelectorAll('.setup-grid select')[2]`, v);
      for (const v of ['Server', 'Direct']) {
        await change(BACKEND, v);
        ok(await page.eval(`${BACKEND}.value`) === v, `the backend is ${v}`);
      }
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
      await page.until(`${BUTTON}.textContent === 'Load Glimmer-30B next' && !${BUTTON}.disabled`, 'the offer to load next');
      await shot(`${lan ? 'lan' : 'public'}-elsewhere`);
      await page.eval(`${BUTTON}.click()`);
      await page.until(`${T}.includes('The engine is busy with another load')`, 'the wait');
      await page.until(`${BUTTON}.textContent === 'Running now'`, 'the load after the wait');
      ok(s.resident === 'Glimmer-30B', s.resident);
    });

    if (lan) await check(`${where}: a context change says that formats which were not loaded are dropped`, async () => {
      profiles[0].formatsLost = 'The drafter is gone.'; await visit(); await open(); await change(NAME, 'Alpha-12B');
      await page.until(`${T}.includes('were not loaded: The drafter is gone.') && !document.querySelector('#setup-context').disabled`, 'the reason');
      ok(!(await page.eval(T)).includes('are dropped with this change'), 'nothing is dropped yet');
      await page.eval(`{ const x = document.querySelector('.setup-context input[type=range]'); x.value = x.min; x.dispatchEvent(new Event('input', { bubbles:true })); x.dispatchEvent(new Event('change', { bubbles:true })); }`);
      await page.until(`${T}.includes('The formats chosen earlier are dropped with this change.')`, 'the warning');
      profiles[0].formatsLost = null; await visit(); await open();
    });

    if (lan) await check(`${where}: every format is on the screen, grey ones say why, and a choice restarts the server once`, async () => {
      const settled = `!document.querySelector('.formats[aria-busy=true]')`;
      await change(NAME, 'Glimmer-30B'); await page.until(`!!${FORMAT('values', 'FP8')} && ${settled}`, 'the formats');
      ok(await page.eval(`${FORMAT('values', 'FP8')}.textContent.includes('Not built yet') && ${FORMAT('values', 'FP8')}.textContent.includes('#447')`), 'open work is named with its issue');
      await page.eval(`${FORMAT('values', 'FP8')}.click()`);
      await page.until(`${T}.includes('FP8 values need FP8 weights so far. (issue #447)')`, 'the reason after a tap');
      ok(await page.eval(`${FORMAT('values', 'FP8')}.getAttribute('aria-checked') === 'false' && ${BUTTON}.disabled`), 'a grey one is never chosen');
      await page.eval(`${FORMAT('weights', 'FP8')}.click()`); await page.until(`${FORMAT('weights', 'FP8')}.getAttribute('aria-checked') === 'true' && ${settled}`, 'FP8 weights');
      await page.eval(`${FORMAT('values', 'FP8')}.click()`); await page.until(`${FORMAT('values', 'FP8')}.getAttribute('aria-checked') === 'true' && ${settled}`, 'FP8 values');
      const said = await page.eval(T);
      ok(said.includes('Needs 40.0 GiB of card memory of the 95.0 GiB') && said.includes('No card run of this') && said.includes('New formats restart'), said.slice(0, 900));
      await shot('lan-formats');
      s.posts = [];
      await page.until(`${BUTTON}.textContent === 'Restart and load' && !${BUTTON}.disabled`, 'the button'); await page.eval(`${BUTTON}.click()`);
      await page.until(`${BUTTON}.textContent === 'Running now'`, 'the load after the restart');
      ok(JSON.stringify(s.posts.filter(([, a]) => !READS.includes(a)).map(([, a, m]) => [a, m])) === '[["set_formats",""]]', JSON.stringify(s.posts));
      ok(profiles[2].formats.values === 'fp8', 'the choice arrived');
      await page.until(settled, 'the formats after the restart'); await sleep(200); await page.until(settled, 'the formats after the restart');
      await page.eval(`${FORMAT('values', 'BF16')}.click()`);
      s.refuse = true; await page.until(`${BUTTON}.textContent === 'Restart and load' && !${BUTTON}.disabled`, 'the button again'); await page.eval(`${BUTTON}.click()`);
      await page.until(`(document.querySelector('.setup-say')?.textContent || '').includes('could not start with these formats')`, 'that it failed');
      ok(await page.eval(`(() => { const a = document.querySelector('.setup-say').getBoundingClientRect(), b = document.querySelector('.setup').closest('dialog,.dlg,.dlg-body')?.getBoundingClientRect() || { top: 0, bottom: innerHeight };
        const x = document.elementFromPoint(a.left + 8, a.top + 8); return a.height > 0 && a.top >= b.top && a.bottom <= b.bottom + 1 && !!x?.closest('.setup-say'); })()`), 'the reason is in sight without scrolling');
      await shot('lan-refused');
    });
    if (lan) await check(`${where}: a server that takes minutes to stop is waited for, and the screen says what it waits for`, async () => {
      // (the pauses of the page run 50 times as fast from here on, and are added up: this is about five minutes of its time)
      await page.eval(`{ const t = window.setTimeout; window.slept = 0; window.setTimeout = (f, ms, ...a) => t(f, ms >= 1000 ? (window.slept += ms, ms / 50) : ms, ...a); }`);
      s.long = 200; s.posts = [];
      await page.until(`${BUTTON}.textContent === 'Restart and load' && !${BUTTON}.disabled`, 'the button'); await page.eval(`${BUTTON}.click()`);
      await page.until(`/The server was asked to stop and waits until its worker has closed the card\\. Glimmer-30B\\S* loads as soon as the next one is up\\.\\s*[1-9]\\d\\d s so far, at most 320 s/.test(document.querySelector('.setup-say')?.textContent || '')`, 'what the server waits for, after more than 100 s', 60000);
      ok(await page.eval(`${BUTTON}.textContent === 'Waiting…' && !${T}.includes('It is restarting or down')`), 'the button waits, and nothing says that the server is down'); await shot('lan-stopping');
      await page.until(`${BUTTON}.textContent === 'Running now'`, 'the load after the long stop', 60000);
      ok(await page.eval('window.slept') > 240000, 'minutes: ' + await page.eval('window.slept'));
      ok(!(await page.eval(T)).includes('was asked to stop'), 'the wait is over on the screen too');
      ok(!s.posts.some(([, a]) => a === 'load'), JSON.stringify(s.posts)); ok(profiles[2].formats.values === 'bf16', 'the choice arrived');
    });
    else await check(`${where}: without the right to change it, the screen says what is loaded and why it is fixed`, async () => {
      const said = await page.eval(T);
      ok(said.includes('Loads BF16 cache.') && said.includes('formats cannot be changed over this address') && !(await page.eval(`!!document.querySelector('.formats')`)), said.slice(0, 600));
    });

    if (lan) await check(`${where}: slots and images are chosen beside the context, and one restart loads them`, async () => {
      const settled = `!document.querySelector('.formats[aria-busy=true]') && !document.querySelector('.setup-room[aria-busy=true]')`, before = await page.eval(`${NAME}.value`);
      const slots = (n) => page.eval(`{ const x = document.querySelector('#setup-slots'); x.value = ${JSON.stringify(n)}; x.dispatchEvent(new Event('input', { bubbles:true })); }`);
      const ready = (what) => page.until(`${BUTTON}.textContent === 'Restart and load' && !${BUTTON}.disabled`, what), stuck = (what) => page.until(`${BUTTON}.disabled && ${settled} && ${T}.includes(${JSON.stringify(what)})`, what);
      await visit(); await open(); await change(NAME, 'Alpha-12B'); await page.until(`!!document.querySelector('#setup-slots') && ${settled}`, 'the slots');
      ok(!(await page.eval(`!!${FORMAT('images', 'On')}`)), 'no images are offered for a model without them');
      await change(NAME, 'Glimmer-30B'); await page.until(`!!${FORMAT('images', 'On')} && ${settled}`, 'the images');
      ok((await page.eval(T)).includes('One reply at a time, with all 262,144 tokens.') && (await page.eval(T)).includes('Default draft tokens'), 'what one slot and default draft tokens mean');
      s.posts = [];
      await change('document.querySelector("#setup-drafts")', '7'); await ready('seven default draft tokens');
      await slots('4'); await stuck('Draft tokens: this model is loaded without a drafter');
      await change('document.querySelector("#setup-drafts")', ''); await ready('four slots after clearing default draft tokens');
      await slots('4'); await ready('four slots'); ok((await page.eval(T)).includes('Up to 4 replies at once, 65,536 tokens for each.'), 'what four slots mean');
      await slots('9'); await stuck('At most 6 slots fit with the current settings.');
      await slots('0'); await stuck('Enter a whole number of slots, 1 or more.');
      await slots('6'); await page.until(`${FORMAT('images', 'On')}.textContent.includes('Not with these settings') && ${settled}`, 'images on the card do not fit beside six slots');
      await page.eval(`${FORMAT('images', 'On')}.click()`); await page.until(`${T}.includes('the images need 1.20 GiB more')`, 'the reason after a tap');
      ok(await page.eval(`${FORMAT('images', 'On')}.getAttribute('aria-checked') === 'false'`), 'a refused one is not chosen');
      await slots('3'); await page.until(`!${FORMAT('images', 'On')}.textContent.includes('Not with') && ${settled}`, 'room for them beside three');
      await page.eval(`${FORMAT('images', 'On')}.click()`); await page.until(`${FORMAT('images', 'On')}.getAttribute('aria-checked') === 'true' && ${settled}`, 'images on');
      await page.eval(`document.querySelector('.setup-room').scrollIntoView({ block:'center' })`); await shot('lan-room');
      // on a phone, in the dark: all of it stays within the width
      await page.send('Emulation.setDeviceMetricsOverride', { width: 390, height: 844, deviceScaleFactor: 1, mobile: true });
      await page.send('Emulation.setEmulatedMedia', { features: [{ name: 'prefers-color-scheme', value: 'dark' }] });
      await page.eval(`document.querySelector('.setup-room').scrollIntoView({ block:'center' })`); await sleep(200); await shot('lan-room-phone');
      ok(await page.eval(`[...document.querySelectorAll('.setup-room *')].every((x) => x.getBoundingClientRect().right <= innerWidth)`), 'nothing is cut off at 390 px');
      await page.send('Emulation.clearDeviceMetricsOverride'); await page.send('Emulation.setEmulatedMedia', { features: [] });
      ok(!s.posts.some(([, a]) => !READS.includes(a)), 'nothing is changed before the button');
      await ready('the button'); await page.eval(`${BUTTON}.click()`); await page.until(`${BUTTON}.textContent === 'Running now'`, 'the load after the restart');
      ok(JSON.stringify([s.sent.slots, s.sent.images, s.sent.context, 'formats' in s.sent]) === '[3,"on",262144,false]', JSON.stringify(s.sent));
      // back to what the server was started with: said as that, not as a number
      await page.until(`!!${FORMAT('images', 'As started')} && ${settled} && ${T}.includes('Started with 1.')`, 'the start');
      await slots('1'); await page.eval(`${FORMAT('images', 'As started')}.click()`); await page.until(`${FORMAT('images', 'As started')}.getAttribute('aria-checked') === 'true' && ${settled}`, 'as started');
      await ready('the button again'); await page.eval(`${BUTTON}.click()`); await page.until(`${BUTTON}.textContent === 'Running now'`, 'the second load');
      ok(s.sent.slots === null && s.sent.images === null, JSON.stringify(s.sent));
      await change(NAME, before); await page.until(settled, 'the formats');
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

    await check(`${where}: the backend picker labels a mock entry`, async () => {
      s.mock = true;
      await visit(); await open();
      await page.until(`${BACKEND}?.value === 'Mock'`, 'the mock backend label');
    });
  }
  await check(arg('address') + ': no script error', async () => ok(!errors.length, errors.join('\n')));
} finally {
  browser.kill(); clearTimeout(s.timer); goAway(true); server.close(); server.closeAllConnections();
  await sleep(300); rmSync(work, { recursive: true, force: true, maxRetries: 5 });
}
console.log(failed ? `${failed} failed` : `${arg('address')}: all checks passed`);
process.exit(failed ? 1 : 0);
