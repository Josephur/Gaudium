// End-to-end checks of the Web UI in a real headless browser against the real server, with no card.
//
//   node ui/e2e/run.mjs --gaudium <binary> --model-dir <Qwen3.5 / 3.8 checkpoint> [--chrome <binary>] [--webgl] [--keep]
//
// Starts `gaudium --serve --mock-engine` (the card-free stand-in engine, which reads only the model's
// config.json, tokenizer, chat template and image settings) on a free loopback port with this checkout's
// ui/, and a headless Chromium with a throwaway profile, driven over the DevTools protocol on a pipe
// (no extra packages). Chromium: --chrome, else $CHROME, else the newest one in the Playwright cache
// (~/.cache/ms-playwright). Both are stopped at the end (the server with SIGTERM); --keep leaves the
// scratch directory with the server log and a screenshot of every failed check.
//
// Checks: the page loads with no script error and names the model; the built-in tool call waits for
// approval, runs, and its result is answered; in a new chat without that tool, a message is answered and the
// Markdown reply rendered (heading, list, code block) with its reasoning block; thinking off sends no
// reasoning; Stop ends a streaming reply early and the next message is answered; an attached image
// reaches the engine; both chats are still listed after a reload and open with their messages; the Engine &
// Model dialog switches to a second alias of the checkpoint, which then answers. Exit status 0 when every check passed.

import { spawn } from 'node:child_process';
import { measureObservatory } from './observatory.mjs';
import { mkdtempSync, readdirSync, existsSync, writeFileSync, rmSync } from 'node:fs';
import { createServer } from 'node:net';
import { tmpdir, homedir } from 'node:os';
import { join, dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { deflateSync } from 'node:zlib';

const UI_DIR = resolve(dirname(fileURLToPath(import.meta.url)), '..');

function args() {
  const a = { keep: false };
  const v = process.argv.slice(2);
  for (let i = 0; i < v.length; i++) {
    if (v[i] === '--keep') a.keep = true;
    else if (v[i] === '--webgl') a.webgl = true;
    else if (v[i].startsWith('--')) a[v[i].slice(2)] = v[++i];
  }
  if (!a.gaudium || !a['model-dir']) {
    console.error('usage: node ui/e2e/run.mjs --gaudium <binary> --model-dir <dir> [--model <id>] [--chrome <binary>] [--webgl] [--keep]');
    process.exit(2);
  }
  a.model ??= 'Qwen3.8-27B';
  return a;
}

function findChrome(given) {
  if (given) return given;
  if (process.env.CHROME) return process.env.CHROME;
  const cache = join(homedir(), '.cache', 'ms-playwright');
  if (existsSync(cache)) {
    const dirs = readdirSync(cache).sort().reverse();
    // older and newer cache layouts of the headless shell, then of the full browser
    for (const d of dirs.filter((x) => x.startsWith('chromium_headless_shell-'))) {
      for (const p of [join(cache, d, 'chrome-headless-shell-linux64', 'chrome-headless-shell'), join(cache, d, 'chrome-linux', 'headless_shell')]) {
        if (existsSync(p)) return p;
      }
    }
    for (const d of dirs.filter((x) => /^chromium-\d+$/.test(x))) {
      for (const p of [join(cache, d, 'chrome-linux64', 'chrome'), join(cache, d, 'chrome-linux', 'chrome')]) {
        if (existsSync(p)) return p;
      }
    }
  }
  throw new Error('no Chromium found: give --chrome or set CHROME');
}

const freePort = () => new Promise((ok, fail) => {
  const s = createServer();
  s.once('error', fail);
  s.listen(0, '127.0.0.1', () => { const p = s.address().port; s.close(() => ok(p)); });
});
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function tinyPng(w = 32, h = 32) {
  const crcTable = Array.from({ length: 256 }, (_, n) => {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    return c >>> 0;
  });
  const crc = (buf) => { let c = 0xffffffff; for (const b of buf) c = crcTable[(c ^ b) & 0xff] ^ (c >>> 8); return (c ^ 0xffffffff) >>> 0; };
  const chunk = (type, data) => {
    const len = Buffer.alloc(4); len.writeUInt32BE(data.length);
    const td = Buffer.concat([Buffer.from(type), data]);
    const c = Buffer.alloc(4); c.writeUInt32BE(crc(td));
    return Buffer.concat([len, td, c]);
  };
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(w, 0); ihdr.writeUInt32BE(h, 4); ihdr.set([8, 2, 0, 0, 0], 8);
  const row = Buffer.concat([Buffer.from([0]), Buffer.alloc(w * 3, 0)]);
  for (let x = 0; x < w; x++) row.set([200, 40, 40], 1 + 3 * x);
  const raw = Buffer.concat(Array.from({ length: h }, () => row));
  return Buffer.concat([Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]), chunk('IHDR', ihdr),
    chunk('IDAT', deflateSync(raw)), chunk('IEND', Buffer.alloc(0))]);
}

// The DevTools protocol over --remote-debugging-pipe: JSON messages ended by a NUL byte, written to
// the browser's fd 3 and read from its fd 4.
class Cdp {
  constructor(proc) {
    this.id = 0; this.wait = new Map(); this.handlers = []; this.buf = Buffer.alloc(0); this.gone = null;
    this.out = proc.stdio[3];
    // a browser that exits or crashes fails every pending and later request (no hang, no stray error)
    const fail = (why) => {
      if (this.gone) return;
      this.gone = new Error(`the browser went away: ${why}`);
      for (const { fail: f } of this.wait.values()) f(this.gone);
      this.wait.clear();
    };
    this.out.on('error', (e) => fail(e.message));
    proc.stdio[4].on('error', (e) => fail(e.message));
    proc.stdio[4].on('close', () => fail('its pipe closed'));
    proc.on('exit', (code, sig) => fail(`exit ${code ?? sig}`));
    proc.on('error', (e) => fail(e.message));
    proc.stdio[4].on('data', (d) => {
      this.buf = Buffer.concat([this.buf, d]);
      let z;
      while ((z = this.buf.indexOf(0)) >= 0) {
        const msg = JSON.parse(this.buf.subarray(0, z).toString('utf8'));
        this.buf = this.buf.subarray(z + 1);
        if (msg.id && this.wait.has(msg.id)) {
          const { ok, fail } = this.wait.get(msg.id);
          this.wait.delete(msg.id);
          msg.error ? fail(new Error(`${msg.error.message} (${msg.error.code})`)) : ok(msg.result);
        } else if (msg.method) {
          for (const h of this.handlers) h(msg);
        }
      }
    });
  }
  send(method, params = {}, sessionId) {
    if (this.gone) return Promise.reject(this.gone);
    const id = ++this.id;
    this.out.write(JSON.stringify({ id, method, params, ...(sessionId ? { sessionId } : {}) }) + '\0');
    return new Promise((ok, fail) => this.wait.set(id, { ok, fail }));
  }
  on(h) { this.handlers.push(h); }
}

class Page {
  constructor(cdp, sessionId) { this.cdp = cdp; this.s = sessionId; }
  send(m, p) { return this.cdp.send(m, p, this.s); }
  async eval(expr) {
    const r = await this.send('Runtime.evaluate', { expression: expr, awaitPromise: true, returnByValue: true });
    if (r.exceptionDetails) throw new Error(`page: ${r.exceptionDetails.exception?.description || r.exceptionDetails.text}`);
    return r.result.value;
  }
  async until(expr, what, ms = 20000) {
    const end = Date.now() + ms;
    let last;
    while (Date.now() < end) {
      try { last = await this.eval(expr); if (last) return last; } catch (e) { last = e.message; }
      await sleep(100);
    }
    throw new Error(`timed out waiting for ${what} (last: ${JSON.stringify(last)})`);
  }
  async type(text) {
    await this.eval(`document.querySelector('#composer-input').focus()`);
    await this.send('Input.insertText', { text });
  }
  async send_message(text) {
    await this.type(text);
    await this.until(`!document.querySelector('button.send[title^="Send"]')?.disabled`, 'the send button');
    await this.eval(`document.querySelector('button.send[title^="Send"]').click()`);
  }
  idle() {
    return this.until(`!!document.querySelector('button.send[title^="Send"]')`, 'the reply to end', 30000);
  }
}

const lastAssistant = `(() => { const m = [...document.querySelectorAll('.msg.assistant')].pop(); return m || null; })()`;

async function main() {
  const a = args();
  const chrome = findChrome(a.chrome);
  const work = mkdtempSync(join(process.env.TMPDIR || tmpdir(), 'ui-e2e-'));
  const port = await freePort();
  const log = join(work, 'server.log');
  // a second alias of the same checkpoint: the model the switch check loads
  const alt = `${a.model}-alt`;
  const { openSync } = await import('node:fs');
  const fd = openSync(log, 'w');
  // 40 tokens a second: a reply streams for about two seconds, long enough to stop it
  const server = spawn(a.gaudium, ['--serve', '--mock-engine', '--mock-speed', '40', '--host', '127.0.0.1',
    '--port', String(port), '--model', `${a.model}=${a['model-dir']}`, '--model', `${alt}=${a['model-dir']}`, '--ui-dir', UI_DIR, '--idle-park', '0',
    '--cache-ram', '0', '--max-ctx', '32768'], { stdio: ['ignore', fd, fd] });
  const base = `http://127.0.0.1:${port}`;
  let browser;
  let passed = 0, failed = 0;
  try {
    for (let i = 0; ; i++) {
      if (server.exitCode !== null) throw new Error(`the server exited early; log: ${log}`);
      try { const r = await fetch(`${base}/health`); if (r.ok) break; } catch { /* not up yet */ }
      if (i > 200) throw new Error(`the server did not answer /health; log: ${log}`);
      await sleep(300);
    }
    browser = spawn(chrome, ['--headless', '--remote-debugging-pipe', '--no-first-run', '--no-default-browser-check',
      `--user-data-dir=${join(work, 'profile')}`, ...(a.webgl ? [] : ['--disable-gpu']), '--no-sandbox', '--window-size=1280,900',
      'about:blank'], { stdio: ['ignore', 'ignore', 'ignore', 'pipe', 'pipe'] });
    const cdp = new Cdp(browser);
    const { targetId } = await cdp.send('Target.createTarget', { url: 'about:blank' });
    const { sessionId } = await cdp.send('Target.attachToTarget', { targetId, flatten: true });
    const page = new Page(cdp, sessionId);
    const errors = [];
    cdp.on((m) => {
      if (m.sessionId !== sessionId) return;
      if (m.method === 'Runtime.exceptionThrown') errors.push(m.params.exceptionDetails.exception?.description || m.params.exceptionDetails.text);
      if (m.method === 'Runtime.consoleAPICalled' && m.params.type === 'error') errors.push(m.params.args.map((x) => x.value ?? x.description).join(' '));
    });
    await page.send('Runtime.enable');
    await page.send('Page.enable');
    await page.send('DOM.enable');

    let n = 0;
    const check = async (what, fn) => {
      n++;
      try {
        await fn();
        passed++;
        console.log(`  ok   ${what}`);
      } catch (e) {
        failed++;
        console.log(`  FAIL ${what}: ${e.message}`);
        try {
          const shot = await page.send('Page.captureScreenshot', { format: 'png' });
          writeFileSync(join(work, `fail-${n}.png`), Buffer.from(shot.data, 'base64'));
        } catch { /* no screenshot */ }
      }
    };
    const eq = (got, want, what) => { if (got !== want) throw new Error(`${what}: ${JSON.stringify(got)}, expected ${JSON.stringify(want)}`); };
    const ok = (cond, what) => { if (!cond) throw new Error(what); };

    await check('the page loads and names the model', async () => {
      await page.send('Page.navigate', { url: `${base}/` });
      const ph = await page.until(`document.querySelector('#composer-input')?.placeholder`, 'the composer');
      await page.until(`document.querySelector('#composer-input').placeholder.includes(${JSON.stringify(a.model)})`, 'the model name in the composer');
      ok(ph, 'a placeholder');
    });

    await check('model setup keeps unavailable options visible and rejects unknown paths', async () => {
      await page.eval(`[...document.querySelectorAll('button')].find(b => b.textContent.trim() === 'Engine & Model').click()`);
      try {
        await page.until(`document.querySelector('.setup #path')?.value`, 'registered model path');
        await page.eval(`document.querySelector('.setup-path button').click()`);
        await page.eval(`{ const x = document.querySelector('.setup-path input'); x.value = '/missing'; x.dispatchEvent(new Event('input', { bubbles:true })); }`);
        ok(await page.eval(`document.querySelector('.setup-load button').disabled`), 'invalid path disables load');
        await page.eval(`document.querySelector('.overlay').dispatchEvent(new MouseEvent('mousedown', {bubbles:true}))`);
        ok(await page.eval(`document.querySelector('.discard-setup').open`), 'discard warning');
        await page.eval(`document.querySelector('.discard-setup button').click()`);
        eq(await page.eval(`document.querySelector('.setup-path input').value`), '/missing', 'keeps edits');
        await page.eval(`document.querySelector('.setup-path button:last-child').click()`);
        await page.eval(`document.querySelectorAll('.setup nav button')[1].click()`);
        eq(await page.eval(`document.querySelectorAll('.setup-check input:disabled').length`), 3, 'NIC controls');
        await page.eval(`document.querySelectorAll('.setup nav button')[2].click()`);
        ok(await page.eval(`document.querySelector('.setup-check input').disabled`), 'DFusion disabled');
      } finally {
        await page.eval(`document.querySelector('.dlg-close')?.click()`);
      }
    });

    await check('a tool call waits for approval, runs, and its result is answered', async () => {
      await page.send_message('What time is it?');
      await page.until(`[...document.querySelectorAll('.msg.assistant button')].some((b) => b.textContent.trim() === 'Run')`, 'the approval of the built-in tool call');
      ok(await page.eval(`${lastAssistant}.textContent.includes('get_datetime')`), 'the call names get_datetime');
      await page.eval(`[...document.querySelectorAll('.msg.assistant button')].find((b) => b.textContent.trim() === 'Run').click()`);
      await page.until(`[...document.querySelectorAll('.msg.assistant')].some((m) => m.textContent.includes('The tool answered'))`, 'the answer from the tool result');
      await page.idle();
    });

    await check('a new chat without the built-in tool after a reload', async () => {
      await page.eval(`(() => { const k = 'gaudium-ui.settings.v1'; const s = JSON.parse(localStorage.getItem(k) || '{}');
        s.builtinTools = false; localStorage.setItem(k, JSON.stringify(s)); })()`);
      await page.send('Page.reload');
      await page.until(`!!document.querySelector('#composer-input')`, 'the composer after the reload');
      await page.until(`[...document.querySelectorAll('.rail-actions button')].some((b) => b.textContent.includes('New chat'))`, 'the New chat button');
      await page.eval(`[...document.querySelectorAll('.rail-actions button')].find((b) => b.textContent.includes('New chat')).click()`);
      await page.until(`document.querySelectorAll('.msg').length === 0`, 'an empty chat');
    });

    await check('a message is answered and its Markdown rendered, with the reasoning block', async () => {
      await page.until(`document.querySelector('button.chip[aria-pressed]')?.getAttribute('aria-pressed') === 'true'`, 'thinking on (the default)');
      await page.send_message('Say hello.');
      await page.until(`${lastAssistant}?.querySelector('h2')?.textContent.includes('Mock reply')`, 'the reply heading');
      await page.idle();
      const r = await page.eval(`(() => { const m = ${lastAssistant}; return {
        user: document.querySelectorAll('.msg.user').length,
        li: [...m.querySelectorAll('li')].map((x) => x.textContent),
        code: m.querySelector('pre')?.textContent || '',
        think: m.querySelector('details.think')?.textContent || '',
        tail: m.textContent.includes('Every request with this prompt gets this reply') }; })()`);
      eq(r.user, 1, 'user messages');
      ok(r.li.some((x) => x.startsWith('prompt:')), `a list item names the prompt: ${JSON.stringify(r.li)}`);
      ok(r.code.includes('Gaudium mock engine'), `a code block: ${JSON.stringify(r.code)}`);
      ok(r.think.includes('Thought for'), `a closed reasoning block: ${JSON.stringify(r.think.slice(0, 80))}`);
      ok(r.tail, 'the whole reply');
      // a finished reasoning block is closed: opening it shows the reasoning text
      await page.eval(`${lastAssistant}.querySelector('details.think summary').click()`);
      await page.until(`${lastAssistant}.querySelector('details.think .think-body')?.textContent.includes('The mock engine does not reason')`, 'the reasoning text');
    });

    await check('with thinking off the reply has no reasoning block', async () => {
      await page.eval(`document.querySelector('button.chip[aria-pressed]').click()`);
      await page.until(`document.querySelector('button.chip[aria-pressed]').getAttribute('aria-pressed') === 'false'`, 'thinking off');
      await page.send_message('Again, please.');
      await page.until(`document.querySelectorAll('.msg.assistant').length === 2 && ${lastAssistant}.textContent.includes('Every request with this prompt')`, 'the second reply');
      await page.idle();
      eq(await page.eval(`!!${lastAssistant}.querySelector('details.think')`), false, 'a reasoning block');
    });

    await check('Stop ends a streaming reply early, and the next message is answered', async () => {
      await page.send_message('A long answer, please.');
      await page.until(`document.querySelectorAll('.msg.assistant').length === 3 && ${lastAssistant}.textContent.includes('Mock reply')`, 'the reply to start');
      await page.eval(`document.querySelector('button.send[title^="Stop"]').click()`);
      await page.idle();
      eq(await page.eval(`${lastAssistant}.textContent.includes('Every request with this prompt')`), false, 'the stopped reply ran to its end');
      await page.send_message('And now?');
      await page.until(`document.querySelectorAll('.msg.assistant').length === 4 && ${lastAssistant}.textContent.includes('Every request with this prompt')`, 'the reply after the stop');
      await page.idle();
    });

    await check('an attached image reaches the engine', async () => {
      const png = join(work, 'red.png');
      writeFileSync(png, tinyPng());
      const { root } = await page.send('DOM.getDocument', { depth: -1 });
      const { nodeId } = await page.send('DOM.querySelector', { nodeId: root.nodeId, selector: '#file-input' });
      await page.send('DOM.setFileInputFiles', { nodeId, files: [png] });
      await page.until(`!!document.querySelector('.composer .atts .att')`, 'the attachment in the composer');
      await page.send_message('What is in the picture?');
      await page.until(`document.querySelectorAll('.msg.assistant').length === 5 && ${lastAssistant}.textContent.includes('Every request with this prompt')`, 'the reply');
      await page.idle();
      ok(await page.eval(`${lastAssistant}.textContent.includes('and one image')`), 'the reply says the engine got one image');
      ok(await page.eval(`!![...document.querySelectorAll('.msg.user')].pop().querySelector('.att')`), 'the image in the user message');
    });

    await check('both chats are still listed after a reload and open with their messages', async () => {
      await page.send('Page.reload');
      await page.until(`document.querySelectorAll('.convs .conv').length === 2`, 'two chats in the list');
      const open = (title) => page.eval(`[...document.querySelectorAll('.convs .conv')].find((c) => c.textContent.includes(${JSON.stringify(title)})).click()`);
      await open('What time is it?');
      await page.until(`document.querySelector('.msg.user')?.textContent.includes('What time is it?')`, 'the tool chat');
      await open('Say hello.');
      await page.until(`document.querySelectorAll('.msg.assistant').length === 5 && document.querySelector('.msg.user').textContent.includes('Say hello.')`, 'the five replies of the second chat');
    });

    await check('the Engine & Model dialog switches to the second model, which answers', async () => {
      await page.eval(`[...document.querySelectorAll('button')].find(b => b.textContent.trim() === 'Engine & Model').click()`);
      try {
        await page.until(`[...(document.querySelector('.setup-grid select')?.options || [])].some((o) => o.value === ${JSON.stringify(alt)})`, 'the second model in the model list');
        await page.eval(`{ const s = document.querySelector('.setup-grid select'); s.value = ${JSON.stringify(alt)}; s.dispatchEvent(new Event('change', { bubbles:true })); }`);
        await page.until(`document.querySelector('.setup-load button.primary')?.textContent.includes('Load')`, 'the load button of the second model');
        await page.eval(`document.querySelector('.setup-load button.primary').click()`);
        await page.until(`document.querySelector('.setup-top strong')?.textContent === ${JSON.stringify(alt)} && document.querySelector('.setup-top').textContent.includes('Running')`, 'the second model running');
      } finally {
        await page.eval(`document.querySelector('.dlg-close')?.click()`);
      }
      // the server's engine, not only the dialog, holds the second model now
      const engine = await (await fetch(`${base}/gaudium/engine`)).json();
      eq(engine.resident, alt, 'the resident model');
      await page.until(`document.querySelector('#composer-input').placeholder.includes(${JSON.stringify(alt)})`, 'the second model in the composer');
      await page.eval(`[...document.querySelectorAll('.rail-actions button')].find((b) => b.textContent.includes('New chat')).click()`);
      await page.until(`document.querySelectorAll('.msg').length === 0`, 'an empty chat');
      await page.send_message('Who answers now?');
      await page.until(`document.querySelectorAll('.msg.assistant').length === 1 && ${lastAssistant}.textContent.includes('Every request with this prompt')`, 'the reply of the second model');
      await page.idle();
    });

    await check('the Direct observatory replays both hardware captures without a card', async () => {
      const stream = await fetch(base + '/gaudium/observatory?view=report');
      eq(stream.status, 200, 'report status');
      const pageReport = await stream.json();
      eq(pageReport.enabled, false, 'capture disabled on mock engine');
      eq(pageReport.runs.length, 0, 'no invented live observations');
      await page.send('Page.navigate', { url: base + '/ui/observatory.html' });
      await page.until("document.querySelectorAll('.cell.on').length === 8", 'eight MoE routes');
      eq(await page.eval("document.querySelector('#source-label').textContent"), 'Replay', 'capture source');
      await page.eval("document.querySelector('#breakdown').click()");
      eq(await page.eval("document.querySelectorAll('#outliers button').length"), 5, 'slow-step links');
      await page.eval("document.querySelector('#outliers button').click()");
      eq(await page.eval("document.querySelector('#dialog').open"), false, 'selection closes timing panel');
      await page.eval("document.querySelector('#chip').click()");
      eq(await page.eval("document.querySelectorAll('.bank').length"), 5, 'resource groups');
      await page.eval("document.querySelector('#flow').click()");
      await page.eval("document.querySelector('#run').selectedIndex = 1");
      await page.eval("document.querySelector('#run').dispatchEvent(new Event('change'))");
      await page.until("document.querySelector('#heat')?.height > 0", 'dense activation matrix');
      eq(await page.eval("document.querySelector('#width').textContent"), '16', 'DSpine rows');
    });

    if (a.webgl) await check('bounded WebGL 2 rendering at recorded playback speed', async () => {
      await page.send('Emulation.setDeviceMetricsOverride', {
        mobile:false, width:1920, height:1080, deviceScaleFactor:1,
      });
      const result = await page.eval('('+measureObservatory.toString()+')()');
      console.log('  WebGL frame completions', JSON.stringify(result));
    });

    await check('no script error on the page', async () => {
      ok(errors.length === 0, `errors: ${JSON.stringify(errors.slice(0, 5))}`);
    });
  } catch (e) {
    failed++;
    console.log(`  FAIL ${e.message}`);
  } finally {
    if (browser && browser.exitCode === null) { browser.kill('SIGTERM'); await sleep(300); }
    if (server.exitCode === null) {
      server.kill('SIGTERM');
      for (let i = 0; i < 100 && server.exitCode === null; i++) await sleep(100);
    }
    if (!a.keep && failed === 0) rmSync(work, { recursive: true, force: true });
    else console.log(`scratch directory (server log, screenshots): ${work}`);
  }
  console.log(`${passed} passed, ${failed} failed`);
  process.exit(failed ? 1 : 0);
}

main();
