// A headless Chromium driven over the DevTools protocol on a pipe, for the end-to-end checks beside this
// file (no extra packages).

import { spawn } from 'node:child_process';
import { readdirSync, existsSync } from 'node:fs';
import { homedir } from 'node:os';
import { join } from 'node:path';

export const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// --chrome, else $CHROME, else the newest one in the Playwright cache (~/.cache/ms-playwright)
export function findChrome(given) {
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

// The DevTools protocol over --remote-debugging-pipe: JSON messages ended by a NUL byte, written to
// the browser's fd 3 and read from its fd 4.
export class Cdp {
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

export class Page {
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

// a headless browser with a throwaway profile, plus the check's own `flags`
export function launch(chrome, profile, flags = []) {
  return spawn(chrome, ['--headless', '--remote-debugging-pipe', '--no-first-run', '--no-default-browser-check',
    `--user-data-dir=${profile}`, ...flags, '--no-sandbox', '--window-size=1280,900',
    'about:blank'], { stdio: ['ignore', 'ignore', 'ignore', 'pipe', 'pipe'] });
}

// one page of `browser`
export async function attach(browser) {
  const cdp = new Cdp(browser);
  const { targetId } = await cdp.send('Target.createTarget', { url: 'about:blank' });
  const { sessionId } = await cdp.send('Target.attachToTarget', { targetId, flatten: true });
  return { cdp, sessionId, page: new Page(cdp, sessionId) };
}
