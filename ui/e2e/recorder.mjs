// The Web UI's microphone, end to end: a real headless browser records a speech clip, the page converts and
// sends it, and a served audio model answers.
//
//   node ui/e2e/recorder.mjs --base <server URL> --wav <speech clip> --expect <words> [--model <id>]
//                            [--insecure] [--chrome <binary>] [--keep]
//
// The browser's fake microphone plays --wav once. The check presses Record, stops when the clip is over, sends
// the recording with a request to transcribe it, and wants every word of --expect in the reply. It also reads
// the request the page sent: one 16 kHz mono 16-bit WAV about as long as the clip. --model loads that model
// first (the page talks to the loaded one). --insecure accepts a self-signed certificate; the microphone
// needs https:// or localhost. Exit status 0 when every check passed.

import { mkdtempSync, readFileSync, writeFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { attach, findChrome, launch, sleep } from './browser.mjs';

const PROMPT = 'Transcribe this recording word for word. Reply with the transcript only.';

function args() {
  const a = {};
  const v = process.argv.slice(2);
  for (let i = 0; i < v.length; i++) {
    if (v[i] === '--keep' || v[i] === '--insecure') a[v[i].slice(2)] = true;
    else if (v[i].startsWith('--')) a[v[i].slice(2)] = v[++i];
  }
  if (!a.base || !a.wav || !a.expect) {
    console.error('usage: node ui/e2e/recorder.mjs --base <url> --wav <file> --expect <words> [--model <id>] [--insecure] [--chrome <binary>] [--keep]');
    process.exit(2);
  }
  a.base = a.base.replace(/\/$/, '');
  return a;
}

// format, channels, rate, bits and seconds of a PCM WAV
export function wavInfo(b) {
  if (b.length < 44 || b.toString('latin1', 0, 4) !== 'RIFF' || b.toString('latin1', 8, 12) !== 'WAVE') return null;
  let fmt = null;
  for (let p = 12; p + 8 <= b.length;) {
    const id = b.toString('latin1', p, p + 4), n = b.readUInt32LE(p + 4), d = p + 8;
    if (id === 'fmt ') fmt = { format: b.readUInt16LE(d), channels: b.readUInt16LE(d + 2), rate: b.readUInt32LE(d + 4), bits: b.readUInt16LE(d + 14) };
    if (id === 'data' && fmt) return { ...fmt, seconds: Math.min(n, b.length - d) / (fmt.rate * fmt.channels * fmt.bits / 8) };
    p = d + n + (n & 1);
  }
  return null;
}

const words = (s) => String(s).toLowerCase().replace(/[^a-z0-9' ]+/g, ' ').split(/\s+/).filter(Boolean);

async function main() {
  const a = args();
  if (a.insecure) process.env.NODE_TLS_REJECT_UNAUTHORIZED = '0';
  const clip = wavInfo(readFileSync(a.wav));
  if (!clip) throw new Error(`${a.wav} is not a PCM WAV file`);
  const work = mkdtempSync(join(process.env.TMPDIR || tmpdir(), 'ui-recorder-'));
  let browser, page, passed = 0;
  const step = (what) => { passed++; console.log(`  ok   ${what}`); };
  const ok = (cond, what) => { if (!cond) throw new Error(what); };
  let failed = null;
  try {
    if (a.model) {
      const r = await fetch(`${a.base}/v1/chat/completions`, { method: 'POST', headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ model: a.model, max_tokens: 1, messages: [{ role: 'user', content: 'Hi' }] }) });
      ok(r.ok, `loading ${a.model}: HTTP ${r.status} ${(await r.text()).slice(0, 200)}`);
      step(`${a.model} is loaded`);
    }
    browser = launch(findChrome(a.chrome), join(work, 'profile'), ['--disable-gpu', '--use-fake-ui-for-media-stream',
      '--use-fake-device-for-media-stream', `--use-file-for-fake-audio-capture=${resolve(a.wav)}%noloop`,
      '--autoplay-policy=no-user-gesture-required', ...(a.insecure ? ['--ignore-certificate-errors'] : [])]);
    const at = await attach(browser);
    page = at.page;
    const sent = [];
    at.cdp.on((m) => {
      if (m.sessionId === at.sessionId && m.method === 'Network.requestWillBeSent' && m.params.request.method === 'POST'
        && /\/v1\/(chat\/completions|messages|responses)$/.test(new URL(m.params.request.url).pathname)) sent.push(m.params.requestId);
    });
    await page.send('Page.enable');
    await page.send('Network.enable', { maxPostDataSize: 1 << 26 });
    await page.send('Page.navigate', { url: `${a.base}/` });
    await page.until(`!!document.querySelector('#record-btn')`, 'the Record button (does the loaded model take audio?)');
    ok(await page.eval(`document.querySelector('#record-btn').getAttribute('aria-disabled') !== 'true'`),
      `recording is off: ${await page.eval(`document.querySelector('#record-btn').title`)}`);
    step('the page offers the microphone');

    await page.eval(`document.querySelector('#record-btn').click()`);
    await page.until(`!!document.querySelector('.rec-chip')`, 'the recording to start');
    await sleep((clip.seconds + 0.5) * 1000);
    ok(!await page.eval(`!!document.querySelector('.rec-chip.dead')`), 'the page hears no sound from the microphone');
    await page.eval(`document.querySelector('.rec-chip button[aria-label="Stop recording"]').click()`);
    await page.until(`!!document.querySelector('.composer .atts .att')`, 'the recording in the composer');
    step(`a ${clip.seconds.toFixed(1)} s clip is recorded and attached`);

    await page.send_message(PROMPT);
    await page.until(`!!document.querySelector('button.send[title^="Stop"]') || document.querySelectorAll('.msg.assistant').length > 0`, 'the request to start');
    await page.until(`!!document.querySelector('button.send[title^="Send"]')`, 'the reply to end', 180000);
    const { postData } = await page.send('Network.getRequestPostData', { requestId: sent.at(-1) });
    const part = JSON.parse(postData).messages.at(-1).content.find((c) => c.type === 'input_audio');
    ok(part, 'the request carries no audio');
    const got = wavInfo(Buffer.from(part.input_audio.data, 'base64'));
    ok(got && got.format === 1 && got.channels === 1 && got.rate === 16000 && got.bits === 16, `the audio sent is ${JSON.stringify(got)}, not a 16 kHz mono 16-bit WAV`);
    ok(got.seconds > clip.seconds * 0.8 && got.seconds < clip.seconds + 2, `the audio sent is ${got.seconds.toFixed(1)} s of a ${clip.seconds.toFixed(1)} s clip`);
    step(`the page sent ${got.seconds.toFixed(1)} s of 16 kHz mono 16-bit WAV`);

    const reply = await page.eval(`[...document.querySelectorAll('.msg.assistant')].pop().textContent`);
    const heard = new Set(words(reply)), missing = words(a.expect).filter((w) => !heard.has(w));
    ok(missing.length === 0, `the reply lacks ${JSON.stringify(missing)}: ${JSON.stringify(reply.slice(0, 400))}`);
    step(`the reply has every expected word: ${JSON.stringify(reply.slice(0, 200))}`);
  } catch (e) {
    failed = e;
    console.log(`  FAIL ${e.message}`);
    try {
      const shot = await page.send('Page.captureScreenshot', { format: 'png' });
      writeFileSync(join(work, 'fail.png'), Buffer.from(shot.data, 'base64'));
    } catch { /* no screenshot */ }
  } finally {
    if (browser && browser.exitCode === null) { browser.kill('SIGTERM'); await sleep(300); }
    if (!a.keep && !failed) rmSync(work, { recursive: true, force: true });
    else console.log(`scratch directory: ${work}`);
  }
  console.log(`${passed} passed, ${failed ? 1 : 0} failed`);
  process.exit(failed ? 1 : 0);
}

main().catch((e) => { console.log(`  FAIL ${e.message}`); process.exit(1); });
