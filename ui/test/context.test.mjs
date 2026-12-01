// Unit tests of the context ring, the compaction projection and the fallback token estimates (no DOM): node --test ui/test/
import test from 'node:test';
import assert from 'node:assert/strict';
import {
  ringLevel, ringPct, ringFrac, ringLabel, reserveTokens, compactPercent, projection, summaryMaxTokens, usedLive,
  estimateText, estimateMessages, longestText, elideText, elideMessage,
} from '../js/lib/context.js';

test('ring colour: green to 80 % inclusive, yellow to 90 % inclusive, red above, at any context size', () => {
  for (const n of [1000, 4096, 262144, 7]) {
    const at80 = Math.floor((n * 8) / 10);
    assert.equal(ringLevel(at80, n), 'ok');
    assert.notEqual(ringLevel(at80 + 1, n), 'ok');
    assert.equal(ringLevel(n, n), 'bad');
  }
  assert.equal(ringLevel(800, 1000), 'ok');
  assert.equal(ringLevel(801, 1000), 'warn');
  assert.equal(ringLevel(900, 1000), 'warn');
  assert.equal(ringLevel(901, 1000), 'bad');
  assert.equal(ringLevel(5000, 1000), 'bad');
  // no context known, or nothing used
  assert.equal(ringLevel(500, 0), 'ok');
  assert.equal(ringLevel(500, undefined), 'ok');
  assert.equal(ringLevel(null, 1000), 'ok');
  assert.equal(ringLevel(-5, 1000), 'ok');
});

test('ring words agree with the colour; the arc is clamped', () => {
  assert.equal(ringPct(800, 1000), 80);
  assert.equal(ringPct(801, 1000), 81);                          // rounded up: never reads 80 % while yellow
  assert.equal(ringPct(0, 1000), 0);
  assert.equal(ringPct(10, 0), 0);
  assert.equal(ringFrac(500, 1000), 0.5);
  assert.equal(ringFrac(2000, 1000), 1);
  assert.equal(ringFrac(-1, 1000), 0);
  assert.equal(ringFrac(5, 0), 0);
  assert.match(ringLabel(1234, 4096), /^Context 1,234 of 4,096 tokens \(31%\)$/);
});

test('the reply reserve and the compaction threshold', () => {
  assert.equal(reserveTokens({ max_tokens: 1000 }, 32768), 1000);
  assert.equal(reserveTokens({ max_tokens: 99999 }, 8192), 8192);   // never more than the context
  assert.equal(reserveTokens({ max_tokens: 1000.9 }, 32768), 1000);
  assert.equal(reserveTokens({}, 262144), 4096);
  assert.equal(reserveTokens({ max_tokens: 0 }, 1024), 256);          // a quarter of a small context
  assert.equal(reserveTokens(null, 0), 16);
  assert.equal(compactPercent({ compactAt: 75 }), 75);
  assert.equal(compactPercent({ compactAt: 10 }), 50);
  assert.equal(compactPercent({ compactAt: 120 }), 99);
  assert.equal(compactPercent({ compactAt: 'x' }), 90);
  assert.equal(compactPercent(undefined), 90);
});

test('projection: the conversation + draft + reserve against the threshold; fits follows the server rule', () => {
  const p = projection({ history: 800, draft: 50, reserve: 100, nCtx: 1000, percent: 90 });
  assert.deepEqual(p, { prompt: 850, projected: 950, limit: 900, over: true, fits: true });
  assert.equal(projection({ history: 700, draft: 0, reserve: 200, nCtx: 1000, percent: 90 }).over, false);   // 900 is not over
  assert.equal(projection({ history: 999, nCtx: 1000 }).fits, true);                                           // prompt + 1 <= n_ctx
  assert.equal(projection({ history: 1000, nCtx: 1000 }).fits, false);
  const none = projection({ history: 10 });
  assert.equal(none.over, false);
  assert.equal(none.fits, false);
});

test('summary budget and live context', () => {
  assert.equal(summaryMaxTokens(0), 256);
  assert.equal(summaryMaxTokens(12000), 1000);
  assert.equal(summaryMaxTokens(262144), 6144);
  assert.equal(usedLive(null), null);
  assert.equal(usedLive({ timings: { prompt_n: 10, cache_n: 90, predicted_n: 5 } }), 105);
  assert.equal(usedLive({ progress: { total: 400 } }), 400);
  assert.equal(usedLive({ progress: { total: 0 } }), null);
  assert.equal(usedLive({}), null);
});

test('estimates: ASCII by characters per token, wide text one token per character, never low on messages', () => {
  assert.equal(estimateText(''), 0);
  assert.equal(estimateText('a'.repeat(34)), 10);
  assert.equal(estimateText('漢字かな'), 4);
  assert.equal(estimateText(null), 0);
  const text = estimateMessages([{ role: 'user', content: 'a'.repeat(34) }]);
  assert.equal(text, 8 + 6 + 10);
  const withTools = estimateMessages([{ role: 'user', content: 'hi' }], [{ type: 'function', function: { name: 'f' } }]);
  assert.ok(withTools > text + 300 - 10);
  const parts = estimateMessages([{ role: 'user', content: [{ type: 'text', text: 'a'.repeat(34) }, { type: 'image_url', width: 512, height: 512 }] }]);
  assert.ok(parts > text, 'an image adds tokens');
  const extra = estimateMessages([{ role: 'assistant', content: '', reasoning_content: 'a'.repeat(34), tool_calls: [{ id: 'x' }] }]);
  assert.ok(extra >= 8 + 6 + 10 + 4 + 10);
});

test('shortening a summary request: the longest message is elided, start and end kept', () => {
  const long = 'x'.repeat(5000);
  const msgs = [
    { role: 'system', content: 's'.repeat(9000) },
    { role: 'user', content: 'short' },
    { role: 'assistant', content: long },
    { role: 'user', content: 'y'.repeat(800) },
    { role: 'user', content: 'instruction '.repeat(100) },
    { role: 'assistant', content: '## Goal' },
  ];
  assert.equal(longestText(msgs), 2);                                // the system message and the last two are left alone
  assert.equal(longestText([{ role: 'system', content: 's'.repeat(900) }, { role: 'user', content: 'i' }, { role: 'assistant', content: 'g' }]), 0);
  assert.equal(longestText([{ role: 'user', content: 'tiny' }, { role: 'user', content: 'i' }, { role: 'assistant', content: 'g' }]), -1);
  const t = 'A'.repeat(100) + 'm'.repeat(800) + 'Z'.repeat(100);
  const e = elideText(t, 0.2);
  assert.ok(e.startsWith('A'.repeat(100)) && e.endsWith('Z'.repeat(80)));
  assert.match(e, /800 characters of this message left out/);
  assert.equal(elideText('short', 0.1), 'short');                    // at least 200 characters are kept
  const m = elideMessage({ role: 'user', content: [{ type: 'text', text: t }, { type: 'image_url', image_url: { url: 'data:' } }] }, 0.2);
  assert.match(m.content[0].text, /left out/);
  assert.deepEqual(m.content[1], { type: 'image_url', image_url: { url: 'data:' } });
  assert.deepEqual(elideMessage({ role: 'tool' }, 0.2), { role: 'tool' });
});
