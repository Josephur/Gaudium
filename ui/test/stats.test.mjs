// Unit tests of the readout numbers taken from a request's final details (no DOM): node --test ui/test/
import test from 'node:test';
import assert from 'node:assert/strict';
import { finalStats, reuseSource, waterfallSummary, mergeWaterfall } from '../js/lib/stats.js';

const seg = (prefix, cacheN = 1024) => ({
  timings: { prompt_n: 510, cache_n: cacheN, prompt_ms: 107.5, predicted_n: 51, predicted_ms: 300, launches: 7 },
  gaudium: { method: 'dspine', prefix },
});

test('the readout says where reused tokens came from', () => {
  // copied back from host memory by the --cache-ram tier
  const host = finalStats(seg({ hit: true, reused_tokens: 1024, common_tokens: 1534, tier: 'host', host: { tier: 'host', restore_ms: 26.9, restore_bytes: 407502848 } }));
  assert.equal(host.prefixTier, 'host');
  assert.equal(host.hostRestoreMs, 26.9);
  assert.equal(reuseSource(host).text, 'from host memory');
  assert.match(reuseSource(host).title, /copied back from host memory in 27 ms/);
  // still on the card
  const dev = finalStats(seg({ hit: true, reused_tokens: 1024, common_tokens: 1534, tier: 'device' }));
  assert.equal(reuseSource(dev).text, 'still on the card');
  assert.equal(dev.hostRestoreMs, null);
});

test('nothing reused, or an engine that names no tier: no source is shown', () => {
  assert.equal(reuseSource(finalStats(seg({ hit: false, reused_tokens: 0, tier: 'prefilled' }, 0))), null);
  assert.equal(reuseSource(finalStats(seg({ hit: true, reused_tokens: 1024 }))), null);
  assert.equal(reuseSource(finalStats(seg(null))), null);
  assert.equal(reuseSource(null), null);
});

test('the waterfall splits each launch into counting and reset, and scales the progress marks', () => {
  const off = waterfallSummary(null);
  assert.equal(off.active, false);
  assert.equal(off.sourceLabel, 'Off');
  const marks = Array(16).fill(0);
  marks[0] = 1000; marks[1] = 2000;
  const w = waterfallSummary({
    active: true, source: 'nic', races: 1, lost: 0, passes: 9,
    frames: [
      { seq: 1, set: 0, t_start_ns: 0, t_reset_ns: 18_000, t_done_ns: 18_300, mme: 1183, tpc: 1536, edma: 258, race: true, nic: true, marks_ns: marks },
      { seq: 2, set: 1, t_start_ns: 100, t_reset_ns: 1100, t_done_ns: 1100, mme: 3, tpc: 4, edma: 0, race: false, nic: true, marks_ns: Array(16).fill(0) },
    ],
  });
  assert.equal(w.sourceLabel, 'NIC core, ~3 µs');
  assert.equal(w.frames[0].activeUs, 18);
  assert.ok(Math.abs(w.frames[0].resetUs - 0.3) < 1e-9);
  assert.equal(w.maxTotalUs, 18.3);
  assert.equal(w.frames[0].race, true);
  assert.deepEqual(w.frames[0].marks.slice(0, 3), [0.5, 1, 0]);
  assert.equal(w.frames[1].totalUs, 1);
});

test('waterfall events add their frames after the ones before, once each', () => {
  const a = mergeWaterfall(null, { source: 'nic', frames: [{ seq: 1 }, { seq: 2 }] });
  const b = mergeWaterfall(a, { source: 'nic', races: 3, frames: [{ seq: 2 }, { seq: 3 }] });
  assert.deepEqual(b.frames.map((f) => f.seq), [1, 2, 3]);
  assert.equal(b.races, 3);
  const many = mergeWaterfall(b, { frames: Array.from({ length: 70 }, (_, i) => ({ seq: 10 + i })) });
  assert.equal(many.frames.length, 64);
  assert.equal(many.frames[63].seq, 79);
  // a server that started again counts its ring from 1: its frames replace the old process's
  const again = mergeWaterfall(many, { write_seq: 2, frames: [{ seq: 1 }, { seq: 2 }] });
  assert.deepEqual(again.frames.map((f) => f.seq), [1, 2]);
  const same = mergeWaterfall(many, { write_seq: 80, frames: [{ seq: 80 }] });
  assert.equal(same.frames[63].seq, 80);
});
