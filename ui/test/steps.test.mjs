// The tokens-per-step chart's data (no DOM): node --test ui/test/
import test from 'node:test';
import assert from 'node:assert/strict';
import { finalStats, stepsFromSamples, noStepRecord } from '../js/lib/stats.js';
import { sampleOf } from '../js/lib/stream.js';

// A stream whose chunks carry no launch count, and whose final chunk carries the reply's 294 launches (#315: a lane
// reply before the lanes reported their launches).
const unfedSamples = () => {
  const s = [];
  for (let n = 1; n <= 40; n++) s.push(sampleOf({ predicted_n: n, predicted_ms: 10 * n }, 10 * n));
  s.push(sampleOf({ predicted_n: 530, predicted_ms: 3000, launches: 294 }, 3000));
  return s;
};

test('chunks without a launch count invent no per-step bars', () => {
  const samples = unfedSamples();
  assert.equal(samples[0].launches, null);
  assert.deepEqual(stepsFromSamples(samples), []);
  const st = finalStats({ timings: { predicted_n: 530, predicted_ms: 3000, launches: 294 }, gaudium: { method: 'dflash2', steps: 294 }, samples });
  assert.deepEqual(st.steps, []);
  // the readout says why the chart is empty instead of drawing it
  assert.equal(noStepRecord(st.steps, st), true);
});

test('chunks cut at whole launches give one bar per launch', () => {
  // the first token (0 launches), then launches of 4, 2 and (one chunk covering two launches) 3 + 3 tokens
  const samples = [
    sampleOf({ predicted_n: 1, launches: 0 }, 1),
    sampleOf({ predicted_n: 5, launches: 1 }, 2),
    sampleOf({ predicted_n: 7, launches: 2 }, 3),
    sampleOf({ predicted_n: 13, launches: 4 }, 4),
  ];
  assert.deepEqual(stepsFromSamples(samples), [4, 2, 3, 3]);
  assert.equal(noStepRecord(stepsFromSamples(samples), { n: 13 }), false);
});

test('the details\' aseq is the finished reply\'s record', () => {
  const st = finalStats({ timings: { predicted_n: 8, launches: 3 }, gaudium: { method: 'dflash2', aseq: '320', steps: 3 }, samples: unfedSamples() });
  assert.deepEqual(st.steps, [4, 3, 1]);
  assert.equal(noStepRecord(st.steps, st), false);
});

test('a reply of one token has no steps to show and no reason to give', () => {
  assert.equal(noStepRecord([], { n: 1 }), false);
  assert.equal(noStepRecord([], { n: 0 }), false);
});
