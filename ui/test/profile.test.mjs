// Unit tests of what the readout says about HBM traffic and the time of a step (no DOM): node --test ui/test/
import test from 'node:test';
import assert from 'node:assert/strict';
import { hasStepProfile, hbmLine, stepParts, splitBasis, profileLines } from '../js/lib/profile.js';

const COUNTED = 'counted at two of the card\'s twelve memory controllers, which share it evenly';
const counted = (hbm) => ({
  step_ms: 24.2, dev_ms: 23.4, busy_pct: 96.7, hbm: { gbps: 2145.3, read_gbps: 2140.1, write_gbps: 5.2, gb_per_step: 51.9, ...hbm }, hbm_basis: COUNTED,
  split_ms: { verify: 23.4, drafts: 0, readout: 0.3, other: 0.5 }, split_basis: 'host clock: the time the host waited for the model\'s programs', timing_basis: 'host clock: step_ms = ...',
});
// what an engine without the card's counters sends
const modelled = { step_ms: 20, dev_ms: 18, busy_pct: 90, hbm: { gbps: 1800, gb_per_step: 36 }, split_ms: { verify: 15, drafts: 2, readout: 1, other: 0 }, split_basis: 'dev_ms x share of the step\'s modelled HBM bytes' };

test('traffic the card counted is called that, and modelled traffic is not', () => {
  const c = hbmLine(counted(), true);
  assert.equal(c.gbps, 2145.3);
  assert.equal(c.text, '88% of 2.45 TB/s · 51.9 GB/step');
  assert.match(c.title, /HBM traffic, counted at two .* which share it evenly: 2\.14 TB\/s read, 5 GB\/s written/);
  const m = hbmLine(modelled, true);
  assert.equal(m.text, '73% of 2.45 TB/s · 36.0 GB/step');
  assert.match(m.title, /modelled from the graph, not measured/);
  // a window that also read another request's prompt has no traffic of one step
  assert.equal(hbmLine(counted({ gb_per_step: null }), true).text, '88% of 2.45 TB/s');
  // a model on several cards: their sum, of what they can do together
  const four = hbmLine(counted({ gbps: 4900, cards: 4 }), true);
  assert.deepEqual([four.text, four.share], ['50% of 4 x 2.45 TB/s · 51.9 GB/step', 50]);
});

test('a missing number says why', () => {
  const why = hbmLine({ step_ms: 24, hbm_why: 'the driver does not let the card count: Device or resource busy' }, true);
  assert.equal(why.gbps, null);
  assert.equal(why.text, 'not counted: the driver does not let the card count: Device or resource busy');
  assert.equal(hbmLine(null, true).text, 'waiting for the profile');
  assert.equal(hbmLine(null, false).text, 'no profile recorded');
  // a modelled number beside the reason: both are said
  const both = hbmLine({ ...modelled, hbm_why: 'no card' }, true);
  assert.equal(both.gbps, 1800);
  assert.match(both.title, /modelled.*Not counted: no card\./);
});

test('the parts of a step add up to the step', () => {
  const sum = (p) => Object.values(p).reduce((a, b) => a + b, 0);
  // marked by the engine: they already do
  assert.deepEqual(stepParts(counted()), { verify: 23.4, drafts: 0, readout: 0.3, other: 24.2 - 23.4 - 0.3 });
  // over the launch alone: the rest of the step is idle time
  assert.deepEqual(stepParts(modelled), { verify: 15, drafts: 2, readout: 1, other: 2 });
  for (const p of [counted(), modelled]) assert.ok(Math.abs(sum(stepParts(p)) - p.step_ms) < 1e-9);
  assert.equal(stepParts({ step_ms: 20 }), null);
  assert.equal(stepParts(null), null);
  assert.equal(splitBasis(counted()), 'split: timed on the host');
  assert.equal(splitBasis(modelled), 'split: modelled from HBM bytes');
  assert.equal(splitBasis({ step_ms: 20 }), '');
});

test('a record of a prompt alone does not take the place of the reply\'s', () => {
  assert.equal(hasStepProfile({ profile: counted() }), true);
  assert.equal(hasStepProfile({ profile: { step_ms: 24, hbm_why: 'no card' } }), true);
  assert.equal(hasStepProfile({ profile: { level: 0, phase: 'prefill', prefill: { gb: 3 } } }), false);
  assert.equal(hasStepProfile({}), false);
  assert.equal(hasStepProfile(null), false);
});

test('the dialog lists what the profile has and no line for what it has not', () => {
  assert.deepEqual(profileLines(counted()).map(([k, v]) => [k, v]), [
    ['HBM flow', '2.15 TB/s (88% of 2.45 TB/s · 51.9 GB/step)'],
    ['step', '24.20 ms, device busy 96.7%'],
    ['its time', 'verify 23.40 · drafts 0.00 · readout 0.30 · other 0.50 ms'],
  ]);
  const old = profileLines({ ...modelled, host: { enqueue_us: 41.4, launch_us: 30 } });
  assert.deepEqual(old.at(-1).slice(0, 2), ['host', 'enqueue 41 µs, launch 30 µs']);
  // the last record may be one of a prompt
  assert.deepEqual(profileLines({ level: 0 }).map(([, v]) => v), ['no profile recorded', '–']);
});
