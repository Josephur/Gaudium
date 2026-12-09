// Unit tests of the model description helpers the readout's model panel reads (no DOM): node --test ui/test/
import test from 'node:test';
import assert from 'node:assert/strict';
import { modelDesc, placementOf, expertsSplit, engineStatus } from '../js/lib/model.js';

const moe = (placement) => modelDesc({ model_desc: { name: 'm', moe: { experts: 128, top_k: 8, placement } } });

test('every expert on the card: no placement bars', () => {
  for (const p of [{ mode: 'card' }, { mode: 'card', card_gb: 49.6, host_gb: 0 }, undefined]) {
    const pl = placementOf(moe(p));
    assert.ok(pl, 'a MoE model still has a placement');
    assert.equal(pl.split, false);
    assert.equal(expertsSplit(moe(p).moe.placement), false);
  }
});

test('experts split between the card and another place: the bars are shown', () => {
  const hybrid = placementOf(moe({ mode: 'hybrid', card_gb: 30, host_gb: 20, layers: [[3, 64], [4, 64]] }));
  assert.equal(hybrid.split, true);
  assert.equal(Math.round(100 * hybrid.share), 60);
  // the expert cache is a hybrid placement too
  assert.equal(placementOf(moe({ mode: 'hybrid', card_gb: 30, host_gb: 20, cache: { on: true, policy: 'lru' }, layers: [[1, 8]] })).split, true);
  assert.equal(placementOf(moe({ mode: 'host', card_gb: 0, host_gb: 49, layers: [[0, 0]] })).split, true);
  // a placement over several devices that a later engine may report is not keyed on today's names
  assert.equal(placementOf(moe({ mode: 'devices', card_gb: 25, host_gb: 0 })).split, true);
  // host memory holding experts counts whatever the mode says
  assert.equal(expertsSplit({ mode: 'card', hostGb: 2.5 }), true);
});

test('a dense model or no description has no placement', () => {
  assert.equal(placementOf(modelDesc({ model_desc: { name: 'd' } })), null);
  assert.equal(expertsSplit(null), false);
  assert.equal(expertsSplit(undefined), false);
});

test('packed experts are named', () => {
  const packed = placementOf(moe({ mode: 'card', card_gb: 46, host_gb: 0, packed_layers: 23 }));
  assert.equal(packed.split, false);
  assert.match(packed.headline, /on the card \(23 layers as FP8 codes\)/);
  const slots = placementOf(moe({ mode: 'hybrid', card_gb: 18, host_gb: 30, packed_layers: 40, cache: { on: true, policy: 'lru' }, layers: [[0, 155]] }));
  assert.match(slots.headline, /card slots \(as FP8 codes\)/);
});

test('engineStatus follows a model switch from the release of the old model to the new one ready', () => {
  assert.equal(engineStatus({ state: 'ready' }, null, 'A', 0), null);
  assert.equal(engineStatus(null, { state: 'ready' }, 'A', 0), null);
  // the old model releases the card: the hello still names it, the engine names the target
  const rel = engineStatus({ state: 'parked', switching_to: 'B' }, { state: 'parked', model: 'A' }, 'A', 3.4);
  assert.equal(rel.phase, 'switch');
  assert.equal(rel.placeholder, 'Switching to B…');
  assert.match(rel.chip, /switching to B: releasing the card 3 s/);
  const load = engineStatus({ state: 'loading', switching_to: 'B' }, null, 'B', 12);
  assert.equal(load.placeholder, 'Loading B on the Gaudi 2…');
  assert.equal(load.chip, 'switching to B 12 s');
  // a first load (no switch), a park, a failure
  assert.equal(engineStatus({ state: 'loading' }, null, 'A', 0).chip, 'loading A');
  assert.equal(engineStatus({ state: 'parked' }, null, 'A', 0).phase, 'parked');
  assert.match(engineStatus({ state: 'failed' }, null, 'A', 0).placeholder, /A failed to load/);
});
