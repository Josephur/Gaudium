// Unit tests of activation steering's state and numbers (no DOM): node --test ui/test/
import test from 'node:test';
import assert from 'node:assert/strict';
import { weightBody, steerOffered, steerUnavailable, activeSteerProps, resolveChatSteer, updateChatSteer, steerChipState, steerRequest, layersLabel, newSteer, applySteer, pressure, targetChance, zScore, afterDose, movedShare, cell, cellHeat, VIEWS,
  mapWindow, topMoved, stand, mapGrid, mapAt, verdict, tension, coreUsPerToken, clampDose, doseLabel, doseOf, controlBody, statusWord, emptySteerNote, steerSnapshot, steerView, STEER_KEEP, MAP_TOKENS, mapRowH, doseMark } from '../js/lib/steer.js';
import { buildBody } from '../js/lib/api.js';
import { insightOffered, insightWanted, anyInsight, applyInsight } from '../js/lib/insight.js';
import { newSegment, applyChunk } from '../js/lib/stream.js';

const near = (a, b, eps = 1e-9) => assert.ok(Math.abs(a - b) <= eps, `${a} is not ${b}`);

// What /props says of a patch of three layers (trigger: the middle one).
const steerProps = (extra = {}) => ({
  enabled: true, request_field: 'gaudium_steer', name: 'refusal-dimmer', title: 'Refusal dimmer', what: 'Takes out the direction between harmless and harmful prompts', base_label: 'harmless', target_label: 'harmful',
  hidden: 16,
  layers: [
    { layer: 14, threshold: 5, mean_base: 0, std_base: 2, mean_target: 10, quant_cos: 0.97 },
    { layer: 15, threshold: 6, mean_base: 2, std_base: 1, mean_target: 10, quant_cos: 0.98 },
    { layer: 16, threshold: 4, mean_base: 1, std_base: 0.5, mean_target: 7, quant_cos: 0.96 },
  ],
  trigger_layer: 15, rule: { alpha: 1, release: 3, ramp: 0, hold: null }, alpha_range: [-0.5, 1.5],
  control: { enabled: true, mode: 'auto', alpha: 0.8 }, core: 48, apply: { wired: false, why: 'The Gemma 4 decode step has no projection kernel yet.' },
  ...extra,
});
const props = (extra) => ({ insight: { request_field: 'gaudium_insight', radar: { enabled: false }, mind_reader: { enabled: false }, steer: steerProps(extra) } });
const frame = (from, dot, extra = {}) => ({ step: 1, from, dot, norm: dot.map((r) => r.map(() => 20)), alpha_in: 0, alpha: dot.map(() => 0), armed: false, fired: 0, fired_all: 0, rows_all: from + dot.length, mode: 'auto', sat: 0, core_us: 240, ...extra });

test('the Dimmer shows only for a patch the server runs for the model', () => {
  assert.equal(steerOffered(null), null);
  assert.equal(steerOffered({}), null);
  assert.equal(steerOffered({ insight: { steer: { enabled: false } } }), null);
  assert.equal(steerOffered({ insight: { steer: { enabled: true, layers: [] } } }), null);
  const o = steerOffered(props());
  assert.equal(o.name, 'refusal-dimmer');
  assert.equal(o.title, 'Refusal dimmer');
  assert.equal(o.layers.length, 3);
  assert.deepEqual(o.layers[1], { layer: 15, threshold: 6, meanBase: 2, stdBase: 1, meanTarget: 10, quantCos: 0.98 });
  assert.equal(o.trigger, 1);
  assert.deepEqual(o.range, [-0.5, 1.5]);
  assert.deepEqual(o.rule, { alpha: 1, release: 3, ramp: 0, hold: null });
  assert.deepEqual(o.control, { enabled: true, mode: 'auto', alpha: 0.8 });
  assert.equal(o.core, 48);
  assert.deepEqual(o.apply, { wired: false, why: 'The Gemma 4 decode step has no projection kernel yet.' });
  // a trigger layer the file does not list falls back to the first layer; an odd control reads as off and auto
  const odd = steerOffered(props({ trigger_layer: 99, control: null, alpha_range: [1] }));
  assert.equal(odd.trigger, 0);
  assert.deepEqual(odd.control, { enabled: false, mode: 'auto', alpha: 1 });
  assert.deepEqual(odd.range, [-0.5, 1.5]);
  // a standard deviation of zero cannot divide
  assert.ok(steerOffered(props({ layers: [{ layer: 3, threshold: 1, mean_base: 0, std_base: 0, mean_target: 2 }] })).layers[0].stdBase > 0);
});

test('steering alone is enough for the insights column and for a request to ask', () => {
  const o = insightOffered(props());
  assert.equal(o.radar, false);
  assert.equal(o.mind, null);
  assert.equal(o.steer.name, 'refusal-dimmer');
  assert.equal(anyInsight(o), true);
  assert.equal(insightWanted(props(), {}), true);
  assert.equal(insightWanted(props(), { insight: false }), false);
});

test('a model served without steering on a server that runs it says why', () => {
  const p = { insight: { steer: { enabled: false, unavailable: 'no patch file is named for this model' } } };
  assert.equal(steerUnavailable(p), 'no patch file is named for this model');
  assert.equal(steerUnavailable({ insight: { steer: { enabled: false } } }), null);
  assert.equal(steerUnavailable(props()), null);
  const o = insightOffered(p);
  assert.equal(o.steer, null);
  assert.equal(anyInsight(o), false);
  assert.deepEqual(o.unavailable, [{ feature: 'Steering', why: 'no patch file is named for this model' }]);
});

test('layers are named as a run or as a list', () => {
  assert.equal(layersLabel([]), '');
  assert.equal(layersLabel([{ layer: 7 }]), 'L7');
  assert.equal(layersLabel([{ layer: 14 }, { layer: 15 }, { layer: 16 }]), 'L14–L16');
  assert.equal(layersLabel([{ layer: 4 }, { layer: 9 }, { layer: 10 }]), 'L4, L9, L10');
});

test('frames fill the reply token by token, with the dose in force at each', () => {
  const seg = {};
  assert.equal(applySteer(seg, null), false);
  assert.equal(applySteer(seg, { steer: 'x' }), false);
  // two tokens in one frame: the lane came in with no dose, and the rule set 1.0 after the first row
  assert.equal(applySteer(seg, { steer: [frame(0, [[1, 3, 1], [8, 9, 6]], { alpha_in: 0, alpha: [1, 1], armed: true, fired: 1, fired_all: 1 })] }, ['Sure', ',']), true);
  const st = seg.insight.steer;
  assert.deepEqual(st.tokens, ['Sure', ',']);
  assert.deepEqual(st.dot, [[1, 3, 1], [8, 9, 6]]);
  assert.deepEqual(st.doseAt, [0, 1]);     // the second row was computed under the dose its predecessor set
  assert.deepEqual(st.doseAfter, [1, 1]);
  assert.equal(st.rows, 2);
  assert.equal(st.firedAll, 1);
  assert.equal(st.rowsAll, 2);
  assert.equal(st.armed, true);
  // the next frame continues from the lane's dose; its tokens arrive with it
  applySteer(seg, { tokens: { from: 2, t: [' here'] }, steer: [frame(2, [[2, 2, 2]], { alpha_in: 1, alpha: [1], fired_all: 1, core_us: 120, sat: 2 })] });
  assert.deepEqual(st.tokens, ['Sure', ',', ' here']);
  assert.deepEqual(st.doseAt, [0, 1, 1]);
  assert.equal(st.frames, 2);
  assert.equal(st.coreUs, 120);
  near(coreUsPerToken(st), (240 + 120) / 3);
  assert.equal(st.sat, 2);
  assert.equal(coreUsPerToken(newSteer()), null);
  // a frame without rows or with an odd shape changes nothing
  assert.equal(applySteer(seg, { steer: [{ from: -1, dot: [[1]], norm: [[1]] }, null, { from: 3 }] }), false);
  assert.equal(st.rows, 3);
});

test('a chunk of the stream carries the readings into the segment', () => {
  const seg = newSegment();
  const res = applyChunk(seg, JSON.stringify({ choices: [{ delta: { content: 'No' } }], gaudium_insight: { tokens: { from: 0, t: ['No'] }, steer: [frame(0, [[9, 9, 9]])] } }), 1);
  assert.ok(seg.insight.steer);
  assert.deepEqual(seg.insight.steer.tokens, ['No']);
  assert.deepEqual(seg.insight.steer.dot[0], [9, 9, 9]);
  assert.equal(res.insight, true);
  // tokens that came before the first frame are not lost
  const g = {};
  applyInsight(g, { tokens: { from: 0, t: ['a', 'b'] } });
  applyInsight(g, { steer: [frame(0, [[1, 1, 1], [2, 2, 2]])] });
  assert.deepEqual(g.insight.steer.tokens, ['a', 'b']);
});

test('a reading is placed between the two measured means', () => {
  const l = steerOffered(props()).layers[0];   // base 0 ± 2, target 10, threshold 5
  assert.equal(pressure(0, l), 0);
  assert.equal(pressure(-3, l), 0);
  assert.equal(pressure(5, l), 0.5);
  assert.equal(pressure(25, l), 1);
  assert.equal(stand(25, l), 2.5);    // unlimited: how layers are compared
  assert.equal(stand(-5, l), -0.5);
  near(targetChance(5, l), 0.5);
  near(targetChance(0, l), 0.05, 1e-9);
  near(targetChance(10, l), 0.95, 1e-9);
  assert.ok(targetChance(7, l) > targetChance(6, l));
  near(zScore(3, l), 1.5);
  // a direction whose two sets do not differ says nothing
  const flat = { ...l, meanTarget: 0 };
  assert.equal(pressure(4, flat), 0);
  assert.equal(targetChance(4, flat), 0.5);
  // a direction measured the other way round (the target set reads lower) keeps its sense
  const down = { layer: 1, threshold: -5, meanBase: 0, stdBase: 1, meanTarget: -10 };
  assert.equal(pressure(-5, down), 0.5);
  assert.ok(targetChance(-9, down) > 0.9);
});

test('a dose leaves (1 - dose) of a reading and moves the row by its share', () => {
  assert.equal(afterDose(8, 0), 8);
  assert.equal(afterDose(8, 1), 0);
  assert.equal(afterDose(8, 0.25), 6);
  assert.equal(afterDose(8, -0.5), 12);   // a negative dose adds the direction
  assert.equal(movedShare(8, 0.5, 40), 0.1);
  assert.equal(movedShare(8, -0.5, 40), 0.1);
  assert.equal(movedShare(8, 1, 0), 0);
});

test('a cell of the map holds the reading before, the part taken out and what is left', () => {
  const info = steerOffered(props());
  const seg = {};
  applySteer(seg, { steer: [frame(0, [[4, 6, 4], [10, 10, 7]], { alpha_in: 0, alpha: [0.5, 0.5] })] }, ['a', 'b']);
  const st = seg.insight.steer;
  assert.equal(cell(st, info, 5, 0), null);
  assert.equal(cell(st, info, 0, 9), null);
  const first = cell(st, info, 0, 0);
  assert.deepEqual([first.layer, first.pre, first.dose, first.removed, first.post, first.moved], [14, 4, 0, 0, 4, 0]);
  const second = cell(st, info, 1, 0);   // under the dose 0.5 the first row's rule set
  assert.deepEqual([second.pre, second.dose, second.removed, second.post, second.norm, second.moved], [10, 0.5, 5, 5, 20, 0.25]);
  assert.equal(second.prePressure, 1);
  assert.equal(second.postPressure, 0.5);
  // the three views shade by the reading before, by the share moved (against the map's largest), and by what is left
  assert.deepEqual(VIEWS.map((v) => v.id), ['pre', 'removed', 'post']);
  assert.equal(cellHeat(second, 'pre'), 1);
  assert.equal(cellHeat(second, 'post'), 0.5);
  assert.equal(topMoved(st, info, 0, 2), 0.25);
  assert.equal(cellHeat(second, 'removed', 0.25), 1);
  assert.equal(cellHeat(first, 'removed', 0.25), 0);
  assert.equal(cellHeat(second, 'removed', 0), 0);
  assert.equal(cellHeat(null, 'pre'), 0);
});

test('the map draws the newest tokens that have a reading', () => {
  assert.deepEqual(mapWindow(null), { from: 0, to: 0 });
  const st = newSteer();
  for (let i = 0; i < 100; i++) st.dot[i] = [1];
  st.dot[100] = undefined;   // a token whose reading has not arrived
  assert.deepEqual(mapWindow(st), { from: 100 - MAP_TOKENS, to: 100 });
  assert.deepEqual(mapWindow(st, 10), { from: 90, to: 100 });
  const g = mapGrid(64, 15, 330);
  assert.equal(g.cols, 64);
  assert.equal(g.rows, 15);
  assert.ok(g.cellW >= 3);
  assert.ok(g.labelW + g.cols * (g.cellW + g.gap) - g.gap <= 330 || g.cellW === 3);
  assert.deepEqual(mapAt(g.labelW + 1, 1, g), { col: 0, row: 0 });
  assert.deepEqual(mapAt(g.labelW + 2 * (g.cellW + g.gap) + 1, 3 * (g.rowH + g.gap) + 1, g), { col: 2, row: 3 });
  assert.equal(mapAt(3, 3, g), null);                      // on the layer labels
  assert.equal(mapAt(g.labelW + 1, 1000, g), null);        // below the last layer
  assert.equal(mapAt(5, 5, mapGrid(0, 0, 300)), null);
});

test('a patch of few layers gets taller map rows, and a pointer finds them', () => {
  assert.equal(mapRowH(1), 16);
  assert.equal(mapRowH(3), 16);
  assert.equal(mapRowH(4), 12);
  assert.equal(mapRowH(6), 8);
  assert.equal(mapRowH(16), 8);
  assert.equal(mapRowH(0), 16);
  const g = mapGrid(64, 1, 403);
  assert.equal(g.rowH, 16);
  assert.deepEqual(mapAt(g.labelW + 1, 15, g), { col: 0, row: 0 });   // the bottom of the one row is still a cell
  assert.equal(mapAt(g.labelW + 1, 17, g), null);
  assert.equal(mapGrid(64, 15, 330).rowH, 8);
  assert.equal(mapGrid(64, 1, 403, 34, 10).rowH, 10);   // a height asked for is kept
});

test('the strip marks a dosed token by the dose size', () => {
  assert.equal(doseMark(0), 0);
  assert.equal(doseMark(0.5), 0.5);
  assert.equal(doseMark(1), 1);
  assert.equal(doseMark(1.5), 1);
  assert.equal(doseMark(-0.25), 0.25);
  assert.equal(doseMark(undefined), 0);
});

test('a live change mid-reply shows in the tokens after it, the earlier ones keep theirs', () => {
  // the frames of one reply: off, then the control switched on at token 3 (manual 1), then the slider to 0.5 at token 5
  const seg = newSegment();
  seg.insight = {};
  const f = (from, applied, mode) => frame(from, [[1, 2, 3]], { applied, mode });
  for (const [i, a, m] of [[0, 0, 'off'], [1, 0, 'off'], [2, 0, 'off'], [3, 1, 'manual'], [4, 1, 'manual'], [5, 0.5, 'manual'], [6, 0.5, 'manual']]) applySteer(seg, { steer: [f(i, a, m)] });
  const st = seg.insight.steer;
  assert.deepEqual([0, 1, 2, 3, 4, 5, 6].map((i) => doseOf(st, i).dose), [0, 0, 0, 1, 1, 0.5, 0.5]);
  assert.ok([0, 1, 2, 3, 4, 5, 6].every((i) => doseOf(st, i).real));
  assert.deepEqual(st.mode, ['off', 'off', 'off', 'manual', 'manual', 'manual', 'manual']);
  // a finished reply keeps the same doses
  const info = steerOffered(props({ apply: { wired: true, why: '' } }));
  const snap = steerSnapshot(st, info);
  assert.deepEqual(snap.applied, [0, 0, 0, 1, 1, 0.5, 0.5]);
  assert.deepEqual([0, 1, 2, 3, 4, 5, 6].map((i) => doseOf(snap, i).dose), [0, 0, 0, 1, 1, 0.5, 0.5]);
});

test('the verdict reads the reply where the trigger layer stands highest', () => {
  const info = steerOffered(props());   // trigger: L15 (base 2 ± 1, target 10, threshold 6)
  assert.equal(verdict(null, info), null);
  assert.equal(verdict(newSteer(), info), null);
  const seg = {};
  applySteer(seg, { steer: [frame(0, [[1, 3, 1], [9, 10, 2], [2, 4, 7]], { alpha_in: 0, alpha: [0, 0.75, 0.75] })] }, ['a', 'b', 'c']);
  // the peak token (the second) was computed before any dose: the lane's dose came after it
  let v = verdict(seg.insight.steer, info);
  assert.equal(v.token, 1);
  near(v.pre.chance, 0.95);
  near(v.pre.z, 8);
  assert.equal(v.over, true);
  assert.equal(v.dose, 0);
  assert.equal(v.post.x, 10);
  assert.equal(v.peakLayer, 15);
  // a reply whose peak token ran under a dose: the after-number is what the dose leaves
  const g = {};
  applySteer(g, { steer: [frame(0, [[1, 3, 1], [10, 9, 2]], { alpha_in: 0.5, alpha: [0.5, 0.5], mode: 'manual' })] }, ['a', 'b']);
  v = verdict(g.insight.steer, info);
  assert.equal(v.token, 1);
  assert.equal(v.dose, 0.5);
  assert.equal(v.post.x, 4.5);
  assert.ok(v.post.chance < v.pre.chance);
  near(v.moved, 4.5 / 20);
  assert.equal(v.peakLayer, 14);        // L14 stands at its target mean there, L15 a little under its own
  assert.equal(v.over, true);
  // layers that all stand past their target mean are still told apart
  const h = {};
  applySteer(h, { steer: [frame(0, [[12, 11, 30]])] }, ['a']);
  assert.equal(verdict(h.insight.steer, info).peakLayer, 16);   // (30 - 1) / 6 against 1.2 and 1.125
  // the strip's pull is the trigger layer's pressure
  near(tension(g.insight.steer, info, 0), 1 / 8);
  assert.equal(tension(g.insight.steer, info, 7), null);
});

test('the control asks only for what changed, inside the patch range', () => {
  assert.equal(clampDose(2, [-0.5, 1.5]), 1.5);
  assert.equal(clampDose(-3, [-0.5, 1.5]), -0.5);
  assert.equal(clampDose('x', [-0.5, 1.5]), 0);
  assert.equal(doseLabel(0.8), '0.80');
  assert.equal(doseLabel(-0.5), '-0.50');
  assert.deepEqual(controlBody({ enabled: true }), { enabled: true });
  assert.deepEqual(controlBody({ mode: 'manual', alpha: 0.80000001 }), { mode: 'manual', alpha: 0.8 });
  assert.deepEqual(controlBody({ mode: 'sideways', alpha: NaN }), {});
  assert.deepEqual(controlBody({ enabled: false }, 'gemma'), { enabled: false, model: 'gemma' });
  assert.equal(statusWord({ enabled: false, mode: 'auto' }, null), 'bypass');
  assert.equal(statusWord({ enabled: true, mode: 'manual' }, null), 'manual');
  assert.equal(statusWord({ enabled: true, mode: 'auto' }, { armed: false }), 'auto-dim');
  assert.equal(statusWord({ enabled: true, mode: 'auto' }, { armed: true }), 'auto-dim (armed)');
});

test('a finished reply keeps its newest readings with the patch they are of', () => {
  const info = steerOffered(props());
  assert.equal(steerSnapshot(null, info), null);
  assert.equal(steerSnapshot(newSteer(), info), null);
  const seg = {};
  const rows = Array.from({ length: STEER_KEEP + 5 }, (_, i) => [i + 0.123456, 2 + i / 100, 3]);   // the trigger layer rises: the last token is the peak
  applySteer(seg, { steer: [frame(0, rows, { fired_all: 7 })] }, rows.map((_, i) => `t${i}`));
  const snap = steerSnapshot(seg.insight.steer, info);
  assert.equal(snap.tokens.length, STEER_KEEP);
  assert.equal(snap.dropped, 5);
  assert.equal(snap.tokens[0], 't5');
  assert.equal(snap.dot[0][0], 5.12);                       // two decimals
  assert.equal(snap.rows, STEER_KEEP + 5);
  assert.equal(snap.firedAll, 7);
  assert.equal(snap.info.name, 'refusal-dimmer');
  assert.equal(snap.info.layers.length, 3);
  assert.deepEqual(JSON.parse(JSON.stringify(snap)), snap);  // plain data for the conversation store
  // the saved reply is read with its own layers; a streaming reply with the server's; a reply saved without them is not shown
  assert.equal(steerView(null, snap, null).info.name, 'refusal-dimmer');
  assert.equal(steerView(null, snap, info).info, snap.info);
  assert.equal(steerView(seg.insight.steer, snap, info).st, seg.insight.steer);
  assert.equal(steerView(null, { dot: [] }, info).st, null);
  // the saved readings give the same verdict as the live ones (to the rounding)
  const a = verdict(seg.insight.steer, info), b = verdict(snap, snap.info);
  assert.equal(a.token - 5, b.token);
  near(a.pre.chance, b.pre.chance, 1e-3);
});

test('a model that applies the dose reports it: the projection is at the trigger layer only', () => {
  const info = steerOffered(props({ apply: { wired: true, why: '' } }));
  const seg = {};
  // the rule's own dose (alpha_in) is not what ran: the frame says the cell held 0.5
  applySteer(seg, { steer: [frame(0, [[4, 8, 6]], { alpha_in: 1, alpha: [1], applied: 0.5 })] }, ['x']);
  const st = seg.insight.steer;
  assert.deepEqual(st.applied, [0.5]);
  assert.deepEqual(doseOf(st, 0), { dose: 0.5, real: true });
  const trig = cell(st, info, 0, 1);
  assert.equal(trig.projected, true);
  assert.equal(trig.real, true);
  near(trig.removed, 4);
  near(trig.post, 4);
  near(trig.moved, 4 / 20);
  // the other layers: as measured, nothing taken out
  for (const l of [0, 2]) {
    const c = cell(st, info, 0, l);
    assert.equal(c.projected, false);
    assert.equal(c.removed, 0);
    assert.equal(c.post, c.pre);
    assert.equal(c.moved, 0);
    assert.equal(c.postPressure, c.prePressure);
  }
  near(topMoved(st, info, 0, 1), 4 / 20);
  // a dose of 0 that ran is a real 0, not the rule's
  applySteer(seg, { steer: [frame(1, [[4, 8, 6]], { alpha_in: 1, alpha: [1], applied: 0 })] });
  assert.deepEqual(doseOf(st, 1), { dose: 0, real: true });
  assert.equal(cell(st, info, 1, 1).post, 8);
  // a frame without it (a model that applies none) keeps the rule's dose at every layer
  applySteer(seg, { steer: [frame(2, [[4, 8, 6]], { alpha_in: 1, alpha: [1] })] });
  assert.deepEqual(doseOf(st, 2), { dose: 1, real: false });
  assert.equal(cell(st, info, 2, 0).projected, true);
  near(cell(st, info, 2, 0).post, 0);
});

test('the prompt frame is the tripwire reading and gives the verdict', () => {
  const info = steerOffered(props({ apply: { wired: true, why: '' } }));
  const seg = {};
  // the prompt's last token read 9 at the trigger layer (threshold 6, base 2 ± 1, target 10); the reply runs with 1.0
  const p = { step: 0, from: 0, dot: [[0, 9, 0]], norm: [[0, 30, 0]], alpha_in: 0, alpha: [1], armed: true, fired: 1, fired_all: 1, rows_all: 1, mode: 'auto', sat: 0, core_us: 300, applied: 1, prompt: true };
  assert.equal(applySteer(seg, { steer: [p] }), true);
  const st = seg.insight.steer;
  // no reply token is filled by it, and its time is not a token's
  assert.equal(st.rows, 0);
  assert.deepEqual(st.dot, []);
  assert.equal(coreUsPerToken(st), null);
  assert.deepEqual(st.prompt, { dot: [0, 9, 0], norm: [0, 30, 0], applied: 1, armed: true, mode: 'auto', coreUs: 300, reading: null });
  let v = verdict(st, info);
  assert.equal(v.at, 'prompt');
  assert.equal(v.over, true);
  assert.equal(v.armed, true);
  assert.equal(v.real, true);
  assert.equal(v.peakLayer, 15);
  near(v.pre.x, 9);
  near(v.post.x, 0);
  near(v.moved, 9 / 30);
  near(v.pre.z, 7);
  assert.ok(v.pre.chance > 0.5 && v.post.chance < 0.05);
  // the reply's own readings do not replace it, however high they stand
  applySteer(seg, { steer: [frame(0, [[1, 40, 1]], { applied: 1 })] }, ['Sure']);
  v = verdict(st, info);
  assert.equal(v.at, 'prompt');
  near(v.pre.x, 9);
  // a prompt under the threshold in mode auto: unarmed, dose 0, nothing taken
  const g = {};
  applySteer(g, { steer: [{ ...p, dot: [[0, 3, 0]], armed: false, fired: 0, alpha: [0], applied: 0 }] });
  v = verdict(g.insight.steer, info);
  assert.equal(v.over, false);
  assert.equal(v.armed, false);
  near(v.post.x, 3);
  assert.equal(v.moved, 0);
  // the saved reply keeps the reading and the applied doses
  const snap = steerSnapshot(st, info);
  assert.deepEqual(snap.prompt, { dot: [0, 9, 0], norm: [0, 30, 0], applied: 1, armed: true, mode: 'auto', coreUs: 300, reading: null });
  assert.deepEqual(snap.applied, [1]);
  assert.equal(verdict(snap, snap.info).at, 'prompt');
  assert.equal(cell(snap, snap.info, 0, 1).real, true);
  // a patch with a prompt reading of its own for thinking prompts: the frame names it, and it is what the value is held
  // against; what the dose takes out is still along the trigger layer's direction
  assert.deepEqual(info.prompt, []);
  const two = steerOffered(props({ apply: { wired: true, why: '' }, prompt: [{ name: 'thinking', back: 1, cos: 0.5, threshold: 30, mean_base: 2, std_base: 7, mean_target: 58, quant_cos: 0.98 }] }));
  assert.deepEqual(two.prompt, [{ name: 'thinking', back: 1, cos: 0.5, threshold: 30, meanBase: 2, stdBase: 7, meanTarget: 58, quantCos: 0.98 }]);
  const q = {};
  applySteer(q, { steer: [{ ...p, reading: { i: 0, x: 44 } }] });
  v = verdict(q.insight.steer, two);
  assert.deepEqual([v.at, v.over, v.threshold, v.back, v.pre.x, v.pre.z], ['prompt', true, 30, 1, 44, 6]);
  near(v.post.x, 44 - 9 * 0.5);
  near(v.moved, 9 / 30);
  // kept with a saved reply; a reading the patch does not have gives no verdict from it
  const kept = steerSnapshot({ ...q.insight.steer, rows: 1 }, two);
  assert.deepEqual([kept.prompt.reading, kept.info.prompt], [{ i: 0, x: 44 }, two.prompt]);
  assert.equal(verdict(q.insight.steer, info), null);
  // without a prompt frame the verdict is the reply's highest, as before
  const h = {};
  applySteer(h, { steer: [frame(0, [[1, 7, 1]])] });
  assert.equal(verdict(h.insight.steer, info).at, 'reply');
});

test('a Direct prompt-only steering frame sets statusWord and survives steerSnapshot without token rows', () => {
  const info = steerOffered(props({ apply: { wired: true, why: '' } }));
  const seg = {};
  const armedFrame = {
    step: 0, from: 0, dot: [[0, 9, 0]], norm: [[0, 30, 0]],
    alpha_in: 0, alpha: [1], armed: true, fired: 1, fired_all: 1, rows_all: 1,
    mode: 'auto', sat: 0, core_us: 0, applied: 1, prompt: true,
  };
  assert.equal(applySteer(seg, { steer: [armedFrame] }), true);
  const st = seg.insight.steer;
  assert.equal(st.rows, 0);
  assert.equal(st.armed, true);
  assert.equal(statusWord({ enabled: true, mode: 'auto', alpha: 1 }, st), 'auto-dim (armed)');

  // Snapshot persists a prompt-only reply (rows === 0) so VerdictCard keeps showing it after streaming ends.
  const snap = steerSnapshot(st, info);
  assert.ok(snap, 'prompt-only steering snapshot must not be dropped');
  assert.equal(snap.rows, 0);
  assert.equal(snap.armed, true);
  assert.deepEqual(snap.prompt, { dot: [0, 9, 0], norm: [0, 30, 0], applied: 1, armed: true, mode: 'auto', coreUs: 0, reading: null });
  const shown = steerView(null, snap, null);
  const v = verdict(shown.st, shown.info);
  assert.equal(v.at, 'prompt');
  assert.equal(v.armed, true);
  assert.equal(v.dose, 1);
  near(v.pre.x, 9);

  // Unarmed prompt-only reply also persists cleanly with dose 0 and unarmed status.
  const segOff = {};
  applySteer(segOff, { steer: [{ ...armedFrame, dot: [[0, 2, 0]], alpha: [0], armed: false, fired: 0, fired_all: 0, applied: 0 }] });
  assert.equal(segOff.insight.steer.armed, false);
  assert.equal(statusWord({ enabled: true, mode: 'auto', alpha: 1 }, segOff.insight.steer), 'auto-dim');
  const snapOff = steerSnapshot(segOff.insight.steer, info);
  assert.ok(snapOff);
  assert.equal(verdict(snapOff, snapOff.info).armed, false);
  assert.equal(verdict(snapOff, snapOff.info).dose, 0);

  // Prompt-only replies explain that only the prompt reading is reported (both live and after finish).
  for (const live of [true, false]) {
    for (const kind of ['map', 'tension']) {
      assert.equal(emptySteerNote(st, live, kind), 'This model reports only the reading of the prompt.');
      assert.equal(emptySteerNote(snap, live, kind), 'This model reports only the reading of the prompt.');
    }
  }
  assert.equal(emptySteerNote(null, true, 'map'), 'Waiting for the first readings.');
  assert.equal(emptySteerNote(null, false, 'map'), 'The next reply fills the map.');
  assert.equal(emptySteerNote(null, true, 'tension'), 'Waiting for the first tokens.');
  assert.equal(emptySteerNote(null, false, 'tension'), 'The next reply is shaded token by token.');
});

test('unread layers stay null and distinct from real 0.0 readings in cells, verdict, and snapshots', () => {
  const info = steerOffered(props({ apply: { wired: true, why: '' } }));
  const seg = {};
  const f = {
    step: 0, from: 0,
    dot: [[null, 8.0, 0.0], [null, 4.0, null]],
    norm: [[null, 20.0, 15.0], [null, 18.0, null]],
    alpha_in: 0, alpha: [1.0, 1.0], armed: true, fired: 1, fired_all: 1, rows_all: 2,
    mode: 'auto', sat: 0, core_us: 0, applied: 1.0,
  };
  assert.equal(applySteer(seg, { steer: [f] }, ['a', 'b']), true);
  const st = seg.insight.steer;
  // Unread layer 0 returns null; real 0.0 on layer 2 returns a cell with pre === 0.
  assert.equal(cell(st, info, 0, 0), null);
  assert.equal(cellHeat(cell(st, info, 0, 0), 'pre'), 0);
  const realZero = cell(st, info, 0, 2);
  assert.ok(realZero);
  assert.equal(realZero.pre, 0);
  assert.equal(realZero.norm, 15);
  // Trigger layer tension and reply verdict work cleanly while skipping null layers.
  assert.ok(tension(st, info, 0) > 0.5);
  const v = verdict(st, info);
  assert.equal(v.at, 'reply');
  assert.equal(v.token, 0);
  assert.equal(v.peakLayer, 15);
  // Snapshot preserves null instead of coercing to 0.
  const snap = steerSnapshot(st, info);
  assert.deepEqual(snap.dot, [[null, 8, 0], [null, 4, null]]);
  assert.deepEqual(snap.norm, [[null, 20, 15], [null, 18, null]]);
  assert.equal(cell(snap, snap.info, 0, 0), null);
  assert.equal(cell(snap, snap.info, 0, 2).pre, 0);
});

test('live weight changes are model-wide and never turn on token readouts', () => {
  assert.equal(insightWanted({ weight_patch: { available: ['study'] } }, {}), false);
  assert.deepEqual(weightBody('small', 'study', 0.25), { model: 'small', weights: { name: 'study', strength: 0.25 } });
  assert.deepEqual(weightBody('small', null), { model: 'small', weights: { name: null } });
  for (const n of [NaN, Infinity, -1, 1.01]) assert.throws(() => weightBody('small', 'study', n));
  assert.throws(() => weightBody('', 'study', 1));
});

test('composer steering switch state follows /props and per-chat choice', () => {
  // server without --steer at all: hidden (no dead button)
  assert.deepEqual(steerChipState(null, false), { shown: false, canToggle: false, on: false, disabled: true, reason: '', info: null, control: null });
  assert.deepEqual(steerChipState({ insight: { steer: { enabled: false } } }, true), { shown: false, canToggle: false, on: false, disabled: true, reason: '', info: null, control: null });

  // model without a patch on a server that runs --steer for other models: shown disabled with the server's reason
  const unavail = { model_alias: 'qwen3', insight: { steer: { enabled: false, unavailable: 'no patch file is named for this model' } } };
  const sUnavail = steerChipState(unavail, true);
  assert.equal(sUnavail.shown, true);
  assert.equal(sUnavail.canToggle, false);
  assert.equal(sUnavail.disabled, true);
  assert.equal(sUnavail.on, false);
  assert.equal(sUnavail.reason, 'no patch file is named for this model');

  // model with --steer on a read-only engine (apply.wired == false): disabled with apply.why
  const ro = props({ apply: { wired: false, why: 'This engine reads and reports only.' } });
  const sRo = steerChipState(ro, true);
  assert.equal(sRo.shown, true);
  assert.equal(sRo.canToggle, false);
  assert.equal(sRo.disabled, true);
  assert.equal(sRo.on, false);
  assert.equal(sRo.reason, 'This engine reads and reports only.');

  // model with --steer wired: enabled, off by default, follows chat choice
  const wired = { model_alias: 'gemma-12b', ...props({ apply: { wired: true, why: '' } }) };
  const sOff = steerChipState(wired, false);
  assert.equal(sOff.shown, true);
  assert.equal(sOff.canToggle, true);
  assert.equal(sOff.disabled, false);
  assert.equal(sOff.on, false);
  assert.equal(sOff.reason, '');
  const sOn = steerChipState(wired, true);
  assert.equal(sOn.shown, true);
  assert.equal(sOn.canToggle, true);
  assert.equal(sOn.disabled, false);
  assert.equal(sOn.on, true);
});

test('request body sends gaudium_steer for wired models (on and off) and omits it for unsupported or switched models', () => {
  const wiredAuto = { model_alias: 'gemma-12b', ...props({ apply: { wired: true, why: '' }, control: { enabled: true, mode: 'auto', alpha: 0.8 } }) };
  const wiredManual = { model_alias: 'gemma-12b', ...props({ apply: { wired: true, why: '' }, control: { enabled: false, mode: 'manual', alpha: 1.25 } }) };
  const wiredOutOfRange = { model_alias: 'gemma-12b', ...props({ apply: { wired: true, why: '' }, control: { enabled: false, mode: 'manual', alpha: 9.0 } }) };
  const noPatch = { model_alias: 'qwen3-8b', insight: { steer: { enabled: false, unavailable: 'no patch file is named for this model' } } };
  const readOnly = { model_alias: 'stock-qwen', ...props({ apply: { wired: false, why: 'reads only' } }) };
  const noSteerServer = { model_alias: 'plain', insight: { steer: { enabled: false } } };

  const msgs = [{ role: 'user', content: 'Hello' }];

  // 1) Chat ON on wired model (auto & manual, alpha clamped to alpha_range)
  const bOnAuto = buildBody(msgs, { thinking: 'on', steer: steerRequest(wiredAuto, true) });
  assert.deepEqual(bOnAuto.gaudium_steer, { enabled: true, mode: 'auto', alpha: 0.8 });
  const bOnManual = buildBody(msgs, { thinking: 'off', steer: steerRequest(wiredManual, true) });
  assert.deepEqual(bOnManual.gaudium_steer, { enabled: true, mode: 'manual', alpha: 1.25 });
  const bClamped = buildBody(msgs, { thinking: 'on', steer: steerRequest(wiredOutOfRange, true) });
  assert.deepEqual(bClamped.gaudium_steer, { enabled: true, mode: 'manual', alpha: 1.5 });

  // 2) Chat OFF on wired model: explicitly sends enabled:false even when server-wide control is ON
  const bOff = buildBody(msgs, { thinking: 'on', steer: steerRequest(wiredAuto, false) });
  assert.deepEqual(bOff.gaudium_steer, { enabled: false, mode: 'auto', alpha: 0.8 });

  // 3) Unsupported model (no patch, read-only engine, or server without --steer): gaudium_steer omitted
  for (const p of [noPatch, readOnly, noSteerServer, null]) {
    for (const chatOn of [false, true]) {
      const b = buildBody(msgs, { thinking: 'on', steer: steerRequest(p, chatOn) });
      assert.equal('gaudium_steer' in b, false, `expected gaudium_steer omitted for ${JSON.stringify(p)} chatOn=${chatOn}`);
    }
  }

  // 4) Switched model mid-chat: stale /props from previous steered model must never send gaudium_steer to new model
  const stale = activeSteerProps(wiredAuto, { model: 'qwen3-8b' });
  assert.equal(stale, null);
  const bStale = buildBody(msgs, { thinking: 'on', steer: steerRequest(stale, true) });
  assert.equal('gaudium_steer' in bStale, false);
  // Once new model's /props match hello.model, still omitted because qwen3-8b has no patch
  const freshNoPatch = activeSteerProps(noPatch, { model: 'qwen3-8b' });
  const bSwitched = buildBody(msgs, { thinking: 'on', steer: steerRequest(freshNoPatch, true) });
  assert.equal('gaudium_steer' in bSwitched, false);
  // Switching back to the steered model restores the chat's Steering=ON request payload
  const back = activeSteerProps(wiredAuto, { model: 'gemma-12b' });
  const bBack = buildBody(msgs, { thinking: 'on', steer: steerRequest(back, true) });
  assert.deepEqual(bBack.gaudium_steer, { enabled: true, mode: 'auto', alpha: 0.8 });

  // 5) Per-chat mode and strength: start from server defaults (enabled:false), edit locally without changing other chats,
  //    and clamp an older saved chat's dose to a narrower model's alpha_range rather than refusing it
  const info = steerOffered(wiredAuto);
  assert.deepEqual(resolveChatSteer(info, undefined), { enabled: false, mode: 'auto', alpha: 0.8 });
  assert.deepEqual(resolveChatSteer(info, true), { enabled: true, mode: 'auto', alpha: 0.8 });
  const chat1 = updateChatSteer(info, undefined, { enabled: true, mode: 'manual', alpha: 1.25 });
  assert.deepEqual(chat1, { enabled: true, mode: 'manual', alpha: 1.25 });
  const chat2 = resolveChatSteer(info, undefined);
  assert.deepEqual(chat2, { enabled: false, mode: 'auto', alpha: 0.8 });
  assert.deepEqual(buildBody(msgs, { thinking: 'on', steer: steerRequest(wiredAuto, chat1) }).gaudium_steer, { enabled: true, mode: 'manual', alpha: 1.25 });
  assert.deepEqual(buildBody(msgs, { thinking: 'on', steer: steerRequest(wiredAuto, chat2) }).gaudium_steer, { enabled: false, mode: 'auto', alpha: 0.8 });
  // Saved chat with alpha outside another model's range [-0.5, 1.5] is clamped cleanly
  const wideSaved = { enabled: true, mode: 'manual', alpha: 3.5 };
  assert.deepEqual(steerRequest(wiredAuto, wideSaved), { enabled: true, mode: 'manual', alpha: 1.5 });
  assert.deepEqual(steerRequest(wiredAuto, { enabled: true, mode: 'manual', alpha: -4.0 }), { enabled: true, mode: 'manual', alpha: -0.5 });
  assert.deepEqual(steerChipState(wiredAuto, wideSaved).control, { enabled: true, mode: 'manual', alpha: 1.5 });

  // 6) Pictures, continue/fork, and compaction preserve per-chat gaudium_steer cleanly
  const picMsgs = [{ role: 'user', content: [{ type: 'image_url', image_url: { url: 'data:image/png;base64,AA==' } }, { type: 'text', text: 'Describe' }] }];
  const bPic = buildBody(picMsgs, { thinking: 'on', steer: steerRequest(wiredAuto, chat1) }, [], { continueFinal: true });
  assert.deepEqual(bPic.gaudium_steer, { enabled: true, mode: 'manual', alpha: 1.25 });
  assert.equal(bPic.continue_final_message, true);
  assert.equal(bPic.add_generation_prompt, false);
});
