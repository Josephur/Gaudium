// Unit tests of the NIC-core readouts' state (no DOM): node --test ui/test/
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { insightTabs, shownTab, insightOffered, insightWanted, anyInsight, optionsOff, observatoryUnavailable, decodeHeat, applyInsight, chunkRange, minimapGrid, chunkAt, radarSnapshot, TRAIL_KEEP, heatAlpha,
  probeValue, probeShare, yesStrength, mindSnapshot, mindView, tokenLabel, MIND_KEEP } from '../js/lib/insight.js';
import { buildBody } from '../js/lib/api.js';
import { newSegment, applyChunk } from '../js/lib/stream.js';

const b64 = (bytes) => Buffer.from(Uint8Array.from(bytes)).toString('base64');
const radar = (heat, extra = {}) => ({ radar: { step: 3, from: 12, to: 16, chunk_tokens: 32, n: heat.length, heat: b64(heat), top: [[2, 255]], core_us: 271, ...extra } });

test('the panels show only when the server says the feature is on', () => {
  const none = { radar: false, mind: null, steer: null, unavailable: [] };
  assert.deepEqual(insightOffered(null), none);
  assert.deepEqual(insightOffered({}), none);
  assert.deepEqual(insightOffered({ insight: { radar: { enabled: false } } }), none);
  assert.deepEqual(insightOffered({ insight: { radar: { enabled: true } } }), { radar: true, mind: null, steer: null, unavailable: [] });
  assert.equal(anyInsight(insightOffered({ a2ui: { enabled: true } })), false);
});

test('a model loaded without a feature the server runs for others says why, and asks for nothing', () => {
  const props = { insight: { request_field: 'gaudium_insight', decided: true, radar: { enabled: false, unavailable: '--context-radar is not supported by the Gemma 4 engine' } } };
  const o = insightOffered(props);
  assert.equal(o.radar, false);
  assert.equal(anyInsight(o), false);
  assert.deepEqual(o.unavailable, [{ feature: 'Context radar', why: '--context-radar is not supported by the Gemma 4 engine' }]);
  assert.equal(insightWanted(props, {}), false);
  // an empty or odd reason is not shown
  assert.deepEqual(insightOffered({ insight: { radar: { enabled: false, unavailable: '' } } }).unavailable, []);
  assert.deepEqual(insightOffered({ insight: { radar: { enabled: true, unavailable: 'x' } } }).unavailable, []);
  // the radar on, the mind reader off for this model: one panel and one reason
  const both = insightOffered({ insight: { radar: { enabled: true }, mind_reader: { enabled: false, unavailable: '--mind-reader: the probes are for another model' } } });
  assert.equal(both.radar, true);
  assert.equal(both.mind, null);
  assert.deepEqual(both.unavailable, [{ feature: 'Mind reader', why: '--mind-reader: the probes are for another model' }]);
  // per-model mind reader turned off at start or on the model page shows its reason without asking for readouts
  for (const why of ['turned off for this model (--mind-reader <model id>=off)', 'turned off for this model']) {
    const offProps = { insight: { request_field: 'gaudium_insight', decided: false, radar: { enabled: false }, mind_reader: { enabled: false, unavailable: why }, steer: { enabled: false } } };
    const offOffered = insightOffered(offProps);
    assert.equal(anyInsight(offOffered), false);
    assert.equal(insightWanted(offProps, {}), false);
    assert.deepEqual(offOffered.unavailable, [{ feature: 'Mind reader', why }]);
  }
  // multi-card Rule 8 options_off surfaces Observatory and other disabled NIC-core flags with their reason
  const multi = {
    insight: {
      request_field: 'gaudium_insight',
      decided: true,
      radar: { enabled: false, unavailable: '--context-radar uses the NIC readout core' },
      mind_reader: { enabled: false, unavailable: '--mind-reader uses the NIC readout core' },
      steer: { enabled: false, unavailable: '--steer uses the NIC steering core (ARC 48)' },
    },
    options_off: [
      { flag: '--observatory', why: '--observatory uses ARC 49, reserved for inter-card exchanges on 4-card models' },
      { flag: '--direct-nic', why: '--direct-nic uses ARC 47, reserved for inter-card exchanges on 4-card models' },
    ],
  };
  assert.equal(observatoryUnavailable(multi), '--observatory uses ARC 49, reserved for inter-card exchanges on 4-card models');
  assert.equal(optionsOff(multi).length, 2);
  assert.deepEqual(insightOffered(multi).unavailable.map((u) => u.feature), ['Context radar', 'Mind reader', 'Steering', 'Observatory']);
});

test('a request asks for the readouts only on a server that offers them, and not when the reader turned them off', () => {
  const on = { insight: { request_field: 'gaudium_insight', radar: { enabled: true } } };
  assert.equal(insightWanted(on, {}), true);
  assert.equal(insightWanted(on, { insight: false }), false);
  assert.equal(insightWanted({}, { insight: true }), false);
  assert.equal(buildBody([], { insight: true }).gaudium_insight, true);
  assert.equal('gaudium_insight' in buildBody([], { insight: false }), false);
  assert.equal('gaudium_insight' in buildBody([], {}), false);
});

test('heat bytes decode, and garbage decodes to nothing', () => {
  assert.deepEqual(Array.from(decodeHeat(b64([0, 7, 255]))), [0, 7, 255]);
  assert.equal(decodeHeat('').length, 0);
  assert.equal(decodeHeat(null).length, 0);
  assert.equal(decodeHeat('***').length, 0);
});

test('a radar member replaces the heat and leaves a fading trail', () => {
  const seg = {};
  assert.equal(applyInsight(seg, radar([0, 0, 255, 10])), true);
  const r = seg.insight.radar;
  assert.deepEqual([r.n, r.chunkTokens, r.step, r.from, r.to, r.frames], [4, 32, 3, 12, 16, 1]);
  assert.deepEqual(Array.from(r.heat), [0, 0, 255, 10]);
  assert.deepEqual(r.top, [{ chunk: 2, heat: 255 }]);
  // the next step is cold where the last was hot, and has one chunk more
  assert.equal(applyInsight(seg, radar([0, 200, 0, 0, 30], { step: 4 })), true);
  assert.deepEqual(Array.from(r.heat), [0, 200, 0, 0, 30]);
  assert.deepEqual(Array.from(r.trail).map((v) => Math.round(v)), [0, 200, Math.round(255 * TRAIL_KEEP), Math.round(10 * TRAIL_KEEP), 30]);
  assert.equal(r.frames, 2);
});

test('a member that does not add up is ignored', () => {
  const seg = {};
  assert.equal(applyInsight(seg, null), false);
  // a reply some of whose steps give no readout keeps the server's reason
  const s2 = {};
  assert.equal(applyInsight(s2, { job: 3, unavailable: 'why' }), true);
  assert.equal(s2.insight.none, 'why');
  assert.equal(applyInsight(seg, {}), false);
  assert.equal(applyInsight(seg, { radar: { n: 3, heat: b64([1, 2]) } }), false);
  assert.equal(seg.insight === undefined || seg.insight.radar === undefined || seg.insight.radar.frames === 0, true);
});

test('the stream reducer hands the member over and leaves a reply without one alone', () => {
  const seg = newSegment();
  const chunk = (extra) => JSON.stringify({ id: 'x', choices: [{ index: 0, delta: { content: 'a' }, finish_reason: null }], ...extra });
  applyChunk(seg, chunk({}), 1);
  assert.equal(seg.insight, null);
  const res = applyChunk(seg, chunk({ gaudium_insight: radar([9, 0]) }), 2);
  assert.equal(seg.insight.radar.n, 2);
  assert.equal(res.insight, true);
  assert.equal(seg.content, 'aa');
});

test('a chunk is a run of positions, and the minimap is a grid of chunks', () => {
  assert.deepEqual(chunkRange(0, 32), { from: 0, to: 32 });
  assert.deepEqual(chunkRange(17, 256), { from: 4352, to: 4608 });
  const g = minimapGrid(1024, 320);
  assert.equal(g.cols * g.rows >= 1024, true);
  assert.equal(g.cols * (g.cell + 1) - 1 <= 320, true);
  assert.deepEqual(minimapGrid(0, 320), { cols: 0, rows: 0, cell: 0 });
  // few chunks: wide cells, one row
  const few = minimapGrid(8, 320);
  assert.deepEqual([few.cols, few.rows], [8, 1]);
  // a point back to its chunk; outside the grid or past the last chunk: none
  const pitch = g.cell + 1;
  assert.equal(chunkAt(0, 0, g, 1024), 0);
  assert.equal(chunkAt(pitch * 3 + 1, pitch * 2 + 1, g, 1024), 2 * g.cols + 3);
  assert.equal(chunkAt(pitch * g.cols + 2, 0, g, 1024), -1);
  assert.equal(chunkAt(0, pitch * g.rows, g, 1024), -1);
  assert.equal(chunkAt(-1, 0, g, 1024), -1);
});

test('a radar keeps the number of the request its scores are of', () => {
  const seg = {};
  const m = radar([0, 128, 255]); m.job = 41;
  applyInsight(seg, m);
  assert.equal(seg.insight.radar.job, 41);
  assert.equal(radarSnapshot(seg.insight.radar).job, 41);
  // a member without the number (an older server) leaves it unknown, not a made-up one
  const old = {}; applyInsight(old, radar([1, 2, 3]));
  assert.equal(radarSnapshot(old.insight.radar).job, null);
});

test('what is kept with a finished message is plain data', () => {
  const seg = {};
  applyInsight(seg, radar([0, 128, 255]));
  const snap = radarSnapshot(seg.insight.radar);
  assert.deepEqual(JSON.parse(JSON.stringify(snap)), snap);
  assert.deepEqual(snap.heat, [0, 128, 255]);
  assert.equal(radarSnapshot(null), null);
  assert.equal(heatAlpha(0) > 0 && heatAlpha(255) === 1, true);
});

const mindProps = { insight: { request_field: 'gaudium_insight', radar: { enabled: false }, mind_reader: { enabled: true, layer: 47, probes: [
  { name: 'uncertain', title: 'Uncertain', applies_to: 'next', what: 'unsure of the next token', held_out: { rows: 900, accuracy: 0.91, baseline: 0.86, auc: 0.9 } },
  { name: 'code', title: 'Code', applies_to: 'token', what: 'inside a code block', held_out: { rows: 800, accuracy: 0.99, baseline: 0.7, auc: 0.999 } },
] } } };

test('the mind reader is offered with its probes and what they were measured to be worth', () => {
  const o = insightOffered(mindProps);
  assert.equal(o.radar, false);
  assert.equal(o.mind.layer, 47);
  assert.deepEqual(o.mind.probes.map((p) => [p.name, p.appliesTo]), [['uncertain', 'next'], ['code', 'token']]);
  assert.deepEqual(o.mind.probes[1].heldOut, { rows: 800, accuracy: 0.99, baseline: 0.7, auc: 0.999 });
  assert.equal(anyInsight(o), true);
  assert.equal(insightWanted(mindProps, {}), true);
  // a server that says the mind reader is off, or lists no probes, offers none
  assert.equal(insightOffered({ insight: { mind_reader: { enabled: false, probes: [] } } }).mind, null);
  assert.equal(insightOffered({ insight: { mind_reader: { enabled: true } } }).mind, null);
});

test('token texts and probe values meet by the token index, in whatever order they arrive', () => {
  const seg = {};
  assert.equal(applyInsight(seg, { tokens: { from: 0, t: ['def', ' f', '('] } }), true);
  const m = seg.insight.mind;
  assert.deepEqual(m.tokens, ['def', ' f', '(']);
  assert.equal(probeValue(m, 0, 1, 'token'), null);
  // the values of tokens 0 and 1 arrive a chunk later, those of token 2 later still
  applyInsight(seg, { probes: [{ step: 0, from: 0, v: [[0.9, -0.5], [-0.2, 0.7]], core_us: 160 }], tokens: { from: 3, t: ['x'] } });
  assert.equal(probeValue(m, 0, 0, 'token'), 0.9);
  assert.equal(probeValue(m, 1, 1, 'token'), 0.7);
  assert.equal(probeValue(m, 0, 2, 'token'), null);
  // a probe about the next token is shown on the token after the state it was read from
  assert.equal(probeValue(m, 0, 0, 'next'), null);
  assert.equal(probeValue(m, 0, 1, 'next'), 0.9);
  assert.equal(probeValue(m, 0, 2, 'next'), -0.2);
  assert.deepEqual(m.tokens, ['def', ' f', '(', 'x']);
  assert.equal(m.frames, 1);
  // shares count only tokens that have a value
  assert.equal(probeShare(m, 0, 'token'), 0.5);
  assert.equal(probeShare(m, 1, 'token'), 0.5);
  assert.equal(probeShare(m, 0, 'next'), 0.5);
  assert.equal(probeShare(null, 0, 'token'), null);
});

test('a saved reply is read with the probes it was made with, never with another file\'s', () => {
  const made = { layer: 59, probes: [{ name: 'code', title: 'Code', appliesTo: 'token', what: 'x', heldOut: { rows: 10, accuracy: 0.9, baseline: 0.6, auc: 0.95 } }] };
  const now = { layer: 47, probes: [{ name: 'lang-zh', title: 'Chinese', appliesTo: 'token', what: 'y', heldOut: null }] };
  const seg = {};
  applyInsight(seg, { tokens: { from: 0, t: ['a'] }, probes: [{ from: 0, v: [[1.5]] }] });
  const snap = mindSnapshot(seg.insight.mind, made);
  assert.deepEqual(snap.info, made);
  assert.notEqual(snap.info.probes[0], made.probes[0]);            // a copy: plain data of its own
  assert.deepEqual(JSON.parse(JSON.stringify(snap)), snap);
  // the server now runs another probes file: the saved values keep their own names
  assert.deepEqual(mindView(null, snap, now), { mind: snap, info: made });
  // a reply saved without its probes shows nothing rather than the wrong names
  assert.deepEqual(mindView(null, mindSnapshot(seg.insight.mind), now), { mind: null, info: now });
  assert.deepEqual(mindView(null, null, now), { mind: null, info: now });
  // a reply streaming without its first readout shows nothing, not the last reply's strip
  assert.deepEqual(mindView(null, snap, now, true), { mind: null, info: now });
  // a streaming reply is the running server's
  assert.deepEqual(mindView(seg.insight.mind, snap, now), { mind: seg.insight.mind, info: now });
});

test('a value is a strength of yes, and a snapshot is plain data', () => {
  assert.deepEqual([yesStrength(-3), yesStrength(0), yesStrength(0.4), yesStrength(7), yesStrength(null)], [0, 0, 0.4, 1, 0]);
  const seg = {};
  applyInsight(seg, { tokens: { from: 0, t: ['a', 'b'] }, probes: [{ from: 1, v: [[0.123456]] }] });
  const snap = mindSnapshot(seg.insight.mind);
  assert.deepEqual(snap.tokens, ['a', 'b']);
  assert.deepEqual(snap.values, [null, [0.12]]);
  assert.equal(snap.info, null);
  assert.deepEqual(JSON.parse(JSON.stringify(snap)), snap);
  assert.equal(mindSnapshot(null), null);
  assert.deepEqual(tokenLabel(' x\n'), { text: ' x↵', br: true });
  assert.deepEqual(tokenLabel('ab'), { text: 'ab', br: false });
  assert.deepEqual(tokenLabel(undefined), { text: '', br: false });
});

test('a saved long reply keeps the strip\'s tokens and each probe\'s share of the whole reply', () => {
  const info = { layer: 59, probes: [{ name: 'code', title: 'Code', appliesTo: 'token', what: 'x', heldOut: null }] };
  const seg = {};
  const n = 2000;
  applyInsight(seg, { tokens: { from: 0, t: Array.from({ length: n }, (_, i) => `t${i}`) }, probes: [{ from: 0, v: Array.from({ length: n }, (_, i) => [i < 500 ? 1 : -1]) }] });
  const snap = mindSnapshot(seg.insight.mind, info);
  assert.equal(snap.tokens.length, MIND_KEEP);
  assert.equal(snap.values.length, MIND_KEEP);
  assert.equal(snap.dropped, n - MIND_KEEP);
  assert.equal(snap.tokens[0], `t${n - MIND_KEEP}`);
  assert.equal(probeShare(snap, 0, 'token'), 0.25);                 // the whole reply's, not the kept tail's (0)
  assert.equal(probeShare(seg.insight.mind, 0, 'token'), 0.25);
});

test('the panel has a tab for each part the model has, and a choice outlasts a model without that part', () => {
  const none = { radar: false, mind: null, steer: null, unavailable: [] };
  const ids = (offered, more = {}) => insightTabs({ offered, ...more }).map((t) => t.id);
  assert.deepEqual(ids({ radar: true, mind: {}, steer: {}, unavailable: [{ feature: 'Observatory', why: 'x' }] }, { weights: {} }), ['radar', 'mind', 'steer', 'weights', 'observatory']);
  assert.deepEqual(ids({ ...none, radar: true, mind: {} }), ['radar', 'mind']);
  assert.deepEqual(ids(none, { mindInfo: {}, steerInfo: {} }), ['mind', 'steer']);   // a saved reply read by an earlier model
  assert.deepEqual(ids(none), []);
  const tabs = insightTabs({ offered: { ...none, radar: true, mind: {} } });
  assert.equal(shownTab(tabs, 'mind'), 'mind');
  assert.equal(shownTab(tabs, 'steer'), 'radar');
  assert.equal(shownTab(tabs, null), 'radar');
  assert.equal(shownTab([], 'mind'), null);
});

test('a feature the model was loaded without keeps its tab, name and place, with the reason', () => {
  const props = (mind) => ({ insight: { radar: { enabled: true }, mind_reader: mind, steer: { enabled: false, unavailable: 'no direction' } } });
  const tabs = (mind, more = {}) => insightTabs({ offered: insightOffered(props(mind)), ...more });
  const without = tabs({ enabled: false, unavailable: 'no probes' });
  assert.deepEqual(without, [
    { id: 'radar', title: 'Context radar', off: false, why: null },
    { id: 'mind', title: 'Mind reader', off: true, why: 'no probes' },
    { id: 'steer', title: 'Steering', off: true, why: 'no direction' },
  ]);
  assert.equal(shownTab(without, 'mind'), 'mind');   // it can be opened: the panel gives the reason
  assert.equal(shownTab(without, 'off'), 'radar');   // a choice saved by an earlier page
  assert.equal(shownTab(without.slice(1), null), 'mind');
  // the next model has it: the same tab in the same place, now with the part
  const withIt = tabs({ enabled: true, layer: 3, probes: [{ name: 'code' }] });
  assert.deepEqual(withIt.map((t) => [t.id, t.off]), [['radar', false], ['mind', false], ['steer', true]]);
  // a saved reply read by an earlier model has something to show, and the reason stays with it
  assert.deepEqual(tabs({ enabled: false, unavailable: 'no probes' }, { mindInfo: {} })[1], { id: 'mind', title: 'Mind reader', off: false, why: 'no probes' });
  // the first tab opened by itself is one the model has
  assert.equal(shownTab(insightTabs({ offered: { radar: false, mind: {}, steer: null, unavailable: [{ feature: 'Context radar', why: 'x' }] } }), null), 'mind');
});

test('the name of every feature that can be missing has a tab', () => {
  const off = { enabled: false, unavailable: 'x' };
  const offered = insightOffered({ insight: { radar: off, mind_reader: off, steer: off }, options_off: [{ flag: '--observatory', why: 'x' }] });
  assert.deepEqual(insightTabs({ offered }).map((t) => t.title), offered.unavailable.map((u) => u.feature));
});

test('no tab of the live view is hidden past the edge', () => {
  const css = readFileSync(new URL('../css/app.css', import.meta.url), 'utf8');
  assert.match(css, /\.insight-tabs \{ flex-wrap: wrap;/, 'its scroll bar is hidden, so a row that does not wrap hides tabs without a sign');
});
