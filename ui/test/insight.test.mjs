// Unit tests of the NIC-core readouts' state (no DOM): node --test ui/test/
import test from 'node:test';
import assert from 'node:assert/strict';
import { insightOffered, insightWanted, anyInsight, decodeHeat, applyInsight, chunkRange, minimapGrid, chunkAt, radarSnapshot, TRAIL_KEEP, heatAlpha } from '../js/lib/insight.js';
import { buildBody } from '../js/lib/api.js';
import { newSegment, applyChunk } from '../js/lib/stream.js';

const b64 = (bytes) => Buffer.from(Uint8Array.from(bytes)).toString('base64');
const radar = (heat, extra = {}) => ({ radar: { step: 3, from: 12, to: 16, chunk_tokens: 32, n: heat.length, heat: b64(heat), top: [[2, 255]], core_us: 271, ...extra } });

test('the panels show only when the server says the feature is on', () => {
  const none = { radar: false, unavailable: [] };
  assert.deepEqual(insightOffered(null), none);
  assert.deepEqual(insightOffered({}), none);
  assert.deepEqual(insightOffered({ insight: { radar: { enabled: false } } }), none);
  assert.deepEqual(insightOffered({ insight: { radar: { enabled: true } } }), { radar: true, unavailable: [] });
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
