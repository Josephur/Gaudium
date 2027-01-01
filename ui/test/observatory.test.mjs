import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import {
  bf16, cellBytes, cellCoverage, CELL_ENCODING, cellValue, expertCount, followed, frame, kept,
  HIDDEN_LIMIT_MS, HIDDEN_PAGE_MS, layerCounts, layerPeaks, livePlayback, LIVE_PAGE_MS, MAX_FRAMES,
  ordered, parseTrace, routeSlots, SCHEMA, sheetLevels, split, routed, sampledRows, SRAM_CAPACITY, timing, topCells,
  windowFor,
} from '../js/observatory/trace.js';
import { source } from '../js/observatory/source.js';
import { gpu } from '../js/observatory/gpu.js';
import { BACKGROUND_KEY } from '../js/lib/settings.js';
import { bankUnits, banks, board, buses, camera, hit, hitUnit, stack } from '../js/observatory/geometry.js';
import { chipActivity, unitActivity } from '../js/observatory/chip.js';
import { scale } from '../js/observatory/timeline.js';

const replay = readFileSync(new URL('../observatory/replay.json', import.meta.url), 'utf8');
const frames = parseTrace(replay);
const moe = windowFor(frames, 'moe-replay');
const dense = windowFor(frames, 'dense-replay');

test('both Direct captures use the same frames for HTTP, JSON export and JSON Lines', () => {
  assert.deepEqual(frames, JSON.parse(replay).frames);
  const window = frames.slice(0, 4);
  assert.deepEqual(parseTrace(JSON.stringify({schema:SCHEMA, frames:window, next:4})), window);
  assert.deepEqual(parseTrace(window.map(f => JSON.stringify(f)).join('\n')+'\n'), window);
  assert.deepEqual(parseTrace(JSON.stringify(window)), window);
  assert.deepEqual(parseTrace(JSON.stringify(window[0])), [window[0]]);
  assert.deepEqual(frame({...window[0], prompt_text:'ignored'}), window[0]);
  const prefill = windowFor(window.slice(0,1));
  assert.equal(prefill.tps, null);
  assert.equal(prefill.p95, null);
  assert.equal(prefill.count, 0);
  assert.equal(prefill.frames[0].phase, 'prefill');
  for (const data of [moe, dense]) {
    assert.equal(data.committed, 191);
    assert.equal(data.valid, data.count);
    assert.equal(data.gaps, 0);
    assert.equal(data.frames[0].step, 1);
    assert.equal(data.all[0].wall_us, data.frames[0].ttft_us);
    assert.equal(data.tps, 191e6/data.frames.reduce((a, f) => a+f.wall_us, 0));
    const t = timing(data);
    assert.equal(t.wall, t.draft+t.target+t.outside);
    assert.ok(t.wall > 0 && t.read > 0 && data.p50 <= data.p95);
    assert.equal(t.slowest.length, 5);
    assert.equal(t.slowest[0].f.wall_us, Math.max(...data.frames.map(f => f.wall_us)));
    assert.equal(t.slowest[0].f, data.frames[t.slowest[0].index]);
    assert.ok(t.slowest[0].f.wall_us >= data.p95);
  }
  assert.equal(moe.al, 1);
  assert.equal(dense.al, 191/15);
});

test('one routed step carries eight distinct expert slots per layer', () => {
  assert.equal(moe.count, 191);
  for (let i=0; i<40; i++) {
    const {counts, distinct, sampled} = layerCounts(moe.frames, i);
    assert.equal(counts.length, 256);
    assert.equal(sampled, 191);
    assert.equal(counts.reduce((a,b) => a+b, 0), 191*8);
    assert.equal(distinct, new Set(moe.frames.flatMap(f => f.routes[i])).size);
  }
  const f = moe.frames[0];
  const single = layerCounts([f], 2).counts;
  assert.deepEqual([...single.keys()].filter(i => single[i]),
    [...f.routes[2]].sort((a,b) => a-b));
  for (const records of [[], [{}], [f, f], [f, {...moe.frames[1], precision:'FP8'}]]) {
    assert.throws(() => parseTrace(JSON.stringify(records)));
  }
  for (const v of [3.5, -1, 256, null, f.routes[0][1]]) {
    const bad = structuredClone(f);
    bad.routes[0][0] = v;
    assert.throws(() => frame(bad));
  }
  assert.throws(() => parseTrace(JSON.stringify({schema:'v2', frames:[f]})));
  assert.throws(() => parseTrace(JSON.stringify(Array(MAX_FRAMES+1).fill(null))));
  assert.throws(() => parseTrace(''));
  assert.throws(() => ordered([moe.frames[1], f]));
  assert.throws(() => ordered([{...f, dropped:2}, moe.frames[1]]));
});

test('gaps count once and late rows retain wall time without fabricated expert data', () => {
  const {routes, ...rest} = moe.frames[2];
  const missing = frame({...rest, sample:'late'});
  const data = windowFor([moe.all[0], missing, moe.frames[4]]);
  assert.equal(data.count, 2);
  assert.equal(data.valid, 1);
  assert.equal(data.gaps, 3);
  assert.equal(timing(data).status.get('late'), 1);
  assert.equal(data.tps, 2e6/(missing.wall_us+moe.frames[4].wall_us));
  assert.equal(layerCounts(data.frames, 2).sampled, 1);
  assert.equal(windowFor([missing, moe.frames[4]]).gaps, 1);
  assert.equal(split({...missing, wall_us:1}).outside, null);
  for (const edit of [{sample:'ok'}, {routes}, {bf16_peaks:null}, {rows:0}, {rows:65}, {rows:1.5}, {committed:2}, {kind:'other'}, {model:''}, {layers:65}, {committed:1.5},
    {step:-1}, {backend:'unknown'}, {arc:50}, {run:'<invalid>'}, {target:{}}, {wall_us:2**48}]) {
    assert.throws(() => frame({...missing, ...edit}));
  }
  assert.throws(() => frame({...moe.all[0], committed:2}));
});

test('dense peaks retain uncommitted columns and distinguish nonfinite BF16 magnitudes', () => {
  const f = dense.frames.at(-1);
  assert.equal(f.bf16_peaks.length, 64);
  assert.ok(f.committed < f.rows);
  assert.equal(f.bf16_peaks[12].length, f.rows);
  for (const [bits, value] of [[0,0], [1,2**-133], [128,2**-126], [0x3f80,1],
    [0x4020,2.5], [0x7f80,null], [0x7fff,null]]) assert.equal(bf16(bits), value);
  const bad = structuredClone(f);
  bad.bf16_peaks[0][0] = 0x8000;
  assert.throws(() => frame(bad));
  for (const edit of [{layers:16}, {rows:8}, {channels:15}, {committed:17}, {routes:[]}]) {
    assert.throws(() => frame({...f, ...edit}));
  }
});

test('any dense model is shown by the kind its frames name, with the rows its reader sampled', () => {
  const { bf16_peaks, model, ...rest } = dense.frames[0];
  // 36 layers, 16-row steps whose reader takes the first row only
  const f = {...rest, model:'Qwen3-8B', kind:'dense', layers:36, rows:16, committed:3,
    sampled_rows:1, bf16_peaks:Array(36).fill([0x3f80])};
  assert.deepEqual(frame(f), f);
  const lbf16 = {...f, model:'Muse-Glimmer-1.5-30B', precision:'LBF16'};
  assert.deepEqual(frame(lbf16), lbf16);
  assert.deepEqual([routed(f), sampledRows(f)], [false, 1]);
  assert.equal(sampledRows(dense.frames[0]), dense.frames[0].rows);
  assert.ok(routed(moe.frames[0]) && !routed(dense.frames[0]), 'captures without a kind');
  assert.ok(chipActivity(frame(f), null).summary.peakMag === 1);
  for (const edit of [{sampled_rows:0}, {sampled_rows:17}, {sampled_rows:2}, {kind:'routed'},
    {layers:35}, {model:'a\nb'}, {model:7}]) {
    assert.throws(() => frame({...f, ...edit}), JSON.stringify(edit));
  }
  const {sampled_rows, ...unsaid} = f;
  assert.throws(() => frame(unsaid), 'one column of a 16-row step must be named');
  // two models do not share a run
  assert.throws(() => ordered([frame(f), {...frame(f), step:f.step+1, layers:52}]));
});

test('a routed step of several drafted rows is a frame, at either precision of its experts', () => {
  const f = {...moe.frames[0], kind:'routed', model:'Qwen4-35B-A3B-FP8', rows:8, committed:5, precision:'HYBRID-MOE-FP8'};
  assert.deepEqual(frame(f), f);
  assert.equal(frame({...f, precision:'FP8-WO-BF16'}).precision, 'FP8-WO-BF16');
  assert.equal(layerCounts([frame(f)], 0).sampled, 1);
  assert.throws(() => frame({...f, sampled_rows:1}));
});

test('a frame of a load with several lanes says which one it is of', () => {
  const f = {...moe.frames[0], lane:3, lanes:4};
  assert.deepEqual(frame(f), f);
  assert.ok(!('lane' in frame(moe.frames[0])));
  for (const edit of [{lane:4}, {lane:-1}, {lanes:0}, {lanes:65}, {lane:1.5}]) assert.throws(() => frame({...f, ...edit}), JSON.stringify(edit));
  const {lanes, ...alone} = f;
  assert.throws(() => frame(alone));
  // a run stays on its lane, and those of several come in turns
  const next = {...moe.frames[1], lane:3, lanes:4}, other = {...f, run:'other', lane:0};
  ordered([f, other, next, {...other, step:2}].map(frame));
  assert.throws(() => ordered([f, {...next, lane:0}].map(frame)));
});

test('a live view stays with the run it shows while other lanes step beside it', () => {
  const step = (run, lane) => ({run, lane, lanes:2});
  const turns = (n, ...runs) => Array(n).fill(runs).flat();
  const [a, b, c, d] = [step('a',0), step('b',1), step('c',0), step('d',1)];
  assert.equal(followed([a, b], undefined), 'b');
  assert.equal(followed(turns(40, a, b), 'a'), 'a');
  assert.equal(followed(turns(40, a, b), 'b'), 'b');
  // its lane takes another request
  assert.equal(followed([...turns(3, a, b), c, b], 'a'), 'b');
  assert.equal(followed([...turns(3, a, b), b, c], 'a'), 'c');
  // it is over, and its lane stays empty: some steps of the other lane tell
  assert.equal(followed([a, ...turns(8, b)], 'a'), 'a');
  assert.equal(followed([a, ...turns(9, b)], 'a'), 'b');
  // (two short requests of the other lane, not one long one)
  assert.equal(followed([a, ...turns(6, b), ...turns(6, d)], 'a'), 'a');
  // the records of the shown run have expired
  assert.equal(followed([b, d], 'a'), 'd');
  // one lane: the newest request at once, as ever
  assert.equal(followed([{run:'x'}, {run:'x'}, {run:'y'}], 'x'), 'y');
  assert.equal(followed([{run:'x'}, {run:'x'}], 'x'), 'x');
});

test('a live view keeps as many steps of every lane as of one', () => {
  const of = (n, more) => Array.from({length:n}, (_, step) => ({run:'a', step, ...more}));
  assert.equal(kept(of(600)).length, 512);
  assert.equal(kept(of(600)).at(-1).step, 599);
  assert.equal(kept(of(3000, {lane:0, lanes:4})).length, 2048);
  assert.equal(kept(of(9000, {lane:0, lanes:16})).length, MAX_FRAMES);
  assert.deepEqual(kept([]), []);
});

test('timeline tick bounds enclose flat, narrow and varied captures', () => {
  for (const values of [[0], [6730, 6754], [123, 42001], [1,2,3,4,7,8,16]]) {
    for (const tokens of [true, false]) {
      const {begin, end, ticks, inc} = scale(values, tokens);
      assert.ok(begin <= Math.min(...values) && end >= Math.max(...values));
      assert.ok(inc >= 1 && ticks > 0 && end > begin);
      if (tokens) assert.equal(begin, 0);
    }
  }
});

test('projected centers select the same layer or logical resource on both renderers', () => {
  for (const [w,h] of [[1120,610], [360,315]]) {
    for (const n of [36,40,52,64]) {
      const cam = camera(w,h,.18,.22,1,false);
      const items = stack(n,n/2,w/h);
      assert.equal(items.filter(i=>i.selected).length, 1);
      for (const p of items) assert.equal(hit(items,cam,...cam.project(p.c)), p.id);
      assert.equal(hit(items,cam,-2,-2), null);
    }
    const cam = camera(w,h,.43,.69,1,true);
    const {blocks} = board(2);
    assert.deepEqual(banks.map((_,i) => blocks.filter(p => p.id===i).length), [1,4,24,8,1]);
    assert.deepEqual(bankUnits, [1,4,24,8,1]);
    for (const p of blocks) assert.equal(hit(blocks,cam,...cam.project(p.c)), p.id);
    // every board block also names its own unit, and the 24 tensor cores are distinct
    for (const p of blocks) {
      assert.deepEqual(hitUnit(blocks,cam,...cam.project(p.c)), { bank: p.id, unit: p.unitIndex });
    }
    assert.equal(new Set(blocks.filter(p => p.id === 2).map(p => p.unitIndex)).size, 24);
    assert.equal(board(2, 5).blocks.filter(p => p.selected).length, 1);
    assert.equal(hitUnit(blocks,cam,-2,-2), null);
    assert.equal(buses.length, 13);
  }
});

test('chipActivity maps prefill, steady decode, outside spikes, dense speculation and gaps', () => {
  const prefill = chipActivity(moe.all[0], null);
  assert.equal(prefill.banks[0].standby, true);
  assert.equal(prefill.banks[0].flow, 0);
  assert.equal(prefill.banks[0].badge, 'Standby');
  assert.ok(prefill.banks[1].level > 0.75 && prefill.banks[2].level > 0.75 && prefill.banks[4].level > 0.75);

  const dec = chipActivity(moe.frames[1], moe.frames[0]);
  assert.equal(dec.banks[0].standby, false);
  assert.equal(dec.banks[0].warn, 0);
  assert.ok(dec.banks[0].flow > 0.4);
  assert.ok(dec.banks[1].level > 0.7 && dec.banks[3].warn === 0);
  assert.equal(dec.coreLevels.length, 24);
  assert.ok(dec.summary.reuseCount >= 0 && dec.summary.reuseTotal === 320);

  const spikes = windowFor(frames, 'moe-spikes');
  const slowIdx = spikes.frames.findIndex(f => f.step === 107);
  const spike = chipActivity(spikes.frames[slowIdx], spikes.frames[slowIdx - 1]);
  assert.ok(spike.banks[1].level < 0.15 && spike.banks[2].level < 0.15 && spike.banks[4].level < 0.15);
  assert.equal(spike.banks[3].warn, 1);
  assert.match(spike.banks[3].badge, /% out$/);

  const dStep = chipActivity(dense.frames[1], dense.frames[0]);
  assert.ok(dStep.banks[0].level > dec.banks[0].level);
  assert.ok(dStep.banks[4].level > dec.banks[4].level);
  assert.ok(dStep.summary.draftRatio > 0.05);

  const {routes: _omit, ...rest} = moe.frames[2];
  const late = chipActivity(frame({...rest, sample: 'late'}), moe.frames[1]);
  assert.equal(late.banks[0].warn, 1);
  assert.equal(late.banks[0].badge, 'late');
});

test('the unit inspector groups routes for display, shares bank signals, and reads optional planned SRAM', () => {
  const f = moe.frames[1], prev = moe.frames[0];
  const activity = chipActivity(f, prev);
  assert.equal(activity.routeBins.length, 24);
  assert.equal(activity.routeBins.reduce((a, b) => a + b, 0), activity.routedSlots);

  const tpc5 = unitActivity(f, prev, 2, 5, activity);
  assert.equal(tpc5.title, 'Tensor core 5');
  assert.equal(tpc5.shared, false);
  assert.ok(tpc5.level <= activity.banks[2].level + 1e-9);
  const slots = Object.fromEntries(tpc5.rows);
  assert.match(slots['Expert slots in display group'], new RegExp(`^${activity.routeBins[5]} /`));
  assert.match(tpc5.note, /groups expert routes or layer peaks/);

  // units are clamped into their bank, and single-unit banks stay single
  assert.equal(unitActivity(f, prev, 2, 99).unit, 23);
  assert.equal(unitActivity(f, prev, 0, 3).unit, 0);
  assert.equal(unitActivity(f, prev, 0, 0).label, 'ARC 49');

  // MME and eDMA have no per-unit counter in the record: shared bank signal, said out loud
  for (const bank of [1, 3]) {
    const d = unitActivity(f, prev, bank, 2, activity);
    assert.equal(d.shared, true);
    assert.equal(d.level, activity.banks[bank].level);
    assert.equal(Object.fromEntries(d.rows)['Signal basis'], 'Bank aggregate · shared');
  }

  assert.deepEqual(unitActivity(f, prev, 4, 0, activity).sram,
    { capacity: SRAM_CAPACITY, used: null, free: null });
  const cap = SRAM_CAPACITY - 2048;
  const withSram = frame({ ...f, sram_used: 12 * 1048576, sram_capacity: cap });
  assert.deepEqual(unitActivity(withSram, prev, 4, 0).sram,
    { capacity: cap, used: 12 * 1048576, free: cap - 12 * 1048576 });
  const zero = frame({ ...f, sram_used: 0, sram_capacity: cap });
  assert.deepEqual(unitActivity(zero, prev, 4, 0).sram, { capacity: cap, used: 0, free: cap });
  assert.throws(() => frame({ ...f, sram_used: cap + 1, sram_capacity: cap }));
  assert.throws(() => frame({ ...f, sram_used: SRAM_CAPACITY + 1 }));
  assert.throws(() => frame({ ...f, sram_capacity: 0 }));
});

test('the spike replay has the same routes and 48,723 µs outside submit on its slowest step', () => {
  const spikes = windowFor(frames, 'moe-spikes');
  const fast = timing(moe), slow = timing(spikes);
  assert.equal(slow.slowest[0].f.step, 107);
  assert.equal(slow.slowest[0].outside, 48723);
  assert.deepEqual(moe.frames.map(f => f.routes), spikes.frames.map(f => f.routes));
  assert.equal(slow.host, null);
  assert.equal(fast.host.upload_us, moe.frames.reduce((sum,f) => sum + f.host.upload_us, 0));
  assert.ok(fast.outside >= Object.values(fast.host).reduce((a,b) => a+b));
  assert.throws(() => frame({...moe.frames[0], host:{readout_us:1}}));
});

test('live playback follows recorded readouts, skips gaps and catches up within one poll', () => {
  const steps = [0,7000,13000,50000,52000].map((elapsed_us,step) => ({run:'a',elapsed_us,step}));
  const quick = livePlayback(steps,steps[1]);
  assert.deepEqual([0,5,6,35,43,55].map(quick), [1,1,2,2,3,4]);
  const slow = livePlayback([...steps,{run:'a',step:10,elapsed_us:640000}],steps[0]);
  assert.equal(slow(0), 4);
  assert.equal(slow(LIVE_PAGE_MS-1), 4);
  assert.equal(slow(LIVE_PAGE_MS), 5);
  const switched = livePlayback(steps.slice(1),{run:'other',elapsed_us:200000});
  assert.equal(switched(0), 0);
  assert.equal(switched(Infinity), 3);
  assert.equal(livePlayback(steps.slice(-1),steps[4])(0), 0);
});

test('dense frames carry additive 256-cell activation grids and decode monotonically', () => {
  const f = dense.frames[0];
  const raw = new Uint8Array(f.layers * 256);
  raw[0] = 0;
  raw[1] = 120; // 1.0
  raw[2] = 128; // 2.0
  raw[3] = 255; // nonfinite
  raw[5 * 256 + 42] = 160;
  const b64 = Buffer.from(raw).toString('base64');
  const withCells = frame({
    ...f,
    kind: 'dense',
    cells: { count: 256, hidden: 5120, row: 0, encoding: CELL_ENCODING, data: b64 },
  });
  assert.equal(withCells.cells.count, 256);
  assert.equal(withCells.cells.hidden, 5120);
  const decoded = cellBytes(withCells);
  assert.deepEqual(decoded, raw);
  assert.equal(cellValue(0), 0);
  assert.equal(cellValue(120), 1);
  assert.equal(cellValue(128), 2);
  assert.equal(cellValue(255), null);
  const top0 = topCells(decoded, 0, 256, 4);
  assert.deepEqual(top0.map(x => x.id), [3, 2, 1]);
  assert.deepEqual(cellCoverage([withCells, f]), { withCells: 1, decode: 2 });
  // Reject malformed cells payloads
  for (const edit of [
    { encoding: 'unknown' },
    { count: 0 },
    { count: 257 },
    { hidden: 100 },
    { row: f.committed },
    { data: 'AAAA' },
    { data: '!!!bad!!!' },
  ]) {
    assert.throws(() => frame({ ...withCells, cells: { ...withCells.cells, ...edit } }), JSON.stringify(edit));
  }
  // Routed frames must never carry dense cells
  assert.throws(() => frame({ ...moe.frames[0], kind: 'routed', cells: withCells.cells }));
});

test('routed frames support dynamic expert counts, dynamic top-k and optional bf16_peaks', () => {
  const base = moe.frames[0];
  const custom = frame({
    ...base,
    kind: 'routed',
    layers: 4,
    experts: 128,
    rows: 8,
    committed: 3,
    sampled_rows: 1,
    channels: 16,
    routes: [
      [0, 12, 64, 127],
      [1, 2, 3, 4],
      [10, 20, 30, 40],
      [5, 15, 25, 120],
    ],
    bf16_peaks: [[0x3f80], [0x4000], [0x4080], [0x7fc0]],
  });
  assert.equal(expertCount(custom), 128);
  assert.equal(routeSlots(custom), 4);
  assert.equal(sampledRows(custom), 1);
  const lc = layerCounts([custom], 0);
  assert.equal(lc.counts.length, 128);
  assert.equal(lc.distinct, 4);
  assert.equal(lc.counts[127], 1);
  // Expert ID out of declared expert range is rejected
  const oob = structuredClone(custom);
  oob.routes[0][3] = 128;
  assert.throws(() => frame(oob));
  // Mismatched top-k across layers is rejected
  const uneven = structuredClone(custom);
  uneven.routes[1].push(5);
  assert.throws(() => frame(uneven));
  // Unwatched ("idle") decode frames parse cleanly without routes/peaks/cells
  const idle = structuredClone(custom);
  delete idle.routes;
  delete idle.bf16_peaks;
  delete idle.channels;
  delete idle.sampled_rows;
  idle.sample = 'idle';
  assert.equal(frame(idle).sample, 'idle');
});

test('a dense step without cells lights whole sheets by its recorded peaks, and nothing else does', () => {
  const f = {...dense.frames[0], layers:4, rows:3, committed:2,
    bf16_peaks:[[0,0,0x4700], [0x3f80,0x4040,0x4700], [0x40e0,0,0], [0x7f80,0,0]]};
  assert.deepEqual(layerPeaks(f), [0, 3, 7, null], 'the rejected third row does not count');
  const levels = sheetLevels(f);
  assert.deepEqual([levels[0], levels[2], levels[3]], [0, 1, null]);
  assert.ok(Math.abs(levels[1] - 2/3) < 1e-12, 'log scale of the step');
  assert.equal(sheetLevels(dense.frames[0]).length, 64);
  assert.ok(sheetLevels({...f, bf16_peaks:Array(4).fill([0,0,0])}).every(v => v === 0));
  // experts and cells have squares, and a step without a sample has no light
  assert.equal(sheetLevels(moe.frames[0]), null);
  assert.equal(sheetLevels({...moe.frames[0], bf16_peaks:f.bf16_peaks}), null);
  assert.equal(sheetLevels({...f, cells:{}}), null);
  assert.equal(sheetLevels({...f, sample:'late'}), null);
  assert.equal(sheetLevels(undefined), null);
});

// The page's connection with a clock, a tab and a server of the test's own.
async function connection(frames, run, stored = new Map()) {
  const saved = ['document', 'location', 'window', 'fetch', 'setTimeout', 'clearTimeout', 'localStorage']
    .map(k => [k, Object.getOwnPropertyDescriptor(globalThis, k)]);
  const real = setTimeout, clock = performance.now;
  const seen = {asked:0, shown:[], states:[]}, on = {}, timers = new Map();
  let now = 0, id = 0;
  const settle = () => new Promise(r => real(r, 0));
  const page = {title:'Observatory', hidden:false, addEventListener:(n, f) => { on[n] = f; },
    getElementById:n => n === 'embedded-trace' ? null : {}};
  const set = (k, value) => Object.defineProperty(globalThis, k, {value, configurable:true, writable:true});
  try {
    set('document', page);
    set('location', {protocol:'http:'});
    set('window', {addEventListener:(n, f) => { on[n] = f; }});
    set('localStorage', {getItem:k => stored.get(k) ?? null, setItem:(k, v) => stored.set(k, v)});
    performance.now = () => now;
    set('setTimeout', (f, ms) => { timers.set(++id, [now+ms, f]); return id; });
    set('clearTimeout', n => timers.delete(n));
    set('fetch', async url => {
      if (url.endsWith('replay.json')) return {text:async () => replay};
      seen.asked++;
      const q = new URLSearchParams(url.split('?')[1]), since = +(q.get('since') ?? 0);
      return {ok:true, status:200, json:async () => ({schema:SCHEMA, enabled:true, stream:'s', reset:false,
        lost:0, latest:frames.length, next:frames.length, frames:frames.slice(since)})};
    });
    const input = source({show:(f, mode) => seen.shown.push([mode, f[0].run]), notify() {},
      state:text => seen.states.push(text)});
    // run the timers that are due, one after the other, as a browser does
    const pass = async ms => {
      const end = now+ms;
      for (;;) {
        await settle();
        const [n, [at, f]] = [...timers].sort((a, b) => a[1][0]-b[1][0])[0] ?? [0, [Infinity]];
        if (at > end) break;
        timers.delete(n);
        now = at;
        f();
      }
      now = end;
    };
    const hide = hidden => { page.hidden = hidden; on.visibilitychange(); };
    await run({input, seen, page, pass, hide, on});
  } finally {
    performance.now = clock;
    for (const [k, d] of saved) d ? Object.defineProperty(globalThis, k, d) : delete globalThis[k];
  }
}

test('live steps come first, and a page without any names the bundled capture a demo', async () => {
  const live = dense.frames.slice(0, 3).map(f => ({...f, run:'mine'}));
  await connection(live, async ({input, seen}) => {
    await input.start();
    assert.deepEqual(seen.shown, [['live', 'mine']]);
    assert.deepEqual(seen.states, ['Connecting', 'Live']);
    input.pause(true);
  });
  const none = [];
  await connection(none, async ({input, seen, pass}) => {
    await input.start();
    assert.deepEqual(seen.shown, [['replay', 'moe-replay']]);
    assert.equal(seen.states.at(-1), 'Demo');
    none.push(...live);
    await pass(LIVE_PAGE_MS);
    assert.deepEqual(seen.shown.at(-1), ['live', 'mine'], 'the first live step replaces the demo');
  });
});

test('a hidden page keeps the server recording for a limited time and says so in its title', async () => {
  assert.ok(HIDDEN_PAGE_MS + 4000 < 10000, 'a slow answer and the next wait stay within the server\'s 10 s');
  await connection(dense.frames.slice(0, 3), async ({input, seen, page, pass, hide}) => {
    await input.start();
    hide(true);
    await pass(60000);
    assert.match(page.title, /Recording/);
    const minute = seen.asked;
    assert.ok(minute >= 60000/HIDDEN_PAGE_MS-1 && minute <= 60000/HIDDEN_PAGE_MS+2, `${minute} requests`);
    await pass(HIDDEN_LIMIT_MS);
    assert.match(page.title, /Paused/);
    const all = seen.asked;
    await pass(HIDDEN_LIMIT_MS);
    assert.equal(seen.asked, all, 'a forgotten tab asks no more');
    hide(false);
    assert.equal(page.title, 'Observatory');
    await pass(1000);
    assert.ok(seen.asked > all+1, 'it goes on when the reader is back');
    input.pause(true);
    hide(true);
    assert.equal(page.title, 'Observatory', 'a paused page records nothing');
    const paused = seen.asked;
    await pass(60000);
    assert.equal(seen.asked, paused);
  });
});

test('with background recording switched off a hidden page sends no request, also after a reload', async () => {
  const stored = new Map(), live = dense.frames.slice(0, 3);
  await connection(live, async ({input, seen, page, pass, hide}) => {
    assert.equal(input.info().background, true, 'on until the reader says otherwise');
    await input.start();
    input.background(false);
    hide(true);
    const before = seen.asked;
    await pass(HIDDEN_LIMIT_MS);
    assert.equal(seen.asked, before);
    assert.doesNotMatch(page.title, /Recording/);
    hide(false);
    await pass(1000);
    assert.ok(seen.asked > before, 'it follows again when the reader is back');
  }, stored);
  await connection(live, async ({input, seen, page, pass, hide}) => {
    assert.equal(input.info().background, false);
    page.hidden = true;
    await input.start();
    await pass(60000);
    assert.equal(seen.asked, 0, 'a page opened in a hidden tab waits too');
    hide(false);
    await pass(1000);
    assert.deepEqual(seen.shown.at(-1), ['live', live[0].run]);
  }, stored);
});

test('a hidden page with a paused demo sends no request', async () => {
  const none = [];
  await connection(none, async ({input, seen, page, pass, hide}) => {
    await input.start();
    assert.equal(seen.states.at(-1), 'Demo');
    input.pause(true);
    hide(true);
    const before = seen.asked;
    await pass(60000);
    assert.equal(seen.asked, before);
    assert.doesNotMatch(page.title, /Recording/);
    // back in view it looks for the first live step again, which plays
    none.push(...dense.frames.slice(0, 3));
    hide(false);
    await pass(1000);
    assert.equal(seen.shown.at(-1)[0], 'live');
    hide(true);
    assert.match(page.title, /Recording/, 'the pause was the demo\'s');
    const live = seen.asked;
    await pass(60000);
    assert.ok(seen.asked > live);
  });
});

test('turning background recording off in one tab stops the hidden others', async () => {
  const stored = new Map();
  await connection(dense.frames.slice(0, 3), async ({input, seen, page, pass, hide, on}) => {
    await input.start();
    hide(true);
    await pass(20000);
    assert.match(page.title, /Recording/);
    let before = seen.asked;
    on.storage({key:'another setting'});
    await pass(0);
    assert.equal(seen.asked, before, 'other settings of the page are no reason to ask');
    stored.set(BACKGROUND_KEY, '0');
    on.storage({key:BACKGROUND_KEY});
    assert.match(page.title, /Paused/, 'at once');
    await pass(60000);
    assert.equal(seen.asked, before);
    stored.set(BACKGROUND_KEY, '1');
    on.storage({key:BACKGROUND_KEY});
    await pass(20000);
    assert.ok(seen.asked > before, 'and on again');
    before = seen.asked;
    stored.set(BACKGROUND_KEY, '0');
    await pass(60000);
    assert.equal(seen.asked, before, 'also when the event does not come');
  }, stored);
  const blocked = {get() { throw new Error('blocked'); }, set() { throw new Error('blocked'); }};
  await connection([], async ({input}) => {
    input.background(false);
    assert.equal(input.info().background, false, 'without storage the choice is this tab\'s');
  }, blocked);
  await connection([], async ({input}) => input.background(true), stored);
});

// WebGL that draws nothing and notes what the layer sheets and the marks were given.
function recorder() {
  const seen = {sheets:[], marks:[]};
  let kind, marks;
  const names = ['kind', 'marks'];
  const gl = new Proxy({
    getExtension:() => null, getParameter:() => 4096, getProgramInfoLog:() => '', isContextLost:() => false,
    getProgramParameter:(_, what) => what === 'ACTIVE_UNIFORMS' ? names.length : true,
    getActiveUniform:(_, i) => ({name:names[i]}), getUniformLocation:(_, name) => name,
    checkFramebufferStatus:() => 'FRAMEBUFFER_COMPLETE',
    uniform1i(at, v) { if (at === 'kind') kind = v; },
    uniform3fv(at, v) { if (at === 'marks') marks = [...v]; },
    // the glow is the 15th number of an instance, and 7 in the 13th says sheet
    bufferData(_, data, _use, _from, length) {
      if (data[12] === 7) seen.sheets.push(Array.from({length:length/16}, (_, i) => data[i*16+14]));
    },
    drawArrays(what, _, count) { if (what === 'POINTS' && kind === 3) seen.marks.push(marks.slice(0, count*3)); },
  }, {get:(own, k) => own[k] ?? (/^[A-Z]/.test(k) ? k : () => ({}))});
  const backend = gpu({getContext:() => gl});
  const faces = stack(4, 1, 1.5);
  const scene = {chip:false, index:1, lanes:3, committed:2, faces, selected:faces[1], blocks:faces};
  const cam = camera(900, 600, .18, .22, 1);
  return {seen, draw:(f, dirty) => backend.render(scene, cam, f, 1, 1, dirty)};
}
const peaked = peaks => ({...dense.frames[0], layers:4, rows:3, committed:2, bf16_peaks:peaks});

test('a second capture with the run, step and shape of the first lights the sheets by its own peaks', () => {
  const {seen, draw} = recorder();
  const first = peaked([[0x3f80,0,0], [0x4040,0,0], [0x40e0,0,0], [0,0,0]]);
  const second = peaked([[0x40e0,0,0], [0x4040,0,0], [0,0,0], [0x3f80,0,0]]);
  draw(first, true);
  draw(first, false);
  assert.equal(seen.sheets.length, 1, 'one step is filled once');
  draw(second, false);
  assert.equal(seen.sheets.length, 2);
  assert.notDeepEqual(seen.sheets[1], seen.sheets[0]);
  const fresh = recorder();
  fresh.draw(second, true);
  assert.deepEqual(seen.sheets[1], fresh.seen.sheets[0]);
});

test('a rejected row has no mark on the selected sheet', () => {
  const {seen, draw} = recorder();
  draw(peaked([[0,0,0], [0x3f80,0x4040,0x4700], [0,0,0], [0,0,0]]), true);
  assert.equal(seen.marks[0].length, 2*3, 'two committed rows, two marks');
  draw(peaked([[0,0,0], [0x3f80,0x4040,0], [0,0,0], [0,0,0]]), false);
  assert.deepEqual(seen.marks[1], seen.marks[0], 'the third row changes nothing');
});
