import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { choose, contextLine, contextStops, features, nearestStop, parseContext, profiles, slotContext, whenFree } from '../js/lib/setup.js';

const ids = ['Base', 'Base-DFlash2', 'Base-Long', 'Base-FP8', 'Other'];
const rows = profiles(ids.map((id,i) => ({ id, precision:i === 3 ? 'fp8' : 'bf16' })),
  ids.map((id,i) => ({ id, path:i === 4 ? '/other' : '/base', direct:i < 2, drafter:i && i < 4 ? 'dflash2' : '' })));
test('each variant stays reachable and changing quant resolves the complete registered profile', () => {
  assert.deepEqual([...new Set(rows.map(r => r.name))], ['Base','Other']);
  assert.equal(choose(rows,rows[0],'draft','DFlash2'),rows[1]);
  assert.equal(choose(rows,rows[1],'backend','Wave'),rows[2]);
  assert.equal(choose(rows,rows[0],'quant','FP8'),rows[3]);
  assert.equal(choose(rows,rows[3],'name','Other'),rows[4]);
  assert.equal(choose(rows,rows[4],'draft','DFlash2'),undefined);
});
test('path selection disambiguates equal quant and backend without accepting unknown paths', () => {
  const options = [rows[0], {...rows[0], id:'second', path:'/second'}];
  assert.equal(choose(options,rows[0],'path','/second'),options[1]);
  assert.equal(choose(options,rows[0],'path','/missing'),undefined);
});
test('features carry the server\'s spare NIC mark, whether or not the profile offers them', () => {
  const list = features({ taps:5 }, 4, 3);
  assert.deepEqual(list.map(f => [f.label, f.available, f.on, f.spareNic]), [
    ['Context radar', true, true, true],
    ['Observatory', false, false, true],
    ['Mind reader', true, false, false],
  ]);
  assert.ok(features({ taps:7 }).every(f => f.on && !f.spareNic), 'an older server sends no mark');
});
test('a load waits for a busy engine, can be stopped, and reports every other error at once', async () => {
  const fail = status => Object.assign(new Error('HTTP ' + status), { status });
  const run = (answers, stopAfter = Infinity) => {
    let calls = 0, waits = 0;
    const out = whenFree(async () => { const a = answers[calls++]; if (a instanceof Error) throw a; return a; },
      { waiting:() => {}, stopped:() => waits >= stopAfter, pause:async () => { waits++; } });
    return out.then(value => ({ value, calls }), error => ({ status:error.status, calls }));
  };
  assert.deepEqual(await run([fail(409), fail(409), 'ok']), { value:'ok', calls:3 });
  assert.deepEqual(await run([fail(400), 'ok']), { status:400, calls:1 });
  assert.deepEqual(await run([fail(409), fail(409), 'ok'], 1), { status:409, calls:1 });
});
test('the registration form previews the server\'s context split, from the same table', () => {
  const cases = JSON.parse(readFileSync(new URL('../../gaudium/tests/data/server/ctx_split.json', import.meta.url), 'utf8'));
  for (const c of cases) {
    const s = slotContext(c.total, c.slots);
    assert.equal(s.error ? null : s.perSlot, c.per_slot, `${c.total} over ${c.slots}`);
    if (!s.error) assert.ok(s.perSlot * s.slots <= c.total, 'never above the total');
  }
  assert.match(slotContext(8192, 4).error, /at least 16,384/);
  assert.equal(slotContext(1000000, 3).unused, 4672);
  assert.equal(slotContext('', 1).error, 'Enter a context length.');
  assert.equal(contextLine(262144, { total:1048576, slots:4, per_slot:262144 }), '262,144 tokens per slot · 4 slots sharing 1,048,576');
  assert.equal(contextLine(65536, { total:65536, slots:1, per_slot:65536 }), '65,536 tokens');
  assert.equal(contextLine(65536, undefined), '65,536 tokens', 'an older server sends no budget');
});
test('a typed context is read, rounded as the server rounds it, and held to what the model supports', () => {
  const limits = { step:4096, model:1048576, stops:[4096,8192,16384,262144,1048576], fits:262144, reason:'memory' };
  const read = (text, l = limits) => parseContext(text, l, 8192);
  assert.equal(read('262,144').value, 262144);
  assert.equal(read('128k').value, 131072);
  assert.equal(read('1M').value, 1048576);
  assert.deepEqual(read('100000'), { value:102400, rounded:true, over:false });
  assert.equal(read('262145').over, true, 'a size past what fits can still be asked for');
  assert.match(read('1048577').error, /up to 1,048,576/);
  for (const bad of ['', '0', '-5', '1.5k', 'lots', '1e6']) assert.ok(read(bad).error, bad);
  assert.equal(read('9000', { ...limits, model:9192 }).value, 9192, 'rounding never passes the model limit');
  assert.equal(read('8192', null).value, 8192, 'the running size is always valid');
  assert.ok(read('4096', null).error, 'nothing is offered before the server answers');
});
test('the slider holds the offered sizes and the running one, and follows a typed size', () => {
  const stops = contextStops({ stops:[4096,8192,262144] }, 253952);
  assert.deepEqual(stops, [4096,8192,253952,262144]);
  assert.equal(nearestStop(stops, 8192), 1);
  assert.equal(nearestStop(stops, 200000), 2);
  assert.deepEqual(contextStops(null, 8192), [8192]);
});
