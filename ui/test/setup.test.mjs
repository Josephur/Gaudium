import test from 'node:test';
import assert from 'node:assert/strict';
import { choose, features, profiles, whenFree } from '../js/lib/setup.js';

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
