import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { cacheRamLine, choose, draftClash, contextLine, contextStops, features, keptHelp, liveViews, losesImages, nearestStop, parseContext, plePart, profiles, setupDraftChoices, setupDraftHelp, slotContext, contextFacts, loadInfo, imagePart, restartWords, roomOf, roomRefused } from '../js/lib/setup.js';
import { isDraft, restarting, setupJobs, stopLine, stopTime } from '../js/lib/setupjob.js';
import { HttpError, STOPPING, UNREACHABLE, isUnreachable, persist, requestJson } from '../js/lib/net.js';
import { ENGINE_READS, readEngine, stopping } from '../js/lib/api.js';

const ids = ['Base', 'Base-DFlash2', 'Base-Long', 'Base-FP8', 'Other'];
const rows = profiles(ids.map((id,i) => ({ id, precision:i === 3 ? 'fp8' : 'bf16' })),
  ids.map((id,i) => ({ id, path:i === 4 ? '/other' : '/base', direct:i < 2, drafter:i && i < 4 ? 'dflash2' : '' })));
test('each variant stays reachable and changing quant resolves the complete registered profile', () => {
  assert.deepEqual([...new Set(rows.map(r => r.name))], ['Base','Other']);
  assert.equal(choose(rows,rows[0],'draft','DFlash2'),rows[1]);
  assert.equal(choose(rows,rows[1],'backend','Server'),rows[2]);
  assert.equal(choose(rows,rows[0],'quant','FP8'),rows[3]);
  assert.equal(choose(rows,rows[3],'name','Other'),rows[4]);
  assert.equal(choose(rows,rows[4],'draft','DFlash2'),undefined);
});
test('backend labels follow the engine status and setup catalog', () => {
  const models = [{ id:'chat' }, { id:'embedding' }, { id:'unlisted' }];
  const catalog = [{ id:'chat', direct:true }, { id:'embedding', direct:true, embedding:true }];
  assert.deepEqual(profiles(models, catalog, false).map(r => r.backend), ['Direct', 'Embedding', 'Server']);
  assert.equal(profiles(models, [{ id:'chat', direct:false }], true)[0].backend, 'Mock');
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
  // a model started with `--mind-reader <id>=off` arrives with bit 4 in `taps` and `disabled`:
  // Mind reader is available and unchecked, and toggling bit 4 switches it on and off
  const startOff = { taps:7, disabled:4 };
  assert.deepEqual(features(startOff, startOff.disabled, 7).map(f => [f.label, f.available, f.on]), [
    ['Context radar', true, true],
    ['Observatory', true, true],
    ['Mind reader', true, false],
  ]);
  assert.deepEqual(features(startOff, startOff.disabled ^ 4, 7).map(f => [f.label, f.available, f.on]), [
    ['Context radar', true, true],
    ['Observatory', true, true],
    ['Mind reader', true, true],
  ]);
});
test('a load waits for a busy engine, can be stopped, and reports every other error at once', async () => {
  const fail = status => Object.assign(new Error('HTTP ' + status), { status });
  const run = (answers, stopAfter = Infinity) => {
    let calls = 0, waits = 0;
    const out = persist(async () => { const a = answers[calls++]; if (a instanceof Error) throw a; return a; },
      { busy:true, stopped:() => waits >= stopAfter, pause:async () => { waits++; } });
    return out.then(value => ({ value, calls }), error => ({ status:error.status, calls }));
  };
  assert.deepEqual(await run([fail(409), fail(409), 'ok']), { value:'ok', calls:3 });
  assert.deepEqual(await run([fail(400), 'ok']), { status:400, calls:1 });
  assert.deepEqual(await run([fail(409), fail(409), 'ok'], 1), { status:409, calls:1 });
});
test('the registration form describes Direct text loading and its checkpoint requirements', () => {
  const screen = readFileSync(new URL('../js/ui/setup.js', import.meta.url), 'utf8');
  const form = screen.match(/function Registration\([\s\S]*?\n}/)?.[0] || '';
  assert.match(form, /<strong>Add a text model<\/strong>/);
  assert.match(form, /placeholder="Absolute checkpoint folder path"/);
  assert.match(form, /For Direct text serving, use a supported Safetensors checkpoint folder\./);
  assert.match(form, /Direct GGUF text loading is pending\./);
  assert.match(form, /Each part keeps its checkpoint format unless you choose a conversion\./);
  assert.doesNotMatch(form, /\bWave\b|Folder or GGUF file/);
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
  assert.deepEqual([[null, 262144], [131072, 131072], [131072, 135168], [0, 4096]].map(([images, n]) => losesImages({ ...limits, images }, n)),
    [false, false, true, true], 'a size that leaves out the images says so before it is chosen');
  assert.equal(losesImages(limits, 262144) || losesImages(null, 4096), false, 'an older server names no such size');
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

// ---------------------------------------------------------------------------------------------- the server away
const reply = (status, body) => async () => new Response(body, { status });
test('an away server is said in plain words everywhere, and only its own message is passed on', async () => {
  for (const [status, body] of [[502, '<html>Bad gateway</html>'], [503, ''], [504, 'x'], [530, 'x']]) {
    const e = await requestJson('/x', {}, reply(status, body)).catch(e => e);
    assert.equal(e.message, UNREACHABLE); assert.ok(isUnreachable(e)); assert.equal(e.status, status);
  }
  const dropped = await requestJson('/x', {}, async () => { throw new TypeError('Failed to fetch'); }).catch(e => e);
  assert.equal(dropped.message, UNREACHABLE); assert.ok(isUnreachable(dropped));
  const own = await requestJson('/x', {}, reply(503, '{"error":{"message":"engine is parked"}}')).catch(e => e);
  assert.equal(own.message, 'engine is parked'); assert.ok(!isUnreachable(own));
  for (const status of [400, 404, 418, 500, 502, 503, 504, 599]) assert.doesNotMatch(new HttpError(status, null).message, /HTTP/);
  // a stopping server still answers, and each request with these words: the next server is the one to ask
  for (const body of [{ error:{ message:STOPPING, type:'server_error' } }, { type:'error', error:{ message:STOPPING } }]) {
    const stops = await requestJson('/x', {}, reply(503, JSON.stringify(body))).catch(e => e);
    assert.equal(stops.message, UNREACHABLE); assert.ok(isUnreachable(stops));
  }
  assert.ok(readFileSync(new URL('../../gaudium/src/server/fault_exit.rs', import.meta.url), 'utf8').includes(`STOPS: &str = "${STOPPING}"`), 'the server has other words now');
  const aborted = await requestJson('/x', {}, async () => { throw Object.assign(new Error('x'), { name:'AbortError' }); }).catch(e => e);
  assert.ok(!isUnreachable(aborted), 'a stop by the user is no outage');
});
test('no other file of the app builds a bare HTTP code message', () => {
  for (const f of ['app.js', 'lib/api.js', 'lib/net.js', 'lib/mcp.js', 'lib/setupjob.js', 'ui/setup.js', 'ui/dialogs.js', 'ui/dfusion.js']) {
    assert.doesNotMatch(readFileSync(new URL('../js/' + f, import.meta.url), 'utf8'), /HTTP \$\{|HTTP ' ?\+/, f);
  }
});
test('the screen itself can only read: every change goes through the job of its button', async () => {
  const screen = readFileSync(new URL('../js/ui/setup.js', import.meta.url), 'utf8');
  assert.match(screen, /import \{ UNREACHABLE, getDFusion, readEngine \} from '\.\.\/lib\/api\.js'/);
  assert.doesNotMatch(screen, /fetch\(|loadModel|changeEngine|engineAction|setDFusion/);
  assert.equal(screen.match(/jobs\.start\(/g).length, 1);
  assert.deepEqual(ENGINE_READS, ['setup', 'management', 'heads', 'context_limits', 'load_options']);
  for (const action of ['load', 'start', 'park', 'set_context', 'set_formats', 'select_head', 'register']) await assert.rejects(readEngine(action), /not a read/);
});

// ---------------------------------------------------------------------------------------------- the button's job
// A server in a few lines: `down` answers 502, a load takes `slow` reads of the engine record, a change restarts it. While it stops
// for that, it refuses `stops` requests in its own words.
function server(over = {}) {
  const s = { instance:1, resident:'A', state:'ready', load:null, left:0, down:0, slow:2, busy:0, stops:0, ending:0, context:{ A:4096, B:8192 }, refuse:() => '', posts:[], loseAnswer:false, ...over };
  const gate = () => { if (s.ending > 0) { s.ending--; no(503, STOPPING); } if (s.down > 0) { s.down--; throw new HttpError(502, null); } };
  const no = (status, message) => { throw new HttpError(status, { error:{ message } }); };
  const setup = () => ({ instance:s.instance, profiles:Object.entries(s.context).map(([id, context]) => ({ id, context })) });
  const record = () => ({ state:s.state, resident:s.resident, load:s.load && { ...s.load } });
  s.api = {
    read:async action => { gate(); return action === 'setup' ? setup() : { heads:[] }; },
    change:async (action, data) => { gate(); s.posts.push([action, data]); if (s.busy > 0) { s.busy--; no(409, 'busy'); }
      if (action === 'undo') s.context = s.was; else { s.was = { ...s.context }; s.context[data.id] = data.context; } s.instance++; s.ending = s.stops; s.down = 2; s.state = 'parked';
      if (s.loseAnswer) { s.loseAnswer = false; throw new HttpError(502, null); } return { restarting:true, change:'edit-' + s.instance }; },
    load:async (model, disabled) => { gate(); s.posts.push(['load', model, disabled]); if (s.busy > 0) { s.busy--; no(409, 'busy'); }
      if (!(s.resident === model && s.state === 'ready')) { s.load = { model, active:true, error:'' }; s.left = s.slow; }
      return { status:record() }; },
    engine:async () => { gate();
      if (s.load?.active && --s.left <= 0) { const error = s.refuse(s.load.model, s.context[s.load.model]);
        s.load = { ...s.load, active:false, error }; if (error) s.state = 'failed'; else { s.resident = s.load.model; s.state = 'ready'; } }
      return record(); },
    fusion:async () => ({ model:s.resident }), setFusion:async mode => { s.posts.push(['mode', mode]); },
  };
  s.seen = [];
  s.jobs = setupJobs({ api:s.api, pause:async () => { s.tick?.(); }, onChange:job => job && s.seen.push(job.waiting || job.step || job.ended) });
  return s;
}
const planB = { target:'B', label:'B', disabled:0, instance:1, edits:{} };
test('a draft of other formats is said in words, and nothing loads until one of the two gives way', () => {
  const draft = { name:'coding.bf16.dflash2.dfusion', fits:false, needs:'BF16 weights', have:'FP8 weights', entry:'A', formats:{ weights:'bf16' } };
  assert.equal(draftClash(draft), 'You have FP8 weights selected, but this DFusion draft was made for BF16 weights. Load the matching settings for this draft?');
  // what no change of the formats helps is told with its reason
  assert.equal(draftClash({ fits:false, needs:'', have:'', why:'DFusion needs one lane', formats:null }), 'This DFusion draft does not go with these settings: DFusion needs one lane.');
  // (a server of an earlier version says nothing about it)
  for (const fits of [{ ...draft, fits:true }, { name:'old.dfusion' }, undefined]) assert.equal(draftClash(fits), null);
  const screen = readFileSync(new URL('../js/ui/setup.js', import.meta.url), 'utf8');
  assert.match(screen, /disabled=\$\{[^\n]*\|\| !!clash \|\|/);
});
test('DFusion off is reached also when the server left the draft out itself', async () => {
  let s = server(); s.api.fusion = async () => ({ enabled:false });
  await s.jobs.start({ ...planB, mode:'disabled' });
  assert.equal(s.jobs.get().ended, 'ok', s.jobs.get().error); assert.deepEqual(s.posts.map(p => p[0]), ['load']);
  s = server(); s.api.fusion = async () => ({ enabled:false });
  await s.jobs.start({ ...planB, mode:'paused' });
  assert.match(s.jobs.get().error, /DFusion model changed/);
});
test('a new draft is found under the name the server gave it', () => {
  const plan = { head:'coding.dfusion', create:true };
  assert.ok(isDraft('coding.fp8.dflash2.dfusion', plan) && isDraft('coding.dfusion', plan));
  assert.ok(!isDraft('coding-2.fp8.dflash2.dfusion', plan) && !isDraft('coding.fp8.dflash2.dfusion', { head:'coding.dfusion' }));
});
test('a load runs to its end without the screen, through a server that goes away and comes back', async () => {
  let s = server();
  await s.jobs.start({ ...planB });
  assert.equal(s.jobs.get().ended, 'ok'); assert.equal(s.resident, 'B'); assert.deepEqual(s.posts, [['load', 'B', 0]]);

  // down when the button is pressed: it waits, says so, and loads when the server is back
  s = server({ down:3 });
  await s.jobs.start({ ...planB });
  assert.equal(s.jobs.get().ended, 'ok'); assert.ok(s.seen.includes('server'));

  // stopped in the middle of the load: the restarted server has forgotten it, so it is asked for again
  s = server({ slow:3 }); let once = true;
  s.tick = () => { if (once && s.load?.active) { once = false; s.load = null; s.state = 'parked'; s.instance++; s.down = 2; } };
  await s.jobs.start({ ...planB });
  assert.equal(s.jobs.get().ended, 'ok'); assert.equal(s.posts.length, 2); assert.equal(s.resident, 'B');

  // a second press while it runs starts nothing
  s = server(); const first = s.jobs.start({ ...planB });
  assert.equal(s.jobs.start({ ...planB }), null); await first;
});
test('a busy engine is waited for, and the wait can be ended', async () => {
  let s = server({ busy:2 });
  await s.jobs.start({ ...planB });
  assert.equal(s.jobs.get().ended, 'ok'); assert.ok(s.seen.includes('busy'));
  s = server({ busy:99 }); s.tick = () => { if (s.posts.length === 3) s.jobs.stop(); };
  await s.jobs.start({ ...planB });
  assert.equal(s.jobs.get().ended, 'stopped'); assert.equal(s.resident, 'A');
});
test('a context change is sent once even when its answer is lost in the restart', async () => {
  const s = server({ loseAnswer:true });
  await s.jobs.start({ ...planB, context:16384, earlier:{ context:8192, disabled:0 } });
  assert.equal(s.jobs.get().ended, 'ok', s.jobs.get().error);
  assert.deepEqual(s.posts.map(p => p[0]), ['set_context', 'load']);
  assert.equal(s.context.B, 16384);
});
test('a lost edit answer never lets a failed load undo another change', async () => {
  const s = server({ loseAnswer:true, refuse:() => 'too large' });
  await s.jobs.start({ ...planB, change:'old', context:16384, earlier:{ context:8192, disabled:0 } });
  assert.deepEqual(s.posts.map(p => p[0]), ['set_context', 'load']);
  assert.match(s.jobs.get().error, /too large.*did not return a change ID/);
  assert.equal(s.context.B, 16384);
});
test('losing the undo reply after an identical save does not send a second undo', async () => {
  const s = server({ refuse:() => s.instance === 2 ? 'load failed' : '' }), change = s.api.change;
  s.api.change = (action, data) => {
    if (action === 'undo') s.loseAnswer = true;
    return change(action, data);
  };
  await s.jobs.start({ ...planB, context:8192, earlier:{ context:8192, disabled:0 } });
  assert.deepEqual(s.posts.map(p => p[0]), ['set_context', 'load', 'undo', 'load']);
  assert.equal(s.posts[2][1].change, 'edit-2');
  assert.match(s.jobs.get().error, /load failed.*back at 8,192 tokens/);
});
test('after a change the server loads the model by itself, and the page follows that load', async () => {
  const s = server({ slow:4 }), away = []; const change = s.api.change;
  s.api.change = async (action, data) => { const r = await change(action, data); s.load = { model:data.id, by:'screen', active:true, error:'' }; s.left = s.slow; return r; };
  s.tick = () => { const job = s.jobs.get(); if (job.waiting === 'server') away.push(restarting(job)); };
  await s.jobs.start({ ...planB, disabled:2, context:16384, earlier:{ context:8192, disabled:0 } });
  assert.equal(s.jobs.get().ended, 'ok', s.jobs.get().error); assert.equal(s.resident, 'B');
  assert.deepEqual(s.posts.map(p => p[0]), ['set_context'], 'no second load is asked for'); assert.equal(s.posts[0][1].disabled_taps, 2);
  // the page says that the server restarts, not that it is lost; a restart that does not end is told as away
  assert.ok(away.length && away.every(Boolean)); const job = { waiting:'server', restart:1000, ended:'' };
  assert.deepEqual([restarting(job, 61000), restarting(job, 200000), restarting({ ...job, restart:0 }, 1000), restarting(null)], [true, false, false, false]);
  // the record of a load that was over before says nothing: then the page asks
  const o = server({ load:{ model:'B', by:'screen', active:false, error:'' } });
  await o.jobs.start({ ...planB, context:16384, earlier:{ context:8192, disabled:0 } });
  assert.equal(o.jobs.get().ended, 'ok', o.jobs.get().error); assert.deepEqual(o.posts.map(p => p[0]), ['set_context', 'load']);
  // one that fails is reported with the engine's reason, and the old size comes back
  const f = server({ refuse:(m, ctx) => ctx > 8192 ? 'too large' : '' }), ask = f.api.change;
  f.api.change = async (action, data) => { const r = await ask(action, data); f.load = { model:data.id, by:'screen', active:true, error:'' }; f.left = 2; return r; };
  await f.jobs.start({ ...planB, context:1048576, earlier:{ context:8192, disabled:0 } });
  assert.match(f.jobs.get().error, /^too large The model is back at 8,192 tokens/); assert.deepEqual(f.posts.map(p => p[0]), ['set_context', 'undo']);
});
test('a change waits for a server that says it is stopping, also when that server refused the change itself', async () => {
  let s = server({ stops:4 });
  await s.jobs.start({ ...planB, context:16384, earlier:{ context:8192, disabled:0 } });
  assert.equal(s.jobs.get().ended, 'ok', s.jobs.get().error); assert.ok(s.seen.includes('server'));
  assert.deepEqual(s.posts.map(p => p[0]), ['set_context', 'load']); assert.equal(s.context.B, 16384);

  // the button is pressed while somebody else's restart is under way
  s = server({ ending:3, down:2 });
  await s.jobs.start({ ...planB, context:16384, earlier:{ context:8192, disabled:0 } });
  assert.equal(s.jobs.get().ended, 'ok', s.jobs.get().error);
  assert.deepEqual(s.posts.map(p => p[0]), ['set_context', 'load']); assert.equal(s.context.B, 16384);
});
test('a long stop: the wait has no end of its own and says what the server waits for', async () => {
  const words = 'the server was asked to stop and waits until its worker has closed the card';
  const s = server({ stops:300 }), said = new Set();
  s.api.stopping = async () => s.ending > 0 ? { status:'stopping', reason:'card_closing', waited_s:300 - s.ending, limit_s:320, error:{ message:words } } : null;
  s.tick = async () => { await null; said.add(s.jobs.get().stops + ' ' + s.jobs.get().since); };
  await s.jobs.start({ ...planB, context:16384, earlier:{ context:8192, disabled:0 } });
  assert.equal(s.jobs.get().ended, 'ok', s.jobs.get().error);
  assert.ok(said.has('The server was asked to stop and waits until its worker has closed the card. 200 s so far, at most 320 s'), [...said].slice(0, 3).join());
  assert.equal(s.jobs.get().stops + s.jobs.get().since, '', 'nothing of it is left at the end');
  assert.equal(stopLine(null) + stopTime(null) + stopTime({}), ''); assert.equal(stopLine({ status:'stopping' }), '');
  // /health answers 503 while it says this; a server that is well, gone or behind a proxy says nothing
  const says = (status, body) => stopping(async () => ({ ok:status === 200, status, json:async () => JSON.parse(body) }));
  assert.equal((await says(503, JSON.stringify({ status:'stopping', error:{ message:words } }))).error.message, words);
  assert.deepEqual([await says(200, '{"status":"ok"}'), await says(502, '<html>'), await says(503, '{"status":"error"}'), await stopping(async () => { throw new TypeError('x'); })], [null, null, null, null]);
});
test('the words of a stop that come after the job has gone change nothing', async () => {
  const s = server({ down:1 }); let answer;
  s.api.stopping = () => new Promise(ok => { answer = ok; });
  await s.jobs.start({ ...planB, context:0, earlier:null });
  assert.equal(s.jobs.get().ended, 'ok', s.jobs.get().error); s.jobs.clear(); assert.equal(s.jobs.get(), null);
  const lost = []; const note = e => lost.push(e.message); process.on('unhandledRejection', note);
  answer({ status:'stopping', error:{ message:'x' } }); await new Promise(ok => setTimeout(ok, 20)); process.off('unhandledRejection', note);
  assert.deepEqual(lost, []); assert.equal(s.jobs.get(), null);
});
test('a context that does not fit shows the engine\'s numbers and goes back to the old size', async () => {
  const why = 'needs 120.00 GiB of 95.25 GiB of card memory';
  const s = server({ refuse:(m, ctx) => ctx > 8192 ? why : '' });
  await s.jobs.start({ ...planB, context:1048576, earlier:{ context:8192, disabled:0 } });
  const job = s.jobs.get();
  assert.equal(job.ended, 'error'); assert.ok(job.error.startsWith(why)); assert.match(job.error, /back at 8,192 tokens/);
  assert.equal(s.context.B, 8192); assert.equal(s.resident, 'B');
});
test('a load that somebody else replaced is named, not repeated', async () => {
  const s = server({ slow:3 });
  s.tick = () => { if (s.load?.active && s.load.model === 'B') { s.load = { model:'C', active:false, error:'' }; s.resident = 'C'; s.state = 'ready'; } };
  await s.jobs.start({ ...planB });
  assert.match(s.jobs.get().error, /^C was loaded in between, by someone else/);
  assert.equal(s.posts.length, 1);
});

// ---------------------------------------------------------------------------------------------- what the screen says
test('a load names its model, its start and who started it', () => {
  const of = load => loadInfo({ load }, 'me', 1000000, 1005000);
  const mine = of({ model:'M', by:'screen', client:'me', active:true, for_s:40 });
  assert.deepEqual([mine.mine, mine.by, mine.seconds, mine.at], [true, 'here', 45, 960000]);
  assert.match(of({ model:'M', by:'screen', client:'other', active:true }).by, /another tab or browser, not by this screen/);
  assert.match(of({ model:'M', by:'request', client:'', active:true }).by, /chat message or another request, not by this screen/);
  assert.match(of({ model:'M', by:'program', client:'', active:true }).by, /another program/);
  assert.equal(of(null), null); assert.equal(loadInfo(null, 'me', 0), null);
});
test('the context set for an entry and the model\'s own maximum are two numbers', () => {
  const f = contextFacts({ context:262144, contextMax:1048576, modelMax:1048576, slots:1 });
  assert.equal(f.set, 'Set to 262,144 tokens.'); assert.equal(f.model, "This model's own maximum is 1,048,576 tokens."); assert.equal(f.less, '');
  const stops = contextStops(f, 262144);
  assert.equal(stops.at(-1), 1048576, 'the scale ends at the model\'s maximum'); assert.ok(nearestStop(stops, 262144) < stops.length - 1);
  assert.match(contextFacts({ context:524288, contextMax:524288, modelMax:262144, slots:2 }).set, /for all 2 slots together/);
  assert.match(contextFacts({ context:4096, contextMax:8192, modelMax:262144 }).less, /This backend can be set to 8,192 at most/);
  assert.equal(contextFacts({ context:40960, contextMax:40960, modelMax:40961 }).less, '', 'whole chunks are no limit of the backend');
});

// ---------------------------------------------------------------------------------------------- slots and images
test('a choice of slots or images is sent only when it differs, and the start\'s own is sent as null', () => {
  const row = { slots:1, slotsSet:null, imagesSet:null };
  assert.deepEqual(roomOf(row, undefined, 1), { can:true, slots:1, error:'', room:{ slots:null, images:null }, changed:false });
  assert.deepEqual(roomOf(row, { slots:'4', images:'off' }, 1).room, { slots:4, images:'off' });
  assert.equal(roomOf(row, { slots:'1' }, 1).changed, false);
  const set = { slots:4, slotsSet:4, imagesSet:'on' };
  assert.equal(roomOf(set, {}, 1).changed, false);
  assert.deepEqual([roomOf(set, { slots:'1' }, 1).room.slots, roomOf(set, { images:null }, 1).room, roomOf(set, { slots:'1' }).room.slots], [null, { slots:4, images:null }, 1]);
  // the start itself changed under a kept choice of the same number: nothing is asked for by itself
  assert.equal(roomOf(set, { slots:'4' }, 4).changed, false);
  for (const wrong of ['', ' ', '0', '2.5', '-1', 'many']) { const r = roomOf(set, { slots:wrong }, 1); assert.match(r.error, /1 or more/, wrong); assert.equal(r.slots, 4); assert.equal(r.changed, false); }
  // a server of an earlier version names neither: nothing is offered or sent
  assert.deepEqual([roomOf({ slots:2 }, { slots:'4' }).can, roomOf({ slots:2 }, { slots:'4' }).changed], [false, false]);
});
test('what does not fit is refused with the largest number that does, and images with their reason', () => {
  const view = { slots:{ fits:6 }, vision:{ start:'off', options:[null, 'on', 'host', 'off'].map(value => ({ value, refused:value === 'on' ? 'too large' : null })) } };
  const of = (slots, images = null) => roomRefused({ can:true, slots, room:{ slots, images } }, view);
  assert.deepEqual([of(6), of(7), of(2, 'on'), of(2, 'host')], ['', 'At most 6 slots fit with the current settings.', 'Images: too large', '']);
  assert.equal(roomRefused({ can:true, slots:1, room:{ images:null } }, { slots:{ fits:0 }, vision:null }), 'No number of slots passes the checks with the current settings.');
  assert.equal(roomRefused({ can:true, slots:1, room:{ images:null } }, null), '');
  const part = imagePart(view.vision, 'on');
  assert.deepEqual(part.options.map(o => [o.value, o.label, o.detail, o.state]), [['', 'As started', 'off', 'ok'], ['on', 'On', 'on the card', 'refused'], ['host', 'On', 'on the processor', 'ok'], ['off', 'Off', '', 'ok']]);
  assert.equal(part.options[1].why, 'too large'); assert.equal(imagePart(null, 'on'), null);
});
test('the restart is said with all that changes', () => {
  assert.deepEqual([restartWords(false, true, false), restartWords(true, false, false), restartWords(true, true, true), restartWords()],
    ['A new context size restarts the server', 'New formats restart the server', 'New formats, a new context size and other slots or images restart the server', '']);
});
test('new slots, images and draft go to the server in one change, and all of it is taken back when it does not load', async () => {
  // a server that keeps one state, and the one before the last change
  const wire = (over = {}) => {
    const s = server(over), first = { slotsSet:null, imagesSet:'off', head:'old.dfusion', context:8192 }, change = s.api.change;
    s.row = { ...first };
    s.api.read = async a => a === 'heads' ? { heads:['old.dfusion', 'new.dfusion'].map(name => ({ name, current:name === s.row.head })) }
      : { instance:s.instance, profiles:[{ id:'A', context:4096 }, { id:'B', ...s.row }] };
    s.api.change = async (a, data) => { const r = await change(a, data);
      if (a === 'undo') s.row = over.stuck ? s.row : { ...first }; else if (!over.deaf) s.row = { slotsSet:data.slots, imagesSet:data.images, head:data.head || s.row.head, context:data.context }; return r; };
    return s;
  };
  const plan = { ...planB, disabled:1, head:'new.dfusion', context:16384, room:{ slots:4, images:'on' },
    earlier:{ context:8192, room:{ slots:null, images:'off' }, head:'old.dfusion', disabled:6 } };
  let s = wire();
  await s.jobs.start({ ...plan });
  assert.equal(s.jobs.get().ended, 'ok', s.jobs.get().error);
  assert.deepEqual([s.posts[0][0], s.posts[0][1].slots, s.posts[0][1].images, s.posts[0][1].context], ['select_head', 4, 'on', 16384]);
  const full = { refuse:() => s.row.slotsSet === 4 ? 'needs more memory' : '' };
  s = wire(full);
  await s.jobs.start({ ...plan });
  assert.match(s.jobs.get().error, /^needs more memory The model is back at its earlier settings\./);
  assert.deepEqual(s.row, { slotsSet:null, imagesSet:'off', head:'old.dfusion', context:8192 }, 'the draft goes back too');
  assert.deepEqual(s.posts.filter(p => p[0] === 'undo').map(p => p[1]), [{ id:'B', change:'edit-2', disabled_taps:6 }], 'one step, with the features it had');
  assert.ok(!('change' in s.posts[0][1]), 'the server alone names a change');
  const first = s.jobs.get().plan.change; await s.jobs.start({ ...plan }); assert.notEqual(s.jobs.get().plan.change, first, 'each press has its own');
  // it is said only when it is so
  s = wire({ ...full, stuck:true });
  await s.jobs.start({ ...plan });
  assert.match(s.jobs.get().error, /could not be restored: the server did not take them/); assert.doesNotMatch(s.jobs.get().error, /is back/);
  s = wire({ deaf:true });
  await s.jobs.start({ ...plan, head:'', context:8192 });
  assert.match(s.jobs.get().error, /could not start with these slots and images/); assert.ok(!s.posts.some(p => p[0] === 'undo'), 'nothing was changed');
});

// ---------------------------------------------------------------------------------------------- tiers and caches
test('kept prompt positions and Qwen4 lookup table follow the start, validate numbers, and say how many fit', () => {
  const row = { slots:1, slotsSet:null, imagesSet:null, keptStart:'auto', keptSet:null, pleSet:null };
  assert.deepEqual(roomOf(row).room, { slots:null, images:null, kept:null, ple:null });
  assert.equal(roomOf(row).changed, false);
  assert.equal(roomOf(row, { kept:'auto' }).changed, false, 'matching automatic start sends null');
  assert.deepEqual(roomOf(row, { kept:'off', ple:'nvme' }).room, { slots:null, images:null, kept:'off', ple:'nvme' });
  assert.deepEqual(roomOf(row, { kept:'6' }).room, { slots:null, images:null, kept:6, ple:null });

  const started4 = { ...row, keptStart:4 };
  assert.equal(roomOf(started4).kept, 4);
  assert.equal(roomOf(started4, { kept:'4' }).changed, false, 'matching numeric start sends null');
  assert.equal(roomOf(started4, { kept:'auto' }).room.kept, 'auto');

  const savedOff = { ...row, keptSet:'off', pleSet:'ram' };
  assert.deepEqual(roomOf(savedOff, { kept:'auto', ple:null }).room, { slots:null, images:null, kept:null, ple:null });
  assert.equal(roomOf(savedOff, { kept:'auto', ple:null }).changed, true);

  for (const wrong of ['', ' ', '0', '-2', '1.5', 'many']) {
    const r = roomOf(row, { kept:wrong });
    assert.match(r.keptError, /1 or more/, wrong);
    assert.equal(r.changed, false);
  }

  const view = {
    slots:{ fits:4 },
    vision:null,
    kept:{ start:'auto', default:8, most:16, fits:5, auto:5 },
    ple:{ start:'auto', bytes:11 * 2 ** 30, options:[null, 'auto', 'ram', 'nvme', 'hbm'].map(value => ({ value, refused:value === 'hbm' ? '--ple-tier HBM placement is not supported on Direct Qwen4' : null })) },
    cacheRam:{ budget:16 * 2 ** 30, used:2.5 * 2 ** 30, entries:3, named:true },
  };
  assert.equal(roomRefused(roomOf(row, { kept:'auto' }), { ...view, kept:{ ...view.kept, fits:0, auto:0 } }), '', 'automatic is never refused when 0 fit');
  assert.equal(roomRefused(roomOf(row, { kept:'5' }), view), '');
  assert.equal(roomRefused(roomOf(row, { kept:'6' }), view), 'At most 5 kept prompt positions fit with the current settings.');
  assert.equal(roomRefused(roomOf(row, { kept:'1' }), { ...view, kept:{ ...view.kept, fits:0 } }), 'No kept prompt positions fit with the current settings.');
  assert.equal(roomRefused(roomOf(row, { kept:'1' }), { ...view, kept:{ ...view.kept, most:0, fits:0 } }), 'This model keeps no prompt positions with the current settings.');
  assert.match(roomRefused(roomOf(row, { ple:'hbm' }), view), /^Lookup table: --ple-tier HBM placement is not supported/);

  assert.match(keptHelp(roomOf(row), view.kept, 2), /Keeps 5 of 8 prompt positions per slot \(up to 5 fit per slot with the current settings\)\./);
  assert.match(keptHelp(roomOf(row, { kept:'off' }), view.kept, 1), /No prompt positions kept on the card.*Started with automatic\./);
  assert.match(keptHelp(roomOf(row, { kept:'3' }), view.kept, 1), /Keeps 3 prompt positions \(up to 5 fit with the current settings\)\. Started with automatic\./);

  const ple = plePart(view.ple, 'nvme');
  assert.equal(plePart(null, 'nvme'), null);
  assert.deepEqual(ple.options.map(o => [o.value, o.label, o.detail, o.state]), [
    ['', 'As started', 'automatic', 'ok'],
    ['auto', 'Automatic', 'memory or disk', 'ok'],
    ['ram', 'Host memory', '11.0 GiB', 'ok'],
    ['nvme', 'Disk', '', 'ok'],
    ['hbm', 'Card memory', '', 'refused'],
  ]);
  assert.match(ple.options[4].why, /HBM placement is not supported/);

  assert.equal(cacheRamLine(view.cacheRam), '2.5 GiB of 16.0 GiB in use (3 conversations). Shared by all models; set when the server starts (--cache-ram).');
  assert.match(cacheRamLine({ budget:0, used:0, entries:0 }), /^Off for this server \(--cache-ram\)\./);
  assert.equal(cacheRamLine(null), '');
  assert.equal(restartWords(false, false, false, true), 'Other tiers or caches restart the server');
  assert.equal(restartWords(true, false, true, true), 'New formats, other slots or images and other tiers or caches restart the server');
});

test('tiers and caches travel in the same change and undo as slots and images', async () => {
  const first = { slotsSet:null, imagesSet:null, keptSet:null, pleSet:null, context:8192 };
  const s = server(), change = s.api.change;
  s.row = { ...first };
  s.api.read = async () => ({ instance:s.instance, profiles:[{ id:'A', context:4096 }, { id:'B', ...s.row }] });
  s.api.change = async (a, data) => {
    const r = await change(a, data);
    if (a === 'undo') s.row = { ...first };
    else if (!s.deaf) s.row = { slotsSet:data.slots, imagesSet:data.images, keptSet:data.kept, pleSet:data.ple, context:data.context };
    return r;
  };
  const plan = { ...planB, context:16384, room:{ slots:null, images:null, kept:4, ple:'nvme' }, earlier:{ context:8192, room:{ slots:null, images:null, kept:null, ple:null }, disabled:0 } };
  await s.jobs.start({ ...plan });
  assert.equal(s.jobs.get().ended, 'ok', s.jobs.get().error);
  assert.deepEqual([s.posts[0][0], s.posts[0][1].kept, s.posts[0][1].ple], ['set_context', 4, 'nvme']);

  s.refuse = () => s.row.keptSet === 4 ? 'load failed' : '';
  await s.jobs.start({ ...plan });
  assert.match(s.jobs.get().error, /^load failed The model is back at its earlier settings\./);
  assert.deepEqual(s.row, first);

  s.refuse = () => ''; s.deaf = true;
  await s.jobs.start({ ...plan, context:8192 });
  assert.match(s.jobs.get().error, /could not start with these load settings/);
});

// ---------------------------------------------------------------------------------------------- default draft tokens
test('default draft tokens follow the start, adapt to slots and drafter, and travel with room changes', async () => {
  const row = { slots:1, slotsSet:null, imagesSet:null, keptStart:'auto', keptSet:null, pleSet:null, draftsStart:'auto', draftsSet:null };
  assert.deepEqual(roomOf(row).room, { slots:null, images:null, kept:null, ple:null, drafts:null });
  assert.equal(roomOf(row).changed, false);
  assert.equal(roomOf(row, { drafts:'auto' }).changed, false, 'matching automatic start sends null');
  assert.equal(roomOf(row, { drafts:'' }).changed, false, 'As started sends null');
  assert.deepEqual(roomOf(row, { drafts:'5' }).room.drafts, '5');
  assert.deepEqual(roomOf(row, { drafts:'max:7' }).room.drafts, 'max:7');
  assert.deepEqual(roomOf(row, { drafts:'0' }).room.drafts, 'off');
  assert.equal(roomOf(row, { drafts:'5' }).draftsChanged, true);

  const started3 = { ...row, draftsStart:'3' };
  assert.equal(roomOf(started3).drafts, '3');
  assert.equal(roomOf(started3, { drafts:'3' }).changed, false, 'matching numeric start sends null');
  assert.equal(roomOf(started3, { drafts:'auto' }).room.drafts, 'auto');

  const savedMax7 = { ...row, draftsSet:'max:7' };
  assert.equal(roomOf(savedMax7, { drafts:'' }).room.drafts, null);
  assert.equal(roomOf(savedMax7, { drafts:'' }).changed, true);

  for (const wrong of ['many', '-1', 'max:0', '1000']) {
    const r = roomOf(row, { drafts:wrong });
    assert.match(r.draftsError, /automatic, off/, wrong);
    assert.equal(r.changed, false);
  }

  const dt1 = { value:null, start:'auto', max:15, drafter:'dflash2', widths:[15], sampled:false, lookup:null, reason:null, refused:null };
  const c1 = setupDraftChoices(dt1, null);
  assert.equal(c1.off, false);
  assert.deepEqual(c1.plain, [{ value:'', label:'As started (auto)' }, { value:'off', label:'off' }]);
  assert.equal(c1.exact.length, 15);
  assert.equal(c1.most.length, 14);
  assert.match(setupDraftHelp(roomOf(row, { drafts:'5' }), dt1), /Used when a request sets no draft tokens\. DFlash2 takes 1 to 15\..*Temperature 0 only\. Started with auto\./);

  const dt2Slots = { value:null, start:'auto', max:0, drafter:null, widths:[], sampled:false, lookup:null, reason:'With 2 slots this model runs without a drafter.', refused:null };
  assert.equal(setupDraftChoices(dt2Slots, null).off, true);
  assert.equal(setupDraftHelp(roomOf(row, { slots:'2' }), dt2Slots), 'With 2 slots this model runs without a drafter.');
  const dt2Refused = { ...dt2Slots, value:'5', refused:'this model is loaded without a drafter' };
  const cRefused = setupDraftChoices(dt2Refused, '5');
  assert.equal(cRefused.off, false, 'user can still clear an incompatible saved choice');
  assert.equal(cRefused.plain[0].label, '5 (not supported)');
  assert.equal(roomRefused(roomOf(row, { slots:'2', drafts:'5' }), { slots:{ fits:4 }, draftTokens:dt2Refused }), 'Draft tokens: this model is loaded without a drafter');

  assert.equal(restartWords(false, false, false, false, true), 'Other default draft tokens restart the server');
  assert.equal(restartWords(false, false, true, false, true), 'Other slots or images and other default draft tokens restart the server');

  const first = { slotsSet:null, imagesSet:null, keptSet:null, pleSet:null, draftsSet:null, context:8192 };
  const s = server(), change = s.api.change;
  s.row = { ...first };
  s.api.read = async () => ({ instance:s.instance, profiles:[{ id:'A', context:4096 }, { id:'B', ...s.row }] });
  s.api.change = async (a, data) => {
    const r = await change(a, data);
    if (a === 'undo') s.row = { ...first };
    else if (!s.deaf) s.row = { slotsSet:data.slots, imagesSet:data.images, keptSet:data.kept, pleSet:data.ple, draftsSet:data.drafts, context:data.context };
    return r;
  };
  const plan = { ...planB, context:8192, room:{ slots:null, images:null, kept:null, ple:null, drafts:'max:7' }, earlier:{ context:8192, room:{ slots:null, images:null, kept:null, ple:null, drafts:null }, disabled:0 } };
  await s.jobs.start({ ...plan });
  assert.equal(s.jobs.get().ended, 'ok', s.jobs.get().error);
  assert.deepEqual([s.posts[0][0], s.posts[0][1].drafts], ['set_context', 'max:7']);

  s.refuse = () => s.row.draftsSet === 'max:7' ? 'load failed' : '';
  await s.jobs.start({ ...plan });
  assert.match(s.jobs.get().error, /^load failed The model is back at its earlier settings\./);
  assert.deepEqual(s.row, first);

  s.refuse = () => ''; s.deaf = true;
  await s.jobs.start({ ...plan });
  assert.match(s.jobs.get().error, /could not start with these load settings/);
});

// ---------------------------------------------------------------------------------------------- live views & feature reasons
test('unavailable NIC features and per-model live views stay visible with their reasons and changed state', () => {
  const row = {
    taps: 5,
    disabled: 4,
    tapWhy: [null, 'The server was started without --observatory.', null],
    views: 5,
    viewsOn: 4,
    viewsStart: 0,
    viewWhy: [null, 'This model is loaded without a drafter.', null],
  };
  assert.deepEqual(features(row, row.disabled, 7).map((f) => [f.label, f.available, f.on, f.why]), [
    ['Context radar', true, true, ''],
    ['Observatory', false, false, 'The server was started without --observatory.'],
    ['Mind reader', true, false, ''],
  ]);
  assert.deepEqual(liveViews(row).map((v) => [v.label, v.available, v.on, v.changed, v.why]), [
    ['Brain Scan X-Ray', true, false, false, ''],
    ['Ghost drafts', false, false, false, 'This model is loaded without a drafter.'],
    ['Interactive interfaces (A2UI)', true, true, true, ''],
  ]);
  assert.deepEqual(liveViews(row, 1).map((v) => [v.bit, v.on, v.changed]), [
    [1, true, true],
    [2, false, false],
    [4, false, false],
  ]);
  assert.deepEqual(liveViews({ taps: 7 }), [], 'an older server sends no live views mask');
});

test('setupJobs forwards live_views on load, configure and undo rollback when present', async () => {
  const s = server({ refuse: (m, ctx) => (ctx > 8192 ? 'too large' : '') });
  const origLoad = s.api.load;
  s.api.load = async (model, disabled, live_views) => {
    const res = await origLoad(model, disabled);
    if (live_views !== undefined) s.posts.at(-1).push(live_views);
    return res;
  };
  await s.jobs.start({ ...planB, views: 5 });
  assert.equal(s.jobs.get().ended, 'ok', s.jobs.get().error);
  assert.deepEqual(s.posts, [['load', 'B', 0, 5]]);

  s.posts = [];
  await s.jobs.start({ ...planB, views: 5, context: 1048576, earlier: { context: 8192, disabled: 0, views: 4 } });
  assert.equal(s.jobs.get().ended, 'error');
  assert.equal(s.posts[0][0], 'set_context');
  assert.equal(s.posts[0][1].live_views, 5);
  const undo = s.posts.find((p) => p[0] === 'undo');
  assert.equal(undo[1].live_views, 4);
  assert.deepEqual(s.posts.at(-1), ['load', 'B', 0, 4]);
});
