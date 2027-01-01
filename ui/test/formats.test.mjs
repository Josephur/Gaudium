import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { greyWord, greyed, memoryLine, pickOption, reason, sameFormats } from '../js/lib/formats.js';
import { setupJobs } from '../js/lib/setupjob.js';

const ok = { value:'a', label:'A', state:'ok', entry:'M2', formats:{ weights:'a' }, also:['values B'] };
const later = { value:'b', label:'B', state:'later', issue:12, why:'It needs work.' };
const never = { value:'c', label:'C', state:'never', why:'There is no such file.' };
const view = { limit:4 * 2 ** 30, plan:{ bytes:2 ** 30, refused:null }, parts:[{ key:'weights', label:'Weights', value:'a', options:[ok, later, never] }] };

test('the two kinds of grey are told apart, each with its reason', () => {
  assert.deepEqual([ok, later, never].map(greyWord), ['', 'Not built yet', 'Not possible']);
  assert.equal(reason(later), 'It needs work. (issue #12)');
  assert.deepEqual(greyed(view), { later:[{ name:'Weights: B', why:'It needs work. (issue #12)' }], never:[{ name:'Weights: C', why:'There is no such file.' }] });
  assert.deepEqual(greyed(null), { later:[], never:[] });
});
test('a click takes the whole choice of the server, or nothing', () => {
  assert.deepEqual(pickOption(ok), { id:'M2', formats:{ weights:'a' }, note:'This also changes: values B.' });
  assert.equal(pickOption(later), null); assert.equal(pickOption(never), null);
});
test('two choices are the same when every field is', () => {
  assert.ok(sameFormats({ a:'x', b:null }, { a:'x' }));
  assert.ok(!sameFormats({ a:'x', b:'y' }, { a:'x' }));
  assert.ok(!sameFormats(null, null), 'an older server names no formats');
});
test('memory is said in the server\'s numbers', () => {
  assert.deepEqual(memoryLine(view), { text:'Needs 1.0 GiB of card memory of the 4.0 GiB a load can use.', part:0.25 });
  assert.equal(memoryLine({ plan:{ bytes:null } }).text, '');
});
test('the page names no format, drafter or model of its own', () => {
  for (const f of ['lib/formats.js', 'ui/formats.js', 'ui/setup.js', 'lib/setupjob.js']) {
    const code = readFileSync(new URL('../js/' + f, import.meta.url), 'utf8').replace(/\/\/.*$/gm, '');
    assert.doesNotMatch(code, /\b(L?BF16|FP8|INT4|Q8_0|MTP|Glimmer|Qwen|Gemma|Inkling)\b/i, f);
    // (the DFusion switch of the old screen part asks for the two drafters that take a draft)
    if (f !== 'ui/setup.js') assert.doesNotMatch(code, /\b(DSpine|DFlash2)\b/i, f);
  }
});

// A server that takes a choice (or refuses it at the start) and may not load it.
function server({ takes = true, loads = () => '' } = {}) {
  const s = { instance:1, formats:{ weights:'old' }, posts:[], error:'' };
  s.jobs = setupJobs({ pause:async () => {}, api:{
    read:async () => ({ instance:s.instance, profiles:[{ id:'M', context:4096, formats:s.formats }] }),
    change:async (action, data) => { s.posts.push([action, data]); s.instance++; if (action === 'undo') s.formats = { weights:'old' }; else if (takes) s.formats = data.formats; return { restarting:true, change:'server-edit' }; },
    load:async () => { s.error = loads(s.formats); return { status:null }; },
    engine:async () => (s.error ? { state:'failed', load:{ model:'M', error:s.error } } : { state:'ready', resident:'M' }),
  } });
  return s;
}
const plan = { target:'M', label:'M', disabled:0, instance:1, edits:{}, formats:{ weights:'new' }, context:0, earlier:{ context:4096, formats:{ weights:'old' }, disabled:2 } };
test('the job sends the choice, checks that the server runs it, and goes back when it does not load', async () => {
  let s = server();
  await s.jobs.start({ ...plan });
  assert.deepEqual([s.jobs.get().ended, s.posts], ['ok', [['set_formats', { id:'M', disabled_taps:plan.disabled, formats:{ weights:'new' } }]]]);

  s = server({ takes:false });
  await s.jobs.start({ ...plan });
  assert.match(s.jobs.get().error, /could not start with these formats/);
  assert.equal(s.posts.length, 1);

  s = server({ loads:f => (f.weights === 'new' ? 'no room' : '') });
  await s.jobs.start({ ...plan });
  assert.deepEqual(s.posts.map(p => p[0]), ['set_formats', 'undo']); assert.deepEqual(s.posts[1][1], { id:'M', change:'server-edit', disabled_taps:2 }, 'this change, with the features it had');
  assert.match(s.jobs.get().error, /no room The model is back at its earlier settings/);
  assert.deepEqual(s.formats, { weights:'old' });
});

test('an output-only change reaches the model restart with every other choice intact', async () => {
  const before = { weights:'fp8', keys:'bf16', values:'fp8', drafter:'/draft', draft:'bf16', head:'bf16' };
  const choice = pickOption({ state:'ok', entry:'M', formats:{ ...before, head:'fp8' } });
  assert.ok(!sameFormats(before, choice.formats));
  const s = server();
  s.formats = before;
  await s.jobs.start({ ...plan, formatsBefore:before, formats:choice.formats });
  assert.deepEqual(s.posts, [['set_formats', { id:'M', formats:{ ...before, head:'fp8' }, disabled_taps:0 }]]);
  assert.equal(s.jobs.get().ended, 'ok');
});

test('a change to one part reaches restart with the remaining parts intact', async () => {
  const before = { weights:'bf16', head:'bf16', experts:'file', dense:'bf16', recurrent:'bf16' };
  const formats = { ...before, dense:'fp8' };
  const choice = pickOption({ value:'fp8', state:'ok', entry:'M', formats, also:[] });
  assert.equal(choice.note, '');
  assert.ok(!sameFormats(before, choice.formats));
  const s = server();
  s.formats = before;
  await s.jobs.start({ ...plan, earlier:{ ...plan.earlier, formats:before }, formats:choice.formats });
  assert.deepEqual(s.posts, [['set_formats', { id:'M', formats, disabled_taps:0 }]]);
  assert.equal(s.jobs.get().ended, 'ok');
});
