// Unit tests of several answers to one message (no DOM, no server): node --test ui/test/
import test from 'node:test';
import assert from 'node:assert/strict';
import { applyAnswers, newAnswers, answersIn, answersMax, endAnswers, addAnswers, dropAnswers, shownAnswer, ofFirst, recordOf, holdCalls, heldCalls } from '../js/lib/answers.js';
import { newConversation, addChild, activePath, pathTo, siblings, switchSibling, toApiMessages } from '../js/lib/tree.js';
import { finalStats } from '../js/lib/stats.js';
import { hbmLine } from '../js/lib/profile.js';
import { DEFAULTS } from '../js/lib/settings.js';
import { OPTIONS, blocked, replyFields, answersNote, withOption, settingsFor, changedOptions, resetOptions } from '../js/lib/options.js';
import { buildBody, streamAnswers } from '../js/lib/api.js';
import { saveConversation, loadTree, exportConversations, importConversations, listConversations } from '../js/lib/db.js';
import { draw, all, off } from './render.mjs';

const chunk = (index, delta, more = {}, finish = null) => ({ id: 'chatcmpl-1', choices: [{ index, delta, finish_reason: finish }], ...more });
const feed = (segs, ...events) => { let now = 0; for (const e of events) applyAnswers(segs, typeof e === 'string' ? e : JSON.stringify(e), ++now); return segs; };
const times = (n, ms) => ({ prompt_n: 10, cache_n: 0, prompt_ms: 5, predicted_n: n, predicted_ms: ms, launches: n });
const call = (id, name = 'get_datetime') => ({ tool_calls: [{ index: 0, id, type: 'function', function: { name, arguments: '{}' } }] });
// the end of a sampled request as the server writes it: the first generation's numbers on the last answer's chunk
const lastChunk = (n, finish = 'stop') => chunk(n - 1, {}, {
  usage: { prompt_tokens: 10, completion_tokens: 99, total_tokens: 109 }, timings: { ...times(4, 40), launches: 2 },
  gaudium: { method: 'df', aseq: '11', steps: 2, prefix: { tier: 'device' }, sampling: { greedy: false, temperature: 0.7, seed: 40 }, n, generations: n,
    choices: Array.from({ length: n }, (_, i) => ({ index: i, seed: 40 + i, completion_tokens: 4 + i, finish_reason: 'stop', prompt_ms: 5 + i, reused_tokens: i ? 8 : 0, decode_tok_s: 100, ...(i === 1 ? { loop_guard: { cut: true, period: 1, repeated_tokens: 9, at_token: 5 } } : {}) })) },
}, finish);

test('interleaved chunks: each answer keeps its own text, reasoning, tool calls, end and numbers', () => {
  const segs = feed(newAnswers(3), chunk(0, { role: 'assistant', content: '' }), chunk(1, { role: 'assistant', content: '' }), chunk(2, { role: 'assistant', content: '' }),
    chunk(1, { reasoning_content: 'b thinks' }, { timings: times(2, 20) }), chunk(0, { content: 'A' }, { timings: times(1, 10) }), chunk(1, { content: 'B' }, { timings: times(3, 30) }),
    chunk(2, call('call_c')), chunk(0, { content: 'a' }, { timings: times(2, 20) }), chunk(0, {}, {}, 'length'), chunk(1, {}, {}, 'stop'), lastChunk(3, 'tool_calls'), '[DONE]');
  assert.deepEqual(segs.map((g) => [g.reasoning, g.content, g.toolCalls.map((c) => c.id), g.finish, g.done]),
    [['', 'Aa', [], 'length', true], ['b thinks', 'B', [], 'stop', true], ['', '', ['call_c'], 'tool_calls', true]]);
  assert.deepEqual(segs.map((g) => g.samples.map((x) => x.n)), [[1, 2, 4], [2, 3, 5], [6]]);
});

test('the end of the request: what the server measured on the first answer stays there, each gets its own seed and counts', () => {
  const segs = feed(newAnswers(3), chunk(0, { content: 'A' }, { timings: times(1, 10) }), chunk(1, { content: 'B' }, { timings: times(3, 30) }), chunk(2, { content: 'C' }, { timings: times(1, 10) }), lastChunk(3));
  assert.deepEqual(segs.map((g) => g.gaudium.sampling.seed), [40, 41, 42]);
  assert.deepEqual(segs.map((g) => [g.gaudium.method, g.gaudium.aseq, !!g.gaudium.prefix, !!g.gaudium.loop_guard]), [['df', '11', true, false], ['df', undefined, false, true], ['df', undefined, false, false]]);
  assert.deepEqual(segs.map((g) => g.usage), [4, 5, 6].map((n) => ({ prompt_tokens: 10, completion_tokens: n, total_tokens: 10 + n })));
  assert.deepEqual(segs.map((g) => { const s = finalStats(g); return [s.n, Math.round(s.ms), s.promptN, s.cacheN]; }), [[4, 40, 10, 0], [5, 40, 2, 8], [6, 50, 2, 8]]);
  // tokens that no measured step covers: no tokens per step are made up for them
  assert.deepEqual(segs.map((g) => finalStats(g).perStep), [2, null, null]);
  const whole = feed(newAnswers(2), chunk(1, { content: 'B' }, { timings: { ...times(5, 40), launches: 2 } }), lastChunk(2));
  assert.equal(finalStats(whole[1]).perStep, 2.5);
});

test('saved usage follows the cached prompt of each generation and leaves the original totals alone', () => {
  const last = lastChunk(3);
  last.usage.prompt_tokens_details = { cached_tokens: 0, audio_tokens: 2 };
  const segs = feed(newAnswers(3), last);
  assert.deepEqual(segs.map((g) => g.usage.prompt_tokens_details), [0, 8, 8].map((cached_tokens) => ({ cached_tokens, audio_tokens: 2 })));
  assert.deepEqual(last.usage.prompt_tokens_details, { cached_tokens: 0, audio_tokens: 2 });
  last.usage.prompt_tokens_details.cached_tokens = 6;
  last.gaudium.choices[1].reused_tokens = 0;
  delete last.gaudium.choices[2].reused_tokens;
  const again = feed(newAnswers(3), last);
  assert.deepEqual(again[1].usage.prompt_tokens_details, { cached_tokens: 0, audio_tokens: 2 });
  assert.deepEqual(again[2].usage.prompt_tokens_details, { audio_tokens: 2 });
});

test('the answers of a greedy request are one generation: all of it is true of each', () => {
  const last = lastChunk(2); last.gaudium.generations = 1; last.gaudium.choices.forEach((c) => { c.seed = null; delete c.loop_guard; });
  const segs = feed(newAnswers(2), chunk(0, { content: 'x' }), chunk(1, { content: 'x' }), last);
  assert.deepEqual(segs.map((g) => [g.gaudium.aseq, g.timings.predicted_n, g.gaudium.sampling.seed]), [['11', 4, null], ['11', 4, null]]);
});

test('an answer whose own chunks name no end and no numbers gets both from the last event', () => {
  const last = lastChunk(2); last.choices = []; last.gaudium.choices[0].finish_reason = 'stop'; last.gaudium.choices[1].finish_reason = 'length';
  const segs = feed(newAnswers(2), chunk(0, { content: 'A' }), chunk(1, { content: 'B' }), last, '[DONE]');
  endAnswers(segs);
  assert.deepEqual(segs.map((g) => [g.finish, g.error, finalStats(g).n]), [['stop', null, 4], ['length', null, 5]]);
  // with ends of their own and `timings_per_token` off: the counts of the list
  const plain = lastChunk(2); plain.gaudium.choices[1].completion_tokens = 1;
  const two = feed(newAnswers(2), chunk(0, { content: 'A' }), chunk(1, { content: 'B' }), chunk(0, {}, {}, 'stop'), plain, '[DONE]');
  assert.deepEqual(two.map((g) => { const s = finalStats(g); return [s.n, s.promptN, s.cacheN, s.perStep, g.usage.completion_tokens]; }), [[4, 10, 0, 2, 4], [1, 2, 8, null, 1]]);
  // an end that came with the answer's own chunk stays
  assert.deepEqual(feed(newAnswers(2), chunk(0, {}, {}, 'tool_calls'), last)[0].finish, 'tool_calls');
});

test('a tool call that came before the one in front of it does not break the end of the others', () => {
  const late = { tool_calls: [{ index: 1, id: 'second', function: { name: 'f', arguments: '{' } }] };
  const segs = feed(newAnswers(3), chunk(0, { content: 'A' }), chunk(1, late), chunk(2, { content: 'C' }));
  assert.equal(endAnswers(segs, { aborted: true }), true);
  for (const g of segs) holdCalls(g);
  assert.deepEqual(segs.map((g) => [g.content, g.finish, g.toolCalls.map((c) => [c.id, c.status])]), [['A', 'cancelled', []], ['', 'cancelled', [['second', 'skipped']]], ['C', 'cancelled', []]]);
  assert.equal(JSON.stringify(segs[1].toolCalls).includes('null'), false);
});

test('the record of the card stays with the generation it was taken on', () => {
  const rec = { profile: { step_ms: 5 } };
  const of = (generations) => { const last = lastChunk(3); last.gaudium.generations = generations; return feed(newAnswers(3), last); };
  assert.deepEqual(of(3).map((g, i) => [ofFirst(g, i), recordOf(g, i, rec) === rec]), [[true, true], [false, false], [false, false]]);
  assert.deepEqual(of(1).map(ofFirst), [true, true, true]);   // the copies of a greedy request
  assert.match(hbmLine(recordOf(of(3)[1], 1, rec).profile, true).text, /measured with the first answer/);
});

test('several choices in one event, a choice without an index, and progress for all', () => {
  const segs = feed(newAnswers(2), { prompt_progress: { total: 9, processed: 3 } },
    { choices: [{ index: 1, delta: { content: 'B' } }, { index: 0, delta: { content: 'A' } }] }, { choices: [{ delta: { content: '1' } }, { delta: { content: '2' }, finish_reason: 'stop' }] });
  assert.deepEqual(segs.map((g) => [g.content, g.finish, g.progress.processed]), [['A1', null, 3], ['B2', 'stop', 3]]);
});

test('the live readouts go to the first answer, though the last one\'s chunk brings them', () => {
  const segs = feed(newAnswers(2), chunk(1, { content: 'B' }, { gaudium_insight: { unavailable: 'why' } }));
  assert.equal(segs[1].insight, null);
  assert.equal(segs[0].insight.none, 'why');
});

test('junk in the stream changes nothing, and an answer without an end says so', () => {
  const segs = newAnswers(2);
  for (const bad of ['{not json', 'null', '7', '[]', '{"choices":[null,3]}', '{"choices":{"0":1}}', '{"choices":[{"index":2,"delta":{"content":"x"}}]}', '{"choices":[{"index":-1,"delta":{"content":"x"}}]}', '{"choices":[{"index":"1","delta":{"content":"x"}}]}'])
    assert.deepEqual(applyAnswers(segs, bad, 1), [], bad);
  feed(segs, chunk(0, { content: 'whole' }, {}, 'stop'), chunk(1, { content: 'ha' }), '[DONE]');
  assert.equal(endAnswers(segs), true);
  assert.deepEqual(segs.map((g) => [g.content, g.finish, !!g.error]), [['whole', 'stop', false], ['ha', null, true]]);
  assert.match(segs[1].error.message, /before this answer was complete/);
});

test('an error cuts the answers that have not ended and leaves the others alone', () => {
  const segs = feed(newAnswers(3), chunk(0, { content: 'A' }, {}, 'stop'), chunk(1, { content: 'B' }), { error: { message: 'the lane failed', code: 500 } }, '[DONE]');
  assert.equal(endAnswers(segs), true);
  assert.deepEqual(segs.map((g) => (g.error ? g.error.message : g.finish)), ['stop', 'the lane failed', 'the lane failed']);
});

test('Stop keeps what was written; before anything was, one answer is left', () => {
  const some = feed(newAnswers(2), chunk(0, { content: 'A' }));
  assert.equal(endAnswers(some, { aborted: true }), true);
  assert.deepEqual(some.map((g) => [g.content, g.finish, g.error]), [['A', 'cancelled', null], ['', 'cancelled', null]]);
  assert.equal(endAnswers(feed(newAnswers(2), chunk(0, { role: 'assistant', content: '' })), { aborted: true }), false);
  assert.equal(endAnswers(newAnswers(2), { error: { message: 'no' } }), false);
});

function chat() {
  const { conv, messages } = newConversation();
  let m = addChild(messages, conv.root, { id: 'u', role: 'user', content: 'Hi', created: 1 });
  m = addChild(m, 'u', { id: 'old', role: 'assistant', segments: [{ content: 'before', toolCalls: [], finish: 'stop' }], created: 1 });
  m = addChild(m, 'u', { id: 'a', role: 'assistant', segments: [], created: 2 });
  return { conv, m };
}
const answer = (id, content = '', more = {}) => ({ id, role: 'assistant', created: 2, segments: [{ content, reasoning: '', toolCalls: [], finish: 'stop', ...more }] });

test('answers become branches behind the first, and the chat goes on from any of them', () => {
  const { conv, m } = chat();
  let t = addAnswers(m, 'a', [answer('b', 'second'), answer('c', 'third')]);
  assert.deepEqual(t.u.children, ['old', 'a', 'b', 'c']);
  assert.equal(t.u.active, 'a');
  t = switchSibling(switchSibling(t, 'a', 1), 'b', 1);
  assert.deepEqual([activePath(t, conv.root).at(-1).id, siblings(t, 'c').index], ['c', 3]);
  t = addChild(t, 'c', { id: 'u2', role: 'user', content: 'more', created: 3 });
  assert.deepEqual(toApiMessages(activePath(t, conv.root)).map((x) => x.content), ['Hi', 'third', 'more']);
  // between two branches they keep their place, and taken back they leave the others as they were
  const between = addAnswers({ ...m, u: { ...m.u, active: 'b' } }, 'old', [answer('b')]);
  assert.deepEqual(between.u.children, ['old', 'b', 'a']);
  const back = dropAnswers(between, 'old', ['b']);
  assert.deepEqual([back.u.children, back.u.active, 'b' in back], [['old', 'a'], 'old', false]);
});

test('the screen follows the answer the reader looks at', () => {
  const st = { msgId: 'a', seg: 1, phase: 'sending', rec: 'card', answers: [{ id: 'a', seg: 'A', phase: 'answering' }, { id: 'b', seg: 'B', phase: 'thinking' }] };
  const seen = (id) => { const x = shownAnswer(st, [{ id: 'u' }, { id }]); return [x.msgId, x.seg, x.phase, x.rec]; };
  assert.deepEqual([seen('b'), seen('elsewhere')], [['b', 'B', 'thinking', recordOf({}, 1)], ['a', 'A', 'answering', 'card']]);
  const one = { msgId: 'a', seg: 'A' };
  assert.equal(shownAnswer(one, []), one);
  assert.equal(shownAnswer(null, []), null);
});

test('the tools of an answer wait until the chat goes on with it', () => {
  const [a, b, c] = feed(newAnswers(3), chunk(0, call('1'), {}, 'tool_calls'), chunk(1, call('2'), {}, 'length'), chunk(2, { content: 'no tool' }, {}, 'stop'));
  for (const g of [a, b, c]) holdCalls(g);
  assert.deepEqual([a, b].map((g) => g.toolCalls[0].status), ['held', 'skipped']);
  const node = (g, children = []) => ({ id: 'x', role: 'assistant', children, segments: [g] });
  assert.deepEqual([node(a), node(b), node(c), node(a, ['u2'])].map(heldCalls), [1, 0, 0, 0]);
  assert.deepEqual([heldCalls({ role: 'assistant', children: [], segments: [] }), heldCalls({ role: 'user' }), heldCalls(undefined)], [0, 0, 0]);
  // written past instead: the model is told that the tool did not run
  assert.equal(toApiMessages([node(a)]).at(-1).content, 'This tool was not run.');
});

test('saved, loaded, exported and imported, the answers and their waiting tools are still there', async () => {
  const { conv, m } = chat();
  const t = addAnswers(m, 'a', [answer('b', '', { toolCalls: [{ id: '1', name: 'f', arguments: '{}', status: 'held' }], finish: 'tool_calls' })]);
  await saveConversation(conv, t);
  assert.deepEqual((await loadTree(conv.id)).u.children, ['old', 'a', 'b']);
  await importConversations(JSON.parse(JSON.stringify(await exportConversations([conv.id]))));
  const copy = await loadTree((await listConversations()).find((c) => c.id !== conv.id).id);
  assert.deepEqual([copy.u.children, copy.u.active, heldCalls(copy.b)], [['old', 'a', 'b'], 'a', 1]);
  assert.deepEqual(pathTo(copy, 'b').map((x) => x.id), ['u', 'b']);
});

const own = (s) => ({ ...DEFAULTS, ...s });
test('one answer is the default, and only the first request of a reply asks for more', () => {
  const asks = (s, opts) => buildBody([], own(s), [], opts).n;
  assert.deepEqual([asks({}, { answers: true }), asks({ answers: '1' }, { answers: true }), asks({ answers: '3' }, { answers: true })], [undefined, undefined, 3]);
  // tool loops, forks, summaries and counts, also when the extra request JSON names a number
  for (const opts of [undefined, { continueFinal: true }, { logprobs: false, plain: true }]) for (const s of [{ answers: '3' }, { custom: '{"n":3}' }]) assert.equal(asks(s, opts), undefined);
  assert.equal(asks({ answers: '3' }, { answers: true, plain: true }), undefined);
  assert.equal(asks({ custom: '{"n":3}' }, { answers: true }), 3);
  assert.deepEqual([{}, { n: 1 }, { n: 4 }, { n: '4' }, { n: 2.5 }, { n: 1e9 }].map(answersIn), [1, 1, 4, 1, 1, 1]);
  // ghost drafts belong to a reply with one answer
  const ghost = (answers) => buildBody([], own({ answers, ghost: true }), [], { answers: true }).gaudium_ghost;
  assert.deepEqual([ghost(''), ghost('2')], [true, undefined]);
});

test('what does not go together is said and not sent', () => {
  const s = own({ answers: '3', thinking_budget: '256' });
  assert.match(blocked('answers', s), /Longest thinking/);
  assert.deepEqual([replyFields(s, { answers: true }).n, replyFields(s, { answers: true }).thinking_budget_tokens], [undefined, 256]);
  // a budget that is not sent is in nobody's way
  assert.equal(replyFields({ ...s, thinking: 'off' }, { answers: true }).n, 3);
  assert.match(blocked('answers', own({ answers: '3', answersMax: 1 })), /one answer/);
  assert.equal(replyFields(own({ answers: '3', answersMax: 1 }), { answers: true }).n, undefined);
  const note = (o, c) => answersNote(own({ answers: '3', ghost: false, insight: false, ...o }), c);
  assert.equal(note({}), '');
  assert.match(note({}, { greedy: true }), /all answers are the same/);
  assert.match(note({}, { tools: 1 }), /only after you continue/);
  assert.equal(note({ answers: '' }, { greedy: true, tools: 1 }), '');
});

test('the number belongs to one model, and the reset takes it back', () => {
  const s = withOption(DEFAULTS, 'a', 'answers', '3');
  assert.deepEqual([settingsFor(s, 'a').answers, settingsFor(s, 'b').answers], ['3', '']);
  assert.deepEqual(changedOptions(s, 'a').map((o) => o.key), ['answers']);
  assert.equal(settingsFor(resetOptions(s, 'a'), 'a').answers, '');
});

test('the panel shows the range of the server, or why there is no choice', async () => {
  const { ReplyOptions } = await import('../js/ui/options.js');
  const show = async (props, more = {}) => {
    const settings = own({ answers: '9', ...more });
    const root = await draw(ReplyOptions, { settings, set() {}, props, model: 'a', changed: [], onReset() {}, methods: [], efforts: [], drafts: { range: null, value: '' }, onDrafts() {}, greedy: true });
    const [box] = all(root, (e) => (e.id || e.attrs.id) === 's-answers');
    return { off: off(box), says: box.parentNode.textContent };
  };
  assert.match((await show({ max_choices: 4 })).says, /Answers takes a whole number from 1 to 4\./);
  assert.match((await show({ max_choices: 16 })).says, /At temperature 0 all answers are the same/);
  assert.match((await show({})).says, /the arrows under an answer/);   // an older server: its limit is not known
  const one = await show({ max_choices: 1 });
  assert.deepEqual([one.off, /one answer to a message/.test(one.says)], [true, true]);
  assert.equal((await show({ max_choices: 8 }, { thinking_budget: '5' })).off, true);
  assert.deepEqual([answersMax(null), answersMax({ max_choices: 0 }), answersMax({ max_choices: 8 })], [null, null, 8]);
  assert.equal(OPTIONS.find((o) => o.key === 'answers').max, 64);
});

test('a stream cut in the middle keeps what came, and a refused request opens no branch', async (t) => {
  const bytes = new TextEncoder().encode([chunk(0, { content: 'é' }), chunk(1, { content: 'B' })].map((c) => `data: ${JSON.stringify(c)}\n\n`).join(''));
  let opened = 0; const seen = [];
  t.mock.method(globalThis, 'fetch', async () => new Response(new ReadableStream({ start(c) { for (const b of bytes) c.enqueue(Uint8Array.of(b)); c.close(); } })));
  const segs = newAnswers(2);
  await streamAnswers({ n: 2 }, segs, { onOpen: () => { opened++; }, onUpdate: (i) => seen.push(i) });
  assert.deepEqual([opened, seen, segs.map((g) => g.content)], [1, [0, 1], ['é', 'B']]);
  t.mock.method(globalThis, 'fetch', async () => new Response('{"error":{"message":"\'n\' = 9 choices"}}', { status: 400 }));
  await assert.rejects(streamAnswers({ n: 9 }, newAnswers(9), { onOpen: () => { opened++; }, onUpdate() {} }), /'n' = 9 choices/);
  assert.equal(opened, 1);
});
