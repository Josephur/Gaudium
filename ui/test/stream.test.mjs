// Unit tests of the SSE parser and the chat-completion chunk reducer (no DOM, no server): node --test ui/test/
import test from 'node:test';
import assert from 'node:assert/strict';
import { createSSEParser, newSegment, applyChunk, parseArgs, readSSE, sampleOf, endNotice } from '../js/lib/stream.js';

const collect = (pieces, end = true) => {
  const out = [];
  const p = createSSEParser((e) => out.push(e));
  for (const s of pieces) p.feed(s);
  if (end) p.end();
  return out;
};

test('SSE: the same events whatever the pieces the bytes arrive in', () => {
  const wire = ': keep-alive\n\ndata: {"a":1}\n\nevent: progress\ndata: one\ndata: two\n\ndata: [DONE]\n\n';
  const whole = collect([wire]);
  assert.deepEqual(whole.map((e) => [e.event, e.data]), [['message', '{"a":1}'], ['progress', 'one\ntwo'], ['message', '[DONE]']]);
  assert.deepEqual(collect([...wire]), whole);                     // one character at a time
  for (let cut = 1; cut < wire.length; cut++) assert.deepEqual(collect([wire.slice(0, cut), wire.slice(cut)]), whole);
});

test('SSE: CRLF and CR line ends, a field without a space, an id that carries over, a last event with no blank line', () => {
  const ev = collect(['id: 7\r\ndata:x\r\n\r\ndata: y\rdata: z\r\rdata: tail']);
  assert.deepEqual(ev.map((e) => [e.data, e.id]), [['x', '7'], ['y\nz', '7'], ['tail', '7']]);
  // without end() the unterminated event is not delivered
  assert.equal(collect(['data: partial'], false).length, 0);
  // a comment and an empty data line alone are no event
  assert.deepEqual(collect([':c\n\n\n\n']), []);
});

test('chunks: reasoning, content, tool-call fragments, timings and the engine details', () => {
  const seg = newSegment();
  const r1 = applyChunk(seg, JSON.stringify({ id: 'chatcmpl-1', choices: [{ delta: { reasoning_content: 'think ' } }] }), 10);
  assert.equal(r1.changed, true);
  assert.equal(seg.startedAt, 10);
  assert.equal(seg.firstTokenAt, 10);
  applyChunk(seg, JSON.stringify({ id: 'chatcmpl-other', choices: [{ delta: { content: 'Hel' } }] }), 20);
  applyChunk(seg, JSON.stringify({ choices: [{ delta: { content: 'lo' } }], timings: { predicted_n: 2, predicted_ms: 8, launches: 1, prompt_n: 5, prompt_ms: 3 } }), 30);
  // a tool call streamed in pieces: the name once, the arguments in fragments
  applyChunk(seg, JSON.stringify({ choices: [{ delta: { tool_calls: [{ index: 0, id: 'call_1', function: { name: 'get_time', arguments: '{"tz":' } }] } }] }), 40);
  applyChunk(seg, JSON.stringify({ choices: [{ delta: { tool_calls: [{ index: 0, function: { arguments: '"UTC"}' } }] } }] }), 50);
  applyChunk(seg, JSON.stringify({ choices: [{ delta: {}, finish_reason: 'tool_calls' }], gaudium: { method: 'ds-a' }, usage: { completion_tokens: 9 } }), 60);
  const done = applyChunk(seg, '[DONE]', 70);
  assert.equal(done.done, true);
  assert.equal(seg.id, 'chatcmpl-1');                               // the first id is kept
  assert.equal(seg.reasoning, 'think ');
  assert.equal(seg.content, 'Hello');
  assert.deepEqual(seg.toolCalls, [{ id: 'call_1', name: 'get_time', arguments: '{"tz":"UTC"}', status: 'streaming' }]);
  assert.equal(seg.finish, 'tool_calls');
  assert.deepEqual(seg.gaudium, { method: 'ds-a' });
  assert.deepEqual(seg.usage, { completion_tokens: 9 });
  assert.equal(seg.samples.length, 1);
  assert.deepEqual(seg.samples[0], { t: 30, n: 2, ms: 8, launches: 1, drafts: 0, acc: 0, prompt_n: 5, prompt_ms: 3, cache_n: 0 });
  assert.equal(seg.done, true);
});

test('chunks: a whole message, object arguments, a repeated name, an error mid-stream, and junk', () => {
  const seg = newSegment();
  applyChunk(seg, JSON.stringify({ choices: [{ message: { content: 'all at once', tool_calls: [{ id: 'c', function: { name: 'f', arguments: { a: 1 } } }] } }] }), 5);
  assert.equal(seg.content, 'all at once');
  assert.deepEqual(seg.toolCalls[0], { id: 'c', name: 'f', arguments: '{"a":1}', status: 'streaming' });
  // a server that repeats the function name in every fragment does not double it
  applyChunk(seg, JSON.stringify({ choices: [{ delta: { tool_calls: [{ index: 0, function: { name: 'f' } }] } }] }), 6);
  assert.equal(seg.toolCalls[0].name, 'f');
  const bad = applyChunk(seg, '{not json', 7);
  assert.equal(bad.bad, true);
  const err = applyChunk(seg, JSON.stringify({ error: { message: 'context full', code: 400, type: 'invalid_request_error' } }), 8);
  assert.equal(err.error, true);
  assert.deepEqual(seg.error, { message: 'context full', code: 400, type: 'invalid_request_error' });
  // the prefill's progress before any token: started, but no first token yet
  const s2 = newSegment();
  applyChunk(s2, JSON.stringify({ prompt_progress: { total: 100, processed: 40 } }), 3);
  assert.equal(s2.startedAt, 3);
  assert.equal(s2.firstTokenAt, null);
  assert.deepEqual(s2.progress, { total: 100, processed: 40 });
});

test('sampleOf fills missing timings with zeros, and keeps a missing launch count missing', () => {
  assert.deepEqual(sampleOf({}, 1), { t: 1, n: 0, ms: 0, launches: null, drafts: 0, acc: 0, prompt_n: 0, prompt_ms: 0, cache_n: 0 });
  assert.equal(sampleOf({ launches: 0 }, 1).launches, 0);
});

test('tool-call arguments: empty is {}, broken JSON is kept as text', () => {
  assert.deepEqual(parseArgs(''), { value: {}, ok: true });
  assert.deepEqual(parseArgs('  '), { value: {}, ok: true });
  assert.deepEqual(parseArgs('{"q":"x"}'), { value: { q: 'x' }, ok: true });
  assert.deepEqual(parseArgs('{"q":'), { value: '{"q":', ok: false });
});

test('readSSE reads a response body split inside a multi-byte character', async () => {
  const bytes = new TextEncoder().encode('data: {"c":"é😀"}\n\ndata: [DONE]\n\n');
  const chunks = [bytes.slice(0, 13), bytes.slice(13, 16), bytes.slice(16)];   // cuts through é and the emoji
  const body = new ReadableStream({ start(c) { for (const b of chunks) c.enqueue(b); c.close(); } });
  const got = [];
  await readSSE({ body }, (d) => got.push(d));
  assert.deepEqual(got, ['{"c":"é😀"}', '[DONE]']);
});

test('a reply the repetition guard cut says so, not that it reached the token limit', () => {
  // the server ends a cut reply with finish_reason "length" and puts the cut in the last chunk's details
  const seg = newSegment();
  applyChunk(seg, JSON.stringify({ choices: [{ index: 0, delta: { content: 'a;\na;\na;\n' } }] }));
  applyChunk(seg, JSON.stringify({ choices: [{ index: 0, delta: {}, finish_reason: 'length' }],
    gaudium: { method: 'ds-ap', loop_guard: { cut: true, period: 43, repeated_tokens: 2048, at_token: 46026 } } }));
  assert.equal(seg.finish, 'length');
  const said = endNotice(seg);
  assert.match(said, /repetition guard/);
  assert.match(said, /43-token passage/);
  assert.match(said, /2048 tokens/);
  assert.doesNotMatch(said, /token limit/);
  // a one-token loop reads naturally
  assert.match(endNotice({ finish: 'length', gaudium: { loop_guard: { cut: true, period: 1, repeated_tokens: 2048 } } }), /the same token \(/);
  // a cut reply that already holds tool calls ends with 'tool_calls': the notice is shown all the same
  assert.match(endNotice({ finish: 'tool_calls', gaudium: { loop_guard: { cut: true, period: 60, repeated_tokens: 2048 } } }), /repetition guard.*60-token passage/);
  // a compaction summary that was cut is still used, and says so
  assert.match(endNotice(seg, true), /summary kept repeating.*used as it is/);
  // the endings without a cut keep their lines; a reply that ended by itself has none
  assert.equal(endNotice({ finish: 'length', gaudium: { method: 'ds-ap' } }), 'Stopped at the token limit.');
  assert.equal(endNotice({ finish: 'length' }, true), 'The summary reached its token budget and is used as it is.');
  assert.equal(endNotice({ finish: 'cancelled' }), 'Stopped.');
  assert.equal(endNotice({ finish: 'stop', gaudium: {} }), '');
  assert.equal(endNotice({ finish: 'tool_calls' }), '');
  assert.equal(endNotice(null), '');
});
