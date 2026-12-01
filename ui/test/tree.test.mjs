// Unit tests of the conversation tree: branches, paths, the request messages built from a path (no DOM): node --test ui/test/
import test from 'node:test';
import assert from 'node:assert/strict';
import {
  uid, newConversation, addChild, update, activePath, pathTo, siblings, switchSibling, removeSubtree, searchText, titleFrom,
  toApiMessages, toolResultText, userContent,
} from '../js/lib/tree.js';

// a conversation: root -> u1 -> a1, with ids that read well in failures
function chat() {
  const { conv, messages } = newConversation(1000);
  let m = addChild(messages, conv.root, { id: 'u1', role: 'user', content: 'first question' });
  m = addChild(m, 'u1', { id: 'a1', role: 'assistant', segments: [{ content: 'first answer', finish: 'stop' }] });
  return { conv, m };
}
const ids = (path) => path.map((n) => n.id);

test('new conversations: a root node, unique ids, the creation time', () => {
  const { conv, messages } = newConversation(42);
  assert.equal(conv.created, 42);
  assert.equal(conv.title, 'New chat');
  assert.deepEqual(Object.keys(messages), [conv.root]);
  assert.equal(messages[conv.root].role, 'root');
  assert.match(uid('x'), /^x_[0-9a-z]+$/);
  assert.notEqual(uid(), uid());
});

test('the shown path follows the active branch; regenerate and edit add siblings', () => {
  let { conv, m } = chat();
  assert.deepEqual(ids(activePath(m, conv.root)), ['u1', 'a1']);
  m = addChild(m, 'u1', { id: 'a2', role: 'assistant', segments: [{ content: 'second try' }] });   // regenerate
  assert.deepEqual(ids(activePath(m, conv.root)), ['u1', 'a2']);
  assert.deepEqual(siblings(m, 'a2'), { index: 1, count: 2, ids: ['a1', 'a2'] });
  m = switchSibling(m, 'a2', -1);
  assert.deepEqual(ids(activePath(m, conv.root)), ['u1', 'a1']);
  assert.equal(switchSibling(m, 'a1', -1), m, 'no sibling before the first');
  assert.equal(switchSibling(m, 'a1', 5), m, 'no sibling past the last');
  m = addChild(m, conv.root, { id: 'u2', role: 'user', content: 'edited question' });           // edit the first message
  assert.deepEqual(ids(activePath(m, conv.root)), ['u2']);
  assert.deepEqual(ids(pathTo(m, 'a2')), ['u1', 'a2']);
  assert.deepEqual(siblings(m, conv.root), { index: 0, count: 1, ids: [conv.root] });
  // an active id that points nowhere falls back to the newest child
  m = update(m, conv.root, { active: 'gone' });
  assert.deepEqual(ids(activePath(m, conv.root)), ['u2']);
});

test('update and removeSubtree keep the map consistent', () => {
  let { conv, m } = chat();
  assert.equal(update(m, 'nope', { x: 1 }), m);
  m = update(m, 'a1', (n) => ({ segments: [...n.segments, { content: 'more' }] }));
  assert.equal(m.a1.segments.length, 2);
  m = addChild(m, 'a1', { id: 'u3', role: 'user', content: 'follow-up' });
  m = addChild(m, 'u1', { id: 'a2', role: 'assistant', segments: [] });
  m = switchSibling(m, 'a2', -1);                                    // a1 shown
  const r = removeSubtree(m, 'a1');
  assert.equal(r.a1, undefined);
  assert.equal(r.u3, undefined, 'the subtree goes too');
  assert.deepEqual(r.u1.children, ['a2']);
  assert.equal(r.u1.active, 'a2');
  assert.equal(removeSubtree(m, conv.root), m, 'the root stays');
  // a cycle in a damaged tree does not hang the path walks
  const loop = { ...m, u1: { ...m.u1, active: 'a1' }, a1: { ...m.a1, children: ['u1'], active: 'u1' } };
  assert.ok(activePath(loop, conv.root).length <= 3);
  assert.ok(pathTo({ x: { id: 'x', parent: 'y', role: 'user' }, y: { id: 'y', parent: 'x', role: 'user' } }, 'x').length <= 2);
});

test('search text and titles', () => {
  const { conv, m } = chat();
  const s = searchText({ ...conv, title: 'My Title' }, m);
  assert.match(s, /my title/);
  assert.match(s, /first question/);
  assert.match(s, /first answer/);
  assert.equal(s, s.toLowerCase());
  assert.equal(titleFrom(''), 'New chat');
  assert.equal(titleFrom('  hello\n  world '), 'hello world');
  const t = titleFrom('word '.repeat(30));
  assert.ok(t.length <= 62 && t.endsWith('…'), t);
});

test('request messages: system, reasoning sent back, a tool loop as tool_calls + tool messages', () => {
  const path = [
    { id: 'u', role: 'user', content: 'what time is it?' },
    { id: 'a', role: 'assistant', segments: [
      { reasoning: 'need a tool', content: '', toolCalls: [{ id: 'c1', name: 'clock', arguments: '{"tz":"UTC"}', result: { t: '12:00' } }, { id: 'c2', name: '', arguments: '' }] },
      { content: 'It is noon.', reasoning: 'done' },
      { error: { message: 'x' } },                                       // a failed pass with nothing to send
      { kind: 'compaction', content: 'ignored' },
    ] },
  ];
  assert.deepEqual(toApiMessages(path, { system: 'Be brief.' }), [
    { role: 'system', content: 'Be brief.' },
    { role: 'user', content: 'what time is it?' },
    { role: 'assistant', content: '', reasoning_content: 'need a tool', tool_calls: [{ id: 'c1', type: 'function', function: { name: 'clock', arguments: '{"tz":"UTC"}' } }] },
    { role: 'tool', tool_call_id: 'c1', content: '{"t":"12:00"}' },
    { role: 'assistant', content: 'It is noon.', reasoning_content: 'done' },
  ]);
  const noReason = toApiMessages(path, { sendReasoning: false });
  assert.equal(noReason[0].role, 'user', 'no empty system message');
  assert.ok(noReason.every((x) => !('reasoning_content' in x)));
});

test('tool results: text, JSON, an error, a declined call', () => {
  assert.equal(toolResultText({ result: 'plain' }), 'plain');
  assert.equal(toolResultText({ result: [1, 2] }), '[1,2]');
  assert.equal(toolResultText({ error: 'timeout' }), 'Error: timeout');
  assert.equal(toolResultText({ status: 'denied' }), 'The user declined to run this tool.');
  assert.equal(toolResultText({}), '');
});

test('user content: media parts before the text, files as text blocks, no empty text part', () => {
  assert.equal(userContent({ content: 'hi' }), 'hi');
  assert.equal(userContent({ content: 'see', attachments: [{ kind: 'text', name: 'a.txt', text: 'abc' }] }), 'File: a.txt\n```\nabc\n```\n\nsee');
  const parts = userContent({ content: 'look', attachments: [
    { kind: 'audio', dataUrl: 'data:audio/wav;base64,QUJD' },
    { kind: 'image', dataUrl: 'data:image/png;base64,AA' },
    { kind: 'pdf', name: 'p.pdf', pages: ['data:image/png;base64,P1'] },
  ] });
  assert.deepEqual(parts.map((p) => p.type), ['image_url', 'image_url', 'input_audio', 'text']);
  assert.equal(parts[1].image_url.url, 'data:image/png;base64,P1');
  assert.deepEqual(parts[2].input_audio, { data: 'QUJD', format: 'wav' });
  const only = userContent({ content: '', attachments: [{ kind: 'image', dataUrl: 'data:image/png;base64,AA' }] });
  assert.deepEqual(only, [{ type: 'image_url', image_url: { url: 'data:image/png;base64,AA' } }]);
  // a PDF read as text goes in as a text block, its page images are not needed
  assert.equal(userContent({ content: '', attachments: [{ kind: 'pdf', name: 'd.pdf', text: 'pdf text' }] }), 'File: d.pdf\n```\npdf text\n```');
});
