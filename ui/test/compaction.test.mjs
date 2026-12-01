// Unit tests of conversation compaction: what a summary replaces in the requests, what can be compacted, the
// summarisation request, inserting and undoing a compaction, and the stored-schema migration (no DOM): node --test ui/test/
import test from 'node:test';
import assert from 'node:assert/strict';
import {
  newConversation, addChild, activePath, toApiMessages, lastCut, displayCut, countMessages, compactableCount,
  summarySystem, compactionInstruction, compactionMessages, insertAbove, spliceOut, usableSummary, nodeSummary, SUMMARY_PREFILL,
} from '../js/lib/tree.js';
import { migrateTree, migrateRecord, SCHEMA } from '../js/lib/migrate.js';

const ans = (id, content) => ({ id, role: 'assistant', segments: [{ content, finish: 'stop' }] });
const summary = (content = `${SUMMARY_PREFILL}\nthe user wants X`, extra = {}) => ({ content, finish: 'stop', ...extra });
const comp = (id, seg = summary(), compacted = 2) => ({ id, role: 'compaction', segments: [seg], compacted });

// root -> u1 -> a1 -> [compaction k] -> u2 -> a2
function compacted(seg) {
  const { conv, messages } = newConversation(0);
  let m = addChild(messages, conv.root, { id: 'u1', role: 'user', content: 'q1' });
  m = addChild(m, 'u1', ans('a1', 'r1'));
  m = addChild(m, 'a1', comp('k', seg));
  m = addChild(m, 'k', { id: 'u2', role: 'user', content: 'q2' });
  m = addChild(m, 'u2', ans('a2', 'r2'));
  return { conv, m };
}

test('a usable summary needs a finished segment with text past the prefill', () => {
  assert.equal(usableSummary(summary()), true);
  assert.equal(usableSummary(summary(undefined, { finish: 'length' })), true);
  assert.equal(usableSummary(summary(SUMMARY_PREFILL)), false);
  assert.equal(usableSummary(summary(undefined, { finish: null })), false);           // still streaming, or stopped
  assert.equal(usableSummary(summary(undefined, { error: { message: 'x' } })), false);
  assert.equal(usableSummary(null), false);
  assert.equal(nodeSummary(ans('a', 'x')), null);
});

test('after a compaction only the summary (in the system message) and what follows are sent', () => {
  const { conv, m } = compacted();
  const path = activePath(m, conv.root);
  assert.deepEqual(path.map((n) => n.id), ['u1', 'a1', 'k', 'u2', 'a2']);
  assert.equal(displayCut(path), 2);
  assert.equal(countMessages(path.slice(0, 2)), 2);
  const msgs = toApiMessages(path, { system: 'Be kind.' });
  assert.deepEqual(msgs.map((x) => x.role), ['system', 'user', 'assistant']);
  assert.ok(msgs[0].content.startsWith('Be kind.\n\n'));
  assert.match(msgs[0].content, /replaces the 2 earlier messages/);
  assert.match(msgs[0].content, /<conversation_summary>\n## Goal\nthe user wants X\n<\/conversation_summary>$/);
  assert.equal(msgs[1].content, 'q2');
});

test('an unusable summary is no cut: the whole conversation is sent', () => {
  for (const seg of [summary(undefined, { finish: null }), summary(undefined, { error: { message: 'boom' } }), summary(SUMMARY_PREFILL)]) {
    const { conv, m } = compacted(seg);
    const path = activePath(m, conv.root);
    assert.equal(lastCut(path), null);
    assert.equal(displayCut(path), -1);
    assert.deepEqual(toApiMessages(path).map((x) => x.content), ['q1', 'r1', 'q2', 'r2']);
  }
});

test('branches: a branch above the compaction sends everything, a regenerate below it keeps the summary', () => {
  let { conv, m } = compacted();
  m = addChild(m, 'u1', ans('a1b', 'other r1'));                   // regenerate above the marker
  assert.deepEqual(toApiMessages(activePath(m, conv.root)).map((x) => x.content), ['q1', 'other r1']);
  ({ conv, m } = compacted());
  m = addChild(m, 'u2', ans('a2b', 'other r2'));                   // regenerate below it
  const msgs = toApiMessages(activePath(m, conv.root));
  assert.equal(msgs[0].role, 'system');
  assert.deepEqual(msgs.slice(1).map((x) => x.content), ['q2', 'other r2']);
});

test('a later compaction wins; the summary note without a system prompt or a count', () => {
  let { conv, m } = compacted();
  m = addChild(m, 'a2', comp('k2', summary(`${SUMMARY_PREFILL}\nsecond`), 0));
  m = addChild(m, 'k2', { id: 'u3', role: 'user', content: 'q3' });
  const path = activePath(m, conv.root);
  const cut = lastCut(path);
  assert.equal(cut.node.id, 'k2');
  const msgs = toApiMessages(path);
  assert.match(msgs[0].content, /^The conversation so far was compacted/);
  assert.match(msgs[0].content, /replaces the earlier messages/);
  assert.match(msgs[0].content, /second/);
  assert.equal(summarySystem('  ', 'x', 0).startsWith('The conversation'), true);
});

test('an in-turn compaction of a tool loop: summary, that turn\'s user message again, the passes after it', () => {
  const path = [
    { id: 'u1', role: 'user', content: 'research this' },
    { id: 'a1', role: 'assistant', segments: [
      { content: '', toolCalls: [{ id: 'c1', name: 'search', arguments: '{}', result: 'r' }] },
      { kind: 'compaction', ...summary(), compacted: 3 },
      { content: 'after the summary', finish: 'stop' },
    ] },
  ];
  const cut = lastCut(path);
  assert.deepEqual([cut.at, cut.seg, cut.compacted], [1, 1, 3]);
  assert.equal(displayCut(path), -1, 'an in-turn summary hides no message');
  const msgs = toApiMessages(path);
  assert.deepEqual(msgs.map((x) => [x.role, x.content]), [
    ['system', msgs[0].content], ['user', 'research this'], ['assistant', 'after the summary'],
  ]);
  assert.match(msgs[0].content, /3 earlier messages/);
  assert.equal(compactableCount(path), 1);
});

test('what can be compacted, and the summarisation request', () => {
  const { conv, m } = compacted();
  const path = activePath(m, conv.root);
  assert.equal(compactableCount(path), 1, 'only the reply after the last summary');
  assert.equal(compactableCount(path.slice(0, 2)), 1);
  assert.equal(compactableCount([{ id: 'u', role: 'user', content: 'x' }, { id: 'a', role: 'assistant', segments: [{ error: { message: 'e' } }] }]), 0);
  const req = compactionMessages(path.slice(0, 2), { system: 'S', focus: '  the numbers ' });
  assert.deepEqual(req.map((x) => x.role), ['system', 'user', 'assistant', 'user', 'assistant']);
  assert.equal(req.at(-1).content, SUMMARY_PREFILL);
  assert.match(req.at(-2).content, /Pay particular attention to: the numbers$/);
  assert.doesNotMatch(compactionInstruction(), /Pay particular attention/);
  for (const h of ['## Goal', '## Decisions and constraints', '## Facts and results', '## Code and files', '## Tool work', '## Open questions and next steps']) {
    assert.ok(compactionInstruction().includes(h), h);
  }
});

test('insertAbove (compact before a turn) and spliceOut (undo) keep every message', () => {
  const { conv, messages } = newConversation(0);
  let m = addChild(messages, conv.root, { id: 'u1', role: 'user', content: 'q1' });
  m = addChild(m, 'u1', ans('a1', 'r1'));
  m = addChild(m, 'a1', { id: 'u2', role: 'user', content: 'q2' });
  const before = activePath(m, conv.root).map((n) => n.id);
  const withK = insertAbove(m, 'u2', comp('k', summary(), 2));
  assert.deepEqual(activePath(withK, conv.root).map((n) => n.id), ['u1', 'a1', 'k', 'u2']);
  assert.equal(withK.u2.parent, 'k');
  assert.deepEqual(withK.a1.children, ['k']);
  const undone = spliceOut(withK, 'k');
  assert.deepEqual(activePath(undone, conv.root).map((n) => n.id), before);
  assert.equal(undone.k, undefined);
  assert.equal(undone.u2.parent, 'a1');
  assert.deepEqual(undone.a1.children, ['u2']);
  assert.equal(undone.a1.active, 'u2');
  assert.throws(() => insertAbove(m, conv.root, comp('x')), /cannot insert above/);
  assert.equal(spliceOut(m, conv.root), m);
});

test('schema migration: old context-limit errors offer "Compact and retry"; nothing else changes', () => {
  const oldErr = { error: { code: 400, message: 'This conversation (9000 tokens) is longer than the context (8192)' } };
  const other = { error: { code: 500, message: 'is longer than the context' } };
  const tree = { a: { role: 'assistant', segments: [oldErr, { content: 'ok' }] }, b: { role: 'assistant', segments: [other] }, u: { role: 'user', content: 'x' } };
  const out = migrateTree(tree, 1);
  assert.deepEqual(out.a.segments[0].error, { ...oldErr.error, overflow: true, canCompact: true });
  assert.equal(out.a.segments[1], tree.a.segments[1]);
  assert.equal(out.b, tree.b);
  assert.equal(out.u, tree.u);
  assert.equal(migrateTree(tree, SCHEMA), tree, 'already current');
  const rec = migrateRecord({ id: 't', messages: tree });
  assert.equal(rec.schema, SCHEMA);
  assert.equal(rec.messages.a.segments[0].error.overflow, true);
  const cur = { id: 't', schema: SCHEMA, messages: tree };
  assert.equal(migrateRecord(cur), cur);
  assert.equal(migrateRecord(null), null);
});
