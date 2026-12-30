import { test } from 'node:test';
import assert from 'node:assert/strict';
import { ownPage, isOld, keepForReload, takeKept, lossText } from '../js/lib/oldpage.js';

const store = () => { const m = new Map(); return { getItem: (k) => (m.has(k) ? m.get(k) : null), setItem: (k, v) => m.set(k, String(v)), removeItem: (k) => m.delete(k) }; };
const doc = (content) => ({ querySelector: () => (content == null ? null : { getAttribute: () => content }) });

test('a page is old only when both identities are known and differ', () => {
  assert.equal(ownPage(doc('abc')), 'abc');
  assert.equal(ownPage(doc('')), null);
  assert.equal(ownPage(doc(null)), null);
  assert.equal(isOld('abc', { ui: { page: 'abd' } }), true);
  assert.equal(isOld('abc', { ui: { page: 'abc' } }), false);
  for (const hello of [null, {}, { ui: {} }, { ui: { page: null } }]) assert.equal(isOld('abc', hello), false);
  assert.equal(isOld(null, { ui: { page: 'abc' } }), false);
});

test('a listed chat is opened again with its text, once', () => {
  const s = store();
  assert.equal(keepForReload({ conv: { id: 'c1' }, messages: {}, saved: true }, 'half a thought', s), true);
  assert.equal(s.getItem('gaudium-ui.draft.c1'), 'half a thought');
  assert.deepEqual(takeKept(s), { open: 'c1' });
  assert.equal(takeKept(s), null);
});

test('a chat without a message is kept whole, so its text finds it again', () => {
  const s = store(), conv = { id: 'n1', steer: { enabled: true } }, messages = { root: { id: 'root' } };
  assert.equal(keepForReload({ conv, messages, saved: false }, 'text', s), true);
  assert.deepEqual(takeKept(s), { open: null, fresh: { conv, messages } });
});

test('a store that refuses or holds nonsense loses no page start', () => {
  const full = { getItem: () => null, setItem: () => { throw new Error('full'); }, removeItem() {} };
  assert.equal(keepForReload({ conv: { id: 'c' }, messages: {}, saved: true }, 'x', full), false);
  const s = store();
  for (const bad of ['{', '[]', '{"fresh":{}}', '1']) { s.setItem('gaudium-ui.reload', bad); assert.equal(takeKept(s), null); }
});

test('what a reload loses is named, and nothing else is asked', () => {
  const none = { textKept: true, text: 'hello', files: 0, editing: false };
  assert.equal(lossText(none), null);
  assert.equal(lossText({ ...none, text: ' ', textKept: false }), null);
  assert.equal(lossText({ ...none, files: 2 }), 'The reload does not keep the 2 attached files. The text in the message box stays.');
  assert.match(lossText({ ...none, textKept: false, files: 1, editing: true }), /message box .*, the attached file and the message you are editing\.$/);
});
