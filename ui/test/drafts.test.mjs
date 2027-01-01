import test from 'node:test';
import assert from 'node:assert/strict';
import { buildBody } from '../js/lib/api.js';
import { draftRange, parseDraft, draftLabel, savedDraft, withDraft, draftPlan, draftChoices, draftHelp } from '../js/lib/drafts.js';

const ds = { min: 1, max: 15, default: 'auto', drafter: 'dspine', widths: [7, 15], sampled: true };

test('the range comes from the live engine, else from the hello, and nothing is guessed without one', () => {
  assert.equal(draftRange({ info: { draft_tokens: ds } }, { draft_tokens: { max: 3 } }).max, 15);
  assert.equal(draftRange(null, { draft_tokens: { max: 3 } }).max, 3);
  for (const [e, h] of [[null, null], [{ info: {} }, {}], [null, { draft_tokens: {} }]]) assert.equal(draftRange(e, h), null);
  assert.equal(draftPlan(null, '3', false).sent, null);
});

test('a choice reads as the server reads it', () => {
  assert.deepEqual(parseDraft('3'), { kind: 'exact', n: 3 });
  assert.deepEqual(parseDraft('max:7'), { kind: 'most', n: 7 });
  for (const bad of ['', '0', '03', 'max:0', '-1', '3.5', 'many', null]) assert.equal(parseDraft(bad), null, String(bad));
  assert.equal(draftLabel('max:7'), 'at most 7');
  assert.equal(draftLabel('off'), 'off');
});

test('a choice is kept for each model, and Off picked as a method before still counts', () => {
  const s = { method: 'default', draftTokens: withDraft({}, 'a', '3') };
  assert.equal(savedDraft(s, 'a'), '3');
  assert.equal(savedDraft(s, 'b'), '');
  assert.deepEqual(withDraft(s, 'a', ''), {});
  assert.equal(savedDraft({ method: '0' }, 'a'), 'off');
  assert.equal(savedDraft({ method: '0', draftTokens: { a: '3' } }, 'a'), '3');
});

test('only a choice that differs from the default is sent, and one the drafter cannot do is never sent', () => {
  assert.deepEqual(draftPlan(ds, '', false), { value: '', sent: null, used: 'auto', why: '' });
  assert.equal(draftPlan(ds, 'auto', false).sent, null);
  assert.equal(draftPlan(ds, 'off', false).sent, 'off');
  assert.equal(draftPlan(ds, '3', false).sent, '3');
  assert.equal(draftPlan({ ...ds, default: '3' }, 'auto', false).sent, 'auto');
  assert.equal(draftPlan({ ...ds, default: '3' }, '3', false).sent, null);
  const wide = draftPlan({ ...ds, max: 3 }, '10', false);
  assert.equal(wide.sent, null);
  assert.match(wide.why, /10 .*1 to 3/);
  const greedyOnly = { ...ds, sampled: false };
  assert.match(draftPlan(greedyOnly, '3', false).why, /temperature 0/);
  assert.equal(draftPlan(greedyOnly, '3', true).sent, '3');
  assert.equal(draftPlan({ max: 0, reason: 'no drafter' }, '3', true).why, 'no drafter');
});

test('the control lists every number of the range once', () => {
  const c = draftChoices(ds);
  assert.deepEqual(c.plain.map((o) => o.value), ['', 'off']);
  assert.deepEqual(c.exact.map((o) => o.value), Array.from({ length: 15 }, (_, i) => String(i + 1)));
  assert.equal(c.most.length, 14);
  const three = draftChoices({ max: 3, default: '3' });
  assert.deepEqual(three.plain.map((o) => o.label), ['3 (default)', 'auto', 'off']);
  assert.deepEqual(three.exact.map((o) => o.value), ['1', '2']);
  assert.deepEqual(draftChoices({ max: 1, default: 'auto' }).most, []);
  assert.match(draftHelp(ds, 'DSpine'), /DSpine takes 1 to 15.*7 and 15/);
  assert.equal(draftHelp({ max: 0, reason: 'no drafter' }), 'no drafter');
  assert.match(draftHelp({ ...ds, drafter: 'mtp', widths: [3], lookup: 15 }, 'MTP'), /1 to 15\. MTP itself guesses at most 3; a larger/);
});

test('the request carries the number only when one was chosen', () => {
  assert.equal('gaudium_draft_tokens' in buildBody([], {}), false);
  assert.equal(buildBody([], { draftSent: 'max:3' }).gaudium_draft_tokens, 'max:3');
});
