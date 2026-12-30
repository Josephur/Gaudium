// Unit tests of the settings of a reply (no DOM): node --test ui/test/
import test from 'node:test';
import assert from 'node:assert/strict';
import { OPTIONS, GROUPS, settingsFor, withOption, changedOptions, resetOptions, wrongNumber, perModel } from '../js/lib/options.js';
import { DEFAULTS } from '../js/lib/settings.js';

const names = (s, m) => changedOptions(s, m).map((o) => o.key);
const by = (key) => OPTIONS.find((o) => o.key === key);

test('every setting has a group, a name and a default', () => {
  for (const o of OPTIONS) {
    assert.ok(GROUPS.some((g) => g.id === o.group), o.key);
    assert.ok(o.label, o.key);
    assert.ok(o.key in DEFAULTS, o.key);
  }
});

test('a value belongs to the model it was set for', () => {
  const s = withOption(DEFAULTS, 'a', 'temperature', '0.7');
  assert.equal(settingsFor(s, 'a').temperature, '0.7');
  assert.equal(settingsFor(s, 'b').temperature, '');
  assert.deepEqual([names(s, 'a'), names(s, 'b')], [['temperature'], []]);
  // back to the default by hand: nothing is left of it
  assert.deepEqual(withOption(s, 'a', 'temperature', '').byModel, {});
});

test('a value from before values were kept per model still counts, and one model can leave it', () => {
  const old = { ...DEFAULTS, top_k: '40', thinking: 'off' };
  assert.deepEqual(names(old, 'a'), ['top_k', 'thinking']);
  const s = withOption(old, 'a', 'top_k', '');
  assert.equal(settingsFor(s, 'a').top_k, '');
  assert.equal(settingsFor(s, 'b').top_k, '40');
  const reset = resetOptions(old, 'a');
  assert.deepEqual([names(reset, 'a'), names(reset, 'b')], [[], ['top_k', 'thinking']]);
});

test('the reset takes back the draft tokens too and leaves other models and the page settings alone', () => {
  let s = { ...DEFAULTS, theme: 'dark', draftTokens: { a: '3', b: 'off' } };
  s = withOption(withOption(s, 'a', 'seed', '7'), 'b', 'seed', '9');
  assert.deepEqual(names(s, 'a'), ['seed', 'draftTokens']);
  const r = resetOptions(s, 'a');
  assert.deepEqual([names(r, 'a'), names(r, 'b')], [[], ['seed', 'draftTokens']]);
  assert.equal(r.theme, 'dark');
  assert.ok(!perModel('theme') && perModel('seed'));
});

test('a number out of range is named with the range', () => {
  for (const [key, value] of [['top_p', '1'], ['top_p', ''], ['temperature', '0'], ['temperature', '1e-7'], ['top_k', '0'], ['max_tokens', '1']]) assert.equal(wrongNumber(by(key), value), '', `${key} ${value}`);
  assert.equal(wrongNumber(by('top_p'), '1.5'), 'Top-p takes a number from 0 to 1.');
  assert.equal(wrongNumber(by('top_k'), '2.5'), 'Top-k takes a whole number of at least 0.');
  assert.equal(wrongNumber(by('max_tokens'), '0'), 'Longest reply takes a whole number of at least 1.');
  assert.equal(wrongNumber(by('temperature'), 'x'), 'Temperature takes a number of at least 0.');
});
