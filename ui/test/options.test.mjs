// Unit tests of the settings of a reply (no DOM): node --test ui/test/
import test from 'node:test';
import assert from 'node:assert/strict';
import { OPTIONS, GROUPS, settingsFor, withOption, changedOptions, idleOptions, resetOptions, wrongNumber, perModel, replyFields, blocked, readBias } from '../js/lib/options.js';
import { draw, all, off } from './render.mjs';
import { DEFAULTS } from '../js/lib/settings.js';
import { buildBody } from '../js/lib/api.js';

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

test('a saved value whose control is hidden is not counted as in use, and the reset clears it (#1341)', async () => {
  const { ReplyOptions } = await import('../js/ui/options.js');
  let s = { ...DEFAULTS };
  for (const [k, v] of [['format', 'schema'], ['schema', '{"type":"integer"}'], ['format', 'text']]) s = withOption(s, 'a', k, v);
  const head = async (now) => {
    const root = await draw(ReplyOptions, { settings: settingsFor(now, 'a'), set() {}, props: null, model: 'a', changed: changedOptions(now, 'a'), idle: idleOptions(now, 'a'),
      onReset() {}, methods: [], efforts: [], drafts: { range: null, value: '' }, onDrafts() {} });
    const [button] = all(root, (e) => (e.id || e.attrs.id) === 's-reset');
    return { off: off(button), says: button.parentNode.textContent };
  };
  assert.deepEqual([names(s, 'a'), idleOptions(s, 'a').map((o) => o.key)], [[], ['schema']]);
  assert.equal(replyFields(settingsFor(s, 'a')).response_format, undefined);
  const before = await head(s);
  assert.equal(before.off, false);
  assert.match(before.says, /not in use now: JSON schema/);
  s = resetOptions(s, 'a');
  assert.equal(settingsFor(s, 'a').schema, DEFAULTS.schema);
  assert.equal((await head(s)).off, true);
});

test('a number out of range is named with the range', () => {
  for (const [key, value] of [['top_p', '1'], ['top_p', ''], ['temperature', '0'], ['temperature', '1e-7'], ['top_k', '0'], ['max_tokens', '1']]) assert.equal(wrongNumber(by(key), value), '', `${key} ${value}`);
  assert.equal(wrongNumber(by('top_p'), '1.5'), 'Top-p takes a number from 0 to 1.');
  assert.equal(wrongNumber(by('top_k'), '2.5'), 'Top-k takes a whole number of at least 0.');
  assert.equal(wrongNumber(by('max_tokens'), '0'), 'Longest reply takes a whole number of at least 1.');
  assert.equal(wrongNumber(by('temperature'), 'x'), 'Temperature takes a number of at least 0.');
});

const fields = (own, ctx) => replyFields({ ...DEFAULTS, ...own }, ctx);

test('nothing is sent for a setting at its default', () => {
  assert.deepEqual(fields({}, { tools: 2 }), {});
  assert.equal(buildBody([], DEFAULTS).cache_prompt, true);
});

test('each setting becomes its request field', () => {
  assert.deepEqual(fields({ presence_penalty: '0.5', frequency_penalty: '-1', repetition_penalty: '1.1' }), { presence_penalty: 0.5, frequency_penalty: -1, repetition_penalty: 1.1 });
  assert.deepEqual(fields({ stop: 'END\n\n\\n\\nUser:' }).stop, ['END', '\n\nUser:']);
  assert.deepEqual(fields({ bias: '12 -100\n\n7: 2.5' }).logit_bias, { 12: -100, 7: 2.5 });
  assert.deepEqual(fields({ format: 'json' }).response_format, { type: 'json_object' });
  assert.deepEqual(fields({ format: 'schema', schema: '{"type":"object"}' }).response_format.json_schema.schema, { type: 'object' });
  assert.deepEqual(fields({ promptCache: 'off', coupled: 'off', draftTrunc: 'off' }), { cache_prompt: false, coupled: false, draft_trunc: false });
  assert.equal(buildBody([], { ...DEFAULTS, promptCache: 'off' }).cache_prompt, false);
  assert.equal(fields({ loopGuard: 'off' }).gaudium_loop_guard, false);
  assert.equal(fields({ loopGuard: 'own' }).gaudium_loop_guard, true);
  assert.deepEqual(fields({ loopGuard: 'own', loopRepeats: '8' }).gaudium_loop_guard, { repeats: 8 });
});

test('a setting that cannot count now gives its reason and is not sent', () => {
  assert.equal(fields({ thinking_budget: '256' }).thinking_budget_tokens, 256);
  assert.deepEqual(fields({ thinking_budget: '256', thinking: 'off' }), {});
  assert.equal(fields({ thinking_budget: '256', format: 'json' }).thinking_budget_tokens, undefined);
  assert.match(blocked('thinking_budget', { ...DEFAULTS, format: 'json' }), /JSON/);
  assert.equal(fields({ ignoreEos: 'on' }).ignore_eos, true);
  assert.equal(fields({ ignoreEos: 'on' }, { tools: 1 }).ignore_eos, undefined);
  assert.deepEqual(fields({ toolChoice: 'none', parallelTools: 'off' }), {});
});

test('a tool is asked for once, by the message and not by the answers of the tools', () => {
  const required = (after) => fields({ toolChoice: 'required' }, { tools: 1, after }).tool_choice;
  assert.deepEqual([required('user'), required('tool')], ['required', undefined]);
  assert.equal(fields({ toolChoice: 'none' }, { tools: 1, after: 'tool' }).tool_choice, 'none');
});

test('a summary of the chat is not shaped by the wishes for a reply', () => {
  assert.deepEqual(fields({ format: 'json', stop: 'x', presence_penalty: '1', bias: '1 1', promptCache: 'off' }, { plain: true }), { cache_prompt: false });
});

test('a faulty bias names its line, and a hidden setting does not count as changed', () => {
  assert.match(readBias('12 -100\nword 3').wrong, /^Line 2 /);
  assert.match(readBias('12 101').wrong, /-100 to 100/);
  assert.deepEqual(names({ ...DEFAULTS, schema: '{}' }, 'a'), []);
  assert.deepEqual(names({ ...DEFAULTS, schema: '{}', format: 'schema' }, 'a'), ['format', 'schema']);
});
