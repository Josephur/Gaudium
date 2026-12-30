// Where a model cannot switch thinking off, the settings and the message box both show the control disabled with the reason,
// also beside the draft tokens control (#1301).
import test from 'node:test';
import assert from 'node:assert/strict';
import { draw, all, off } from './render.mjs';
import { thinkingFixed } from '../js/lib/model.js';
import { draftPlan } from '../js/lib/drafts.js';
import { DEFAULTS } from '../js/lib/settings.js';

const props = (can) => ({ chat_template_caps: { supports_thinking_off: can } });
const settings = { ...DEFAULTS, thinking: 'on' };
const range = { min: 1, max: 3, default: 'auto', drafter: 'mtp', widths: [1, 2, 3], sampled: true };
const drafts = { ...draftPlan(range, undefined, true), range };
const none = () => {};

test('Settings, Reasoning: thinking is locked with the reason, and open for every other model', async () => {
  const { SettingsDialog } = await import('../js/ui/dialogs.js');
  const reasoning = async (can) => {
    const root = await draw(SettingsDialog, { settings, set: none, onClose: none, props: props(can), methods: [], efforts: [], mcp: { servers: [] }, tab0: 'reasoning', drafts, onDrafts: none });
    const [group] = all(root, (e) => e.attrs['aria-label'] === 'Thinking');
    return { buttons: all(group, (e) => e.localName === 'button'), says: group.parentNode.textContent };
  };
  const locked = await reasoning(false);
  assert.deepEqual(locked.buttons.map(off), [true, true]);
  assert.ok(locked.says.includes(thinkingFixed(props(false))) && !locked.says.includes('enable_thinking'), locked.says);
  const open = await reasoning(true);
  assert.deepEqual(open.buttons.map(off), [false, false]);
  assert.match(open.says, /enable_thinking: false/);
});

test('Message box: the thinking chip is locked with the same reason', async () => {
  const { Composer } = await import('../js/ui/composer.js');
  const chip = async (can) => {
    const why = thinkingFixed(props(can));
    const root = await draw(Composer, { settings, thinkingWhy: why, setSetting: none, onSend: none, onStop: none, methods: [], efforts: [], limits: {}, notify: none, draftKey: 'c', drafts, onDrafts: none });
    assert.equal(all(root, (e) => e.localName === 'select' && /drafts: /.test(e.textContent)).length, 1, 'the draft tokens are there too');
    return all(root, (e) => e.localName === 'button' && /thinking/i.test((e.attrs.title || e.title || '') + e.textContent))[0];
  };
  const locked = await chip(false);
  assert.ok(off(locked)); assert.equal(locked.title || locked.attrs.title, thinkingFixed(props(false)));
  assert.ok(!off(await chip(true)));
});
