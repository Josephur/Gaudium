// The settings of a reply, as the panel shows them (Settings, Replies): one entry per setting with its group, plain words and the
// range the server takes. Values are kept per model (settings.byModel), because defaults, ranges and tastes differ between models.
import { DEFAULTS } from './settings.js';

export const GROUPS = [
  { id: 'sampling', name: 'Sampling', help: 'How the next token is picked. An empty field uses the model\'s own default.' },
  { id: 'length', name: 'Length' },
  { id: 'thinking', name: 'Thinking' },
  { id: 'speed', name: 'Speed', help: 'How fast a reply comes.' },
];

// `param`: where /props names the model's own default. `here`: the message box has a control for it too.
export const OPTIONS = [
  { key: 'temperature', group: 'sampling', label: 'Temperature', help: 'Higher is more varied. 0 always takes the most likely token.', min: 0, step: 0.05, param: 'temperature' },
  { key: 'top_p', group: 'sampling', label: 'Top-p', help: 'Only the likeliest tokens that together reach this share. 1 is off.', min: 0, max: 1, step: 0.01, param: 'top_p' },
  { key: 'top_k', group: 'sampling', label: 'Top-k', help: 'Only this many of the likeliest tokens. 0 is off.', min: 0, step: 1, whole: true, param: 'top_k' },
  { key: 'min_p', group: 'sampling', label: 'Min-p', help: 'Drops tokens below this share of the likeliest one. 0 is off.', min: 0, max: 1, step: 0.005, param: 'min_p' },
  { key: 'seed', group: 'sampling', label: 'Seed', help: 'The same seed gives the same reply. Empty draws a new one each time.', min: 0, step: 1, whole: true, empty: 'random' },
  { key: 'max_tokens', group: 'length', label: 'Longest reply', help: 'In tokens. Empty goes on until the context is full.', min: 1, step: 1, whole: true, empty: 'no limit' },
  { key: 'thinking', group: 'thinking', label: 'Thinking', here: true },
  { key: 'effort', group: 'thinking', label: 'Effort', here: true },
  { key: 'draftTokens', group: 'speed', label: 'Draft tokens', here: true },
  { key: 'method', group: 'speed', label: 'Drafting method', here: true },
];
const KEPT = OPTIONS.map((o) => o.key).filter((k) => k !== 'draftTokens');   // (the draft tokens have their own map, lib/drafts.js)

export const perModel = (key) => KEPT.includes(key);

// The settings as `model` has them: its own values over the ones kept for every model before values were kept per model.
export function settingsFor(settings, model) {
  const own = settings.byModel && settings.byModel[model];
  return own ? { ...settings, ...own } : settings;
}
export function withOption(settings, model, key, value) {
  const own = { ...((settings.byModel || {})[model] || {}) };
  if (value === settings[key]) delete own[key]; else own[key] = value;
  return keep(settings, model, own);
}
function keep(settings, model, own) {
  const byModel = { ...(settings.byModel || {}) };
  if (Object.keys(own).length) byModel[model] = own; else delete byModel[model];
  return { ...settings, byModel };
}

// The settings of `model` that differ from the defaults, in the order of the panel.
export function changedOptions(settings, model) {
  const s = settingsFor(settings, model);
  return OPTIONS.filter((o) => (o.key === 'draftTokens' ? (s.draftTokens || {})[model] != null : s[o.key] !== DEFAULTS[o.key]));
}
// All of them back to the defaults, for `model` alone: a value kept for every model stays for the others.
export function resetOptions(settings, model) {
  const own = {};
  for (const k of KEPT) if (settings[k] !== DEFAULTS[k]) own[k] = DEFAULTS[k];
  const draftTokens = { ...(settings.draftTokens || {}) }; delete draftTokens[model];
  return { ...keep(settings, model, own), draftTokens };
}

// What is wrong with a typed number, naming the range ('' = nothing). The server refuses the same values.
export function wrongNumber(o, value) {
  if (value === '' || value == null) return '';
  const n = Number(value), whole = o.whole ? 'a whole number' : 'a number';
  const range = o.max != null ? `${whole} from ${o.min} to ${o.max}` : `${whole} of at least ${o.min}`;
  const ok = Number.isFinite(n) && n >= o.min && (o.max == null || n <= o.max) && (!o.whole || Number.isInteger(n));
  return ok ? '' : `${o.label} takes ${range}.`;
}
