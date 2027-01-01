// The settings of a reply, as the panel shows them (Settings, Replies): one entry per setting with its group, plain words and the
// range the server takes. Values are kept per model (settings.byModel), because defaults, ranges and tastes differ between models.
import { DEFAULTS } from './settings.js';
import { MAX_ANSWERS } from './answers.js';

export const GROUPS = [
  { id: 'sampling', name: 'Sampling', help: 'How the next token is picked. An empty field uses the model\'s own default.' },
  { id: 'output', name: 'Output', help: 'What the reply looks like and where it ends.' },
  { id: 'thinking', name: 'Thinking' },
  { id: 'speed', name: 'Speed', help: 'How fast a reply comes.' },
  { id: 'tools', name: 'Tools' },
  { id: 'rare', name: 'Rarely needed', folded: true },
];

const ON_OFF = [['on', 'On'], ['off', 'Off']];
// `choices`: a row of buttons. `kind`: a text field (lines, a schema, token biases), else a number. `only`: shown when it applies.
// `param`: where /props names the model's own default. `here`: the message box has a control for it too.
export const OPTIONS = [
  { key: 'temperature', group: 'sampling', label: 'Temperature', help: 'Higher is more varied. 0 always takes the most likely token.', min: 0, step: 0.05, param: 'temperature' },
  { key: 'top_p', group: 'sampling', label: 'Top-p', help: 'Only the likeliest tokens that together reach this share. 1 is off.', min: 0, max: 1, step: 0.01, param: 'top_p' },
  { key: 'top_k', group: 'sampling', label: 'Top-k', help: 'Only this many of the likeliest tokens. 0 is off.', min: 0, step: 1, whole: true, param: 'top_k' },
  { key: 'min_p', group: 'sampling', label: 'Min-p', help: 'Drops tokens below this share of the likeliest one. 0 is off.', min: 0, max: 1, step: 0.005, param: 'min_p' },
  { key: 'seed', group: 'sampling', label: 'Seed', help: 'The same seed gives the same reply. Empty draws a new one each time.', min: 0, step: 1, whole: true, empty: 'random' },
  { key: 'presence_penalty', group: 'sampling', label: 'Presence penalty', help: 'Above 0 makes a token less likely once it has appeared. 0 is off.', min: -2, max: 2, step: 0.1, empty: 'default: 0' },
  { key: 'frequency_penalty', group: 'sampling', label: 'Frequency penalty', help: 'The same, but stronger each time the token appears. 0 is off.', min: -2, max: 2, step: 0.1, empty: 'default: 0' },
  { key: 'repetition_penalty', group: 'sampling', label: 'Repetition penalty', help: 'Above 1 makes every token already used less likely. 1 is off.', min: 0.01, max: 100, step: 0.05, empty: 'default: 1' },
  { key: 'format', group: 'output', label: 'Format', choices: [['text', 'Text'], ['json', 'JSON'], ['schema', 'JSON by a schema']], help: 'JSON is held to while the reply is written, so it always parses.' },
  { key: 'schema', group: 'output', label: 'JSON schema', kind: 'json', help: 'The reply follows this schema.', placeholder: '{"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}', only: (s) => s.format === 'schema' },
  { key: 'stop', group: 'output', label: 'Stop texts', kind: 'lines', help: 'One per line. The reply ends before the first of them. \\n stands for a new line.' },
  { key: 'max_tokens', group: 'output', label: 'Longest reply', help: 'In tokens. Empty goes on until the context is full.', min: 1, step: 1, whole: true, empty: 'no limit' },
  { key: 'answers', group: 'output', label: 'Answers', help: 'How many answers one message gets. Each is a branch: the arrows under an answer switch between them.', min: 1, max: MAX_ANSWERS, step: 1, whole: true, empty: 'default: 1' },
  { key: 'thinking', group: 'thinking', label: 'Thinking', here: true },
  { key: 'effort', group: 'thinking', label: 'Effort', here: true },
  { key: 'thinking_budget', group: 'thinking', label: 'Longest thinking', help: 'In tokens. Then the model has to answer.', min: 1, step: 1, whole: true, empty: 'no limit' },
  { key: 'draftTokens', group: 'speed', label: 'Draft tokens', here: true },
  { key: 'method', group: 'speed', label: 'Drafting method', here: true },
  { key: 'promptCache', group: 'speed', label: 'Reuse what was read', choices: ON_OFF, help: 'The next message of a chat starts faster, because the earlier ones are not read again. Off reads all of it anew.' },
  { key: 'toolChoice', group: 'tools', label: 'Tool use', choices: [['auto', 'Model decides'], ['required', 'At least one'], ['none', 'None']], help: 'Whether the model calls the tools of this chat.' },
  { key: 'parallelTools', group: 'tools', label: 'Several calls at once', choices: ON_OFF, help: 'Off allows one tool call per step.' },
  { key: 'loopGuard', group: 'rare', label: 'Loop guard', choices: [['default', 'Server default'], ['off', 'Off'], ['own', 'Own limits']], help: 'Ends a reply that repeats the same passage over and over.' },
  { key: 'loopRepeats', group: 'rare', label: 'Loop guard: repeats', help: 'Ends the reply after this many repeats.', min: 1, max: 1024, step: 1, whole: true, only: (s) => s.loopGuard === 'own' },
  { key: 'loopTokens', group: 'rare', label: 'Loop guard: tokens', help: 'And at least this many repeated tokens.', min: 1, max: 1048576, step: 1, whole: true, only: (s) => s.loopGuard === 'own' },
  { key: 'bias', group: 'rare', label: 'Token bias', kind: 'bias', help: 'One per line: a token number and a value from -100 (never) to 100 (always).', placeholder: '1234 -100' },
  { key: 'coupled', group: 'rare', label: 'Drafts share the random numbers', choices: ON_OFF, help: 'With a temperature above 0, more drafts are right when they use the random numbers of the reply. Changes the speed only.' },
  { key: 'draftTrunc', group: 'rare', label: 'Drafts follow top-k and top-p', choices: ON_OFF, help: 'Drafts keep to the tokens the reply may use. Changes the speed only.' },
  { key: 'xrayTop', group: 'rare', label: 'X-Ray: likeliest tokens', help: 'How many of the likeliest tokens X-Ray shows at each place.', min: 1, max: 20, step: 1, whole: true, empty: 'default: 5', only: (s) => !!s.xray },
  { key: 'ignoreEos', group: 'rare', label: 'Write past the end', choices: ON_OFF, help: 'Goes on after the model has finished, up to the longest reply. For speed tests.' },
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

// The settings of `model` that differ from the defaults, in the order of the panel. `idle` are the ones the panel does not show now
// (a schema while the format is Text): they do nothing, but they come back with their control, so the reset clears them too.
function differing(settings, model, idle) {
  const s = settingsFor(settings, model);
  return OPTIONS.filter((o) => (!o.only || o.only(s)) !== idle && (o.key === 'draftTokens' ? (s.draftTokens || {})[model] != null : s[o.key] !== DEFAULTS[o.key]));
}
export const changedOptions = (settings, model) => differing(settings, model, false);
export const idleOptions = (settings, model) => differing(settings, model, true);
// All of them back to the defaults, for `model` alone: a value kept for every model stays for the others.
export function resetOptions(settings, model) {
  const own = {};
  for (const k of KEPT) if (settings[k] !== DEFAULTS[k]) own[k] = DEFAULTS[k];
  const draftTokens = { ...(settings.draftTokens || {}) }; delete draftTokens[model];
  return { ...keep(settings, model, own), draftTokens };
}

const num = (v) => (v === '' || v == null || !Number.isFinite(Number(v)) ? null : Number(v));
// Why a setting does not count for a request now ('' = it does). It keeps its value and is not sent. `tools`: how many are offered.
export function blocked(key, s, { tools = 0 } = {}) {
  if (key === 'answers' && s.answersMax === 1) return 'This server gives one answer to a message (--max-choices 1).';
  if (key === 'thinking_budget') {
    if (s.thinking === 'off') return 'Thinking is off.';
    if (s.format !== 'text') return 'Not together with JSON output.';
  }
  if (key === 'answers' && num(s.thinking_budget) != null && !blocked('thinking_budget', s)) return 'Not together with “Longest thinking”: the server can end the thinking of one answer only. Clear that field first.';
  if (key === 'ignoreEos') {
    if (s.format !== 'text') return 'Not together with JSON output.';
    if (tools) return 'Not while tools are offered to the model.';
  }
  if ((key === 'toolChoice' || key === 'parallelTools') && !tools) return 'No tools are offered to the model.';
  return '';
}

// The token biases as typed, one "number value" per line: { bias, wrong }.
export function readBias(text) {
  const bias = {};
  for (const [i, line] of String(text || '').split('\n').entries()) {
    if (!line.trim()) continue;
    const m = /^\s*(\d+)[\s:,]+(-?\d+(?:\.\d+)?)\s*$/.exec(line);
    if (!m) return { bias: null, wrong: `Line ${i + 1} is not a token number and a value. No bias is sent.` };
    if (Math.abs(Number(m[2])) > 100) return { bias: null, wrong: `Line ${i + 1}: the value goes from -100 to 100. No bias is sent.` };
    bias[m[1]] = Number(m[2]);
  }
  return { bias, wrong: '' };
}
export function readSchema(text) {
  if (!String(text || '').trim()) return { schema: null, wrong: 'Empty: any JSON is allowed.' };
  try {
    const schema = JSON.parse(text);
    return schema && typeof schema === 'object' && !Array.isArray(schema) ? { schema, wrong: '' } : { schema: null, wrong: 'A schema is a JSON object.' };
  } catch { return { schema: null, wrong: 'Not valid JSON yet. Until it is, any JSON is allowed.' }; }
}
export const readStops = (text) => String(text || '').split('\n').filter((l) => l !== '').map((l) => l.replace(/\\(n|t|\\)/g, (_, c) => ({ n: '\n', t: '\t', '\\': '\\' }[c])));
// What is wrong with a value of any kind ('' = nothing).
export function wrongValue(o, value) {
  if (o.kind === 'bias') return readBias(value).wrong;
  if (o.kind === 'json') return readSchema(value).wrong;
  return o.kind || o.choices ? '' : wrongNumber(o, value);
}

// What comes with several answers, said before they are asked for. `greedy`: the request takes the likeliest tokens.
export function answersNote(s, { tools = 0, greedy = false } = {}) {
  if (!(num(s.answers) > 1) || blocked('answers', s)) return '';
  return [greedy ? 'At temperature 0 all answers are the same.' : '', tools ? 'A tool that an answer asks for runs only after you continue with that answer.' : '',
    s.ghost ? 'Ghost drafts are not shown.' : '', s.insight ? 'The live model insights follow the first answer.' : ''].filter(Boolean).join(' ');
}

// The request fields of these settings; nothing for a value at its default. `after`: the role of the last message.
// `answers`: the first request of a reply, the only one that may ask for several.
// `plain`: a request of the page's own (a summary), which the wishes for the reply's text must not shape.
export function replyFields(s, { tools = 0, after = '', plain = false, answers = false } = {}) {
  const b = {};
  if (s.promptCache === 'off') b.cache_prompt = false;
  if (s.coupled === 'off') b.coupled = false;
  if (s.draftTrunc === 'off') b.draft_trunc = false;
  if (plain) return b;
  for (const k of ['presence_penalty', 'frequency_penalty', 'repetition_penalty']) { const v = num(s[k]); if (v != null) b[k] = v; }
  if (s.format === 'json') b.response_format = { type: 'json_object' };
  if (s.format === 'schema') { const { schema } = readSchema(s.schema); b.response_format = schema ? { type: 'json_schema', json_schema: { name: 'reply', strict: true, schema } } : { type: 'json_object' }; }
  const stop = readStops(s.stop); if (stop.length) b.stop = stop;
  const { bias } = readBias(s.bias); if (bias && Object.keys(bias).length) b.logit_bias = bias;
  const n = num(s.answers); if (answers && n != null && n !== 1 && !blocked('answers', s)) b.n = n;
  const budget = num(s.thinking_budget); if (budget != null && !blocked('thinking_budget', s)) b.thinking_budget_tokens = budget;
  if (s.loopGuard === 'off') b.gaudium_loop_guard = false;
  if (s.loopGuard === 'own') {
    const own = {}; for (const [k, v] of [['repeats', num(s.loopRepeats)], ['tokens', num(s.loopTokens)]]) if (v != null) own[k] = v;
    b.gaudium_loop_guard = Object.keys(own).length ? own : true;
  }
  if (tools) {
    // "at least one" is for the message itself: after a tool's answer the model may write its own
    if (s.toolChoice === 'none' || s.toolChoice === 'required' && after !== 'tool') b.tool_choice = s.toolChoice;
    if (s.parallelTools === 'off') b.parallel_tool_calls = false;
  }
  if (s.ignoreEos === 'on' && !blocked('ignoreEos', s, { tools })) b.ignore_eos = true;
  return b;
}

// The likeliest tokens asked for with X-Ray: the number typed, or 5.
export function xrayTop(s) {
  const o = OPTIONS.find((x) => x.key === 'xrayTop');
  return s.xrayTop === '' || s.xrayTop == null || wrongNumber(o, s.xrayTop) ? 5 : Number(s.xrayTop);
}

// What is wrong with a typed number, naming the range ('' = nothing). The server refuses the same values.
export function wrongNumber(o, value) {
  if (value === '' || value == null) return '';
  const n = Number(value), whole = o.whole ? 'a whole number' : 'a number';
  const range = o.max != null ? `${whole} from ${o.min} to ${o.max}` : `${whole} of at least ${o.min}`;
  const ok = Number.isFinite(n) && n >= o.min && (o.max == null || n <= o.max) && (!o.whole || Number.isInteger(n));
  return ok ? '' : `${o.label} takes ${range}.`;
}
