// A2UI 1.0 (agent-to-user-interface) on the client: finding the model's interface blocks in a reply, checking and applying
// their messages to surfaces, data binding, the basic catalog's functions and checks, and the messages sent back.
// Pure (no DOM): unit-tested in ui/test/a2ui.test.mjs and, against the protocol's own cases and schemas, in
// ui/test/a2ui-spec.test.mjs. Values, functions and addresses are evaluated in lib/a2ui_functions.js; the components that
// draw a surface are in ui/a2ui.js.
//
// The wire format between the model and this page: the model writes `<a2ui-json>` ... `</a2ui-json>` blocks inside its
// ordinary content, each holding a JSON array of A2UI messages; a pressed button goes back as a user turn holding one
// renderer-to-agent message in the same tags. The server adds the instructions that teach the model this when a request
// declares `gaudium_a2ui` (see /gaudium/a2ui).

import { Fault, ID_OK, ARGS, isObj, own, pointerKey, pointerTokens, resolvePath, getAt, setAt, isBinding, isCall, bindingPath, resolve, lastFault, toText, toBool, safeRegex, parseTemplate, safeUrl } from './a2ui_functions.js';

export { pointerTokens, pointerKey, resolvePath, getAt, setAt, isObj, own, isBinding, isCall, bindingPath, resolve, toText, toBool, toNum, safeRegex, regexTest, formatDate, FUNCTION_NAMES, callFunction, parseTemplate, formatString, safeUrl } from './a2ui_functions.js';

export const A2UI_VERSION = '1.0';
export const BASIC_CATALOG = 'https://a2ui.org/specification/v1_0/catalogs/basic/catalog.json';
export const OPEN_TAG = '<a2ui-json>';
export const CLOSE_TAG = '</a2ui-json>';
// What a request declares in `gaudium_a2ui`: the protocol's renderer capabilities of this page.
export const gaudiumA2ui = () => ({ [A2UI_VERSION]: { supportedCatalogIds: [BASIC_CATALOG] } });

// ------------------------------------------------------------------------------------------------- blocks in a reply
// Splits a reply into text and interface blocks: [{t: 'text', text} | {t: 'a2ui', raw, closed}].
// live: the reply is still streaming, so a tail that may be the start of a tag is held back and an open block stays open.
// Backticks or a code fence written around a tag are dropped (a model that "quotes" its block still gets it drawn).
export function splitContent(content, { live = false } = {}) {
  const src = String(content || '');
  if (src.indexOf(OPEN_TAG) < 0) { const t = live ? src.slice(0, src.length - heldTail(src)) : src; return t ? [{ t: 'text', text: t }] : []; }
  const parts = [];
  const pushText = (t, { before = false, after = false } = {}) => {
    if (before) t = t.replace(/(?:^|\n)[ \t]*`{1,3}[a-zA-Z]*[ \t]*\n?[ \t]*$/, (m) => (m.startsWith('\n') ? '\n' : ''));   // ```json or ` right before a tag
    if (after) t = t.replace(/^[ \t]*\n?[ \t]*`{1,3}[ \t]*(?=\n|$)/, '');                                                // ``` or ` right after one
    if (t.trim()) parts.push({ t: 'text', text: t });
  };
  let i = 0, afterBlock = false;
  for (;;) {
    const o = src.indexOf(OPEN_TAG, i);
    if (o < 0) break;
    pushText(src.slice(i, o), { before: true, after: afterBlock });
    const c = src.indexOf(CLOSE_TAG, o + OPEN_TAG.length);
    if (c < 0) { parts.push({ t: 'a2ui', raw: src.slice(o + OPEN_TAG.length), closed: false }); return parts; }
    parts.push({ t: 'a2ui', raw: src.slice(o + OPEN_TAG.length, c), closed: true });
    i = c + CLOSE_TAG.length; afterBlock = true;
  }
  let rest = src.slice(i);
  if (live) rest = rest.slice(0, rest.length - heldTail(rest));
  pushText(rest, { after: afterBlock });
  return parts;
}

// How many characters at the end of `text` may still be the start of the opening tag (they are not shown yet).
export function heldTail(text) {
  const max = Math.min(text.length, OPEN_TAG.length - 1);
  for (let n = max; n > 0; n--) if (OPEN_TAG.startsWith(text.slice(text.length - n))) return n;
  return 0;
}

export const hasA2ui = (content) => String(content || '').indexOf(OPEN_TAG) >= 0;

// A model's most common slip in deeply nested JSON is a closing bracket too few or too many. This balances the brackets
// of `text` (outside strings): a closer that does not match what is open first closes what stands in its way, a closer
// with nothing to close is dropped, what is still open at the end is closed, and a comma before a closer goes. Where an
// object expects a property name and an object or a list opens instead (`{"a":{"b":1},{"d":2}`), closers are missing
// before that comma: the objects are closed back to the list the new element belongs to.
export function balanceJson(text) {
  const t = String(text || '');
  const stack = []; let out = '', inStr = false, wantKey = false;
  const close = { '{': '}', '[': ']' };
  const dropComma = () => { let n = out.length; while (n && /\s/.test(out[n - 1])) n--; if (out[n - 1] === ',') out = out.slice(0, n - 1); };
  for (let i = 0; i < t.length; i++) {
    const c = t[i];
    if (inStr) { out += c; if (c === '\\' && i + 1 < t.length) out += t[++i]; else if (c === '"') inStr = false; continue; }
    if (c === '"') { inStr = true; wantKey = false; out += c; continue; }
    if (c === '{' || c === '[') {
      if (wantKey && stack.includes('[')) {
        dropComma();
        while (stack[stack.length - 1] !== '[') out += close[stack.pop()];
        out += ',';
      }
      stack.push(c); out += c; wantKey = false; continue;
    }
    if (c === '}' || c === ']') {
      const want = c === '}' ? '{' : '[';
      if (!stack.includes(want)) continue;
      dropComma();
      while (stack[stack.length - 1] !== want) out += close[stack.pop()];
      stack.pop(); out += c; wantKey = false; continue;
    }
    if (c === ',') wantKey = stack[stack.length - 1] === '{';
    else if (!/\s/.test(c)) wantKey = false;
    out += c;
  }
  if (inStr) out += '"';
  dropComma();
  while (stack.length) out += close[stack.pop()];
  return out;
}

// The messages of one block: {messages} or {error}; `repaired` when the brackets had to be balanced first. A block is a
// JSON array of messages; one message object and one message per line are read too, and a code fence inside the tags
// is dropped.
export function parseBlock(raw) {
  let t = String(raw || '').trim();
  t = t.replace(/^`{1,3}[a-zA-Z]*\s*/, '').replace(/\s*`{1,3}$/, '').trim();
  if (!t) return { messages: [] };
  const asList = (v) => (Array.isArray(v) ? v : v && typeof v === 'object' ? [v] : null);
  let first = null;
  try {
    const list = asList(JSON.parse(t));
    if (!list) return { error: 'The block is not a JSON array of messages.' };
    return { messages: list };
  } catch (e) { first = e; }
  const lines = t.split('\n').map((l) => l.trim().replace(/,$/, '')).filter(Boolean);
  if (lines.length > 1) {
    try { return { messages: lines.flatMap((l) => asList(JSON.parse(l)) || []) }; } catch { /* not one message per line */ }
  }
  try {
    const list = asList(JSON.parse(balanceJson(t)));
    if (list) return { messages: list, repaired: true };
  } catch { /* reported below */ }
  return { error: `The block is not valid JSON (${String(first.message || first).slice(0, 160)}).` };
}

// A model that has tools at hand sometimes sends its interface as a call of a tool named after the tag instead of
// writing the block. `callIsA2ui` knows such a call by its name; `blockFromCall` finds the messages in its arguments
// (the array itself, one message, or either of them under any argument name, also as a JSON string) and returns them
// as a block for the reply's text, or null when the arguments hold no message. A call named after a message
// (`createSurface`) carries that message's body as its arguments.
const MESSAGE_KEYS = ['createSurface', 'updateComponents', 'updateDataModel', 'deleteSurface'];
const messageKey = (name) => MESSAGE_KEYS.find((k) => k.toLowerCase() === String(name || '').trim().replace(/[-_ ]/g, '').toLowerCase());
// Beside other tools the interface is offered as a tool of its own (a model with tools at hand reaches for one, and loops
// over the others when there is none for this). The call never runs: `adoptCalls` turns it into the block it stands for.
export const RENDER_TOOL = {
  name: 'render_a2ui',
  description: 'Shows an interactive interface (A2UI) to the user. Same as writing an <a2ui-json> block: do one or the other for an interface, never both. '
    + 'Creates the surface `surfaceId` from `components` (the flat component list, one with id "root") and `dataModel`, as the system instructions describe for createSurface. '
    + 'To change a surface that exists, pass its surfaceId again with the components to add or replace and/or the new dataModel. After the call your turn ends and the user sees the interface.',
  inputSchema: { type: 'object', properties: { surfaceId: { type: 'string' }, components: { type: 'array', items: { type: 'object' } }, dataModel: { type: 'object' } }, required: ['surfaceId', 'components'] },
};
export const callIsA2ui = (name) => /^(?:render[-_ ]?)?a2ui(?:[-_ ]?json)?$/i.test(String(name || '').trim()) || !!messageKey(name);
const isMessage = (v) => !!v && typeof v === 'object' && !Array.isArray(v) && MESSAGE_KEYS.some((k) => v[k] && typeof v[k] === 'object');
function messagesIn(v, depth) {
  if (depth > 4 || v == null) return null;
  if (typeof v === 'string') {
    if (!/[[{]/.test(v)) return null;
    const inner = v.replace(new RegExp(`${OPEN_TAG}|${CLOSE_TAG}`, 'g'), '');
    const r = parseBlock(inner);
    return r.messages ? messagesIn(r.messages, depth + 1) : null;
  }
  if (typeof v !== 'object') return null;
  if (isMessage(v)) return [v];
  if (Array.isArray(v)) {
    if (v.some(isMessage)) return v.filter(isMessage);
    for (const x of v) { const m = messagesIn(x, depth + 1); if (m) return m; }
    return null;
  }
  for (const k of Object.keys(v)) { const m = messagesIn(v[k], depth + 1); if (m) return m; }
  return null;
}
export function blockFromCall(args, name, known) {
  let msgs = messagesIn(typeof args === 'string' ? args : args || null, 0);
  if (!msgs) {
    let body = args;
    if (typeof body === 'string') { try { body = JSON.parse(body); } catch { try { body = JSON.parse(balanceJson(body)); } catch { body = null; } } }
    const key = messageKey(name);
    if (body && typeof body === 'object' && !Array.isArray(body) && typeof body.surfaceId === 'string') {
      if (key) msgs = [{ version: '1.0', [key]: body }];
      else {   // the render tool: a new surface, or components and data for one that exists
        const list = (v) => { if (typeof v === 'string') { const r = parseBlock(v); return r.messages || null; } return Array.isArray(v) ? v : null; };
        const obj = (v) => { if (typeof v === 'string') { try { v = JSON.parse(balanceJson(v)); } catch { return undefined; } } return v && typeof v === 'object' && !Array.isArray(v) ? v : undefined; };
        const components = list(body.components); const dataModel = obj(body.dataModel !== undefined ? body.dataModel : body.data);
        const id = body.surfaceId;
        if (known && known.has(id)) {
          msgs = [];
          if (components && components.length) msgs.push({ version: '1.0', updateComponents: { surfaceId: id, components } });
          if (dataModel) msgs.push({ version: '1.0', updateDataModel: { surfaceId: id, value: dataModel } });
        } else if (components && components.length) msgs = [{ version: '1.0', createSurface: { surfaceId: id, catalogId: BASIC_CATALOG, components, ...(dataModel ? { dataModel } : {}) } }];
      }
    }
  }
  return msgs && msgs.length ? `${OPEN_TAG}\n${JSON.stringify(msgs)}\n${CLOSE_TAG}` : null;
}
// The calls of a finished reply: those that are an interface move into the text. `known` is the set of surface ids that
// exist already; a surface a block of this same reply creates counts as known too (a call for it updates it). When the
// reply already holds a block, an interface call with nothing to draw is a model that did both: the call is dropped
// (counted in `moved` and `dropped`) instead of being answered with an error that starts another turn.
// Returns {content, calls, moved, dropped}.
export function adoptCalls(content, calls, known) {
  let text = String(content || ''), moved = 0, dropped = 0; const rest = [];
  const ids = new Set(known || []);
  const learn = (src) => {
    for (const p of splitContent(src)) {
      if (p.t !== 'a2ui') continue;
      for (const m of parseBlock(p.raw).messages || []) if (m && m.createSurface && typeof m.createSurface.surfaceId === 'string') ids.add(m.createSurface.surfaceId);
    }
  };
  learn(text);
  for (const c of calls || []) {
    const isUi = callIsA2ui(c && c.name);
    const b = isUi ? blockFromCall(c.arguments, c.name, ids) : null;
    if (!b) { if (isUi && hasA2ui(text)) { moved++; dropped++; } else rest.push(c); continue; }
    text = `${text.replace(/\s+$/, '')}${text.trim() ? '\n\n' : ''}${b}`; moved++;
    learn(b);
  }
  return { content: text, calls: rest, moved, dropped };
}

// ------------------------------------------------------------------------------------------------- the basic catalog
// Per component type its properties: `!` marks one it needs. s, n, b, l: a string, number, boolean or list of strings,
// written out or as a binding or a call; id, ids: one child or a list of children; num, int, bool: written out only; a
// list: the words it may be.
const JUSTIFY = ['start', 'center', 'end', 'spaceBetween', 'spaceAround', 'spaceEvenly', 'stretch'];
const ALIGN = ['start', 'center', 'end', 'stretch'];
const CATALOG = {
  Text: { text: 's!', variant: ['body', 'caption'] },
  Image: { url: 's!', description: 's', fit: ['contain', 'cover', 'fill', 'none', 'scaleDown'], variant: ['icon', 'avatar', 'smallFeature', 'mediumFeature', 'largeFeature', 'header'] },
  Icon: { name: 'icon!' }, Video: { url: 's!', posterUrl: 's' }, AudioPlayer: { url: 's!', description: 's' },
  Row: { children: 'ids!', justify: JUSTIFY, align: ALIGN }, Column: { children: 'ids!', justify: JUSTIFY, align: ALIGN },
  List: { children: 'ids!', direction: ['vertical', 'horizontal'], align: ALIGN },
  Card: { child: 'id!' }, Tabs: { tabs: 'tabs!' }, Modal: { trigger: 'id!', content: 'id!' }, Divider: { axis: ['horizontal', 'vertical'] },
  Button: { child: 'id!', action: 'action!', variant: ['default', 'primary', 'borderless'], '@checks': 'checks' },
  TextField: { label: 's!', value: 's!', placeholder: 's', variant: ['shortText', 'longText', 'number', 'obscured'], '@checks': 'checks' },
  CheckBox: { label: 's!', value: 'b!', '@checks': 'checks' },
  ChoicePicker: { label: 's', options: 'options!', value: 'l!', variant: ['mutuallyExclusive', 'multipleSelection'], displayStyle: ['checkbox', 'chips'], filterable: 'bool', '@checks': 'checks' },
  Slider: { label: 's', min: 'num', max: 'num!', value: 'n!', steps: 'int', '@checks': 'checks' },
  DateTimeInput: { label: 's', value: 's!', enableDate: 'bool', enableTime: 'bool', min: 's', max: 's', '@checks': 'checks' },
};
const COMMON = { id: 'any', component: 'any', weight: 'num', '@accessibility': 'acc', '@catalogId': 'any', '@metadata': 'any' };
const BARE = { checks: '@checks', accessibility: '@accessibility', catalogId: '@catalogId', metadata: '@metadata' };   // the drafts' spellings, still read
const propsOf = (kind) => { const o = Object.entries(CATALOG[kind]); const has = (k) => o.filter(([, t]) => t === k || t === `${k}!`).map(([p]) => p); return { need: o.filter(([, t]) => typeof t === 'string' && t.endsWith('!')).map(([p]) => p), one: has('id'), lists: has('ids') }; };
export const COMPONENTS = Object.assign(Object.create(null), Object.fromEntries(Object.keys(CATALOG).map((k) => [k, propsOf(k)])));
export const INPUTS = new Set(['TextField', 'CheckBox', 'ChoicePicker', 'Slider', 'DateTimeInput']);
export const ICON_NAMES = 'accountCircle add arrowBack arrowForward attachFile calendarToday call camera check close delete download edit event error fastForward favorite favoriteOff folder help home info locationOn lock lockOpen mail menu moreVert moreHoriz notificationsOff notifications pause payment person phone photo play print refresh rewind search send settings share shoppingCart skipNext skipPrevious star starHalf starOff stop upload visibility visibilityOff volumeDown volumeMute volumeOff volumeUp warning'.split(' ');

// The ids a component refers to (a template's component is listed with `template`: the path of its list). A type that is
// not in the catalog is looked at for `child` and `children`, which are drawn in its place.
export function childRefs(c) {
  const spec = COMPONENTS[c.component] || { one: ['child'], lists: ['children'] };
  const out = [];
  for (const k of spec.one) if (typeof c[k] === 'string') out.push({ id: c[k], prop: k });
  for (const k of spec.lists) {
    const v = c[k];
    if (Array.isArray(v)) v.forEach((id, i) => { if (typeof id === 'string') out.push({ id, prop: `${k}/${i}` }); });
    else if (isObj(v) && typeof v.componentId === 'string') out.push({ id: v.componentId, prop: `${k}/componentId`, template: toText(v.path) });
  }
  if (c.component === 'Tabs' && Array.isArray(c.tabs)) c.tabs.forEach((t, i) => { if (isObj(t) && typeof t.child === 'string') out.push({ id: t.child, prop: `tabs/${i}/child` }); });
  return out;
}
// The elements a template draws, as [scope, index] (at most 500).
export const MAX_ITEMS = 500;
export function templateItems(data, path, scope) {
  const base = resolvePath(path, scope); const list = getAt(data, base);
  const keys = Array.isArray(list) ? list.slice(0, MAX_ITEMS).map((_, i) => i) : isObj(list) ? Object.keys(list).slice(0, MAX_ITEMS) : [];
  return keys.map((k, i) => [`${base === '/' ? '' : base}/${pointerKey(k)}`, i]);
}

// ------------------------------------------------------------------------------------------------- checking a component
// `report(path, message, code)` is called for what cannot be drawn or cannot work, `note(path, message)` for what is
// drawn all the same but is not written to the standard.
const short = (v, n = 60) => toText(v).slice(0, n);
const TYPE = { s: ['string', 'text'], n: ['number', 'a number'], b: ['boolean', 'true or false'], num: ['number', 'a number'], int: ['number', 'a whole number'], bool: ['boolean', 'true or false'] };

const wrongType = (v, t) => typeof v !== t[0] && !isBinding(v) && !isCall(v);
// what an argument must be where it is not any value (by function, then by name)
const ARG_TYPE = { email: { value: 's' }, regex: { value: 's' }, formatString: { value: 's' }, numeric: { value: 'n' }, formatNumber: { value: 'n' }, formatCurrency: { value: 'n' }, pluralize: { value: 'n' }, not: { value: 'b' }, openUrl: { url: 's' } };
const ARG_NAMED = { decimals: 'n', offset: 'n', grouping: 'b', currency: 's', format: 's', zero: 's', one: 's', two: 's', few: 's', many: 's', other: 's', min: 'num', max: 'num', pattern: 's' };

// every binding, call, template and pattern inside a value
function checkValue(v, at, report, note, strict = false, depth = 0) {
  if (v === null || typeof v !== 'object' || depth > 60) return;
  if (Array.isArray(v)) { v.forEach((x, i) => checkValue(x, `${at}/${i}`, report, note, strict, depth + 1)); return; }
  const call = typeof v['@call'] === 'string' || (!strict && isCall(v));
  const bind = !call && (typeof v['@path'] === 'string' || (!strict && isBinding(v)));
  const odd = Object.keys(v).find((k) => /^@(?!@)/.test(k) && !(k === '@call' && call) && !(k === '@path' && bind));
  if (odd) report(at, `"${short(odd)}" is a reserved key that is not known here (write "@@..." for a key that starts with @).`, 'INVALID_RESERVED_KEY');
  if (bind) { if (v['@path'] === undefined) note(at, 'A data binding is written {"@path": "..."}.'); return; }
  if (!call) { for (const [k, x] of Object.entries(v)) checkValue(x, `${at}/${k}`, report, note, strict, depth + 1); return; }
  const name = v['@call'] !== undefined ? v['@call'] : v.call;
  if (v['@call'] === undefined) note(at, 'A function call is written {"@call": "...", "args": {...}}.');
  const list = own(ARGS, name);
  if (!list) { report(at, `There is no function "${short(name)}".`); return; }
  if (v.catalogId !== undefined && v.catalogId !== BASIC_CATALOG) report(`${at}/catalogId`, `Unknown catalog "${short(v.catalogId, 120)}": the function of the basic catalog is used.`, 'CATALOG_NOT_FOUND');
  if (v.args !== undefined && !isObj(v.args)) { report(`${at}/args`, `"args" of ${name} must be an object.`); return; }
  const args = v.args || {}; const cut = list.indexOf('?'); const need = cut < 0 ? list : list.slice(0, cut);
  for (const k of need) if (own(args, k) === undefined) report(`${at}/args/${k}`, `${name} needs "${k}".`);
  for (const k of Object.keys(args)) if (k === '?' || !list.includes(k)) note(`${at}/args/${k}`, `${name} has no argument "${short(k)}".`);
  for (const k of list) {
    const v1 = own(args, k); const t = own(TYPE, own(own(ARG_TYPE, name), k) || own(ARG_NAMED, k));
    if (v1 !== undefined && t && wrongType(v1, t)) note(`${at}/args/${k}`, `"${k}" of ${name} must be ${t[1]}.`);
  }
  if (name === 'length' && args.value !== undefined && !Array.isArray(args.value) && wrongType(args.value, TYPE.s)) note(`${at}/args/value`, '"value" of length must be a text or a list.');
  if ((name === 'length' || name === 'numeric') && args.min === undefined && args.max === undefined) note(at, `${name} needs "min" or "max".`);
  if ((name === 'and' || name === 'or') && args.values !== undefined && !(Array.isArray(args.values) && args.values.length > 1)) report(`${at}/args/values`, `"values" of ${name} must be a list of at least two.`);
  if (name === 'regex' && args.pattern !== undefined && !safeRegex(typeof args.pattern === 'string' ? args.pattern : '(')) report(`${at}/args/pattern`, 'The pattern is not allowed: not valid, over 256 characters, or it could take too long to match. The check is skipped.', 'EXPRESSION_ERROR');
  if (name === 'formatString' && typeof args.value === 'string') { try { parseTemplate(args.value).forEach((p) => { if (isObj(p)) checkValue(p, `${at}/args/value`, report, note, true, depth + 1); }); } catch (e) { report(`${at}/args/value`, e.message, 'EXPRESSION_ERROR'); } }
  for (const [k, x] of Object.entries(args)) checkValue(x, `${at}/args/${k}`, report, note, strict, depth + 1);
}

function checkProperty(c, k, type, at, report, note) {
  const v = c[k]; const here = `${at}/${k}`; const kind = Array.isArray(type) ? 'word' : type.replace('!', '');
  const who = `"${k}" of "${short(c.id)}"`;
  if (kind === 'word') { if (!type.includes(v)) note(here, `${who} is not one of ${type.join(', ')}.`); return; }
  if (kind === 'id' || kind === 'ids') {
    if (isObj(v) && v.component) report(here, `${who} holds a component object: give the child its own entry in the list and put its id here.`);
    else if (kind === 'id' && typeof v !== 'string') report(here, `${who} must be the id of one component.`);
    else if (kind === 'ids' && Array.isArray(v)) { if (v.some((x) => typeof x !== 'string')) report(here, `${who} must list component ids (strings).`); } else if (kind === 'ids' && (typeof v.componentId !== 'string' || typeof v.path !== 'string')) report(here, `${who} must be a list of ids, or {"path", "componentId"} for a template.`);
    return;
  }
  if (kind === 'tabs' || kind === 'options') {
    if (!Array.isArray(v)) { report(here, `${who} must be a list.`); return; }
    v.forEach((x, i) => {
      if (!isObj(x) || (kind === 'tabs' ? typeof x.child !== 'string' : x.value === undefined)) report(`${here}/${i}`, kind === 'tabs' ? 'A tab needs a "title" and the id of a "child".' : 'An option needs a "label" and a "value".');
      else checkValue(kind === 'tabs' ? x.title : x.label, `${here}/${i}`, report, note);
    });
    return;
  }
  if (kind === 'action') {
    const a = v; const ev = isObj(a) && (isObj(a.event) ? a.event : typeof a.name === 'string' && !a.functionCall ? a : null);
    if (ev) {
      if (ev === a) note(here, 'An action that is sent is written {"event": {"name": ...}}.');
      if (typeof ev.name !== 'string' || !ev.name) report(here, `${who} needs an event with a "name".`, 'INVALID_ACTION');
      if (ev.context !== undefined && !isObj(ev.context)) report(`${here}/event/context`, '"context" must be an object.', 'INVALID_ACTION');
      checkValue(ev.context, `${here}/event/context`, report, note, true); checkValue(ev.userMessage, `${here}/event/userMessage`, report, note);
    } else if (isObj(a) && isCall(a.functionCall)) {
      checkValue(a.functionCall, `${here}/functionCall`, report, note);
      if ((a.functionCall['@call'] || a.functionCall.call) !== 'openUrl') report(`${here}/functionCall`, 'A button can only call "openUrl" (or send an event).', 'INVALID_ACTION');
    } else report(here, `${who} must be {"event": {"name", "context"}} or {"functionCall": {"@call": "openUrl", ...}}.`, 'INVALID_ACTION');
    return;
  }
  if (kind === 'checks') {
    if (!Array.isArray(v)) { report(here, `${who} must be a list.`); return; }
    v.forEach((r, i) => { if (!isObj(r) || !(isBinding(r.condition) || isCall(r.condition))) report(`${here}/${i}`, 'A check needs a "condition": a function call or a data binding.'); else checkValue(r.condition, `${here}/${i}/condition`, report, note); });
    return;
  }
  if (kind === 'icon') { if (typeof v === 'string' ? !ICON_NAMES.includes(v) : !isBinding(v) && !isCall(v) && !(isObj(v) && v.svgPath !== undefined)) note(here, `There is no icon "${short(v)}".`); }
  if (kind === 'acc' && !isObj(v)) { note(here, `${who} must be an object.`); return; }
  if (kind === 'l' && !(Array.isArray(v) ? v.every((x) => typeof x === 'string') : isBinding(v) || isCall(v))) note(here, `${who} must be a list of the chosen values.`);
  const t = own(TYPE, kind);
  if (t && (kind.length === 1 ? wrongType(v, t) : typeof v !== t[0])) note(here, `${who} must be ${t[1]}.`);
  checkValue(v, here, report, note);
}

function checkComponent(c, at, report, note) {
  if (!ID_OK.test(c.id)) note(`${at}/id`, `The id "${short(c.id)}" must be letters, digits and underscores, not starting with a digit.`);
  const props = own(CATALOG, c.component);
  if (!props) { report(`${at}/component`, `Unknown component type "${short(c.component)}".`); return; }
  for (const k of COMPONENTS[c.component].need) if (c[k] === undefined || c[k] === null) report(`${at}/${k}`, `${c.component} "${short(c.id)}" needs "${k}".`);
  for (const k of Object.keys(c)) {
    if (c[k] === null || c[k] === undefined) continue;
    const name = own(BARE, k) && !own(props, k) ? BARE[k] : k; const type = own(props, name) || own(COMMON, name);
    if (name !== k) note(`${at}/${k}`, `"${k}" is written "${name}".`);
    if (!type) { if (k[0] === '@') report(`${at}/${short(k)}`, `"${short(k)}" is a reserved key that ${c.component} does not know.`, 'INVALID_RESERVED_KEY'); else note(`${at}/${short(k)}`, `${c.component} has no property "${short(k)}".`); } else if (type !== 'any') checkProperty(c, k, type, at, report, note);
  }
  const from = c['@catalogId'] || c.catalogId;
  if (from !== undefined && from !== BASIC_CATALOG) report(`${at}/@catalogId`, `Unknown catalog "${short(from, 120)}": drawn with the basic catalog.`, 'CATALOG_NOT_FOUND');
}

// ------------------------------------------------------------------------------------------------- surfaces
// The interfaces of one conversation. Messages are applied in order; a surface keeps its components (by id), its data
// model, `anchor`: the key of the latest block that touched it (where it is drawn), and `fault`: why it is not drawn.
const ANY_BASIC = /^(?:basic|https:\/\/a2ui\.org\/specification\/v\d+(?:_\d+)+\/(?:catalogs\/basic\/|basic_|standard_)catalog(?:_definition)?\.json)$/;
const OLD_MESSAGES = ['beginRendering', 'surfaceUpdate', 'dataModelUpdate'];
const MESSAGE_PROPS = {
  createSurface: ['surfaceId', 'catalogId', 'sendDataModel', 'components', 'dataModel', 'metadata'], updateComponents: ['surfaceId', 'components'],
  updateDataModel: ['surfaceId', 'path', 'value'], deleteSurface: ['surfaceId'],
};
export class A2uiRuntime {
  constructor() { this.surfaces = new Map(); this.log = []; this.blocks = new Map(); this.version = 0; this.subs = new Set(); }
  subscribe(fn) { this.subs.add(fn); return () => this.subs.delete(fn); }
  bump() { this.version++; for (const f of [...this.subs]) f(this.version); }
  // (a block is applied while the page renders: the components hear of it right after, not in the middle of that render)
  bumpSoon() { this.version++; if (this.pending) return; this.pending = true; queueMicrotask(() => { this.pending = false; for (const f of [...this.subs]) f(this.version); }); }

  // Applies the block `raw` under `key` (once). Returns what the block did: {created, touched, deleted, errors, notes,
  // parseError}. errors: what is not drawn or does not work; notes: what is drawn but not written to the standard.
  applyBlock(key, raw) {
    const done = this.blocks.get(key);
    if (done && done.raw === raw) return done.result;
    const result = { created: [], touched: [], deleted: [], errors: [], notes: [], parseError: null };
    const guard = (what, f) => { try { f(); } catch (e) { result.errors.push({ code: e instanceof Fault ? e.code : 'VALIDATION_FAILED', surfaceId: '', path: what, message: e instanceof Fault ? e.message : 'This part could not be read.' }); } };
    let parsed = { messages: [] };
    guard('/', () => { parsed = parseBlock(raw); });
    if (parsed.error) result.parseError = parsed.error;
    else { result.repaired = !!parsed.repaired; parsed.messages.forEach((m, i) => guard(`/${i}`, () => this.applyMessage(m, key, result, i))); }
    for (const id of new Set([...result.created, ...result.touched])) {
      const s = this.surfaces.get(id);
      if (s) { s.anchor = key; guard('/components', () => { const v = checkSurface(s); s.fault = v.fault; result.errors.push(...v.errors); result.notes.push(...v.notes); }); }
    }
    this.blocks.set(key, { raw, result });
    this.log.push({ key, raw });
    this.bumpSoon();
    return result;
  }

  applyMessage(m, key, result, index = 0) {
    const fail = (surfaceId, path, message, code = 'VALIDATION_FAILED') => { result.errors.push({ code, surfaceId: surfaceId || '', path, message }); };
    const note = (surfaceId, path, message) => { result.notes.push({ code: 'VALIDATION_FAILED', surfaceId: surfaceId || '', path, message }); };
    if (!isObj(m)) return fail('', `/${index}`, 'A message must be a JSON object.');
    const kinds = MESSAGE_KEYS.filter((k) => isObj(m[k]));
    const old = OLD_MESSAGES.find((k) => m[k]);
    if (old) return fail('', `/${index}/${old}`, `"${old}" is a message of A2UI 0.8, which this client does not draw: use createSurface, updateComponents and updateDataModel (A2UI ${A2UI_VERSION}).`);
    if (m.callRendererFunction) {   // the basic catalog lets the model call none of its functions directly
      const f = m.callRendererFunction; const id = isObj(f) && typeof f.functionCallId === 'string' ? f.functionCallId : '';
      result.errors.push({ code: 'INVALID_FUNCTION_CALL', functionCallId: id, path: `/${index}/callRendererFunction`, message: 'The functions of this client cannot be called by a message: use them inside a component.' });
      return undefined;
    }
    if (m.agentFunctionResponse) return note('', `/${index}/agentFunctionResponse`, 'This client never calls a function of the agent, so the response is not used.');
    if (!kinds.length) return fail('', `/${index}`, 'A message needs one of createSurface, updateComponents, updateDataModel, deleteSurface.');
    const version = m.version === undefined ? '' : toText(m.version); const legacy = version === '' || /^v?0\.9(\.\d+)?$/.test(version);
    if (legacy) note('', `/${index}/version`, version ? `Written for A2UI ${short(version)}; this client draws ${A2UI_VERSION}.` : `A message needs "version": "${A2UI_VERSION}".`);
    else if (version !== A2UI_VERSION) fail('', `/${index}/version`, `Written for A2UI "${short(version)}", which this client does not know: what it recognizes is drawn as version ${A2UI_VERSION}.`);
    if (kinds.length > 1) note('', `/${index}`, 'A message holds one of createSurface, updateComponents, updateDataModel, deleteSurface.');
    for (const kind of kinds) this.applyOne(kind, m[kind], legacy, key, result, `/${index}/${kind}`, fail, note);
    return undefined;
  }

  applyOne(kind, p, legacy, key, result, at, fail, note) {
    const id = p.surfaceId;
    if (typeof id !== 'string' || !id) return fail('', `${at}/surfaceId`, 'surfaceId must be a non-empty string.');
    for (const k of Object.keys(p)) if (!MESSAGE_PROPS[kind].includes(k)) note(id, `${at}/${short(k)}`, `${kind} has no property "${short(k)}".`);
    if (kind === 'createSurface') {
      if (this.surfaces.has(id)) return fail(id, `${at}/surfaceId`, `The surface "${short(id)}" already exists: use updateComponents or updateDataModel, or a new surfaceId.`, 'INTEGRITY_ERROR');
      if (p.catalogId == null) note(id, `${at}/catalogId`, `createSurface should name its catalog: "catalogId": "${BASIC_CATALOG}".`);
      else if (p.catalogId !== BASIC_CATALOG) {
        if (ANY_BASIC.test(p.catalogId)) note(id, `${at}/catalogId`, `The basic catalog of version ${A2UI_VERSION} is "${BASIC_CATALOG}".`);
        else fail(id, `${at}/catalogId`, `Unknown catalog "${short(p.catalogId, 120)}": drawn with the basic catalog.`, 'CATALOG_NOT_FOUND');
      }
      const s = { id, catalogId: BASIC_CATALOG, components: new Map(), data: {}, sendDataModel: p.sendDataModel === true, legacy, fault: '', origin: key, anchor: key, touched: new Set(), held: new Set() };
      this.surfaces.set(id, s); result.created.push(id);
      if (p.components != null) this.putComponents(s, p.components, result, `${at}/components`);
      if (p.dataModel != null) { if (isObj(p.dataModel)) s.data = clone(p.dataModel); else fail(id, `${at}/dataModel`, 'dataModel must be an object.'); }
      return undefined;
    }
    const s = this.surfaces.get(id);
    if (kind === 'deleteSurface') { if (s) { this.surfaces.delete(id); result.deleted.push(id); } return undefined; }
    if (!s) return fail(id, `${at}/surfaceId`, `There is no surface "${short(id)}" (createSurface comes first).`, 'INTEGRITY_ERROR');
    result.touched.push(id);
    if (kind === 'updateComponents') return this.putComponents(s, p.components, result, `${at}/components`);
    if (!('value' in p)) return fail(id, `${at}/value`, 'updateDataModel needs "value" (null deletes).');
    const path = p.path == null || p.path === '' ? '/' : p.path;
    if (typeof path !== 'string' || path[0] !== '/') return fail(id, `${at}/path`, `"path" must be a JSON Pointer that starts with "/", not "${short(path)}".`);
    try { s.data = setAt(s.data, path, clone(p.value)); } catch (e) { if (!(e instanceof Fault)) throw e; fail(id, `${at}/path`, e.message, e.code); }
    return undefined;
  }

  putComponents(s, list, result, at) {
    const report = (path, message, code = 'VALIDATION_FAILED') => { result.errors.push({ code, surfaceId: s.id, path, message }); };
    const note = (path, message) => { result.notes.push({ code: 'VALIDATION_FAILED', surfaceId: s.id, path, message }); };
    if (!Array.isArray(list)) return report(at, 'components must be a list.');
    const seen = new Set();
    list.forEach((c, i) => {
      const here = `${at}/${i}`;
      if (!isObj(c)) return report(here, 'A component must be an object (children are named by id, never nested).');
      if (typeof c.id !== 'string' || !c.id) return report(`${here}/id`, 'A component needs a string "id".');
      if (typeof c.component !== 'string' || c.component === 'Surface') return report(`${here}/component`, `Unknown component type "${short(c.component)}".`);
      if (seen.has(c.id)) report(`${here}/id`, `Two components of this list have the id "${short(c.id)}": the last one is used.`, 'INTEGRITY_ERROR');
      seen.add(c.id);
      s.components.set(c.id, c);
      for (const r of childRefs(c)) s.held.add(r.id);   // (a part that an update takes out again is no slip)
      return checkComponent(c, here, report, note);
    });
    return undefined;
  }

  // The user changed an input: write it to the surface's data model (a path that cannot be written changes nothing).
  setData(surfaceId, path, value) {
    const s = this.surfaces.get(surfaceId);
    if (!s) return;
    try { s.data = setAt(s.data, path, value); } catch (e) { if (!(e instanceof Fault)) throw e; }
    this.bump();
  }
  touch(surfaceId, key) { const s = this.surfaces.get(surfaceId); if (s && !s.touched.has(key)) { s.touched.add(key); this.bump(); } }
  touchAll(surfaceId) { const s = this.surfaces.get(surfaceId); if (s && !s.allTouched) { s.allTouched = true; this.bump(); } }
}

const clone = (v) => (v === undefined ? undefined : JSON.parse(JSON.stringify(v)));

// What is wrong with a surface as a whole: no root, a child that does not exist, a component inside itself, more than
// can be drawn. The tree is walked as it will be drawn (a template once per element of its list), up to the limits.
export const MAX_NODES = 10000, MAX_LEVELS = 50;
export function checkSurface(s) {
  const errors = [], notes = []; let fault = '';
  if (!s.components.size) return { errors, notes, fault };
  const said = new Set();
  const fail = (path, message, code = 'INTEGRITY_ERROR') => { if (!said.has(path + message)) { said.add(path + message); errors.push({ code, surfaceId: s.id, path, message }); } };
  if (!s.components.has('root')) fail('/components', 'No component has the id "root".', 'VALIDATION_FAILED');
  for (const c of s.components.values()) {
    for (const r of childRefs(c)) if (!s.components.has(r.id)) fail(`/components/${short(c.id)}/${r.prop}`, `"${short(c.id)}" refers to "${short(r.id)}", which is not defined.`);
  }
  let nodes = 0; const open = new Set(), reached = new Set(), indexed = new Map();
  const stop = (message, id) => { fault = message; fail(`/components/${short(id)}`, message, 'RECURSION_LIMIT_EXCEEDED'); };
  const usesIndex = (c) => { if (!indexed.has(c.id)) indexed.set(c.id, /"@index"|@index\s*\(/.test(toText(c))); return indexed.get(c.id); };
  const walk = (id, scope, level, inItem) => {
    const c = s.components.get(id);
    if (!c || fault) return;
    if (open.has(id)) { stop(`"${short(id)}" contains itself, so the interface is not drawn.`, id); return; }
    if (level > MAX_LEVELS) { stop(`The components are nested more than ${MAX_LEVELS} deep, so the interface is not drawn.`, id); return; }
    if (++nodes > MAX_NODES) { stop(`The interface has more than ${MAX_NODES} parts, so it is not drawn.`, id); return; }
    reached.add(id);
    if (!inItem && usesIndex(c)) fail(`/components/${short(id)}`, `"${short(id)}" uses @index outside a template.`, 'EXPRESSION_ERROR');
    open.add(id);
    for (const r of childRefs(c)) {
      if (r.template === undefined) { walk(r.id, scope, level + 1, inItem); continue; }
      reached.add(r.id);
      for (const [sc] of templateItems(s.data, r.template, scope)) { if (fault) break; walk(r.id, sc, level + 1, true); }
    }
    open.delete(id);
  };
  walk('root', '', 0, false);
  if (!fault && s.components.has('root')) {
    const under = (id) => { for (const r of childRefs(s.components.get(id) || {})) if (!reached.has(r.id)) { reached.add(r.id); under(r.id); } };
    for (const id of [...reached]) under(id);   // (a template over a list that is still empty)
    for (const id of s.components.keys()) if (!reached.has(id) && !(s.held && s.held.has(id))) notes.push({ code: 'INTEGRITY_ERROR', surfaceId: s.id, path: `/components/${short(id)}`, message: `No component holds "${short(id)}", so it is not shown.` });
  }
  return { errors, notes, fault };
}
export const validateSurface = (s) => checkSurface(s).errors;

// ------------------------------------------------------------------------------------------------- checks
// The checks of a component: {valid, messages, failed, warnings}. A check's condition is a binding or a function call. A
// failed call shows the check's own message (else the function's); a failed result in the data model its own message
// first. A result with the severity `warning` or `info` is shown and blocks nothing. A check that cannot be evaluated (it
// was reported when the block was read) is skipped: it must not lock the form.
const DEFAULT_MESSAGE = { required: 'This field is required.', email: 'Please enter a valid email address (e.g. user@example.com).' };
export function runChecks(component, ctx) {
  const list = component && (component['@checks'] || component.checks);
  const messages = [], warnings = [];
  let failed = 0;
  for (const rule of Array.isArray(list) ? list : []) {
    if (!isObj(rule) || !(isBinding(rule.condition) || isCall(rule.condition))) continue;
    const r = resolve(rule.condition, ctx);
    if (toBool(r) || (isCall(rule.condition) && lastFault())) continue;
    const said = isObj(r) && typeof r.message === 'string' ? r.message : ''; const written = typeof rule.message === 'string' ? rule.message : '';
    const name = isCall(rule.condition) ? rule.condition['@call'] || rule.condition.call : '';
    const message = name ? written || said || own(DEFAULT_MESSAGE, name) || '' : said || written;
    if (isObj(r) && (r.severity === 'warning' || r.severity === 'info')) { if (message) warnings.push(message); continue; }
    failed++; if (message) messages.push(message);
  }
  return { valid: !failed, messages, ...(failed ? { failed } : {}), ...(warnings.length ? { warnings } : {}) };
}

// ------------------------------------------------------------------------------------------------- back to the model
// The event of a button's action ({"event": {...}}, or the draft form with the event's fields in the action itself).
export const eventOf = (c) => { const a = c && c.action; if (!isObj(a)) return null; const ev = isObj(a.event) ? a.event : a.functionCall ? null : a; return ev && typeof ev.name === 'string' && ev.name ? ev : null; };
// The message a pressed button sends (its context resolved in the button's scope), or null when the action is local.
// In the context only `@path` and `@call` are bindings (a surface of an earlier version may leave the @ out).
export function actionMessage(surface, component, ctx, now = new Date()) {
  const ev = eventOf(component);
  if (!ev) return null;
  const action = { name: ev.name, surfaceId: surface.id, sourceComponentId: component.id, timestamp: now.toISOString() };
  const um = toText(resolve(ev.userMessage, ctx));
  if (um) action.userMessage = um;
  const context = {};
  for (const [k, v] of Object.entries(isObj(ev.context) ? resolve({ ...ev.context }, ctx, 0, !surface.legacy) || {} : {})) context[k] = v === undefined ? null : v;
  action.context = JSON.parse(JSON.stringify(context, (k, v) => (v === undefined ? null : v)));
  if (surface.sendDataModel) action.metadata = { extensions: { gaudium_data_model: { version: A2UI_VERSION, surfaces: { [surface.id]: clone(surface.data) } } } };
  return { version: A2UI_VERSION, action };
}
// What a local action does: {openUrl} for a link that may be opened, else null.
export function localAction(component, ctx) {
  const fc = component && component.action && component.action.functionCall;
  if (!isCall(fc)) return null;
  const r = resolve(fc, { ...ctx, action: true });
  const url = isObj(r) && typeof r.openUrl === 'string' ? safeUrl(r.openUrl, ['http:', 'https:', 'mailto:', 'tel:']) : '';
  return url ? { openUrl: url } : null;
}
// A problem as the message that tells the model about it. A call of a function is answered as that call.
export function errorMessage(e) {
  const code = e.code || 'VALIDATION_FAILED'; const message = e.message || '';
  if (e.functionCallId !== undefined) return { version: A2UI_VERSION, rendererFunctionResponse: { functionCallId: e.functionCallId, error: { code, message } } };
  const where = e.path && e.path !== '/' ? e.path : '';
  if (code === 'VALIDATION_FAILED') return { version: A2UI_VERSION, error: { code, surfaceId: e.surfaceId || '', path: e.path || '', message } };
  return { version: A2UI_VERSION, error: { code, surfaceId: e.surfaceId || '', message: where ? `${message} (at ${where})` : message } };
}
// A renderer-to-agent message as the text of a user turn.
export const wrapMessage = (msg) => `${OPEN_TAG}\n${JSON.stringify(msg)}\n${CLOSE_TAG}`;
// The renderer-to-agent messages of a user turn made by this page ([] for an ordinary message).
export function readUserTurn(content) {
  const t = String(content || '').trim();
  if (!t.startsWith(OPEN_TAG)) return [];
  const out = [];
  for (const p of splitContent(t)) {
    if (p.t !== 'a2ui' || !p.closed) return [];
    const r = parseBlock(p.raw);
    if (r.error) return [];
    out.push(...r.messages.filter((m) => isObj(m) && (isObj(m.action) || isObj(m.error) || isObj(m.rendererFunctionResponse))));
  }
  return out;
}
// A short line for a turn that carries an action ("Place order").
export function actionLabel(msg) {
  if (!msg) return '';
  if (msg.error || msg.rendererFunctionResponse) return 'Reported a problem with the interface';
  const a = msg.action || {};
  if (a.userMessage) return a.userMessage;
  const words = String(a.name || 'action').replace(/([a-z0-9])([A-Z])/g, '$1 $2').replace(/[_\-.]+/g, ' ').trim().toLowerCase();
  return words ? words[0].toUpperCase() + words.slice(1) : 'Action';
}

// ------------------------------------------------------------------------------------------------- a conversation's blocks
// The closed interface blocks of a path, in order: [{key, raw}]. extra: the segment that is streaming on `extra.id`.
export function blocksOfPath(path, extra = null) {
  const out = [];
  const add = (id, si, content, live) => {
    if (!hasA2ui(content)) return;
    let bi = 0;
    for (const p of splitContent(content, { live })) if (p.t === 'a2ui') { if (p.closed) out.push({ key: `${id}:${si}:${bi}`, raw: p.raw }); bi++; }
  };
  for (const m of path) {
    if (m.role !== 'assistant') continue;
    const segs = m.segments || [];
    segs.forEach((g, si) => { if (g.kind !== 'compaction') add(m.id, si, g.content, false); });
    if (extra && extra.id === m.id && extra.seg && extra.seg.kind !== 'compaction') add(m.id, segs.length, extra.seg.content, true);
  }
  return out;
}

// Brings `rt` up to the blocks of the shown path. Blocks are applied once, in order; when the path no longer starts with
// what was applied (another branch, an edit, another chat) a fresh runtime replays it. Returns the runtime to use.
export function syncRuntime(rt, blocks) {
  const same = rt && rt.log.length <= blocks.length && rt.log.every((b, i) => b.key === blocks[i].key && b.raw === blocks[i].raw);
  const r = same ? rt : new A2uiRuntime();
  for (let i = r.log.length; i < blocks.length; i++) r.applyBlock(blocks[i].key, blocks[i].raw);
  return r;
}
