// The evaluation half of A2UI 1.0 (lib/a2ui.js holds the messages and surfaces): JSON Pointers and the data model,
// dynamic values, the basic catalog's functions with the `${...}` text templates, regular expressions that are proven
// cheap before they run, and the addresses the page may load or open. Pure (no DOM). Everything here handles text a
// model wrote: a bad value gives a clear fault or nothing at all, never an exception in the page, unbounded work, or a
// read or write outside the data.

// A fault in what the model wrote, with the protocol's error code.
export class Fault extends Error { constructor(code, message) { super(message); this.code = code; } }

export const isObj = (v) => v !== null && typeof v === 'object' && !Array.isArray(v);
export const own = (o, k) => (o != null && Object.prototype.hasOwnProperty.call(o, k) ? o[k] : undefined);
const FORBIDDEN = new Set(['__proto__', 'constructor', 'prototype']);   // names that reach an object's prototype
export const ID_OK = /^[\p{XID_Start}_][\p{XID_Continue}]*$/u;          // component ids and function names (UAX #31)

// ------------------------------------------------------------------------------------------------- JSON Pointer (RFC 6901)
const MAX_INDEX = 10000;
const INDEX = /^(0|[1-9]\d{0,8})$/;
export function pointerTokens(path) {
  return String(path == null ? '' : path).split('/').filter(Boolean).map((s) => s.replace(/~1/g, '/').replace(/~0/g, '~'));
}
export const pointerKey = (k) => String(k).replace(/~/g, '~0').replace(/\//g, '~1');
// A binding's path in a scope: `/a/b` is absolute; anything else is relative to the scope (a template's current element).
export function resolvePath(path, scope = '') {
  const p = String(path == null ? '' : path);
  const base = p[0] === '/' ? '' : String(scope || '');
  const rest = p === '.' ? '' : p.replace(/^\.\//, '');
  return `/${`${base}/${rest}`.split('/').filter(Boolean).join('/')}`;
}
// The value at `path`: own values only (never what an object or a list inherits), undefined when there is none.
export function getAt(data, path) {
  let v = data;
  for (const k of pointerTokens(path)) {
    if (FORBIDDEN.has(k) || v === null || typeof v !== 'object') return undefined;
    v = Array.isArray(v) && !INDEX.test(k) ? undefined : own(v, k);
  }
  return v;
}
// Sets the value at `path`, creating what is missing on the way; `undefined` or null deletes (a list keeps its length).
// Returns the new root; throws a Fault for a path that cannot be written.
export function setAt(data, path, value) {
  const keys = pointerTokens(path);
  const remove = value === undefined || value === null;
  if (!keys.length) return remove ? {} : value;
  const bad = (why) => { throw new Fault('DATA_ERROR', `Cannot set "${String(path).slice(0, 120)}": ${why}.`); };
  if (keys.some((k) => FORBIDDEN.has(k))) bad('a forbidden path segment');
  // the whole path is looked at first, so that a refused write changes nothing
  const check = (v, k) => {
    if (Array.isArray(v)) { if (!INDEX.test(k)) bad(`"${k}" is not an index of a list`); if (+k > MAX_INDEX) bad(`the index ${k} is over ${MAX_INDEX}`); }
  };
  if (data != null && typeof data !== 'object') bad('the data model holds a plain value');
  const root = data == null ? {} : data;
  let v = root;
  for (let i = 0; i < keys.length; i++) {
    const k = keys[i];
    if (v === undefined) { if (INDEX.test(k) && +k > MAX_INDEX) bad(`the index ${k} is over ${MAX_INDEX}`); continue; }
    if (typeof v !== 'object') bad(`"${keys[i - 1]}" holds a plain value`);
    check(v, k);
    const next = own(v, k);
    v = next === null ? undefined : next;
  }
  const put = (o, k, x) => { if (Array.isArray(o)) while (o.length < +k) o.push(null); o[k] = x; };
  v = root;
  for (let i = 0; i < keys.length - 1; i++) {
    let next = own(v, keys[i]);
    if (next == null) {
      if (remove) return root;
      next = INDEX.test(keys[i + 1]) ? [] : {};
      put(v, keys[i], next);
    }
    v = next;
  }
  const last = keys[keys.length - 1];
  if (!remove) put(v, last, value);
  else if (Array.isArray(v)) { if (+last < v.length) v[last] = null; } else delete v[last];
  return root;
}

// ------------------------------------------------------------------------------------------------- dynamic values
// ctx: {data, scope, index, action, legacy}. scope: the JSON Pointer of the template element being drawn ('' at the
// root); index: its position (undefined outside a template); action: the value is resolved for a user gesture (openUrl
// is allowed only then); legacy: the surface was written for an earlier version (its bindings have no `@`).
const MAX_DEPTH = 100, MAX_STEPS = 20000, MAX_TEXT = 200000;
const run = { steps: 0, fault: null };   // the evaluation under way: steps left, and the first fault met
const start = (depth) => { if (!depth) { run.steps = MAX_STEPS; run.fault = null; } return depth <= MAX_DEPTH && --run.steps >= 0; };
const faulted = (message) => { run.fault = run.fault || message; return undefined; };

export const isBinding = (v) => isObj(v) && (typeof v['@path'] === 'string' || (typeof v.path === 'string' && Object.keys(v).length === 1));
export const isCall = (v) => isObj(v) && (typeof v['@call'] === 'string' || (typeof v.call === 'string' && Object.keys(v).every((k) => k === 'call' || k === 'args' || k === 'returnType')));
export const bindingPath = (v, scope = '') => (isBinding(v) ? resolvePath(v['@path'] != null ? v['@path'] : v.path, scope) : null);

// `strict`: only the `@` spellings are bindings and calls (free-form data, where `{"path": "x"}` is just an object).
export function resolve(v, ctx, depth = 0, strict = false) {
  if (!start(depth)) return undefined;
  if (v === null || typeof v !== 'object') return v;
  if (Array.isArray(v)) return v.map((x) => resolve(x, ctx, depth + 1, strict));
  if (typeof v['@path'] === 'string' || (!strict && isBinding(v))) return getAt(ctx.data, bindingPath(v, ctx.scope));
  if (typeof v['@call'] === 'string' || (!strict && isCall(v))) return callFunction(v['@call'] != null ? v['@call'] : v.call, v.args || {}, ctx, depth + 1);
  const out = {};
  for (const [k, x] of Object.entries(v)) {
    if (FORBIDDEN.has(k) || /^@(?!@)/.test(k)) continue;   // a key starting with one @ is reserved; @@ stands for @
    out[k.startsWith('@@') ? k.slice(1) : k] = resolve(x, ctx, depth + 1, strict);
  }
  return out;
}
// What went wrong in the last evaluation (an unknown function, a pattern that is not allowed), or null.
export const lastFault = () => run.fault;

export function toText(v) {
  if (v === null || v === undefined) return '';
  if (typeof v === 'string') return v;
  if (typeof v === 'object') { try { return JSON.stringify(v); } catch { return ''; } }
  return String(v);
}
// The coercion of anything to a boolean (the protocol's table).
export function toBool(v) {
  if (typeof v === 'boolean') return v;
  if (isObj(v)) return v.valid === true;
  if (typeof v === 'string') return v.toLowerCase() === 'true';
  if (typeof v === 'number') return v !== 0 && !Number.isNaN(v);
  return false;
}
// A number, or text that is a plain decimal number; NaN for the rest (hexadecimal, Infinity, blanks).
export function toNum(v) {
  if (typeof v === 'number') return Number.isFinite(v) ? v : NaN;
  if (typeof v !== 'string' || !/^\s*[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?\s*$/.test(v)) return NaN;
  return Number.isFinite(+v) ? +v : NaN;
}

// ------------------------------------------------------------------------------------------------- regular expressions
// The protocol's dialect: ECMAScript in Unicode mode without backreferences, lookbehind, named groups, \p, \c, inline
// flags and nested lookahead, at most 256 characters. A pattern runs only when it cannot backtrack without bound. It is
// read into a small tree of character sets, and each place where the matcher could go two ways is counted:
//   choices  the product of the finite alternatives that can be tried again (at most 4096),
//   open     the long repeats whose next character could also belong to what follows (each is tried at every length), at
//            most 2 with one for a pattern that may start anywhere, and
//   power    the work grows with (length of the text) ^ power: a long repeat costs its length once, an open one costs
//            its length times what follows it.
// A place where the next character decides needs no second try and counts for nothing. From choices, power and
// the pattern's own size follows how long a text it may be run on.
const MAX_CHOICES = 4096, MAX_OPEN = 2, MAX_SPAN = 64, MAX_REPEAT = 10000, MAX_VALUE = 4096, MAX_WORK = 1e8, TOP = 0x10ffff;
const cp = (s) => s.codePointAt(0);
const ranges = (s) => { const c = [...s]; const out = []; for (let i = 0; i < c.length; i += 2) out.push([cp(c[i]), cp(c[i + 1])]); return out; };
const not = (set) => {
  const out = []; let at = 0;
  for (const [a, b] of [...set].sort((x, y) => x[0] - y[0])) { if (a > at) out.push([at, a - 1]); at = Math.max(at, b + 1); }
  if (at <= TOP) out.push([at, TOP]);
  return out;
};
const DIGIT = ranges('09'), WORD = ranges('azAZ09__');
const SPACE = ranges('\t\r  \u00a0\u00a0\u1680\u1680\u2000\u200a\u2028\u2029\u202f\u202f\u205f\u205f\u3000\u3000\ufeff\ufeff');
const CLASS = { d: DIGIT, w: WORD, s: SPACE, D: not(DIGIT), W: not(WORD), S: not(SPACE) };
const DOT = not(ranges('\n\n\r\r\u2028\u2029'));
const meet = (a, b) => a.some(([x, y]) => b.some(([p, q]) => x <= q && p <= y));

function readRegex(src) {
  const s = [...src]; let i = 0;
  const no = () => { throw new Error('not allowed'); };
  const escape = (inClass) => {   // after the backslash: a set of characters, or null for a word boundary
    const c = s[i++];
    if (own(CLASS, c)) return CLASS[c];
    if (!inClass && (c === 'b' || c === 'B')) return null;
    if (c === undefined || /[1-9kpPc]/.test(c)) return no();
    const plain = { n: 10, r: 13, t: 9, v: 11, f: 12, 0: 0, b: 8 };
    if (own(plain, c) !== undefined) return [[plain[c], plain[c]]];
    let hex = null;
    if (c === 'x') { hex = s.slice(i, i + 2).join(''); i += 2; } else if (c === 'u' && s[i] === '{') { const e = s.indexOf('}', i); hex = s.slice(i + 1, e).join(''); i = e + 1; } else if (c === 'u') { hex = s.slice(i, i + 4).join(''); i += 4; }
    if (hex === null) return [[cp(c), cp(c)]];
    let n = parseInt(hex, 16);
    if (n >= 0xd800 && n < 0xdc00 && s[i] === '\\' && s[i + 1] === 'u') { n = cp(String.fromCharCode(n, parseInt(s.slice(i + 2, i + 6).join(''), 16))); i += 6; }
    return Number.isNaN(n) ? no() : [[n, n]];
  };
  const set = () => {
    const neg = s[i] === '^' && !!++i; const out = [];
    const one = () => (s[i] === '\\' ? (i++, escape(true)) : [[cp(s[i]), cp(s[i++])]]);
    while (s[i] !== ']') {
      if (i >= s.length) no();
      const a = one();
      if (s[i] === '-' && s[i + 1] !== ']' && i + 1 < s.length) { i++; const b = one(); out.push([a[0][0], b[b.length - 1][1]]); } else out.push(...a);
    }
    i++;
    return { t: 'set', set: neg ? not(out) : out };
  };
  const alt = (looking) => {
    const list = [[]];
    while (i < s.length && s[i] !== ')') {
      const c = s[i++]; let n;
      if (c === '|') { list.push([]); continue; }
      if (c === '^' || c === '$') n = { t: 'zero', start: c === '^' };
      else if (c === '(') {
        let look = false;
        if (s[i] === '?') { const k = s[i + 1]; if (k === '=' || k === '!') look = true; else if (k !== ':') no(); i += 2; }
        if (look && looking) no();
        const body = alt(looking || look);
        if (s[i++] !== ')') no();
        n = look ? { t: 'look', body } : body;
      } else if (c === '[') n = set(); else if (c === '.') n = { t: 'set', set: DOT };
      else if (c === '\\') { const e = escape(false); n = e ? { t: 'set', set: e } : { t: 'zero' }; } else n = { t: 'set', set: [[cp(c), cp(c)]] };
      const q = /^(?:[*+?]|\{(\d+)(,?)(\d*)\})/.exec(s.slice(i, i + 24).join(''));
      if (q) {
        i += q[0].length; if (s[i] === '?') i++;
        const min = q[0] === '+' ? 1 : q[1] ? +q[1] : 0;
        n = { t: 'rep', body: n, min, max: q[0] === '?' ? 1 : !q[1] ? Infinity : !q[2] ? min : q[3] ? +q[3] : Infinity };
      }
      list[list.length - 1].push(n);
    }
    return { t: 'alt', list };
  };
  const tree = alt(false);
  return i < s.length ? no() : tree;
}
const nullable = (n) => (n.t === 'alt' ? n.list.some((q) => q.every(nullable)) : n.t === 'rep' ? n.min === 0 || nullable(n.body) : n.t !== 'set');
const NOTHING = { set: [], big: [] }, ANYTHING = { set: [[0, TOP]], big: [] };
const both = (a, b) => ({ set: [...a.set, ...b.set], big: [...a.big, ...b.big] });
// what can come first in `n`: the characters, and the sets of the long repeats that can begin there (a lookahead may
// refuse any place, so what stands before it is tried at every length)
function first(n) {
  if (n.t === 'look') return ANYTHING;
  if (n.t === 'set') return { set: n.set, big: [] };
  if (n.t === 'rep') { const f = first(n.body); return n.max - n.min > MAX_SPAN ? { set: f.set, big: [...f.big, f.set] } : f; }
  if (n.t !== 'alt') return NOTHING;
  return n.list.reduce((out, q) => { for (const x of q) { out = both(out, first(x)); if (!nullable(x)) break; } return out; }, NOTHING);
}
const flat = (q) => { const out = []; for (const x of q) { if (x.t === 'set') out.push(x.set); else if (x.t === 'alt' && x.list.length === 1) { const f = flat(x.list[0]); out.push(...f.sets); if (!f.all) return { sets: out, all: false }; } else return { sets: out, all: false }; } return { sets: out, all: true }; };
// two alternatives that no text can both begin with
const exclusive = (a, b) => { const x = flat(a).sets, y = flat(b).sets; return x.some((set, i) => i < y.length && !meet(set, y[i])) || (!a.every(nullable) && !b.every(nullable) && !meet(first({ t: 'alt', list: [a] }).set, first({ t: 'alt', list: [b] }).set)); };
// {choices, open, power, look: the power inside its lookaheads} of `n` when `next` can follow it; throws when a rule is
// broken. times: how often the whole repeats.
function weigh(n, next, times = 1) {
  if (n.t === 'set' || n.t === 'zero') return { choices: 1, open: 0, power: 0, look: 0 };
  if (n.t === 'look') { const w = weigh(n.body, NOTHING, times); return { choices: w.choices, open: 0, power: w.power, look: w.power }; }
  if (n.t === 'alt') {
    const all = { choices: 1, open: 0, power: 0, look: 0 };
    for (const q of n.list) {
      let follow = next, choices = 1, open = 0, power = 0;
      for (let i = q.length - 1; i >= 0; i--) {
        const w = weigh(q[i], follow, times);
        choices *= w.choices; open += w.open; power = w.open + Math.max(power, w.power - w.open);
        all.look = Math.max(all.look, w.look);
        const f = first(q[i]); follow = nullable(q[i]) ? both(f, follow) : f;
      }
      all.choices = Math.max(all.choices, choices); all.open = Math.max(all.open, open); all.power = Math.max(all.power, power);
    }
    if (n.list.some((a, i) => n.list.some((b, j) => j > i && !exclusive(a, b)))) all.choices *= n.list.length;
    if (all.choices > MAX_CHOICES) throw new Error('too many ways to match');
    return all;
  }
  const f = first(n.body); const repeats = n.max > 1, long = n.max > MAX_SPAN, wide = n.max - n.min > MAX_SPAN;
  if (repeats && nullable(n.body)) throw new Error('a repeat of something that can be empty');
  if (Number.isFinite(n.max) && times * n.max > MAX_REPEAT) throw new Error('too many repeats');
  const w = weigh(n.body, repeats ? both(f, next) : next, times * (Number.isFinite(n.max) ? Math.max(1, n.max) : 2));
  if (repeats && (w.open || w.look)) throw new Error('an open repeat inside a repeat');
  if (n.max === Infinity && w.choices > 1) throw new Error('an open repeat that can match in several ways');
  if (wide && next.big.some((b) => meet(b, f.set))) throw new Error('two long repeats of the same characters side by side');
  const again = n.max > n.min && meet(f.set, next.set);
  const choices = n.max === Infinity ? 1 : w.choices ** n.max * (again && !wide ? n.max - n.min + 1 : 1);
  if (choices > MAX_CHOICES) throw new Error('too many ways to match');
  const open = again && wide ? 1 : 0;
  return { choices, open: w.open + open, power: open + Math.max(w.power, long && !open ? 1 : 0), look: w.look };
}
const anchored = (n) => (n.t === 'zero' ? !!n.start : n.t === 'alt' ? n.list.every((q) => { const x = q.find((y) => y.t !== 'look' && !(y.t === 'zero' && !y.start)); return !!x && anchored(x); }) : false);

// the characters one pass over the pattern can read, an unlimited repeat counted once
const size = (n) => (n.t === 'alt' ? Math.max(...n.list.map((q) => q.reduce((sum, x) => sum + size(x), 0))) : n.t === 'rep' ? size(n.body) * (Number.isFinite(n.max) ? n.max : 1) : n.t === 'look' ? size(n.body) : 1);

const REGEX = new Map();
// {re, max}: the pattern as a RegExp and the longest text it may be run on; re is null for one that may not run.
function readPattern(pattern) {
  const p = String(pattern == null ? '' : pattern);
  if (REGEX.has(p)) return REGEX.get(p);
  let out = { re: null, max: 0 };
  if (p.length <= 512 && [...p].length <= 256) {
    try {
      const re = new RegExp(p, 'u');
      const tree = readRegex(p); const w = weigh(tree, NOTHING); const from = anchored(tree) ? 0 : 1;
      if (w.open + from <= MAX_OPEN) out = { re, max: Math.min(MAX_VALUE, Math.floor((MAX_WORK / (w.choices * (1 + size(tree)))) ** (1 / Math.max(1, w.power + from)))) };
    } catch { /* not a pattern of the dialect */ }
  }
  if (REGEX.size > 500) REGEX.clear();
  REGEX.set(p, out);
  return out;
}
export const safeRegex = (pattern) => readPattern(pattern).re;
// Whether the pattern is found in the text; undefined when that cannot be said (the pattern may not run, or not on a text
// this long). A text over the protocol's 4096 characters never matches.
export function regexTest(pattern, text) {
  const { re, max } = readPattern(pattern);
  if (!re) return undefined;
  const n = text.length > 2 * MAX_VALUE ? Infinity : [...text].length;
  return n > MAX_VALUE ? false : n > max ? undefined : re.test(text);
}

// ------------------------------------------------------------------------------------------------- dates and numbers
const two = (n) => String(n).padStart(2, '0');
const MONTHS = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December'];
const DAYS = ['Sunday', 'Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday'];
const WRITTEN = /^(?:(\d{4})-(\d{2})-(\d{2}))?(?:(?:^|[Tt ])(\d{2}):(\d{2})(?::(\d{2})(?:[.,](\d{1,9}))?)?)?\s*([Zz]|[+-]\d{2}:?\d{2})?$/;
// The fields of a date as it is written (an ISO text keeps its own clock, whatever its offset), or null.
function dateFields(value) {
  const local = (d) => (Number.isNaN(d.getTime()) ? null : { y: d.getFullYear(), mo: d.getMonth(), d: d.getDate(), h: d.getHours(), mi: d.getMinutes(), s: d.getSeconds(), iso: () => d.toISOString() });
  if (value instanceof Date) return local(value);
  if (typeof value === 'number') return local(new Date(Math.abs(value) < 1e11 ? value * 1000 : value));
  const s = toText(value).trim();
  const m = WRITTEN.exec(s);
  if (!s || !m || (m[1] === undefined && m[4] === undefined)) return s ? local(new Date(s)) : null;
  const n = m.slice(1, 7).map((x) => (x === undefined ? 0 : +x));
  const [y, mo, d] = m[1] === undefined ? [1970, 1, 1] : n;
  const [h, mi, sec] = n.slice(3);
  const t = new Date(Date.UTC(2000, mo - 1, d, h, mi, sec, +((m[7] || '0').padEnd(3, '0').slice(0, 3)))); t.setUTCFullYear(y, mo - 1, d);
  if (t.getUTCMonth() !== mo - 1 || t.getUTCDate() !== d || h > 23 || mi > 59 || sec > 59) return null;   // 30 February, 25:00
  const off = /^[+-]/.test(m[8] || '') ? (m[8][0] === '-' ? -1 : 1) * (+m[8].slice(1, 3) * 60 + +m[8].slice(-2)) : 0;
  return { y, mo: mo - 1, d, h, mi, s: sec, day: t.getUTCDay(), iso: () => new Date(t.getTime() - off * 60000).toISOString() };
}
// A date or time in a Unicode date pattern (the tokens the catalog lists; text in single quotes is literal), or `ISO`.
export function formatDate(value, format) {
  const f = dateFields(value);
  if (!f) return '';
  if (format === 'ISO') return f.iso();
  const day = f.day !== undefined ? f.day : new Date(f.y, f.mo, f.d).getDay();
  const tok = {
    yyyy: () => String(f.y).padStart(4, '0'), yy: () => two(f.y % 100), y: () => String(f.y),
    MMMM: () => MONTHS[f.mo], MMM: () => MONTHS[f.mo].slice(0, 3), MM: () => two(f.mo + 1), M: () => String(f.mo + 1),
    dd: () => two(f.d), d: () => String(f.d), EEEE: () => DAYS[day], E: () => DAYS[day].slice(0, 3),
    HH: () => two(f.h), H: () => String(f.h), hh: () => two(f.h % 12 || 12), h: () => String(f.h % 12 || 12), mm: () => two(f.mi), m: () => String(f.mi),
    ss: () => two(f.s), s: () => String(f.s), a: () => (f.h < 12 ? 'AM' : 'PM'),
  };
  const same = { YYYY: 'yyyy', YY: 'yy', DD: 'dd', EEE: 'E', EE: 'E' };   // two spellings models mix up, and the short days
  return String(format || 'yyyy-MM-dd').slice(0, 200).replace(/''|'([^']*)'|y{4}|Y{4}|yy|YY|y|M{1,4}|dd|DD|d|E{1,4}|HH|H|hh|h|mm|m|ss|s|a/g, (m, lit) => (m === "''" ? "'" : lit !== undefined ? lit : tok[same[m] || m]()));
}

function numberFormat(value, { decimals, grouping, currency } = {}) {
  const n = toNum(value);
  if (Number.isNaN(n)) return '';
  const o = { useGrouping: grouping == null || toBool(grouping) };
  const d = toNum(decimals);
  if (!Number.isNaN(d)) { o.minimumFractionDigits = Math.round(Math.max(0, Math.min(20, d))); o.maximumFractionDigits = o.minimumFractionDigits; }
  if (currency) { o.style = 'currency'; o.currency = String(currency).toUpperCase(); }
  try { return new Intl.NumberFormat(undefined, o).format(n); } catch { return String(n); }
}

// ------------------------------------------------------------------------------------------------- the catalog's functions
const verdict = (ok) => ({ valid: ok });
const inRange = (n, a) => !Number.isNaN(n) && (a.min == null || n >= toNum(a.min)) && (a.max == null || n <= toNum(a.max));
const logic = (a, f) => (Array.isArray(a.values) && a.values.length > 1 ? f(a.values) : faulted('and/or need a list of at least two values'));
// Each gets its arguments already resolved (formatString resolves its own placeholders).
const FUNCTIONS = {
  required: (a) => verdict(!(a.value == null || a.value === '' || (Array.isArray(a.value) && !a.value.length))),
  email: (a) => verdict(/^[^\s@]{1,256}@[^\s@.]+(?:\.[^\s@.]+)*\.[^\s@.]{2,}$/.test(toText(a.value).slice(0, 4096))),
  regex: (a) => {
    const hit = regexTest(a.pattern, toText(a.value));
    return hit === undefined ? faulted('the pattern is not allowed (too long, not valid, or too slow to match)') : verdict(hit);
  },
  length: (a) => verdict(inRange(Array.isArray(a.value) ? a.value.length : [...toText(a.value)].length, a)),
  numeric: (a) => verdict(inRange(toNum(a.value), a)),
  and: (a) => logic(a, (v) => v.every(toBool)),
  or: (a) => logic(a, (v) => v.some(toBool)),
  not: (a) => !toBool(a.value),
  formatNumber: (a) => numberFormat(a.value, a),
  formatCurrency: (a) => numberFormat(a.value, { ...a, currency: toText(a.currency) || 'USD' }),
  formatDate: (a) => formatDate(a.value, toText(a.format)),
  pluralize: (a) => {
    const n = toNum(a.value);
    if (Number.isNaN(n)) return toText(a.other);
    let kind = own(['zero', 'one', 'two'], n);   // an exact 0, 1 or 2 first, then the language's own rule
    if (!kind || a[kind] == null) { try { kind = new Intl.PluralRules().select(n); } catch { kind = n === 1 ? 'one' : 'other'; } }
    return toText(a[kind] != null ? a[kind] : a.other);
  },
};
// The arguments of each function: the ones it needs, then the ones it may have.
export const ARGS = {
  required: ['value'], email: ['value'], regex: ['value', 'pattern'], length: ['value', '?', 'min', 'max'], numeric: ['value', '?', 'min', 'max'],
  and: ['values'], or: ['values'], not: ['value'], formatNumber: ['value', '?', 'decimals', 'grouping'], formatCurrency: ['value', 'currency', '?', 'decimals', 'grouping'],
  formatDate: ['value', 'format'], pluralize: ['value', 'other', '?', 'zero', 'one', 'two', 'few', 'many'], formatString: ['value'], openUrl: ['url'], '@index': ['?', 'offset'],
};
export const FUNCTION_NAMES = Object.keys(ARGS);

export function callFunction(name, args, ctx, depth = 0) {
  if (!start(depth)) return undefined;
  if (name === '@index') {
    if (ctx.index === undefined) return faulted('@index works only inside a template');
    const off = toNum(resolve(isObj(args) ? args.offset : undefined, ctx, depth + 1));
    return ctx.index + (Number.isNaN(off) ? 0 : off);
  }
  if (!own(ARGS, name)) return faulted(`there is no function "${String(name).slice(0, 60)}"`);
  const a = {};
  for (const k of ARGS[name]) { const v = own(args, k); if (v !== undefined) a[k] = resolve(v, ctx, depth + 1); }
  if (name === 'formatString') return formatString(toText(a.value), ctx, depth + 1);
  if (name === 'openUrl') return ctx.action ? { openUrl: toText(a.url) } : undefined;   // only from a user gesture
  return FUNCTIONS[name](a);
}

// ------------------------------------------------------------------------------------------------- text templates
// `${...}` holds a data path (`/a/b`, `name`), a literal ('text', 1.5, true, null) or a call with named arguments
// (`formatDate(value: /when, format: 'MMM d')`); `\${` is a literal `${`. Returns the parts: texts and literals as they
// are, `{"@path"}` and `{"@call"}` objects for the rest. Throws a Fault that says what is wrong.
export function parseTemplate(text) {
  const src = String(text); const parts = []; let i = 0, lit = '';
  const bad = (why) => { throw new Fault('EXPRESSION_ERROR', `The text template is not valid near "${src.slice(Math.max(0, i - 12), i + 12)}": ${why}.`); };
  const ws = () => { while (/\s/.test(src[i] || '')) i++; };
  const match = (re) => { re.lastIndex = i; const m = re.exec(src); if (m) i += m[0].length; return m && m[0]; };
  const value = (depth) => {
    if (depth > MAX_DEPTH) bad('it is nested too deep');
    ws();
    if (src.startsWith('${', i)) { i += 2; return inner(depth + 1); }
    const q = src[i];
    if (q === "'" || q === '"') {
      let out = ''; i++;
      while (src[i] !== q) {
        if (i >= src.length) bad('a quote is not closed');
        if (src[i] === '\\') { i++; const c = src[i++] || ''; out += own({ n: '\n', t: '\t', r: '\r' }, c) || c; } else out += src[i++];
      }
      i++;
      return out;
    }
    const num = match(/[+-]?(?=\.?\d)[\d.]+(?:[eE][+-]?\d*)?/y);
    if (num) {
      if (!/^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$/.test(num)) bad(`"${num}" is not a number`);
      return Number.isFinite(+num) ? +num || 0 : bad('the number is out of range');
    }
    const word = match(/[\p{XID_Continue}@/.~-]+/yu);
    if (!word) return bad('a path, a value or a function is missing');
    const at = i; ws();
    if (src[i] !== '(') { i = at; if (word.includes('@')) bad('a path holds an "@"'); return word === 'true' ? true : word === 'false' ? false : word === 'null' ? null : { '@path': word }; }
    if (word !== '@index' && !ID_OK.test(word)) bad(`"${word}" is not a function name`);
    i++;
    const args = {};
    for (ws(); src[i] !== ')'; ws()) {
      const name = match(/[\p{XID_Start}_][\p{XID_Continue}]*/yu); ws();
      if (!name || src[i] !== ':') bad('an argument is written name: value');
      i++;
      const v = value(depth + 1);
      if (!FORBIDDEN.has(name)) args[name] = v;
      ws();
      if (src[i] === ',') i++; else if (src[i] !== ')') bad('a comma or ")" is missing after an argument');
    }
    i++;
    return { '@call': word, args };
  };
  const inner = (depth) => { const v = value(depth); ws(); if (src[i] !== '}') bad(i >= src.length ? 'a "${" is not closed' : 'unexpected characters'); i++; return v; };
  while (i < src.length) {
    if (src.startsWith('\\${', i)) { lit += '${'; i += 3; continue; }
    if (!src.startsWith('${', i)) { lit += src[i++]; continue; }
    i += 2;
    const v = inner(1);
    if (typeof v === 'string') { lit += v; continue; }
    if (v === null) continue;
    if (lit) parts.push(lit);
    lit = ''; parts.push(v);
  }
  if (lit) parts.push(lit);
  return parts;
}
// The text of a template; one that cannot be read is shown as it was written.
export function formatString(text, ctx, depth = 0) {
  if (!start(depth)) return '';
  const src = String(text);
  if (!src.includes('${')) return src;
  let parts;
  try { parts = parseTemplate(src); } catch (e) { faulted(e.message); return src; }
  let out = '';
  for (const p of parts) { out += toText(isObj(p) ? resolve(p, ctx, depth + 1) : p); if (out.length > MAX_TEXT) return out.slice(0, MAX_TEXT); }
  return out;
}

// ------------------------------------------------------------------------------------------------- addresses
// A URL the page may load or open, or ''. The protocol's baseline: an absolute http(s) address with a plain host (no user
// name, no odd spelling of an IP address, no spaces, control characters or backslashes), base64 image/audio/video data
// (not SVG) where `data:` is allowed, mailto and tel where those are. Stricter than the protocol in one point: a relative
// address is refused, because here it would reach the engine's own server.
export function safeUrl(url, schemes = ['http:', 'https:']) {
  const u = String(url == null ? '' : url);
  if (!u || /[\s\p{Cc}\p{Cf}\\]/u.test(u)) return '';
  const m = /^([a-z][a-z0-9+.-]*):/i.exec(u); const scheme = m && `${m[1].toLowerCase()}:`;
  if (!scheme || !schemes.includes(scheme)) return '';
  if (scheme === 'data:') return /^data:(image|audio|video)\/(?!svg)[a-z0-9.+-]+;base64,[a-z0-9+/=]+$/i.test(u) ? u : '';
  if (scheme === 'mailto:' || scheme === 'tel:') return u.length > m[0].length ? u : '';
  const a = /^https?:\/\/([^/?#]+)/i.exec(u);
  const h = a && /^(\[[0-9a-f:.]+\]|[a-z0-9._~!$&'()*+,;=-]+)(?::(0|[1-9]\d{0,4}))?$/i.exec(a[1]);
  if (!h || +(h[2] || 0) > 65535) return '';
  if (h[1][0] !== '[') {
    const labels = h[1].replace(/\.$/, '').split('.');
    if (labels.some((l) => !l)) return '';
    if (/^(\d+|0x[0-9a-f]*)$/i.test(labels[labels.length - 1]) && !(labels.length === 4 && labels.every((l) => /^(0|[1-9]\d{0,2})$/.test(l) && +l < 256))) return '';
  }
  try { return new URL(u).username ? '' : u; } catch { return ''; }
}
