// Checks A2UI messages against the protocol's own JSON schemas (third_party/a2ui-spec, test data only): a small
// validator for the part of JSON Schema those files use, and the composition of the wire schemas with the basic catalog.
import { readFileSync } from 'node:fs';

const DIR = new URL('../../third_party/a2ui-spec/', import.meta.url);
export const official = (name) => JSON.parse(readFileSync(new URL(name, DIR), 'utf8'));
const FILES = {};
const file = (name) => (FILES[name] ??= official(`schema/${name}`));

const typeOf = (v) => (v === null ? 'null' : Array.isArray(v) ? 'array' : Number.isInteger(v) ? 'integer' : typeof v);
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
function follow(ref, from) {
  const [f, path] = ref.split('#');
  const name = f ? f.split('/').pop() : from;
  let node = file(name);
  for (const k of (path || '').split('/').filter(Boolean)) node = node[k];
  return [node, name];
}
// the property names a schema (and what it is composed of) declares
function declared(s, from, out = new Set()) {
  for (const k of Object.keys(s.properties || {})) out.add(k);
  for (const x of s.allOf || []) declared(x, from, out);
  if (s.$ref) { const [t, n] = follow(s.$ref, from); declared(t, n, out); }
  return out;
}
export function check(v, s, from, at = '') {
  const errs = [];
  const sub = (x, sch, p = at) => errs.push(...check(x, sch, from, p));
  if (s.$ref) { const [t, n] = follow(s.$ref, from); errs.push(...check(v, t, n, at)); }
  const t = typeOf(v);
  if (s.type) { const want = [].concat(s.type); if (!want.includes(t) && !(t === 'integer' && want.includes('number'))) return [...errs, `${at || '/'}: ${t}, not ${want}`]; }
  if ('const' in s && !same(v, s.const)) errs.push(`${at}: not ${JSON.stringify(s.const)}`);
  if (s.enum && !s.enum.some((x) => same(x, v))) errs.push(`${at}: ${JSON.stringify(v)} is not one of the listed values`);
  if (t === 'string' && s.pattern && !new RegExp(s.pattern, 'u').test(v)) errs.push(`${at}: "${v}" does not match ${s.pattern}`);
  if (typeof v === 'number' && s.minimum != null && v < s.minimum) errs.push(`${at}: below ${s.minimum}`);
  if (t === 'array') {
    if (s.minItems && v.length < s.minItems) errs.push(`${at}: fewer than ${s.minItems} entries`);
    if (s.items) v.forEach((x, i) => sub(x, s.items, `${at}/${i}`));
  }
  if (t === 'object') {
    const keys = Object.keys(v);
    for (const k of s.required || []) if (!(k in v)) errs.push(`${at}: needs "${k}"`);
    if (s.minProperties && keys.length < s.minProperties) errs.push(`${at}: too few properties`);
    if (s.maxProperties && keys.length > s.maxProperties) errs.push(`${at}: too many properties`);
    for (const [k, x] of Object.entries(s.properties || {})) if (k in v) sub(v[k], x, `${at}/${k}`);
    if (s.propertyNames) for (const k of keys) sub(k, s.propertyNames, `${at}/${k}`);
    const extra = s.unevaluatedProperties === false ? false : s.additionalProperties;
    if (extra === false || typeof extra === 'object') {
      const known = s.unevaluatedProperties === false ? declared(s, from) : new Set(Object.keys(s.properties || {}));
      const pats = Object.keys(s.patternProperties || {}).map((p) => new RegExp(p, 'u'));
      for (const k of keys) if (!known.has(k) && !pats.some((p) => p.test(k))) { if (extra === false) errs.push(`${at}: "${k}" is not a known property`); else sub(v[k], extra, `${at}/${k}`); }
    }
  }
  const pass = (x) => !check(v, x, from, at).length;
  for (const x of s.allOf || []) sub(v, x);
  if (s.anyOf && !s.anyOf.some(pass)) errs.push(`${at}: none of the allowed forms`);
  if (s.oneOf) { const n = s.oneOf.filter(pass).length; if (n !== 1) errs.push(`${at}: ${n ? 'more than one' : 'none'} of the allowed forms`); }
  if (s.not && pass(s.not)) errs.push(`${at}: a form that is not allowed`);
  if (s.if && s.then && pass(s.if)) sub(v, s.then);
  return errs;
}

// every function call inside a value, checked against the catalog's definition of that function
function calls(v, at, errs) {
  if (Array.isArray(v)) { v.forEach((x, i) => calls(x, `${at}/${i}`, errs)); return; }
  if (!v || typeof v !== 'object') return;
  if (typeof v['@call'] === 'string' && v['@call'] !== '@index') {
    const f = file('catalog.json').functions[v['@call']];
    if (f) errs.push(...check(v, f, 'catalog.json', at)); else errs.push(`${at}: the catalog has no function "${v['@call']}"`);
  }
  for (const [k, x] of Object.entries(v)) calls(x, `${at}/${k}`, errs);
}
// What the schemas say about one agent-to-renderer message written for the basic catalog ([] = valid).
export function checkMessage(m) {
  const errs = check(m, file('agent_to_renderer.json'), 'agent_to_renderer.json');
  if (errs.length && m && typeof m === 'object') {   // the envelope is a "one of": name the fault of the form that was meant
    const kind = ['CreateSurface', 'UpdateComponents', 'UpdateDataModel', 'DeleteSurface'].find((k) => m[k[0].toLowerCase() + k.slice(1)]);
    if (kind) errs.splice(0, errs.length, ...check(m, file('agent_to_renderer.json').$defs[`${kind}Message`], 'agent_to_renderer.json'));
  }
  const body = m && (m.createSurface || m.updateComponents);
  for (const [i, c] of (body && Array.isArray(body.components) ? body.components : []).entries()) {
    const def = c && file('catalog.json').components[c.component];
    if (!def) { errs.push(`/components/${i}: the catalog has no component "${c && c.component}"`); continue; }
    errs.push(...check(c, def, 'catalog.json', `/components/${i}`));
    calls(c, `/components/${i}`, errs);
  }
  return errs;
}
export const checkAnswer = (m) => check(m, file('renderer_to_agent.json'), 'renderer_to_agent.json');
export const checkAgainst = (v, name) => check(v, file(name), name);
