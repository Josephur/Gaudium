// A2UI against the protocol's own material (third_party/a2ui-spec, test data only): its conformance cases run on our
// implementation, its schemas check what we send and teach, its examples must draw. What we do differently on purpose is
// named in DIFFERENT, with the reason, and is checked to be still different.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import * as A from '../js/lib/a2ui.js';
import { official, checkMessage, checkAnswer, checkAgainst } from './a2ui-schema.mjs';

const CASES = official('cases.json');
const EXAMPLES = Object.entries(official('examples.json')).map(([name, e]) => [name, Array.isArray(e) ? e : e.messages]);
const DIFFERENT = {
  // a relative address would reach the engine's own server, and nothing the model writes may do that
  'images/a.png': 1, '/images/a.png': 1, '../images/a.png?v=2': 1, './a:b.png': 1,
  // the page has one catalog: a call that names another is reported and answered with the basic catalog's function
  test_evaluate_function_v10_unknown_catalog_id_errors: 1,
  // an argument that is text where a number belongs is reported (as a note) when the block is read, and still used
  test_evaluate_function_v10_format_number_rejects_string_decimals: 1,
};
const apply = (rt, msgs, key = `k${rt.log.length}`) => rt.applyBlock(key, JSON.stringify(msgs));
const same = (got, want, name) => {
  if (!own(DIFFERENT, name)) return assert.deepEqual(got ?? null, want ?? null, name);
  return assert.notDeepEqual(got ?? null, want ?? null, `${name} is listed as different but is not`);
};
const own = (o, k) => Object.prototype.hasOwnProperty.call(o, k);

test('the official functions cases', () => {
  let n = 0;
  for (const c of CASES.functions) {
    if (c.action !== 'evaluate_function') continue;
    n++;
    const r = A.callFunction(c.function, c.args, { data: c.dataModel || {}, scope: '' });
    if (c.expectError) same(r ?? 'fault', 'fault', c.name);
    else if (c.function === 'openUrl') assert.equal(r, undefined, c.name);   // it runs from a press only (checked below)
    else if (typeof c.expect === 'boolean') same(A.toBool(r), c.expect, c.name);
    else if (A.isObj(c.expect) && 'valid' in c.expect) same(r && r.valid, c.expect.valid, c.name);
    else same(r, c.expect, c.name);
  }
  assert.ok(n > 120);
});

test('the official text template cases', () => {
  const plain = (x) => (A.isObj(x) ? (own(x, 'path') ? { '@path': x.path } : { '@call': x.call, args: Object.fromEntries(Object.entries(x.args).map(([k, v]) => [k, plain(v)])) }) : x);
  for (const c of CASES.expressions) {
    if (c.action !== 'parse_expression_template') continue;
    if (c.expect_error) assert.throws(() => A.parseTemplate(c.input), { code: 'EXPRESSION_ERROR' }, c.name);
    else assert.deepEqual(A.parseTemplate(c.input), c.expect.map(plain), c.name);
  }
});

test('the official address cases', () => {
  for (const [context, url, want] of CASES.urls) same(A.safeUrl(url, context === 'media' ? ['http:', 'https:', 'data:'] : ['http:', 'https:', 'mailto:', 'tel:']) || null, want, url);
});

test('the official data model and path cases', () => {
  for (const c of CASES.data_model) {
    let d = structuredClone(c.initial);
    for (const s of c.steps) {
      const at = `${c.name} ${s.op} ${s.path}`;
      if (s.op === 'get') {
        const v = A.getAt(d, s.path);
        if (s.expect_absent || s.expect_error) assert.equal(v ?? null, null, at);
        if ('expect' in s) assert.deepEqual(v, s.expect, at);
        if (s.expect_type) assert.equal(Array.isArray(v) ? 'list' : typeof v, s.expect_type, at);
      } else {
        const was = JSON.stringify(d);
        const write = () => { d = A.setAt(d, s.path, s.op === 'delete' ? null : s.value); };
        if (s.expect_error) { assert.throws(write, { code: 'DATA_ERROR' }, at); assert.equal(JSON.stringify(d), was, `${at} changed the data`); } else write();
      }
    }
  }
  assert.equal({}.polluted, undefined);
  for (const c of CASES.paths) assert.equal(A.resolvePath(c.args.path, c.args.contextPath || ''), c.expect, c.name);
});

test('the official surface cases', () => {
  let looked = 0;
  for (const c of [...CASES.surfaces, ...CASES.functions, ...CASES.expressions].filter((x) => x.action === 'validate')) {
    const rt = new A.A2uiRuntime();
    const expect = (e) => {
      for (const [id, want] of Object.entries((e && e.surfaces) || {})) {
        const s = rt.surfaces.get(id); const ctx = { data: s.data, scope: '' };
        if (want.dataModel) { assert.deepEqual(s.data, want.dataModel, c.name); looked++; }
        for (const [cid, ok] of Object.entries(want.isValid || {})) { assert.equal(A.runChecks(s.components.get(cid), ctx).valid, ok, `${c.name} ${cid}`); looked++; }
        for (const [cid, list] of Object.entries(want.validationErrors || {})) { assert.deepEqual(A.runChecks(s.components.get(cid), ctx).messages, list, `${c.name} ${cid}`); looked++; }
      }
    };
    for (const step of c.steps) {
      const r = apply(rt, step.payload);
      if (step.expectError) { assert.ok(r.errors.length + r.notes.length, `${c.name}: nothing reported`); looked++; }
      expect(step.expect);
    }
    expect(c.expect);
  }
  assert.ok(looked > 30, `${looked}`);
});

test('the official message and error cases', () => {
  for (const c of [...CASES.messages, ...CASES.errors]) {
    const rt = new A.A2uiRuntime();
    const steps = c.steps || [{ messages: c.messages || c.payload, expectError: c.expectError, expect: c.expect }];
    for (const s of steps) {
      const r = apply(rt, s.messages || s.payload); const all = [...r.errors, ...r.notes];
      const want = s.expectError && s.expectError.rendererError;
      if (s.expectError) assert.ok(all.length, `${c.name}: nothing reported`);
      if (want && want.error) {
        const hit = all.find((e) => e.code === want.error.code && (want.error.surfaceId === undefined || e.surfaceId === want.error.surfaceId) && (want.error.functionCallId === undefined || e.functionCallId === want.error.functionCallId) && (!want.error.path || e.path.endsWith(want.error.path)));
        assert.ok(hit, `${c.name}: wanted ${JSON.stringify(want.error)}, got ${JSON.stringify(all)}`);
      }
      for (const e of all) assert.deepEqual(checkAnswer(A.errorMessage(e)), [], `${c.name}: ${JSON.stringify(A.errorMessage(e))}`);
      for (const [id, x] of Object.entries((s.expect && s.expect.surfaces) || {})) { assert.equal(rt.surfaces.has(id), x.exists, c.name); assert.deepEqual(r.errors, [], c.name); }
    }
  }
});

test('the official action cases', () => {
  for (const c of CASES.actions) {
    if (c.metadata || !c.actionPayload) continue;   // metadata an application adds: this page adds none
    const surface = { id: c.surfaceId, data: c.dataModel || {} }; const component = { id: c.sourceComponentId || 'b', action: c.actionPayload };
    const m = A.actionMessage(surface, component, { data: surface.data, scope: c.scope || '', index: c.scope ? 1 : undefined });
    if (!c.expectDispatched) { if (!(c.expectError && c.actionPayload.event && c.actionPayload.event.userMessage)) assert.equal(m, null, c.name); continue; }
    assert.equal(m.action.name, c.expectDispatched.name, c.name);
    if (c.expectDispatched.context) assert.deepEqual(m.action.context, c.expectDispatched.context, c.name);
    if (c.surfaceId) assert.deepEqual(checkAnswer(m), [], c.name);
  }
});

test('the official examples are read without a remark', () => {
  assert.ok(EXAMPLES.length > 40);
  for (const [name, msgs] of EXAMPLES) {
    assert.deepEqual(msgs.flatMap(checkMessage), [], `${name} against the schemas`);
    const r = apply(new A.A2uiRuntime(), msgs);
    assert.deepEqual([r.parseError, r.errors, r.notes], [null, [], []], name);
  }
});

// broken copies of the official examples: what the schemas refuse, our own check must remark on too
test('what the schemas refuse, the page remarks on', () => {
  let n = 0; const missed = new Set(), tried = new Set();
  for (const [name, msgs] of EXAMPLES) {
    msgs.forEach((m, mi) => {
      const list = (m.createSurface || m.updateComponents || {}).components || [];
      list.forEach((c, ci) => {
        for (const k of Object.keys(c)) {
          for (const swap of [undefined, 7, { nope: 1 }, [{}], '???', { '@nope': 1 }]) {
            const kind = `${c.component}.${k}=${JSON.stringify(swap)} for ${A.isObj(c[k]) ? Object.keys(c[k]) : typeof c[k]}`;
            if (tried.has(kind)) continue;
            tried.add(kind);
            const bad = structuredClone(msgs); const x = (bad[mi].createSurface || bad[mi].updateComponents).components[ci];
            if (swap === undefined) delete x[k]; else x[k] = swap;
            if (!checkMessage(bad[mi]).length) continue;
            const r = apply(new A.A2uiRuntime(), bad);
            if (!(r.errors.length + r.notes.length)) missed.add(`${c.component}.${k} = ${JSON.stringify(swap)}: ${checkMessage(bad[mi])}`);
            n++;
          }
        }
      });
    });
  }
  assert.deepEqual([...missed], []);
  assert.ok(n > 200, `${n}`);
});

test('the example the model is taught is valid A2UI', () => {
  const text = readFileSync(new URL('../../gaudium/src/server/a2ui_prompt.md', import.meta.url), 'utf8');
  const { messages } = A.parseBlock(A.splitContent(text.slice(text.lastIndexOf('## Example'))).find((p) => p.t === 'a2ui').raw);
  assert.deepEqual(messages.flatMap(checkMessage), []);
  const r = apply(new A.A2uiRuntime(), messages);
  assert.deepEqual([r.errors, r.notes], [[], []]);
  // every property and word the instructions name is one the catalog has
  const catalog = official('schema/catalog.json');
  for (const [, name, props] of text.matchAll(/`(\w+)` \{([^}\n]*)\}/g)) {
    const def = catalog.components[name] || catalog.functions[name];
    assert.ok(def, name);
    const all = JSON.stringify(def);
    for (const w of props.replace(/\[|\]/g, ' ').split(/[,:|{\s]+/).filter((w) => /\w/.test(w))) assert.ok(all.includes(`"${w.replace(/[*?]/g, '')}"`), `${name}: ${w}`);
  }
  for (const icon of A.ICON_NAMES) assert.ok(JSON.stringify(catalog.components.Icon).includes(`"${icon}"`), icon);
  assert.deepEqual(Object.keys(A.COMPONENTS).sort(), Object.keys(catalog.components).sort());
  assert.deepEqual(A.FUNCTION_NAMES.filter((f) => f !== '@index').sort(), Object.keys(catalog.functions).sort());
});

test('what this page declares and sends is valid A2UI', () => {
  assert.deepEqual(checkAgainst(A.gaudiumA2ui(), 'renderer_capabilities.json'), []);
  const s = { id: 's', data: { a: 1 }, sendDataModel: true };
  const m = A.actionMessage(s, { id: 'b', action: { event: { name: 'go', context: { x: { '@path': '/a' } } } } }, { data: s.data, scope: '' });
  assert.deepEqual(checkAnswer(m), []);
  assert.deepEqual(checkAgainst(m.action.metadata.extensions.gaudium_data_model, 'renderer_data_model.json'), []);
});
