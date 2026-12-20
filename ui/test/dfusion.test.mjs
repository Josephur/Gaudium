import test from 'node:test';
import assert from 'node:assert/strict';
import { labelCheck, toggleMode, percent, phase, releaseNotice } from '../js/lib/dfusion.js';
import { methodInfo } from '../js/lib/stats.js';
import { getDFusion, setDFusion, setApiKey } from '../js/lib/api.js';

test('each mode can be toggled without changing the remaining choices', () => {
  assert.equal(toggleMode('disabled', 'idle'), 'idle');
  assert.equal(toggleMode('paused', 'autonomous'), 'autonomous');
  assert.equal(toggleMode('idle,autonomous', 'passive'), 'passive,idle,autonomous');
  assert.equal(toggleMode('passive,idle,autonomous', 'idle'), 'passive,autonomous');
  assert.equal(toggleMode('passive', 'passive'), 'paused');
});
test('zero acceptance differs from an empty sample and the active mode overrides learning', () => {
  assert.equal(percent(null), '–');
  assert.equal(percent(0), '0%');
  assert.equal(percent(0.124), '12.4%');
  assert.equal(phase({ modes: 'disabled', phase: 'settled' }), 'Bypassed');
  assert.equal(phase({ modes: 'paused', phase: 'frozen' }), 'Frozen');
  assert.equal(phase({ modes: 'passive', phase: 'limited' }), 'Plateau reached');
  assert.equal(methodInfo('dfusion:7').maxTok, 8);
});
test('held-out label agreement counts unassigned cases and preserves the source', () => {
  const counts = { matched: 3, other: 1, unassigned: 2 };
  assert.equal(labelCheck(null), '');
  assert.equal(labelCheck({ ...counts, source: 'both' }),
    'Held-out labels from prompt and reply · 3/6 matched · 1 different · 2 unassigned');
  assert.match(labelCheck({ ...counts, source: 'prompts' }), /from prompt ·/);
  assert.match(labelCheck({ ...counts, source: 'synthetic' }), /from reply ·/);
});
test('warn when the idle policy can park the model before an autonomous lesson', () => {
  const info = { release_policy: '--idle-park', idle_release_s: 300,
    state: { modes: 'idle,autonomous', autonomous_after_s: 300 } };
  assert.match(releaseNotice(info), /may park before/);
  info.state.autonomous_after_s = 120;
  assert.match(releaseNotice(info), /120 s of quiet/);
  assert.equal(releaseNotice({ ...info, idle_release_s: 0 }), '');
  info.state.modes = 'idle';
  assert.equal(releaseNotice(info), '');
});
test('DFusion controls use the existing authenticated JSON API', async (t) => {
  const calls = [];
  t.mock.method(globalThis, 'fetch', async (url, opts) => {
    calls.push({ url, ...opts });
    return { ok: true, json: async () => ({ enabled: true }) };
  });
  t.after(() => setApiKey(''));
  setApiKey('local-test');
  assert.ok((await getDFusion()).enabled);
  await setDFusion('save');
  await setDFusion('modes', 'paused');
  assert.equal(calls[0].url, '/gaudium/dfusion');
  assert.equal(calls[1].method, 'POST');
  assert.equal(calls[2].headers.Authorization, 'Bearer local-test');
  assert.deepEqual(JSON.parse(calls[1].body), { action: 'save' });
  assert.deepEqual(JSON.parse(calls[2].body), { action: 'modes', value: 'paused' });
});

test('the panel sends independent mode changes and hides training controls on exports', async () => {
  // Resolve the same vendored modules as the UI import map. Inspect the
  // real Preact tree without a browser, test server or DOM dependency.
  const { register } = await import('node:module');
  const { readFile } = await import('node:fs/promises');
  const index = await readFile(new URL('../index.html', import.meta.url), 'utf8');
  const { imports } = JSON.parse(index.match(/<script type="importmap">([\s\S]*?)<\/script>/)[1]);
  const urls = Object.fromEntries(Object.entries(imports).map(([key, path]) =>
    [key, new URL('../..' + path, import.meta.url).href]));
  const loader = 'const urls = ' + JSON.stringify(urls) + ';' +
    'export function resolve(name, ctx, next) {' +
    'return Object.hasOwn(urls, name) ? {url: urls[name], shortCircuit: true} : next(name, ctx); }';
  register('data:text/javascript,' + encodeURIComponent(loader));
  const { DFusionControls } = await import('../js/ui/dfusion.js');
  const actions = [];
  function controls(state = {}, control = true) {
    const buttons = new Map();
    buttons.fields = new Map();
    buttons.text = [];
    const info = { enabled: true, model: 'local', control, state: {
      backend: 'seed', modes: 'passive,idle', lock: 'fixed', phase: 'learning',
      goals: [{ category: 'code', target: 0.8, validated: 0.82, speedup: 1.5 }],
      specializations: [], ...state,
    } };
    function visit(v) {
      if (Array.isArray(v)) return v.forEach(visit);
      if (typeof v === 'string') return buttons.text.push(v);
      if (!v?.props) return;
      if (typeof v.type === 'function') return visit(v.type(v.props));
      if (v.type === 'button') buttons.set(v.props.children, v.props);
      if (v.type === 'form' || v.type === 'select') buttons.fields.set(v.props.id || v.type, v.props);
      visit(v.props.children);
    }
    visit(DFusionControls({ info, act: (...args) => actions.push(args) }));
    return buttons;
  }
  const enabled = controls({ pending: true, rollback: true });
  enabled.get('autonomous').onClick();
  enabled.get('idle').onClick();
  enabled.get('Promote').onClick();
  assert.deepEqual(actions, [['modes', 'passive,idle,autonomous'], ['modes', 'passive'], ['promote']]);
  assert.equal(enabled.get('Roll back').disabled, false);
  assert.equal(controls({ rollback: true, rollback_rank_locked: true }).get('Roll back').disabled, true);
  assert.equal(enabled.get('Set goal').disabled, true);
  const teacher = controls({ teacher_only: true, pending: true, active_rank: 8, width: 7 });
  assert.ok(!teacher.has('Promote'));
  assert.equal(teacher.get('Discard trial').disabled, false);
  assert.equal(teacher.get('autonomous').disabled, false);
  assert.match(teacher.text.join(''), /Seed training only · K=0/);
  assert.match(teacher.text.join(''), /--parallel 1/);
  assert.doesNotMatch(teacher.text.join(''), /live proposals|K=7 validation/);
  const sparse = { category: 'code', target: 0.9, validated: null, candidate: null, candidate_speedup: 1.4 };
  const notice = controls({ goals: [sparse] }).text.join('');
  assert.match(notice, /Awaiting validation/);
  assert.match(notice, /Too few proposals/);
  assert.doesNotMatch(notice, /0% validated/);
  assert.doesNotMatch(controls({ goals: [{ ...sparse, candidate: 0 }] }).text.join(''), /Too few proposals/);
  const editable = controls();
  const submit = editable.fields.get('form').onSubmit;
  const field = { valueAsNumber: 35.5, setCustomValidity(text) { this.hint = text; }, reportValidity() {} };
  const event = { preventDefault() {}, currentTarget: { elements: { namedItem: () => field } } };
  submit(event);
  field.valueAsNumber = 0;
  submit(event);
  assert.match(field.hint, /above zero/);
  editable.fields.get('df-discovery').onChange({ target: { value: 'auto' } });
  assert.deepEqual(actions.slice(3), [['threshold', 'code=35.5%'], ['discovery', 'auto']]);
  assert.equal(controls({ read_only: true }).fields.size, 0);
  assert.equal(controls({ lock: 'frozen', pending: true }).get('Promote').disabled, true);
  assert.deepEqual([...controls({ read_only: true, lock: 'frozen' }).keys()], ['Infer only', 'Bypass']);
  assert.ok([...controls({}, false).values()].every((b) => b.disabled));
});
