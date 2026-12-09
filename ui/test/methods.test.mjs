import test from 'node:test';
import assert from 'node:assert/strict';
import { buildBody } from '../js/lib/api.js';
import { advertisedMethods, methodPickLabel, methodPlanFor, requestMethodSettings } from '../js/lib/methods.js';
import { methodInfo } from '../js/lib/stats.js';

const greedy = 'dflash2+mtpgate:1,3,7';
const methods = { greedy, sampled: '0' };

test('the picker keeps a gated DFlash2 ID whole and names its drafter once', () => {
  assert.deepEqual(advertisedMethods(methods, false), [greedy, '0']);
  assert.equal(methodInfo(greedy).label, 'DFlash2 + MTP gate');
  assert.equal(methodInfo(greedy).maxTok, 8);
  assert.deepEqual(advertisedMethods(methods, true), [greedy]);
  assert.deepEqual(advertisedMethods({ greedy, sampled: greedy }, false), [greedy]);
});

test('every offered method builds a request the engine accepts at its wire temperature', () => {
  for (const temperature of ['', 0, 0.7]) {
    const isGreedy = temperature === 0; // this model defaults to sampling
    for (const method of advertisedMethods(methods, isGreedy)) {
      const settings = { temperature, method };
      const plan = methodPlanFor(settings, methods, isGreedy);
      const body = buildBody([], requestMethodSettings(settings, plan));
      assert.equal(body.gaudium_method, body.temperature === 0 ? greedy : '0');
      if (method === greedy && temperature === '') assert.equal(body.temperature, 0);
      if (temperature !== '') assert.equal(body.temperature, temperature);
    }
  }
});

// The server's selectable list (docs/server.md 7.4): the engine default, the other method, and "0" (no speculation) when
// the drafter can be left out of a request.
test('a DSpine model lists its method and Off, at any temperature', () => {
  const ds = { greedy: 'ds-ap', sampled: 'ds-ap', selectable: ['ds-ap', '0'] };
  assert.deepEqual(advertisedMethods(ds, true), ['ds-ap', '0']);
  assert.deepEqual(advertisedMethods(ds, false), ['ds-ap', '0']);
  assert.equal(methodPickLabel('0'), 'Off (no speculation)');
  assert.equal(methodPickLabel('ds-ap'), 'DSpine adaptive');
  assert.match(methodInfo('0').label, /no speculation/);
});

test('a greedy-only DFlash2 model lists Off for greedy requests too, and its IDs stay whole', () => {
  const df = { greedy, sampled: '0', selectable: [greedy, '0'] };
  assert.deepEqual(advertisedMethods(df, true), [greedy, '0']);
  assert.deepEqual(advertisedMethods(df, false), [greedy, '0']);
  // a sampled-only ID is still not offered to a greedy request
  assert.deepEqual(advertisedMethods({ greedy: 'df7p', sampled: 'df-s', selectable: ['df7p', 'df-s', '0'] }, true), ['df7p', '0']);
  // an older server without the list: the greedy and sampled IDs as before
  assert.deepEqual(advertisedMethods({ greedy: 'ds-ap', sampled: 'ds-ap' }, true), ['ds-ap']);
  // no drafter: the plain decode alone (a badge, no picker)
  assert.deepEqual(advertisedMethods({ greedy: '0', sampled: '0', selectable: ['0'] }, true), ['0']);
});

test('Off is sent as gaudium_method "0" at the request\'s own temperature, never forced greedy', () => {
  const ds = { greedy: 'ds-ap', sampled: 'ds-ap', selectable: ['ds-ap', '0'] };
  for (const temperature of ['', 0, 0.7]) {
    const isGreedy = temperature === 0;
    const settings = { temperature, method: '0' };
    const plan = methodPlanFor(settings, ds, isGreedy);
    assert.equal(plan, null);
    const body = buildBody([], requestMethodSettings(settings, plan));
    assert.equal(body.gaudium_method, '0');
    if (temperature !== '') assert.equal(body.temperature, temperature);
    // also on a greedy-only drafter's model
    assert.equal(methodPlanFor(settings, { greedy, sampled: '0' }, isGreedy), null);
  }
});
