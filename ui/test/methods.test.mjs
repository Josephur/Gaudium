import test from 'node:test';
import assert from 'node:assert/strict';
import { buildBody } from '../js/lib/api.js';
import { advertisedMethods, methodPlanFor, requestMethodSettings } from '../js/lib/methods.js';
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
