import { test } from 'node:test';
import assert from 'node:assert/strict';
import { renderImage } from '../js/lib/images.js';

test('image request selects generation or editing and consumes progress and PNG', async () => {
  for (const files of [[], [new Blob(['pixels'])]]) {
    const steps = [];
    const url = await renderImage({ model: 'fast', prompt: 'sun', seed: 13 }, files,
      new AbortController().signal, (...s) => steps.push(s), async (route, req) => {
        assert.equal(route, files.length ? '/v1/images/edits' : '/v1/images/generations');
        if (files.length) assert.equal(req.body.get('image[]').size, 6);
        else assert.equal(JSON.parse(req.body).seed, 13);
        return new Response('data: {"type":"image.progress","step":1,"steps":8}\n\ndata: {"data":[{"b64_json":"QQ=="}]}\n\ndata: [DONE]\n\n');
      });
    assert.deepEqual(steps, [[1, 8]]);
    assert.equal(url, 'data:image/png;base64,QQ==');
  }
});
