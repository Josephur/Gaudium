// Unit tests of the ghost-draft client core (no DOM): node --test ui/test/
import test from 'node:test';
import assert from 'node:assert/strict';
import * as G from '../js/lib/ghost.js';
import { newSegment, applyChunk } from '../js/lib/stream.js';
import { buildBody } from '../js/lib/api.js';

const props = { ghost_drafts: { enabled: true } };
const chunk = (o) => JSON.stringify({ id: 'c1', object: 'chat.completion.chunk', ...o });
const delta = (content, ghost) => chunk({ choices: [{ index: 0, delta: { content }, finish_reason: null }], ...(ghost ? { gaudium_ghost: ghost } : {}) });

test('offered only when /props says so, wanted unless turned off', () => {
  assert.equal(G.ghostOffered(null), false);
  assert.equal(G.ghostOffered({}), false);
  assert.equal(G.ghostOffered({ ghost_drafts: { enabled: false } }), false);
  assert.equal(G.ghostOffered(props), true);
  assert.equal(G.ghostWanted(props, {}), true);
  assert.equal(G.ghostWanted(props, { ghost: false }), false);
  assert.equal(G.ghostWanted({}, { ghost: true }), false);
});

test('a request asks only when the settings say true', () => {
  assert.equal(buildBody([], { thinking: 'on', ghost: true }).gaudium_ghost, true);
  assert.equal('gaudium_ghost' in buildBody([], { thinking: 'on', ghost: false }), false);
  assert.equal('gaudium_ghost' in buildBody([], { thinking: 'on' }), false);
});

test('drafts show, then split into kept text and a fading tail when their step lands', () => {
  const seg = newSegment();
  applyChunk(seg, delta('The'), 0);
  // a ghost-only chunk (no choices): the drafts of the step running now
  let r = applyChunk(seg, chunk({ choices: [], gaudium_ghost: { draft: { width: 4, tokens: [' cat', ' sat', ' on', ' a'] } } }), 10);
  assert.equal(r.ghost, true);
  assert.equal(r.changed, false);
  assert.deepEqual(seg.ghost.draft.tokens, [' cat', ' sat', ' on', ' a']);
  assert.equal(G.ghostTail(seg.ghost, 12), '<span class="ghost" title="Drafts the step running now verifies"> cat sat on a</span>');
  // the step kept two drafts (and its bonus token): their text is in the delta; the other two fade; the next drafts show
  r = applyChunk(seg, delta(' cat sat in', { settle: { solid: 2, faded: 2 }, draft: { width: 4, tokens: [' the', ' sun'] } }), 30);
  assert.equal(seg.content, 'The cat sat in');
  assert.equal(seg.ghost.fade.text, ' on a');
  assert.deepEqual(seg.ghost.draft.tokens, [' the', ' sun']);
  const tail = G.ghostTail(seg.ghost, 130);
  assert.match(tail, /^<span class="ghost-fade" style="animation-delay:-100ms"> on a<\/span><span class="ghost"[^>]*> the sun<\/span>$/);
  // the fade is gone once it ran its course
  assert.equal(G.ghostTail(seg.ghost, 30 + G.FADE_MS).includes('ghost-fade'), false);
  assert.deepEqual(G.ghostStats(seg.ghost), { steps: 1, shown: 4, solid: 2, faded: 2, rate: 0.5, perStep: 2 });
  // the last step kept everything: nothing fades, nothing new
  applyChunk(seg, delta(' the sun.', { settle: { solid: 2, faded: 0 } }), 50);
  assert.equal(seg.ghost.fade, null);
  assert.equal(seg.ghost.draft, null);
  assert.equal(G.ghostTail(seg.ghost, 51), '');
  assert.deepEqual(G.ghostSnapshot(seg.ghost), { steps: 2, shown: 6, solid: 4, faded: 2 });
});

test('a malformed member changes nothing it cannot read, and a settle never takes more than was shown', () => {
  const seg = newSegment();
  assert.equal(G.applyGhost(seg, null), false);
  assert.equal(G.applyGhost(seg, 'x'), false);
  G.applyGhost(seg, { draft: { tokens: ['a', 2, 'b'] } }, 0);
  assert.deepEqual(seg.ghost.draft.tokens, ['a', 'b']);
  G.applyGhost(seg, { settle: { solid: 9, faded: 9 } }, 1);
  assert.deepEqual(G.ghostStats(seg.ghost), { steps: 1, shown: 2, solid: 2, faded: 0, rate: 1, perStep: 2 });
  // a settle with no draft shown is ignored
  G.applyGhost(seg, { settle: { solid: 1, faded: 1 } }, 2);
  assert.equal(seg.ghost.steps, 1);
});

test('ghost text is escaped', () => {
  const g = G.newGhost();
  G.applyGhost({ ghost: g }, { draft: { tokens: ['<b>', '&'] } });
  assert.equal(G.ghostTail(g), '<span class="ghost" title="Drafts the step running now verifies">&lt;b&gt;&amp;</span>');
});

test('the ghost continues the last block of the rendered text', () => {
  const t = '<span class="ghost">x</span>';
  assert.equal(G.injectGhost('<p>a</p>\n', t), `<p>a${t}</p>\n`);
  assert.equal(G.injectGhost('<p>a</p>\n<p>b</p>\n', t), `<p>a</p>\n<p>b${t}</p>\n`);
  assert.equal(G.injectGhost('<ul>\n<li>a</li>\n</ul>\n', t), `<ul>\n<li>a${t}</li>\n</ul>\n`);
  assert.equal(G.injectGhost('<pre><code class="language-py">x = 1\n</code></pre>\n', t), `<pre><code class="language-py">x = 1\n${t}</code></pre>\n`);
  assert.equal(G.injectGhost('<h2>Title</h2>', t), `<h2>Title${t}</h2>`);
  assert.equal(G.injectGhost('<hr>', t), `<hr><p>${t}</p>`);
  assert.equal(G.injectGhost('', t), `<p>${t}</p>`);
  assert.equal(G.injectGhost('<p>a</p>', ''), '<p>a</p>');
});

test('the readout of a reply sums its passes', () => {
  assert.equal(G.sumGhostStats([null, undefined]), null);
  const s = G.sumGhostStats([{ steps: 2, shown: 10, solid: 6, faded: 4 }, null, { steps: 1, shown: 5, solid: 5, faded: 0 }]);
  assert.deepEqual(s, { steps: 3, shown: 15, solid: 11, faded: 4, rate: 11 / 15, perStep: 11 / 3 });
});

test('a stream without ghost members has no ghost', () => {
  const seg = newSegment();
  const r = applyChunk(seg, delta('hi'), 0);
  assert.equal(r.ghost, false);
  assert.equal(seg.ghost, null);
});
