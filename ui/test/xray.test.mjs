// Unit tests for Brain Scan X-Ray pure helpers, stream logprobs capture, fork tree branching, and API body wiring.
import test from 'node:test';
import assert from 'node:assert/strict';
import { tokenTextOf, tokenEntropy, segmentXraySummary, forkPrefixForToken, moeOverlaySummary } from '../js/lib/xray.js';
import { newSegment, applyChunk } from '../js/lib/stream.js';
import { newConversation, addChild, activePath, siblings, switchSibling, forkAssistant } from '../js/lib/tree.js';
import { buildBody } from '../js/lib/api.js';
import { DEFAULTS } from '../js/lib/settings.js';
import { modelDesc, requestSections } from '../js/lib/model.js';

test('tokenTextOf falls back to UTF-8 bytes when token text is empty', () => {
  assert.equal(tokenTextOf({ token: 'hello' }), 'hello');
  assert.equal(tokenTextOf({ token: '', bytes: [0x68, 0x69] }), 'hi');
  assert.equal(tokenTextOf(null), '');
});

test('tokenEntropy: greedy certainty gives ~0 bits; 2-way tie gives ~1 bit; deduplicates and orders alts', () => {
  const cert = tokenEntropy({ t: 'Yes', lp: 0, top: [{ t: 'Yes', lp: 0 }] });
  assert.ok(cert.hBits < 1e-6);
  assert.ok(cert.surprisalBits < 1e-6);
  assert.equal(cert.prob, 1);
  assert.equal(cert.alts.length, 1);
  assert.equal(cert.alts[0].chosen, true);

  const lnHalf = Math.log(0.5);
  const split = tokenEntropy({
    t: 'cat',
    lp: lnHalf,
    top: [{ t: 'dog', lp: lnHalf }, { t: 'cat', lp: lnHalf }],
  });
  assert.ok(Math.abs(split.hBits - 1) < 1e-6, `expected ~1 bit, got ${split.hBits}`);
  assert.ok(Math.abs(split.surprisalBits - 1) < 1e-6);
  assert.equal(split.alts.length, 2);
  assert.equal(split.alts.filter((a) => a.chosen).length, 1);

  // Tail probability contributes entropy when top_logprobs sums below 1
  const tail = tokenEntropy({
    t: 'alpha',
    lp: Math.log(0.4),
    top: [{ t: 'alpha', lp: Math.log(0.4) }, { t: 'beta', lp: Math.log(0.3) }],
  });
  // Exact 3-outcome (0.4, 0.3, 0.3 tail) has entropy > 1.5 bits
  assert.ok(tail.hBits > 1.5);
});

test('segmentXraySummary computes mean, peak, and hotCount (>= 0.75 bits)', () => {
  const lnHalf = Math.log(0.5);
  const tokens = [
    { t: 'The', lp: 0, top: [{ t: 'The', lp: 0 }] },
    { t: ' cat', lp: lnHalf, top: [{ t: ' cat', lp: lnHalf }, { t: ' dog', lp: lnHalf }] },
    { t: '.', lp: 0, top: [{ t: '.', lp: 0 }] },
  ];
  const s = segmentXraySummary(tokens);
  assert.equal(s.count, 3);
  assert.ok(Math.abs(s.meanEntropy - 1 / 3) < 1e-5);
  assert.ok(Math.abs(s.maxEntropy - 1) < 1e-5);
  assert.equal(s.hotCount, 1);
  assert.deepEqual(segmentXraySummary([]), { count: 0, meanEntropy: 0, maxEntropy: 0, hotCount: 0 });
});

test('forkPrefixForToken handles content vs reasoning and marks forked replacement token', () => {
  const tokens = [
    { t: 'Plan:', lp: -0.1, ch: 'reasoning', top: [] },
    { t: 'Hello', lp: -0.2, ch: 'content', top: [{ t: 'Hello', lp: -0.2 }, { t: 'Hi', lp: -1.5 }] },
    { t: ' world', lp: -0.5, ch: 'content', top: [{ t: ' world', lp: -0.5 }, { t: ' there', lp: -0.8 }] },
  ];

  // Reasoning token is not forkable via continue_final_message
  const rFork = forkPrefixForToken(tokens, 0, { t: 'Think:', lp: -0.5 });
  assert.equal(rFork.forkable, false);
  assert.equal(rFork.channel, 'reasoning');

  // Whitespace-only content replacement is rejected
  const wsFork = forkPrefixForToken(tokens, 1, { t: '   ', lp: -1.0 });
  assert.equal(wsFork.forkable, false);

  // Forking at token 2 with " there" keeps "Hello" + " there" and reasoning prefix
  const okFork = forkPrefixForToken(tokens, 2, { t: ' there', lp: -0.8 });
  assert.equal(okFork.forkable, true);
  assert.equal(okFork.channel, 'content');
  assert.equal(okFork.prefixReasoning, 'Plan:');
  assert.equal(okFork.prefixContent, 'Hello there');
  assert.equal(okFork.prefixTokens.length, 3);
  assert.equal(okFork.prefixTokens[2].forked, true);
  assert.equal(okFork.prefixTokens[2].t, ' there');
});

test('moeOverlaySummary reports MoE routing and hybrid cache stats when present', () => {
  assert.equal(moeOverlaySummary(modelDesc({ model_desc: { name: 'dense', layers: 32 } }), null), null);

  const desc = modelDesc({
    model_desc: {
      name: 'moe',
      layers: 48,
      moe: { experts: 128, top_k: 8, form: 'fused', placement: { mode: 'hybrid', card_gb: 32, host_gb: 16, layers: [[2, 128]] } },
    },
  });
  const sec = requestSections({
    moe: {
      steps: 10,
      host_rows: 45,
      boundaries: 20,
      boundary_ms: 6,
      promotions: 3,
      cache: { routed: 80, missed: 10, fills: 12, gate_waits: 1, evictions: 4 },
    },
  });
  const m = moeOverlaySummary(desc, sec);
  assert.equal(m.experts, 128);
  assert.equal(m.topK, 8);
  assert.ok(Math.abs(m.activePct - 6.25) < 1e-6);
  assert.equal(m.placementMode, 'hybrid');
  assert.equal(m.steps, 10);
  assert.equal(m.hostRowsPerStep, 4.5);
  assert.ok(m.cache);
  assert.equal(m.cache.hitRate, 0.875);
});

test('stream.applyChunk captures choices[0].logprobs.content across reasoning and content', () => {
  const seg = newSegment();
  applyChunk(seg, JSON.stringify({
    choices: [{
      delta: { reasoning_content: 'hmm' },
      logprobs: { content: [{ token: 'hmm', logprob: -0.3, top_logprobs: [{ token: 'hmm', logprob: -0.3 }] }] },
    }],
  }), 10);
  applyChunk(seg, JSON.stringify({
    choices: [{
      delta: { content: '42' },
      logprobs: { content: [{ token: '42', logprob: -0.1, top_logprobs: [{ token: '42', logprob: -0.1 }, { token: '43', logprob: -2.4 }] }] },
    }],
  }), 20);
  assert.equal(seg.reasoning, 'hmm');
  assert.equal(seg.content, '42');
  assert.equal(seg.tokens.length, 2);
  assert.equal(seg.tokens[0].ch, 'reasoning');
  assert.equal(seg.tokens[1].ch, 'content');
  assert.equal(seg.tokens[1].top.length, 2);
});

test('tree.forkAssistant creates sibling branch keeping prior segments and switching back works', () => {
  const { conv, messages: m0 } = newConversation(100);
  let m = addChild(m0, conv.root, { id: 'u1', role: 'user', created: 101, content: 'Count' });
  const priorSeg = { kind: 'text', content: '', toolCalls: [{ id: 'c1', name: 'tool', arguments: '{}', result: 'ok' }] };
  const mainSeg = { kind: 'text', content: 'Hello world', tokens: [{ t: 'Hello', lp: -0.1, ch: 'content', top: [] }] };
  m = addChild(m, 'u1', { id: 'a1', role: 'assistant', created: 102, segments: [priorSeg, mainSeg] });

  const forked = forkAssistant(m, 'a1', {
    prefixContent: 'Hello there',
    prefixReasoning: '',
    prefixTokens: [{ t: 'Hello', lp: -0.1, ch: 'content', top: [] }, { t: ' there', lp: -0.8, ch: 'content', top: [], forked: true }],
    altToken: ' there',
    segIndex: 1,
    now: 103,
  });
  const path = activePath(forked.messages, conv.root);
  assert.equal(path.length, 2);
  assert.equal(path[1].id, forked.id);
  assert.equal(path[1].segments.length, 1);
  assert.equal(path[1].fork.altToken, ' there');

  const sib = siblings(forked.messages, forked.id);
  assert.equal(sib.count, 2);
  assert.equal(sib.index, 1);
  const back = switchSibling(forked.messages, forked.id, -1);
  assert.equal(activePath(back, conv.root)[1].id, 'a1');
});

test('api.buildBody wires xray logprobs and fork continueFinal flags cleanly', () => {
  const sXray = { ...DEFAULTS, xray: true };
  const b1 = buildBody([{ role: 'user', content: 'hi' }], sXray, [], { supportsLogprobs: true });
  assert.equal(b1.logprobs, true);
  assert.equal(b1.top_logprobs, 5);
  const top = (xrayTop) => buildBody([{ role: 'user', content: 'hi' }], { ...sXray, xrayTop }).top_logprobs;
  assert.deepEqual(['', '1', 12, '20', '0', '21', '2.5', 'x'].map(top), [5, 1, 12, 20, 5, 5, 5, 5], 'a number the server does not take is not sent');
  assert.equal(b1.continue_final_message, undefined);

  const b2 = buildBody([{ role: 'user', content: 'hi' }], sXray, [], { supportsLogprobs: false });
  assert.equal(b2.logprobs, undefined);

  const b3 = buildBody([{ role: 'user', content: 'hi' }, { role: 'assistant', content: 'Hello there' }], sXray, [], { supportsLogprobs: true, continueFinal: true });
  assert.equal(b3.continue_final_message, true);
  assert.equal(b3.add_generation_prompt, false);
  assert.equal(b3.logprobs, true);
});

test('without logprobs a segment carries no X-ray fields (nothing stored changes without --xray)', () => {
  const seg = newSegment();
  assert.equal('tokens' in seg, false);
  applyChunk(seg, JSON.stringify({ choices: [{ delta: { reasoning_content: 'hmm' } }] }), 1);
  applyChunk(seg, JSON.stringify({ choices: [{ delta: { content: 'Hi' } }] }), 2);
  assert.equal('tokens' in seg, false);
  assert.equal('lpAt' in seg, false);
});

test('logprob entries are matched with the text they produced: control tokens, a launch across the end of the reasoning, split characters', () => {
  const seg = newSegment();
  const lp = (token, extra = {}) => ({ token, logprob: -0.1, top_logprobs: [{ token, logprob: -0.1 }], ...extra });
  // one launch: the reasoning's tail, the end of the reasoning (in neither text), stripped newlines, the answer's start
  applyChunk(seg, JSON.stringify({ choices: [{ delta: { reasoning_content: 'Think.' }, logprobs: { content: [lp('Think.')] } }] }), 1);
  applyChunk(seg, JSON.stringify({ choices: [{ delta: { reasoning_content: ' Done', content: 'Paris' },
    logprobs: { content: [lp(' Done'), lp('</think>'), lp('\n\n'), lp('Paris')] } }] }), 2);
  // a character split over two tokens (bytes are exact), then a whole token
  applyChunk(seg, JSON.stringify({ choices: [{ delta: { content: ' \u20ac5' },
    logprobs: { content: [lp(' \ufffd', { bytes: [32, 0xE2, 0x82] }), lp('\ufffd', { bytes: [0xAC] }), lp('5', { bytes: [53] })] } }] }), 3);
  assert.deepEqual(seg.tokens.map((t) => t.ch), ['reasoning', 'reasoning', 'control', 'control', 'content', 'content', 'content', 'content']);
  assert.deepEqual(seg.tokens.map((t) => t.s), [0, 6, undefined, undefined, 0, 5, 5, 7]);
  // a fork at "5" keeps the answer's own text before it, and the whole reasoning
  const texts = { content: seg.content, reasoning: seg.reasoning };
  const f = forkPrefixForToken(seg.tokens, 7, { t: '7', lp: -2 }, texts);
  assert.equal(f.forkable, true);
  assert.equal(f.prefixContent, 'Paris \u20ac7');
  assert.equal(f.prefixReasoning, 'Think. Done');
  assert.equal(f.prefixTokens[7].s, 7);
  // a control token does not fork
  assert.equal(forkPrefixForToken(seg.tokens, 2, { t: 'x', lp: -1 }, texts).forkable, false);
});

