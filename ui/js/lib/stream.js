// Server-sent events and the chat-completion chunk reducer. Pure (no DOM): unit-tested in ui/test/.
//
// The wire format is OpenAI-compatible SSE: `data: <json>\n\n` lines ending in `data: [DONE]`, keep-alive
// comments `:\n\n`, an error after the stream started as `data: {"error": ...}`. Gaudium adds `gaudium` (the engine's
// per-request details: method, steps, accept sequence, switch step, prefix reuse) to the final chunk; nothing else changes.
import { tokenTextOf } from './xray.js';

import { applyGhost } from './ghost.js';
import { applyInsight } from './insight.js';

// Incremental SSE parser: feed() text in arbitrary pieces; onEvent({event, data, id}) per complete event.
export function createSSEParser(onEvent) {
  let buf = '';
  let ev = { event: 'message', data: [], id: null };
  const flush = () => {
    if (ev.data.length) onEvent({ event: ev.event, data: ev.data.join('\n'), id: ev.id });
    ev = { event: 'message', data: [], id: ev.id };
  };
  const line = (l) => {
    if (l === '') return flush();
    if (l[0] === ':') return;                       // comment / keep-alive
    const c = l.indexOf(':');
    const field = c < 0 ? l : l.slice(0, c);
    let value = c < 0 ? '' : l.slice(c + 1);
    if (value[0] === ' ') value = value.slice(1);
    if (field === 'data') ev.data.push(value);
    else if (field === 'event') ev.event = value;
    else if (field === 'id') ev.id = value;
  };
  return {
    feed(text) {
      buf += text;
      let i;
      while ((i = buf.search(/\r\n|\r|\n/)) >= 0) {
        const nl = buf[i] === '\r' && buf[i + 1] === '\n' ? 2 : 1;
        line(buf.slice(0, i));
        buf = buf.slice(i + nl);
      }
    },
    end() { if (buf) { line(buf); buf = ''; } flush(); },
  };
}

// A fresh accumulator for one streamed completion (one "segment" of an assistant turn).
export function newSegment() {
  return {
    reasoning: '', content: '', toolCalls: [], finish: null, timings: null, gaudium: null, usage: null,
    error: null, id: null, progress: null, samples: [], firstTokenAt: null, sentAt: null, startedAt: null, done: false,
    insight: null,   // readouts of the NIC-core features (lib/insight.js), when the request asked for them
    ghost: null,   // ghost drafts (lib/ghost.js), when the request asked for them
  };
}

// X-ray (lib/xray.js; only when the request asked for logprobs): each entry of `choices[0].logprobs.content`,
// matched in order with the text of the segment it produced. The reasoning's text comes before the answer's;
// an entry whose text is in neither (the end of the reasoning, tool-call markup) is a control token. The
// pieces of a character split over several tokens are joined by their bytes. Each matched token keeps `s`,
// where its text starts in its channel, and a fork cuts its prefix from the segment's own text there.
// `seg.tokens` and the cursor `seg.lpAt` exist only once logprobs arrived.
const utf8 = typeof TextDecoder !== 'undefined' ? new TextDecoder('utf-8', { fatal: true }) : null;
function wholeUtf8(bytes) {
  if (!utf8) return null;
  try { return utf8.decode(new Uint8Array(bytes)); } catch { return null; }
}
function addLogprobs(seg, entries) {
  const toks = seg.tokens || (seg.tokens = []);
  const at = seg.lpAt || (seg.lpAt = { reasoning: 0, content: 0, held: [], bytes: [] });
  // the channel whose text continues with `text` at its cursor (whitespace the server left out or put in
  // between is skipped); the cursor moves past it
  const take = (tok, text) => {
    for (const ch of ['reasoning', 'content']) {
      const all = seg[ch], from = at[ch];
      for (const t of new Set([text, text.trimStart()])) {
        if (!t) continue;
        const pad = (/^\s*/.exec(all.slice(from, from + 64)) || [''])[0].length;
        for (const skip of pad ? [0, pad] : [0]) {
          if (all.startsWith(t, from + skip)) { tok.ch = ch; tok.s = from; at[ch] = from + skip + t.length; return true; }
        }
      }
    }
    return false;
  };
  for (const e of entries) {
    if (!e || typeof e !== 'object') continue;
    const top = Array.isArray(e.top_logprobs)
      ? e.top_logprobs.map((a) => ({ t: tokenTextOf(a), lp: Number(a && a.logprob) })).filter((a) => Number.isFinite(a.lp))
      : [];
    const tok = { t: tokenTextOf(e), lp: Number(e.logprob), ch: 'control', top };
    toks.push(tok);
    const bytes = Array.isArray(e.bytes) && e.bytes.length ? e.bytes : null;
    const whole = bytes ? wholeUtf8(bytes) : tok.t;
    if (whole !== null && !at.held.length) { take(tok, whole); continue; }
    // a piece of a character: held until the pieces make whole UTF-8
    at.held.push(tok); at.bytes.push(...(bytes || []));
    const text = wholeUtf8(at.bytes);
    if (text !== null) {
      const first = at.held[0];
      if (take(first, text)) for (const h of at.held) { h.ch = first.ch; h.s = first.s; }
      at.held = []; at.bytes = [];
    } else if (at.held.length >= 4) { at.held = []; at.bytes = []; }   // not UTF-8: left as control tokens
  }
}

// Apply one SSE `data` payload to the segment of a reply with one answer (several: lib/answers.js). Returns the segment (mutated)
// and whether text changed. `now` = client clock in ms (performance.now()), used for TTFT and the live sample list.
export function applyChunk(seg, data, now = 0) {
  if (data === '[DONE]') { seg.done = true; return { seg, changed: false, done: true }; }
  let j;
  try { j = JSON.parse(data); } catch { return { seg, changed: false, bad: true }; }
  return applyEvent(seg, j, j.choices && j.choices[0], now);
}

// The stream is over: its tool calls as a list without gaps. A call whose first piece never came (the user stopped, the stream broke)
// leaves a hole in front of the later ones.
export function wholeCalls(seg) { seg.toolCalls = Object.values(seg.toolCalls); }

// Apply one event `j` to a segment. `ch`: the entry of its `choices` that belongs to this segment, if any.
export function applyEvent(seg, j, ch, now = 0) {
  if (j.error) { seg.error = { message: j.error.message || String(j.error), code: j.error.code, type: j.error.type }; return { seg, changed: true, error: true }; }
  let changed = false;
  if (seg.startedAt == null) seg.startedAt = now;   // the first chunk: the engine took the request (after any wait for the card)
  if (j.id && !seg.id) seg.id = j.id;
  if (j.prompt_progress) seg.progress = j.prompt_progress;
  if (ch) {
    const d = ch.delta || ch.message || {};
    if (typeof d.reasoning_content === 'string' && d.reasoning_content) { seg.reasoning += d.reasoning_content; changed = true; }
    if (typeof d.content === 'string' && d.content) { seg.content += d.content; changed = true; }
    if (Array.isArray(d.tool_calls)) {
      for (const tc of d.tool_calls) {
        const idx = typeof tc.index === 'number' ? tc.index : seg.toolCalls.length;
        let t = seg.toolCalls[idx];
        if (!t) t = seg.toolCalls[idx] = { id: '', name: '', arguments: '', status: 'streaming' };
        if (tc.id) t.id = tc.id;
        if (tc.function) {
          if (tc.function.name) t.name += t.name && t.name === tc.function.name ? '' : tc.function.name;
          if (typeof tc.function.arguments === 'string') t.arguments += tc.function.arguments;
          else if (tc.function.arguments && typeof tc.function.arguments === 'object') t.arguments += JSON.stringify(tc.function.arguments);
        }
      }
      changed = true;
    }
    if (ch.logprobs && Array.isArray(ch.logprobs.content)) addLogprobs(seg, ch.logprobs.content);   // X-ray (lib/xray.js)
    if (ch.finish_reason) seg.finish = ch.finish_reason;
  }
  if (changed && seg.firstTokenAt == null) seg.firstTokenAt = now;
  if (j.timings) {
    seg.timings = j.timings;
    seg.samples.push(sampleOf(j.timings, now));
  }
  if (j.gaudium) seg.gaudium = j.gaudium;
  if (j.usage) seg.usage = j.usage;
  const insight = j.gaudium_insight ? applyInsight(seg, j.gaudium_insight) : false;
  // (after the chunk's text: a settled draft's kept pieces are in this chunk's delta)
  const ghost = j.gaudium_ghost ? applyGhost(seg, j.gaudium_ghost, now) : false;
  return { seg, changed, insight, ghost };
}

// The line under a finished reply that did not end by itself ('' when it did, or has no ending yet): stopped by the user, stopped at
// the token limit, or cut by the server's repetition guard. A cut reply ends as one that ran out of tokens; its details
// (gaudium.loop_guard) say that the guard ended it and how long the repeated passage was.
export function endNotice(g, summary = false) {
  if (!g) return '';
  if (g.finish === 'cancelled') return summary ? 'Stopped: this summary is not used; the requests send the whole conversation.' : 'Stopped.';
  // (a cut reply that already holds tool calls ends with 'tool_calls', as any reply that ran out of tokens does)
  const lg = g.gaudium && g.gaudium.loop_guard;
  if (lg && lg.cut) {
    const what = lg.period === 1 ? 'the same token' : `the same ${lg.period}-token passage`;
    return `Stopped by the repetition guard: the ${summary ? 'summary' : 'reply'} kept repeating ${what} (${lg.repeated_tokens} tokens of repeats).`
      + (summary ? ' It is used as it is.' : ' Ask again, or regenerate, for a fresh attempt.');
  }
  if (g.finish !== 'length') return '';
  return summary ? 'The summary reached its token budget and is used as it is.' : 'Stopped at the token limit.';
}

export function sampleOf(t, now) {
  return {
    // launches: null when the chunk carries no launch count (no bar is drawn from it)
    t: now, n: t.predicted_n || 0, ms: t.predicted_ms || 0, launches: t.launches == null ? null : t.launches,
    drafts: t.draft_n || 0, acc: t.draft_n_accepted || 0, prompt_n: t.prompt_n || 0, prompt_ms: t.prompt_ms || 0, cache_n: t.cache_n || 0,
  };
}

// Tool-call arguments: the model's JSON string (complete once the stream ends). Returns {value, ok}.
export function parseArgs(s) {
  if (!s || !s.trim()) return { value: {}, ok: true };
  try { return { value: JSON.parse(s), ok: true }; } catch { return { value: s, ok: false }; }
}

// Read a fetch Response body as SSE, calling onData(dataString) per event; resolves when the stream ends.
export async function readSSE(response, onData, signal) {
  const reader = response.body.getReader();
  const dec = new TextDecoder();
  const p = createSSEParser((e) => onData(e.data, e));
  try {
    for (;;) {
      if (signal && signal.aborted) break;
      const { value, done } = await reader.read();
      if (done) break;
      p.feed(dec.decode(value, { stream: true }));
    }
    p.feed(dec.decode());
    p.end();
  } finally {
    try { reader.releaseLock(); } catch { /* already released */ }
  }
}
