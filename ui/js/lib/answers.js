// Several answers to one message (`n` of a chat request): the one stream of the server, told apart by `choices[].index`, and the
// branches the answers become. Pure (no DOM), unit-tested. Each answer has a segment of its own (lib/stream.js), so its text,
// reasoning, tool calls, end and numbers never mix with those of another one.
import { newSegment, applyEvent, wholeCalls } from './stream.js';
import { addChild, removeSubtree } from './tree.js';

export const MAX_ANSWERS = 64;   // no server takes more
// The most answers this server takes (/props `max_choices`, `--max-choices`), or null from an older one that does not say.
export const answersMax = (props) => (props && Number.isInteger(props.max_choices) && props.max_choices >= 1 ? props.max_choices : null);

// How many answers a request asks for, as the page can show them: a number the server refuses anyway counts as one.
export const answersIn = (body) => (Number.isInteger(body.n) && body.n > 1 && body.n <= MAX_ANSWERS ? body.n : 1);
export const newAnswers = (n) => Array.from({ length: n }, () => newSegment());

const isObj = (x) => !!x && typeof x === 'object' && !Array.isArray(x);
// what the details of the request (`gaudium`) say of all its answers; the rest is measured on the first generation alone
const SHARED = ['method', 'engine_method', 'queued_ms', 'draft_tokens', 'vision', 'ignored', 'method_fallback', 'sampling', 'mock', 'cut'];

// The last chunk's details, numbers and token counts as they are for answer `i` of `n`. The server writes them for the first
// generation and lists every answer beside them (docs/server.md 7.7); the answers of a greedy request share one generation.
// `streamed`: the numbers the answer's own chunks brought, if any. `finish`: how it ended, for one whose chunks did not say.
function endOf(j, i, n, streamed) {
  const { choices, n: _n, generations, ...details } = j.gaudium;
  const own = (Array.isArray(choices) ? choices : []).find((c) => isObj(c) && c.index === i) || null;
  const generation = i % (generations >= 1 ? generations : n), first = generation === 0;
  const g = { ...(first ? details : Object.fromEntries(SHARED.filter((k) => k in details).map((k) => [k, details[k]]))), generation };
  if (own && isObj(g.sampling)) g.sampling = { ...g.sampling, seed: own.seed ?? null };
  if (own && own.loop_guard) g.loop_guard = own.loop_guard;
  const out = { gaudium: g };
  if (first && j.timings) out.timings = j.timings;
  else if (own) out.timings = ownTimings(streamed || {}, { ...own, prompt: isObj(j.usage) ? j.usage.prompt_tokens : null });
  if (isObj(j.usage) && own) {
    out.usage = { ...j.usage, completion_tokens: own.completion_tokens, total_tokens: (j.usage.prompt_tokens || 0) + (own.completion_tokens || 0) };
    // The request reports cache hits for the first generation only. Other generations can reuse a different prefix.
    if (!first && isObj(j.usage.prompt_tokens_details)) {
      const counts = { ...j.usage.prompt_tokens_details };
      if (own.reused_tokens == null) delete counts.cached_tokens;
      else counts.cached_tokens = own.reused_tokens;
      out.usage.prompt_tokens_details = counts;
    }
  }
  return { event: out, finish: own && typeof own.finish_reason === 'string' ? own.finish_reason : null };
}
// The numbers of an answer that is not the first: the ones it streamed, brought to its end. Tokens after
// the last measurement leave the number of steps unknown: it is then not shown.
function ownTimings(t, own) {
  const n = own.completion_tokens, rate = own.decode_tok_s;
  return { ...t, ...(n != null ? { predicted_n: n, ...(n > (t.predicted_n || 0) ? { launches: null } : {}) } : {}), ...(rate > 0 && n > 1 ? { predicted_ms: (1000 * (n - 1)) / rate } : {}),
    ...(own.prompt_ms != null ? { prompt_ms: own.prompt_ms } : {}), ...(own.reused_tokens != null ? { cache_n: own.reused_tokens } : {}),
    ...(own.prompt != null ? { prompt_n: Math.max(0, own.prompt - (own.reused_tokens || 0)) } : {}),
    ...(own.draft_n != null ? { draft_n: own.draft_n, draft_n_accepted: own.draft_n_accepted || 0 } : {}) };
}

// Apply one SSE payload to the answers `segs`. Returns the numbers of the answers it changed. An event may carry one choice (as the
// server sends them), several, or none; a choice without an index is taken by its place, one outside the request is left out.
export function applyAnswers(segs, data, now = 0) {
  const n = segs.length, every = () => segs.map((_, i) => i);
  if (data === '[DONE]') { for (const s of segs) s.done = true; return every(); }
  let j;
  try { j = JSON.parse(data); } catch { return []; }
  if (!isObj(j)) return [];
  if (j.error) {   // it ends the request: every answer that has not ended is cut by it
    const open = every().filter((i) => !segs[i].finish);
    for (const i of open) applyEvent(segs[i], { error: j.error }, null, now);
    return open;
  }
  const touched = new Set();
  const give = (i, event, choice) => { applyEvent(segs[i], j.id ? { id: j.id, ...event } : event, choice, now); touched.add(i); };
  const list = [];
  if (Array.isArray(j.choices)) j.choices.forEach((c, at) => {
    const i = isObj(c) ? c.index ?? at : -1;
    if (Number.isInteger(i) && i >= 0 && i < n) list.push([i, c]);
  });
  const none = !(Array.isArray(j.choices) && j.choices.length);   // what a chunk without a choice measures is the first's
  const last = isObj(j.gaudium);
  list.forEach(([i, c], k) => give(i, { ...(j.prompt_progress ? { prompt_progress: j.prompt_progress } : {}), ...(k === 0 && !last && j.timings ? { timings: j.timings } : {}) }, c));
  if (none && j.prompt_progress) for (const i of every()) give(i, { prompt_progress: j.prompt_progress }, null);
  if (none && !last && j.timings) give(0, { timings: j.timings }, null);
  if (last) for (const i of every()) {
    const { event, finish } = endOf(j, i, n, segs[i].timings);
    give(i, event, null);
    if (finish && !segs[i].finish && !segs[i].error) segs[i].finish = finish;
  }
  // the live readouts follow the first answer, whichever answer's chunk brings them
  if (j.gaudium_insight) give(0, { gaudium_insight: j.gaudium_insight }, null);
  return [...touched];
}

const wrote = (g) => !!(g.content || g.reasoning || g.toolCalls.length);
// The stream is over: every answer gets its end. `aborted`: the user stopped it. `error`: what broke it. Returns whether there is
// more than one answer to show: not when the request failed or was stopped before any of them began.
export function endAnswers(segs, { aborted = false, error = null } = {}) {
  segs.forEach(wholeCalls);
  const came = segs.some((g) => wrote(g) || !!g.finish);
  for (const g of segs) {
    if (g.finish || g.error) continue;
    if (aborted) g.finish = 'cancelled';
    else g.error = error || { message: 'The stream ended before this answer was complete.', hint: 'The engine may have stopped; see “Engine & Model”.' };
  }
  return came;
}

// ------------------------------------------------------------------------------------------------- the branches
// The answers after the first as branches right behind it. What is shown stays.
export function addAnswers(messages, aid, nodes) {
  const parent = messages[aid].parent, { active } = messages[parent];
  let m = messages;
  for (const node of nodes) m = addChild(m, parent, node);
  const ids = nodes.map((x) => x.id), before = messages[parent].children, at = before.indexOf(aid) + 1;
  return { ...m, [parent]: { ...m[parent], children: [...before.slice(0, at), ...ids, ...before.slice(at)], active } };
}
// They are taken back: none of them began. A reader who had moved to one is back at the first.
export function dropAnswers(messages, aid, ids) {
  const parent = messages[aid].parent, away = ids.includes(messages[parent].active);
  let m = messages;
  for (const id of ids) m = removeSubtree(m, id);
  return away ? { ...m, [parent]: { ...m[parent], active: aid } } : m;
}
// The card's record of a request (HBM flow, step split) follows its first generation. The other answers say so instead of showing it.
const NOT_MEASURED = { profile: { hbm_why: 'the card is measured with the first answer' } };
export const ofFirst = (g, i) => i === 0 || !!(g && g.gaudium && g.gaudium.generation === 0);
export const recordOf = (g, i, rec) => (ofFirst(g, i) ? rec : NOT_MEASURED);
// The answer of a running request that the reader looks at (`path`: the shown messages), over what all of them share.
export function shownAnswer(st, path) {
  if (!st || !st.answers) return st;
  const i = Math.max(0, st.answers.findIndex((x) => path.some((m) => m.id === x.id)));
  const { id, ...own } = st.answers[i];
  return { ...st, ...(ofFirst(own.seg, i) ? {} : { rec: recordOf(own.seg, i), sections: null, switchStep: null }), ...own, msgId: id };
}

// ------------------------------------------------------------------------------------------------- tools
// No tool runs for an answer among several until the reader goes on with that one: its calls are kept with the status 'held'.
// Returns how many calls wait at the end of a message (0: nothing to go on with, or the chat already went on below it).
export function heldCalls(m) {
  const g = m && m.role === 'assistant' && !(m.children || []).length ? (m.segments || [])[m.segments.length - 1] : null;
  return g && !g.error ? (g.toolCalls || []).filter((c) => c.status === 'held').length : 0;
}
export const holdCalls = (seg) => { for (const c of seg.toolCalls) c.status = seg.finish === 'tool_calls' && !seg.error ? 'held' : 'skipped'; };
