// The server API: OpenAI-compatible endpoints and Gaudium extensions.
import { readSSE, newSegment, applyChunk } from './stream.js';
import { applyAnswers, answersIn } from './answers.js';
import { gaudiumA2ui } from './a2ui.js';
import { replyFields, xrayTop } from './options.js';
import { request, requestJson } from './net.js';
export { HttpError, isUnreachable, UNREACHABLE } from './net.js';

let apiKey = '';
export const setApiKey = (k) => { apiKey = k || ''; };
export const authHeaders = (extra = {}) => (apiKey ? { ...extra, Authorization: `Bearer ${apiKey}` } : extra);

const getJson = (path, opts = {}) => requestJson(path, { ...opts, headers: authHeaders(opts.headers || {}) });
const postJson = (path, body) => getJson(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });

export const getProps = () => getJson('/props');
export const getEngine = () => getJson('/gaudium/engine');
// The model screen reads through `readEngine` alone. These answers come from files and the configuration: none of them loads,
// stops or changes a model. What does goes through `changeEngine`, `loadModel` and `engineAction`, each behind a button.
export const ENGINE_READS = ['setup', 'management', 'heads', 'context_limits', 'load_options'];
export async function readEngine(action, data = {}) {
  if (!ENGINE_READS.includes(action)) throw new Error(`${action} is not a read`);
  return postJson('/gaudium/engine', { ...data, action });
}
// What a server that stops is waiting for: the answer of /health, or null when it does not stop (or is gone)
export async function stopping(fetcher = fetch) {
  try { const now = await (await fetcher('/health')).json(); return now?.status === 'stopping' ? now : null; } catch { return null; }
}
// this tab's name: the engine record gives it back with the load this tab asked for
let tab = '';
export function tabId() {
  if (tab) return tab;
  const made = () => Array.from(crypto.getRandomValues(new Uint8Array(9)), (b) => b.toString(36)).join('');
  try { tab = sessionStorage.getItem('gaudium-ui.tab') || made(); sessionStorage.setItem('gaudium-ui.tab', tab); } catch { tab = made(); }
  return tab;
}
// (the restarted server loads the model of the change by itself, and names this tab with it)
export const changeEngine = (action, data = {}) => postJson('/gaudium/engine', { ...data, action, client: tabId() });
export const loadModel = (model, disabled_taps, live_views) => postJson('/gaudium/engine', { action: 'load', model, disabled_taps, ...(live_views !== undefined && { live_views }), client: tabId() });
export const getDFusion = () => getJson('/gaudium/dfusion');
export const setDFusion = (action, value) => postJson('/gaudium/dfusion', { action, value });
export const getUiInfo = () => getJson('/gaudium/ui');
export const getLive = () => getJson('/gaudium/live');
// the text of a run of positions of the last reply's context (the context radar's minimap; docs/context-radar.md)
// `job`: the request the minimap's scores are of; the server refuses (409) when it holds another request's context by now
export const getPassage = (from, to, job) => getJson(`/gaudium/insight/passage?from=${from}&to=${to}${job == null ? '' : `&job=${job}`}`);
// the live steering control of the served model (docs/steering.md): an admin route, so a server with keys wants the admin key
export const setSteer = (body) => postJson('/gaudium/patch', body);
export const engineAction = (action) => postJson('/gaudium/engine', { action, client: tabId() });
// the prompt size of a chat body without running it (gaudium-server's /gaudium/count_tokens; docs/ui.md 10) and of a text
export const countTokens = (body) => postJson('/gaudium/count_tokens', body);
export const tokenize = (content) => postJson('/tokenize', { content });
export const skipReasoning = (id) => postJson('/v1/chat/completions/control', { action: 'reasoning_end', id });

// Build the request body from the UI settings, including Gaudium's optional gaudium_method selector.
export function buildBody(messages, s, tools, opts = {}) {
  const b = {
    messages, stream: true, timings_per_token: true, return_progress: true,
    reasoning_format: 'auto', cache_prompt: true,
  };
  if (s.thinking === 'off') b.chat_template_kwargs = { enable_thinking: false };
  else { b.chat_template_kwargs = { enable_thinking: true }; if (s.effort && s.effort !== 'default') b.reasoning_effort = s.effort; }
  const num = (v) => (v === '' || v == null ? null : Number(v));
  for (const k of ['temperature', 'top_k', 'top_p', 'min_p']) { const v = num(s[k]); if (v != null && isFinite(v)) b[k] = v; }
  const seed = num(s.seed); if (seed != null && isFinite(seed) && seed >= 0) b.seed = seed;
  const mt = num(s.max_tokens); if (mt != null && isFinite(mt) && mt > 0) b.max_tokens = mt;
  if (s.method && s.method !== 'default') b.gaudium_method = s.method;
  if (s.draftSent) b.gaudium_draft_tokens = s.draftSent;   // lib/drafts.js draftPlan
  if (tools && tools.length) b.tools = tools;
  const last = messages[messages.length - 1];
  Object.assign(b, replyFields(s, { tools: (tools || []).length, after: last && last.role, plain: opts.plain, answers: opts.answers }));
  if (s.day) b.gaudium_date = s.day;   // for a template that writes the date into the prompt (lib/tree.js chatDay)
  if (s.a2ui) b.gaudium_a2ui = gaudiumA2ui();   // this page draws A2UI surfaces: the server adds the model's instructions
  if (s.insight === true) b.gaudium_insight = true;   // the readouts of the NIC-core features ride on the reply's chunks (lib/insight.js)
  if (s.ghost === true) b.gaudium_ghost = true;   // the drafts of each speculative step ride on the reply's chunks (lib/ghost.js)
  if (s.steer && typeof s.steer === 'object') b.gaudium_steer = s.steer;   // per-chat activation steering (lib/steer.js)
  if (s.xray && opts.logprobs !== false && opts.supportsLogprobs !== false) { b.logprobs = true; b.top_logprobs = xrayTop(s); }
  if (opts.continueFinal) { b.continue_final_message = true; b.add_generation_prompt = false; }
  if (s.custom && s.custom.trim()) { try { Object.assign(b, JSON.parse(s.custom)); } catch { /* shown as invalid in settings */ } }
  // only the first request of a reply asks for several answers: a tool loop, a fork and a summary go on with one
  if (!opts.answers) delete b.n;
  if (answersIn(b) > 1) delete b.gaudium_ghost;   // the server shows the drafts of a reply with one answer only
  return b;
}

// Stream one completion. onUpdate(seg, info) after every chunk; resolves with the finished segment.
export async function streamChat(body, { signal, onUpdate, onOpen, initialSeg = null } = {}) {
  const seg = initialSeg || newSegment();
  seg.sentAt = performance.now();
  const r = await request('/v1/chat/completions', { method: 'POST', headers: authHeaders({ 'Content-Type': 'application/json' }), body: JSON.stringify(body), signal });
  if (onOpen) onOpen(seg);
  await readSSE(r, (data) => {
    const res = applyChunk(seg, data, performance.now());
    if (onUpdate) onUpdate(seg, res);
  }, signal);
  return seg;
}

// Stream the answers of a request with `n` into `segs`, one segment each. onOpen once the server took the request, onUpdate(i) for
// every answer an event changed.
export async function streamAnswers(body, segs, { signal, onUpdate, onOpen } = {}) {
  const sentAt = performance.now();
  for (const g of segs) g.sentAt = sentAt;
  const r = await request('/v1/chat/completions', { method: 'POST', headers: authHeaders({ 'Content-Type': 'application/json' }), body: JSON.stringify(body), signal });
  onOpen();
  await readSSE(r, (data) => { for (const i of applyAnswers(segs, data, performance.now())) onUpdate(i); }, signal);
}

// The Gaudium event stream (one EventSource; reconnects by itself; closed while the tab is hidden)
// A stream that has gone quiet this long is taken for dead and reopened (the server sends at least a `ping` every 10 s,
// docs/server.md 9): a connection lost to sleep, a network change or a proxy often ends without an error, and the page would
// keep showing the state from before (another model's name after a switch).
export const EVENTS_QUIET_MS = 25000;
export function connectEvents(onEvent, onState) {
  let es = null, closed = false, poll = null, heard = 0, watch = null;
  const open = () => {
    if (closed || es) return;
    if (apiKey) { startPolling(); return; }   // EventSource cannot send the key: poll /gaudium/live instead
    es = new EventSource('/gaudium/events');
    heard = Date.now();
    es.onopen = () => { heard = Date.now(); onState && onState('open'); };
    es.onerror = () => { onState && onState('error'); if (es && es.readyState === 2) { es = null; setTimeout(open, 3000); } };
    es.onmessage = (m) => { heard = Date.now(); try { onEvent(JSON.parse(m.data)); } catch { /* ignore */ } };
    es.addEventListener('ping', () => { heard = Date.now(); });
    if (!watch) watch = setInterval(() => { if (es && es.readyState !== 0 && Date.now() - heard > EVENTS_QUIET_MS) reopen(); }, 5000);
  };
  const startPolling = () => {
    if (poll) return;
    const tick = async () => {
      try { const s = await getLive(); onState && onState('poll'); for (const k of ['hello', 'engine', 'request', 'live', 'switch', 'sections']) if (s[k]) onEvent(s[k]); } catch { onState && onState('error'); }
    };
    tick(); poll = setInterval(tick, 1000);
  };
  const close = () => { if (es) { es.close(); es = null; } if (poll) { clearInterval(poll); poll = null; } if (watch) { clearInterval(watch); watch = null; } };
  const reopen = () => { close(); open(); };   // a new stream starts with the current hello and engine state
  const vis = () => { if (document.hidden) close(); else open(); };
  document.addEventListener('visibilitychange', vis);
  // back from sleep or offline: the old connection is not trusted, the state is read again
  const wake = () => { if (!closed && !document.hidden) reopen(); };
  window.addEventListener('online', wake);
  window.addEventListener('pageshow', (e) => { if (e.persisted) wake(); });
  open();
  return { close() { closed = true; close(); document.removeEventListener('visibilitychange', vis); window.removeEventListener('online', wake); }, reopen };
}
