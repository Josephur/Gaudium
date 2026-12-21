// The server API: OpenAI-compatible endpoints and Gaudium extensions.
import { readSSE, newSegment, applyChunk } from './stream.js';
import { BASIC_CATALOG } from './a2ui.js';

let apiKey = '';
export const setApiKey = (k) => { apiKey = k || ''; };
export const authHeaders = (extra = {}) => (apiKey ? { ...extra, Authorization: `Bearer ${apiKey}` } : extra);

export class HttpError extends Error {
  constructor(status, body) {
    const e = body && body.error ? body.error : {};
    super(e.message || `HTTP ${status}`);
    this.status = status; this.type = e.type || ''; this.body = body;
  }
}

async function getJson(path, opts = {}) {
  const r = await fetch(path, { ...opts, headers: authHeaders(opts.headers || {}) });
  let body = null;
  try { body = await r.json(); } catch { body = null; }
  if (!r.ok) throw new HttpError(r.status, body);
  return body;
}

export const getProps = () => getJson('/props');
export const getEngine = () => getJson('/gaudium/engine');
export const manage = (action, data = {}) => getJson('/gaudium/engine', {
  method: 'POST', headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({ ...data, action }),
});
export const getDFusion = () => getJson('/gaudium/dfusion');
export const setDFusion = (action, value) => getJson('/gaudium/dfusion', {
  method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ action, value }),
});
export const getUiInfo = () => getJson('/gaudium/ui');
export const getLive = () => getJson('/gaudium/live');
// the text of a run of positions of the last reply's context (the context radar's minimap; docs/context-radar.md)
// `job`: the request the minimap's scores are of; the server refuses (409) when it holds another request's context by now
export const getPassage = (from, to, job) => getJson(`/gaudium/insight/passage?from=${from}&to=${to}${job == null ? '' : `&job=${job}`}`);
// the live steering control of the served model (docs/steering.md): an admin route, so a server with keys wants the admin key
export const setSteer = (body) => getJson('/gaudium/patch', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
export const engineAction = (action, model, disabled_taps) => getJson('/gaudium/engine', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(model ? { action, model, disabled_taps } : { action }) });
// the prompt size of a chat body without running it (gaudium-server's /gaudium/count_tokens; docs/ui.md 10) and of a text
export const countTokens = (body) => getJson('/gaudium/count_tokens', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
export const tokenize = (content) => getJson('/tokenize', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ content }) });
export const skipReasoning = (id) => getJson('/v1/chat/completions/control', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ action: 'reasoning_end', id }) });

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
  if (tools && tools.length) b.tools = tools;
  if (s.a2ui) b.gaudium_a2ui = { supportedCatalogIds: [BASIC_CATALOG] };   // this page draws A2UI surfaces: the server adds the model's instructions
  if (s.insight === true) b.gaudium_insight = true;   // the readouts of the NIC-core features ride on the reply's chunks (lib/insight.js)
  if (s.ghost === true) b.gaudium_ghost = true;   // the drafts of each speculative step ride on the reply's chunks (lib/ghost.js)
  if (s.xray && opts.logprobs !== false && opts.supportsLogprobs !== false) { b.logprobs = true; b.top_logprobs = 5; }
  if (opts.continueFinal) { b.continue_final_message = true; b.add_generation_prompt = false; }
  if (s.custom && s.custom.trim()) { try { Object.assign(b, JSON.parse(s.custom)); } catch { /* shown as invalid in settings */ } }
  return b;
}

// Stream one completion. onUpdate(seg, info) after every chunk; resolves with the finished segment.
export async function streamChat(body, { signal, onUpdate, onOpen, initialSeg = null } = {}) {
  const seg = initialSeg || newSegment();
  seg.sentAt = performance.now();
  const r = await fetch('/v1/chat/completions', { method: 'POST', headers: authHeaders({ 'Content-Type': 'application/json' }), body: JSON.stringify(body), signal });
  if (!r.ok) {
    let j = null; try { j = await r.json(); } catch { j = null; }
    throw new HttpError(r.status, j);
  }
  if (onOpen) onOpen(seg);
  await readSSE(r, (data) => {
    const res = applyChunk(seg, data, performance.now());
    if (onUpdate) onUpdate(seg, res);
  }, signal);
  return seg;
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
