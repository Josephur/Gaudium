// The application: state, the send / stream / tool loop, branches, conversations, the Gaudium event stream, shortcuts.
import { html, cx, createStore } from './ui/h.js';
import { useEffect, useRef, useState, useMemo } from 'preact/hooks';
import { Icon } from './ui/icons.js';
import { Sidebar } from './ui/sidebar.js';
import { Composer } from './ui/composer.js';
import { UserMessage, AssistantMessage, LiveDock } from './ui/message.js';
import { useFollow } from './ui/follow.js';
import { InsightPanel } from './ui/insight.js';
import { insightOffered, insightWanted, anyInsight, observatoryUnavailable, radarSnapshot, mindSnapshot, mindView, chunkRange } from './lib/insight.js';
import { weightBody, steerSnapshot, steerView, controlBody, activeSteerProps, steerOffered, updateChatSteer, steerChipState, steerRequest } from './lib/steer.js';
import { SettingsDialog, CardDialog, ShortcutsDialog, ConfirmDialog, KeyDialog } from './ui/dialogs.js';
import { onLibsReady } from './lib/markdown.js';
import * as api from './lib/api.js';
import * as db from './lib/db.js';
import { McpClient, toOpenAiTools, mcpToolEnabled, BUILTIN, isNetworkError, connectFailureText } from './lib/mcp.js';
import { newConversation, addChild, update, activePath, pathTo, siblings, switchSibling, removeSubtree, forkAssistant, titleFrom, toApiMessages, uid,
  insertAbove, spliceOut, compactableCount, compactionMessages, displayCut, countMessages, isCompaction, nodeSummary, usableSummary, chatDay, SUMMARY_PREFILL } from './lib/tree.js';
import { forkPrefixForToken } from './lib/xray.js';
import { finalStats, methodInfo, setDfName, fmtInt, contextUsed } from './lib/stats.js';
import { hasStepProfile } from './lib/profile.js';
import { advertisedMethods, methodPlanFor, requestMethodSettings } from './lib/methods.js';
import { draftRange, draftPlan, savedDraft, withDraft } from './lib/drafts.js';
import { modelDesc, modelFacts, precisionShort, readoutFormats, hasDrafter, dfFamilyName, effortLevels, effortFor, thinkingFixed, expertsSplit, engineStatus } from './lib/model.js';
import { busyInfo } from './lib/card.js';
import { restarting, setupJobs } from './lib/setupjob.js';
import { loadInfo } from './lib/setup.js';
import { reserveTokens, compactPercent, projection, summaryMaxTokens, usedLive, estimateMessages, estimateText, longestText, elideMessage, setVisionLimits } from './lib/context.js';
import { setAudioLimits } from './lib/audio.js';
import { visionLimits } from './lib/media.js';
import { newSegment, wholeCalls } from './lib/stream.js';
import { answersIn, answersMax, newAnswers, endAnswers, addAnswers, dropAnswers, shownAnswer, ofFirst, recordOf, holdCalls, heldCalls } from './lib/answers.js';
import { ghostWanted, ghostSnapshot } from './lib/ghost.js';
import { ownPage, isOld, keepForReload, takeKept, lossText } from './lib/oldpage.js';
import { OldPageNotice } from './ui/oldpage.js';
import { blocksOfPath, syncRuntime, wrapMessage, errorMessage, adoptCalls, callIsA2ui, RENDER_TOOL } from './lib/a2ui.js';
import { perModel, settingsFor, withOption, resetOptions, changedOptions, idleOptions } from './lib/options.js';
import { loadSettings, saveSettings, applyTheme, effectiveDark, loadDockCollapsed, saveDockCollapsed, loadInsightTab, saveInsightTab } from './lib/settings.js';

const settings0 = loadSettings();
applyTheme(settings0.theme);
api.setApiKey(settings0.apiKey);

const kept = takeKept();   // what the page held before its own reload button was pressed (lib/oldpage.js)
const fresh = kept && kept.fresh ? kept.fresh : newConversation();
export const store = createStore({
  settings: settings0, props: null, propsError: null, needKey: false, keyError: '',
  convs: [], conv: fresh.conv, messages: fresh.messages, saved: false,
  streaming: null, tick: 0,
  hello: null, engine: null, engineAt: 0, downSince: 0, job: null, telemetry: null, live: null, events: 'connecting',
  query: '', railOpen: window.innerWidth > 900, insightOpen: window.innerWidth > 900, insightTab: loadInsightTab(), dialog: null, confirm: null, toast: null, mcp: {},
  searchKey: 0, focusKey: 0, renaming: null, now: Date.now(), themeKey: effectiveDark() ? 'd' : 'l', dockCollapsed: loadDockCollapsed(),
  ctxBase: null,     // {convId, key, used, exact}: what the open chat's next turn occupies before the draft (the ring; docs/ui.md 10)
  expandCut: null,   // the compaction node whose earlier messages are shown
});
const S = () => store.get();
const set = (p) => store.set(p);

// ------------------------------------------------------------------------------------------------- conversations
const cache = new Map();   // convId -> {conv, messages}: the open one and any that is streaming
const saveTimers = new Map();
let passagePicks = 0;   // minimap picks made: a passage reply is shown only for the latest
function current() { const s = S(); return { conv: s.conv, messages: s.messages }; }
function getConv(id) { if (id === S().conv.id) return current(); return cache.get(id); }
function commit(conv, messages, { save = true, now = true } = {}) {
  const c = now ? { ...conv, updated: Date.now() } : conv;
  cache.set(c.id, { conv: c, messages });
  if (S().conv.id === c.id) set({ conv: c, messages, saved: S().saved || save });
  if (save) scheduleSave(c.id);
}
function scheduleSave(id, ms = 400) {
  clearTimeout(saveTimers.get(id));
  saveTimers.set(id, setTimeout(async () => {
    const x = cache.get(id); if (!x) return;
    try { await db.saveConversation(x.conv, x.messages); refreshList(); } catch (e) { toast(`Could not save the chat: ${e.message}`); }
  }, ms));
}
async function saveNow() {   // the chats whose save still waits for its pause
  const ids = [...saveTimers.keys()].filter((id) => cache.has(id));
  for (const id of ids) { clearTimeout(saveTimers.get(id)); const x = cache.get(id); await db.saveConversation(x.conv, x.messages); }
}
async function refreshList() { set({ convs: await db.listConversations() }); }
function mutate(convId, fn, opts) {
  const x = getConv(convId); if (!x) return;
  const r = fn(x.conv, x.messages);
  commit(r.conv || x.conv, r.messages || x.messages, opts);
}

let choice = 0;   // counts the chats asked for: a chat that loads slowly must not replace a later choice
async function openConv(id, wanted = () => true) {
  const mine = ++choice;
  if (S().conv.id === id) { closeRailOnPhone(); return; }
  let x = cache.get(id);
  if (!x) {
    const c = S().convs.find((k) => k.id === id); const m = await db.loadTree(id);
    if (mine !== choice || !wanted()) return;
    if (!c || !m) { toast('That chat could not be loaded.'); return; }
    x = { conv: c, messages: m }; cache.set(id, x);
  }
  set({ conv: x.conv, messages: x.messages, saved: true, focusKey: S().focusKey + 1 });
  try { localStorage.setItem('gaudium-ui.last', id); } catch { /* no storage */ }
  closeRailOnPhone();
}
function newChat() {
  choice++;
  const n = newConversation(); cache.set(n.conv.id, n);
  set({ conv: n.conv, messages: n.messages, saved: false, focusKey: S().focusKey + 1 });
  closeRailOnPhone();
}
function closeRailOnPhone() { if (window.innerWidth <= 900) set({ railOpen: false }); }
function setChatSteer(convId, change) {
  const x = getConv(convId); if (!x) return;
  const info = steerOffered(activeSteerProps(S().props, S().hello));
  const steer = info ? updateChatSteer(info, x.conv.steer, change) : x.conv.steer;
  if (!steer) return;
  const next = { ...x.conv, steer };
  commit(next, x.messages, { save: convId === S().conv.id ? S().saved : true, now: false });
}

function toast(msg) { set({ toast: msg }); clearTimeout(toast.t); toast.t = setTimeout(() => set({ toast: null }), 3600); }

function download(name, obj) {
  const url = URL.createObjectURL(new Blob([JSON.stringify(obj, null, 1)], { type: 'application/json' }));
  const a = document.createElement('a'); a.href = url; a.download = name; document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}
const stamp = () => new Date().toISOString().slice(0, 16).replace(/[:T]/g, '-');

// ------------------------------------------------------------------------------------------------- settings
function setSetting(k, v) {
  const s = perModel(k) && servedModel() ? withOption(S().settings, servedModel(), k, v) : { ...S().settings, [k]: v };
  saveSettings(s);
  set({ settings: s });
  if (k === 'theme') { applyTheme(v); set({ themeKey: effectiveDark() ? 'd' : 'l' }); }
  if (k === 'apiKey') { api.setApiKey(v); }
  if (k === 'mcpServers') { const ids = new Set(v.map((x) => x.id)); for (const id of [...mcpClients.keys()]) if (!ids.has(id)) mcpClients.delete(id); }
}

// ------------------------------------------------------------------------------------------------- MCP + tools
const mcpClients = new Map();
async function mcpConnect(srv) {
  set({ mcp: { ...S().mcp, [srv.id]: { status: 'connecting', tools: [] } } });
  const c = new McpClient(srv);
  try {
    const r = await c.connect(); mcpClients.set(srv.id, c);
    set({ mcp: { ...S().mcp, [srv.id]: { status: 'ok', tools: r.tools, server: r.info && r.info.serverInfo } } });
  } catch (e) {
    mcpClients.delete(srv.id);
    let error = e.message;
    if (isNetworkError(e)) {
      const proxyEnabled = !!(S().props && S().props.cors_proxy_enabled);
      let probe = null;
      if (proxyEnabled && !srv.proxy) probe = await mcpProbe(srv);   // once, through the server: it sends no browser Origin
      error = connectFailureText({ url: srv.url, origin: window.location.origin, proxyEnabled, viaProxy: !!srv.proxy, probe });
    }
    set({ mcp: { ...S().mcp, [srv.id]: { status: 'error', tools: [], error } } });
  }
}
// the server's real answer through gaudium-server's proxy (status and message), for the error text of a failed browser connect
// The probe's initialize opens a session on the server; it is closed again (MCP session DELETE, through the proxy) so a failed
// connect leaves nothing open there.
async function mcpProbe(srv) {
  const c = new McpClient({ ...srv, proxy: true });
  try { await c.rpc('initialize', { protocolVersion: '2025-06-18', capabilities: {}, clientInfo: { name: 'gaudium-ui', version: '1.0' } }, { timeoutMs: 8000 }); return { ok: true }; }
  catch (e) {
    if (!e.status) return isNetworkError(e) ? null : { unreachable: true, message: String(e.message).slice(0, 160) };
    let m = e.body || ''; try { const j = JSON.parse(m); m = (j.error && (j.error.message || j.error)) || m; } catch { /* plain text */ }
    m = String(m).slice(0, 160);
    if (/^proxy error: /.test(m)) return { unreachable: true, message: m.replace(/^proxy error: /, '') };   // the proxy's own answers
    if (/^mcp proxy: /.test(m)) return { proxyError: true, message: m.replace(/^mcp proxy: /, '') };
    return { status: e.status, message: m };
  } finally { await c.close(); }
}
function collectTools() {
  const s = S().settings; const entries = []; const map = new Map();
  if (s.builtinTools) for (const [n, b] of Object.entries(BUILTIN)) { entries.push({ tool: b.tool }); map.set(n, { builtin: b }); }
  for (const srv of s.mcpServers) {
    if (!srv.enabled) continue; const c = mcpClients.get(srv.id); if (!c) continue;
    for (const t of c.tools) {
      if (!mcpToolEnabled(srv, t) || map.has(t.name)) continue;
      entries.push({ tool: t });
      map.set(t.name, { client: c, server: srv.name, serverId: srv.id, tool: t });
    }
  }
  // beside other tools, the interface is a tool too (lib/a2ui.js RENDER_TOOL); alone, the model writes the block
  if (entries.length && s.a2ui && a2uiOffered() && !map.has(RENDER_TOOL.name)) entries.push({ tool: RENDER_TOOL });
  return { defs: toOpenAiTools(entries), map };
}
const asks = new Map();   // tool call id -> resolve(choice)
function toolAnswer(id, choice) { const r = asks.get(id); if (r) { asks.delete(id); r(choice); } }

// ------------------------------------------------------------------------------------------------- streaming
let raf = 0;
function bump() { if (raf) return; raf = requestAnimationFrame(() => { raf = 0; set({ tick: S().tick + 1 }); }); }

function predictedGreedy(snap) {
  const p = S().props; const def = p && p.default_generation_settings && p.default_generation_settings.params;
  const t = snap.temperature === '' || snap.temperature == null ? (def ? def.temperature : 1) : Number(snap.temperature);
  return t <= 0;
}
// the engine's methods and precision: from its live state (they exist once it has started), else from the hello
function engineInfo() {
  const s = S(); const i = (s.engine && s.engine.info) || {}; const h = s.hello || {}; const hm = h.methods || {};
  return { greedy: i.greedy || hm.greedy || '', sampled: i.sampled || hm.sampled || '', selectable: i.selectable ?? hm.selectable, greedyOnly: i.greedy_only ?? hm.greedy_only, precision: i.precision || h.precision || '' };
}
// The settings as the served model has them (lib/options.js).
const chosen = () => settingsFor(S().settings, servedModel());
function resetReply() { const s = resetOptions(S().settings, servedModel()); saveSettings(s); set({ settings: s }); }
// The methods the loaded engine runs, or null while it has not said. A saved method the engine does not run (picked on
// another model: DSpine on the 27B, then Flash-Next loaded) is treated as unset, so it is never listed or sent; the saved
// choice itself stays, and comes back when a model that runs it is loaded.
function loadedMethods(settings) {
  return advertisedMethods(engineInfo(), predictedGreedy(settings));
}
function effSettings(s) {
  if (!s) return s;
  const effort = effortFor(s.effort, effortLevels(S().props));   // only a level the model's template has
  if (effort !== s.effort) s = { ...s, effort };
  if (s.thinking === 'off' && thinkingFixed(S().props)) s = { ...s, thinking: 'on' };   // the kept choice returns with another model
  if (!s.method || s.method === 'default') return s;
  if (s.method === '0' && draftRange(S().engine, S().hello)) return { ...s, method: 'default' };   // the draft tokens say it now
  const l = loadedMethods(s);
  return !l?.includes(s.method) ? { ...s, method: 'default' } : s;
}
// A greedy-only method picked while the request would sample (docs/ui.md 3.2). The engine refuses that, so:
// - temperature left empty: picking the method is the choice, the request runs it greedy
//   (temperature 0), with a "greedy" chip;
// - an explicit temperature > 0: sampling is the choice, the UI sends the sampled default instead, with a chip naming the sampled method.
// The readout says which, from the send on. null: nothing to say.
function methodPlan(s) {
  s = effSettings(s);
  return methodPlanFor(s, engineInfo(), predictedGreedy(s));
}
// The number of draft tokens (lib/drafts.js) of the served model, and what a request does with it.
const servedModel = () => (S().hello && S().hello.model) || '';
function draftNow(s = chosen()) {
  const range = draftRange(S().engine, S().hello);
  const plan = methodPlan(s);
  return { range, ...draftPlan(range, savedDraft(s, servedModel()), predictedGreedy(s) || !!(plan && plan.kind === 'greedy')) };
}
function setDraft(value) {
  if (chosen().method === '0') setSetting('method', 'default');
  setSetting('draftTokens', withDraft(S().settings, servedModel(), value));
}
// the settings a request is built from: temperature 0 when the plan is greedy
// (interactive interfaces are declared only to a server that offers them: it refuses the declaration otherwise)
const a2uiOffered = () => !!(S().props && S().props.a2ui && S().props.a2ui.enabled);
// X-ray mode only on a server started with --xray: otherwise no toggle, and no request asks for logprobs
const xrayOffered = () => !!(S().props && S().props.xray === true);
function sendSettings(convId = S().conv.id) {
  let s = effSettings(chosen());
  if (s.a2ui && !a2uiOffered()) s = { ...s, a2ui: false };
  s = { ...s, ghost: ghostWanted(S().props, s) };   // ghost drafts: asked for only where the server offers them
  s = { ...s, insight: insightWanted(S().props, s) };   // the NIC-core readouts: asked for only where the server offers them
  const c = getConv(convId), st = S().streaming;
  s = { ...s, steer: steerRequest(activeSteerProps(S().props, S().hello), c && c.conv && c.conv.steer) };
  // a reply under way keeps the day it began with, however long its tools take (forTurn settled it)
  if (c) s = { ...s, day: st && st.convId === convId ? c.conv.day : chatDay(c.conv, c.messages) };
  if (s.xray && !xrayOffered()) s = { ...s, xray: false };
  return { ...requestMethodSettings(s, methodPlan(s)), draftSent: draftNow().sent, answersMax: answersMax(S().props) };
}
function defaultMethod(snap) {
  const e = engineInfo(); const g = snap && snap.greedy != null ? snap.greedy : predictedGreedy(snap || {});
  return g ? e.greedy : e.sampled;
}
function requestSnapshot() {
  const s = effSettings(chosen());
  const snap = { temperature: s.temperature, top_k: s.top_k, top_p: s.top_p, min_p: s.min_p, seed: s.seed, max_tokens: s.max_tokens, method: s.method === 'default' ? '' : s.method, thinking: s.thinking, effort: s.effort };
  const plan = methodPlan(s);
  if (plan) snap.methodPlan = plan;
  if (plan && plan.kind === 'greedy') { snap.forcedGreedy = true; snap.temperature = 0; }
  if (plan && plan.kind === 'fallback') snap.method = plan.used;
  snap.greedy = predictedGreedy(snap);
  const drafts = draftNow();
  if (drafts.sent) snap.drafts = drafts.used;
  return snap;
}
function newAssistant() { return { id: uid('a'), role: 'assistant', segments: [], created: Date.now(), request: requestSnapshot() }; }

function friendlyError(e, { canCompact = true } = {}) {
  if (e && e.name === 'AbortError') return null;
  if (e instanceof api.HttpError) {
    const b = e.body && e.body.error;
    if (e.status === 401 || e.status === 403 && e.type === 'authentication_error') { set({ needKey: true, keyError: 'The key was not accepted.' }); return { message: 'The server needs an API key.', code: e.status }; }
    if (b && b.type === 'exceed_context_size_error') return { message: `This conversation (${fmtInt(b.n_prompt_tokens)} tokens) is longer than the context (${fmtInt(b.n_ctx)} tokens).`, code: 400, overflow: true, canCompact,
      hint: canCompact ? 'Compact the conversation and send it again, or start a new chat.' : 'Nothing before this message is left to compact: it is too long for the context by itself. Shorten it or remove an attachment.' };
    if (e.unreachable) return { message: e.message, code: e.status, hint: 'Nothing is lost: send it again when the server is back.' };
    if (e.status === 503) return { message: e.message, code: 503, hint: 'The engine is parked or loading. Open “Engine & Model” to see its state and start it.' };
    return { message: e.message, code: e.status };
  }
  if (api.isUnreachable(e)) return { message: api.UNREACHABLE, hint: 'Nothing is lost: send it again when the server is back.' };
  return { message: String((e && e.message) || e) };
}

function finishSegment(seg, live, offered) {
  const g = { ...seg };
  g.stats = finalStats(seg);
  const state = S();
  g.formats = readoutFormats(modelDesc(state.hello, state.engine), engineInfo().precision);
  g.live = live && live.rec ? live.rec : null;
  delete g.samples; delete g.progress; delete g.done;
  if (g.ghost) g.ghost = ghostSnapshot(g.ghost);   // the counts only: the drafts are gone with the stream
  if (g.insight) { const snap = { radar: radarSnapshot(g.insight.radar), mind: offered.mind ? mindSnapshot(g.insight.mind, offered.mind) : null, steer: steerSnapshot(g.insight.steer, offered.steer) }; g.insight = snap.radar || snap.mind || snap.steer ? snap : null; }   // plain data for the conversation store
  if (g.gaudium && g.gaudium.tokens) { g.gaudium = { ...g.gaudium }; delete g.gaudium.tokens; }   // ids are not needed in the browser
  delete g.lpAt;   // X-ray's cursor of the stream (lib/stream.js)
  return g;
}

// The state of a segment under way after an event: `v` is the stream's state, or that of one answer of several.
function follow(v, g, kind = null) {
  v.seg = g; v.started = true;
  const inR = !!g.reasoning && !g.content && !g.toolCalls.length;
  if (v.inReasoning && !inR && g.reasoning && g.reasoningMs == null && g.firstTokenAt != null) g.reasoningMs = performance.now() - g.firstTokenAt;
  v.inReasoning = inR;
  v.phase = g.firstTokenAt == null ? 'prefill' : kind ? 'compacting' : g.toolCalls.length ? 'tool call' : inR ? 'thinking' : 'answering';
  if (g.gaudium && g.gaudium.switch_step != null && g.gaudium.switch_step >= 0) v.switchStep = g.gaudium.switch_step;
  if (g.progress && g.firstTokenAt == null) v.progressText = `${fmtInt(g.progress.processed)} of ${fmtInt(g.progress.total)} tokens${g.progress.cache ? ` (${fmtInt(g.progress.cache)} reused)` : ''}`;
  const u = usedLive(g); if (u != null) v.ctxUsed = u;   // the ring follows the stream
}
function findJob(st, g) { if (!st.jobExact && g.id && jobById.has(g.id)) { st.job = jobById.get(g.id); st.jobExact = true; } }
function beginPass(st, seg, kind = null) {
  Object.assign(st, { seg, started: false, switchStep: null, rec: null, sections: null, job: null, jobExact: false, phase: 'sending', kind }); bump();
}
// an interface sent as a tool call is an interface all the same (lib/a2ui.js); `known`: the surfaces the chat has
function adoptInterfaces(seg, known) {
  const ad = adoptCalls(seg.content, seg.toolCalls, known);
  if (ad.moved) { seg.content = ad.content; seg.toolCalls = ad.calls; if (!ad.calls.length && seg.finish === 'tool_calls') seg.finish = 'stop'; }
}

// One streamed completion into `targetId` (an assistant turn, or a compaction node): appends the finished segment.
// kind 'compaction': a summary (marked on the segment; the prefill the request continued from is put back in front of it).
async function streamPass(st, convId, targetId, body, { kind = null, compacted = 0, canCompact = true, initialSeg = null } = {}) {
  const signal = st.abort.signal;
  const mark = (g) => { if (g && kind) { g.kind = kind; g.prefill = SUMMARY_PREFILL; g.compacted = compacted; } return g; };
  beginPass(st, mark(initialSeg || newSegment()), kind);
  let seg = null, err = null;
  try {
    seg = await api.streamChat(body, {
      signal,
      initialSeg: st.seg,
      onUpdate: (g, res) => {
        mark(g); findJob(st, g); follow(st, g, kind); bump();
      },
    });
  } catch (e) { err = e; seg = st.seg; }
  if (seg) wholeCalls(seg);
  const aborted = signal.aborted;
  if (seg && !seg.finish && aborted) seg.finish = 'cancelled';
  if (err && !aborted) seg = { ...(seg || newSegment()), error: friendlyError(err, { canCompact }) };
  if (seg && !aborted && !seg.error && !seg.done && !seg.finish) seg.error = { message: 'The stream ended before the reply was complete.', hint: 'The engine may have stopped; see “Engine & Model”.' };
  mark(seg);
  const hasAny = !!(seg && (seg.content || seg.reasoning || seg.toolCalls.length || seg.error || seg.timings));
  const segIndex = (getConv(convId).messages[targetId].segments || []).length;
  if (hasAny) {
    if (seg.toolCalls.length && !aborted) adoptInterfaces(seg, new Set(a2uiRt ? a2uiRt.surfaces.keys() : []));
    if (seg.toolCalls.length) for (const c of seg.toolCalls) c.status = aborted ? 'skipped' : 'pending';
    const fin = finishSegment(seg, st, insightOffered(S().props));
    if (kind && fin.content) fin.content = SUMMARY_PREFILL + fin.content;
    delete fin.prefill;
    mutate(convId, (c, m) => ({ messages: update(m, targetId, (n) => ({ segments: [...(n.segments || []), fin] })) }));
  }
  if (hasAny && (st.job != null || !hasStepProfile(st.rec))) pendingLive = { convId, msgIds: [targetId], seg: segIndex, job: st.job, until: Date.now() + 6000 };   // the engine's final record may land after the reply
  if (seg && seg.firstTokenAt != null) st.prevSeg = seg;   // the docked readout keeps this turn's numbers while tools run
  st.seg = newSegment(); st.kind = null;
  return { seg, aborted, segIndex, hasAny, overflow: !!(seg && seg.error && seg.error.overflow) };
}

// The first request of a reply that asks for `n` answers: the first goes into `aid`, the others become branches beside it as soon as
// the server took the request (lib/answers.js). Each ends by itself; no tool runs here.
async function answersPass(st, convId, aid, body, n, { canCompact = true } = {}) {
  const signal = st.abort.signal, segs = newAnswers(n), offered = insightOffered(S().props);
  beginPass(st, segs[0]);
  let err = null;
  try {
    await api.streamAnswers(body, segs, {
      signal,
      onOpen: () => {
        const nodes = segs.slice(1).map(() => ({ ...newAssistant(), request: getConv(convId).messages[aid].request }));
        mutate(convId, (c, m) => ({ messages: addAnswers(m, aid, nodes) }));
        st.answers = [aid, ...nodes.map((x) => x.id)].map((id, i) => ({ id, seg: segs[i], started: false, inReasoning: false, phase: 'sending', progressText: '', ctxUsed: st.ctxUsed }));
      },
      onUpdate: (i) => { findJob(st, segs[i]); follow(st.answers[i], segs[i]); bump(); },
    });
  } catch (e) { err = e; }
  const aborted = signal.aborted;
  const several = endAnswers(segs, { aborted, error: err && !aborted ? friendlyError(err, { canCompact }) : null });
  const ids = st.answers ? st.answers.map((a) => a.id) : [aid];
  if (!several && ids.length > 1) mutate(convId, (c, m) => ({ messages: dropAnswers(m, aid, ids.slice(1)) }));   // it failed as a whole, or was stopped before any began
  const kept = several ? ids : ids.slice(0, 1);
  kept.forEach((id, i) => {
    const seg = segs[i], x = getConv(convId); if (!x || !x.messages[id]) return;
    if (seg.toolCalls.length && !aborted) adoptInterfaces(seg, new Set(syncRuntime(null, blocksOfPath(pathTo(x.messages, id), { id, seg })).surfaces.keys()));
    holdCalls(seg);
    const fin = finishSegment(seg, { rec: recordOf(seg, i, st.rec) }, offered);
    mutate(convId, (c, m) => ({ messages: update(m, id, { segments: [fin] }) }));
  });
  if (several && (st.job != null || !hasStepProfile(st.rec))) pendingLive = { convId, msgIds: kept.filter((_, i) => ofFirst(segs[i], i)), seg: 0, job: st.job, until: Date.now() + 6000 };
  return { seg: segs[0], aborted, segIndex: 0, hasAny: true, overflow: !several && !!(segs[0].error && segs[0].error.overflow) };
}

function newStreamState(convId, msgId, ctl, snap) {
  const base = S().ctxBase;
  return { convId, msgId, seg: newSegment(), started: false, inReasoning: false, phase: 'sending', switchStep: null, rec: null, sections: null, abort: ctl,
    method: snap.method || defaultMethod(snap), kind: null, ctxUsed: base && base.convId === convId ? base.used : null };
}
// the stream ended: the ring keeps the last live number until the next count of the new state arrives (no flash back)
function endStream(convId, st) {
  const used = S().conv.id === convId ? shownAnswer(st, activePath(S().messages, S().conv.root)).ctxUsed : null;
  set({ streaming: null, ...(used != null ? { ctxBase: { convId, key: 'pending', used, exact: false } } : {}) });
  scheduleSave(convId, 0); scheduleCtx(0);
}

// `held`: the reply is one of several answers and waits with tool calls that have not run: they run first (lib/answers.js).
async function run(convId, aid, { compactFirst = false, held = false } = {}) {
  const ctl = new AbortController();
  const snap = (getConv(convId).messages[aid] || {}).request || requestSnapshot();
  const st = newStreamState(convId, aid, ctl, snap);
  set({ streaming: st });
  const s = chosen();
  let retried = false;
  try {
    if (held) {
      st.phase = 'running tools'; st.started = true; bump();
      await runTools(convId, aid, getConv(convId).messages[aid].segments.length - 1, collectTools().map, ctl.signal);
      if (ctl.signal.aborted) return;
    }
    for (let turn = 0; turn < Math.max(1, s.maxToolTurns); turn++) {
      // room for this pass: compact first when the projection passes the threshold (or "Compact and retry" asked for it)
      const room = await ensureRoom(st, convId, aid, { force: compactFirst });
      compactFirst = false;
      st.msgId = aid;
      if (room === 'aborted' || ctl.signal.aborted) { markStopped(convId, aid); break; }
      const { messages } = getConv(convId);
      const curNode = messages[aid];
      const fork = turn === 0 && curNode && curNode.fork ? curNode.fork : null;
      const path = fork ? pathTo(messages, curNode.parent) : pathTo(messages, aid);
      const tools = collectTools();
      let apiMsgs = toApiMessages(path, apiOpts());
      let initialSeg = null;
      const supportsLp = !(S().hello && S().hello.logprobs === false);
      if (fork) {
        if ((curNode.segments || []).length) {
          apiMsgs = [...apiMsgs, ...toApiMessages([{ role: 'assistant', segments: curNode.segments }], { sendReasoning: s.sendReasoning })];
        }
        // the reply so far, continued (its reasoning too: the model goes on from the thinking it had)
        apiMsgs = [...apiMsgs, { role: 'assistant', content: fork.prefixContent, ...(fork.prefixReasoning ? { reasoning_content: fork.prefixReasoning } : {}) }];
        initialSeg = {
          ...newSegment(),
          content: fork.prefixContent,
          reasoning: fork.prefixReasoning || '',
          tokens: Array.isArray(fork.prefixTokens) ? [...fork.prefixTokens] : [],
          // the new tokens' text follows the prefix (lib/stream.js)
          lpAt: { reasoning: (fork.prefixReasoning || '').length, content: fork.prefixContent.length, held: [], bytes: [] },
        };
      }
      const body = api.buildBody(apiMsgs, sendSettings(convId), tools.defs, {
        supportsLogprobs: supportsLp,
        continueFinal: !!fork,
        answers: !fork && !(curNode.segments || []).length,
      });
      const can = !fork && canCompactFor(convId, aid);
      const n = answersIn(body);
      const r = n > 1 ? await answersPass(st, convId, aid, body, n, { canCompact: can }) : await streamPass(st, convId, aid, body, { canCompact: can, initialSeg });
      if (r.overflow && !r.aborted && !retried && can && S().settings.autoCompact) {   // the server said there is no room: compact once, send again
        retried = true; compactFirst = true;
        if (r.hasAny) mutate(convId, (c, m) => ({ messages: update(m, aid, (n) => ({ segments: n.segments.filter((_, i) => i !== r.segIndex) })) }));
        turn--; continue;
      }
      if (n > 1) break;
      const seg = r.seg;
      if (r.aborted || !seg || seg.error || seg.finish !== 'tool_calls' || !seg.toolCalls.length) break;
      st.phase = 'running tools'; st.started = true; bump();
      await runTools(convId, aid, r.segIndex, tools.map, ctl.signal);
      if (ctl.signal.aborted) break;
    }
  } finally {
    endStream(convId, st);
  }
}

// ------------------------------------------------------------------------------------------------- compaction (docs/ui.md 10)
const WEB_CHAT_SYSTEM = 'Provide requested file contents in the chat. Never try to create, modify, move, or delete files, and never claim to have done so.';
const apiOpts = () => ({ system: [WEB_CHAT_SYSTEM, S().settings.system].filter(Boolean).join('\n\n'), sendReasoning: S().settings.sendReasoning });
const nCtxNow = () => { const s = S(); return (s.hello && s.hello.n_ctx) || (s.props && s.props.default_generation_settings && s.props.default_generation_settings.n_ctx) || 0; };
const canCount = () => !!(S().hello && S().hello.api && S().hello.api.count_tokens);
const outputSeg = (g) => !g.error && g.kind !== 'compaction' && !!(String(g.content || '').trim() || (g.toolCalls || []).length);

// The prompt size of `msgs` as the next request would send them: counted by the server (exact: same template, tools and
// image spans), else estimated (an older server without /gaudium/count_tokens).
async function countPrompt(msgs, defs, extra = null, convId = S().conv.id) {
  if (canCount()) {
    const b = api.buildBody(msgs, sendSettings(convId), defs); delete b.stream; delete b.gaudium_steer;
    if (extra) Object.assign(b, extra);
    try { const r = await api.countTokens(b); return { n: r.n_prompt_tokens, nCtx: r.n_ctx, exact: true }; } catch { /* estimate */ }
  }
  return { n: estimateMessages(msgs, defs), nCtx: nCtxNow(), exact: false };
}

// what a compaction for this turn would cover: the passes of a tool loop so far (in-turn), else the history before its message
function compactionTarget(messages, aid) {
  const a = messages[aid]; const u = a && messages[a.parent];
  const inTurn = !!a && (a.segments || []).some(outputSeg);
  return { inTurn, target: inTurn ? pathTo(messages, aid) : (u && u.parent ? pathTo(messages, u.parent) : []) };
}
function canCompactFor(convId, aid) { const x = getConv(convId); return !!x && compactableCount(compactionTarget(x.messages, aid).target) > 0; }

// Before a pass: 'ok' (room, or nothing to compact) | 'aborted'. force: compact whatever the projection says.
async function ensureRoom(st, convId, aid, { force = false } = {}) {
  const s = chosen(); const nCtx = nCtxNow();
  if (!force && (!s.autoCompact || !nCtx)) return 'ok';
  const { messages } = getConv(convId);
  const { inTurn, target } = compactionTarget(messages, aid);
  if (!compactableCount(target)) return 'ok';   // nothing to compact: send as is (the server says so if it does not fit)
  if (!force) {
    const percent = compactPercent(s), reserve = reserveTokens(s, nCtx), tools = collectTools();
    const msgs = toApiMessages(pathTo(messages, aid), apiOpts());
    // a cheap estimate first; the exact count only when it comes near the threshold (the count uploads the images too)
    if (estimateMessages(msgs, tools.defs) + reserve < 0.6 * ((nCtx * percent) / 100)) return 'ok';
    st.phase = 'sending'; bump();
    const c = await countPrompt(msgs, tools.defs, null, convId);
    if (st.abort.signal.aborted) return 'aborted';
    if (!projection({ history: c.n, reserve, nCtx: c.nCtx || nCtx, percent }).over) return 'ok';
  }
  return compactInto(st, convId, aid, { inTurn, target, auto: !force });
}

function newCompaction(path, extra = {}) {
  return { id: uid('k'), role: 'compaction', segments: [], created: Date.now(), compacted: countMessages(path), request: requestSnapshot(), ...extra };
}
async function compactInto(st, convId, aid, { inTurn, target, auto }) {
  let targetId = aid;
  if (!inTurn) {   // a marker between the turns: above this turn's user message
    const c = newCompaction(target, { auto });
    mutate(convId, (cv, m) => ({ messages: insertAbove(m, m[aid].parent, c) }));
    targetId = c.id;
  }
  st.msgId = targetId;
  const r = await summarize(st, convId, targetId, target, { compacted: countMessages(target) });
  st.msgId = aid;
  return r.aborted ? 'aborted' : 'ok';
}

// Stream the summary of `srcPath` into `targetId`. The request is the conversation exactly as the chat sends it (same system,
// tools and template kwargs, so the engine reuses it as a cached prefix) + the instruction + an assistant opening it continues.
async function summarize(st, convId, targetId, srcPath, { focus = '', compacted = 0 } = {}) {
  const nCtx = nCtxNow(); const maxT = summaryMaxTokens(nCtx); const tools = collectTools();
  st.kind = 'compaction'; st.phase = 'sending'; bump();
  const cont = { continue_final_message: true, add_generation_prompt: false };
  const msgs = await fitForSummary(compactionMessages(srcPath, { ...apiOpts(), focus }), tools.defs, nCtx ? nCtx - maxT : Infinity, cont, st.abort.signal, convId);
  if (st.abort.signal.aborted) { markStopped(convId, targetId); return { aborted: true }; }
  const body = api.buildBody(msgs, sendSettings(convId), tools.defs, { logprobs: false, plain: true });
  Object.assign(body, cont, { max_tokens: maxT, gaudium_turn_prefill: false });   // its own turn is never reused: no background prefill
  return streamPass(st, convId, targetId, body, { kind: 'compaction', compacted, canCompact: false });
}

// The summarisation request must itself leave room for the summary: drop the reasoning first (the answers carry the facts),
// then shorten the longest texts in their middle. Data is not touched: only this one request is shortened.
async function fitForSummary(msgs, defs, budget, extra, signal, convId) {
  let m = msgs; let c = await countPrompt(m, defs, extra, convId);
  if (c.n <= budget || signal.aborted) return m;
  m = m.map((x) => { if (!x.reasoning_content) return x; const { reasoning_content: _r, ...y } = x; return y; });
  c = await countPrompt(m, defs, extra, convId);
  for (let i = 0; i < 12 && c.n > budget && !signal.aborted; i++) {
    const k = longestText(m, 2); if (k < 0) break;
    m = m.map((x, j) => (j === k ? elideMessage(x, Math.max(0.2, (0.9 * budget) / c.n)) : x));
    c = await countPrompt(m, defs, extra, convId);
  }
  return m;
}

function markStopped(convId, id) {
  const x = getConv(convId); if (!x || !x.messages[id] || (x.messages[id].segments || []).length) return;
  mutate(convId, (c, m) => ({ messages: update(m, id, { segments: [{ content: '', reasoning: '', toolCalls: [], finish: 'cancelled' }] }) }));
}

// Manual: "Compact conversation" (the ring's panel), /compact [focus], Ctrl+Shift+L
async function compactNow(focus = '') {
  if (S().streaming) { toast('A reply is streaming: wait for it or stop it, then compact.'); return; }
  const { conv, messages } = forTurn();
  const path = activePath(messages, conv.root);
  if (!compactableCount(path)) { toast(path.length ? 'Nothing new to compact since the last summary.' : 'Nothing to compact yet.'); return; }
  const c = newCompaction(path, { manual: true, ...(focus ? { focus } : {}) });
  commit(conv, addChild(messages, path[path.length - 1].id, c));
  const ctl = new AbortController();
  const st = newStreamState(conv.id, c.id, ctl, requestSnapshot());
  set({ streaming: st, expandCut: null });
  try { await summarize(st, conv.id, c.id, path, { focus, compacted: countMessages(path) }); }
  finally { endStream(conv.id, st); }
}

// ------------------------------------------------------------------------------------------------- the context ring
// The open chat's next turn before the draft: counted by the server for the shown path (+ an empty user message: the next
// turn's wrapper), cached by the path's state, stored with the chat (conv.ctx), else the last measured context.
const ctxCache = new Map();
let ctxTimer = 0, ctxSeq = 0;
const hashStr = (t) => { let h = 0; for (let i = 0; i < t.length; i++) h = (h * 31 + t.charCodeAt(i)) | 0; return (h >>> 0).toString(36); };
function ctxKeyOf(conv, path) {
  const leaf = path[path.length - 1]; const s = chosen();
  return [conv.id, leaf ? leaf.id : '-', leaf ? (leaf.segments || []).length : 0, hashStr(apiOpts().system), s.thinking, s.effort, s.sendReasoning ? 1 : 0, s.a2ui && a2uiOffered() ? 1 : 0,
    collectTools().defs.map((t) => t.function && t.function.name).join(',')].join('|');
}
function measuredContext(path) {
  for (let i = path.length - 1; i >= 0; i--) {
    const n = path[i];
    if (isCompaction(n)) { const g = nodeSummary(n); if (g) return estimateText(g.content) + estimateText(apiOpts().system) + 120; continue; }
    if (n.role !== 'assistant') continue;
    const segs = n.segments || [];
    for (let j = segs.length - 1; j >= 0; j--) {
      const g = segs[j];
      if (g.kind === 'compaction') { if (usableSummary(g)) return estimateText(g.content) + 400; continue; }
      if (g.timings && !g.error) return contextUsed(g.timings);
    }
  }
  return 0;
}
function nextTurnMessages(path) {
  const msgs = toApiMessages(path, apiOpts());
  const last = msgs[msgs.length - 1];
  if (!last || last.role === 'assistant' || last.role === 'system') msgs.push({ role: 'user', content: '' });
  return msgs;
}
function scheduleCtx(ms = 150) { clearTimeout(ctxTimer); ctxTimer = setTimeout(() => { refreshCtx().catch(() => { /* the ring keeps its value */ }); }, ms); }
async function refreshCtx() {
  const s = S();
  if (s.streaming && s.streaming.convId === s.conv.id) return;
  const { conv, messages } = current();
  const path = activePath(messages, conv.root);
  const key = ctxKeyOf(conv, path);
  const setBase = (used, exact) => { const b = S().ctxBase; if (!b || b.key !== key || b.used !== used || b.exact !== exact) set({ ctxBase: { convId: conv.id, key, used, exact } }); };
  if (!path.length) { setBase(0, true); return; }
  const hit = ctxCache.get(key) || (conv.ctx && conv.ctx.key === key ? { used: conv.ctx.used, exact: true } : null);
  if (hit) { ctxCache.set(key, hit); setBase(hit.used, hit.exact); return; }
  setBase(measuredContext(path), false);
  const seq = ++ctxSeq;
  const r = await countPrompt(nextTurnMessages(path), collectTools().defs);
  if (seq !== ctxSeq || S().conv.id !== conv.id || (S().streaming && S().streaming.convId === conv.id) || !r.exact) return;
  ctxCache.set(key, { used: r.n, exact: true });
  setBase(r.n, true);
  mutate(conv.id, (c) => ({ conv: { ...c, ctx: { key, used: r.n } } }), { now: false });
}
const countDraft = async (text) => { try { const r = await api.tokenize(text); return Array.isArray(r.tokens) ? r.tokens.length : null; } catch { return null; } };

async function runTools(convId, aid, segIndex, map, signal) {
  const calls = getConv(convId).messages[aid].segments[segIndex].toolCalls;
  const patch = (k, p) => mutate(convId, (c, m) => ({ messages: update(m, aid, (n) => ({ segments: n.segments.map((g, i) => (i !== segIndex ? g : { ...g, toolCalls: g.toolCalls.map((x, j) => (j === k ? { ...x, ...p } : x)) })) })) }));
  for (let k = 0; k < calls.length; k++) {
    if (signal.aborted) { patch(k, { status: 'skipped' }); continue; }
    const c = calls[k]; const prov = map.get(c.name);
    if (!prov) { patch(k, { status: 'error', error: callIsA2ui(c.name) ? 'The interface could not be read: pass surfaceId and components (a JSON array of component objects, one with the id "root").' : `No connected tool is called ${c.name}.` }); continue; }
    const stillEnabled = () => {
      if (prov.builtin) return S().settings.builtinTools;
      const srv = S().settings.mcpServers.find((s) => s.id === prov.serverId);
      return srv?.enabled && mcpClients.get(srv.id) === prov.client && mcpToolEnabled(srv, prov.tool);
    };
    if (!stillEnabled()) { patch(k, { status: 'skipped' }); continue; }
    const server = prov.server || 'built-in';
    patch(k, { server });
    let args = {};
    try { args = c.arguments ? JSON.parse(c.arguments) : {}; } catch { patch(k, { status: 'error', error: 'The model wrote arguments that are not valid JSON.' }); continue; }
    const key = `${server}/${c.name}`;
    if (S().settings.askTools && !S().settings.allowedTools.includes(key)) {
      patch(k, { status: 'ask' });
      const choice = await new Promise((resolve) => { asks.set(c.id || `${segIndex}-${k}`, resolve); signal.addEventListener('abort', () => resolve('abort'), { once: true }); });
      if (signal.aborted || choice === 'abort' || !stillEnabled()) { patch(k, { status: 'skipped' }); continue; }
      if (choice === 'deny') { patch(k, { status: 'denied' }); continue; }
      if (choice === 'always') setSetting('allowedTools', [...S().settings.allowedTools, key]);
    }
    patch(k, { status: 'running' });
    const t0 = performance.now();
    try {
      if (prov.builtin) patch(k, { status: 'done', result: await prov.builtin.run(args), ms: performance.now() - t0 });
      else { const r = await prov.client.call(c.name, args, signal); patch(k, { status: r.isError ? 'error' : 'done', result: r.text, error: r.isError ? r.text || 'the tool reported an error' : undefined, ms: performance.now() - t0 }); }
    } catch (e) { patch(k, { status: 'error', error: String(e.message || e), ms: performance.now() - t0 }); }
  }
}

// ------------------------------------------------------------------------------------------------- user actions
// The open chat, for an action that adds a message: in the cache, its day settled before the new message counts as the last one.
function forTurn() { const { conv, messages } = current(); const x = { conv: { ...conv, day: chatDay(conv, messages) }, messages }; cache.set(conv.id, x); return x; }
function send(text, atts) {
  if (S().streaming) return;
  const cmd = /^\/compact(?:\s+([\s\S]*))?$/.exec(String(text || '').trim());   // /compact [what to keep in particular]
  if (cmd && !atts.length) { compactNow((cmd[1] || '').trim()); return; }
  let { conv, messages } = forTurn();
  const path = activePath(messages, conv.root);
  const parent = path.length ? path[path.length - 1].id : conv.root;
  const u = { id: uid('u'), role: 'user', content: text, attachments: atts, created: Date.now() };
  messages = addChild(messages, parent, u);
  if (conv.title === 'New chat') conv = { ...conv, title: titleFrom(text || (atts[0] && atts[0].name)) };
  const a = newAssistant(); messages = addChild(messages, u.id, a);
  commit(conv, messages);
  try { localStorage.setItem('gaudium-ui.last', conv.id); } catch { /* no storage */ }
  run(conv.id, a.id);
}
// The interfaces (A2UI surfaces) of the open chat: the blocks of the shown path, applied in order (lib/a2ui.js).
let a2uiRt = null;
function a2uiFor(path, st) {
  a2uiRt = syncRuntime(a2uiRt, blocksOfPath(path, st ? { id: st.msgId, seg: st.seg } : null));
  return a2uiRt;
}
const act = {
  // a pressed button of an interface, and a report of what was wrong with one: each is a user turn the model answers
  a2uiSend: (msg) => send(wrapMessage(msg), []),
  a2uiReport: (errors) => send(errors.slice(0, 6).map((e) => wrapMessage(errorMessage(e))).join('\n'), []),
  copy: async (t) => { try { await navigator.clipboard.writeText(t); toast('Copied.'); } catch { toast('The browser refused the clipboard.'); } },
  nav: (id, d) => { const { conv, messages } = current(); commit(conv, switchSibling(messages, id, d), { now: false }); },
  regenerate: (aid) => {
    if (S().streaming) return;
    const { conv, messages } = forTurn(); const n = messages[aid]; if (!n) return;
    const a = newAssistant(); commit(conv, addChild(messages, n.parent, a)); run(conv.id, a.id);
  },
  // go on with one of several answers that asks for tools: only now do they run, under the rules of every tool call
  runHeld: (aid) => {
    if (S().streaming) return;
    const { conv, messages } = forTurn(); if (!heldCalls(messages[aid])) return;
    commit(conv, messages, { save: false, now: false });
    run(conv.id, aid, { held: true });
  },
  forkToken: (aid, segIndex, tokIdx, alt) => {
    if (S().streaming || !xrayOffered()) return;
    const { conv, messages } = forTurn();
    const n = messages[aid];
    const seg = n && n.segments && n.segments[segIndex];
    if (!n || !seg || !Array.isArray(seg.tokens)) return;
    const fp = forkPrefixForToken(seg.tokens, tokIdx, alt, { content: seg.content || '', reasoning: seg.reasoning || '' });
    if (!fp.forkable) { toast(fp.reason || 'Cannot fork from this token.'); return; }
    const res = forkAssistant(messages, aid, { ...fp, segIndex, request: requestSnapshot() });
    commit(conv, res.messages);
    run(conv.id, res.id);
  },
  editUser: (id, text) => {
    if (S().streaming) return;
    const { conv, messages } = forTurn(); const n = messages[id]; if (!n) return;
    const u = { id: uid('u'), role: 'user', content: text, attachments: n.attachments || [], created: Date.now() };
    let m = addChild(messages, n.parent, u); const a = newAssistant(); m = addChild(m, u.id, a);
    commit(conv, m); run(conv.id, a.id);
  },
  editAssistant: (id, text) => {
    const { conv, messages } = forTurn(); const n = messages[id]; if (!n) return;
    const a = { id: uid('a'), role: 'assistant', created: Date.now(), request: n.request, segments: [{ content: text, reasoning: '', toolCalls: [], finish: 'stop', edited: true }] };
    commit(conv, addChild(messages, n.parent, a));
  },
  remove: (id) => set({ confirm: { title: 'Delete this message?', body: 'It is removed with every reply and branch below it.', confirm: 'Delete', danger: true, onConfirm: () => { const { conv, messages } = current(); commit(conv, removeSubtree(messages, id)); } } }),
  toolAnswer,
  // after a 400 exceed_context_size_error: drop the failed pass, compact (above this turn, or the tool loop so far), run again
  compactRetry: (aid) => {
    if (S().streaming) return;
    const { conv, messages } = forTurn(); const a = messages[aid]; if (!a) return;
    const segs = a.segments || []; let k = segs.length;
    while (k > 0 && !outputSeg(segs[k - 1]) && segs[k - 1].kind !== 'compaction') k--;
    commit(conv, update(messages, aid, { segments: segs.slice(0, k) }));
    run(conv.id, aid, { compactFirst: true });
  },
  undoCompact: (id) => set({ confirm: { title: 'Undo this compaction?', body: 'The summary is removed and the requests send the whole conversation again. The messages after it stay where they are.', confirm: 'Undo compaction', onConfirm: () => { const { conv, messages } = current(); commit(conv, spliceOut(messages, id)); } } }),
  toggleCut: (id) => set({ expandCut: S().expandCut === id ? null : id }),
  skipReasoning: async () => { const st = S().streaming; if (!st || !st.seg || !st.seg.id) return; try { const r = await api.skipReasoning(st.seg.id); if (!r.success) toast(r.message || 'Could not skip the reasoning.'); } catch (e) { toast(e.message); } },
};
function stop() { const st = S().streaming; if (st) st.abort.abort(); }

const railAct = {
  newChat, open: openConv,
  del: (id) => set({ confirm: { title: 'Delete this chat?', body: 'It is removed from this browser. Export it first to keep a copy.', confirm: 'Delete chat', danger: true, onConfirm: async () => {
    await db.deleteConversation(id); cache.delete(id); if (S().conv.id === id) newChat(); refreshList(); } } }),
  rename: (id, title) => { const x = getConv(id) || { conv: S().convs.find((c) => c.id === id) }; if (!x || !x.conv) return;
    if (x.messages) commit({ ...x.conv, title }, x.messages); else db.loadTree(id).then((m) => { cache.set(id, { conv: { ...x.conv, title }, messages: m }); scheduleSave(id, 0); }); },
  renaming: null, renamed: () => set({ renaming: null }),
  importFile: async (f) => { try { const n = await db.importConversations(JSON.parse(await f.text())); await refreshList(); toast(`Imported ${n} chat${n === 1 ? '' : 's'}.`); } catch (e) { toast(e.message || 'That file could not be imported.'); } },
  exportAll: async () => { download(`gaudium-chats-${stamp()}.json`, await db.exportConversations()); },
  openCard: () => set({ dialog: 'card' }), openSettings: () => set({ dialog: 'settings' }),
};
async function exportCurrent() {
  const { conv } = current(); if (!S().saved) { toast('Nothing to export yet.'); return; }
  scheduleSave(conv.id, 0); await new Promise((r) => setTimeout(r, 60));
  download(`gaudium-${conv.title.replace(/[^\w-]+/g, '-').slice(0, 40)}-${stamp()}.json`, await db.exportConversations([conv.id]));
}

// ------------------------------------------------------------------------------------------------- server + events
async function loadProps() {
  for (let i = 0; ; i++) {
    try { const p = await api.getProps(); set({ props: p, propsError: null, needKey: false }); return; }
    catch (e) {
      if (e.status === 401 || e.status === 403) { set({ needKey: true }); return; }
      set({ propsError: api.isUnreachable(e) ? `${api.UNREACHABLE} This page tries again by itself.` : e.status === 503 ? 'The server is loading the model…' : e.message });
      await new Promise((r) => setTimeout(r, Math.min(5000, 1000 + i * 500)));
    }
  }
}
let events = null;

// ------------------------------------------------------------------------------------------------- an old page
const PAGE = ownPage();
let attached = 0;   // files in the message box
const typed = () => { const box = document.querySelector('#composer-input'); return box ? box.value : ''; };
// The page is loaded again with the open chat and the text of the message box. What cannot be kept is named first.
// `agreed`: the loss the user said yes to. The chat or the text may change while the question is open, so what is lost is
// looked up again right before the reload, and another loss is another question.
async function reloadPage(agreed = null) {
  if (S().streaming) return;
  try { await saveNow(); } catch (e) { toast(`Could not save the chat, the page stays: ${e.message}`); return; }
  const inMemory = await db.chatsInMemory();
  // (from here to the reload nothing waits: what is kept is what the page shows)
  const text = typed(), open = S().conv.id;
  const textKept = keepForReload(S(), text, { stored: !inMemory.length });
  const chats = inMemory.filter((id) => !textKept || id !== open);
  const loss = lossText({ textKept, text, chats: chats.length, files: attached, editing: !!document.querySelector('.msg textarea') });
  const what = JSON.stringify([loss, chats]);
  if (!loss || what === agreed) { location.reload(); return; }
  takeKept();   // (kept again when the reload really comes)
  set({ confirm: { title: 'Reload the page?', body: loss, confirm: 'Reload', onConfirm: () => reloadPage(what) } });
}
// The state of the event stream. A stream that is down for a few seconds means the server is away (a restart, a stop, the network).
const DOWN_MS = 3500;
function onStream(state) {
  const down = state === 'error' ? S().downSince || Date.now() : 0;
  set({ events: state, downSince: down, ...(down ? { now: Date.now() } : {}) });
}
const serverDown = (s) => !!s.downSince && Math.max(s.now || 0, Date.now()) - s.downSince > DOWN_MS;
const engineMoves = (e) => !!e && (!!(e.load && e.load.active) || !!e.switching_to || ['queued', 'loading', 'stopping'].includes(e.state));
const setEngine = (e) => set({ engine: e, engineAt: Date.now() });
// What the button of Engine & Model started: it goes on when that screen is closed, and the header shows it (lib/setupjob.js)
const jobs = setupJobs({
  api: { read: api.readEngine, change: api.changeEngine, load: api.loadModel, engine: api.getEngine, stopping: api.stopping, fusion: api.getDFusion, setFusion: (mode) => api.setDFusion('modes', mode) },
  onEngine: (e) => { if (S().downSince) set({ downSince: 0 }); setEngine(e); },   // (it answered: back before the event stream is)
  onChange: (job) => {
    set({ job });
    if (job && job.ended === 'ok') loadProps();
    if (!job || S().dialog === 'card') return;
    if (job.ended === 'error') toast(`${job.plan.label} did not load. Open “Engine & Model” for the reason.`);
    else if (job.ended) jobs.clear();
  },
});
let pendingLive = null;   // {convId, msgId, seg, job, until}: a finished reply awaiting its final profile
const jobById = new Map();   // req_id -> job number from `request` events (bounded)
function onEvent(ev) {
  const st = S().streaming;
  switch (ev.type) {
    case 'hello': {
      // a model that has just become ready (another one, or the first load of a lazy server): its /props are read again, since
      // its load decides which NIC-core features it has (lib/insight.js)
      const prev = S().hello;
      set({ hello: ev });
      if (prev && ev.state === 'ready' && !(prev.state === 'ready' && prev.model === ev.model)) loadProps();
      break;
    }
    case 'engine': {
      const p = S().props, prev = S().engine;
      const loadDone = !!(prev && prev.load && prev.load.active && ev.load && !ev.load.active);
      set({ engine: ev, engineAt: Date.now(), ...(ev.telemetry ? { telemetry: ev.telemetry } : {}) });
      if (ev.state === 'ready' && ((ev.model && p && p.model_alias && ev.model !== p.model_alias) || loadDone)) loadProps();
      break;
    }
    case 'telemetry': set({ telemetry: ev }); break;
    case 'live':
      set({ live: ev });
      // a record counts for a reply only when it carries the decode profile (HBM flow, step split): the prefill-phase record, and the
      // record of the background turn re-render that follows a reply, have a prefill-only profile and used to overwrite the good one
      if (st && ev.record && (st.job == null || ev.job === st.job) && (hasStepProfile(ev.record) || !hasStepProfile(st.rec))) { st.rec = ev.record; bump(); }
      else if (pendingLive && hasStepProfile(ev.record) && (pendingLive.job == null || ev.job === pendingLive.job) && Date.now() < pendingLive.until) {   // the engine's final record arrived after [DONE]
        const p = pendingLive;
        if (ev.final || !hasStepProfile(st && st.rec)) pendingLive = null;
        mutate(p.convId, (c, m) => ({ messages: p.msgIds.reduce((all, id) => update(all, id, (n) => ({ segments: n.segments.map((g, i) => (i === p.seg && (ev.final || !hasStepProfile(g.live)) ? { ...g, live: ev.record } : g)) })), m) }), { now: false });
      }
      break;
    case 'switch': if (st && (st.job == null || ev.job === st.job)) { st.switchStep = ev.step; bump(); } break;
    // running totals of the request's optional sections (moe, ple, qsa; docs/server.md 7.8): the readout's model panel follows them
    case 'sections': if (st && (st.job == null || ev.job === st.job)) { st.sections = ev; bump(); } break;
    case 'request':
      if (ev.id && ev.job != null) {
        jobById.set(ev.id, ev.job);
        if (jobById.size > 32) jobById.delete(jobById.keys().next().value);
      }
      if (st && !ev.background) {
        if (ev.id && st.seg && st.seg.id === ev.id) { st.job = ev.job; st.jobExact = true; }
        else if (!st.jobExact && st.job == null && (ev.phase === 'queued' || ev.phase === 'prefill')) { st.job = ev.job; }
      }
      break;
    default: break;
  }
}

function onKey(e) {
  // The setup dialog owns dismissal and the decision to discard edits.
  if (S().dialog === 'card') return;
  const mod = e.ctrlKey || e.metaKey; const k = e.key.toLowerCase();
  const typing = /^(input|textarea|select)$/i.test((e.target && e.target.tagName) || '');
  if (mod && e.shiftKey && k === 'o') { e.preventDefault(); newChat(); }
  else if (mod && !e.shiftKey && k === 'k') { e.preventDefault(); set({ railOpen: true, searchKey: S().searchKey + 1 }); }
  else if (mod && k === ',') { e.preventDefault(); set({ dialog: 'settings' }); }
  else if (mod && e.shiftKey && k === 'e') { e.preventDefault(); if (S().saved) set({ railOpen: true, renaming: S().conv.id }); }
  else if (mod && e.shiftKey && k === 's') { e.preventDefault(); exportCurrent(); }
  else if (mod && e.shiftKey && k === 'd') { e.preventDefault(); if (S().saved) railAct.del(S().conv.id); }
  else if (mod && e.shiftKey && k === 'g') { e.preventDefault(); set({ dialog: 'card' }); }
  else if (mod && e.shiftKey && k === 'l') { e.preventDefault(); compactNow(); }
  else if (mod && !e.shiftKey && k === 'b') { e.preventDefault(); set({ railOpen: !S().railOpen }); }
  else if (mod && (k === '/' || k === '?')) { e.preventDefault(); set({ dialog: 'shortcuts' }); }
  else if (!mod && !typing && k === '/' && !S().dialog) { e.preventDefault(); set({ focusKey: S().focusKey + 1 }); }
  else if (k === 'escape' && S().streaming && !S().dialog) { stop(); }
}

export async function boot() {
  document.addEventListener('keydown', onKey);
  onLibsReady(() => set({ tick: S().tick + 1, libs: (S().libs || 0) + 1 }));
  const mq = window.matchMedia('(prefers-color-scheme: dark)');
  mq.addEventListener('change', () => set({ themeKey: effectiveDark() ? 'd' : 'l' }));
  setInterval(() => { if (S().streaming || (S().engine && (S().engine.state !== 'ready' || S().engine.busy)) || S().dialog === 'card' || S().downSince || S().job) set({ now: Date.now() }); }, 1000);
  // a load is followed also where the event stream is slow or cut (a proxy, a restart)
  setInterval(async () => { if (!document.hidden && (engineMoves(S().engine) || serverDown(S()))) { try { setEngine(await api.getEngine()); } catch { /* shown by the stream's state */ } } }, 3000);
  document.addEventListener('click', (e) => {   // code-block copy buttons (rendered markdown)
    const b = e.target.closest && e.target.closest('[data-copy]'); if (!b) return;
    const code = b.closest('.code').querySelector('code');
    navigator.clipboard.writeText(code ? code.innerText : '').then(() => { b.textContent = 'Copied'; setTimeout(() => { b.textContent = 'Copy'; }, 1200); }, () => toast('The browser refused the clipboard.'));
  });
  events = api.connectEvents(onEvent, onStream);
  loadProps();
  if (kept && kept.listed) commit(fresh.conv, fresh.messages, { now: false });   // back into the list of a browser that stores no chats
  const before = choice;
  const list = await db.listConversations();
  set({ convs: list });
  let last = null; try { last = kept ? kept.open : localStorage.getItem('gaudium-ui.last'); } catch { last = null; }
  // the last chat opens by itself only while nothing else was opened or written
  const untouched = () => !S().saved;
  if (before === choice && untouched() && last && list.find((c) => c.id === last)) openConv(last, untouched);
  for (const srv of S().settings.mcpServers) if (srv.enabled) mcpConnect(srv);
}

// ------------------------------------------------------------------------------------------------- views
// what the readout will show for this model, in one sentence (from its description; the older wording when there is none)
function helloText(desc) {
  const parts = ['tokens per second'];
  if (!desc.known || desc.drafters.length) parts.push('tokens per decode step and how many drafts were accepted', desc.known && !hasDrafter(desc, 'df') && !hasDrafter(desc, 'ds') ? 'which head proposes them' : 'which drafter is proposing them');
  // the expert placement is shown only when the experts are split between the card and another place
  if (desc.moe && expertsSplit(desc.moe.placement)) parts.push('where the experts run (card or host) and the host work per step');
  parts.push("how much of the card's HBM bandwidth each step uses");
  return `Every reply shows what the engine is doing while it writes: ${parts.slice(0, -1).join(', ')}, and ${parts[parts.length - 1]}.`;
}
function Hello({ hello, props, onPick, desc }) {
  const ei = engineInfo();
  const n = hello ? hello.n_ctx : props && props.default_generation_settings && props.default_generation_settings.n_ctx;
  const starters = [
    ['Explain speculative decoding to a new engineer', 'with a small worked example'],
    ['Write a Python function that merges overlapping intervals', hasDrafter(desc, 'df') ? `code: ${dfFamilyName(desc)} drafts run long here` : 'code'],
    ['Tell me a short fable about a lighthouse keeper', 'story'],
    ['Derive the closed form of the sum 1 + 2 + … + n', 'math, rendered'],
  ];
  const facts = modelFacts(desc);
  return html`<div class="hello">
    <h1>${desc.name || 'The model'} on one Gaudi 2, with an engine built for the chip.</h1>
    <p>${helloText(desc)}</p>
    <div class="facts">${hello ? html`${ei.precision || desc.precision.weights ? html`<span>${readoutFormats(desc, ei.precision).weights}</span>` : null}<span>${fmtInt(n)} tokens of context</span>${ei.greedy ? html`<span>greedy: ${methodInfo(ei.greedy).label}</span>` : null}${ei.sampled ? html`<span>sampled: ${methodInfo(ei.sampled).label}</span>` : null}${facts.map((f) => html`<span>${f}</span>`)}${hello.vision ? html`<span>vision on</span>` : null}${hello.backend === 'mock' ? html`<span>mock replay</span>` : null}` : null}</div>
    <div class="starters">${starters.map(([t, s]) => html`<button class="starter" onClick=${() => onPick(t)}>${t}<small>${s}</small></button>`)}</div>
  </div>`;
}

function CardPill({ engine, down, load, job, events, onClick, now, engineAt, precision, formats }) {
  const e = engine || {};
  const st = restarting(job) ? 'restarting' : down ? 'offline' : e.state || (events === 'error' ? 'offline' : 'connecting');
  const elapsed = Math.round((e.state_for_s || 0) + Math.max(0, (now - (engineAt || now)) / 1000));
  const bi = busyInfo(engine, engineAt, now);
  const wait = !down && job && !job.ended && (job.waiting || !(load && load.active));   // the button's own work before and between loads
  const text = wait ? `${job.plan.label}: ${job.waiting ? 'waiting to load' : 'setting up'}`
    : !down && load && load.active ? `loading ${load.model} ${load.seconds} s`
    : bi && st === 'ready'
    ? `${bi.kind === 'compile' ? 'compiling' : 'busy'} ${Math.round(bi.elapsed)} s`
    : ({ ready: e.mock && !e.available ? 'mock replay' : 'card ready', parked: 'card parked', queued: 'waiting for the card', loading: `warming up ${elapsed} s`, stopping: 'releasing the card', failed: 'engine failed', offline: 'server not reachable', restarting: 'server restarting', connecting: 'connecting' }[st] || st);
  const moves = wait || (!down && load && load.active);
  const cls = moves || (bi && st === 'ready') ? 'warn' : st === 'ready' ? 'ok' : st === 'failed' || st === 'offline' ? 'bad' : 'warn';
  const title = st === 'restarting' ? `The server restarts with the new settings, then it loads ${job.plan.label}.` : down ? `${api.UNREACHABLE} This page tries again by itself.` : load && load.active ? `Loading ${load.model} since ${load.clock}, started ${load.by}` : bi ? `${bi.headline}: ${bi.recipe} (${Math.round(bi.elapsed)} s) — click for details` : 'Engine & Model (Ctrl+Shift+G)';
  return html`<button class="cardpill" onClick=${onClick} title=${title}>
    <span class=${cx('dot', cls, (st === 'queued' || st === 'loading' || st === 'stopping' || moves || !!bi) && 'pulse')}></span>
    <span class="label">${text}</span>${precision && st === 'ready' && !bi && !moves ? html`<span class="mono" title=${formats.weights}>${precision}</span>` : null}
  </button>`;
}

export function App() {
  const [, force] = useState(0);
  useEffect(() => store.sub(() => force((x) => x + 1)), []);
  const s = S();
  const scroller = useRef(null);
  const path = activePath(s.messages, s.conv.root);
  const st = s.streaming && s.streaming.convId === s.conv.id ? shownAnswer(s.streaming, path) : null;   // (of several answers, the one on the screen)
  const busy = !!s.streaming;
  const down = serverDown(s) || !!(s.job && !s.job.ended && s.job.waiting === 'server'), loading = loadInfo(s.engine, api.tabId(), s.engineAt, Math.max(s.now || 0, s.engineAt || 0));
  const ei = engineInfo();
  const desc = useMemo(() => modelDesc(s.hello, s.engine), [s.hello, s.engine && s.engine.info]);
  setDfName(dfFamilyName(desc));   // the df family's name in every method label below (DFlash or DFlash2: the drafter this engine loaded)
  const precision = precisionShort(desc, ei.precision);
  const mine = chosen(), changed = changedOptions(s.settings, servedModel());
  const drafts = draftNow(mine);
  // (with the draft tokens there is a control that turns drafts off: the methods are the ways to draft)
  const methods = (loadedMethods(mine) || []).filter((m, _, all) => m !== '0' || !drafts.range || !drafts.range.max || all.length === 1);
  const effSet = effSettings(mine);
  const efforts = useMemo(() => effortLevels(s.props), [s.props]);
  const vision = !s.props || !s.props.modalities || s.props.modalities.vision !== false;
  const audio = !!(s.props && s.props.modalities && s.props.modalities.audio);   // only when the server advertises audio support
  const video = vision && !!(s.props && s.props.modalities && s.props.modalities.video);   // animations and video files as video parts
  const limits = useMemo(() => { setVisionLimits(s.props); setAudioLimits(s.props); return visionLimits(s.props); }, [s.props]);
  const a2ui = a2uiFor(path, st);
  const view = useMemo(() => ({ settings: s.settings, formats: readoutFormats(desc, ei.precision), desc, themeKey: s.themeKey + (s.libs || 0), mock: s.hello && s.hello.backend === 'mock', defaultMethod, nCtx: s.hello ? s.hello.n_ctx : 0, a2ui, xray: xrayOffered() }), [s.settings, s.hello, s.props, s.themeKey, s.libs, precision, desc, a2ui]);
  const liveView = st ? { ...view, engine: s.engine, engineAt: s.engineAt, now: s.now, engineReady: !s.engine || s.engine.state === 'ready', canSkip: !st.answers && !!(s.hello ? s.hello.supports_inject : true), telemetry: s.telemetry } : view;
  // the chat follows the stream while the reader is at the bottom (a new chat or a new turn starts there)
  const streamedHere = useRef(false);   // the open chat had a stream in the last render
  const glide = streamedHere.current && !st; streamedHere.current = !!st;
  const onScroll = useFollow(scroller, { key: `${s.conv.id}:${path.length}`, glide });
  const toolCount = collectTools().defs.length;
  // the context ring: live from the stream, else the counted next turn of this chat (+ the draft, added by the composer)
  const nCtx = nCtxNow();
  const ctxKey = ctxKeyOf(s.conv, path);
  useEffect(() => { if (!st) scheduleCtx(); }, [ctxKey, !!st, s.hello && s.hello.api && s.hello.api.count_tokens]);
  const base = s.ctxBase && s.ctxBase.convId === s.conv.id ? s.ctxBase : null;
  // (while streaming in steps of 0.1 % of the context: the same arc to the eye, far fewer DOM writes than one per chunk)
  const liveStep = Math.max(1, Math.ceil(nCtx / 1000));
  const ring = { nCtx, used: st && st.ctxUsed != null ? Math.floor(st.ctxUsed / liveStep) * liveStep : base ? base.used : 0, live: !!st, exact: !!(base && base.exact),
    canCompact: !busy && compactableCount(path) > 0, auto: s.settings.autoCompact, at: compactPercent(s.settings) };
  const cutAt = displayCut(path);
  const cutId = cutAt > 0 ? path[cutAt].id : null;
  const expanded = cutId != null && s.expandCut === cutId;
  // the NIC-core readouts (lib/insight.js): the streaming reply's, else the last reply's of this chat
  const steerProps = activeSteerProps(s.props, s.hello);
  const steerChip = steerChipState(steerProps, s.conv.steer);
  const offered = insightOffered(s.props);
  const insightOn = anyInsight(offered) && s.settings.insight !== false;
  // a feature this model was loaded without is said so in the same place (only on a server that runs it for other models)
  const weights = s.props && s.props.weight_patch;
  const insightShown = (insightOn || weights || offered.unavailable.length > 0) && s.settings.insight !== false;
  const lastInsight = (k) => { for (let i = path.length - 1; i >= 0; i--) { const segs = path[i].segments || []; for (let j = segs.length - 1; j >= 0; j--) if (segs[j].insight && segs[j].insight[k]) return segs[j].insight[k]; } return null; };
  const radarNow = insightOn ? ((st && st.seg && st.seg.insight && st.seg.insight.radar) || lastInsight('radar')) : null;
  const mindShown = insightOn ? mindView(st && st.seg && st.seg.insight && st.seg.insight.mind, lastInsight('mind'), offered.mind, !!st) : { mind: null, info: offered.mind };
  const steerShown = insightOn ? steerView(st && st.seg && st.seg.insight && st.seg.insight.steer, lastInsight('steer'), offered.steer) : { st: null, info: offered.steer };
  // a change of the live steering control (docs/steering.md): the server answers with the patch as it now stands
  const setWeights = async (name, strength) => {
    const model = S().props.model_alias;
    set({ weightsBusy: true, weightsError: null });
    try {
      const r = await api.setSteer(weightBody(model, name, strength));
      const p = S().props;
      if (p && model === p.model_alias) set({ props: { ...p, weight_patch: r.weight_patch } });
    } catch (e) { set({ weightsError: e.message || 'Weight change failed.' }); }
    finally { set({ weightsBusy: false }); }
  };
  const setSteer = async (change) => {
    set({ steerBusy: true, steerError: null });
    try {
      // (the model whose patch is on the screen, not whichever the server takes by default)
      const p = S().props;
      const r = await api.setSteer(controlBody(change, p && p.model_alias));
      set({ steerBusy: false, ...(p && S().props && p.model_alias === S().props.model_alias && p.insight && r && r.steer ? { props: { ...S().props, insight: { ...p.insight, steer: r.steer } } } : {}) });
    } catch (e) { set({ steerBusy: false, steerError: e.message || 'The control could not be set.' }); }
  };
  const pickChunk = async (chunk) => {
    if (!radarNow) return;
    // only the latest pick's reply is shown: an earlier one answering late must not put its text under this highlight
    const seq = ++passagePicks;
    const latest = () => seq === passagePicks;
    const r = chunkRange(chunk, radarNow.chunkTokens);
    set({ passage: { convId: s.conv.id, chunk, from: r.from, to: r.to, text: null } });
    // a minimap without a request number is one saved before the server sent it: its context cannot be told from another's
    if (radarNow.job == null) { set({ passage: { convId: s.conv.id, chunk, from: r.from, to: r.to, text: null, error: 'This minimap was saved without its request number: its text can no longer be looked up.' } }); return; }
    try { const p = await api.getPassage(r.from, r.to, radarNow.job); if (latest()) set({ passage: { convId: s.conv.id, chunk, from: p.from, to: p.to, text: p.text } }); }
    catch (e) { if (latest()) set({ passage: { convId: s.conv.id, chunk, from: r.from, to: r.to, text: null, error: e.status === 409 ? 'The server no longer holds this reply\'s context (another request has run since): its text can no longer be looked up.' : (e.message || 'The passage could not be read.') } }); }
  };
  const renderMsg = (m) => {
    const sib = siblings(s.messages, m.id);
    return m.role === 'user' ? html`<${UserMessage} key=${m.id} m=${m} sib=${sib} act=${act} busy=${busy} />`
      : html`<${AssistantMessage} key=${m.id} m=${m} sib=${sib} act=${act} busy=${busy} live=${st && st.msgId === m.id ? { ...st } : null} view=${st && st.msgId === m.id ? liveView : view} />`;
  };
  return html`<div class=${cx('shell', s.railOpen ? 'rail-open' : 'rail-closed')}>
    <${Sidebar} convs=${s.convs} curId=${s.saved ? s.conv.id : null} query=${s.query} setQuery=${(q) => set({ query: q })} act=${{ ...railAct, renaming: s.renaming }} searchKey=${s.searchKey} observatoryOff=${observatoryUnavailable(s.props)} />
    <div class="scrim" onClick=${() => set({ railOpen: false })}></div>
    <div class=${cx('workspace', insightShown && s.insightOpen && 'insight-open')}>
    <main class="main">
      <header class="topbar">
        <button class="icon-btn" title="Sidebar (Ctrl+B)" aria-label="Toggle the sidebar" onClick=${() => set({ railOpen: !s.railOpen })}><${Icon} name="sidebar" /></button>
        <div class="title">${s.saved ? s.conv.title : 'New chat'}<small>${s.hello ? s.hello.model : ''}</small></div>
        ${xrayOffered() ? html`<button class=${cx('icon-btn xray-btn', s.settings.xray && 'on')} title=${s.hello && s.hello.logprobs === false ? 'Brain Scan X-Ray mode (this model reports no logprobs)' : 'Toggle Brain Scan X-Ray mode (entropy shading, alternate branches, fork, MoE placement)'} aria-pressed=${!!s.settings.xray} onClick=${() => setSetting('xray', !s.settings.xray)}><${Icon} name="brain" /></button>` : null}
        <${CardPill} engine=${s.engine} down=${down} load=${loading} job=${s.job} events=${s.events} now=${s.now} engineAt=${s.engineAt} precision=${precision} formats=${view.formats} onClick=${() => set({ dialog: 'card' })} />
        <button class="icon-btn" title=${`Theme: ${s.settings.theme}`} aria-label="Switch theme" onClick=${() => setSetting('theme', s.settings.theme === 'system' ? (effectiveDark() ? 'light' : 'dark') : s.settings.theme === 'dark' ? 'light' : 'dark')}><${Icon} name=${effectiveDark() ? 'sun' : 'moon'} /></button>
        <button class="icon-btn" title="New chat (Ctrl+Shift+O)" aria-label="New chat" onClick=${newChat}><${Icon} name="plus" /></button>
      </header>
      ${isOld(PAGE, s.hello) && s.pageLater !== s.hello.ui.page ? html`<${OldPageNotice} busy=${busy} onReload=${() => reloadPage()} onLater=${() => set({ pageLater: s.hello.ui.page })} />` : null}
      <div class="chat-body">
      <div class="scroller" ref=${scroller} onScroll=${onScroll}>
        <div class="column">
          ${s.propsError ? html`<div class="err"><b>Server</b>: ${s.propsError}</div>` : null}
          ${!path.length ? html`<${Hello} hello=${s.hello} props=${s.props} desc=${desc} onPick=${(t) => send(t, [])} />` : null}
          ${cutId ? html`<div class="compact-divider" key="cut-divider"><button class="compact-toggle" aria-expanded=${expanded} onClick=${() => act.toggleCut(cutId)}
              title=${expanded ? 'Fold the earlier messages again' : 'Show the messages the summary replaces (they stay in this chat; requests send only the summary)'}>
              <${Icon} name=${expanded ? 'up' : 'down'} />${countMessages(path.slice(0, cutAt))} earlier messages compacted<span class="sep">·</span>${expanded ? 'hide' : 'show'}</button></div>` : null}
          ${cutId && expanded ? html`<div class="compacted" key="cut-earlier">${path.slice(0, cutAt).map(renderMsg)}</div>` : null}
          ${(cutId ? path.slice(cutAt) : path).map(renderMsg)}
        </div>
      </div>
      ${st && s.settings.telemetry ? html`<${LiveDock} live=${{ ...st }} m=${s.messages[st.msgId]} view=${liveView} collapsed=${s.dockCollapsed}
        onToggle=${() => { saveDockCollapsed(!s.dockCollapsed); set({ dockCollapsed: !s.dockCollapsed }); }} />` : null}
      <${Composer} settings=${effSet} thinkingWhy=${thinkingFixed(s.props)} drafts=${drafts} onDrafts=${setDraft} defaultMethodName=${defaultMethod(effSet)} setSetting=${setSetting} busy=${busy} onSend=${send} onStop=${stop} methods=${methods} efforts=${efforts} vision=${vision} audio=${audio} video=${video} limits=${limits}
        greedyOnlyList=${ei.greedyOnly} methodPlan=${methodPlan(mine)} changed=${changed.filter((o) => !o.here)} openReplies=${() => set({ dialog: 'settings', settingsTab: 'replies' })} docked=${!!(st && s.settings.telemetry && !s.dockCollapsed)}
        steer=${steerChip} onToggleSteer=${() => setChatSteer(s.conv.id, { enabled: !steerChip.on })}
        toolCount=${toolCount} notify=${toast} onFiles=${(n) => { attached = n; }} focusKey=${s.focusKey} draftKey=${s.conv.id} modelName=${desc.name} engineStatus=${engineStatus(s.engine, s.hello, desc.name, s.engine ? (s.engine.state_for_s || 0) + Math.max(0, (s.now - (s.engineAt || s.now)) / 1000) : 0)}
        ring=${ring} countDraft=${countDraft} onCompact=${() => compactNow()} openContextSettings=${() => set({ dialog: 'settings', settingsTab: 'context' })} />
      </div>
    </main>
      ${insightShown ? html`<div class="readouts-rail">
        <button class="btn readouts-handle" aria-expanded=${s.insightOpen}
          onClick=${() => set({ insightOpen: !s.insightOpen })}>
          <${Icon} name=${s.insightOpen ? 'right' : 'left'} />${s.insightOpen ? 'Hide model insights' : 'Show model insights'}
        </button>
        ${s.insightOpen ? html`<${InsightPanel} tab=${s.insightTab} onTab=${(id) => { saveInsightTab(id); set({ insightTab: id }); }} offered=${offered} radar=${radarNow} mind=${mindShown.mind} mindInfo=${mindShown.info} live=${!!(st && st.seg && st.seg.insight)} running=${!!st} none=${st && st.seg && st.seg.insight && st.seg.insight.none} passage=${s.passage && s.passage.convId === s.conv.id ? s.passage : null}
          onPick=${pickChunk} probe=${s.mindProbe} onProbe=${(name) => set({ mindProbe: name })} themeKey=${s.themeKey}
          weights=${weights} weightKey=${s.props && s.props.model_alias} weightsBusy=${busy || !!s.weightsBusy} weightsError=${s.weightsError} onWeights=${setWeights} onRefresh=${loadProps}
          steer=${steerShown.st} steerInfo=${steerShown.info} onSteer=${setSteer} chatSteer=${s.conv.steer} onChatSteer=${(change) => setChatSteer(s.conv.id, change)} steerBusy=${!!s.steerBusy} steerError=${s.steerError} steerMap=${s.steerMap} onSteerMap=${(v) => set({ steerMap: v })} />` : null}
      </div>` : null}
    </div>
    ${s.dialog === 'settings' ? html`<${SettingsDialog} tab0=${s.settingsTab} settings=${effSet} vision=${vision} video=${video} set=${setSetting} onClose=${() => set({ dialog: null, settingsTab: null })} props=${s.props}
        reply=${{ tools: toolCount, greedy: predictedGreedy(mine) || (methodPlan(mine) || {}).kind === 'greedy', ghost: ghostWanted(s.props, mine), insight: insightWanted(s.props, mine), model: desc.name || servedModel(), changed, idle: idleOptions(s.settings, servedModel()), onReset: resetReply, methods, efforts, drafts, onDrafts: setDraft, greedyMethod: ei.greedy, sampledMethod: ei.sampled, greedyOnlyList: ei.greedyOnly }}
        mcp=${s.mcp} proxyEnabled=${!!(s.props && s.props.cors_proxy_enabled)}
        mcpAct=${{ connect: mcpConnect, deleteAll: () => set({ confirm: { title: 'Delete all chats?', body: 'Every chat in this browser is removed. Export them first to keep a copy.', confirm: 'Delete all', danger: true, onConfirm: async () => { await db.deleteAll(); cache.clear(); newChat(); refreshList(); } } }) }} />` : null}
    ${s.dialog === 'card' ? html`<${CardDialog} engine=${s.engine} telemetry=${s.telemetry || (s.engine && s.engine.telemetry)} hello=${s.hello} live=${s.live} now=${s.now} engineAt=${s.engineAt} desc=${desc} props=${s.props} onClose=${() => { set({ dialog: null }); jobs.clear(); }}
        jobs=${jobs} job=${s.job} loading=${loading} online=${!down}
        onAction=${async (a) => { try { const r = await api.engineAction(a); toast(r.message || a); } catch (e) { toast(e.message); } }} />` : null}
    ${s.dialog === 'shortcuts' ? html`<${ShortcutsDialog} onClose=${() => set({ dialog: null })} />` : null}
    ${s.confirm ? html`<${ConfirmDialog} ...${s.confirm} onClose=${() => set({ confirm: null })} />` : null}
    ${s.needKey ? html`<${KeyDialog} error=${s.keyError} onSave=${(k) => { setSetting('apiKey', k); set({ needKey: false, keyError: '' }); loadProps(); if (events) events.reopen(); }} />` : null}
    ${s.toast ? html`<div class="toast" role="status">${s.toast}</div>` : null}
  </div>`;
}
