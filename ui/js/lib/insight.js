// Readouts of the features on the card's NIC cores (docs/context-radar.md): what the server offers, what a request asks
// for, and the state the panels draw. Pure functions, no DOM.
//
// The server says in /props what it offers (`insight`); a request asks with `gaudium_insight: true`; chunks of the reply's
// stream then carry `gaudium_insight` members. The radar's member holds one byte of heat per chunk of the context
// (base64): how far the chunk's score for the current decode step stands above the middle of all chunks.
// Activation steering has its own file (lib/steer.js); its patch and its readings come and go through the functions here.
import { steerOffered, steerUnavailable, applySteer } from './steer.js';

// What the server offers for the model of these props:
// { radar: bool, mind: null | { layer, probes: [{ name, title, appliesTo, what, heldOut }] }, steer: null | the patch
//   (lib/steer.js steerOffered), unavailable: [{ feature, why }] }.
// Nothing unless /props says so. `unavailable` lists the features the server was started with that this model was loaded
// without, and why (a model that cannot take them, on a server of several models): the page says so instead of leaving
// them out silently.
export function optionsOff(props) {
  const list = props && Array.isArray(props.options_off) ? props.options_off : [];
  return list
    .filter((o) => o && typeof o.flag === 'string' && typeof o.why === 'string' && o.flag && o.why)
    .map((o) => ({ flag: o.flag, why: o.why }));
}

export function observatoryUnavailable(props) {
  const hit = optionsOff(props).find((o) => o.flag === '--observatory');
  return hit ? hit.why : null;
}

export function insightOffered(props) {
  const i = props && props.insight;
  const m = i && i.mind_reader && i.mind_reader.enabled && Array.isArray(i.mind_reader.probes) ? i.mind_reader : null;
  const unavailable = [];
  const why = (f) => (f && f.enabled === false && typeof f.unavailable === 'string' && f.unavailable ? f.unavailable : null);
  if (i && why(i.radar)) unavailable.push({ feature: 'Context radar', why: why(i.radar) });
  if (i && why(i.mind_reader)) unavailable.push({ feature: 'Mind reader', why: why(i.mind_reader) });
  if (steerUnavailable(props)) unavailable.push({ feature: 'Steering', why: steerUnavailable(props) });
  const obsWhy = observatoryUnavailable(props);
  if (obsWhy) unavailable.push({ feature: 'Observatory', why: obsWhy });
  return {
    radar: !!(i && i.radar && i.radar.enabled),
    mind: m ? {
      layer: m.layer | 0,
      probes: m.probes.filter((p) => p && typeof p.name === 'string').map((p) => ({
        name: p.name, title: p.title || p.name, appliesTo: p.applies_to === 'next' ? 'next' : 'token', what: p.what || '',
        heldOut: p.held_out && typeof p.held_out === 'object' ? { rows: p.held_out.rows | 0, accuracy: +p.held_out.accuracy || 0, baseline: +p.held_out.baseline || 0, auc: +p.held_out.auc || 0 } : null,
      })),
    } : null,
    steer: steerOffered(props),
    unavailable,
  };
}
// The tabs of the panel, in their order: one for each part there is something to show of (the model has it, or the reply
// shown was read with it), and one in the same place for each feature this model was loaded without. `why` is the reason
// it was loaded without it; `off` marks a tab that has nothing but that reason to show.
export function insightTabs({ offered, mindInfo, weights, steerInfo }) {
  return [
    { id: 'radar', title: 'Context radar', has: offered.radar },
    { id: 'mind', title: 'Mind reader', has: offered.mind || mindInfo },
    { id: 'steer', title: 'Steering', has: offered.steer || steerInfo },
    { id: 'weights', title: 'Weights', has: weights },
    { id: 'observatory', title: 'Observatory', has: false },   // (a page of its own: here only to say why it is missing)
  ].map(({ id, title, has }) => {
    const u = offered.unavailable.find((x) => x.feature === title);
    return has || u ? { id, title, off: !has, why: u ? u.why : null } : null;
  }).filter(Boolean);
}
// The tab to show: the chosen one while it is there, else the first the model has. The choice itself stays, so it is
// back with the next model that has the part.
export function shownTab(tabs, chosen) {
  return (tabs.find((t) => t.id === chosen) || tabs.find((t) => !t.off) || tabs[0] || { id: null }).id;
}
export const anyInsight = (o) => !!(o && (o.radar || o.mind || o.steer));

// Whether a request asks for the readouts: the server offers one and the reader has not turned the panels off.
export function insightWanted(props, settings) {
  return anyInsight(insightOffered(props)) && !(settings && settings.insight === false);
}

export function decodeHeat(b64) {
  if (typeof b64 !== 'string' || !b64) return new Uint8Array(0);
  let bin;
  try { bin = atob(b64); } catch { return new Uint8Array(0); }
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

// How much of a chunk's earlier heat is left one step later: a hot spot fades over a few steps instead of flickering.
export const TRAIL_KEEP = 0.8;

// A fresh radar state of one reply.
export function newRadar() {
  return { n: 0, chunkTokens: 0, heat: new Uint8Array(0), trail: new Float32Array(0), step: -1, from: 0, to: 0, top: [], coreUs: 0, frames: 0, job: null };
}

// A fresh mind-reader state of one reply: the reply's tokens and, per token, its probe values (null until they arrive).
export function newMind() {
  return { tokens: [], values: [], frames: 0, coreUs: 0 };
}

// Apply one `gaudium_insight` member of a chunk to a segment's readouts. Returns whether anything changed.
export function applyInsight(seg, member) {
  if (!member || typeof member !== 'object') return false;
  let changed = false;
  // why some of the reply's steps give no readout (the server says it once)
  if (typeof member.unavailable === 'string' && member.unavailable) {
    if (!seg.insight) seg.insight = {};
    seg.insight.none = member.unavailable;
    changed = true;
  }
  const t = member.tokens;
  if (t && typeof t === 'object' && Array.isArray(t.t) && t.from >= 0) {
    if (!seg.insight) seg.insight = {};
    const m = seg.insight.mind || (seg.insight.mind = newMind());
    t.t.forEach((text, i) => { m.tokens[t.from + i] = typeof text === 'string' ? text : ''; });
    changed = true;
  }
  if (Array.isArray(member.probes)) {
    if (!seg.insight) seg.insight = {};
    const m = seg.insight.mind || (seg.insight.mind = newMind());
    for (const f of member.probes) {
      if (!f || !Array.isArray(f.v) || !(f.from >= 0)) continue;
      f.v.forEach((row, i) => { if (Array.isArray(row)) m.values[f.from + i] = row.map((x) => +x || 0); });
      m.frames += 1; m.coreUs = +f.core_us || 0;
      changed = true;
    }
  }
  // the steering readings (lib/steer.js); the reply's token texts so far are the mind reader's list
  if (applySteer(seg, member, seg.insight && seg.insight.mind ? seg.insight.mind.tokens : null)) changed = true;
  return applyRadar(seg, member.radar, member.job) || changed;
}

function applyRadar(seg, r, job) {
  if (!r || typeof r !== 'object' || !(r.n >= 0)) return false;
  if (!seg.insight) seg.insight = {};
  const st = seg.insight.radar || (seg.insight.radar = newRadar());
  const heat = decodeHeat(r.heat);
  if (heat.length !== r.n) return false;
  const trail = new Float32Array(heat.length);
  for (let i = 0; i < heat.length; i++) trail[i] = Math.max(heat[i], (i < st.trail.length ? st.trail[i] : 0) * TRAIL_KEEP);
  st.n = r.n; st.chunkTokens = r.chunk_tokens | 0; st.heat = heat; st.trail = trail;
  st.step = r.step | 0; st.from = r.from | 0; st.to = r.to | 0;
  st.top = Array.isArray(r.top) ? r.top.filter((t) => Array.isArray(t) && t.length === 2).map(([c, h]) => ({ chunk: c | 0, heat: h | 0 })) : [];
  st.coreUs = +r.core_us || 0; st.frames += 1;
  // the server's number of the request these scores are of: a passage is asked for by it
  if (Number.isFinite(job)) st.job = job;
  return true;
}

// The context positions [from, to) of a chunk.
export function chunkRange(chunk, chunkTokens) {
  const t = Math.max(1, chunkTokens | 0);
  return { from: chunk * t, to: (chunk + 1) * t };
}

// The grid of the minimap: columns for n chunks in a panel `width` px wide with cells of at least `minCell` px.
export function minimapGrid(n, width, minCell = 6, gap = 1) {
  if (!(n > 0)) return { cols: 0, rows: 0, cell: 0 };
  const most = Math.max(1, Math.floor((width + gap) / (minCell + gap)));
  const cols = Math.min(n, most);
  const cell = Math.max(minCell, Math.floor((width + gap) / cols) - gap);
  return { cols, rows: Math.ceil(n / cols), cell };
}

// The chunk under a point of the minimap (x, y in px from its top left), or -1.
export function chunkAt(x, y, grid, n, gap = 1) {
  if (!grid.cols || x < 0 || y < 0) return -1;
  const pitch = grid.cell + gap;
  const col = Math.floor(x / pitch), row = Math.floor(y / pitch);
  if (col >= grid.cols) return -1;
  const c = row * grid.cols + col;
  return c < n ? c : -1;
}

// What is kept with a finished message: the last heat and the trail as plain arrays (the typed arrays do not survive the
// conversation store).
export function radarSnapshot(st) {
  if (!st || !st.n) return null;
  return { n: st.n, chunkTokens: st.chunkTokens, heat: Array.from(st.heat), trail: Array.from(st.trail, (v) => Math.round(v)), step: st.step, from: st.from, to: st.to, top: st.top, coreUs: st.coreUs, frames: st.frames, job: st.job == null ? null : st.job };
}

// 0..255 heat as an opacity of the accent colour (a cold chunk is still visible as a cell).
export const heatAlpha = (h) => 0.08 + 0.92 * Math.min(1, Math.max(0, h / 255));

// A probe's value for reply token `index`: its own state's value, or for a probe about the token that follows
// (`appliesTo` 'next') the value of the token before it. null: not there (yet).
export function probeValue(mind, p, index, appliesTo) {
  const row = mind && mind.values[appliesTo === 'next' ? index - 1 : index];
  return row && p < row.length ? row[p] : null;
}

// A value as a strength of "yes" in 0..1: zero and below is no, one and above is a sure yes.
export const yesStrength = (v) => (v == null ? 0 : Math.min(1, Math.max(0, v)));

// The share of the reply's tokens a probe says yes to (of those that have a value), or null.
export function probeShare(mind, p, appliesTo) {
  if (!mind) return null;
  if (Array.isArray(mind.share) && mind.share[p] !== undefined) return mind.share[p];   // a saved reply: its whole reply's share
  let n = 0, yes = 0;
  for (let i = 0; i < mind.tokens.length; i++) {
    const v = probeValue(mind, p, i, appliesTo);
    if (v == null) continue;
    n += 1; if (v > 0) yes += 1;
  }
  return n ? yes / n : null;
}

// What is kept with a finished message (plain data).
// `info`: the probes the values are of (the server's `mind_reader` as `insightOffered` gives it). It is kept with
// the values: a server started later with another probes file has other columns, and a saved reply must not be
// read with them.
// Only the newest MIND_KEEP tokens are kept (what the strip draws), with each probe's share over the whole reply and
// the count of tokens left out, so a long reply does not grow the stored conversation by a value per token.
export const MIND_KEEP = 800;
export function mindSnapshot(m, info) {
  if (!m || !m.tokens.length) return null;
  const kept = info && Array.isArray(info.probes) ? { layer: info.layer, probes: info.probes.map((p) => ({ ...p, heldOut: p.heldOut ? { ...p.heldOut } : null })) } : null;
  const share = kept ? kept.probes.map((p, i) => probeShare(m, i, p.appliesTo)) : null;
  const from = Math.max(0, m.tokens.length - MIND_KEEP);
  return {
    tokens: Array.from(m.tokens.slice(from), (t) => t || ''),
    values: Array.from(m.values.slice(from), (v) => (v ? v.map((x) => Math.round(x * 100) / 100) : null)),
    dropped: from, share, frames: m.frames, coreUs: m.coreUs, info: kept,
  };
}

// What a mind-reader panel shows: a streaming reply's values with the server's probes; a saved reply's values
// with the probes saved beside them, and nothing of a reply saved without them (its columns cannot be named).
// While a reply streams (`live`) and its first readout has not arrived, nothing: the previous reply's saved
// strip would show under the live dot.
export function mindView(streaming, saved, offeredMind, live = false) {
  if (streaming) return { mind: streaming, info: offeredMind };
  if (live) return { mind: null, info: offeredMind };
  if (saved && saved.info && Array.isArray(saved.info.probes) && saved.info.probes.length) return { mind: saved, info: saved.info };
  return { mind: null, info: offeredMind };
}

// How a token's text is shown in the strip: a line break as a mark, other control characters dropped.
export function tokenLabel(t) {
  if (!t) return { text: '', br: false };
  const br = t.includes('\n');
  return { text: t.replace(/\n/g, '↵').replace(/[\u0000-\u001f]/g, ''), br };
}

