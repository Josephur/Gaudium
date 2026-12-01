// Readouts of the features on the card's NIC cores (docs/context-radar.md): what the server offers, what a request asks
// for, and the state the panels draw. Pure functions, no DOM.
//
// The server says in /props what it offers (`insight`); a request asks with `gaudium_insight: true`; chunks of the reply's
// stream then carry `gaudium_insight` members. The radar's member holds one byte of heat per chunk of the context
// (base64): how far the chunk's score for the current decode step stands above the middle of all chunks.

// What the server offers for the model of these props: { radar: bool, unavailable: [{ feature, why }] }. Nothing unless
// /props says so. `unavailable` lists the features the server was started with that this model was loaded without, and why
// (a model that cannot take them, on a server of several models): the page says so instead of leaving them out silently.
export function insightOffered(props) {
  const i = props && props.insight;
  const unavailable = [];
  const why = (f) => (f && f.enabled === false && typeof f.unavailable === 'string' && f.unavailable ? f.unavailable : null);
  if (i && why(i.radar)) unavailable.push({ feature: 'Context radar', why: why(i.radar) });
  return { radar: !!(i && i.radar && i.radar.enabled), unavailable };
}
export const anyInsight = (o) => !!(o && o.radar);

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

// Apply one `gaudium_insight` member of a chunk to a segment's readouts. Returns whether anything changed.
export function applyInsight(seg, member) {
  if (!member || typeof member !== 'object') return false;
  const r = member.radar;
  const job = member.job;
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
