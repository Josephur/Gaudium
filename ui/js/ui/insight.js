// The panels of the NIC-core features, beside the chat (docs/context-radar.md). Shown only when the server offers a
// feature (/props `insight`). The state comes from lib/insight.js.
import { html, cx } from './h.js';
import { useEffect, useRef, useState } from 'preact/hooks';
import { minimapGrid, chunkAt, chunkRange, heatAlpha } from '../lib/insight.js';
import { fmtInt } from '../lib/stats.js';

function cssVar(el, name) { return getComputedStyle(el).getPropertyValue(name).trim() || '#888'; }

// The minimap: one cell per chunk of the context, in reading order; a cell's strength is its heat (with the fading trail).
export function RadarMap({ radar, picked, onPick, themeKey }) {
  const ref = useRef(null);
  const [tip, setTip] = useState(null);
  const grid = useRef({ cols: 0, rows: 0, cell: 0 });
  const n = radar ? radar.n : 0;
  useEffect(() => {
    const c = ref.current; if (!c) return;
    const dpr = window.devicePixelRatio || 1;
    const W = c.parentElement.clientWidth || 300;
    const g = grid.current = minimapGrid(n, W);
    const H = Math.max(g.cell, g.rows * (g.cell + 1) - 1);
    c.style.height = `${H}px`;
    c.width = Math.round(W * dpr); c.height = Math.round(H * dpr);
    const x = c.getContext('2d');
    x.setTransform(dpr, 0, 0, dpr, 0, 0);
    x.clearRect(0, 0, W, H);
    const hot = cssVar(c, '--ds'), cold = cssVar(c, '--line2'), ring = cssVar(c, '--fg');
    for (let i = 0; i < n; i++) {
      const col = i % g.cols, row = Math.floor(i / g.cols);
      const px = col * (g.cell + 1), py = row * (g.cell + 1);
      x.globalAlpha = 1; x.fillStyle = cold; x.fillRect(px, py, g.cell, g.cell);
      const h = radar.trail ? radar.trail[i] : radar.heat[i];
      if (h > 0) { x.globalAlpha = heatAlpha(h); x.fillStyle = hot; x.fillRect(px, py, g.cell, g.cell); }
      if (i === picked) { x.globalAlpha = 1; x.strokeStyle = ring; x.lineWidth = 1.5; x.strokeRect(px + 0.75, py + 0.75, g.cell - 1.5, g.cell - 1.5); }
    }
    x.globalAlpha = 1;
    // (`radar` itself is a dependency: two replies' radars can agree in every count and still be other heat)
  }, [radar, radar && radar.frames, radar && radar.step, radar && radar.job, n, picked, themeKey]);
  const at = (e) => { const r = ref.current.getBoundingClientRect(); return chunkAt(e.clientX - r.left, e.clientY - r.top, grid.current, n); };
  return html`<div class="radar-map">
    <canvas ref=${ref} role="img" aria-label="Minimap of the context: one cell per chunk"
      onMouseMove=${(e) => { const c = at(e); setTip(c < 0 ? null : c); }} onMouseLeave=${() => setTip(null)}
      onClick=${(e) => { const c = at(e); if (c >= 0 && onPick) onPick(c); }}></canvas>
    <div class="radar-tip">${tip == null || !radar ? ' ' : (() => { const r = chunkRange(tip, radar.chunkTokens); return `chunk ${tip + 1} of ${n}: positions ${fmtInt(r.from)}–${fmtInt(r.to - 1)}, heat ${Math.round((radar.heat[tip] / 255) * 100)} %`; })()}</div>
  </div>`;
}

// The radar's panel: the minimap, what it means, and the passage of a picked chunk.
export function RadarPanel({ radar, live, passage, onPick, themeKey }) {
  return html`<section class="insight-card">
    <h3>Context radar${live ? html`<span class="live-dot" title="following the reply"></span>` : null}</h3>
    ${radar && radar.n ? html`
      <div class="insight-sub">${fmtInt(radar.n)} chunks of ${fmtInt(radar.chunkTokens)} positions · decode step ${fmtInt(radar.step + 1)} · ${fmtInt(Math.round(radar.coreUs))} µs on a NIC core</div>
      <${RadarMap} radar=${radar} picked=${passage ? passage.chunk : -1} onPick=${onPick} themeKey=${themeKey} />
      <div class="insight-note">Each cell is a chunk of the context, in reading order. It lights up when the queries of the current decode step
        resemble the chunk’s keys as a whole (one attention layer, all heads). This is a similarity to chunk summaries, not the attention the model paid.
        Click a cell to read its text.</div>`
      : html`<div class="insight-note">${live ? 'Waiting for the first scores: the context is being summarised on a NIC core.' : 'The next reply shows where its queries land in the context.'}</div>`}
    ${passage ? html`<div class="passage">
      <div class="passage-head">chunk ${passage.chunk + 1}${passage.from != null ? html` · positions ${fmtInt(passage.from)}–${fmtInt(passage.to - 1)}` : null}</div>
      ${passage.error ? html`<div class="err">${passage.error}</div>` : passage.text == null ? html`<div class="insight-note">Loading…</div>` : html`<pre>${passage.text}</pre>`}
    </div>` : null}
  </section>`;
}

// A feature the server runs for other models that this model was loaded without, and why.
export function UnavailableCard({ feature, why }) {
  return html`<section class="insight-card insight-off">
    <h3>${feature}</h3>
    <div class="insight-note">Not available for this model: ${why}</div>
  </section>`;
}

// The column beside the chat that holds the panels.
export function InsightPanel({ offered, radar, live, passage, onPick, themeKey }) {
  return html`<aside class=${cx('insight', live && 'is-live')} aria-label="Readouts of the NIC-core features">
    ${offered.radar ? html`<${RadarPanel} radar=${radar} live=${live} passage=${passage} onPick=${onPick} themeKey=${themeKey} />` : null}
    ${(offered.unavailable || []).map((u) => html`<${UnavailableCard} key=${u.feature} feature=${u.feature} why=${u.why} />`)}
  </aside>`;
}
