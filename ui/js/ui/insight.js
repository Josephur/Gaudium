// The panels of the NIC-core features, beside the chat (docs/context-radar.md). Shown only when the server offers a
// feature (/props `insight`). The state comes from lib/insight.js.
import { html, cx } from './h.js';
import { useEffect, useRef, useState } from 'preact/hooks';
import { minimapGrid, chunkAt, chunkRange, heatAlpha, probeValue, probeShare, yesStrength, tokenLabel, insightTabs, shownTab } from '../lib/insight.js';
import { fmtInt } from '../lib/stats.js';
import { Icon } from './icons.js';
import { SteerCards, WeightCard } from './steer.js';

// The icon of each tab
const TAB_ICON = { radar: 'pulse', mind: 'brain', steer: 'sliders', weights: 'chip', observatory: 'monitor' };
const NOT_HERE = 'Not available for this model';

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
    <h3 class="tab-name">Context radar${live ? html`<span class="live-dot" title="following the reply"></span>` : null}</h3>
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

const pct = (x) => `${Math.round(x * 100)} %`;
// The most tokens the strip draws: the newest of a long reply.
const STRIP_MAX = 800;

// The mind reader's panel: the probes (pick one), and the reply's tokens shaded by the picked probe's value.
export function MindPanel({ mind, info, live, picked, onProbe }) {
  const probes = info.probes;
  const sel = Math.max(0, probes.findIndex((p) => p.name === picked));
  const cur = probes[sel];
  const n = mind ? mind.tokens.length : 0;
  const start = Math.max(0, n - STRIP_MAX);
  const spans = [];
  for (let i = start; i < n; i++) {
    const v = probeValue(mind, sel, i, cur.appliesTo);
    const lab = tokenLabel(mind.tokens[i]);
    spans.push(html`<span class=${cx('tok', v == null && 'none')} style=${v == null ? '' : `--yes:${yesStrength(v).toFixed(2)}`} title=${v == null ? 'no value yet' : `${cur.title}: ${v > 0 ? 'yes' : 'no'} (${v.toFixed(2)})`}>${lab.text}</span>${lab.br ? html`<br />` : null}`);
  }
  return html`<section class="insight-card">
    <h3 class="tab-name">Mind reader${live ? html`<span class="live-dot" title="following the reply"></span>` : null}</h3>
    <div class="insight-sub">${probes.length} probes on the hidden state after layer ${info.layer}${mind && mind.coreUs ? html` · ${fmtInt(Math.round(mind.coreUs))} µs on a NIC core for the last step` : null}</div>
    <div class="probe-list" role="radiogroup" aria-label="Probe">
      ${probes.map((p, i) => {
        const share = probeShare(mind, i, p.appliesTo);
        return html`<button class=${cx('probe', i === sel && 'on')} role="radio" aria-checked=${i === sel} onClick=${() => onProbe(p.name)}
            title=${`${p.what}${p.heldOut ? ` — on held-out prompts: right ${pct(p.heldOut.accuracy)} of the time (always guessing the commoner answer: ${pct(p.heldOut.baseline)})` : ''}`}>
          <span class="probe-name">${p.title}</span>
          <span class="probe-bar"><i style=${`width:${share == null ? 0 : Math.round(share * 100)}%`}></i></span>
          <span class="probe-share">${share == null ? '–' : pct(share)}</span>
        </button>`;
      })}
    </div>
    ${cur.heldOut ? html`<div class="insight-sub">${cur.title}: ${cur.what}. Right on ${pct(cur.heldOut.accuracy)} of ${fmtInt(cur.heldOut.rows)} held-out tokens; always guessing the commoner answer is right on ${pct(cur.heldOut.baseline)}.${cur.appliesTo === 'next' ? ' Read from the token before.' : ''}</div>` : null}
    ${n ? html`<div class="tok-strip" aria-label=${`The reply's tokens shaded by the probe ${cur.title}`}>${start > 0 || (mind && mind.dropped) ? html`<span class="tok none">… </span>` : null}${spans}</div>`
      : html`<div class="insight-note">${live ? 'Waiting for the first tokens.' : 'The next reply is read token by token.'}</div>`}
    <div class="insight-note">A probe is a trained guess about the model’s state at each token (a linear readout of one layer), not a view into what it thinks.
      The bar beside a probe is the share of this reply’s tokens it says yes to.</div>
  </section>`;
}

// A feature the server runs for other models that this model was loaded without, and why.
// `tab`: the feature has a tab of its own, which already shows its name.
export function UnavailableCard({ feature, why, lead = NOT_HERE, tab }) {
  return html`<section class="insight-card insight-off">
    <h3 class=${cx(tab && 'tab-name')}>${feature}</h3>
    <div class="insight-note">${lead}: ${why}</div>
  </section>`;
}

// The column beside the chat that holds the panels, one tab for each. Only the chosen part is drawn. The weight patch
// stays in the page while another is shown: its draft is its own until it is applied.
export function InsightPanel({ tab, onTab, weights, weightKey, weightsBusy, weightsError, onWeights, onRefresh, offered, radar, mind, mindInfo, live, running, none, passage, onPick, probe, onProbe, themeKey, steer, steerInfo, onSteer, chatSteer, onChatSteer, steerBusy, steerError, steerMap, onSteerMap }) {
  const tabs = insightTabs({ offered, mindInfo, weights, steerInfo });
  const cur = shownTab(tabs, tab);
  const at = tabs.findIndex((t) => t.id === cur);
  const shown = tabs[at];
  const body = useRef(null);
  const row = useRef(null);
  useEffect(() => { if (body.current) body.current.scrollTop = 0; }, [cur]);
  // A row wider than the panel scrolls: the chosen tab moves to its middle, so its neighbours come into reach.
  useEffect(() => {
    const r = row.current, b = r && r.children[at];
    if (b) r.scrollLeft = b.offsetLeft - r.offsetLeft - (r.clientWidth - b.offsetWidth) / 2;
  }, [cur, tabs.length]);
  const onKeyDown = (e) => {
    const to = { ArrowRight: (at + 1) % tabs.length, ArrowLeft: (at + tabs.length - 1) % tabs.length, Home: 0, End: tabs.length - 1 }[e.key];
    if (to === undefined) return;
    e.preventDefault(); onTab(tabs[to].id);
    const b = e.currentTarget.children[to]; if (b) b.focus();
  };
  return html`<aside class=${cx('insight', live && 'is-live')} aria-label="Model insights">
    ${tabs.length > 1 ? html`<div class="tabs insight-tabs" ref=${row} role="tablist" aria-label="Parts of the model insights" onKeyDown=${onKeyDown}>
      ${tabs.map((t) => html`<button key=${t.id} type="button" role="tab" id=${`insight-tab-${t.id}`} aria-controls="insight-body" aria-selected=${t.id === cur} tabIndex=${t.id === cur ? 0 : -1}
        class=${cx('tab', t.id === cur && 'on', t.off && 'off')} title=${t.off ? `${NOT_HERE}: ${t.why}` : undefined} aria-describedby=${t.off ? `insight-why-${t.id}` : undefined}
        onClick=${() => onTab(t.id)}><span class="tab-icon"><${Icon} name=${TAB_ICON[t.id]} />${
          live && t.id === cur && !t.off && (cur === 'radar' || cur === 'mind') ? html`<span class="live-dot" aria-hidden="true" title="following the reply"></span>` : null}</span>${t.title}</button>`)}</div>` : null}
    <div class="insight-body" id="insight-body" ref=${body} role=${tabs.length > 1 ? 'tabpanel' : undefined} aria-labelledby=${tabs.length > 1 ? `insight-tab-${cur}` : undefined}>
    ${none ? html`<${UnavailableCard} feature="This reply" lead="Some steps gave no readout" why=${none} />` : null}
    ${cur === 'radar' && !shown.off ? html`<${RadarPanel} radar=${radar} live=${live} passage=${passage} onPick=${onPick} themeKey=${themeKey} />` : null}
    ${cur === 'mind' && !shown.off ? html`<${MindPanel} mind=${mind} info=${mindInfo || offered.mind} live=${live} picked=${probe} onProbe=${onProbe} />` : null}
    ${cur === 'steer' && !shown.off ? html`<${SteerCards} offered=${offered.steer} info=${steerInfo || offered.steer} st=${steer} live=${live} running=${running} onSet=${onSteer} chatSteer=${chatSteer} onChatSteer=${onChatSteer} busy=${steerBusy} error=${steerError} view=${steerMap} onView=${onSteerMap} themeKey=${themeKey} />` : null}
    ${weights ? html`<div key="weights" hidden=${cur !== 'weights'}><${WeightCard} key=${weightKey} info=${weights} busy=${weightsBusy} error=${weightsError} onSet=${onWeights} onRefresh=${onRefresh} /></div>` : null}
    ${shown && shown.why ? html`<${UnavailableCard} feature=${shown.title} why=${shown.why} tab />` : null}
    </div>
    ${tabs.length > 1 ? tabs.filter((t) => t.off).map((t) => html`<span key=${`why-${t.id}`} id=${`insight-why-${t.id}`} hidden>${NOT_HERE}: ${t.why}</span>`) : null}
  </aside>`;
}
