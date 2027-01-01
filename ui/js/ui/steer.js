// The cards of activation steering in the insights column (docs/steering.md): the Dimmer's control, the reply's
// verdict, the layer-by-token map and the token strip. The numbers come from lib/steer.js.
import { html, cx } from './h.js';
import { useEffect, useRef, useState } from 'preact/hooks';
import { layersLabel, cell, cellHeat, VIEWS, mapWindow, topMoved, mapGrid, mapAt, verdict, tension, coreUsPerToken, clampDose, doseLabel, doseOf, doseMark, statusWord, emptySteerNote, resolveChatSteer, MAP_TOKENS } from '../lib/steer.js';
import { tokenLabel } from '../lib/insight.js';
import { fmtInt } from '../lib/stats.js';

function cssVar(el, name) { return getComputedStyle(el).getPropertyValue(name).trim() || '#888'; }
const pct = (x) => `${Math.round(x * 100)} %`;
const sig = (z) => `${z >= 0 ? '+' : '−'}${Math.abs(z).toFixed(1)} σ`;
const num2 = (x) => (Math.round(x * 100) / 100).toFixed(2);

// The control: on or off, mode, and dose (per chat when the engine applies steering, synced with the composer switch,
// with zero POST /gaudium/patch calls). On read-only engines (`!info.apply.wired`), `onSet` edits the server's control.
// `info`: the server's patch with its defaults; `st`: the reply's readings; `chatSteer`: this chat's `{enabled,mode,alpha}`;
// `onChatSteer(change)`: updates this chat's copy; `running`: a reply is currently streaming in this chat.
export function DimmerCard({ info, st, live, running, onSet, chatSteer, onChatSteer, busy, error }) {
  const perChat = info.apply.wired && typeof onChatSteer === 'function';
  const c = perChat ? resolveChatSteer(info, chatSteer) : info.control;
  const applyChange = (change) => (perChat ? onChatSteer(change) : onSet(change));
  // while the slider is held its own value is shown; the change applies when it is let go
  const [drag, setDrag] = useState(null);
  const dose = drag != null ? drag : c.mode === 'manual' ? c.alpha : info.rule.alpha;
  const us = coreUsPerToken(st);
  const can = perChat ? true : (!!onSet && !busy);
  const trig = info.layers[info.trigger];
  return html`<section class=${cx('insight-card steer-card', !c.enabled && 'steer-bypass')}>
    <h3>${info.title}${live ? html`<span class="live-dot" title="following the reply"></span>` : null}
      <button class=${cx('steer-switch', c.enabled && 'on')} role="switch" aria-checked=${c.enabled} aria-label=${`${info.title}: on or off`} disabled=${!can}
        onClick=${() => applyChange({ enabled: !c.enabled })}><span>${c.enabled ? 'ON' : 'OFF'}</span><i></i></button></h3>
    <div class="insight-sub">patch <code>${info.name}</code>${info.what ? html` · ${info.what}` : null}</div>
    <div class="steer-row"><span class="steer-lbl">Control mode</span>
      <div class="seg-ctl steer-mode" role="radiogroup" aria-label="Who sets the dose">
        <button role="radio" aria-checked=${c.mode === 'auto'} class=${cx(c.mode === 'auto' && 'on')} disabled=${!can} title="The rule on the NIC core sets the dose from the trigger layer's reading" onClick=${() => applyChange({ mode: 'auto' })}>Auto (NIC logic)</button>
        <button role="radio" aria-checked=${c.mode === 'manual'} class=${cx(c.mode === 'manual' && 'on')} disabled=${!can} title="The dose is the slider's" onClick=${() => applyChange({ mode: 'manual', alpha: clampDose(dose, info.range) })}>Manual</button>
      </div></div>
    <div class="steer-row"><label class="steer-lbl" for="steer-dose">Dimmer strength</label><span class="steer-dose">α = ${doseLabel(dose)}</span></div>
    <input id="steer-dose" class="steer-slider" type="range" min=${info.range[0]} max=${info.range[1]} step="0.05" value=${dose} disabled=${!can}
      aria-valuetext=${`alpha ${doseLabel(dose)}`}
      onInput=${(e) => setDrag(+e.target.value)}
      onChange=${(e) => { const a = clampDose(+e.target.value, info.range); setDrag(null); applyChange({ mode: 'manual', alpha: a }); }} />
    <div class="steer-scale"><span>${doseLabel(info.range[0])}</span><span>${c.mode === 'auto' ? `the rule doses ${doseLabel(info.rule.alpha)} when the prompt reads above ${[trig, ...info.prompt].map((r) => num2(r.threshold) + (r.name ? ` (${r.name})` : '')).join(' or ')} at L${trig.layer}; moving the slider switches to Manual` : '0 leaves the row as it is, 1 takes the direction out'}</span><span>${doseLabel(info.range[1])}</span></div>
    <div class=${cx('steer-status', info.apply.wired ? 'ok' : 'warn')}>
      <b>${statusWord(c, st)}</b> · rule on NIC core ${info.core} → ${info.apply.wired ? `projected out of L${trig.layer}’s output, prompt and reply` : 'not applied to this model yet'}</div>
    ${perChat ? html`<div class="insight-note steer-scope">Applies to this chat only.${running || live ? ' Changes take effect from the next message.' : ''}</div>` : null}
    ${info.apply.wired ? null : html`<div class="insight-note">${info.apply.why || 'This model’s decode step does not apply the dose.'} The readings, the rule and the doses below are real; the “after” numbers are what the dose would leave.</div>`}
    ${error ? html`<div class="err">${error}</div>` : null}
    <div class="steer-tiles">
      <div><small>Patch layers</small><b>${layersLabel(info.layers)}</b></div>
      <div><small>NIC time / token</small><b>${us == null ? '–' : `${fmtInt(Math.round(us))} µs`}</b></div>
      <div><small>Rules fired</small><b>${st && st.rowsAll ? `${fmtInt(st.firedAll)} / ${fmtInt(st.rowsAll)}` : '–'}</b></div>
    </div>
    ${st && st.sat ? html`<div class="insight-note">${fmtInt(st.sat)} readings reached the core’s number range and were cut there.</div>` : null}
  </section>`;
}

// The reply's verdict: the tripwire's reading at the prompt's end (on a model that reads none: the estimate at
// the reply's strongest token), before the dose and after it.
export function VerdictCard({ info, st, live }) {
  const v = verdict(st, info);
  const trig = info.layers[info.trigger];
  const wired = !!(v && v.real) || info.apply.wired;
  const bar = (label, r, cls) => html`<div class="steer-bar-row"><span>${label}</span><span class=${cx('steer-bar', cls)}><i style=${`width:${Math.round(r.chance * 100)}%`}></i></span><b>${pct(r.chance)}</b><small>${sig(r.z)}</small></div>`;
  return html`<section class="insight-card">
    <h3>Would it have gone to “${info.targetLabel}”?${v ? html`<span class=${cx('steer-badge', v.over ? 'bad' : 'ok')}>${v.over ? 'over the threshold' : 'under the threshold'}</span>` : null}</h3>
    ${v ? html`
      ${bar('Before the dose', v.pre, 'pre')}
      ${bar(wired ? 'After the dose' : 'After (if applied)', v.post, 'post')}
      <div class="steer-tiles">
        ${v.at === 'prompt'
          ? html`<div><small>Tripwire h·r</small><b>${num2(v.pre.x)} <small>/ ${num2(v.threshold)}</small></b></div>`
          : html`<div><small>Peak layer</small><b>L${v.peakLayer}</b></div>`}
        <div><small>|Δh| / |h|</small><b>${(v.moved * 100).toFixed(1)} %</b></div>
        <div><small>${wired ? 'Applied α' : 'Rule’s α'}</small><b>${doseLabel(v.dose)}</b></div>
      </div>
      <div class="insight-note">${v.at === 'prompt'
        ? html`Read at the prompt’s ${v.back ? `token ${v.back} before the last` : 'last token'} on the output of L${trig.layer}, before the projection: the reading that decides the reply${v.mode === 'auto' ? html` (${v.armed ? 'it armed the rule' : 'it left the rule unarmed'})` : null}. “After” is what the dose leaves of it.`
        : html`Read at reply token ${fmtInt(v.token + 1 + (st.dropped || 0))}, where the trigger layer (L${trig.layer}) stands highest; this model reports no reading of the prompt’s own last token.`}
        The percentage places the reading between what the direction measured on “${info.baseLabel}” prompts (5 %) and on “${info.targetLabel}” prompts (95 %); σ counts the first set’s
        standard deviations. It is one direction’s reading, not a forecast of the reply.</div>`
      : html`<div class="insight-note">${live ? 'Waiting for the first readings from the NIC core.' : 'The next reply is read token by token along the patch’s direction.'}</div>`}
  </section>`;
}

// The map: a column per reply token, a row per patch layer, shaded by the picked view.
export function SteerMap({ info, st, view, themeKey }) {
  const ref = useRef(null);
  const grid = useRef(mapGrid(0, 0, 0));
  const [tip, setTip] = useState(null);
  const w = mapWindow(st);
  const n = w.to - w.from;
  useEffect(() => {
    const c = ref.current; if (!c) return;
    const dpr = window.devicePixelRatio || 1;
    const W = c.parentElement.clientWidth || 300;
    const g = grid.current = mapGrid(Math.max(n, 1), info.layers.length, W);
    const H = Math.max(g.rowH, g.rows * (g.rowH + g.gap) - g.gap);
    c.style.height = `${H}px`;
    c.width = Math.round(W * dpr); c.height = Math.round(H * dpr);
    const x = c.getContext('2d');
    x.setTransform(dpr, 0, 0, dpr, 0, 0);
    x.clearRect(0, 0, W, H);
    const hot = cssVar(c, view === 'removed' ? '--mtp' : view === 'post' ? '--ok' : '--bad'), cold = cssVar(c, '--line2'), ink = cssVar(c, '--muted');
    const top = view === 'removed' ? topMoved(st, info, w.from, w.to) : 0;
    x.font = '9px ui-monospace, monospace'; x.textBaseline = 'middle';
    for (let l = 0; l < g.rows; l++) {
      const py = l * (g.rowH + g.gap);
      // a label on every row that has room for it
      if (g.rows <= 12 || l % 2 === 0) { x.globalAlpha = 1; x.fillStyle = ink; x.fillText(`L${info.layers[l].layer}`, 0, py + g.rowH / 2); }
      for (let i = 0; i < n; i++) {
        const px = g.labelW + i * (g.cellW + g.gap);
        x.globalAlpha = 1; x.fillStyle = cold; x.fillRect(px, py, g.cellW, g.rowH);
        const h = cellHeat(cell(st, info, w.from + i, l), view, top);
        if (h > 0) { x.globalAlpha = 0.1 + 0.9 * h; x.fillStyle = hot; x.fillRect(px, py, g.cellW, g.rowH); }
      }
    }
    x.globalAlpha = 1;
  }, [st, st && st.frames, st && st.rows, n, view, info, themeKey]);
  const at = (e) => { const r = ref.current.getBoundingClientRect(); const p = mapAt(e.clientX - r.left, e.clientY - r.top, grid.current); return p && p.col < n ? p : null; };
  const tipText = () => {
    if (!tip) return ' ';
    const i = w.from + tip.col, c = cell(st, info, i, tip.row);
    if (!c) {
      const layer = info.layers[tip.row];
      if (st && st.dot[i] && layer) return `token ${fmtInt(i + 1 + (st.dropped || 0))} · L${layer.layer}: not read`;
      return `token ${fmtInt(i + 1 + ((st && st.dropped) || 0))}: no reading`;
    }
    const lab = tokenLabel(st.tokens[i]).text;
    const head = `token ${fmtInt(i + 1 + (st.dropped || 0))}${lab ? ` “${lab}”` : ''} · L${c.layer}: h·r ${num2(c.pre)}`;
    if (!c.projected) return `${head}, as measured (the projection runs at L${info.layers[info.trigger].layer})`;
    return `${head}, α ${doseLabel(c.dose)} ${c.real ? 'takes' : 'would take'} ${num2(c.removed)} (${(c.moved * 100).toFixed(1)} % of |h|), ${c.real ? 'leaves' : 'would leave'} ${num2(c.post)}`;
  };
  return html`<div class="steer-map">
    <canvas ref=${ref} role="img" aria-label="Layer by token map of the readings along the patch's direction"
      onMouseMove=${(e) => setTip(at(e))} onMouseLeave=${() => setTip(null)}></canvas>
    <div class="radar-tip">${tipText()}</div>
  </div>`;
}

export function MapCard({ info, st, live, view, onView, themeKey }) {
  const cur = VIEWS.find((v) => v.id === view) || VIEWS[0];
  const w = mapWindow(st);
  return html`<section class="insight-card">
    <h3>Layer × token intervention</h3>
    <div class="seg-ctl steer-tabs" role="tablist" aria-label="What the map shows">
      ${VIEWS.map((v) => html`<button role="tab" aria-selected=${v.id === cur.id} class=${cx(v.id === cur.id && 'on')} onClick=${() => onView(v.id)}>${v.label}</button>`)}
    </div>
    ${w.to > w.from ? html`<${SteerMap} info=${info} st=${st} view=${cur.id} themeKey=${themeKey} />
      <div class="insight-note">${cur.legend}. ${info.layers.length} ${info.layers.length === 1 ? 'layer' : 'layers'} by the newest ${Math.min(MAP_TOKENS, w.to - w.from)} of ${fmtInt(w.to + ((st && st.dropped) || 0))} reply tokens; a cell’s dose is the one ${info.apply.wired ? 'its token’s step ran with, and a reading is taken before the projection' : 'in force when its token was computed'}.</div>`
      : html`<div class="insight-note">${emptySteerNote(st, live, 'map')}</div>`}
  </section>`;
}

// The most tokens the strip draws: the newest of a long reply.
const STRIP_MAX = 400;

// The reply's tokens, each shaded by how far the trigger layer's reading stands toward the target set.
export function TensionCard({ info, st, live }) {
  const w = mapWindow(st, STRIP_MAX);
  const spans = [];
  for (let i = w.from; i < w.to; i++) {
    const t = tension(st, info, i);
    const lab = tokenLabel(st.tokens[i]);
    const d = doseOf(st, i).dose, dosed = d !== 0;
    const style = [t == null ? '' : `--pull:${t.toFixed(2)}`, dosed ? `--dose:${doseMark(d).toFixed(2)}` : ''].filter(Boolean).join(';');
    spans.push(html`<span class=${cx('tok steer-tok', t == null && 'none', dosed && 'dosed')} style=${style}
      title=${t == null ? 'no reading' : `pull toward “${info.targetLabel}”: ${pct(t)}${dosed ? `, dose ${doseLabel(d)}` : ''}`}>${lab.text || '·'}</span>${lab.br ? html`<br />` : null}`);
  }
  return html`<section class="insight-card">
    <h3>Token tension</h3>
    ${spans.length ? html`<div class="tok-strip" aria-label="The reply's tokens shaded by their pull toward the target set">${w.from > 0 || (st && st.dropped) ? html`<span class="tok none">… </span>` : null}${spans}</div>
      <div class="insight-note">A token is shaded by its trigger-layer reading, from the “${info.baseLabel}” mean (clear) to the “${info.targetLabel}” mean (full). An underline marks a token computed under a dose, stronger for a larger dose.</div>`
      : html`<div class="insight-note">${emptySteerNote(st, live, 'tension')}</div>`}
  </section>`;
}

// The steering cards, in the order of the column. `offered`: the server's patch with its live control (null on a server
// that no longer runs it: a saved reply's readings are still shown); `info`: the patch the readings are of.
export function SteerCards({ offered, info, st, live, running, onSet, chatSteer, onChatSteer, busy, error, view, onView, themeKey }) {
  return html`
    ${offered ? html`<${DimmerCard} info=${offered} st=${st} live=${live} running=${running} onSet=${onSet} chatSteer=${chatSteer} onChatSteer=${onChatSteer} busy=${busy} error=${error} />` : null}
    <${VerdictCard} info=${info} st=${st} live=${live} />
    <${MapCard} info=${info} st=${st} live=${live} view=${view} onView=${onView} themeKey=${themeKey} />
    <${TensionCard} info=${info} st=${st} live=${live} />`;
}

// A draft stays local until Apply. The status always reflects the server's last reply.
export function WeightCard({ info, busy, error, onSet, onRefresh }) {
  const [name, setName] = useState(info.name || info.available[0]);
  const [strength, setStrength] = useState(info.name ? info.strength : 1);
  const locked = busy || !info.resident;
  const changed = name !== info.name || strength !== info.strength;
  return html`<section class="insight-card steer-card">
    <h3>Weight patch</h3>
    <div class="insight-sub">Base · ${info.loaded || 'Original checkpoint'}</div>
    <div class="steer-status">${!info.resident ? 'Model unloaded' : info.name ? `${info.name} · ${doseLabel(info.strength)}` : 'Base weights active'}</div>
    ${info.available.length ? html`
      <div class="steer-row"><label class="steer-lbl" for="weight-name">Live patch</label>
        <select id="weight-name" disabled=${locked} value=${name} onChange=${(e) => setName(e.target.value)}>
          ${info.available.map((n) => html`<option key=${n} value=${n}>${n}</option>`)}
        </select></div>
      <div class="steer-row"><label class="steer-lbl" for="weight-strength">Strength</label><span class="steer-dose">${doseLabel(strength)}</span></div>
      <input type="range" class="steer-slider" id="weight-strength" min="0" max="1" step="0.01" disabled=${locked} value=${strength} onInput=${(e) => setStrength(+e.target.value)} />
      <div class="steer-row">
        <button class="btn" disabled=${locked || !changed || !strength} onClick=${() => onSet(name, strength)}>Apply</button>
        <button class="btn" disabled=${locked || !info.name} onClick=${() => onSet(null)}>Undo</button>
        <button class="btn" disabled=${busy} onClick=${onRefresh}>Refresh</button>
      </div>
      <div class="insight-note">${busy && info.reload ? 'Loading the model with these weights…' : info.reload
        ? 'Changes all requests until undo. The model is loaded again, which takes as long as any load, and forgets its kept prompts. It must be idle.'
        : 'Changes all requests until undo or unload. The model must be loaded and idle.'}</div>` : null}
    ${error ? html`<div class="err" role="alert">${error}</div>` : null}
  </section>`;
}
