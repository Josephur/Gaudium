// Brain Scan X-Ray views: Shannon-entropy token shading, hover alternate-branch popover,
// click-to-fork trigger, and MoE expert routing overlay.
import { html, cx } from './h.js';
import { useState } from 'preact/hooks';
import { tokenEntropy, segmentXraySummary, forkPrefixForToken, moeOverlaySummary } from '../lib/xray.js';
import { fmt1, fmt2, fmtInt, fmtPct } from '../lib/stats.js';
import { Icon } from './icons.js';

const visTok = (s) => String(s ?? '').replace(/\n/g, '↵\n').replace(/ /g, '·').replace(/\t/g, '→');

function heatStyle(heat, forked) {
  if (forked) return 'background: color-mix(in srgb, var(--df) 28%, transparent); border-bottom: 2px solid var(--df);';
  if (!(heat > 0.04)) return '';
  const pct = Math.round(12 + 46 * heat);
  const col = heat > 0.55 ? 'var(--warn)' : 'var(--seg2)';
  return `background: color-mix(in srgb, ${col} ${pct}%, transparent);`;
}

export function MoeOverlay({ desc, sec, live }) {
  const m = moeOverlaySummary(desc, sec);
  if (!m) return null;
  const c = m.cache;
  return html`<div class="xr-moe" aria-label="MoE expert routing overlay">
    <span class="xr-moe-tag"><${Icon} name="chip" />MoE ${m.topK}/${m.experts} active (${fmt1(m.activePct)}% / tok)</span>
    <span>${m.layers}L · ${m.form || 'routed'} · ${m.placementMode}</span>
    ${m.placementMode !== 'card' && m.hostRowsPerStep > 0 ? html`<span><b>${fmt1(m.hostRowsPerStep)}</b> host rows/step</span>` : null}
    ${c ? html`<span>cache <b>${c.hitRate != null ? fmtPct(c.hitRate) : '–'}</b> hit · ${fmtInt(Math.round(c.fillsPerStep || 0))} fills · ${fmtInt(Math.round(c.waitsPerStep || 0))} waits${c.evictions ? ` · ${fmtInt(c.evictions)} evict` : ''}</span>` : null}
    ${!c && live ? html`<span class="notice">routing live…</span>` : null}
  </div>`;
}

export function XrayTokenStream({ tokens, texts = null, msgId, segIndex, live, busy, onFork }) {
  const [hoverIdx, setHoverIdx] = useState(null);
  const activeIdx = hoverIdx != null && hoverIdx < tokens.length ? hoverIdx : null;
  const activeTok = activeIdx != null ? tokens[activeIdx] : null;
  const activeInfo = activeTok ? tokenEntropy(activeTok) : null;

  return html`<div class="xr-stream-wrap" onMouseLeave=${() => setHoverIdx(null)}>
    <div class="xr-tokens" role="region" aria-label="Token entropy scan">
      ${tokens.map((tok, idx) => {
        const info = tokenEntropy(tok);
        const sel = idx === activeIdx;
        return html`<span
          key=${idx}
          tabindex="0"
          class=${cx('xr-tok', tok.ch === 'reasoning' && 'think', tok.ch === 'control' && 'ctl', tok.forked && 'forked', sel && 'sel')}
          style=${heatStyle(info.heat, tok.forked)}
          onMouseEnter=${() => setHoverIdx(idx)}
          onFocus=${() => setHoverIdx(idx)}
          onClick=${() => setHoverIdx(sel ? null : idx)}
          title=${`${visTok(tok.t)} · P ${fmtPct(info.prob)} · H ${fmt2(info.hBits)} bits`}
        >${tok.t || ''}</span>`;
      })}
    </div>
    ${activeTok && activeInfo ? html`<div class="xr-pop" role="dialog" aria-label="Token branches">
      <div class="xr-pop-head">
        <span><code>${visTok(activeTok.t)}</code> · ${activeTok.ch === 'reasoning' ? 'thinking' : activeTok.ch === 'control' ? 'control token' : 'answer'} #${activeIdx + 1}</span>
        <span><b>${fmtPct(activeInfo.prob)}</b> · H <b>${fmt2(activeInfo.hBits)}</b> bits · surprisal ${fmt2(activeInfo.surprisalBits)}b</span>
      </div>
      <div class="xr-alts">
        ${activeInfo.alts.map((alt, ai) => {
          const check = forkPrefixForToken(tokens, activeIdx, alt, texts);
          const canClick = !live && !busy && !alt.chosen && check.forkable && onFork;
          return html`<button
            key=${ai}
            type="button"
            class=${cx('xr-alt', alt.chosen && 'chosen')}
            disabled=${!canClick}
            title=${alt.chosen ? 'Chosen on this branch' : !check.forkable ? check.reason : (live || busy ? 'Wait for generation to finish before forking' : `Fork branch starting with ${visTok(alt.t)}`)}
            onClick=${() => { if (canClick) { setHoverIdx(null); onFork(msgId, segIndex, activeIdx, alt); } }}
          >
            <span class="xr-alt-tok"><code>${visTok(alt.t) || '∅'}</code>${alt.chosen ? html`<span class="badge ok">chosen</span>` : null}</span>
            <span class="xr-alt-bar"><i style=${`width:${Math.max(2, Math.round(100 * alt.prob))}%`}></i></span>
            <span class="xr-alt-prob">${fmtPct(alt.prob)} · ${alt.lp.toFixed(2)}</span>
            ${canClick ? html`<span class="xr-fork-cta">Fork ↗</span>` : null}
          </button>`;
        })}
      </div>
    </div>` : null}
  </div>`;
}

export function XrayBar({ tokens, showRaw, onToggleRaw }) {
  const sum = segmentXraySummary(tokens);
  if (!sum.count) return null;
  return html`<div class="xr-bar">
    <span class="xr-stat"><${Icon} name="brain" /><b>Brain Scan</b> · ${fmtInt(sum.count)} tok · H̄ <b>${fmt2(sum.meanEntropy)}</b> bits · peak <b>${fmt2(sum.maxEntropy)}</b> bits · <b>${fmtInt(sum.hotCount)}</b> high-entropy</span>
    <button type="button" class="a2-link" onClick=${onToggleRaw}>${showRaw ? 'rendered markdown' : 'entropy tokens'}</button>
  </div>`;
}
