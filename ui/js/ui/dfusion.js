// The DFusion panel of the model screen.
//
// Mounted only while Engine & Model is open. Refreshes stop when the
// capability is absent. Never send training samples or a checkpoint path.
import { html, cx } from './h.js';
import { useEffect, useRef, useState } from 'preact/hooks';
import { getDFusion, setDFusion, UNREACHABLE } from '../lib/api.js';
import { labelCheck, modes, percent, phase, releaseNotice, toggleMode } from '../lib/dfusion.js';
import { fmtInt } from '../lib/stats.js';

const locks = [
  ['first', 'Lock rank on first promotion'], ['fixed', 'Keep this rank'],
  ['open', 'Allow growth and shrink'], ['frozen', 'Freeze all weights'],
];
const hints = {
  passive: 'Learn during ordinary generation',
  idle: 'Save examples in memory and train when quiet',
  autonomous: 'Generate lessons while the selected model is idle',
};

function Goal({ goal: g, act, editable, disabled, teacher }) {
  const seen = Number.isFinite(g.validated);
  const met = seen && g.validated >= g.target;
  function saveGoal(e) {
    e.preventDefault();
    if (!editable || disabled) return;
    const field = e.currentTarget.elements.namedItem('target');
    const value = field.valueAsNumber;
    if (!(value > 0 && value <= 100)) {
      field.setCustomValidity('Use a percentage above zero and at most 100.');
      field.reportValidity();
      return;
    }
    act('threshold', g.category + '=' + value + '%');
  }
  return html`<div class="df-goal">
    <div><strong>${g.category}</strong><span>${seen ? percent(g.validated) + ' validated' : 'Awaiting validation'} · ${percent(g.target)} goal</span></div>
    <div class=${cx('df-meter', met && 'met')} aria-hidden="true">
      <span style=${{ width: percent(g.validated || 0) }}></span><i style=${{ left: percent(g.target) }}></i>
    </div>
    ${!teacher && html`<div class="notice"><span>${percent(g.observed)} live · ${fmtInt(g.proposed)} proposals</span>
      ${g.speedup != null ? html`<span>${g.speedup.toFixed(2)}× vs K=0${g.bypass ? ' · bypass' : ''}</span>` : null}
    </div>`}
    ${g.candidate != null ? html`<div class="notice">Last candidate ${percent(g.candidate)} · ${g.candidate_speedup?.toFixed(2)}×</div>` : null}
    ${!teacher && g.candidate == null && g.candidate_speedup != null && html`
      <div class="notice">Too few proposals to score the last candidate. Check the practice and evaluation prompts for this category.</div>`}
    ${g.label_check && html`<div class="notice">${labelCheck(g.label_check)}</div>`}
    ${editable && html`<details class="df-edit">
      <summary>Edit ${g.category === 'all' ? 'overall' : g.category} goal</summary>
      <form class="df-row" onSubmit=${saveGoal}>
        <input type="number" name="target" aria-label=${g.category + ' goal in percent'}
          onInput=${(e) => e.target.setCustomValidity('')}
          defaultValue=${Number((g.target * 100).toPrecision(12))} required step="any" min="0" max="100" disabled=${disabled} />
        <span>%</span><button type="submit" class="chip" disabled=${disabled}>Set goal</button>
      </form>
      <div class="notice">Changing a goal resets validation for all categories. Saved weights are preserved.</div>
    </details>`}
  </div>`;
}

// `restarting`: the server is away for a restart that this page asked for.
export function DFusionPanel({ resident, onUpdate, restarting = false }) {
  const [info, setInfo] = useState(null);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState('');
  const [error, setError] = useState('');
  const version = useRef(0);
  useEffect(() => {
    let alive = true, timer;
    const fetchStatus = async () => {
      const v = version.current;
      try {
        const result = await getDFusion();
        if (!alive) return;
        if (v === version.current) { setInfo(result); setError((old) => (old === UNREACHABLE ? '' : old)); }
        if (!result?.enabled) return;
      } catch (e) {
        if (!alive || e.status === 404) return;
        if (v === version.current) setError(e.message);
      }
      if (alive) timer = setTimeout(fetchStatus, 5000);
    };
    fetchStatus();
    return () => { alive = false; clearTimeout(timer); };
  }, []);
  if (!info?.enabled) return null;
  const act = async (action, value) => {
    if (!info.control || busy) return;
    version.current++;
    setBusy(true); setError(''); setMessage('');
    try {
      const result = await setDFusion(action, value);
      setInfo(result); onUpdate?.(result);
      if (action === 'save') setMessage('Progress saved.');
      if (action === 'threshold') setMessage('Goal saved.');
    } catch (e) { setError(e.message); }
    finally { version.current++; setBusy(false); }
  };
  return DFusionControls({ info, resident, busy, message, error: restarting && error === UNREACHABLE ? '' : error, act });
}

export function DFusionControls({ info, resident, busy, message, error, act }) {
  const s = info.state, selected = s.modes.split(',');
  const release = releaseNotice(info);
  const locked = s.lock === 'frozen', can = info.control && !busy;
  return html`<section class="card-sec dfusion" aria-label="DFusion">
    <div class="df-row"><h3 style="margin:0">DFusion</h3><span class="df-phase">${phase(s)}</span></div>
    <dl class="kv">
      <dt>model</dt><dd>${info.model}${resident && resident !== info.model ? ' · not resident' : ''}</dd>
      <dt>head</dt><dd>${s.teacher_only ? 'Seed training only · K=0' : html`
        ${s.backend === 'seed' ? 'Host seed' : s.backend === 'dflash2' ? 'DFlash2' : 'DSpine'} · ${s.active_rank ? 'rank ' + s.active_rank : 'base'} · K=${s.width} validation`}</dd>
      ${!s.read_only ? html`
        <dt>training</dt><dd>rank ${s.rank} / ${s.max_rank} · ${fmtInt(s.steps)} examples</dd>
        <dt>source</dt><dd>${s.source} · ${fmtInt(s.lessons)} synthetic lessons</dd>
        <dt>validation</dt><dd>${fmtInt(s.trials)} trials · ${fmtInt(s.promotions)} promotions · ${fmtInt(s.auto_rollbacks ?? 0)} automatic rollbacks</dd>
        ${!s.teacher_only && s.goals[0]?.category !== 'all' && html`<dt>live proposals</dt><dd>${fmtInt(s.labelled ?? 0)} labeled · ${fmtInt(s.detected ?? 0)} detected · ${fmtInt(s.unassigned ?? 0)} unassigned</dd>`}
        <dt>buffer</dt><dd>${fmtInt(s.buffer)} / ${fmtInt(s.capacity)} · ${fmtInt(s.dropped)} dropped</dd>
        ${s.backend !== 'seed' && html`<dt>capture</dt><dd>${percent(s.capture_overhead)} last measured · stride ${s.stride}</dd>`}
        <dt>background</dt><dd>${fmtInt(Math.round(s.background_seconds))} s${s.background_wh != null ? ' · ' + s.background_wh.toFixed(3) + ' Wh estimated' : ''}</dd>
        ${s.last_watts != null && html`<dt>device</dt><dd>${s.last_watts.toFixed(1)} W at last check</dd>`}
      ` : null}
    </dl>
    ${s.read_only ? html`<p class="notice">Inference-only export</p>` : html`
      ${s.teacher_only && html`<p class="notice">Batch lanes can train a seed. Reopen this checkpoint with <code>--parallel 1</code> to validate, promote and use it. Any scores shown are from earlier runs.</p>`}
      ${release && html`<p class="notice">${release}</p>`}
      ${s.budget_exhausted ? html`<p class="notice">Background generation budget used for this run.</p>`
        : s.power_wait && html`<p class="notice">Waiting for device power to drop.</p>`}
      ${s.goals.map((g) => html`<${Goal} key=${g.category + '/' + g.target} goal=${g}
        act=${act} editable=${info.control} disabled=${!can || s.pending} teacher=${s.teacher_only} />`)}
      ${s.pending && html`<p class="notice">Promote or discard the trial before editing goals.</p>`}
      ${s.specializations.length ? html`<p class="notice">Recurring work · ${s.specializations.map((d) => d.category + ' (' + d.requests + ')').join(', ')}</p>` : null}
      <div class="df-row" role="group" aria-label="Training modes">
        ${modes.map((mode) => html`<button key=${mode} class=${cx('chip', selected.includes(mode) && 'on')}
          title=${hints[mode]} aria-pressed=${selected.includes(mode)} disabled=${!can}
          onClick=${() => act('modes', toggleMode(s.modes, mode))}>${mode}</button>`)}
      </div>
      <div class="df-row"><label for="df-discovery">Discovery</label>
        <select id="df-discovery" value=${s.discovery || 'off'} disabled=${!can}
          onChange=${(e) => act('discovery', e.target.value)}>
          <option value="off">Off</option>
          <option value="suggest">Suggest languages</option>
          <option value="auto">Adapt coding lessons</option>
        </select>
      </div>
      ${s.discovery && s.discovery !== 'off' && html`<p class="notice">Uses permitted text from ${fmtInt(s.discovery_min)} or more requests. Resets to the launch setting on restart.</p>`}
      <div class="df-row"><label for="df-lock">Weights</label>
        <select id="df-lock" value=${s.lock} disabled=${!can} onChange=${(e) => act('lock', e.target.value)}>
          ${locks.filter(([id]) => id !== 'first' || !s.promotions).map(([id, title]) => html`<option value=${id}>${title}</option>`)}
        </select>
      </div>`}
    <div class="df-row">
      <button class=${cx('chip', s.modes === 'paused' && 'on')} disabled=${!can} onClick=${() => act('modes', 'paused')}>Infer only</button>
      <button class=${cx('chip', s.modes === 'disabled' && 'on')} disabled=${!can} onClick=${() => act('modes', 'disabled')}>Bypass</button>
      ${!s.read_only && html`<button class="chip" disabled=${!can} onClick=${() => act('save')}>Save</button>`}
      ${s.pending && !s.teacher_only && html`<button class="chip" disabled=${!can || locked} onClick=${() => act('promote')}>Promote</button>`}
      ${s.pending && html`<button class="chip" disabled=${!can || locked} onClick=${() => act('discard')}>Discard trial</button>`}
      ${s.rollback && html`<button class="chip" disabled=${!can || locked || !!s.rollback_rank_locked} onClick=${() => act('rollback')}>Roll back</button>`}
      ${['limited', 'settled', 'error'].includes(s.phase) && html`<button class="chip" disabled=${!can || locked} onClick=${() => act('resume')}>Resume learning</button>`}
    </div>
    ${s.rollback_rank_locked && html`<p class="notice">The previous head has a different rank. Choose “Allow growth and shrink” to roll back.</p>`}
    ${!info.control && html`<p class="notice">Open Gaudium on the local network to change these settings.</p>`}
    ${(s.error || error) && html`<p class="notice df-error" role="alert">${error || s.error}</p>`}
    <span class="notice" role="status">${message}</span>
  </section>`;
}
