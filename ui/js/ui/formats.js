// The rows of the model screen for what is loaded: weights, cache, drafter and their formats. It draws the server's answer.
import { html } from './h.js';
import { useState } from 'preact/hooks';
import { greyWord, greyed, memoryLine, reason } from '../lib/formats.js';

const shortPath = (value) => value.split('/').pop();

export function Part({ part, disabled, onPick }) {
  const [asked, ask] = useState('');
  const why = part.options.find((o) => o.value === asked && o.why);
  return html`<div class="format-part" role="radiogroup" aria-labelledby=${'format-' + part.key}>
    <span class="format-name" id=${'format-' + part.key}>${part.label}</span>
    <div class="format-options">${part.options.map((o) => {
      const on = o.value === part.value, word = greyWord(o);
      return html`<button type="button" key=${o.value} class=${'format-option ' + o.state} role="radio" aria-checked=${on} aria-disabled=${!!word || disabled}
        title=${o.why ? reason(o) : ''} onClick=${() => { ask(o.value === asked || !o.why ? '' : o.value); if (!word && !on && !disabled) onPick(o); }}>
        <b>${o.label}</b>${o.detail && html`<small>${shortPath(o.detail)}</small>`}
        ${word && html`<small class="format-grey">${word}${o.issue ? ` · #${o.issue}` : ''}</small>`}
        ${o.state === 'ok' && o.why && !on && html`<small>Smaller context only</small>`}</button>`;
    })}</div>
    ${part.note && html`<small class="format-why">${part.note}</small>`}
    ${why && html`<small class="format-why" role="status"><b>${why.label}:</b> ${reason(why)}</small>`}
  </div>`;
}

// `view`: the server's description of the choice on the screen; `checking`: a newer one is on its way.
export function Formats({ view, checking, note, disabled, onPick, error }) {
  if (!view) return html`<small role=${error ? 'alert' : 'status'}>${error ? 'The formats could not be read: ' + error : 'Reading which formats this model can load…'}</small>`;
  const grey = greyed(view), memory = memoryLine(view);
  const list = (title, rows) => rows.length ? html`<strong>${title}</strong><ul>${rows.map((r) => html`<li><b>${r.name}.</b> ${r.why}</li>`)}</ul>` : null;
  return html`<div class="formats" aria-busy=${!!checking}>
    ${view.parts.map((part) => html`<${Part} key=${part.key} part=${part} disabled=${disabled || checking} onPick=${onPick} />`)}
    <div class="format-notes">
      ${note && html`<small role="status">${note}</small>`}
      ${memory.text && html`<div class="format-memory"><span style=${{ width: (memory.part * 100).toFixed(1) + '%' }}></span></div><small>${memory.text}${checking ? ' Checking the new choice…' : ''}</small>`}
      ${view.plan?.refused && html`<small role="alert">It does not load like this: ${view.plan.refused}</small>`}
      ${view.untested && html`<small class="format-untested">${view.untested}</small>`}
      ${error && html`<small role="alert">${error}</small>`}
    </div>
    ${(grey.later.length > 0 || grey.never.length > 0) && html`<details class="engine-details format-greys"><summary>Why are some greyed out?</summary>
      ${list('Not built yet for this model', grey.later)}${list('Not possible here', grey.never)}</details>`}
  </div>`;
}
