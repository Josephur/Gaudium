// The form parts that the dialogs share: a labelled field and a row of exclusive buttons.
import { html, cx } from './h.js';

export const Field = ({ label, help, children, id, changed }) => html`<div class=${cx('field', changed && 'changed')}>${label ? html`<label for=${id}>${label}${changed ? html`<${Changed} />` : null}</label>` : null}${children}${help ? html`<div class="help" id=${id ? id + '-help' : undefined}>${help}</div>` : null}</div>`;

export const Changed = () => html`<span class="changed-mark">changed</span>`;

export function Seg({ value, options, onChange, label, disabled = false }) {
  return html`<div class="seg-ctl" role="radiogroup" aria-label=${label}>${options.map(([v, t]) => html`<button type="button" role="radio" disabled=${disabled} aria-checked=${value === v} class=${value === v ? 'on' : ''} onClick=${() => onChange(v)}>${t}</button>`)}</div>`;
}
