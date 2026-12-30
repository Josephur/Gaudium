// The "draft tokens" control of the message box and of the settings (lib/drafts.js).
import { html } from './h.js';
import { draftChoices } from '../lib/drafts.js';

export function DraftPick({ id, plan, onPick, prefix = '' }) {
  const { range, value, why } = plan;
  if (!range || !range.max || value === 'off' && why) {
    return html`<select id=${id} class="draft-pick" disabled title=${why}><option>${prefix}off</option></select>`;
  }
  const c = draftChoices(range);
  const opt = (o) => html`<option value=${o.value}>${prefix}${o.label}</option>`;
  return html`<select id=${id} class="draft-pick" value=${value} onChange=${(e) => onPick(e.target.value)}>
    ${c.plain.map(opt)}
    ${c.exact.length ? html`<optgroup label="Exactly this many">${c.exact.map(opt)}</optgroup>` : null}
    ${c.most.length ? html`<optgroup label="Engine chooses, at most">${c.most.map(opt)}</optgroup>` : null}
  </select>`;
}
