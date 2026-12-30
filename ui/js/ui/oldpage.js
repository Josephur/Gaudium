// The notice of a page that is older than the one the server has now (lib/oldpage.js).
import { html } from './h.js';

export function OldPageNotice({ busy, onReload, onLater }) {
  return html`<div class="old-page" role="status">
    <span>A new version of this page is ready.${busy ? ' You can reload it after this reply.' : ''}</span>
    <button class="btn primary" disabled=${busy} title="Load the new page. The open chat and the text in the message box stay." onClick=${onReload}>Reload</button>
    <button class="btn" title="Hide this until the next version" onClick=${onLater}>Later</button>
  </div>`;
}
