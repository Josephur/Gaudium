// Ghost drafts (gaudium --ghost-drafts; docs/ghost-drafts.md): what the server offers, what a request asks for, and the
// state the reply draws. Pure functions, no DOM.
//
// The server says in /props that it offers them (`ghost_drafts`); a request asks with `gaudium_ghost: true`; chunks of the
// reply's stream then carry a `gaudium_ghost` member: `draft` (the drafts the step running now verifies, one text piece per
// token, continuing the reply's text) and `settle` (what became of the last draft when its step landed: its first `solid`
// pieces are text now, in the same chunk's delta, the next `faded` fade away).

// What the server offers. Nothing unless /props says so.
export function ghostOffered(props) {
  return !!(props && props.ghost_drafts && props.ghost_drafts.enabled);
}

// Whether a request asks for ghost drafts: the server offers them and the reader has not turned them off.
export function ghostWanted(props, settings) {
  return ghostOffered(props) && !(settings && settings.ghost === false);
}

// How long a faded tail takes to disappear (ms): the CSS animation of .ghost-fade lasts as long.
export const FADE_MS = 450;

export function newGhost() {
  return { draft: null, fade: null, steps: 0, shown: 0, solid: 0, faded: 0 };
}

const count = (v) => (Number.isFinite(v) && v > 0 ? Math.floor(v) : 0);

// Apply one `gaudium_ghost` member to a segment (after the chunk's text). `now`: the client clock in ms. Returns whether the
// ghost changed.
export function applyGhost(seg, member, now = 0) {
  if (!member || typeof member !== 'object') return false;
  const g = seg.ghost || (seg.ghost = newGhost());
  let changed = false;
  const st = member.settle;
  if (st && typeof st === 'object' && g.draft) {
    const toks = g.draft.tokens;
    const solid = Math.min(count(st.solid), toks.length);
    const faded = Math.min(count(st.faded), toks.length - solid);
    const text = toks.slice(solid, solid + faded).join('');
    g.fade = text ? { text, at: now } : null;
    g.steps += 1; g.shown += solid + faded; g.solid += solid; g.faded += faded;
    g.draft = null;
    changed = true;
  }
  const d = member.draft;
  if (d && typeof d === 'object' && Array.isArray(d.tokens)) {
    const tokens = d.tokens.filter((t) => typeof t === 'string');
    g.draft = tokens.length ? { tokens, width: count(d.width), at: now } : null;
    changed = true;
  }
  return changed;
}

// The reply's ghost readout: drafts shown, how many became text, their share, and how many per step.
export function ghostStats(g) {
  if (!g || !g.steps) return null;
  return { steps: g.steps, shown: g.shown, solid: g.solid, faded: g.faded, rate: g.shown ? g.solid / g.shown : 0, perStep: g.solid / g.steps };
}

// The sum of the readouts of a reply's segments (a tool loop has one per pass).
export function sumGhostStats(list) {
  const t = { steps: 0, shown: 0, solid: 0, faded: 0 };
  for (const g of list) if (g && g.steps) { t.steps += g.steps; t.shown += g.shown; t.solid += g.solid; t.faded += g.faded; }
  return ghostStats(t);
}

// What a finished segment keeps: the counts only.
export function ghostSnapshot(g) {
  const s = ghostStats(g);
  return s ? { steps: s.steps, shown: s.shown, solid: s.solid, faded: s.faded } : null;
}

const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

// The HTML drawn after the reply's text: the faded tail of the last step (while it fades) and the drafts of the step running
// now. A redraw restarts the fade where it stands (a negative delay), so the text can be redrawn as often as chunks come.
export function ghostTail(g, now = 0) {
  if (!g) return '';
  let out = '';
  if (g.fade && now - g.fade.at < FADE_MS) {
    out += `<span class="ghost-fade" style="animation-delay:${-Math.max(0, Math.round(now - g.fade.at))}ms">${esc(g.fade.text)}</span>`;
  }
  if (g.draft) out += `<span class="ghost" title="Drafts the step running now verifies">${esc(g.draft.tokens.join(''))}</span>`;
  return out;
}

// Put `tail` at the end of the last block of rendered Markdown (inside its paragraph, list item, heading or code block), so
// the ghost continues the text on its line. Without such a block it gets a paragraph of its own.
const END = /<\/(p|li|h[1-6]|code|td|th)>(\s*<\/(ul|ol|pre|blockquote|tr|tbody|table|li|ul|ol)>)*\s*$/;
export function injectGhost(html, tail) {
  if (!tail) return html;
  const m = END.exec(html || '');
  if (!m) return `${html || ''}<p>${tail}</p>`;
  return html.slice(0, m.index) + tail + html.slice(m.index);
}
