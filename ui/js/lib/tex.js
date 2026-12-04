// TeX that models write but KaTeX cannot parse, rewritten to the nearest form it can (no DOM).
//
// KaTeX's array environments (array, darray) take only l, c, r, | and : in their column spec.
// LaTeX also allows @{..} and !{..} column separators, >{..} and <{..} cell hooks, p / m / b
// paragraph columns with a width, *{n}{spec} repeats and a [t] / [b] position argument; KaTeX
// refuses each of them ("Unknown column alignment"), and the whole formula then shows as source.

const KEEP = new Set(['l', 'c', 'r', '|', ':']);
const MAX_REPEAT = 64;

// index of the '}' that closes the group opened at src[open] === '{', or -1 when it is not closed
function closeOf(src, open) {
  let depth = 0;
  for (let i = open; i < src.length; i++) {
    const ch = src[i];
    if (ch === '\\') { i++; continue; }
    if (ch === '{') depth++;
    else if (ch === '}' && --depth === 0) return i;
  }
  return -1;
}

// the brace group starting at or after src[i] (spaces skipped): { body, end } or null
function groupAt(src, i) {
  while (src[i] === ' ') i++;
  if (src[i] !== '{') return null;
  const end = closeOf(src, i);
  return end < 0 ? null : { body: src.slice(i + 1, end), end };
}

// a LaTeX array column spec rewritten to one KaTeX accepts: separators and cell hooks are
// dropped (KaTeX's own column gap stays), paragraph and unknown columns become l, repeats are
// expanded (up to MAX_REPEAT columns at a time)
export function katexColumnSpec(spec) {
  let out = '';
  for (let i = 0; i < spec.length; i++) {
    const ch = spec[i];
    if (KEEP.has(ch) || ch === ' ') { out += ch; continue; }
    if ('@!<>'.includes(ch)) {
      const g = groupAt(spec, i + 1);
      if (g) i = g.end;
      continue;
    }
    if ('pmb'.includes(ch)) {
      const g = groupAt(spec, i + 1);
      if (g) i = g.end;
      out += 'l';
      continue;
    }
    if (ch === '*') {
      const n = groupAt(spec, i + 1);
      const body = n && groupAt(spec, n.end + 1);
      if (!body) continue;
      const times = Math.min(MAX_REPEAT, Math.max(0, parseInt(n.body.trim(), 10) || 0));
      out += katexColumnSpec(body.body).repeat(times);
      i = body.end;
      continue;
    }
    if (/[A-Za-z]/.test(ch)) out += 'l';
  }
  return out;
}

// every \begin{array} / \begin{darray} in tex with its column spec made KaTeX-safe; tex that
// needs no change comes back unchanged
export function katexCompat(tex) {
  if (!tex.includes('array}')) return tex;
  const head = /\\begin\{(d?array)\}\s*(\[[a-z]*\]\s*)?/g;
  let out = '', from = 0, m;
  while ((m = head.exec(tex))) {
    const open = m.index + m[0].length;
    if (tex[open] !== '{') continue;
    const end = closeOf(tex, open);
    if (end < 0) break;
    const spec = tex.slice(open + 1, end);
    const safe = katexColumnSpec(spec);
    if (safe === spec && !m[2]) continue;
    out += tex.slice(from, m.index) + `\\begin{${m[1]}}{${safe}}`;
    from = end + 1;
    head.lastIndex = from;
  }
  return from ? out + tex.slice(from) : tex;
}
