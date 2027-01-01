// What a model is loaded in, as the server describes it (`load_options`). The server names every part, every option and every
// reason; nothing here knows a format, a drafter or a model (no DOM; tested in ui/test/formats.test.mjs).

// Two choices that load the same.
export const sameFormats = (a, b) => !!a && !!b && [...new Set([...Object.keys(a), ...Object.keys(b)])].every((k) => (a[k] ?? null) === (b[k] ?? null));

const GIB = 2 ** 30;
export const gib = (bytes) => (bytes / GIB).toFixed(1) + ' GiB';

// Why an option is grey, in two words: open work of this project, or something no work on this model changes.
export const greyWord = (o) => (o.state === 'later' ? 'Not built yet' : o.state === 'never' ? 'Not possible' : o.state === 'refused' ? 'Not with these settings' : '');
export const reason = (o) => (o.why || '') + (o.state === 'later' && o.issue ? ` (issue #${o.issue})` : '');

// The grey options of all parts in two lists: { later: [{ name, why }], never: [...] }.
export function greyed(view) {
  const out = { later: [], never: [] };
  for (const p of view?.parts || []) for (const o of p.options) if (out[o.state]) out[o.state].push({ name: `${p.label}: ${o.label}`, why: reason(o) });
  return out;
}

// What a click on `o` changes: the served model the choice belongs to, its formats, and in words what goes with it.
export function pickOption(o) {
  if (o.state !== 'ok') return null;
  return { id: o.entry, formats: o.formats, note: o.also?.length ? `This also changes: ${o.also.join(', ')}.` : '' };
}

// The line about memory, and how much of the card the plan takes (0 to 1).
export function memoryLine(view) {
  const { plan, limit } = view || {};
  if (!plan || !(plan.bytes > 0)) return { text: '', part: 0 };
  return { text: `Needs ${gib(plan.bytes)} of card memory${limit ? ` of the ${gib(limit)} a load can use` : ''}.`, part: limit ? Math.min(plan.bytes / limit, 1) : 0 };
}
