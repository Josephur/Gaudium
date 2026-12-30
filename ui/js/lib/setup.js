// The choices of the model screen: which models, contexts and features can be loaded.
//
// Each row is an indivisible load target. Never synthesize a server alias.
export function profiles(models, catalog, mock) {
  const byId = new Map(catalog.map(p => [p.id, p]));
  return models.map(m => {
    const p = byId.get(m.id);
    const name = m.id.replace(/-(FP8|BF16)$/i, '').replace(/-(Direct|DFlash2|Long)$/i, '');
    const quant = p?.embedding && /Q8_0\.gguf$/i.test(p.path) ? 'Q8_0' : (m.precision || 'default').toUpperCase();
    const draft = ({ dflash2: 'DFlash2', dspine: 'DSpine', mtp: 'MTP', dfusion: 'DFusion' })[p?.drafter] || 'None';
    return { ...m, ...p, name: p ? name : m.id, quant, draft,
      backend: p?.embedding ? 'Embedding' : mock ? 'Mock' : p?.direct ? 'Direct' : 'Server' };
  });
}

export function choose(rows, current, key, value) {
  const pool = rows.filter(r => r[key] === value && (key === 'name' || r.name === current.name));
  // Keep the other choices whenever possible, then prefer server order.
  for (const k of ['quant', 'backend', 'draft', 'path', 'draftPath']) {
    const matches = pool.filter(r => r[k] === current[k]);
    if (matches.length) pool.splice(0, pool.length, ...matches);
  }
  return pool[0];
}

// The features a model can load with, by their bit in a profile's `taps`.
const FEATURES = [[1, 'Context radar'], [2, 'Observatory'], [4, 'Mind reader']];

// One row per feature. `spareNic` is the server's mask of the features that run only on a NIC
// engine the machine leaves free (a server that links its cards may have none to spare).
export function features(row, disabled = 0, spareNic = 0) {
  return FEATURES.map(([bit, label]) => ({ bit, label, available: !!(row.taps & bit),
    on: !!(row.taps & bit & ~disabled), spareNic: !!(spareNic & bit) }));
}

export const tokens = n => Number(n).toLocaleString('en-US');

// The slider's sizes: up to the model's own limit, and the one the model runs at now.
export const contextStops = (limits, current) =>
  [...new Set([...(limits?.stops || []), current])].filter(n => n > 0).sort((a, b) => a - b);

// The stop nearest to `value` by ratio, so a typed size moves the slider to where it belongs.
export function nearestStop(stops, value) {
  const off = n => Math.abs(Math.log(n / Math.max(value, 1)));
  return stops.reduce((best, n, i) => off(n) < off(stops[best]) ? i : best, 0);
}

// Reads a typed context: "131072", "131,072", "128k" or "1m". `value` is the size the server
// will use, `error` says why it cannot.
export function parseContext(text, limits, current) {
  const m = /^(\d[\d,_ ]*)([km]?)$/i.exec(String(text).trim());
  const asked = m ? Number(m[1].replace(/[,_ ]/g, '')) * ({ k:1024, m:1048576 }[m[2].toLowerCase()] || 1) : 0;
  if (!Number.isSafeInteger(asked) || asked < 1) return { error:'Enter a number of tokens, such as 131072 or 128k.' };
  if (asked === current) return { value:asked };
  if (!limits?.model) return { error:'This model\'s context cannot be changed.' };
  if (asked > limits.model) return { error:`This model supports up to ${tokens(limits.model)} tokens.` };
  const value = Math.min(Math.ceil(asked / limits.step) * limits.step, limits.model);
  // (a size past what fits can still be asked for: the server answers with the memory it needs)
  return { value, rounded:value !== asked, over:value > limits.fits };
}

// Whether a context of `value` tokens leaves out the images the model has by default (`limits.images`: the largest size that
// keeps them, null when every size that fits does).
export const losesImages = (limits, value) => limits?.images != null && value > limits.images;

// The two numbers of the context line, for one model of the catalog: what it is set to, and what the model can do at most.
// `contextMax` is the largest total that can be asked for, `modelMax` the checkpoint's own limit for one conversation.
export function contextFacts(row) {
  const slots = row.slots > 1 ? row.slots : 1;
  const model = row.modelMax || 0;
  const max = Math.max(row.contextMax || 0, row.context || 0);
  const each = slots > 1 ? ` for all ${slots} slots together` : '';
  const stops = [max];
  for (let n = KV_CHUNK; n < max; n *= 2) stops.push(n);
  return { max, stops, set: `Set to ${tokens(row.context)} tokens${each}.`,
    model: model ? `This model's own maximum is ${tokens(model)} tokens${slots > 1 ? ' for each slot' : ''}.` : 'The model names no maximum of its own.',
    // (a backend that cannot reach the model's maximum says so)
    less: model && Math.floor(model / KV_CHUNK) * KV_CHUNK * slots > max ? `This backend can be set to ${tokens(max)} at most.` : '' };
}

const starters = { request: 'by a chat message or another request, not by this screen', program: 'by another program, not by this screen',
  start: 'by the server when it started', screen: 'in another tab or browser, not by this screen' };
const clock = (ms) => new Date(ms).toLocaleTimeString([], { hour: 'numeric', minute: '2-digit', second: '2-digit' });
// The load that runs, or the last one: which model, since when, and who started it. `me` is this tab's id, `readAt` when the
// engine record came in. Null when the server names none.
export function loadInfo(engine, me, readAt, now = readAt) {
  const l = engine && engine.load;
  if (!l || !l.model) return null;
  const at = readAt - 1000 * (l.for_s || 0);
  const mine = l.by === 'screen' && !!me && l.client === me;
  return { model: l.model, active: !!l.active, mine, at, clock: clock(at), seconds: Math.max(0, Math.round((now - at) / 1000)),
    by: mine ? 'here' : starters[l.by] || starters.program, error: l.error || '' };
}

// The server's context split (gaudium/src/server/ctx_budget.rs): the context is the model's total,
// shared by its parallel slots. One slot keeps it all; several get an even share in whole K/V
// chunks of 4,096 tokens. `error` is set when the total cannot give every slot one chunk.
export const KV_CHUNK = 4096;
export function slotContext(total, slots) {
  const t = Math.floor(Number(total)), n = Math.max(1, Math.floor(Number(slots) || 1));
  if (!(t > 0)) return { total: 0, slots: n, perSlot: 0, unused: 0, error: 'Enter a context length.' };
  if (n === 1) return { total: t, slots: 1, perSlot: t, unused: 0, error: '' };
  const perSlot = Math.floor(t / n / KV_CHUNK) * KV_CHUNK;
  if (!perSlot) return { total: t, slots: n, perSlot: 0, unused: 0,
    error: `The context is the total for all slots: ${n} slots need at least ${(n * KV_CHUNK).toLocaleString('en-US')} tokens.` };
  return { total: t, slots: n, perSlot, unused: t - perSlot * n, error: '' };
}

// The Engine & Model line for a model's context: the per-request limit, and the budget it is a share of.
export function contextLine(nCtx, budget) {
  const f = n => Number(n).toLocaleString('en-US');
  if (!budget || !(budget.slots > 1)) return `${f(nCtx)} tokens`;
  return `${f(nCtx)} tokens per slot · ${budget.slots} slots sharing ${f(budget.total)}`;
}

// What the screen asks when a saved draft was made for other formats than those selected.
export const draftClash = h => h?.fits !== false ? null :
  (h.needs && h.have ? `You have ${h.have} selected, but this DFusion draft was made for ${h.needs}.` : `This DFusion draft does not go with these settings: ${h.why}.`) +
  (h.formats ? ' Load the matching settings for this draft?' : '');
