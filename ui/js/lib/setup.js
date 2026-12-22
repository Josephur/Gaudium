// Each row is an indivisible load target. Never synthesize a server alias.
export function profiles(models, catalog) {
  const byId = new Map(catalog.map(p => [p.id, p]));
  return models.map(m => {
    const p = byId.get(m.id);
    const name = m.id.replace(/-(FP8|BF16)$/i, '').replace(/-(Direct|DFlash2|Long)$/i, '');
    const quant = p?.embedding && /Q8_0\.gguf$/i.test(p.path) ? 'Q8_0' : (m.precision || 'default').toUpperCase();
    const draft = ({ dflash2: 'DFlash2', dspine: 'DSpine', mtp: 'MTP', dfusion: 'DFusion' })[p?.drafter] || 'None';
    return { ...m, ...p, name: p ? name : m.id, quant, draft,
      backend: !p ? 'Server' : p.embedding ? 'Embedding' : p.direct ? 'Direct' : 'Wave' };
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

// The slider's sizes: the ones the server admits, and the one the model runs at now.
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
  const stops = limits?.stops || [];
  const top = stops.at(-1);
  if (asked === current) return { value:asked };
  if (!top) return { error:limits?.reason || 'This model\'s context cannot be changed.' };
  if (asked > top) return { error:`This model supports up to ${tokens(top)} tokens here.` };
  const value = Math.ceil(asked / limits.step) * limits.step;
  if (limits.exact && !stops.includes(value))
    return { error:`This model runs only at ${stops.map(tokens).join(' or ')} tokens.` };
  return { value, rounded:value !== asked };
}

// Runs `attempt` again while the server answers 409 (a request or a switch holds the engine).
// `stopped` ends the wait with the server's own message; every other error passes through.
export async function whenFree(attempt, { waiting, stopped, pause = ms => new Promise(r => setTimeout(r, ms)) }) {
  for (;;) {
    try { return await attempt(); } catch (e) {
      if (e.status !== 409 || stopped()) throw e;
      waiting(true);
      await pause(1500);
      if (stopped()) throw e;
    }
  }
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
