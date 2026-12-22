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
