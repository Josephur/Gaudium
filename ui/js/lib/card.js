// The card queue as the engine record tells it (no DOM; tested in ui/test/card.test.mjs).
// Where the server stands in the card queue (`card_queue` of the engine record): the place, the expected
// wait (which counts the engine's own start) and what it rests on. Null outside the queue.
export function queueLine(engine) {
  const q = engine && engine.card_queue;
  if (!q || q.member !== 'queued') return null;
  const h = q.holder;
  if (h && h.stuck) return `The card is stuck: ${h.owner} left a process on it, and a person has to look.`;
  const place = q.position != null ? `Position ${q.position} in the card queue` : 'In the card queue';
  const eta = q.eta_s == null ? '' : q.eta_basis === 'history'
    ? `, about ${fmtWait(q.eta_s)} (from past jobs)` : `, at most about ${fmtWait(q.eta_s)} (from the jobs' leases)`;
  const job = h ? ` ${h.owner}${h.note ? ` (${h.note})` : ''} has the card.` : '';
  return `${place}${eta}.${job}`;
}

// The card's power, temperature and utilization (`telemetry` of the engine record or event, sampled
// by `--card-telemetry`): { text, title }, or null when no source is set. The management library's
// utilization is derived from power and can exceed 100%; a source that cannot be read gives its reason.
export function telemetryLine(t) {
  if (!t || typeof t !== 'object') return null;
  const parts = [];
  if (t.power_w != null) parts.push(`${Math.round(t.power_w)} W`);
  if (t.temp_c != null) parts.push(`${t.temp_c} °C`);
  if (t.util_pct != null) parts.push(`${t.util_pct}% util`);
  const why = t.error ? `${parts.length ? 'partly unread' : 'no card readings'}: ${t.error}` : '';
  const text = parts.length ? `card ${parts.join(' · ')}${t.error ? ' (partly unread)' : ''}` : 'card readings unavailable';
  const age = t.age_s != null ? `, read ${Math.round(t.age_s)} s before this update` : '';
  const util = t.util_pct != null ? ' Utilization is the management library\'s figure, derived from power: it can exceed 100%.' : '';
  return { text, title: `From the ${t.source || 'card telemetry source'}${age}.${util}${why ? ` ${why[0].toUpperCase()}${why.slice(1)}.` : ''}`, ok: !t.error };
}

function fmtWait(s) { return s < 90 ? `${Math.round(s)} s` : `${Math.round(s / 60)} min`; }

// Long host operation currently running in the engine process (`busy` / `busy_for_s` of the engine
// record, e.g. `compile recipe g_q4_pf_gdn_mme_T1024_fp8`). Null when nothing is busy.
export function busyInfo(engine, receivedAt = 0, now = receivedAt) {
  const raw = engine && typeof engine.busy === 'string' ? engine.busy.trim() : '';
  if (!raw) return null;
  const delta = receivedAt && now > receivedAt ? (now - receivedAt) / 1000 : 0;
  const elapsed = Math.max(0, (Number(engine.busy_for_s) || 0) + delta);
  const m = raw.match(/^compile recipe\s+(.+)$/i);
  if (m) {
    const recipe = m[1].trim();
    return {
      kind: 'compile',
      raw,
      recipe,
      elapsed,
      headline: 'Compiling missing recipe',
      short: `compiling ${recipe}`,
      body: `Building a missing Synapse recipe on the host CPU (${recipe}). First-time recipes can take several minutes; once built it is cached on disk and prefill resumes automatically.`,
    };
  }
  return {
    kind: 'busy',
    raw,
    recipe: raw,
    elapsed,
    headline: 'Working on the host',
    short: raw,
    body: `Host operation running (${raw}). The card resumes automatically once it finishes.`,
  };
}
