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

function fmtWait(s) { return s < 90 ? `${Math.round(s)} s` : `${Math.round(s / 60)} min`; }
