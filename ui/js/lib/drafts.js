// Draft tokens: how many tokens the model's drafter guesses ahead in a step (the request field gaudium_draft_tokens,
// docs/server.md 7.4). The reply is the same at every number, only the speed changes. The server reports the range of the loaded
// drafter; a choice is kept for each model, because the ranges differ.

// The range the server reports: { min, max, default, drafter, widths, sampled } or { max: 0, reason }. null: it has not said.
export function draftRange(engine, hello) {
  const r = (engine && engine.info && engine.info.draft_tokens) || (hello && hello.draft_tokens);
  return r && Number.isInteger(r.max) ? r : null;
}

// 'auto', 'off', '3' or 'max:3' as the parts a control shows; null for anything else.
export function parseDraft(value) {
  if (value === 'auto' || value === 'off') return { kind: value };
  const m = /^(max:)?([1-9]\d{0,2})$/.exec(value || '');
  return m ? { kind: m[1] ? 'most' : 'exact', n: Number(m[2]) } : null;
}

export function draftLabel(value) {
  const p = parseDraft(value);
  if (!p) return String(value || '');
  return p.kind === 'most' ? `at most ${p.n}` : p.kind === 'exact' ? String(p.n) : p.kind;
}

// The choice kept for `model` ('' = the server's default). "Off" picked as a method before this control existed still counts.
export function savedDraft(settings, model) {
  const own = (settings.draftTokens || {})[model];
  if (own != null) return own;
  return settings.method === '0' ? 'off' : '';
}
export function withDraft(settings, model, value) {
  const draftTokens = { ...(settings.draftTokens || {}) };
  if (value) draftTokens[model] = value; else delete draftTokens[model];
  return draftTokens;
}

// What a request does with the kept choice: { value, sent, used, why }. `value` is shown in the control, `sent` goes into the
// request (null: nothing), `used` is what the reply is made with. `why`: the kept choice cannot be used now, and the reason.
export function draftPlan(range, saved, greedy) {
  if (!range || !range.max) return { value: 'off', sent: null, used: 'off', why: (range && range.reason) || '' };
  if (!greedy && range.sampled === false) {
    return { value: 'off', sent: null, used: 'off', why: 'This drafter works only at temperature 0. Set the temperature to 0 to use it.' };
  }
  const p = parseDraft(saved);
  if (p && p.n > range.max) {
    return { value: '', sent: null, used: range.default, why: `${draftLabel(saved)} was chosen before, but this drafter takes 1 to ${range.max}. The server default is used.` };
  }
  if (!p || saved === range.default) return { value: '', sent: null, used: range.default, why: '' };
  return { value: saved, sent: saved, used: saved, why: '' };
}

// The entries of the control, in groups. The number behind "at most" is below the maximum: at the maximum it is the same as auto.
export function draftChoices(range) {
  const upTo = (n) => Array.from({ length: Math.max(0, n) }, (_, i) => i + 1);
  const plain = [{ value: '', label: `${draftLabel(range.default)} (default)` }];
  for (const v of ['auto', 'off']) if (range.default !== v) plain.push({ value: v, label: v });
  return {
    plain,
    exact: upTo(range.max).map((n) => ({ value: String(n), label: String(n) })).filter((o) => o.value !== range.default),
    most: upTo(range.max - 1).map((n) => ({ value: `max:${n}`, label: `at most ${n}` })).filter((o) => o.value !== range.default),
  };
}

// One line about the loaded drafter for the settings.
export function draftHelp(range, drafter) {
  if (!range || !range.max) return (range && range.reason) || 'The engine has not said yet what its drafter can do.';
  const w = range.widths || [];
  const steps = w.length ? ` Its steps are prepared for ${w.length > 1 ? `${w.slice(0, -1).join(', ')} and ${w[w.length - 1]}` : w[0]}; another number runs in the next larger one.` : '';
  if (range.lookup && w.length) {   // a prompt lookup beside the drafter goes further than the drafter itself
    return `1 to ${range.max}. ${drafter || 'The drafter'} itself guesses at most ${Math.max(...w)}; a larger number counts for text that repeats something from this chat.`;
  }
  return `${drafter ? `${drafter} takes` : 'This drafter takes'} 1 to ${range.max}.${steps}`;
}
