// The words and numbers of the DFusion panel (no DOM).
export const modes = ['passive', 'idle', 'autonomous'];

export function toggleMode(current, mode) {
  const selected = new Set(current.split(','));
  if (selected.has(mode)) selected.delete(mode);
  else selected.add(mode);
  return modes.filter((m) => selected.has(m)).join(',') || 'paused';
}

export function percent(n) {
  return Number.isFinite(n) ? (100 * n).toFixed(1).replace(/\.0$/, '') + '%' : '–';
}

export function labelCheck(check) {
  if (!check) return '';
  const { matched, other, unassigned } = check;
  const total = matched + other + unassigned;
  const basis = check.source === 'both' ? 'prompt and reply'
    : check.source === 'prompts' ? 'prompt' : 'reply';
  return `Held-out labels from ${basis} · ${matched}/${total} matched · ${other} different · ${unassigned} unassigned`;
}

export function releaseNotice(info) {
  const delay = info.state.autonomous_after_s, limit = info.idle_release_s;
  if (!info.state.modes.split(',').includes('autonomous') || !(limit > 0)) return '';
  const warning = delay >= limit ? 'The model may park before practice starts.' : 'Practice stops when the model parks.';
  return `${warning} Lessons start after ${delay} s of quiet. ${info.release_policy} is ${limit} s.`;
}

export function phase(s) {
  if (s.modes === 'disabled') return 'Bypassed';
  if (s.phase === 'error') return 'Needs attention';
  if (s.phase === 'frozen') return 'Frozen';
  if (s.modes === 'paused') return 'Paused';
  return ({ staged: 'Awaiting promotion', validating: 'Validating', settled: 'Goals met',
    limited: 'Plateau reached', shrinking: 'Testing a smaller head', learning: 'Learning' })[s.phase] || s.phase;
}
