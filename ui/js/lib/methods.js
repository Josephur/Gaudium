// The server advertises one intact ID per sampling mode. Commas can be part of an ID.
export function advertisedMethods({ greedy, sampled }, isGreedy) {
  const ids = [...new Set([greedy, isGreedy ? null : sampled].filter(Boolean))];
  return ids.length ? ids : null;
}

export function methodPlanFor(settings, methods, isGreedy) {
  if (isGreedy || !methods.greedy || settings.method !== methods.greedy || methods.greedy === methods.sampled) return null;
  if (settings.temperature === '' || settings.temperature == null) return { kind: 'greedy', method: settings.method };
  return { kind: 'fallback', method: settings.method, used: methods.sampled };
}

export function requestMethodSettings(settings, plan) {
  if (plan?.kind === 'greedy') return { ...settings, temperature: 0 };
  if (plan?.kind === 'fallback') return { ...settings, method: plan.used };
  return settings;
}
