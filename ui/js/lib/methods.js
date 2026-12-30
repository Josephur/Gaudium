// Which drafting methods the page offers, and what a request asks for.
import { methodInfo } from './stats.js';

// The method id of a request that runs without speculation: the plain K=0 decode, which every speculative run is exact to.
export const METHOD_OFF = '0';

// The methods a request may name, each ID intact (commas can be part of an ID). `selectable`: the server's list
// (docs/server.md 7.4): the greedy ID first, the sampled ID when it differs, and "0" (no speculation) when the model has a
// drafter its engine can leave out of a request. A greedy request is not offered the sampled-only ID. Without the list (an
// older server) the greedy and sampled IDs. null: the engine has not said.
export function advertisedMethods({ greedy, sampled, selectable }, isGreedy) {
  const listed = Array.isArray(selectable) && selectable.length
    ? selectable.filter((id) => id && (!isGreedy || id === greedy || id === METHOD_OFF || id !== sampled))
    : [greedy, isGreedy ? null : sampled];
  const ids = [...new Set(listed.filter(Boolean))];
  return ids.length ? ids : null;
}

// A method's name in the pickers: "0" picked by hand turns the drafter off.
export function methodPickLabel(id) {
  return id === METHOD_OFF ? 'Off (no speculation)' : methodInfo(id).label;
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
