// Pure (no DOM) calculations for Brain Scan X-Ray mode:
//   - Shannon entropy (bits) and alternate branch ordering from #144 per-token logprobs
//   - Click-to-fork prefix reconstruction aligned with /v1/chat/completions `continue_final_message`
//   - MoE expert routing & cache overlay summary from model_desc + sections.moe

import { placementOf } from './model.js';

export function tokenTextOf(entry) {
  if (!entry || typeof entry !== 'object') return '';
  if (typeof entry.token === 'string' && entry.token.length > 0) return entry.token;
  if (Array.isArray(entry.bytes) && entry.bytes.length > 0 && typeof TextDecoder !== 'undefined') {
    try { return new TextDecoder('utf-8', { fatal: false }).decode(new Uint8Array(entry.bytes)); }
    catch { return ''; }
  }
  return typeof entry.token === 'string' ? entry.token : '';
}

// Compute Shannon entropy (bits), surprisal (bits), probability, normalized heat [0, 1],
// and sorted alternate candidates from `{ t, lp, top: [{ t, lp }] }`.
export function tokenEntropy(tok) {
  const chosenText = (tok && tok.t) || '';
  const chosenLp = tok && Number.isFinite(Number(tok.lp)) ? Number(tok.lp) : null;
  const prob = chosenLp == null ? 0 : Math.min(1, Math.max(0, Math.exp(chosenLp)));
  const surprisalBits = chosenLp == null ? 0 : Math.max(0, -chosenLp / Math.LN2);

  const byText = new Map();
  const add = (text, lp, isChosen) => {
    const nLp = Number(lp);
    if (!Number.isFinite(nLp)) return;
    const p = Math.min(1, Math.max(0, Math.exp(nLp)));
    const prev = byText.get(text);
    if (!prev) byText.set(text, { t: text, lp: nLp, prob: p, chosen: !!isChosen });
    else {
      if (isChosen) prev.chosen = true;
      if (nLp > prev.lp) { prev.lp = nLp; prev.prob = p; }
    }
  };
  if (tok && Array.isArray(tok.top)) {
    for (const alt of tok.top) {
      if (alt && typeof alt.t === 'string') add(alt.t, alt.lp, alt.t === chosenText);
    }
  }
  if (chosenLp != null) add(chosenText, chosenLp, true);

  let sumP = 0;
  for (const c of byText.values()) sumP += c.prob;
  const scale = sumP > 1 ? 1 / sumP : 1;
  let hBits = 0;
  for (const c of byText.values()) {
    const p = c.prob * scale;
    if (p > 1e-12) hBits += -p * Math.log2(p);
  }
  const tailP = Math.max(0, 1 - Math.min(1, sumP * scale));
  if (tailP > 1e-6) hBits += -tailP * Math.log2(tailP);

  const alts = Array.from(byText.values()).sort((a, b) => (b.lp - a.lp) || (a.chosen ? -1 : b.chosen ? 1 : 0));
  const heat = Math.max(0, Math.min(1, hBits / 3.5));
  return { hBits, surprisalBits, prob, heat, alts };
}

export function segmentXraySummary(tokens) {
  if (!Array.isArray(tokens) || tokens.length === 0) {
    return { count: 0, meanEntropy: 0, maxEntropy: 0, hotCount: 0 };
  }
  let sumH = 0, maxH = 0, hot = 0;
  for (const tok of tokens) {
    const { hBits } = tokenEntropy(tok);
    sumH += hBits;
    if (hBits > maxH) maxH = hBits;
    if (hBits >= 0.75) hot++;
  }
  return {
    count: tokens.length,
    meanEntropy: sumH / tokens.length,
    maxEntropy: maxH,
    hotCount: hot,
  };
}

// The assistant prefix of a fork: the reply up to token `tokIdx`, with `alt` in its place.
// `texts` ({ content, reasoning }: the segment's own text): an answer token that knows where its text starts
// (`s`, lib/stream.js) cuts the prefix from the answer's text there, and the fork keeps the whole reasoning (an
// answer token comes after all of it). Without them (tokens stored by an older page) the token texts are joined.
// Only answer tokens fork: /v1/chat/completions continues the final assistant message (continue_final_message),
// which needs some non-whitespace answer text.
export function forkPrefixForToken(tokens, tokIdx, alt, texts = null) {
  if (!Array.isArray(tokens) || tokIdx < 0 || tokIdx >= tokens.length || !alt || typeof alt.t !== 'string') {
    return { forkable: false, reason: 'invalid token index' };
  }
  const tok = tokens[tokIdx];
  const ch = tok.ch === 'reasoning' || tok.ch === 'control' ? tok.ch : 'content';
  const before = tokens.slice(0, tokIdx);
  let prefixReasoning = '';
  let prefixContent = '';
  if (texts && typeof texts.content === 'string' && Number.isInteger(tok.s) && ch === 'content') {
    prefixContent = texts.content.slice(0, tok.s) + alt.t;
    prefixReasoning = typeof texts.reasoning === 'string' ? texts.reasoning : '';
  } else {
    for (const t of before) {
      if (t.ch === 'reasoning') prefixReasoning += t.t || '';
      else if (t.ch !== 'control') prefixContent += t.t || '';
    }
    if (ch === 'reasoning') prefixReasoning += alt.t;
    else if (ch === 'content') prefixContent += alt.t;
  }

  const forkedTok = {
    t: alt.t,
    lp: Number.isFinite(Number(alt.lp)) ? Number(alt.lp) : 0,
    ch,
    top: Array.isArray(tok.top) ? tok.top : [],
    forked: true,
  };
  if (ch === 'content') forkedTok.s = prefixContent.length - alt.t.length;   // where it starts in the fork's answer
  const prefixTokens = [...before, forkedTok];
  const forkable = ch === 'content' && prefixContent.trim().length > 0;
  return {
    forkable,
    channel: ch,
    prefixContent,
    prefixReasoning,
    prefixTokens,
    altToken: alt.t,
    reason: forkable ? '' : (ch !== 'content' ? 'Fork from an answer token' : 'Needs at least one word before forking'),
  };
}

export function moeOverlaySummary(desc, sec) {
  if (!desc || !desc.known || !desc.moe) return null;
  const pl = placementOf(desc);
  const m = sec && sec.moe ? sec.moe : null;
  const cache = m && m.cache ? m.cache : null;
  const experts = desc.moe.experts || 0;
  const topK = desc.moe.topK || 0;
  return {
    experts,
    topK,
    layers: desc.layers || 0,
    form: desc.moe.form || '',
    activePct: experts > 0 ? (100 * topK) / experts : 0,
    placementMode: pl ? pl.mode : 'card',
    placementHeadline: pl ? pl.headline : `${experts} experts, top-${topK}`,
    placementShare: pl ? pl.share : 1,
    layersText: pl ? pl.layersText : '',
    steps: m ? m.steps || 0 : 0,
    hostRowsPerStep: m && m.steps ? m.hostRowsPerStep || 0 : 0,
    boundariesPerStep: m && m.steps ? m.boundariesPerStep || 0 : 0,
    boundaryMsPerStep: m && m.steps ? m.boundaryMsPerStep || 0 : 0,
    promotions: m ? m.promotions || 0 : 0,
    cache,
  };
}
