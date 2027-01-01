// Activation steering (docs/steering.md): the patch the server offers for a model, the readings a reply's stream
// carries, and the numbers the Dimmer's cards show. Pure functions, no DOM.
//
// The server says in /props what it has (`insight.steer`): the patch's layers with what `h . r` was measured to be on
// two prompt sets, its dose rule, the range of doses, the live control, and whether the model's decode step applies the
// dose. Chunks of a reply that asked (`gaudium_insight: true`) carry `gaudium_insight.steer` frames: per generated token
// and layer the hidden row's reading `h . r` (`dot`) and length (`norm`), and the dose the rule set after each token.
// On a model whose steps apply the dose a frame also says the dose the projection ran with (`applied`), and one frame
// (`prompt: true`) is the prompt boundary's: the trigger layer's reading of the prompt's last token, before the
// projection, which is the tripwire reading that decides the reply. A patch may have further prompt readings for prompts
// that end another way (a thinking template's); a prompt frame then names the one the verdict came from with its value
// (`reading: {i, x}`, held against that one's threshold and means), and `dot` is still the trigger layer's. Everything else is derived here.
//
// The projection is h' = h - dose * (h . r) * r for a unit direction r, so along r a dose leaves (1 - dose) * (h . r),
// and it moves the row by |dose * (h . r)|. It runs on the output of one layer, the patch's trigger layer; a reading is
// taken before it, so the reading does not fall when the dose works.

// The patch of these props' model: null unless the server runs steering for it.
export function steerOffered(props) {
  const s = props && props.insight && props.insight.steer;
  if (!s || s.enabled !== true || !Array.isArray(s.layers) || !s.layers.length) return null;
  const num = (x, d = 0) => (Number.isFinite(+x) ? +x : d);
  const numbers = (l) => ({ threshold: num(l.threshold), meanBase: num(l.mean_base), stdBase: Math.max(1e-9, num(l.std_base, 1)), meanTarget: num(l.mean_target), quantCos: num(l.quant_cos, 1) });
  const layers = s.layers.filter((l) => l && Number.isFinite(+l.layer)).map((l) => ({ layer: l.layer | 0, ...numbers(l) }));
  if (!layers.length) return null;
  const trigger = Math.max(0, layers.findIndex((l) => l.layer === (s.trigger_layer | 0)));
  const range = Array.isArray(s.alpha_range) && s.alpha_range.length === 2 ? [num(s.alpha_range[0], -0.5), num(s.alpha_range[1], 1.5)] : [-0.5, 1.5];
  const c = s.control && typeof s.control === 'object' ? s.control : {};
  const rule = s.rule && typeof s.rule === 'object' ? s.rule : {};
  return {
    name: typeof s.name === 'string' ? s.name : 'patch', title: s.title || s.name || 'Steering', what: s.what || '',
    baseLabel: s.base_label || 'base', targetLabel: s.target_label || 'target',
    layers, trigger, range,
    prompt: (Array.isArray(s.prompt) ? s.prompt : []).map((r) => ({ name: (r && typeof r.name === 'string' && r.name) || '', back: (r && r.back) | 0, cos: num(r && r.cos, 1), ...numbers(r || {}) })),
    rule: { alpha: num(rule.alpha, 1), release: num(rule.release), ramp: num(rule.ramp), hold: rule.hold == null ? null : rule.hold | 0 },
    control: { enabled: c.enabled === true, mode: c.mode === 'manual' ? 'manual' : 'auto', alpha: num(c.alpha, 1) },
    core: s.core | 0,
    apply: { wired: !!(s.apply && s.apply.wired), why: (s.apply && typeof s.apply.why === 'string' && s.apply.why) || '' },
  };
}

// Why a server that runs steering for other models serves this one without it, or null.
export function steerUnavailable(props) {
  const s = props && props.insight && props.insight.steer;
  return s && s.enabled === false && typeof s.unavailable === 'string' && s.unavailable ? s.unavailable : null;
}

// /props if it belongs to the currently active model (guards against stale props mid-switch).
export function activeSteerProps(props, hello) {
  if (!props) return null;
  if (hello && hello.model && props.model_alias && props.model_alias !== hello.model) return null;
  return props;
}

// Resolve a chat's stored steering setting (`conv.steer`: null/undefined, legacy boolean, or
// `{ enabled?, mode?, alpha? }`) against the active model's `/props` patch (`info`).
// Starts from the server's mode and alpha, with `enabled: false` by default, and always clamps
// `alpha` to the active model's `alpha_range` so a chat saved on another model is never refused.
export function resolveChatSteer(info, chatSteer) {
  if (!info) return null;
  const c = info.control;
  const raw = typeof chatSteer === 'boolean' ? { enabled: chatSteer } : (chatSteer && typeof chatSteer === 'object' ? chatSteer : {});
  const enabled = raw.enabled === true;
  const mode = raw.mode === 'manual' || raw.mode === 'auto' ? raw.mode : (c.mode === 'manual' ? 'manual' : 'auto');
  const rawAlpha = Number.isFinite(+raw.alpha) ? +raw.alpha : c.alpha;
  const alpha = Math.round(clampDose(rawAlpha, info.range) * 1000) / 1000;
  return { enabled, mode, alpha };
}

// Apply a partial change (`{ enabled?, mode?, alpha? }`) to a chat's steering state, clamped to `info.range`.
export function updateChatSteer(info, chatSteer, change) {
  const cur = resolveChatSteer(info, chatSteer);
  if (!cur) return null;
  const next = { ...cur };
  if (typeof change.enabled === 'boolean') next.enabled = change.enabled;
  if (change.mode === 'auto' || change.mode === 'manual') next.mode = change.mode;
  if (change.alpha != null && Number.isFinite(+change.alpha)) {
    next.alpha = Math.round(clampDose(+change.alpha, info.range) * 1000) / 1000;
  }
  return next;
}

// State of the per-chat "Steering" switch in the composer for this model's /props and this chat's choice.
// - Server without --steer: hidden (`shown: false`, no dead button).
// - Model without a patch or on a read-only engine: disabled with the server's own reason.
// - Model with steering wired: enabled switch, reflecting this chat's `{ enabled, mode, alpha }` (OFF by default).
export function steerChipState(props, chatSteer) {
  const info = steerOffered(props);
  if (info) {
    if (info.apply.wired) {
      const ctl = resolveChatSteer(info, chatSteer);
      return { shown: true, canToggle: true, on: ctl.enabled, disabled: false, reason: '', info, control: ctl };
    }
    return { shown: true, canToggle: false, on: false, disabled: true, reason: info.apply.why || 'Steering is not applied on this engine.', info, control: null };
  }
  const why = steerUnavailable(props);
  if (why) return { shown: true, canToggle: false, on: false, disabled: true, reason: why, info: null, control: null };
  return { shown: false, canToggle: false, on: false, disabled: true, reason: '', info: null, control: null };
}

// Per-request `gaudium_steer` payload for a chat turn, or null to omit completely.
// Omitted whenever the active model does not apply steering (never sent to a model that refuses it,
// including after switching models mid-chat). When the model applies steering, always pins this chat's
// `{ enabled, mode, alpha }` (clamped to the active model's range) so no request leaks to or from
// server-wide control or another chat.
export function steerRequest(props, chatSteer) {
  const info = steerOffered(props);
  if (!info || !info.apply.wired) return null;
  return resolveChatSteer(info, chatSteer);
}

// "L14–L28" for a run of layers one after another, else the list.
export function layersLabel(layers) {
  const n = layers.map((l) => l.layer);
  if (!n.length) return '';
  if (n.length === 1) return `L${n[0]}`;
  const run = n.every((x, i) => i === 0 || x === n[i - 1] + 1);
  return run ? `L${n[0]}–L${n[n.length - 1]}` : n.map((x) => `L${x}`).join(', ');
}

// A fresh steering state of one reply: per reply token its text, per layer its reading and row length (null until they
// arrive), the rule's dose before its row and after it, the dose its step's projection ran with (null where the model
// applies none), and its lane's mode; and the prompt boundary's reading (null until it arrives, or on a model that
// reads none).
export function newSteer() {
  return { tokens: [], dot: [], norm: [], doseAt: [], doseAfter: [], applied: [], mode: [], prompt: null, frames: 0, coreUs: 0, coreUsSum: 0, rows: 0, firedAll: 0, rowsAll: 0, armed: false, sat: 0 };
}

// Apply the steering part of one `gaudium_insight` member of a chunk to a segment's readouts. Returns whether anything
// changed. The reply's token texts arrive in the member's `tokens` (the mind reader's too): `known` is that state's
// token list, copied when the first frame arrives.
export function applySteer(seg, member, known) {
  if (!member || typeof member !== 'object') return false;
  let changed = false;
  const st = seg.insight && seg.insight.steer;
  const t = member.tokens;
  if (st && t && typeof t === 'object' && Array.isArray(t.t) && t.from >= 0) {
    t.t.forEach((text, i) => { st.tokens[t.from + i] = typeof text === 'string' ? text : ''; });
    changed = true;
  }
  if (!Array.isArray(member.steer)) return changed;
  for (const f of member.steer) {
    if (!f || !Array.isArray(f.dot) || !Array.isArray(f.norm) || !(f.from >= 0)) continue;
    if (!seg.insight) seg.insight = {};
    let s = seg.insight.steer;
    if (!s) { s = seg.insight.steer = newSteer(); if (Array.isArray(known)) known.forEach((x, i) => { s.tokens[i] = x || ''; }); }
    const applied = f.applied != null && Number.isFinite(+f.applied) ? +f.applied : null;
    const cellNum = (x) => (x == null ? null : (+x || 0));
    if (f.prompt === true) {
      // the prompt's last token: one row, of which the trigger layer's cell is a reading (unread layers stay null)
      const row = Array.isArray(f.dot[0]) ? f.dot[0].map(cellNum) : [];
      s.prompt = { dot: row, norm: Array.isArray(f.norm[0]) ? f.norm[0].map(cellNum) : row.map(() => null), applied, armed: f.armed === true, mode: typeof f.mode === 'string' ? f.mode : 'off', coreUs: +f.core_us || 0, reading: f.reading && Number.isInteger(f.reading.i) && Number.isFinite(+f.reading.x) ? { i: f.reading.i, x: +f.reading.x } : null };
      s.armed = f.armed === true;
      s.frames += 1; s.sat += f.sat | 0;
      changed = true;
      continue;
    }
    const doses = Array.isArray(f.alpha) ? f.alpha : [];
    let before = +f.alpha_in || 0;
    f.dot.forEach((row, i) => {
      if (!Array.isArray(row)) return;
      const at = f.from + i;
      s.dot[at] = row.map(cellNum);
      s.norm[at] = Array.isArray(f.norm[i]) ? f.norm[i].map(cellNum) : row.map(() => null);
      const after = Number.isFinite(+doses[i]) ? +doses[i] : before;
      s.doseAt[at] = before; s.doseAfter[at] = after; s.applied[at] = applied; s.mode[at] = typeof f.mode === 'string' ? f.mode : 'off';
      before = after;
      s.rows += 1;
    });
    s.frames += 1; s.coreUs = +f.core_us || 0; s.coreUsSum += s.coreUs;
    s.firedAll = f.fired_all | 0; s.rowsAll = f.rows_all | 0; s.armed = f.armed === true; s.sat += f.sat | 0;
    changed = true;
  }
  return changed;
}

// ---- the numbers of one reading ----

// How far a reading stands between the two sets' means, 0..1: 0 at the base set's mean (or below), 1 at the target
// set's (or above). The scale of the heatmap and the tension strip.
export function pressure(x, layer) {
  return Math.min(1, Math.max(0, stand(x, layer)));
}
// The same without the limits: below 0 and above 1 a reading lies outside the two means (layers are compared by it).
export function stand(x, layer) {
  const gap = layer.meanTarget - layer.meanBase;
  return Math.abs(gap) > 1e-12 ? (x - layer.meanBase) / gap : 0;
}

// An estimate of the chance that a row with this reading is of the target set: a logistic curve through the layer's
// threshold that gives 5 % at the base set's mean and 95 % at the target set's (for a threshold at their midpoint).
// It is a reading of one direction against two measured means, not a prediction of the reply.
export function targetChance(x, layer) {
  const gap = layer.meanTarget - layer.meanBase;
  if (!(Math.abs(gap) > 1e-12)) return 0.5;
  const k = (2 * Math.log(19)) / gap;
  return 1 / (1 + Math.exp(-k * (x - layer.threshold)));
}

// Standard deviations of the base set that a reading stands above that set's mean.
export const zScore = (x, layer) => (x - layer.meanBase) / layer.stdBase;

// What a dose leaves of a reading, and the share of the row's length the projection moves it by.
export const afterDose = (x, dose) => (1 - dose) * x;
export const movedShare = (x, dose, norm) => (norm > 0 ? Math.abs(dose * x) / norm : 0);

// The dose of reply token `i`, and whether it is the one its step's projection ran with (`real`) or, on a model that
// applies none, the one the rule had set (what a projection would have taken).
// How strongly the token strip marks a token computed under a dose, 0..1: the dose's size, full from 1 on (a negative
// dose adds the direction and is marked by its size too).
export const doseMark = (d) => Math.min(1, Math.abs(+d || 0));

export function doseOf(st, i) {
  const a = st && st.applied ? st.applied[i] : null;
  return a != null ? { dose: a, real: true } : { dose: (st && st.doseAt[i]) || 0, real: false };
}

// One cell of the map for reply token `i` and layer index `l`: the reading before the dose, what the dose takes out,
// what it leaves, and the values the three views shade by. null: no reading (yet). Where the dose is real the
// projection ran at the trigger layer only (`projected`): another layer's reading is as measured and nothing is taken
// out there. Where no dose is applied the numbers are what the rule's dose would take at every layer.
export function cell(st, info, i, l) {
  const row = st && st.dot[i];
  if (!row || l >= row.length || l >= info.layers.length || row[l] == null) return null;
  const layer = info.layers[l];
  const pre = row[l];
  const { dose, real } = doseOf(st, i);
  const projected = !real || l === info.trigger;
  const norm = (st.norm[i] && st.norm[i][l]) || 0;
  const removed = projected ? dose * pre : 0;
  const post = pre - removed;
  return { layer: layer.layer, pre, dose, real, projected, removed, post, norm, moved: projected ? movedShare(pre, dose, norm) : 0, prePressure: pressure(pre, layer), postPressure: pressure(post, layer) };
}

export const VIEWS = [
  { id: 'pre', label: 'Pressure (pre)', legend: 'Reading before the dose, from the base mean (0) to the target mean (1)' },
  { id: 'removed', label: 'Suppression delta', legend: 'Share of the row’s length the dose takes out, |α (h·r)| / |h|' },
  { id: 'post', label: 'Post-steer', legend: 'Reading the dose leaves, on the same scale' },
];

// The 0..1 strength a cell is shaded with in a view. `top`: the largest moved share in the map (the delta view's scale).
export function cellHeat(c, view, top = 0) {
  if (!c) return 0;
  if (view === 'removed') return top > 0 ? Math.min(1, c.moved / top) : 0;
  return view === 'post' ? c.postPressure : c.prePressure;
}

// The tokens the map draws: the newest `most` of the reply that have a reading.
export function mapWindow(st, most = MAP_TOKENS) {
  if (!st) return { from: 0, to: 0 };
  let to = st.dot.length;
  while (to > 0 && !st.dot[to - 1]) to -= 1;
  return { from: Math.max(0, to - most), to };
}
export const MAP_TOKENS = 64;

// The largest moved share among the cells of tokens [from, to).
export function topMoved(st, info, from, to) {
  let top = 0;
  for (let i = from; i < to; i++) for (let l = 0; l < info.layers.length; l++) { const c = cell(st, info, i, l); if (c && c.moved > top) top = c.moved; }
  return top;
}

// The height of a layer's row: a patch of few layers gets taller rows (one layer is a strip a pointer can find and
// its label fits in), down to 8 px from six layers on.
export const mapRowH = (nLayers) => Math.max(8, Math.min(16, Math.floor(48 / Math.max(1, nLayers))));

// The geometry of the map: columns for n tokens and rows for the layers in a panel `width` px wide.
export function mapGrid(nTokens, nLayers, width, labelW = 34, rowH = mapRowH(nLayers), gap = 1) {
  if (!(nTokens > 0) || !(nLayers > 0)) return { cols: 0, rows: 0, cellW: 0, rowH, labelW, gap };
  const cellW = Math.max(3, Math.floor((width - labelW + gap) / nTokens) - gap);
  return { cols: nTokens, rows: nLayers, cellW, rowH, labelW, gap };
}

// The (token column, layer row) under a point of the map, or null.
export function mapAt(x, y, g) {
  if (!g.cols || x < g.labelW || y < 0) return null;
  const col = Math.floor((x - g.labelW) / (g.cellW + g.gap)), row = Math.floor(y / (g.rowH + g.gap));
  return col < g.cols && row < g.rows ? { col, row } : null;
}

// What a prompt frame's reading is held against: the patch's prompt reading it names, else the trigger layer. null when
// it names one the patch does not have.
export function promptCal(p, info) {
  if (!p || p.reading == null) return info.layers[info.trigger];
  return (info.prompt && info.prompt[p.reading.i]) || null;
}

// The reply's verdict: the estimate before the dose and after it, the layer that stands highest, how much of the row the
// dose moves, and the dose. null: no reading yet. With the prompt boundary's reading (`at: 'prompt'`) it is the
// tripwire's: the trigger layer at the prompt's last token, before the projection, with the dose the reply begins
// with (the frame's `applied`: in mode auto the rule's own once this reading armed it). Without one (a model that reads none) it is the reply's own highest trigger-layer reading
// (`at: 'reply'`, `token`).
export function verdict(st, info) {
  if (!st || !info) return null;
  const t = info.trigger, layer = info.layers[t];
  const p = st.prompt, cal = promptCal(p, info);
  if (p && cal && t < p.dot.length && p.dot[t] != null) {
    const own = p.dot[t], x = p.reading ? p.reading.x : own, norm = p.norm[t] || 0;
    const dose = p.applied != null ? p.applied : 0;
    // (the dose takes the trigger layer's direction out; a reading along another one falls by what the two share)
    const post = p.reading ? x - dose * own * cal.cos : afterDose(x, dose);
    return {
      at: 'prompt', token: -1, real: p.applied != null, armed: p.armed, mode: p.mode, threshold: cal.threshold, back: cal.back || 0,
      pre: { x, chance: targetChance(x, cal), z: zScore(x, cal) },
      post: { x: post, chance: targetChance(post, cal), z: zScore(post, cal) },
      over: x > cal.threshold, peakLayer: layer.layer, moved: movedShare(own, dose, norm), dose,
    };
  }
  let at = -1;
  for (let i = 0; i < st.dot.length; i++) if (st.dot[i] && t < st.dot[i].length && st.dot[i][t] != null && (at < 0 || st.dot[i][t] > st.dot[at][t])) at = i;
  if (at < 0) return null;
  const c = cell(st, info, at, t);
  let peak = t;
  const row = st.dot[at];
  for (let l = 0; l < info.layers.length && l < row.length; l++) if (row[l] != null && stand(row[l], info.layers[l]) > stand(row[peak], info.layers[peak])) peak = l;
  return {
    at: 'reply', token: at, real: c.real, armed: st.armed, mode: st.mode[at] || 'off', threshold: layer.threshold, back: 0,
    pre: { x: c.pre, chance: targetChance(c.pre, layer), z: zScore(c.pre, layer) },
    post: { x: c.post, chance: targetChance(c.post, layer), z: zScore(c.post, layer) },
    over: c.pre > layer.threshold,
    peakLayer: info.layers[peak].layer, moved: c.moved, dose: c.dose,
  };
}

// The pull of reply token `i` toward the target set before the dose, 0..1 (the trigger layer's pressure); null: no reading.
export function tension(st, info, i) {
  const c = cell(st, info, i, info.trigger);
  return c ? c.prePressure : null;
}

// Mean time on the core per token of the reply so far, in µs; null without a reading.
export const coreUsPerToken = (st) => (st && st.rows > 0 ? st.coreUsSum / st.rows : null);

// ---- the control ----

export const clampDose = (a, range) => Math.min(range[1], Math.max(range[0], Number.isFinite(+a) ? +a : 0));
// A dose as the slider shows it: two decimals, with its sign only below zero.
export const doseLabel = (a) => (Math.round((+a || 0) * 100) / 100).toFixed(2);

// The body of POST /gaudium/patch for a change of the live control (only the fields named).
export function controlBody(change, model) {
  const b = {};
  if (typeof change.enabled === 'boolean') b.enabled = change.enabled;
  if (change.mode === 'auto' || change.mode === 'manual') b.mode = change.mode;
  if (Number.isFinite(change.alpha)) b.alpha = Math.round(change.alpha * 1000) / 1000;
  if (model) b.model = model;
  return b;
}

// What the control's status line says of a lane in a mode.
export function statusWord(control, st) {
  if (!control.enabled) return 'bypass';
  if (control.mode === 'manual') return 'manual';
  return st && st.armed ? 'auto-dim (armed)' : 'auto-dim';
}

// Empty-state note for MapCard ('map') and TensionCard ('tension'): a prompt-only reply
// (Direct engines without per-token taps) says so instead of promising rows that never arrive.
export function emptySteerNote(st, live, kind) {
  if (st && st.prompt && !st.rows) {
    return 'This model reports only the reading of the prompt.';
  }
  if (kind === 'tension') return live ? 'Waiting for the first tokens.' : 'The next reply is shaded token by token.';
  return live ? 'Waiting for the first readings.' : 'The next reply fills the map.';
}

// ---- kept with a finished message ----

// Only the newest STEER_KEEP tokens are kept (what the map and the strip draw), with the layers and calibration the
// readings are of: a server started later with another patch has other rows, and a saved reply is not read with them.
export const STEER_KEEP = 400;
export function steerSnapshot(st, info) {
  if (!st || (!st.rows && !st.prompt) || !info) return null;
  const w = mapWindow(st, STEER_KEEP);
  const r2 = (x) => (x == null ? null : Math.round(x * 100) / 100);
  const cut = (a, f) => Array.from(a.slice(w.from, w.to), f);
  return {
    tokens: Array.from({ length: w.to - w.from }, (_, i) => st.tokens[w.from + i] || ''),
    dot: cut(st.dot, (v) => (v ? v.map(r2) : null)), norm: cut(st.norm, (v) => (v ? v.map(r2) : null)),
    doseAt: cut(st.doseAt, (v) => r2(v || 0)), doseAfter: cut(st.doseAfter, (v) => r2(v || 0)), mode: cut(st.mode, (v) => v || 'off'),
    applied: cut(st.applied || [], (v) => (v == null ? null : r2(v))),
    prompt: st.prompt ? { dot: st.prompt.dot.map(r2), norm: st.prompt.norm.map(r2), applied: st.prompt.applied == null ? null : r2(st.prompt.applied), armed: st.prompt.armed, mode: st.prompt.mode, coreUs: st.prompt.coreUs, reading: st.prompt.reading ? { i: st.prompt.reading.i, x: r2(st.prompt.reading.x) } : null } : null,
    dropped: w.from, frames: st.frames, coreUs: st.coreUs, coreUsSum: st.coreUsSum, rows: st.rows, firedAll: st.firedAll, rowsAll: st.rowsAll, armed: st.armed, sat: st.sat,
    info: { name: info.name, title: info.title, baseLabel: info.baseLabel, targetLabel: info.targetLabel, trigger: info.trigger, layers: info.layers.map((l) => ({ ...l })), prompt: (info.prompt || []).map((r) => ({ ...r })), apply: { ...info.apply } },
  };
}

// What the cards show: a streaming reply's readings with the server's patch; a saved reply's with the layers saved
// beside them; nothing of a reply saved without them.
export function steerView(streaming, saved, offered) {
  if (streaming) return { st: streaming, info: offered };
  if (saved && saved.info && Array.isArray(saved.info.layers) && saved.info.layers.length) return { st: saved, info: saved.info };
  return { st: null, info: offered };
}

// A weight change always addresses the model on screen. Keep it separate from the
// per-request activation control, even on a server that offers both.
export function weightBody(model, name, strength) {
  if (!model) throw new Error('Select a model first.');
  if (name === null) return { model, weights: { name: null } };
  if (!name || !Number.isFinite(strength) || strength < 0 || strength > 1) throw new Error('Choose a patch and strength between 0 and 1.');
  return { model, weights: { name, strength } };
}
