// The choices of the model screen: which models, contexts and features can be loaded.
import { gib } from './formats.js';
//
// Each row is an indivisible load target. Never synthesize a server alias.
export function profiles(models, catalog, mock) {
  const byId = new Map(catalog.map(p => [p.id, p]));
  return models.map(m => {
    const p = byId.get(m.id);
    const name = m.id.replace(/-(FP8|BF16)$/i, '').replace(/-(Direct|DFlash2|Long)$/i, '');
    const quant = p?.embedding && /Q8_0\.gguf$/i.test(p.path) ? 'Q8_0' : (m.precision || 'default').toUpperCase();
    const draft = ({ dflash2: 'DFlash2', dspine: 'DSpine', mtp: 'MTP', dfusion: 'DFusion' })[p?.drafter] || 'None';
    return { ...m, ...p, name: p ? name : m.id, quant, draft,
      backend: p?.embedding ? 'Embedding' : mock ? 'Mock' : p?.direct ? 'Direct' : 'Server' };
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

// The slider's sizes: up to the model's own limit, and the one the model runs at now.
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
  if (asked === current) return { value:asked };
  if (!limits?.model) return { error:'This model\'s context cannot be changed.' };
  if (asked > limits.model) return { error:`This model supports up to ${tokens(limits.model)} tokens.` };
  const value = Math.min(Math.ceil(asked / limits.step) * limits.step, limits.model);
  // (a size past what fits can still be asked for: the server answers with the memory it needs)
  return { value, rounded:value !== asked, over:value > limits.fits };
}

// Whether a context of `value` tokens leaves out the images the model has by default (`limits.images`: the largest size that
// keeps them, null when every size that fits does).
export const losesImages = (limits, value) => limits?.images != null && value > limits.images;

// The two numbers of the context line, for one model of the catalog: what it is set to, and what the model can do at most.
// `contextMax` is the largest total that can be asked for, `modelMax` the checkpoint's own limit for one conversation.
export function contextFacts(row) {
  const slots = row.slots > 1 ? row.slots : 1;
  const model = row.modelMax || 0;
  const max = Math.max(row.contextMax || 0, row.context || 0);
  const each = slots > 1 ? ` for all ${slots} slots together` : '';
  const stops = [max];
  for (let n = KV_CHUNK; n < max; n *= 2) stops.push(n);
  return { max, stops, set: `Set to ${tokens(row.context)} tokens${each}.`,
    model: model ? `This model's own maximum is ${tokens(model)} tokens${slots > 1 ? ' for each slot' : ''}.` : 'The model names no maximum of its own.',
    // (a backend that cannot reach the model's maximum says so)
    less: model && Math.floor(model / KV_CHUNK) * KV_CHUNK * slots > max ? `This backend can be set to ${tokens(max)} at most.` : '' };
}

const starters = { request: 'by a chat message or another request, not by this screen', program: 'by another program, not by this screen',
  start: 'by the server when it started', screen: 'in another tab or browser, not by this screen' };
const clock = (ms) => new Date(ms).toLocaleTimeString([], { hour: 'numeric', minute: '2-digit', second: '2-digit' });
// The load that runs, or the last one: which model, since when, and who started it. `me` is this tab's id, `readAt` when the
// engine record came in. Null when the server names none.
export function loadInfo(engine, me, readAt, now = readAt) {
  const l = engine && engine.load;
  if (!l || !l.model) return null;
  const at = readAt - 1000 * (l.for_s || 0);
  const mine = l.by === 'screen' && !!me && l.client === me;
  return { model: l.model, active: !!l.active, mine, at, clock: clock(at), seconds: Math.max(0, Math.round((now - at) / 1000)),
    by: mine ? 'here' : starters[l.by] || starters.program, error: l.error || '' };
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

// The slots, images, tiers and caches of the model screen. `edit`: what was chosen there ({ slots, images, kept, ple }, all
// optional), `row`: the model in the catalog, `start`: the slots the server was started with, `keptStart`: the kept prompt
// positions the server was started with. A choice that is the start's own is sent as null, so a later start with other options is
// not overruled by it.
export function roomOf(row, edit = {}, start, keptStart = row.keptStart) {
  // (a server of an earlier version names neither)
  if (row.slotsSet === undefined) return { can: false, slots: row.slots || 1, changed: false, error: '', room: null };
  const typed = edit.slots ?? row.slots, slots = Number(typed);
  const error = String(typed).trim() && Number.isSafeInteger(slots) && slots >= 1 ? '' : 'Enter a whole number of slots, 1 or more.';
  const base = { slots: error || edit.slots == null || slots === row.slots ? row.slotsSet : slots === start ? null : slots,
    images: edit.images === undefined ? row.imagesSet : edit.images };
  const slotsChanged = base.slots !== row.slotsSet || base.images !== row.imagesSet;
  if (row.keptSet === undefined) return { can: true, slots: error ? row.slots : slots, error, room: base, changed: slotsChanged };
  const startKept = keptStart ?? 'auto', currentKept = row.keptSet ?? startKept;
  const rawKept = edit.kept === undefined ? currentKept : edit.kept === null ? startKept : edit.kept;
  let keptMode, keptVal, keptError = '', keptSent;
  if (rawKept === 'auto' || rawKept === 'off') {
    keptMode = keptVal = rawKept;
    keptSent = edit.kept === undefined ? row.keptSet : edit.kept === null || rawKept === startKept ? null : rawKept;
  } else {
    keptMode = 'number';
    const n = Number(rawKept);
    keptError = String(rawKept).trim() && Number.isSafeInteger(n) && n >= 1 ? '' : 'Enter a whole number of positions, 1 or more.';
    keptVal = keptError ? (typeof currentKept === 'number' ? currentKept : 1) : n;
    keptSent = keptError || edit.kept === undefined ? row.keptSet : edit.kept === null || n === startKept ? null : n;
  }
  const pleSent = edit.ple === undefined ? (row.pleSet ?? null) : edit.ple;
  const room = { ...base, kept: keptSent, ple: pleSent };
  const tiersChanged = room.kept !== row.keptSet || room.ple !== (row.pleSet ?? null);
  return { can: true, tiers: true, slots: error ? row.slots : slots, kept: keptVal, keptMode, error, keptError, room,
    slotsChanged, tiersChanged, changed: slotsChanged || tiersChanged };
}
// What the button's restart is for: "New formats and a new context size restart the server".
export function restartWords(formats, context, room, tiers = false) {
  const what = [formats && 'new formats', context && 'a new context size', room && 'other slots or images', tiers && 'other tiers or caches'].filter(Boolean);
  const text = what.length > 1 ? `${what.slice(0, -1).join(', ')} and ${what.at(-1)}` : what[0] || '';
  return text && `${text[0].toUpperCase()}${text.slice(1)} ${what.length === 1 && context ? 'restarts' : 'restart'} the server`;
}
// Why the server's answer refuses the slots, images, kept positions or lookup table on the screen ('' when it takes them).
export function roomRefused(room, view) {
  if (!room.can || !view) return '';
  const { slots, vision, kept, ple } = view;
  const no = vision?.options.find((o) => (o.value ?? null) === room.room.images)?.refused;
  const noPle = ple?.options.find((o) => (o.value ?? null) === room.room.ple)?.refused;
  if (slots && room.slots > slots.fits) return slots.fits ? `At most ${slots.fits} slots fit with the current settings.` : 'No number of slots passes the checks with the current settings.';
  if (no) return 'Images: ' + no;
  if (kept && typeof room.kept === 'number' && room.kept > kept.fits) {
    return kept.most === 0 ? 'This model keeps no prompt positions with the current settings.'
      : kept.fits > 0 ? `At most ${kept.fits} kept prompt ${kept.fits === 1 ? 'position fits' : 'positions fit'} with the current settings.`
      : 'No kept prompt positions fit with the current settings.';
  }
  return noPle ? 'Lookup table: ' + noPle : '';
}
const imageWords = { on: ['On', 'on the card'], host: ['On', 'on the processor'], off: ['Off', ''] };
// The images as a row of choices like those of the formats.
export function imagePart(vision, value) {
  if (!vision) return null;
  const options = vision.options.map((o) => {
    const [label, detail] = o.value ? imageWords[o.value] : ['As started', vision.start === 'off' ? 'off' : 'on, ' + imageWords[vision.start][1].split(',')[0]];
    return { value: o.value || '', label, detail, state: o.refused ? 'refused' : 'ok', why: o.refused || '' };
  });
  return { key: 'images', label: 'Images', value: value || '', options };
}
const pleWords = { auto: ['Automatic', 'memory or disk'], ram: ['Host memory', ''], nvme: ['Disk', ''], hbm: ['Card memory', ''], 'ram,nvme': ['Host memory and disk', ''] };
const pleStartWords = { auto: 'automatic', ram: 'in host memory', nvme: 'on disk', hbm: 'on the card', 'ram,nvme': 'host memory and disk' };
// Qwen4's per-layer lookup table (`--ple-tier`), offered only for a model that has the table.
export function plePart(ple, value) {
  if (!ple) return null;
  const size = ple.bytes > 0 ? gib(ple.bytes) : '';
  const options = ple.options.map((o) => {
    const [label, detail] = o.value ? pleWords[o.value] || [o.value, ''] : ['As started', pleStartWords[ple.start] || ple.start || 'automatic'];
    return { value: o.value || '', label, detail: o.value === 'ram' && size ? size : detail, state: o.refused ? 'refused' : 'ok', why: o.refused || '' };
  });
  return { key: 'ple', label: 'Qwen4 lookup table', value: value || '', options };
}
// What the kept-positions row says about how many fit beside the context, slots and images.
export function keptHelp(room, kept, slots = 1) {
  if (!room?.tiers || room.keptError) return '';
  if (!kept) return 'Reading how many prompt positions fit…';
  const each = slots > 1 ? ' per slot' : '';
  const start = kept.start !== undefined && room.kept !== kept.start
    ? ` Started with ${kept.start === 'auto' ? 'automatic' : kept.start}.` : '';
  if (kept.most === 0) return 'This model keeps no prompt positions with these settings.' + start;
  const fitsWord = `${kept.fits} ${kept.fits === 1 ? 'fits' : 'fit'}${each} with the current settings`;
  if (room.keptMode === 'off') return `No prompt positions kept on the card (up to ${fitsWord}).` + start;
  if (room.keptMode === 'auto') {
    const n = kept.auto ?? Math.min(kept.fits, kept.default);
    return (n > 0
      ? `Keeps ${n}${n < kept.default ? ` of ${kept.default}` : ''} prompt ${n === 1 ? 'position' : 'positions'}${each} (up to ${fitsWord}).`
      : `0 of ${kept.default} prompt positions fit${each} with the current settings, so each request reads its whole prompt.`) + start;
  }
  return `Keeps ${room.kept} prompt ${room.kept === 1 ? 'position' : 'positions'}${each}${room.kept <= kept.fits ? ` (up to ${fitsWord})` : ''}.` + start;
}
// Read-only summary of the server-wide host memory budget (`--cache-ram`) and its current use.
export function cacheRamLine(cacheRam) {
  if (!cacheRam) return '';
  if (!(cacheRam.budget > 0)) return 'Off for this server (--cache-ram). Shared by all models; set when the server starts.';
  const held = cacheRam.entries > 0 ? ` (${cacheRam.entries} ${cacheRam.entries === 1 ? 'conversation' : 'conversations'})` : '';
  return `${gib(cacheRam.used || 0)} of ${gib(cacheRam.budget)} in use${held}. Shared by all models; set when the server starts (--cache-ram).`;
}

// The Engine & Model line for a model's context: the per-request limit, and the budget it is a share of.
export function contextLine(nCtx, budget) {
  const f = n => Number(n).toLocaleString('en-US');
  if (!budget || !(budget.slots > 1)) return `${f(nCtx)} tokens`;
  return `${f(nCtx)} tokens per slot · ${budget.slots} slots sharing ${f(budget.total)}`;
}

// What the screen asks when a saved draft was made for other formats than those selected.
export const draftClash = h => h?.fits !== false ? null :
  (h.needs && h.have ? `You have ${h.have} selected, but this DFusion draft was made for ${h.needs}.` : `This DFusion draft does not go with these settings: ${h.why}.`) +
  (h.formats ? ' Load the matching settings for this draft?' : '');
