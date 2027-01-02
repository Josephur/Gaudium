// The model screen: pick a model, its formats and features, and load it.
import { html } from './h.js';
import { useEffect, useRef, useState } from 'preact/hooks';
import { UNREACHABLE, getDFusion, readEngine } from '../lib/api.js';
import { persist } from '../lib/net.js';
import { cacheRamLine, draftClash, choose, contextFacts, contextStops, features, imagePart, keptHelp, liveViews, losesImages, nearestStop, parseContext, plePart, profiles, restartWords, roomOf, roomRefused, setupDraftChoices, setupDraftHelp, slotContext, tokens } from '../lib/setup.js';
import { pickOption, sameFormats } from '../lib/formats.js';
import { restarting } from '../lib/setupjob.js';
import { DFusionPanel } from './dfusion.js';
import { Formats, Part } from './formats.js';

const unique = values => [...new Set(values)];

const modeEnabled = info => !!info?.state && info.state.modes !== 'disabled';
function Registration({ initial, cancel, apply, pending, folders }) {
  const [form, update] = useState(initial);
  const split = slotContext(form.context, form.parallel);
  const pick = path => {
    const name = value => value.split('/').pop().replace(/\.gguf$/i, '');
    const auto = !form.id || form.id === name(form.path);
    update({ ...form, path, id:auto ? name(path) : form.id });
  };
  return html`<div class="setup-fields"><strong>Add a text model</strong>
    <label>Checkpoint on the server<select value=${folders.includes(form.path) ? form.path : ''} disabled=${!!pending}
      onChange=${e => pick(e.target.value)}>
      <option value="">Choose a folder or enter a path below</option>
      ${folders.map(path => html`<option value=${path}>${path.split('/').pop()}</option>`)}
    </select></label>
    <label>Model path<input type="text" value=${form.path} placeholder="Absolute checkpoint folder path" disabled=${!!pending}
      onInput=${e => pick(e.target.value)} /></label>
    <label>Display name<input type="text" value=${form.id} placeholder="A unique name for this model" disabled=${!!pending}
      onInput=${e => update({ ...form,id:e.target.value })} /></label>
    <details class="engine-details"><summary>Context and optional drafter</summary>
      <div class="setup-fields"><label>Context length (total of all slots)<input type="number" min="1" value=${form.context}
        onInput=${e => update({ ...form,context:e.target.value })} /></label>
      <label>Parallel slots<input type="number" min="1" step="1" value=${form.parallel}
        onInput=${e => update({ ...form,parallel:e.target.value })} /></label>
      <small aria-live="polite">${split.error || (split.slots > 1
        ? `${split.perSlot.toLocaleString('en-US')} tokens per slot${split.unused ? ` (${split.unused.toLocaleString('en-US')} unused: a slot holds whole chunks of 4,096)` : ''}`
        : `${split.perSlot.toLocaleString('en-US')} tokens for the one slot`)}</small>
      <label>Drafter folder<input type="text" list="draft-choices" value=${form.draft}
        onInput=${e => update({ ...form,draft:e.target.value })} /></label>
      <datalist id="draft-choices">${folders.map(path => html`<option value=${path} />`)}</datalist></div>
    </details>
    <small>For Direct text serving, use a supported Safetensors checkpoint folder. Direct GGUF text loading is pending.
      Each part keeps its checkpoint format unless you choose a conversion. Gaudium checks the files and settings before restarting to load the model.</small>
    <div class="setup-load"><button class="btn" disabled=${!!pending} onClick=${cancel}>Cancel</button>
      <button class="btn primary" disabled=${!!pending || !form.id.trim() || !form.path.trim() || !!split.error}
        onClick=${() => apply({ ...form, id:form.id.trim(), context:Number(form.context), parallel:split.slots })}>Add and load</button></div>
  </div>`;
}

// The slider steps up to the model's own limit. The field takes any size up to it.
// The slots that share the context, default draft tokens, images, tiers and caches. `room`: the choice (lib/setup.js), `view`: the server's answer to it.
function Room({ row, room, edit, view, checking, total, access, disabled, onChange }) {
  const slots = view?.slots, dt = view?.draftTokens, kept = view?.kept, split = slotContext(total, room.slots);
  const part = imagePart(view?.vision, room.room.images), ple = plePart(view?.ple, room.room.ple), ram = cacheRamLine(view?.cacheRam);
  const draftPick = room.drafts !== undefined ? setupDraftChoices(dt, room.room.drafts, room.draftsStart, row?.draft !== 'None') : null;
  const over = !room.error && !room.keptError && !room.draftsError && !checking && roomRefused(room, view);
  const slotsOver = !checking && !!slots && room.slots > slots.fits;
  const draftsOver = !checking && !!dt?.refused;
  const keptOver = !checking && !!kept && typeof room.kept === 'number' && room.kept > kept.fits;
  const pickKept = (mode) => {
    if (mode !== 'number') return onChange({ kept: mode });
    const def = typeof room.kept === 'number' ? room.kept : Math.max(1, Math.min(kept?.fits || kept?.default || 1, kept?.default || 8));
    onChange({ kept: String(def) });
  };
  return html`<div class="setup-room" aria-busy=${!!checking}>
    <div class="format-part"><label class="format-name" for="setup-slots">Parallel slots</label>
      <div class="setup-slots"><input id="setup-slots" type="number" min="1" max=${slots?.most} step="1" value=${edit?.slots ?? room.slots} disabled=${disabled}
        aria-invalid=${!!(room.error || slotsOver)} aria-describedby="setup-slots-help" onInput=${e => onChange({ slots:e.target.value })} />
        <small id="setup-slots-help">${room.error ? '' : split.error || (split.slots > 1 ? `Up to ${split.slots} replies at once, ${tokens(split.perSlot)} tokens for each.` : `One reply at a time, with all ${tokens(split.perSlot)} tokens.`)}
          ${slots && !slotsOver && slots.fits < slots.most ? ` Up to ${slots.fits} fit with the current settings.` : ''}${slots && slots.start !== room.slots ? ` Started with ${slots.start}.` : ''}</small></div>
      ${room.error && html`<small class="format-why" role="alert">${room.error}</small>`}
      ${slots?.reason && html`<details class="engine-details format-why"><summary>Why not more slots?</summary><small>${slots.reason}</small></details>`}</div>
    ${draftPick && html`<div class="format-part"><label class="format-name" for="setup-drafts">Default draft tokens</label>
      <div class="setup-slots"><select id="setup-drafts" value=${draftPick.off ? '' : (room.room.drafts ?? '')} disabled=${disabled || draftPick.off}
          aria-invalid=${!!(room.draftsError || draftsOver)} aria-describedby="setup-drafts-help"
          onChange=${e => onChange({ drafts:e.target.value || null })}>
          ${draftPick.plain.map(o => html`<option value=${o.value} disabled=${!!o.disabled}>${o.label}</option>`)}
          ${draftPick.exact.length ? html`<optgroup label="Exactly this many">${draftPick.exact.map(o => html`<option value=${o.value}>${o.label}</option>`)}</optgroup>` : null}
          ${draftPick.most.length ? html`<optgroup label="Engine chooses, at most">${draftPick.most.map(o => html`<option value=${o.value}>${o.label}</option>`)}</optgroup>` : null}
        </select>
        <small id="setup-drafts-help">${setupDraftHelp(room, dt, access)}</small></div>
      ${room.draftsError && html`<small class="format-why" role="alert">${room.draftsError}</small>`}</div>`}
    ${part && html`<${Part} part=${part} disabled=${disabled} onPick=${o => onChange({ images:o.value || null })} />`}
    ${room.tiers && html`<div class="format-part" role="radiogroup" aria-labelledby="format-kept">
      <span class="format-name" id="format-kept">Kept prompt positions</span>
      <div class="format-options">${[['auto', 'Automatic'], ['off', 'Off'], ['number', 'Number']].map(([mode, label]) => {
        const on = room.keptMode === mode, noNum = mode === 'number' && kept?.most === 0;
        return html`<button type="button" key=${mode} class=${'format-option ' + (noNum ? 'refused' : 'ok')} role="radio" aria-checked=${on} aria-disabled=${disabled || noNum}
          onClick=${() => { if (!disabled && !noNum && !on) pickKept(mode); }}><b>${label}</b>${noNum && html`<small class="format-grey">Not with these settings</small>`}</button>`;
      })}</div>
      ${room.keptMode === 'number' ? html`<div class="setup-slots"><input id="setup-kept" type="number" min="1" max=${kept?.most || 16} step="1"
          value=${edit?.kept !== undefined && edit.kept !== 'auto' && edit.kept !== 'off' && edit.kept !== null ? edit.kept : room.kept} disabled=${disabled}
          aria-label="Number of kept prompt positions" aria-invalid=${!!(room.keptError || keptOver)} aria-describedby="setup-kept-help"
          onInput=${e => onChange({ kept:e.target.value })} />
        <small id="setup-kept-help">${keptHelp(room, kept, room.slots)}</small></div>`
        : html`<small id="setup-kept-help" class="format-why">${keptHelp(room, kept, room.slots)}</small>`}
      ${room.keptError && html`<small class="format-why" role="alert">${room.keptError}</small>`}</div>`}
    ${ple && html`<${Part} part=${ple} disabled=${disabled} onPick=${o => onChange({ ple:o.value || null })} />`}
    ${ram && html`<div class="format-part"><span class="format-name">Host memory cache</span><small class="format-why">${ram}</small></div>`}
    ${over && html`<small class="format-why" role="alert">${over}</small>`}
  </div>`;
}

function ContextSize({ row, slots, limits, error, managed, access, text, disabled, onChange }) {
  const current = row.context;
  const facts = contextFacts(row);
  const typed = parseContext(text ?? current, limits, current);
  // (until the server's check of the sizes is in, the scale runs to the model's maximum all the same)
  const stops = contextStops(limits || facts, current);
  const at = nearestStop(stops, typed.value || current);
  const top = limits?.model;
  const off = disabled || !top || (stops.length < 2 && top === current);
  return html`<div class="setup-context">
    <label for="setup-context">Context size${slots > 1 ? ` (total of ${slots} slots)` : ''}</label>
    <div class="setup-context-row">
      <input type="range" min="0" max=${Math.max(stops.length - 1, 1)} step="1" value=${stops.length < 2 ? 1 : at} disabled=${off || stops.length < 2}
        aria-label="Context size" aria-valuetext=${tokens(stops[at] || current) + ' tokens'}
        onInput=${e => onChange(String(stops[Number(e.target.value)]))} />
      <input id="setup-context" type="text" inputmode="text" autocomplete="off" value=${text ?? tokens(current)} disabled=${off}
        aria-invalid=${!!typed.error} aria-describedby="setup-context-help" onInput=${e => onChange(e.target.value)} />
      <span>tokens</span>
    </div>
    <small class="setup-context-facts"><b>${facts.set}</b> ${facts.model}${facts.less && ' ' + facts.less}</small>
    <small id="setup-context-help">${error ? 'Context sizes could not be read: ' + error :
      !limits ? !managed ? 'It cannot be changed here: this server was started without model management.' :
        !access ? 'It cannot be changed over this address: a change restarts the server, so it is allowed only over HTTPS on the local network.' : 'Reading what this model supports…' :
      html`${limits.fits < top ? limits.fits ? `Up to ${tokens(limits.fits)} ${limits.planned ? 'fit on this card' : 'pass the checks'} with the current settings.` : ' No size passes the checks with the current settings.' : ''}${!limits.planned && ' A card memory estimate is unavailable for this entry.'}
        ${current !== typed.value && ` Now ${tokens(current)}.`}${typed.rounded && ` Rounds up to ${tokens(typed.value)}.`}`}</small>
    ${limits?.reason && html`<details class="engine-details"><summary>Why not more?</summary><small>${limits.reason}</small></details>`}
    ${text != null && typed.over && html`<small role="alert">${tokens(typed.value)} is more than fits now. If it does not load, the model keeps ${tokens(current)}.</small>`}
    ${losesImages(limits, typed.value) && html`<small role="alert">${limits.images ? `With more than ${tokens(limits.images)} tokens` : 'With these settings'} the model takes no images: they do not fit beside the rest.</small>
      ${limits.images_reason && html`<details class="engine-details"><summary>Why no images?</summary><small>${limits.images_reason}</small></details>`}`}
    ${text != null && typed.error && html`<small role="alert">${typed.error}</small>`}
  </div>`;
}

const displayDraft = value => value.replace(/\.dfusion(-head)?$/, '');
const draftLabel = h => displayDraft(h.name) + ' · ' +
  (h.active ? 'Trained' : h.steps ? h.steps + ' examples, no promoted draft' : 'Untrained');

export function ModelSetup({ engine, guard, jobs, job, info: loading, online, now }) {
  // a job that failed or still waits brings its choices back, also after the screen was closed
  const kept = job && job.ended !== 'ok' && !job.plan.register ? job.plan : null;
  const [catalog, setCatalog] = useState(null);
  const [error, setError] = useState('');
  const [id, select] = useState(kept?.target || '');
  const [remembered, remember] = useState({});
  const [tab, show] = useState(0);
  const [masks, setMasks] = useState(kept?.edits.masks || {});
  const [liveMasks, setLiveMasks] = useState(kept?.edits.liveMasks || {});
  const [edit, setEdit] = useState(null);
  const pending = job && !job.ended ? job.step || 'Starting…' : '';
  const waiting = pending ? job.waiting : '';
  const [lost, setLost] = useState(false);
  const alive = useRef(true);
  useEffect(() => () => { alive.current = false; }, []);
  // every read of this screen waits for a server that is away and then goes on by itself
  const read = attempt => persist(attempt, { stopped:() => !alive.current, waiting:why => { if (alive.current) setLost(!!why); } });
  const [adding, add] = useState(null);
  const [folders, setFolders] = useState(null);
  const access = !!folders;
  const [info, setInfo] = useState(null);
  const [list, setList] = useState(null);
  const [plan, stage] = useState(kept?.edits.plan || {});
  const [sizes, setSizes] = useState(kept?.edits.sizes || {});
  const [rooms, setRooms] = useState(kept?.edits.rooms || {});
  const [bounds, setBounds] = useState({});
  // the formats chosen here, by model; the server's answers to them; the last answer, shown while the next one is on its way
  const [formats, setFormats] = useState(kept?.edits.formats || {});
  const [views, setViews] = useState({});
  const [lastView, setLastView] = useState(null);
  const [formatNote, setFormatNote] = useState('');
  const [revision, refresh] = useState(0);
  const reload = () => refresh(n => n+1);
  useEffect(() => {
    let alive = true;
    read(() => readEngine('setup')).then(r => { if (alive) setCatalog(r); })
      .catch(e => { if (alive) setError(e.message); });
    return () => { alive = false; };
  }, [engine.resident, engine.state === 'ready', online, revision, job?.ended]);
  // the job of the button is done: its choices are what runs now
  useEffect(() => {
    if (job?.ended !== 'ok') return;
    add(null); stage({}); setMasks({}); setLiveMasks({}); setSizes({}); setRooms({}); setFormats({}); setFormatNote(''); select(chosen => chosen === job.plan.target ? '' : chosen); reload(); jobs.clear();
  }, [job?.ended]);
  useEffect(() => {
    if (!catalog?.management) return;
    let alive = true;
    // (403: a change is not allowed from this address; the controls say so themselves)
    read(() => readEngine('management')).then(r => { if (alive) setFolders(r.folders); }).catch(e => { if (alive) { setFolders(null); if (e.status !== 403) setError(e.message); } });
    return () => { alive = false; };
  }, [catalog?.management, revision]);
  const rows = profiles(engine.models, catalog?.profiles || [], engine.mock);
  const row = rows.find(r => r.id === (id || (pending && job.plan.target) || engine.resident)) || rows.find(r => r.id === engine.resident) || rows[0];
  const family = rows.filter(r => r.name === row.name);
  const disabled = (masks[row.id] ?? row.disabled ?? 0) & row.taps;
  const offered = features(row, disabled, catalog?.spareNic);
  const hasViews = row.views !== undefined;
  const viewsOn = hasViews ? ((liveMasks[row.id] ?? row.viewsOn ?? 0) & row.views) : undefined;
  const liveOffered = liveViews(row, viewsOn);
  const viewsDirty = hasViews && viewsOn !== ((row.viewsOn || 0) & row.views);
  const count = offered.filter(f => f.on).length + liveOffered.filter(v => v.on).length;
  const moving = !!loading?.active || !!engine.switching_to || ['loading', 'queued', 'stopping'].includes(engine.state);
  const same = moving && loading?.model === row.id;   // the selected model is the one that loads
  const busy = pending || moving;
  const supported = catalog?.storage && !row.embedding && (row.direct || row.fusion || ['DFlash2','DSpine'].includes(row.draft));
  useEffect(() => {
    let alive = true;
    if (pending) return;
    setInfo(null);
    if (row.fusion) read(getDFusion).then(r => { if (alive && r.model === row.id) setInfo(r); }).catch(() => {});
    return () => { alive = false; };
  }, [row.id, row.fusion, supported, access, revision, !!pending]);
  // The choice of formats: what the model runs in, until another one is picked.
  const wanted = formats[row.id];
  const changeFormats = !!wanted && !!row.formats && !sameFormats(wanted, row.formats);
  // The saved drafts, held against these formats. (The last list stays while the next one is on its way.)
  const headsKey = [row.id, changeFormats ? JSON.stringify(wanted) : ''].join(' ');
  useEffect(() => {
    let alive = true;
    if (pending) return;
    setList(old => old?.id === row.id ? { ...old, checking:true } : null);
    const keep = value => { if (alive) setList({ ...value, id:row.id }); };
    if (supported && access) read(() => readEngine('heads', { id:row.id, ...(changeFormats && { formats:wanted }) })).then(keep).catch(e => keep({ error:e.message }));
    return () => { alive = false; };
  }, [headsKey, supported, access, revision, !!pending]);
  // One read per model, choice and server start: the limits follow what would be loaded.
  const room = roomOf(row, rooms[row.id], lastView?.id === row.id ? lastView.slots?.start : undefined, lastView?.id === row.id ? lastView.kept?.start : row.keptStart, lastView?.id === row.id ? lastView.draftTokens?.start : row.draftsStart);
  const badRoom = !!(room.error || room.keptError || room.draftsError);
  const changeRoom = room.changed && !badRoom;
  const limitKey = [catalog?.instance, row.id, changeFormats ? JSON.stringify(wanted) : '', changeRoom ? JSON.stringify(room.room) : ''].join(' ');
  const wantLimits = access && !!row.context && !busy;
  useEffect(() => {
    if (!wantLimits || bounds[limitKey]?.stops) return;
    let alive = true;
    const keep = value => { if (alive) setBounds(all => ({ ...all, [limitKey]:value })); };
    read(() => readEngine('context_limits', { id:row.id, ...(changeFormats && { formats:wanted }), ...(changeRoom && room.room) })).then(keep).catch(e => keep({ error:e.message }));
    return () => { alive = false; };
  }, [limitKey, wantLimits]);
  const limits = bounds[limitKey]?.stops ? bounds[limitKey] : null;
  const size = sizes[row.id];
  // (fewer slots can reach less in total: the context then goes down to what they reach)
  const reach = size == null && changeRoom && limits?.model < row.context ? limits.model : 0;
  const context = parseContext(size ?? (reach || row.context), limits, row.context);
  const badContext = size != null && !!context.error;
  const changeContext = (size != null || reach > 0) && !context.error && context.value !== row.context;
  // The rows of formats: read again for every choice and every valid context.
  const byFormats = access && !!row.formats;
  const viewKey = [limitKey, changeContext ? context.value : ''].join(' ');
  useEffect(() => {
    // (an answer is kept; an error, as while another load runs, is asked again)
    if (!byFormats || busy || views[viewKey]?.parts) return;
    let alive = true;
    const keep = value => { if (alive) { setViews(all => ({ ...all, [viewKey]:value })); if (value.parts) setLastView(value); } };
    // (a moving slider asks once, when it rests)
    const timer = setTimeout(() => read(() => readEngine('load_options', { id:row.id, ...(changeFormats && { formats:wanted }), ...(changeContext && { context:context.value }), ...(changeRoom && room.room) }))
      .then(keep).catch(e => keep({ error:e.message })), changeContext || changeRoom ? 400 : 0);
    return () => { alive = false; clearTimeout(timer); };
  }, [viewKey, byFormats, !!busy]);
  const answer = views[viewKey];
  const view = answer?.parts ? answer : lastView?.id === row.id ? lastView : null;
  const pickFormat = option => {
    const next = pickOption(option);
    if (!next) return;
    setError(''); jobs.clear(); setFormatNote(next.note);
    setFormats({ ...formats, [next.id]:next.formats });
    if (next.id !== row.id) {
      if (size != null) setSizes({ ...sizes, [next.id]:size });
      if (rooms[row.id]) setRooms({ ...rooms, [next.id]:rooms[row.id] });
      if (view) setLastView({ ...view, id:next.id });
      select(next.id);
    }
  };
  const current = list?.heads?.find(h => h.current);
  const draft = plan[row.id] || {};
  const update = change => stage({ ...plan, [row.id]: { ...draft, ...change } });
  const head = draft.head ?? current?.name ?? '';
  const create = head === '+';
  const enabled = draft.enabled ?? !!(row.fusion && info?.model === row.id && modeEnabled(info));
  const changeHead = enabled && !!head && head !== current?.name;
  const selected = list?.heads?.find(h => h.name === head);
  const mode = !enabled ? 'disabled' : draft.mode ?? (changeHead || !modeEnabled(info) ? 'paused' : info.state.modes);
  // The draft and the formats do not go together: nothing loads until one of the two gives way.
  const clash = enabled && !create ? draftClash(selected) : null;
  const matchFormats = () => {
    const to = selected.entry || row.id;
    setFormats({ ...formats, [to]:selected.formats });
    stage({ ...plan, [to]: { ...draft, enabled:true, head, mode } });
    setFormatNote(''); setError(''); jobs.clear();
    if (to !== row.id) { if (size != null) setSizes({ ...sizes, [to]:size }); if (rooms[row.id]) setRooms({ ...rooms, [to]:rooms[row.id] }); select(to); }
  };
  const changeMode = changeHead || !!(row.fusion && info?.model === row.id && mode !== info.state.modes);
  const learn = !['paused','disabled'].includes(mode);
  const label = row.name;
  const needHead = enabled && !head && !row.fusion;
  const toggle = checked => update({ enabled:checked, mode:checked ? 'paused' : 'disabled',
    head: checked ? (head || (list?.heads?.find(h => h.fits !== false) || list?.heads?.[0])?.name || '') : current?.name || '' });
  const dirty = !!adding || !!edit || !!(id && row.id !== engine.resident) || disabled !== (row.disabled || 0) || viewsDirty || changeHead || !!changeMode || needHead || changeContext || badContext || changeFormats || changeRoom || badRoom;
  // The screen can always be closed. What the button started goes on without it, so there is nothing to discard then.
  guard.current = { dirty: dirty && !pending };
  // The selected settings are what the engine runs with: there is nothing to load.
  const running = !!row.resident && engine.state === 'ready' && !busy && !dirty;
  const down = !online || lost, back = restarting(job);
  const ago = s => s < 90 ? s + ' s' : Math.round(s / 60) + ' min';
  const status = html`<div class="setup-status" role="status">
    ${down && !back && !(waiting && job.stops) ? html`<p class="setup-down">${UNREACHABLE} Your choices are kept, and this page tries again by itself.</p>` : null}
    ${loading?.active ? html`<p><strong>Loading ${loading.model}</strong> since ${loading.clock} (${ago(loading.seconds)}), started ${loading.by}. You can close this screen; the load goes on.</p>` :
      loading && !loading.mine && !loading.error && loading.model === engine.resident && engine.state === 'ready' && loading.seconds < 900 ? html`<p>${loading.model} was loaded at ${loading.clock}, started ${loading.by}.</p>` : null}
    ${loading?.error && !loading.active && !(job?.error || '').includes(loading.error) ? html`<p class="setup-down">${loading.model} did not load (started ${loading.by}): ${loading.error}</p>` : null}</div>`;
  if (!catalog) return html`<div class="setup">${status}<div class="notice">${error || (lost ? '' : 'Reading model settings…')}</div></div>`;
  const begin = (path='', draft='') => {
    setError(''); setEdit(null);
    add({ id:path.split('/').pop().replace(/\.gguf$/i,''), path, draft, context:'4096', parallel:'1' });
  };
  // The button: the only thing in this screen that loads a model or changes the server.
  const load = (registration = null) => {
    const name = create ? (draft.name || '').trim().replace(/(\.dfusion)?$/, '.dfusion') : head;
    setError('');
    jobs.start(registration
      ? { target:registration.id, label:registration.id, disabled:0, instance:catalog.instance, register:registration, edits:{} }
      : { target:row.id, label, disabled, ...(hasViews && { views:viewsOn }), instance:catalog.instance,
        head:changeHead ? name : '', create:changeHead && create, context:changeContext || changeRoom ? context.value : 0,
        room:changeRoom ? room.room : null,
        formats:changeFormats ? wanted : null,
        earlier:!(changeHead || changeContext || changeRoom || changeFormats) ? null : { context:row.context, formats:row.formats || null, head:current?.name || '', disabled:row.disabled || 0, ...(hasViews && { views:(row.viewsOn || 0) & row.views }),
          room:room.can ? { slots:row.slotsSet, images:row.imagesSet, ...(row.keptSet !== undefined && { kept:row.keptSet, ple:row.pleSet ?? null }), ...(row.draftsSet !== undefined && { drafts:row.draftsSet ?? null }) } : null },
        mode:changeMode ? mode : '', edits:{ masks, liveMasks, sizes, rooms, plan, formats } });
  };
  const notices = html`${(error || job?.error) && html`<small role="alert">${error || job.error}</small>`}${pending && !waiting && html`<strong role="status">${pending}</strong>`}
    ${waiting && html`<div class="setup-wait"><strong role="status">${back && !job.stops ? `The server restarts with your settings, which takes about half a minute. ${job.plan.label} then loads by itself, also when you leave this page.` : waiting === 'server' ? `${job.stops || 'Waiting for the server.'} ${job.plan.label} loads as soon as ${job.stops ? 'the next one is up' : 'it is back'}.` :
      `The engine is busy with ${moving ? 'another load' : 'a reply'}. ${job.plan.label} loads as soon as it is free.`}</strong>${job.since && html`<small>${job.since}</small>`}
      <button class="btn" onClick=${jobs.stop}>Stop waiting</button></div>`}`;
  if (adding) return html`<section class="setup">${notices}<${Registration} initial=${adding} folders=${folders || []}
    pending=${pending} cancel=${() => { add(null); setError(''); jobs.clear(); }} apply=${load} /></section>`;
  const pick = (key, value) => {
    const prior = key === 'name' && rows.find(r => r.id === remembered[value] && r.name === value);
    const next = prior || choose(rows, row, key, value);
    if (next) {
      setError(''); jobs.clear();
      remember({ ...remembered, [row.name]: row.id, [next.name]: next.id });
      select(next.id); setFormatNote('');
    }
  };
  const field = (label, key, group = family) => {
    const available = unique(group.map(r => r[key]).filter(Boolean));
    return html`<label>${label}<select value=${row[key] || ''} disabled=${!!pending || !!edit || available.length < 2}
      title=${row[key] || 'Unavailable'} onChange=${e => pick(key, e.target.value)}>
      ${!row[key] && html`<option value="">Unavailable</option>`}
      ${available.map(v => html`<option key=${v} value=${v}>${v}</option>`)}
    </select></label>`;
  };
  const pathField = (label, key) => {
    const paths = unique(family.map(r => r[key]).filter(Boolean));
    const editing = edit?.key === key;
    const change = value => {
      if (paths.includes(value)) { pick(key, value); setEdit(null); }
      else setEdit({ key, value });
    };
    return html`<div><label for=${key}>${label}</label>
      <div class="setup-path">
        ${editing ? html`<input id=${key} list=${key + '-list'} value=${edit.value} autofocus
          onInput=${e => setEdit({ key, value:e.target.value })}
          onKeyDown=${e => { if (e.key === 'Enter') change(edit.value.trim()); }} />
          <datalist id=${key + '-list'}>${paths.map(v => html`<option value=${v} />`)}</datalist>
          <button class="btn" disabled=${!paths.includes(edit.value.trim())} onClick=${() => change(edit.value.trim())}>Set</button>
          <button class="btn" onClick=${() => setEdit(null)}>Cancel</button>` : html`
          <select id=${key} value=${row[key] || ''} disabled=${!!edit || !!pending || !paths.length} title=${row[key] || 'Unavailable'}
            onChange=${e => change(e.target.value)}>
            ${!row[key] && html`<option value="" disabled>None selected</option>`}
            ${paths.map(v => html`<option value=${v}>${v}</option>`)}
          </select>
          <button class="btn" disabled=${!paths.length || !!edit || !!pending} onClick=${() => setEdit({ key, value:row[key] || '' })}>Edit</button>`}
      </div>
      ${editing && !paths.includes(edit.value.trim()) && html`<small role="alert">Unknown path. <button class="btn" disabled=${!access} onClick=${() => key==='path' ? begin(edit.value.trim()) : begin(row.path,edit.value.trim())}>Add as a new model</button></small>`}
    </div>`;
  };
  return html`<section class="setup" aria-label="Model setup">
    ${status}
    <div class="setup-top"><span><span class=${'dot ' + (back ? 'warn' : down ? 'bad' : engine.state==='ready' ? 'ok' : 'warn')}></span>
      ${down ? 'Last seen running' : loading?.active && loading.model !== engine.resident ? 'Loaded before' : engine.state==='ready' ? 'Running' : engine.state==='parked' ? 'Parked' : engine.state==='loading' ? 'Loading' : engine.state}   <strong>${engine.resident}</strong></span>
      <button class="setup-add" disabled=${!access || !!busy} onClick=${() => begin()}>+ Add model</button></div>
    <div class="setup-grid">
      ${field('Model', 'name', rows)}
      ${field('Backend', 'backend')}
      ${!byFormats && field('Quantization', 'quant')}
      ${!byFormats && field('Drafter', 'draft')}
    </div>
    ${row.formatsLost && html`<p class="setup-down" role="alert">The formats chosen earlier were not loaded: ${row.formatsLost} The model has the formats the server was started with.</p>`}
    ${byFormats ? html`<${Formats} view=${view} checking=${view && !answer} note=${formatNote} error=${answer?.error} disabled=${!!pending || !!edit} onPick=${pickFormat} />` :
      html`<small>${row.formatsLabel ? `Loads ${row.formatsLabel}. ` : ''}${!row.direct ? 'This entry’s formats are set when the server starts.' :
        !catalog.management ? 'The formats cannot be changed here: this server was started without model management.' :
        !access ? 'The formats cannot be changed over this address: a change restarts the server, so it is allowed only over HTTPS on the local network.' : ''}</small>`}
    ${row.refused && !changeContext && !changeRoom ? html`<p class="setup-down" role="alert">This model cannot run with these settings: ${row.refused}</p>` : null}
    ${!!row.context && html`<${ContextSize} row=${row} slots=${room.slots} limits=${limits} error=${bounds[limitKey]?.error} managed=${catalog.management} access=${access} text=${size ?? (reach ? tokens(reach) : undefined)}
      disabled=${!access || !!pending || !!edit} onChange=${value => setSizes({ ...sizes, [row.id]:value })} />`}
    ${room.can && !!row.context && !row.embedding && html`<${Room} row=${row} room=${room} edit=${rooms[row.id]} view=${view} checking=${view && !answer} total=${context.value || row.context}
      access=${access} disabled=${!access || !!pending || !!edit} onChange=${change => { jobs.clear(); setRooms({ ...rooms, [row.id]:{ ...rooms[row.id], ...change } }); }} />`}
    <nav aria-label="Model options">${['Files', 'Features · ' + count, 'DFusion'].map((title, i) =>
      html`<button disabled=${!!edit || !!pending} aria-pressed=${tab === i} onClick=${() => { show(i); }}>${title}</button>`)}</nav>
    ${tab === 0 && html`<div class="setup-fields">
      ${pathField('Model path', 'path')}
      ${!byFormats && pathField('Drafter path', 'draftPath')}
      ${(room.drafts === undefined || !row.context || row.embedding) && html`<small>Draft width: ${row.draft === 'None' ? 'off, there is no drafter' : row.greedy?.includes('-a') ? 'adaptive' : 'the server default'}.</small>`}
    </div>`}
    ${tab === 1 && html`<div class="setup-fields"><div class="setup-fields" data-setup-taps="1">${offered.map(f => html`
      <label class="setup-check"><input type="checkbox" disabled=${!f.available || !!pending} checked=${f.on}
        onChange=${() => setMasks({ ...masks, [row.id]: disabled ^ f.bit })} />${f.label}
        ${f.spareNic && html`<span class="badge">Needs a spare NIC engine</span>`}
        ${!f.available && html`<small>${f.why}</small>`}</label>`)}</div>
      ${offered.some(f => f.spareNic) && html`<small>Marked features run on a network (NIC) engine that nothing else is using. A server that links several cards may have none to spare.</small>`}
      ${liveOffered.length > 0 && html`<div class="setup-fields" data-setup-views="1"><strong>Live views</strong>${liveOffered.map(v => html`
        <label class="setup-check"><input type="checkbox" disabled=${!v.available || !!pending} checked=${v.on}
          onChange=${() => setLiveMasks({ ...liveMasks, [row.id]: viewsOn ^ v.bit })} />${v.label}
          ${v.changed && html`<span class="badge">Changed</span>`}
          <small>${v.available ? v.help : v.why}</small></label>`)}</div>`}
      <small>${liveOffered.length > 0 ? 'Changing NIC features reloads the model; live views apply without reloading the card.' : 'Changing features reloads the model.'}</small></div>`}
    ${tab === 2 && html`<div class="setup-fields">
      <label class="setup-fusion">Use DFusion<input type="checkbox" class="setup-switch" role="switch"
        disabled=${!access || !supported || !list?.heads || !!pending || (row.fusion && !info)}
        checked=${enabled} onChange=${e => toggle(e.target.checked)} /></label>
      ${row.fusionOff && !enabled && html`<small role="alert">DFusion is off: ${row.fusionOff}.</small>`}
      ${list?.error && html`<small role="alert">${list.error}</small>`}
      <div class="setup-pick">
        <label>Saved drafts for ${label}<select value=${head} disabled=${!enabled || !list?.heads?.length || !!pending}
          onChange=${e => update({head:e.target.value,mode:'paused'})}>
          ${!head && html`<option value="" disabled>${list?.heads?.length ? 'Choose a saved draft' : 'No saved drafts'}</option>`}
          ${list?.heads?.map(h => html`<option value=${h.name}>${draftLabel(h)}${h.current ? ' · Current' : ''}${h.fits === false && h.needs ? ' · for ' + h.needs : ''}</option>`)}
          ${create && html`<option value="+">New draft</option>`}
        </select></label>
        <button class="btn" disabled=${!list?.heads || !!busy} onClick=${() => update({enabled:true,head:'+',mode:'passive'})}>+ Create new</button>
      </div>
      ${create && html`<label>New draft name<input type="text" value=${draft.name || ''} placeholder="e.g. coding-v2"
        onInput=${e => update({name:e.target.value})} /></label>`}
      <div><label class="setup-check"><input type="checkbox" disabled=${!enabled || !head || !!selected?.readonly || !!pending}
        checked=${learn} onChange=${e => update({mode:e.target.checked ? 'passive' : 'paused'})} />Learn from new replies</label>
        <small class="setup-help">${!supported ? 'DFusion is unavailable for this profile.' :
          !enabled ? 'Only the base drafter will run.' : needHead ? 'Choose a saved draft or create a new one.' :
          mode==='passive' ? 'Learn from verified replies. The base drafter runs until a draft passes validation.' :
          learn ? 'Active learning modes · ' + mode :
          selected?.active ? 'Use the saved draft as it is. Your chats won’t change it.' :
          'No trained draft yet. The base drafter will run until a draft passes validation.'}</small>
      </div>
      ${row.fusion && !changeHead && !changeMode && html`<details class="engine-details"><summary>Live statistics and advanced controls · changes apply immediately</summary>
        <${DFusionPanel} key=${revision} restarting=${back} resident=${engine.resident} onUpdate=${setInfo} /></details>`}
    </div>`}
    ${(changeContext || changeFormats || changeRoom) && html`<small>${restartWords(changeFormats, changeContext, changeRoom && (room.slotsChanged ?? true), changeRoom && !!room.tiersChanged, changeRoom && !!room.draftsChanged)}, then the model loads. It waits until nobody is getting a reply; other chats wait while it loads.</small>`}
    ${changeContext && !changeFormats && row.formatsLost && html`<small>The formats chosen earlier are dropped with this change. To keep them, choose them again.</small>`}
    ${changeHead && html`<small>Switching drafts saves the previous one and restarts the server. Only one DFusion draft can be active at a time.</small>`}
    ${clash && html`<div class="setup-clash" role="alert"><p>${clash}</p>
      ${selected.formats && html`<button class="btn primary" disabled=${!!pending || list?.checking} onClick=${matchFormats}>Load matching settings</button>`}
      <button class="btn" disabled=${!!pending} onClick=${() => toggle(false)}>Keep my settings, DFusion off</button></div>`}
    <div class="setup-load">${(error || job?.error || pending || waiting) && html`<div class="setup-say">${notices}</div>`}<div aria-live="polite" title=${row.id}><strong>${running ? label + ' is running with these settings' : row.resident ? label : 'Switch to ' + label}</strong>
      <small>${enabled ? (create ? draft.name || 'New draft' : displayDraft(head) || 'DFusion') + ' · Learning ' + (learn ? 'on' : 'off') :
        (byFormats && answer?.label || row.formatsLabel || row.quant + ', ' + (row.draft === 'None' ? 'no drafter' : row.draft)) + ' · ' + (row.context ? tokens(changeContext ? context.value : row.context) + ' tokens · ' + (room.slots > 1 ? room.slots + ' slots · ' : '') : '') + 'DFusion off'}</small></div>
      <button class="btn primary" disabled=${!!edit || !!pending || running || same || !engine.available || needHead || badContext || !!clash || (enabled && !!list?.checking) || ((changeFormats || changeRoom) && (!answer || !!answer.error || !!answer.plan?.refused || !!roomRefused(room, answer))) || badRoom || (changeRoom && !limits) || (changeHead && !list?.heads) || (create && !draft.name?.trim())}
        onClick=${() => load()}>${pending ? waiting ? 'Waiting…' : 'Loading…' : running ? 'Running now' : changeHead || changeContext || changeFormats || changeRoom ? 'Restart and load' : row.resident ? 'Apply changes' : same ? 'Loading…' : 'Load ' + label + (moving ? ' next' : ' →')}</button></div>
  </section>`;
}
