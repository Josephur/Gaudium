import { html } from './h.js';
import { useEffect, useRef, useState } from 'preact/hooks';
import { UNREACHABLE, getDFusion, readEngine } from '../lib/api.js';
import { persist } from '../lib/net.js';
import { choose, contextFacts, contextStops, features, losesImages, nearestStop, parseContext, profiles, slotContext, tokens } from '../lib/setup.js';
import { DFusionPanel } from './dfusion.js';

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
  return html`<div class="setup-fields"><strong>Add a model</strong>
    <label>Model folder on the server<select value=${folders.includes(form.path) ? form.path : ''} disabled=${!!pending}
      onChange=${e => pick(e.target.value)}>
      <option value="">Choose a folder or enter a path below</option>
      ${folders.map(path => html`<option value=${path}>${path.split('/').pop()}</option>`)}
    </select></label>
    <label>Model path<input type="text" value=${form.path} placeholder="Folder or GGUF file" disabled=${!!pending}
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
    <small>Gaudium checks the files, saves the model and restarts the server to load it. New models use Wave and automatic precision; the slots share the context.</small>
    <div class="setup-load"><button class="btn" disabled=${!!pending} onClick=${cancel}>Cancel</button>
      <button class="btn primary" disabled=${!!pending || !form.id.trim() || !form.path.trim() || !!split.error}
        onClick=${() => apply({ ...form, id:form.id.trim(), context:Number(form.context), parallel:split.slots })}>Add and load</button></div>
  </div>`;
}

// The slider steps up to the model's own limit. The field takes any size up to it.
function ContextSize({ row, limits, error, managed, access, text, disabled, onChange }) {
  const current = row.context;
  const facts = contextFacts(row);
  const typed = parseContext(text ?? current, limits, current);
  // (until the server's check of the sizes is in, the scale runs to the model's maximum all the same)
  const stops = contextStops(limits || facts, current);
  const at = nearestStop(stops, typed.value || current);
  const top = limits?.model;
  const off = disabled || !top || (stops.length < 2 && top === current);
  return html`<div class="setup-context">
    <label for="setup-context">Context size${row.slots > 1 ? ` (total of ${row.slots} slots)` : ''}</label>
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
      html`${limits.fits < top ? limits.fits ? `Up to ${tokens(limits.fits)} ${limits.planned ? 'fit on this card' : 'pass the checks'} with the current settings.` : ' No size fits with the current settings.' : ''}${!limits.planned && ' Memory is checked while the model loads.'}
        ${current !== typed.value && ` Now ${tokens(current)}.`}${typed.rounded && ` Rounds up to ${tokens(typed.value)}.`}`}</small>
    ${limits?.reason && html`<details class="engine-details"><summary>Why not more?</summary><small>${limits.reason}</small></details>`}
    ${text != null && typed.over && html`<small role="alert">${tokens(typed.value)} is more than fits now. If it does not load, the model keeps ${tokens(current)}.</small>`}
    ${losesImages(limits, typed.value) && html`<small role="alert">${limits.images ? `With more than ${tokens(limits.images)} tokens` : 'With these settings'} the model takes no images: they do not fit beside the rest.</small>
      ${limits.images_reason && html`<details class="engine-details"><summary>Why no images?</summary><small>${limits.images_reason}</small></details>`}`}
    ${text != null && typed.error && html`<small role="alert">${typed.error}</small>`}
  </div>`;
}

const shortName = row => row.name.startsWith('Muse-Glimmer') ? 'Glimmer' : row.name.split('-')[0];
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
  const [bounds, setBounds] = useState({});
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
    add(null); stage({}); setMasks({}); setSizes({}); select(chosen => chosen === job.plan.target ? '' : chosen); reload(); jobs.clear();
  }, [job?.ended]);
  useEffect(() => {
    if (!catalog?.management) return;
    let alive = true;
    // (403: a change is not allowed from this address; the controls say so themselves)
    read(() => readEngine('management')).then(r => { if (alive) setFolders(r.folders); }).catch(e => { if (alive) { setFolders(null); if (e.status !== 403) setError(e.message); } });
    return () => { alive = false; };
  }, [catalog?.management, revision]);
  const rows = profiles(engine.models, catalog?.profiles || []);
  const row = rows.find(r => r.id === (id || (pending && job.plan.target) || engine.resident)) || rows.find(r => r.id === engine.resident) || rows[0];
  const family = rows.filter(r => r.name === row.name);
  const disabled = (masks[row.id] ?? row.disabled ?? 0) & row.taps;
  const offered = features(row, disabled, catalog?.spareNic);
  const count = offered.filter(f => f.on).length;
  const moving = !!loading?.active || !!engine.switching_to || ['loading', 'queued', 'stopping'].includes(engine.state);
  const same = moving && loading?.model === row.id;   // the selected model is the one that loads
  const busy = pending || moving;
  const supported = catalog?.storage && !row.embedding && (row.direct || row.fusion || ['DFlash2','DSpine'].includes(row.draft));
  useEffect(() => {
    let alive = true;
    if (pending) return;
    setInfo(null); setList(null);
    if (row.fusion) read(getDFusion).then(r => { if (alive && r.model === row.id) setInfo(r); }).catch(() => {});
    if (supported && access) read(() => readEngine('heads', { id:row.id }))
      .then(r => { if (alive) setList(r); }).catch(e => { if (alive) setList({error:e.message}); });
    return () => { alive = false; };
  }, [row.id, row.fusion, supported, access, revision, !!pending]);
  // One read per model and server start: the limits follow the options the server runs with.
  const limitKey = catalog?.instance + ' ' + row.id;
  const wantLimits = access && !!row.context && !busy;
  useEffect(() => {
    if (!wantLimits || bounds[limitKey]?.stops) return;
    let alive = true;
    const keep = value => { if (alive) setBounds(all => ({ ...all, [limitKey]:value })); };
    read(() => readEngine('context_limits', { id:row.id })).then(keep).catch(e => keep({ error:e.message }));
    return () => { alive = false; };
  }, [limitKey, wantLimits]);
  const limits = bounds[limitKey]?.stops ? bounds[limitKey] : null;
  const size = sizes[row.id];
  const context = parseContext(size ?? row.context, limits, row.context);
  const badContext = size != null && !!context.error;
  const changeContext = size != null && !context.error && context.value !== row.context;
  const current = list?.heads?.find(h => h.current);
  const draft = plan[row.id] || {};
  const update = change => stage({ ...plan, [row.id]: { ...draft, ...change } });
  const head = draft.head ?? current?.name ?? '';
  const create = head === '+';
  const enabled = draft.enabled ?? !!(row.fusion && info?.model === row.id && modeEnabled(info));
  const changeHead = enabled && !!head && head !== current?.name;
  const selected = list?.heads?.find(h => h.name === head);
  const mode = !enabled ? 'disabled' : draft.mode ?? (changeHead || !modeEnabled(info) ? 'paused' : info.state.modes);
  const changeMode = changeHead || !!(row.fusion && info?.model === row.id && mode !== info.state.modes);
  const learn = !['paused','disabled'].includes(mode);
  const label = shortName(row);
  const needHead = enabled && !head && !row.fusion;
  const toggle = checked => update({ enabled:checked, mode:checked ? 'paused' : 'disabled',
    head: checked ? (head || list?.heads?.[0]?.name || '') : current?.name || '' });
  const dirty = !!adding || !!edit || !!(id && row.id !== engine.resident) || disabled !== (row.disabled || 0) || changeHead || !!changeMode || needHead || changeContext || badContext;
  // The screen can always be closed. What the button started goes on without it, so there is nothing to discard then.
  guard.current = { dirty: dirty && !pending };
  // The selected settings are what the engine runs with: there is nothing to load.
  const running = !!row.resident && engine.state === 'ready' && !busy && !dirty;
  const down = !online || lost;
  const ago = s => s < 90 ? s + ' s' : Math.round(s / 60) + ' min';
  const status = html`<div class="setup-status" role="status">
    ${down ? html`<p class="setup-down">${UNREACHABLE} Your choices are kept, and this page tries again by itself.</p>` : null}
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
      : { target:row.id, label, disabled, instance:catalog.instance,
        head:changeHead ? name : '', create:changeHead && create, context:changeContext ? context.value : 0, before:changeContext ? row.context : 0,
        mode:changeMode ? mode : '', edits:{ masks, sizes, plan } });
  };
  const notices = html`${(error || job?.error) && html`<small role="alert">${error || job.error}</small>`}${pending && !waiting && html`<strong role="status">${pending}</strong>`}
    ${waiting && html`<div class="setup-wait"><strong role="status">${waiting === 'server' ? `Waiting for the server. ${job.plan.label} loads as soon as it is back.` :
      `The engine is busy with ${moving ? 'another load' : 'a reply'}. ${job.plan.label} loads as soon as it is free.`}</strong>
      <button class="btn" onClick=${jobs.stop}>Stop waiting</button></div>`}`;
  if (adding) return html`<section class="setup">${notices}<${Registration} initial=${adding} folders=${folders || []}
    pending=${pending} cancel=${() => { add(null); setError(''); jobs.clear(); }} apply=${load} /></section>`;
  const pick = (key, value) => {
    const prior = key === 'name' && rows.find(r => r.id === remembered[value] && r.name === value);
    const next = prior || choose(rows, row, key, value);
    if (next) {
      setError(''); jobs.clear();
      remember({ ...remembered, [row.name]: row.id, [next.name]: next.id });
      select(next.id);
    }
  };
  const field = (label, key, options = [], group = family) => {
    const available = unique(group.map(r => r[key]).filter(Boolean));
    const choices = unique([...options, ...available]);
    return html`<label>${label}<select value=${row[key] || ''} disabled=${!!pending || !!edit || !available.length || (available.length === 1 && !options.length)}
      title=${row[key] || 'Unavailable'} onChange=${e => pick(key, e.target.value)}>
      ${!row[key] && html`<option value="">Unavailable</option>`}
      ${choices.map(v => html`<option key=${v} value=${v} disabled=${!available.includes(v)}>${v}</option>`)}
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
    <div class="setup-top"><span><span class=${'dot ' + (down ? 'bad' : engine.state==='ready' ? 'ok' : 'warn')}></span>
      ${down ? 'Last seen running' : loading?.active && loading.model !== engine.resident ? 'Loaded before' : engine.state==='ready' ? 'Running' : engine.state==='parked' ? 'Parked' : engine.state==='loading' ? 'Loading' : engine.state}   <strong>${engine.resident}</strong></span>
      <button class="setup-add" disabled=${!access || !!busy} onClick=${() => begin()}>+ Add model</button></div>
    <div class="setup-grid">
      ${field('Model', 'name', [], rows)}
      ${field('Quantization', 'quant', ['BF16', 'FP8', 'Q8_0'])}
      ${field('Backend', 'backend', ['Direct', 'Wave'])}
    </div>
    ${row.refused && !changeContext ? html`<p class="setup-down" role="alert">This model cannot run with these settings: ${row.refused}</p>` : null}
    ${!!row.context && html`<${ContextSize} row=${row} limits=${limits} error=${bounds[limitKey]?.error} managed=${catalog.management} access=${access} text=${size}
      disabled=${!access || !!pending || !!edit} onChange=${value => setSizes({ ...sizes, [row.id]:value })} />`}
    <nav aria-label="Model options">${['Drafter', 'Features · ' + count, 'DFusion'].map((title, i) =>
      html`<button disabled=${!!edit || !!pending} aria-pressed=${tab === i} onClick=${() => { show(i); }}>${title}</button>`)}</nav>
    ${tab === 0 && html`<div class="setup-fields">
      <div class="setup-draft">
        ${field('Drafter', 'draft', ['None', 'DFlash2', 'DSpine', 'MTP'])}
        <label>Draft width<select disabled title="Set by the registered decoding method">
          <option>${row.draft === 'None' ? 'Off' : row.greedy?.includes('-a') ? 'Adaptive' : 'Server default'}</option>
        </select></label>
      </div>
      ${pathField('Model path', 'path')}
      ${pathField('Drafter path', 'draftPath')}

    </div>`}
    ${tab === 1 && html`<div class="setup-fields">${offered.map(f => html`
      <label class="setup-check"><input type="checkbox" disabled=${!f.available || !!pending} checked=${f.on}
        onChange=${() => setMasks({ ...masks, [row.id]: disabled ^ f.bit })} />${f.label}
        ${f.spareNic && html`<span class="badge">Needs a spare NIC engine</span>`}
        ${!f.available && html`<small>Unavailable for this profile</small>`}</label>`)}
      ${offered.some(f => f.spareNic) && html`<small>Marked features run on a network (NIC) engine that nothing else is using. A server that links several cards may have none to spare.</small>`}
      <small>Changing features reloads the model.</small></div>`}
    ${tab === 2 && html`<div class="setup-fields">
      <label class="setup-fusion">Use DFusion<input type="checkbox" class="setup-switch" role="switch"
        disabled=${!access || !supported || !list?.heads || !!pending || (row.fusion && !info)}
        checked=${enabled} onChange=${e => toggle(e.target.checked)} /></label>
      ${list?.error && html`<small role="alert">${list.error}</small>`}
      <div class="setup-pick">
        <label>Saved drafts for ${label}<select value=${head} disabled=${!enabled || !list?.heads?.length || !!pending}
          onChange=${e => update({head:e.target.value,mode:'paused'})}>
          ${!head && html`<option value="" disabled>${list?.heads?.length ? 'Choose a saved draft' : 'No saved drafts'}</option>`}
          ${list?.heads?.map(h => html`<option value=${h.name}>${draftLabel(h)}${h.current ? ' · Current' : ''}</option>`)}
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
        <${DFusionPanel} key=${revision} resident=${engine.resident} onUpdate=${setInfo} /></details>`}
    </div>`}
    ${changeContext && html`<small>A new context size restarts the server, then loads the model.</small>`}
    ${changeHead && html`<small>Switching drafts saves the previous one and restarts the server. Only one DFusion draft can be active at a time.</small>`}
    ${notices}
    <div class="setup-load"><div aria-live="polite" title=${row.id}><strong>${running ? label + ' is running with these settings' : row.resident ? label : 'Switch to ' + label}</strong>
      <small>${enabled ? (create ? draft.name || 'New draft' : displayDraft(head) || 'DFusion') + ' · Learning ' + (learn ? 'on' : 'off') :
        row.quant + ' · ' + (row.context ? tokens(changeContext ? context.value : row.context) + ' tokens · ' : '') + (row.draft === 'None' ? 'No drafter' : row.draft) + ' · DFusion off'}</small></div>
      <button class="btn primary" disabled=${!!edit || !!pending || running || same || !engine.available || needHead || badContext || (changeHead && !list?.heads) || (create && !draft.name?.trim())}
        onClick=${() => load()}>${pending ? waiting ? 'Waiting…' : 'Loading…' : running ? 'Running now' : changeHead || changeContext ? 'Restart and load' : row.resident ? 'Apply changes' : same ? 'Loading…' : 'Load ' + label + (moving ? ' next' : ' →')}</button></div>
  </section>`;
}
