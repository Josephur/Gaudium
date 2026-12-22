import { html } from './h.js';
import { useEffect, useRef, useState } from 'preact/hooks';
import { engineAction, getEngine, getDFusion, setDFusion, manage } from '../lib/api.js';
import { choose, features, profiles, slotContext, whenFree } from '../lib/setup.js';
import { DFusionPanel } from './dfusion.js';

const unique = values => [...new Set(values)];

const modeEnabled = info => !!info?.state && info.state.modes !== 'disabled';
const delay = ms => new Promise(resolve => setTimeout(resolve, ms));

async function reconnect(instance) {
  for (let i = 0; i < 90; i++) {
    await delay(1000);
    try {
      const next = await engineAction('setup');
      if (next.instance && next.instance !== instance) return next;
    } catch { /* The listener is being replaced. */ }
  }
  throw new Error('Server did not reconnect. Refresh to check the registration.');
}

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

const shortName = row => row.name.startsWith('Muse-Glimmer') ? 'Glimmer' : row.name.split('-')[0];
const displayDraft = value => value.replace(/\.dfusion(-head)?$/, '');
const draftLabel = h => displayDraft(h.name) + ' · ' +
  (h.active ? 'Trained' : h.steps ? h.steps + ' examples, no promoted draft' : 'Untrained');

export function ModelSetup({ engine, guard, onEngine }) {
  const [catalog, setCatalog] = useState(null);
  const [error, setError] = useState('');
  const [id, select] = useState('');
  const [remembered, remember] = useState({});
  const [tab, show] = useState(0);
  const [masks, setMasks] = useState({});
  const [edit, setEdit] = useState(null);
  const [pending, setPending] = useState('');
  const [waiting, setWaiting] = useState(false);
  const stop = useRef(false);
  useEffect(() => () => { stop.current = true; }, []);
  const [adding, add] = useState(null);
  const [folders, setFolders] = useState(null);
  const access = !!folders;
  const [info, setInfo] = useState(null);
  const [list, setList] = useState(null);
  const [plan, stage] = useState({});
  const [revision, refresh] = useState(0);
  const reload = () => refresh(n => n+1);
  useEffect(() => {
    let alive = true;
    engineAction('setup').then(r => { if (alive) setCatalog(r); })
      .catch(e => { if (alive && !pending) setError(e.message); });
    return () => { alive = false; };
  }, [engine.resident, engine.state === 'ready', revision]);
  useEffect(() => {
    if (!catalog?.management) return;
    let alive = true;
    manage('management').then(r => { if (alive) setFolders(r.folders); }).catch(e => { if (alive) { setFolders(null); setError(e.message); } });
    return () => { alive = false; };
  }, [catalog?.management, revision]);
  // A restart can interrupt the event stream before it sends the new
  // inventory. Stop polling as soon as the engine settles.
  useEffect(() => {
    if (!engine.switching_to && !['queued','loading','stopping'].includes(engine.state)) return;
    let alive = true;
    const timer = setInterval(async () => {
      try { const snapshot = await getEngine(); if (alive) onEngine(snapshot); } catch {}
    }, 2500);
    return () => { alive = false; clearInterval(timer); };
  }, [engine.switching_to,engine.state]);
  const rows = profiles(engine.models, catalog?.profiles || []);
  const row = rows.find(r => r.id === (id || engine.switching_to || engine.resident)) || rows[0];
  const family = rows.filter(r => r.name === row.name);
  const disabled = (masks[row.id] ?? row.disabled ?? 0) & row.taps;
  const offered = features(row, disabled, catalog?.spareNic);
  const count = offered.filter(f => f.on).length;
  const busy = pending || engine.switching_to || ['loading', 'queued', 'stopping'].includes(engine.state);
  const supported = catalog?.storage && !row.embedding && (row.direct || row.fusion || ['DFlash2','DSpine'].includes(row.draft));
  useEffect(() => {
    let alive = true;
    if (pending) return;
    setInfo(null); setList(null);
    if (row.fusion) getDFusion().then(r => { if (alive && r.model === row.id) setInfo(r); }).catch(() => {});
    if (supported && access) manage('heads', { id:row.id })
      .then(r => { if (alive) setList(r); }).catch(e => { if (alive) setList({error:e.message}); });
    return () => { alive = false; };
  }, [row.id, row.fusion, supported, access, revision, !!pending]);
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
  const changing = !!pending || (!!engine.switching_to && engine.switching_to === row.id);
  const toggle = checked => update({ enabled:checked, mode:checked ? 'paused' : 'disabled',
    head: checked ? (head || list?.heads?.[0]?.name || '') : current?.name || '' });
  const dirty = !!adding || !!edit || !!(id && row.id !== engine.resident) || disabled !== (row.disabled || 0) || changeHead || !!changeMode || needHead;
  // Closing the dialog ends a wait (the effect above); a load that has begun keeps it open.
  guard.current = { pending: pending && !waiting, dirty };
  if (!catalog) return html`<div class="notice">${error || 'Reading model settings…'}</div>`;
  const begin = (path='', draft='') => {
    setError(''); setEdit(null);
    add({ id:path.split('/').pop().replace(/\.gguf$/i,''), path, draft, context:'4096', parallel:'1' });
  };
  const load = async (registration = null) => {
    const target = registration?.id || row.id;
    setError('');
    try {
      if (registration || changeHead) {
        setPending('Checking configuration…');
        const name = create ? (draft.name || '').trim().replace(/(\.dfusion)?$/, '.dfusion') : head;
        if (registration) await manage('register', registration);
        else await manage('select_head', { id:target, head:name, create });
        setPending('Restarting the server and checking the saved configuration…');
        const next = await reconnect(catalog.instance);
        setCatalog(next);
        if (!next.profiles.some(r => r.id === target)) throw new Error('The server rejected the registration and restored its previous configuration.');
        if (!registration && !(await manage('heads', { id:target })).heads.some(h => h.name === name && h.current))
          throw new Error('The server could not activate this checkpoint. The previous configuration was restored.');
        add(null); select(target); reload();
      }
      setPending('Loading ' + target + '…');
      stop.current = false;
      const result = await whenFree(() => engineAction('load', target, registration ? 0 : disabled),
        { waiting:setWaiting, stopped:() => stop.current });
      setWaiting(false);
      if (result.status) onEngine(result.status);
      if (!registration && changeMode) {
        const status = await getDFusion();
        if (status.model !== target) throw new Error('The DFusion model changed. Reopen setup to check the selection.');
        await setDFusion('modes',mode);
      }
      stage({}); setMasks({}); select(target); reload();
    } catch (e) { setError(e.message); }
    finally { setPending(''); setWaiting(false); }
  };
  const notices = html`${error && html`<small role="alert">${error}</small>`}${pending && !waiting && html`<strong role="status">${pending}</strong>`}
    ${waiting && html`<div class="setup-wait"><strong role="status">Another request is using the engine. Your settings load as soon as it finishes.</strong>
      <button class="btn" onClick=${() => { stop.current = true; }}>Stop waiting</button></div>`}`;
  if (adding) return html`<section class="setup">${notices}<${Registration} initial=${adding} folders=${folders || []}
    pending=${pending} cancel=${() => { add(null); setError(''); }} apply=${load} /></section>`;
  const pick = (key, value) => {
    const prior = key === 'name' && rows.find(r => r.id === remembered[value] && r.name === value);
    const next = prior || choose(rows, row, key, value);
    if (next) {
      setError('');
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
    <div class="setup-top"><span><span class=${'dot ' + (engine.state==='ready' ? 'ok' : 'warn')}></span>
      ${engine.state==='ready' ? 'Running' : engine.state==='parked' ? 'Parked' : engine.state==='loading' ? 'Loading' : engine.state}   <strong>${engine.resident}</strong></span>
      <button class="setup-add" disabled=${!access || !!busy} onClick=${() => begin()}>+ Add model</button></div>
    <div class="setup-grid">
      ${field('Model', 'name', [], rows)}
      ${field('Quantization', 'quant', ['BF16', 'FP8', 'Q8_0'])}
      ${field('Backend', 'backend', ['Direct', 'Wave'])}
    </div>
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
    ${changeHead && html`<small>Switching drafts saves the previous one and restarts the server. Only one DFusion draft can be active at a time.</small>`}
    ${notices}
    <div class="setup-load"><div aria-live="polite" title=${row.id}><strong>${row.resident ? label : 'Switch to ' + label}</strong>
      <small>${enabled ? (create ? draft.name || 'New draft' : displayDraft(head) || 'DFusion') + ' · Learning ' + (learn ? 'on' : 'off') :
        row.quant + ' · ' + (row.draft === 'None' ? 'No drafter' : row.draft) + ' · DFusion off'}</small></div>
      <button class="btn primary" disabled=${!!edit || !!busy || !engine.available || needHead || (changeHead && !list?.heads) || (create && !draft.name?.trim())}
        onClick=${() => load()}>${busy ? waiting ? 'Waiting…' : changing ? 'Applying…' : 'Loading…' : changeHead ? 'Restart and load' : row.resident ? 'Apply changes' : 'Load ' + label + ' →'}</button></div>
  </section>`;
}
