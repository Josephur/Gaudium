// Where the observatory's records come from: the live server or a file.
import {
  frame, HIDDEN_LIMIT_MS, HIDDEN_PAGE_MS, kept, LIVE_PAGE_MS, ordered, parseTrace, SCHEMA,
} from './trace.js';
import { BACKGROUND_KEY, loadBackground, loadSettings, saveBackground } from '../lib/settings.js';

// Files and the example replays are local to this tab. No URL parameter
// can redirect the authenticated request away from the serving origin.
export function source({ show, notify, state }) {
  let version = 0, pending, timer, token = '', mode = 'replay', replay;
  let live = [], stream, cursor, losses = 0, retries = 0, frozen = false;
  const file = document.getElementById('file');
  const local = location.protocol === 'file:' || !!document.getElementById('embedded-trace');
  const title = document.title;
  let hiddenAt = 0;
  const labels = {file:'File',replay:'Demo',snapshot:'Snapshot',live:'Paused'};
  function stop() {
    version++;
    clearTimeout(timer);
    pending?.abort();
    pending = null;
  }
  function disconnect() {
    stop();
    live = [];
    watching = wanted = frozen = false;
    stream = cursor = undefined;
    token = '';
    losses = retries = 0;
  }
  // The bundled captures are of other models, so they never pass for the user's own steps.
  async function demo() {
    const id = version;
    try {
      replay ??= parseTrace(document.getElementById('embedded-trace')?.textContent ??
        await (await fetch('./observatory/replay.json')).text());
      if (id !== version || live.length) return;
      mode = 'replay';
      state(labels.replay,'replay');
      show(replay,mode);
      notify('This is a bundled demo, not your model.'+(watching ? ' Your own steps replace it.' : ''));
    } catch {
      if (id !== version || live.length) return;
      notify('Could not load bundled captures. Open a Direct trace or choose Live.');
      state('Open trace','error');
    }
  }
  // Steps of this server come first. The demo is for a page that has none.
  async function start() {
    if (!local) {
      state('Connecting','waiting');
      const first = connect(), id = version;
      await first;
      if (id !== version || live.length) return;
    }
    await demo();
  }
  async function open(input) {
    if (!input) return;
    if (input.size > 32*1024*1024) { notify('Open up to 32 MiB at a time'); return; }
    try {
      const records = parseTrace(await input.text());
      disconnect();
      mode = 'file';
      state('File','replay');
      show(records,mode);
    } catch (e) {
      notify(e instanceof SyntaxError ? 'Expected a JSON or JSON Lines capture' : e.message);
    }
  }
  function schedule(delay) {
    clearTimeout(timer);
    timer = setTimeout(poll,delay);
    mark();
  }
  // A page that keeps the server recording from a hidden tab says so in the tab's title.
  // The switch is read each time: another tab may have turned it.
  const expired = () => document.hidden &&
    (frozen || !loadBackground() || performance.now()-hiddenAt >= HIDDEN_LIMIT_MS);
  function mark() {
    document.title = !document.hidden || !watching || frozen ? title :
      (expired() ? 'Paused · ' : '● Recording · ')+title;
  }
  async function poll() {
    if (!watching || pending || local || (frozen && mode === 'live')) return;
    if (expired()) { mark(); return; }
    const id = version;
    const abort = new AbortController();
    pending = abort;
    const timeout = setTimeout(()=>abort.abort(),4000);
    let again;
    try {
      const query = new URLSearchParams({limit:'256'});
      if (stream) {
        query.set('stream',stream);
        query.set('since',String(cursor));
      }
      const key = token || loadSettings().apiKey;
      const response = await fetch('/gaudium/observatory?'+query, {
        headers:key ? {Authorization:'Bearer '+key} : {},
        cache:'no-store',redirect:'error',mode:'same-origin',signal:abort.signal,
      });
      if (id !== version) return;
      if ([401,403].includes(response.status)) {
        if (wanted || mode === 'live') {
          state('Sign in','error');
          notify('Enter a server key in the source menu to follow live steps');
        }
        watching = false;
        return;
      }
      if (!response.ok) throw new Error('Live stream unavailable');
      const page = await response.json();
      if (id !== version) return;
      if (!page.enabled) {
        if (wanted || mode === 'live') {
          notify('This server has capture disabled');
          state(mode === 'live' ? 'Disconnected' : labels[mode],mode === 'live' ? 'error' : 'replay');
        }
        watching = false;
        return;
      }
      if (page.schema !== SCHEMA || !Array.isArray(page.frames) || page.frames.length > 256 ||
          typeof page.stream !== 'string' || !/^[\w.-]{1,80}$/.test(page.stream) ||
          ![page.next,page.latest,page.lost].every(n=>Number.isSafeInteger(n)&&n>=0) ||
          page.next > page.latest || page.next < page.frames.length ||
          typeof page.reset !== 'boolean') throw new Error('Invalid live stream');
      const reset = page.reset || (stream && stream !== page.stream);
      if (stream && !reset && page.next !== cursor + page.lost + page.frames.length) {
        throw new Error('Inconsistent live cursor');
      }
      // Validate a whole page before advancing the cursor, including its
      // first step against the retained tail of the preceding page.
      const records = page.frames.map(frame);
      if (records.length || reset) {
        const joined = reset ? records : live.concat(records);
        if (records.length) ordered(joined);
        live = kept(joined);
      }
      if (reset) {
        losses = 0;
        notify('The server restarted. Following the new capture.');
      }
      if (page.lost) {
        losses += page.lost;
        notify(page.lost+' older records expired on the server');
      }
      stream = page.stream;
      cursor = page.next;
      retries = 0;
      if (records.length) {
        if (mode !== 'live') frozen = false; // the pause was the demo's
        mode = 'live';
        state('Live','live');
        show(live,mode,true);
      } else if (!live.length) {
        if (wanted || mode === 'live') {
          state('Waiting · '+(mode === 'live' ? 'Snapshot' : labels[mode]),'waiting');
        }
      } else if (mode === 'live') state('Live','live');
      if (page.next < page.latest) again = 10;
    } catch {
      if (id !== version) return;
      if (!wanted && mode !== 'live') { watching = false; return; }
      if (!retries) notify('Live stream unavailable. Retrying…');
      state('Reconnecting','error');
      again = Math.min(8000,500*2**Math.min(4,retries++));
    } finally {
      clearTimeout(timeout);
      if (version === id) {
        pending = null;
        if (watching) schedule(again ?? (document.hidden ? HIDDEN_PAGE_MS : LIVE_PAGE_MS));
        else mark();
      }
    }
  }
  let watching = false, wanted = false;
  function connect(key) {
    if (local) { notify('Open the observatory on a Direct server to follow a live run'); return; }
    disconnect();
    wanted = key !== undefined;
    token = key?.trim() || '';
    watching = true;
    if (wanted) state('Connecting','waiting');
    return poll();
  }
  file.onchange = () => { open(file.files[0]); file.value = ''; };
  document.getElementById('open').onclick = () => file.click();
  window.addEventListener('dragover',e=>e.preventDefault());
  window.addEventListener('drop',e=>{ e.preventDefault(); open(e.dataTransfer.files[0]); });
  document.addEventListener('visibilitychange',()=>{
    hiddenAt = performance.now();
    mark();
    if (watching && !document.hidden) poll();
  });
  // The switch was turned in another tab. Its title changes now, not at the next request.
  window.addEventListener('storage',e=>{
    if (e.key === BACKGROUND_KEY && watching && document.hidden) poll();
  });
  return {
    start, connect, replay() { disconnect(); demo(); },
    pause(value) {
      if (!watching || frozen === value) return;
      frozen = value;
      // Behind a paused demo a visible page still looks for the first live step.
      if (mode !== 'live') return;
      if (value) { stop(); state('Paused','waiting'); }
      else {
        if (live.length) show(live,mode);
        poll();
      }
    },
    snapshot() { disconnect(); mode = 'snapshot'; state('Snapshot','replay'); },
    background:saveBackground,
    info:() => ({mode,stream,cursor,losses,local,watching,background:loadBackground()}),
  };
}

export function save(records) {
  const data = new Blob([JSON.stringify({schema:SCHEMA,frames:records})+'\n'],{type:'application/json'});
  const url = URL.createObjectURL(data);
  const link = document.createElement('a');
  link.href = url;
  link.download = 'gaudium-'+records[0].run+'.json';
  link.click();
  setTimeout(()=>URL.revokeObjectURL(url),1000);
}
