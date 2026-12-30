// Where the observatory's records come from: the live server or a file.
import { frame, kept, ordered, parseTrace, SCHEMA, LIVE_PAGE_MS } from './trace.js';
import { loadSettings } from '../lib/settings.js';

// Files and the example replays are local to this tab. No URL parameter
// can redirect the authenticated request away from the serving origin.
export function source({ show, notify, state }) {
  let version = 0, pending, timer, token = '', mode = 'replay', replay;
  let live = [], stream, cursor, losses = 0, retries = 0, frozen = false;
  const file = document.getElementById('file');
  const local = location.protocol === 'file:' || !!document.getElementById('embedded-trace');
  const labels = {file:'File',replay:'Replay',snapshot:'Snapshot',live:'Paused'};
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
  async function examples(follow = false) {
    disconnect();
    const id = version;
    try {
      if (!replay) {
        const text = document.getElementById('embedded-trace')?.textContent ??
          await (await fetch('./observatory/replay.json')).text();
        replay = parseTrace(text);
      }
      if (id !== version) return;
      mode = 'replay';
      state('Replay','replay');
      show(replay,'replay');
      if (follow && !local) connect();
    } catch {
      if (id !== version) return;
      notify('Could not load bundled captures. Open a Direct trace or choose Live.');
      state('Open trace','error');
      if (follow && !local) connect();
    }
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
    if (!document.hidden) timer = setTimeout(poll,delay);
  }
  async function poll() {
    if (!watching || pending || document.hidden || local || (frozen && mode === 'live')) return;
    const id = version;
    const abort = new AbortController();
    pending = abort;
    const timeout = setTimeout(()=>abort.abort(),4000);
    let again = LIVE_PAGE_MS;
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
        if (watching) schedule(again);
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
    poll();
  }
  file.onchange = () => { open(file.files[0]); file.value = ''; };
  document.getElementById('open').onclick = () => file.click();
  window.addEventListener('dragover',e=>e.preventDefault());
  window.addEventListener('drop',e=>{ e.preventDefault(); open(e.dataTransfer.files[0]); });
  document.addEventListener('visibilitychange',()=>{ if (watching && !document.hidden) poll(); });
  return {
    start:()=>examples(true), connect, replay:()=>examples(),
    pause(value) {
      if (!watching || mode !== 'live' || frozen === value) return;
      frozen = value;
      if (value) { stop(); state('Paused','waiting'); }
      else {
        if (live.length) show(live,mode);
        poll();
      }
    },
    snapshot() { disconnect(); mode = 'snapshot'; state('Snapshot','replay'); },
    info:() => ({mode,stream,cursor,losses,local,watching}),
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
