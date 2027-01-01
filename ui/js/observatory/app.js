// The observatory page: playback, controls and the live connection.
import { followed, windowFor, livePlayback, ms, clamp } from './trace.js';
import { icon } from './icons.js';
import { stage } from './scene.js';
import { banks } from './geometry.js';
import { analyze } from './analysis.js';
import { inspector } from './inspector.js';
import { timeline } from './timeline.js';
import { source, save } from './source.js';

const $ = id => document.getElementById(id);
const put = (id, text) => { $(id).textContent = text; };
const number = n => n.toLocaleString('en-US');
const motion = matchMedia('(prefers-reduced-motion: reduce)');
for (const el of document.querySelectorAll('[data-icon]')) icon(el,el.dataset.icon);
let notice;
function notify(text) {
  clearTimeout(notice);
  put('notice',text);
  $('notice').hidden = false;
  notice = setTimeout(()=>{ $('notice').hidden = true; },5200);
}
function state(text,mode) {
  put('source-label',text);
  $('source').dataset.state = mode;
  $('source').setAttribute('aria-label',text+' · Choose source');
}
let records = [], data, position = 0, chip = false, layer = 20, bank = 0, unit = 0;
let paused = true, live = false, start = 0, scheduled = 0, carry = 0;
let lastPaint = -Infinity, deferred = false, waitingTimer;
const canvas = stage(pick,notify);
const inspect = inspector(pick);
const plot = timeline(seek);
const input = source({show,notify,state});
const current = () => data?.frames[position];
const focus = () => chip ? { bank, unit } : layer;

function pick(index) {
  if (!data) return;
  if (chip) {
    bank = index.bank;
    unit = index.unit;
  } else {
    layer = index;
  }
  display();
}
function shift(step) {
  if (!data) return;
  if (chip) pick({ bank: (bank + banks.length + step) % banks.length, unit: 0 });
  else pick((layer + current().layers + step) % current().layers);
}
function display(now) {
  const f = current();
  if (!f) return;
  // The scene animation and playhead continue at display cadence.
  // Under load, keep the inspector and its luminous marks on the same
  // recorded sample until the next panel refresh.
  // User input, pause, gaps and the end of a live batch always flush it.
  if (now !== undefined && f.sample === 'ok' && $('gap').hidden &&
      canvas.congested(now) && now-lastPaint < 245) {
    plot.slide(position);
    deferred = true;
    return;
  }
  lastPaint = now ?? performance.now();
  deferred = false;
  canvas.show(f,chip,focus(),data.frames[position-1]);
  put('step',number(f.step));
  put('latency',ms(f.wall_us)+' ms');
  $('gap').hidden = f.sample === 'ok';
  if (f.sample !== 'ok') put('gap',f.step ? 'Sample unavailable · '+f.sample : 'Prefill · waiting for decode');
  inspect(data,position,chip,focus());
  plot.update(data,position);
  $('prev').disabled = $('first').disabled = position === 0;
  $('next').disabled = $('last').disabled = position === data.frames.length-1;
}

function updateOptions(selected) {
  const runs = new Map(records.map(f=>[f.run,f]));
  const menu = $('run');
  const label = (id,f) => f.model+' · '+f.precision+(f.lanes ? ' · lane '+(f.lane+1)+' of '+f.lanes : '')+
    ' · '+(id.length > 24 ? id.slice(-16) : id);
  if (menu.length !== runs.size || Array.from(runs).some(([id,f],i) =>
    menu.options[i].value !== id || menu.options[i].text !== label(id,f))) {
    menu.replaceChildren();
    for (const [id,f] of runs) {
      menu.add(new Option(label(id,f),id));
    }
  }
  menu.value = selected;
  menu.title = 'Run '+selected;
}

function select(run, index, pace = false) {
  const old = current();
  data = windowFor(records,run);
  if (pace) {
    const cursor = livePlayback(data.frames,old);
    const origin = performance.now();
    index = cursor(0);
    function follow(now) {
      scheduled = 0;
      if (!live || paused) return;
      const i = cursor(motion.matches ? Infinity : now-origin);
      if (i !== position) { position = i; display(i === data.frames.length-1 ? undefined : now); }
      if (i < data.frames.length-1) scheduled = requestAnimationFrame(follow);
    }
    if (index < data.frames.length-1) scheduled = requestAnimationFrame(follow);
  }
  position = clamp(index ?? Math.floor(data.frames.length/2),0,data.frames.length-1);
  const f = current();
  if (!old || old.layers !== f.layers) layer = Math.floor(f.layers/2);
  put('model-name',f.model);
  put('precision','Direct / '+f.precision);
  put('tps', data.tps == null ? '—' : data.tps.toFixed(2)+' tok/s');
  put('ttft',ms(f.ttft_us)+' ms');
  updateOptions(run);
  display();
}
function show(batch, mode, newPage = false) {
  const wasLive = live;
  if (dialog.open && $('outliers')) dialog.close();
  const pace = wasLive && newPage && !paused && !motion.matches && !document.hidden;
  const shown = wasLive ? current()?.run : undefined;
  cancelAnimationFrame(scheduled);
  records = batch;
  live = mode === 'live';
  canvas.waiting(false);
  clearTimeout(waitingTimer);
  if (live) waitingTimer = setTimeout(() => canvas.waiting(true),1200);
  select(live ? followed(records,shown) : records[0].run,live ? Infinity : undefined,live && pace);
  if (!live || !wasLive) pause(!live && motion.matches);
}

function animate(now) {
  scheduled = 0;
  if (!data || paused || live || document.hidden) return;
  if (start) carry += Math.min(now-start,250);
  start = now;
  let next = position;
  const speed = +$('speed').value;
  // Recorded playback can advance multiple steps between display refreshes.
  // Render once for the latest visible step, keeping the full timeline.
  for (let j=0;j<256;j++) {
    const delta = speed ? 1000/speed : Math.max(1,data.frames[next].wall_us/1000);
    if (carry < delta) break;
    carry -= delta;
    next = (next+1)%data.frames.length;
  }
  if (next !== position) { position = next; display(now); }
  scheduled = requestAnimationFrame(animate);
}
function pause(value) {
  paused = value;
  if (paused && deferred) display();
  input.pause(value);
  start = carry = 0;
  cancelAnimationFrame(scheduled);
  if (!paused && !live) scheduled = requestAnimationFrame(animate);
  canvas.pause(value);
  const text = value ? live ? 'Follow live' : 'Play' : 'Pause';
  for (const button of [$('pause'),$('play')]) {
    icon(button.querySelector('b'),value ? 'play' : 'pause');
    button.setAttribute('aria-label',text);
    button.title = text+' (Space)';
  }
  $('pause').querySelector('span').textContent = text;
}
function detach() {
  if (!live) return;
  input.snapshot();
  clearTimeout(waitingTimer);
  canvas.waiting(false);
  live = false;
}
function seek(index) {
  if (!data) return;
  pause(true);
  position = clamp(index,0,data.frames.length-1);
  display();
}
function view(value) {
  chip = value;
  $('projection').hidden = !chip;
  $('flow').setAttribute('aria-pressed',String(!chip));
  $('chip').setAttribute('aria-pressed',String(chip));
  $('universe').setAttribute('aria-label', chip
    ? 'Orbit by dragging. Select a bank with the up and down arrows. Select a unit by clicking the board or using the unit buttons.'
    : 'Orbit by dragging. Select a layer with the up and down arrows or by clicking the stack.');
  for (const dir of ['prev','next']) {
    $(dir+'-layer').setAttribute('aria-label',(dir==='prev'?'Previous':'Next')+(chip?' bank':' layer'));
  }
  display();
}

const dialog = $('dialog'), details = $('details');
function modal(title, html) {
  put('dialog-title',title);
  details.innerHTML = html;
  dialog.showModal();
}
$('dismiss').onclick = () => dialog.close();
dialog.onclick = e => { if (e.target === dialog) dialog.close(); };
dialog.onclose = () => details.replaceChildren();
$('source').onclick = () => {
  const {stream,cursor,losses,local,watching,background} = input.info();
  modal('Capture source',`
    <p>Choose the bundled demo or open a JSON or JSON Lines trace. Local files stay in this tab.</p>
    <button id="examples">Demo captures</button><button id="browse">Open trace</button>
    <p id="run-name"></p>
    <form id="connect">
      <h3>Live Direct server</h3><p id="live-note"></p>
      <label>Server key (optional)<input type="password" id="key" autocomplete="off" placeholder="Use existing UI settings"></label>
      <button type="submit">Follow live</button>
      <label class="check"><input type="checkbox" id="background">Keep recording in the background</label>
      <p>On: replies you write in another tab are recorded with their squares, for up to 15 minutes after you leave this one. Recording costs under 1 % of the speed with one request and up to 5 % with four at once (measured with one model). Off: this page asks the server nothing while its tab is hidden.</p>
    </form>`);
  put('run-name',data ? 'Run '+current().run+' · '+number(data.frames.length)+' displayed steps' : '');
  put('live-note',stream && watching ? 'Cursor '+number(cursor)+' · '+number(losses)+' expired records'+
    (live ? '' : '. Displaying a local capture until live records arrive.') :
    'Poll this server’s /gaudium/observatory endpoint. A key entered here lasts for this tab only.');
  $('connect').hidden = local;
  $('background').checked = background;
  $('background').onchange = e => input.background(e.target.checked);
  $('connect').onsubmit = e => {
    e.preventDefault();
    const key = $('key').value;
    dialog.close();
    if (live) { detach(); pause(true); }
    input.connect(key);
  };
  $('examples').onclick = () => { dialog.close(); input.replay(); };
  $('browse').onclick = () => { dialog.close(); $('file').click(); };
};
$('renderer').onclick = () => {
  const info = canvas.info();
  modal('Rendering',`
    <p id="device"></p><p id="performance"></p>
    <h3>Render quality</h3>
    <div id="quality"><button>Auto</button><button>Crisp</button><button>Economy</button></div>
    <p>Auto adjusts scene resolution to keep motion smooth. Under heavy load, the panels refresh less often. Pause for the exact step. Drag the stack to rotate, pinch or scroll to zoom.</p>`);
  put('device',info.name+' · '+info.device);
  put('performance',info.size+' px'+(info.fps ? ' · '+info.fps+' fps during motion' : '')+
    (info.reduced ? ' · Reduced motion' : ''));
  for (const b of $('quality').children) {
    b.setAttribute('aria-pressed',String(info.quality===b.textContent));
    b.onclick = () => { canvas.quality(b.textContent); dialog.close(); };
  }
};
$('help').onclick = () => {
  modal('Reading the observatory',`
    <p><strong>Flow.</strong> One sheet per decoder layer. The fan shows eight router slots or the rows of a dense step. Light travels at an illustrative speed. Select a layer to inspect the recorded values.</p>
    <p><strong>Squares and sheets.</strong> A square is a recorded expert or one of the strongest channel groups of its layer. A step without that data has no squares: each layer then glows as a whole, by its strongest sampled value. Channel groups are recorded while this page is open, in a hidden tab for up to 15 minutes. That slows replies slightly. The source menu has a switch for the hidden tab.</p>
    <p><strong>Timing.</strong> Wall is elapsed time between readouts. Target and Draft measure submission through drain, including waits. Outside is the remainder. NIC readback overlaps inference. Throughput uses committed decode tokens in this window. AL is the average committed tokens per step.</p>
    <p><strong>Gaudi 2.</strong> Lights and flows on each logical unit reflect per-step submission share, descriptors, compute increments, host/outside intervals, active width and NIC readback. They do not establish physical utilization, HBM traffic, overlap or idle time. Select a block on the board or use the unit buttons to see its signal and recent history. Pause or scrub to inspect a single step. SRAM shows planned use when the capture includes it.</p>
    <p><strong>Analyze.</strong> Pause on a step to see host timing and the five slowest steps. Choose one to inspect. Remaining time includes dispatch, delivery and any other work or waits outside the recorded intervals.</p>
    <p><strong>Coverage.</strong> Amber bars flag missing samples or gaps in the stream. Prefill contributes the first token and TTFT. The timeline separates decode when available.</p>
    <p><kbd>Space</kbd> Play or pause · <kbd>←</kbd> <kbd>→</kbd> Step · <kbd>↑</kbd> <kbd>↓</kbd> Layer or bank · <kbd>R</kbd> Reset · <kbd>F</kbd> Fullscreen</p>`);
};
$('breakdown').onclick = () => {
  if (!data?.count) return;
  pause(true);
  analyze(data,current(),modal,seek);
};
$('run').onchange = () => {
  const id = $('run').value;
  if (live) pause(true);
  select(id);
};
$('flow').onclick = () => view(false);
$('chip').onclick = () => view(true);
$('save').onclick = () => { if (data) save(data.all); };
$('prev-layer').onclick = () => shift(-1);
$('next-layer').onclick = () => shift(1);
$('first').onclick = () => seek(0);
$('last').onclick = () => seek(Infinity);
$('prev').onclick = () => seek(position-1);
$('next').onclick = () => seek(position+1);
$('play').onclick = $('pause').onclick = () => { if (data) pause(!paused); };
$('replay').onclick = () => { if (data) { detach(); seek(0); pause(false); } };
$('speed').onchange = () => { if (live) { detach(); pause(true); } start = carry = 0; };
document.addEventListener('visibilitychange',()=>{
  if (!document.hidden && data && !paused && !live) pause(false);
});
motion.addEventListener('change',()=>{ if (motion.matches && !live) pause(true); });
window.addEventListener('keydown', e => {
  if (dialog.open || e.metaKey || e.ctrlKey || e.altKey || e.target.matches('select,input')) return;
  if (e.key === ' ' && e.target.matches('button')) return;
  const action = { ArrowLeft:'prev',ArrowRight:'next',Home:'first',End:'last',
    ArrowUp:'prev-layer',ArrowDown:'next-layer',' ':'play',r:'reset',f:'expand','?':'help' }[e.key];
  if (action) { e.preventDefault(); $(action).click(); }
});
input.start();
