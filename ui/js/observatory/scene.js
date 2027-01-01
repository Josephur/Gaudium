// The observatory's stage: camera, picking and the choice of the drawing code.
import { at, banks, board, camera, hit, hitUnit, stack } from './geometry.js';
import { chipActivity } from './chip.js';
import { gpu } from './gpu.js';
import { fallback } from './fallback.js';
import { clamp, sampledRows } from './trace.js';

// How long a tab in view waits for the browser to give a lost WebGL context back.
export const RESTORE_WAIT_MS = 2000;

const $ = id => document.getElementById(id);
const defaults = chip => ({yaw: chip ? .43 : .18, pitch: chip ? .69 : .22, zoom: 1});
const move = (el, x, y, transform = '') => {
  el.style.transform = 'translate3d('+x.toFixed(1)+'px,'+y.toFixed(1)+'px,0)'+transform;
};

function annotate(scene) {
  const labels = $('annotations');
  labels.replaceChildren();
  function make(cls, text = '') {
    const el = document.createElement('span');
    el.className = cls;
    el.textContent = text;
    labels.append(el);
    return el;
  }
  if (scene.chip) {
    const nodes = banks.map((b,i) => {
      const el = make('chip-label' + (scene.index === i ? ' chosen' : ''));
      el.style.color = b.color;
      const title = document.createElement('span');
      title.textContent = b.label;
      const badge = document.createElement('em');
      el.append(title, badge);
      const items = scene.blocks.filter(p => p.id === i);
      const point = items[i === 1 ? 1 : i === 2 ? 1 : i === 3 ? 7 : 0].c;
      return { el, badge, point };
    });
    const update = cam => {
      for (const {el,point} of nodes) move(el,...cam.project(point),' translate(-50%,-50%)');
    };
    update.values = chipState => {
      if (!chipState) return;
      nodes.forEach(({el, badge}, i) => {
        const b = chipState.banks[i];
        if (badge.textContent !== b.badge) badge.textContent = b.badge;
        el.style.setProperty('--level', b.level.toFixed(2));
        el.dataset.state = b.warn ? 'warn' : b.standby ? 'standby' : 'ok';
      });
    };
    return update;
  }
  const p = scene.selected;
  const line = make('leader'), pin = make('pin','Layer '+p.id);
  const last = scene.faces.length - 1;
  const stride = scene.faces.length <= 48 ? 4 : 8;
  const ticks = scene.faces.filter(o => !(o.id%stride) || o.id === last).map(o =>
    ({p:o, el:make('tick'+(o.id === p.id ? ' chosen' : ''),o.id || 'L0')}));
  return cam => {
    const [x,y] = cam.project(at(p,-.55,1.035));
    const top = cam.w < 520 || x < 255 ? 75 : 43;
    const px = clamp(x + (x < cam.w - 130 ? 67 : -67),56,cam.w-56);
    const py = clamp(y - cam.h*.092,top,cam.h-100);
    const dx = px-x + (px>x ? -32 : 32), dy = py-y;
    move(pin,px,py,' translate(-50%,-100%)');
    line.style.width = Math.hypot(dx,dy).toFixed(1)+'px';
    move(line,x,y,' rotate('+Math.atan2(dy,dx)+'rad)');
    let prev = -Infinity;
    for (const {el,p} of ticks) {
      const [tx] = cam.project(p.c);
      el.hidden = tx < prev+24 || tx < 10 || tx > cam.w-10;
      if (!el.hidden) {
        move(el,tx,cam.h - clamp(cam.h*.161,76,112),' translateX(-50%)');
        prev = tx;
      }
    }
  };
}

export function stage(pick, notify) {
  let canvas = $('universe');
  const motion = matchMedia('(prefers-reduced-motion: reduce)');
  let backend, scene, frame, updateLabels, cam, layout, key;
  let pose = defaults(false), goal = {...pose};
  let paused = false, orbit = false, lost = false, visible = true;
  let listeners, restoreTimer, renewed = false;
  let dirty = true, pending = 0, prevTime = 0, time = 1.5, orbitAngle = 0;
  let lastRatio = 0, missedAt = -Infinity, pressureUntil = 0;
  let waiting = false, pace = 1;
  let quality = 'Auto', cap = 1.75, load = 1, fps = 0, clock = 0, frames = 0, good = 0;
  const pointers = new Map();
  const stats = $('renderer');
  const invalidate = () => { dirty = true; schedule(); };
  const status = () => {
    stats.textContent = lost ? 'Restoring…' : backend.name + (backend.software && backend.name !== 'Canvas 2D' ? ' · SW' : '');
    stats.dataset.mode = backend.name;
  };
  function schedule() {
    if (!pending && frame && visible && !lost && !document.hidden) pending = requestAnimationFrame(draw);
  }
  function setOrbit(enabled) {
    orbit = enabled;
    clock = 0;
    orbitAngle = 0;
    $('orbit').setAttribute('aria-pressed',String(enabled));
    schedule();
  }
  function reset() {
    setOrbit(false);
    goal = defaults(!!scene?.chip);
    $('scale').value = '100%';
    invalidate();
  }
  function zoom(factor) {
    goal.zoom = clamp(goal.zoom*factor,.55,2.75);
    $('scale').value = Math.round(goal.zoom*100)+'%';
    schedule();
  }
  function resolution(w,h,moving = false) {
    const native = clamp(devicePixelRatio || 1,1.2,2);
    const ratio = quality === 'Crisp' ? Math.max(native,1.65) :
      quality === 'Economy' ? .85 : Math.min(native,cap);
    if (quality === 'Auto' && backend.software) {
      const still = !moving && (paused || motion.matches || !scene.lanes);
      const budget = still ? 1450000 : (moving ? 430000 : 860000)*load;
      return Math.min(native, moving ? 1 : 1.25, Math.sqrt(budget/(w*h)));
    }
    return Math.min(ratio, Math.sqrt(4300000/(w*h)));
  }
  function monitor(now, animate) {
    if (!animate) { clock = frames = 0; return; }
    if (!clock) { clock = now; frames = 0; return; }
    frames++;
    if (now-clock < 1200) return;
    fps = Math.round(frames*1000/(now-clock));
    clock = now;
    frames = 0;
    if (quality !== 'Auto') return;
    // Hysteresis prevents a resize loop on intermediate displays. Leave
    // labels and the inspector at native CSS resolution throughout.
    const old = cap, oldLoad = load;
    if (fps < 54) {
      // Bound the area separately on a software rasterizer, including on
      // a high-DPI screen where a scale cap alone may have no effect.
      if (backend.software) load = Math.max(.43,load*(fps < 42 ? .69 : .86));
      else cap = Math.max(.65,Math.min(cap,lastRatio)-.18);
      good = 0;
    } else if (fps >= 58) {
      if (++good >= 4) {
        load = Math.min(1,load+.12);
        cap = Math.min(1.75,cap+.1);
        good = 0;
      }
    } else good = 0;
    if (old !== cap || oldLoad !== load) invalidate();
  }
  function draw(now) {
    pending = 0;
    if (lost || !visible || document.hidden || !frame) return;
    const turning = orbit || ['yaw','pitch','zoom'].some(k => goal[k] !== pose[k]);
    // Without new steps a processor that draws the scene itself gets by with fewer frames.
    const calm = waiting && backend.software && !turning;
    if (calm && !dirty && !paused && now-prevTime < 66) { schedule(); return; }
    if (backend.ready && !backend.ready()) {
      // A slow compositor can keep all three buffers occupied. Leave room
      // for the scene before repainting the much less time-sensitive text.
      if (now-missedAt < 450) pressureUntil = now+6000;
      missedAt = now;
      schedule();
      return;
    }
    const dt = Math.min(.075,Math.max(0,(now-prevTime)/1000));
    prevTime = now;
    const animate = (scene.chip || scene.lanes > 0) && !motion.matches && !paused && backend.name !== 'Canvas 2D';
    // Behind the last live step the light goes on, but slower.
    pace += ((waiting ? .45 : 1) - pace) * (1-Math.exp(-2*dt));
    if (animate) time += dt*pace;
    if (scene.chip && scene.chipGoal) {
      if (!scene.chipDisplay || !animate) {
        scene.chipDisplay = {
          banks: scene.chipGoal.banks.map(b => ({ ...b })),
          coreLevels: new Float32Array(scene.chipGoal.coreLevels),
        };
      } else {
        const k = 1 - Math.exp(-12 * dt);
        for (let i = 0; i < 5; i++) {
          const dst = scene.chipDisplay.banks[i], src = scene.chipGoal.banks[i];
          dst.level += (src.level - dst.level) * k;
          dst.secondary += (src.secondary - dst.secondary) * k;
          dst.warn += (src.warn - dst.warn) * k;
          dst.flow += (src.flow - dst.flow) * k;
          dst.standby = src.standby;
          dst.badge = src.badge;
        }
        for (let i = 0; i < 24; i++) {
          scene.chipDisplay.coreLevels[i] += (scene.chipGoal.coreLevels[i] - scene.chipDisplay.coreLevels[i]) * k;
        }
      }
    }
    if (orbit) {
      orbitAngle += dt*.46;
      goal.yaw = (scene.chip ? .43 : .18) + (scene.chip ? .83 : .28)*Math.sin(orbitAngle);
      goal.pitch = (scene.chip ? .69 : .22) + .12*Math.sin(orbitAngle*1.5);
    }
    let moving = false;
    const ease = motion.matches ? 1 : 1-Math.exp(-18*dt);
    for (const k of ['yaw','pitch','zoom']) {
      const delta = goal[k]-pose[k];
      if (delta !== 0) dirty = true;
      if (Math.abs(delta) < .0004 || motion.matches) pose[k] = goal[k];
      else { pose[k] += delta*ease; moving = true; }
    }
    const {w,h} = layout;
    const ratio = resolution(w,h,moving || orbit);
    dirty ||= ratio !== lastRatio;
    lastRatio = ratio;
    if (dirty) {
      cam = camera(w,h,pose.yaw,pose.pitch,pose.zoom,scene.chip);
      updateLabels(cam);
    }
    try {
      backend.render(scene,cam,frame,time,ratio,dirty);
      dirty = false;
    } catch (e) {
      if (backend.name === 'Canvas 2D') throw e;
      switchToCanvas(e);
    }
    monitor(now,!calm && (animate || orbit));
    if (animate || orbit || moving) schedule();
  }
  function build() {
    const {chip,index,unit} = scene;
    if (chip) {
      Object.assign(scene,board(index,unit));
      scene.beacon = scene.blocks.find(p => p.id === 0);
    } else {
      scene.faces = stack(frame.layers,index,layout.w/layout.h);
      scene.selected = scene.faces[index];
      scene.blocks = scene.faces;
    }
    updateLabels = annotate(scene);
    // Place new labels now. draw() can skip frames while the GPU is busy,
    // and until it runs they would all sit in the top left corner.
    cam = camera(layout.w,layout.h,pose.yaw,pose.pitch,pose.zoom,chip);
    updateLabels(cam);
    if (chip && scene.chipGoal) updateLabels.values?.(scene.chipGoal);
    invalidate();
  }
  function show(f,chip,focus,prev = null) {
    const changed = scene?.chip !== chip;
    frame = f;
    const index = chip ? focus.bank : focus;
    const unit = chip ? focus.unit : 0;
    const rows = sampledRows(f);
    const lanes = f.sample === 'ok' ? (f.routes ? f.routes[0].length : (f.cells && rows < 2 ? 8 : rows)) : 0;
    const committed = f.routes ? lanes : (f.cells && rows < 2 ? lanes : f.committed);
    const chipState = chip ? chipActivity(f, prev) : null;
    const chipKey = chip && backend.name === 'Canvas 2D' ? `${f.run}:${f.step}:${f.sample}` : 0;
    const next = [chip,index,unit,f.layers,lanes,backend.name === 'Canvas 2D' ? committed : 0,chipKey].join('/');
    if (key !== next) {
      key = next;
      scene = { chip,index,unit,lanes,committed,chipGoal:chipState,chipDisplay:scene?.chipDisplay ?? null };
      if (changed) {
        reset();
        pose = {...goal};
        scene.chipDisplay = null;
      }
      build();
    } else if (chip) {
      scene.chipGoal = chipState;
      updateLabels?.values?.(chipState);
    }
    scene.committed = committed;
    schedule();
  }
  function attach() {
    let start, dragged = false;
    listeners = new AbortController();
    const {signal} = listeners;
    const span = () => {
      const [a,b] = pointers.values();
      return Math.hypot(a.clientX-b.clientX,a.clientY-b.clientY);
    };
    canvas.addEventListener('pointerdown',e => {
      if (e.button !== 0) return;
      canvas.setPointerCapture(e.pointerId);
      pointers.set(e.pointerId,e);
      setOrbit(false);
      dragged = pointers.size > 1;
      start = e;
    },{ signal });
    canvas.addEventListener('pointermove',e => {
      const prev = pointers.get(e.pointerId);
      if (!prev) return;
      const before = pointers.size === 2 ? span() : 0;
      pointers.set(e.pointerId,e);
      if (before) { zoom(span()/before); return; }
      if (Math.hypot(e.clientX-start.clientX,e.clientY-start.clientY) > 4) dragged = true;
      if (!dragged) return;
      goal.yaw = clamp(goal.yaw + (e.clientX-prev.clientX)*.004,-1.28,1.28);
      goal.pitch = clamp(goal.pitch + (e.clientY-prev.clientY)*.004,scene?.chip ? .16 : -.75,1.39);
      schedule();
    },{ signal });
    canvas.addEventListener('pointerup',e => {
      if (!pointers.delete(e.pointerId)) return;
      if (dragged || !cam || !scene || pointers.size) return;
      const r = canvas.getBoundingClientRect();
      const x = e.clientX-r.left, y = e.clientY-r.top;
      const picked = scene.chip ? hitUnit(scene.blocks,cam,x,y) : hit(scene.blocks,cam,x,y);
      if (picked != null) pick(picked);
    },{ signal });
    for (const event of ['pointercancel','lostpointercapture']) {
      canvas.addEventListener(event,e => pointers.delete(e.pointerId),{ signal });
    }
    canvas.addEventListener('wheel',e => {
      if (e.ctrlKey) return;
      e.preventDefault();
      zoom(Math.exp(clamp(-e.deltaY*.0015,-.25,.25)));
    },{ passive:false, signal });
    canvas.addEventListener('dblclick',reset,{ signal });
    canvas.addEventListener('webglcontextlost',e => {
      e.preventDefault();
      lost = true;
      status();
      awaitRestore();
    },{ signal });
    canvas.addEventListener('webglcontextrestored',() => {
      lost = false;
      awaitRestore();
      init();
      invalidate();
    },{ signal });
  }
  // The browser may never give a lost context back. The wait counts only while
  // the tab is in view, since a hidden one shows nothing and may be throttled.
  function awaitRestore() {
    clearTimeout(restoreTimer);
    if (lost && !document.hidden) restoreTimer = setTimeout(renew,RESTORE_WAIT_MS);
  }
  // One fresh WebGL canvas for each time the tab is in view. If that one is
  // lost for good too, the flat canvas needs no context from the GPU.
  function renew() {
    if (renewed) { switchToCanvas(new Error('WebGL context lost again')); return; }
    renewed = true;
    replaceCanvas();
    init();
    invalidate();
  }
  // A canvas keeps its first kind of context, so a new one takes its place.
  function replaceCanvas() {
    const old = canvas;
    listeners.abort();
    pointers.clear();
    lost = false;
    clearTimeout(restoreTimer);
    canvas = old.cloneNode(false);
    old.replaceWith(canvas);
    attach();
    // Nothing draws on the old canvas any more: free its context now if it
    // still works, or when it comes back late.
    const release = () => old.getContext('webgl2')?.getExtension('WEBGL_lose_context')?.loseContext();
    old.addEventListener('webglcontextrestored',release);
    release();
  }
  function switchToCanvas(e) {
    if (e.message !== 'WebGL 2 unavailable') console.warn('Scene fallback',e);
    replaceCanvas();
    backend = fallback(canvas);
    status();
    invalidate();
  }
  function init() {
    try { backend = gpu(canvas); }
    catch (e) { switchToCanvas(e); }
    status();
  }
  function resize() {
    const r = $('stage').getBoundingClientRect();
    layout = {w:Math.max(1,r.width),h:Math.max(1,r.height)};
    if (scene) build();
  }
  resize();
  new ResizeObserver(resize).observe($('stage'));
  new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting;
    if (visible) { clock = 0; invalidate(); }
  }).observe($('stage'));
  document.addEventListener('visibilitychange',() => {
    clock = 0;
    if (document.hidden) renewed = false;
    awaitRestore();
    schedule();
  });
  motion.addEventListener('change',schedule);
  $('plus').onclick = () => zoom(1.15);
  $('minus').onclick = () => zoom(1/1.15);
  $('reset').onclick = reset;
  $('orbit').onclick = () => setOrbit(!orbit);
  $('expand').onclick = async () => {
    try {
      if (document.fullscreenElement) await document.exitFullscreen();
      else await $('observatory').requestFullscreen();
    } catch { notify('Fullscreen is unavailable in this browser'); }
  };
  attach();
  init();
  return {
    show, reset,
    congested: now => now < pressureUntil,
    waiting(value) {
      if (waiting === value) return;
      waiting = value;
      clock = 0;
      schedule();
    },
    pause(value) { paused = value; clock = 0; if (value) setOrbit(false); schedule(); },
    quality(value) { quality = value; cap = 1.75; load = 1; good = clock = 0; invalidate(); },
    info: () => ({name:backend.name,device:backend.device,software:backend.software,quality,
      size:canvas.width+' × '+canvas.height, fps, reduced:motion.matches}),
  };
}
