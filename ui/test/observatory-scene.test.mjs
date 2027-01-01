// The observatory's stage when the browser takes the WebGL context away, on a page of the test's own.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { board, camera } from '../js/observatory/geometry.js';
import { RESTORE_WAIT_MS, stage } from '../js/observatory/scene.js';
import { parseTrace, windowFor } from '../js/observatory/trace.js';

const replay = readFileSync(new URL('../observatory/replay.json', import.meta.url), 'utf8');
const [first, second] = windowFor(parseTrace(replay), 'dense-replay').frames.filter(f => f.sample === 'ok');

class Element extends EventTarget {
  style = {setProperty() {}};
  dataset = {};
  hidden = false;
  setAttribute() {}
  append() {}
  replaceChildren() {}
  getBoundingClientRect() { return {left:0, top:0, width:900, height:600}; }
}

// A canvas as browsers have it: it keeps its first kind of context, and a lost one draws nothing.
class Canvas extends Element {
  lost = false; kind = null; frames = 0; captured = [];
  constructor(page) { super(); this.page = page; page.canvases.push(this); }
  setPointerCapture(id) { this.captured.push(id); }
  cloneNode() { return new Canvas(this.page); }
  replaceWith(next) { this.page.shown = next; }
  getContext(kind) {
    if (kind === 'webgl2' && !this.page.webgl) return null;
    this.kind ??= kind;
    if (this.kind !== kind) return null;
    return this.context ??= kind === '2d' ? this.flat() : this.gl();
  }
  flat() {
    return new Proxy({clearRect:() => { this.frames++; }}, {get:(own, k) => own[k] ?? (() => {}), set:() => true});
  }
  gl() {
    return new Proxy({
      isContextLost:() => this.lost,
      getExtension:name => this.lost || name !== 'WEBGL_lose_context' ? null : {loseContext:() => this.lose()},
      getParameter:() => 4096, getProgramInfoLog:() => '', getActiveUniform:() => ({name:'time'}),
      getProgramParameter:(_, what) => this.lost || this.page.broken ? null : what === 'ACTIVE_UNIFORMS' ? 1 : true,
      checkFramebufferStatus:() => 'FRAMEBUFFER_COMPLETE', clientWaitSync:() => 'ALREADY_SIGNALED',
      fenceSync:() => { if (!this.lost) this.frames++; return this.lost ? null : {}; },
    }, {get:(own, k) => own[k] ?? (/^[A-Z]/.test(k) ? k : () => ({}))});
  }
  lose() {
    this.lost = true;
    const e = new Event('webglcontextlost', {cancelable:true});
    this.dispatchEvent(e);
    this.restorable = e.defaultPrevented;
  }
  restore() {
    assert.ok(this.restorable, 'the browser restores only what the page asked for');
    this.lost = false;
    this.dispatchEvent(new Event('webglcontextrestored'));
  }
}

function page(t) {
  const its = {webgl:true, canvases:[], picked:[]}, elements = new Map(), due = new Map();
  let now = 0, id = 0;
  its.shown = new Canvas(its);
  const doc = Object.assign(new EventTarget(), {hidden:false, createElement:() => new Element(),
    getElementById(name) {
      if (name === 'universe') return its.shown;
      if (!elements.has(name)) elements.set(name, new Element());
      return elements.get(name);
    }});
  class Observer { observe() {} }
  const values = {document:doc, devicePixelRatio:1, ResizeObserver:Observer, IntersectionObserver:Observer,
    matchMedia:() => Object.assign(new EventTarget(), {matches:false}),
    requestAnimationFrame:f => { due.set(++id, f); return id; }};
  const saved = Object.keys(values).map(k => [k, Object.getOwnPropertyDescriptor(globalThis, k)]);
  for (const [k, value] of Object.entries(values)) Object.defineProperty(globalThis, k, {value, configurable:true});
  t.after(() => { for (const [k, d] of saved) d ? Object.defineProperty(globalThis, k, d) : delete globalThis[k]; });
  t.mock.timers.enable({apis:['setTimeout']});
  t.mock.method(console, 'warn', () => {});
  its.status = () => elements.get('renderer').textContent;
  its.wait = ms => t.mock.timers.tick(ms);
  its.hide = hidden => { doc.hidden = hidden; doc.dispatchEvent(new Event('visibilitychange')); };
  // One turn of the browser: a hidden page gets none. The count says what was drawn in it.
  its.draw = () => {
    const before = its.shown.frames;
    if (!doc.hidden) {
      const turn = [...due.values()];
      due.clear();
      now += 16;
      for (const f of turn) f(now);
    }
    return its.shown.frames-before;
  };
  its.queued = () => due.size;
  its.stage = stage(n => its.picked.push(n), () => {});
  its.stage.show(first, false, 1);
  assert.equal(its.draw(), 1, 'the scene is drawn to begin with');
  return its;
}

test('a context that comes back in time is drawn on again, on the same canvas', t => {
  const p = page(t), canvas = p.shown;
  canvas.lose();
  assert.equal(p.status(), 'Restoring…');
  assert.equal(p.draw(), 0);
  p.wait(RESTORE_WAIT_MS-1);
  canvas.restore();
  assert.equal(p.status(), 'WebGL 2');
  assert.equal(p.draw(), 1);
  p.wait(10*RESTORE_WAIT_MS);
  assert.equal(p.shown, canvas, 'the wait ended with the context');
  assert.equal(p.canvases.length, 1);
});

test('a context that never comes back gives way to a fresh canvas', t => {
  const p = page(t), old = p.shown;
  old.lose();
  p.wait(RESTORE_WAIT_MS-1);
  assert.equal(p.shown, old);
  p.wait(1);
  assert.notEqual(p.shown, old);
  assert.equal(p.shown.kind, 'webgl2');
  assert.equal(p.status(), 'WebGL 2');
  assert.equal(p.draw(), 1);
  p.stage.show(second, false, 1);
  assert.equal(p.draw(), 1, 'and it goes on');
  p.wait(10*RESTORE_WAIT_MS);
  assert.equal(p.canvases.length, 2);
});

test('the wait counts only while the tab is in view', t => {
  const p = page(t), old = p.shown;
  p.hide(true);
  old.lose();
  p.wait(100*RESTORE_WAIT_MS);
  assert.equal(p.shown, old, 'a hidden tab makes no canvas');
  p.hide(false);
  p.wait(RESTORE_WAIT_MS-1);
  p.hide(true);
  p.wait(100*RESTORE_WAIT_MS);
  assert.equal(p.shown, old, 'hiding it again stops the wait');
  p.hide(false);
  p.wait(RESTORE_WAIT_MS-1);
  assert.equal(p.shown, old, 'which starts anew');
  p.wait(1);
  assert.notEqual(p.shown, old);
  assert.equal(p.draw(), 1);
});

test('a context restored in a hidden tab needs no fresh canvas', t => {
  const p = page(t), canvas = p.shown;
  p.hide(true);
  canvas.lose();
  canvas.restore();
  assert.equal(p.draw(), 0);
  p.hide(false);
  assert.equal(p.draw(), 1);
  p.wait(10*RESTORE_WAIT_MS);
  assert.equal(p.canvases.length, 1);
});

test('a context that comes back after the fresh canvas is let go and changes nothing', t => {
  const p = page(t), old = p.shown;
  old.lose();
  p.wait(RESTORE_WAIT_MS);
  const fresh = p.shown;
  p.draw();
  old.restore();
  assert.ok(old.lost, 'its context is freed');
  assert.ok(!old.restorable, 'for good');
  assert.equal(p.status(), 'WebGL 2');
  p.wait(10*RESTORE_WAIT_MS);
  assert.equal(p.shown, fresh);
  assert.equal(p.canvases.length, 2);
  assert.equal(p.draw(), 1, 'the scene moves on');
  assert.equal(old.frames, 1, 'nothing is drawn where nobody looks');
});

test('without a new WebGL context the flat canvas draws the scene', t => {
  const p = page(t), old = p.shown;
  old.lose();
  p.webgl = false;
  p.wait(RESTORE_WAIT_MS);
  assert.equal(p.shown.kind, '2d');
  assert.equal(p.status(), 'Canvas 2D');
  assert.equal(p.draw(), 1);
  p.stage.show(second, false, 1);
  assert.equal(p.draw(), 1, 'the next step too');
  p.webgl = true;
  old.restore();
  p.wait(10*RESTORE_WAIT_MS);
  assert.equal(p.status(), 'Canvas 2D', 'a late return does not disturb it');
});

test('a second loss for good in one visit ends on the flat canvas, another visit tries WebGL again', t => {
  const p = page(t);
  p.shown.lose();
  p.wait(RESTORE_WAIT_MS);
  p.hide(true);
  p.shown.lose();
  p.hide(false);
  p.wait(RESTORE_WAIT_MS);
  assert.equal(p.status(), 'WebGL 2', 'a new visit');
  p.shown.lose();
  assert.equal(p.status(), 'Restoring…');
  p.wait(RESTORE_WAIT_MS);
  assert.equal(p.status(), 'Canvas 2D', 'the same visit');
  assert.equal(p.draw(), 1);
});

test('drawing code that cannot start frees its context, and that loss does not blank the flat canvas', t => {
  const p = page(t), old = p.shown;
  old.lose();
  p.broken = true;
  old.restore();
  assert.ok(old.lost, 'the context is freed');
  assert.equal(p.status(), 'Canvas 2D');
  assert.equal(p.draw(), 1);
  p.wait(10*RESTORE_WAIT_MS);
  assert.equal(p.canvases.length, 2);
});

test('a paused scene is drawn once on the fresh canvas and then rests', t => {
  const p = page(t);
  p.stage.pause(true);
  while (p.queued()) p.draw();
  p.shown.lose();
  p.wait(RESTORE_WAIT_MS);
  assert.equal(p.draw(), 1);
  assert.equal(p.queued(), 0, 'no frame is asked for');
  assert.equal(p.draw(), 0);
});

test('the fresh canvas takes the pointer, and a drag begun on the old one is over', t => {
  const p = page(t), old = p.shown;
  const send = (to, type, id, x) => to.dispatchEvent(Object.assign(new Event(type),
    {button:0, pointerId:id, clientX:x, clientY:300, deltaY:0}));
  send(old, 'pointerdown', 1, 450);
  old.lose();
  p.wait(RESTORE_WAIT_MS);
  p.draw();
  send(old, 'pointerup', 1, 450);
  assert.deepEqual(p.picked, [], 'the old canvas is deaf');
  send(p.shown, 'pointerup', 1, 450);
  assert.deepEqual(p.picked, [], 'the fresh canvas did not receive the press');
  send(p.shown, 'pointerdown', 1, 450);
  send(p.shown, 'pointerup', 1, 450);
  assert.equal(p.picked.length, 1, 'a new press at the same spot selects a layer');
});


test('chip picking reports the same individual units before and after canvas replacement', t => {
  const p = page(t);
  p.stage.show(first, true, { bank: 2, unit: 5 });
  p.draw();
  const cam = camera(900, 600, .43, .69, 1, true);
  const { blocks } = board(2, 5);
  const click = unit => {
    const block = blocks.find(b => b.id === 2 && b.unitIndex === unit);
    const [clientX, clientY] = cam.project(block.c);
    for (const type of ['pointerdown', 'pointerup']) {
      p.shown.dispatchEvent(Object.assign(new Event(type), { button: 0, pointerId: 1, clientX, clientY }));
    }
  };
  click(5);
  p.shown.lose();
  p.webgl = false;
  p.wait(RESTORE_WAIT_MS);
  assert.equal(p.status(), 'Canvas 2D');
  p.draw();
  click(17);
  assert.deepEqual(p.picked, [{ bank: 2, unit: 5 }, { bank: 2, unit: 17 }]);
});
