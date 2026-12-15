// Runs inside the browser via the existing DevTools pipe. Count retired
// WebGL frames independently of the animation callback rate. This measures
// renderer progress, including driver delays, without a blocking readback.
export async function measureObservatory() {
  const element = id => document.getElementById(id);
  const gl = element('universe').getContext('webgl2');
  if (!gl || element('renderer').dataset.mode !== 'WebGL 2') throw new Error('WebGL 2 required');
  const ext = gl.getExtension('WEBGL_debug_renderer_info');
  const device = gl.getParameter(ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER);
  const wait = ms => new Promise(resolve => setTimeout(resolve, ms));
  const pending = new Set();
  let completed = 0, maxPending = 0, failed = 0;
  const submit = gl.fenceSync, retire = gl.deleteSync;
  gl.fenceSync = function (...args) {
    const fence = submit.apply(this,args);
    if (fence) pending.add(fence);
    maxPending = Math.max(maxPending,pending.size);
    return fence;
  };
  gl.deleteSync = function (fence) {
    if (pending.delete(fence)) {
      const state = this.clientWaitSync(fence,0,0);
      if (state === this.ALREADY_SIGNALED || state === this.CONDITION_SATISFIED) completed++;
      else failed++;
    }
    retire.call(this,fence);
  };
  const modes = {};
  async function sample(name) {
    const before = completed;
    const start = performance.now();
    await wait(3500);
    const fps = (completed-before)*1000/(performance.now()-start);
    modes[name] = { fps: +fps.toFixed(2), size: [gl.drawingBufferWidth, gl.drawingBufferHeight] };
    if (!fps || failed || maxPending > 3 || gl.isContextLost() || gl.getError() !== gl.NO_ERROR) {
      throw new Error('Frame delivery failed in '+name+' on '+device);
    }
  }
  function choose(id, value) {
    const menu = element(id);
    menu.value = value;
    menu.dispatchEvent(new Event('change'));
  }
  try {
    choose('run','moe-replay');
    choose('speed','0');
    if (element('pause').getAttribute('aria-label') === 'Play') element('pause').click();
    await wait(2000);
    await sample('flow');
    element('orbit').click();
    await sample('orbit');
    element('reset').click();
    element('chip').click();
    await wait(700);
    await sample('board');
    element('flow').click();
    choose('run','dense-replay');
    await wait(700);
    await sample('dense');
    element('pause').click();
    const i = +element('scrub').value;
    if (+element('step').textContent !== i+1) throw new Error('Pause missed the playhead');
    return {device, modes, maxPending};
  } finally {
    gl.fenceSync = submit;
    gl.deleteSync = retire;
  }
}
