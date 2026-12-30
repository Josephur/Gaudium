// Draws the observatory with WebGL.
import * as shader from './shaders.js';
import { at, buses } from './geometry.js';
import { bf16, cellBytes, clamp, expertCount, sheetLevels, topCells } from './trace.js';

function compile(gl, vertex, fragment) {
  const p = gl.createProgram();
  const parts = [vertex,fragment].map((source, i) => {
    const s = gl.createShader(i ? gl.FRAGMENT_SHADER : gl.VERTEX_SHADER);
    gl.shaderSource(s, source);
    gl.compileShader(s);
    gl.attachShader(p, s);
    return s;
  });
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) {
    throw new Error(parts.map(s => gl.getShaderInfoLog(s)).join(' ') + gl.getProgramInfoLog(p));
  }
  for (const s of parts) gl.deleteShader(s);
  const locations = Object.create(null);
  for (let i = 0; i < gl.getProgramParameter(p,gl.ACTIVE_UNIFORMS); i++) {
    const {name} = gl.getActiveUniform(p, i);
    locations[name.split('[')[0]] = gl.getUniformLocation(p, name);
  }
  return () => { gl.useProgram(p); return locations; };
}

function target(gl, w, h) {
  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA8, w, h);
  const fb = gl.createFramebuffer();
  gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
  if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) {
    throw new Error('Could not allocate scene textures');
  }
  return {tex, fb, w, h};
}

function gridDims(n) {
  const cols = n % 16 === 0 && n <= 256 ? 16 : Math.ceil(Math.sqrt(Math.max(1, n)));
  return [cols, Math.ceil(Math.max(1, n) / cols)];
}

function activeLayerCells(f, layer, bytes) {
  const ids = f.routes?.[layer];
  if (ids) {
    const [cols, rows] = gridDims(expertCount(f));
    const len = Math.min(ids.length, 16);
    const out = [];
    for (let i = 0; i < len; i++) {
      out.push({ col: ids[i] % cols, row: Math.floor(ids[i] / cols), cols, rows, intensity: .96, warn: false });
    }
    return out;
  }
  if (bytes && f.cells) {
    const count = f.cells.count;
    const [cols, rows] = gridDims(count);
    const top = topCells(bytes, layer * count, count, 8);
    const peak = top[0]?.v || 1;
    return top.map(({ id, v }) => ({
      col: id % cols,
      row: Math.floor(id / cols),
      cols,
      rows,
      intensity: v >= 255 ? 1 : Math.min(1, .42 + .58 * (v / peak)),
      warn: v >= 255,
    }));
  }
  return null;
}

// Without experts or cells the layers glow as whole sheets, by their recorded peaks.
function fillLayerSheets(scene, f, out) {
  const levels = scene.chip ? null : sheetLevels(f);
  if (!levels) return 0;
  scene.faces.forEach((p, n) => {
    const level = levels[p.id], warn = level == null;
    out.set(p.c, n * 16); out.set(p.u, n * 16 + 3); out.set(p.v, n * 16 + 6);
    out.set(warn ? [1, .46, .14] : p.color, n * 16 + 9);
    out.set([7, +p.selected, warn ? 1 : level, p.t], n * 16 + 12);
  });
  return scene.faces.length;
}

function fillLayerSquares(scene, f, out) {
  if (!f || f.sample !== 'ok' || scene.chip) return 0;
  const bytes = cellBytes(f);
  if (!f.routes && !(bytes && f.cells)) return 0;
  const maxSlots = out.length / 16;
  let count = 0;
  for (const p of scene.faces) {
    const list = activeLayerCells(f, p.id, bytes);
    if (!list) continue;
    const padU = .84, padV = .86;
    const scale = p.selected ? .94 : .86;
    const uLen = Math.hypot(p.u[0], p.u[1], p.u[2]);
    const vLen = Math.max(1e-4, Math.hypot(p.v[0], p.v[1], p.v[2]));
    for (const item of list) {
      if (count >= maxSlots) return count;
      const cx = (((item.col + .5) / item.cols) * 2 - 1) * padU;
      const cy = (1 - ((item.row + .5) / item.rows) * 2) * padV;
      const hu = (padU / item.cols) * scale;
      const hv = Math.min((padV / item.rows) * scale, hu * (uLen / vLen) * 1.28);
      const center = at(p, cx, cy);
      const i = count++ * 16;
      out[i] = center[0]; out[i + 1] = center[1]; out[i + 2] = center[2];
      out[i + 3] = p.u[0] * hu; out[i + 4] = p.u[1] * hu; out[i + 5] = p.u[2] * hu;
      out[i + 6] = p.v[0] * hv; out[i + 7] = p.v[1] * hv; out[i + 8] = p.v[2] * hv;
      if (item.warn) {
        out[i + 9] = 1; out[i + 10] = .46; out[i + 11] = .14;
      } else if (p.selected) {
        out[i + 9] = .06; out[i + 10] = 1; out[i + 11] = .9;
      } else {
        out[i + 9] = p.color[0] * .45 + .08;
        out[i + 10] = p.color[1] * .45 + .52;
        out[i + 11] = p.color[2] * .45 + .54;
      }
      out[i + 12] = 6;
      out[i + 13] = p.selected ? 1 : 0;
      out[i + 14] = item.intensity;
      out[i + 15] = p.t ?? 0;
    }
  }
  return count;
}

function lights(f, layer, array) {
  const ids = f.routes?.[layer];
  if (ids) {
    const n = expertCount(f);
    const cols = n % 16 === 0 && n <= 256 ? 16 : Math.ceil(Math.sqrt(n));
    const rows = Math.ceil(n / cols);
    const len = Math.min(ids.length, 16);
    for (let i = 0; i < len; i++) {
      array[i*3] = ((ids[i] % cols) - (cols - 1) / 2) / (cols / 2);
      array[i*3+1] = ((rows - 1) / 2 - Math.floor(ids[i] / cols)) / (rows / 2);
      array[i*3+2] = .94;
    }
    return len;
  }
  const bytes = cellBytes(f);
  if (bytes && f.cells) {
    const count = f.cells.count;
    const cols = count % 16 === 0 && count <= 256 ? 16 : Math.ceil(Math.sqrt(count));
    const rows = Math.ceil(count / cols);
    const top = topCells(bytes, layer * count, count, 8);
    const peak = top[0]?.v || 1;
    for (let i = 0; i < top.length; i++) {
      const { id, v } = top[i];
      array[i*3] = ((id % cols) - (cols - 1) / 2) / (cols / 2);
      array[i*3+1] = ((rows - 1) / 2 - Math.floor(id / cols)) / (rows / 2);
      array[i*3+2] = v >= 255 ? 0 : Math.min(1, .35 + .62 * (v / peak));
    }
    return top.length;
  }
  const row = f.bf16_peaks?.[layer] ?? [];
  const len = Math.min(row.length, 16);
  // Like the sheet, the marks leave out the rows that were not committed.
  const count = Math.min(len, f.committed);
  for (let i = 0; i < count; i++) {
    const y = bf16(row[i]);
    array[i*3] = -.45 + i%2*.36;
    array[i*3+1] = 1. - (2*i+1)/len;
    array[i*3+2] = y == null ? 0 : Math.min(1, .24 + Math.log2(1+y)/5);
  }
  return count;
}

// The scene is one instanced draw, plus cached beams and two downsampled
// bloom passes. Scrubbing only changes the small mark buffer and uniforms.
export function gpu(canvas) {
  const gl = canvas.getContext('webgl2', {
    premultipliedAlpha: true, alpha: true, antialias: false, depth: false,
    stencil: false, preserveDrawingBuffer: false, powerPreference: 'high-performance',
  });
  if (!gl) throw new Error('WebGL 2 unavailable');
  const ext = gl.getExtension('WEBGL_debug_renderer_info');
  const device = gl.getParameter(ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER);
  const software = /swiftshader|llvmpipe|software|lavapipe|basic render/i.test(device);
  const limit = gl.getParameter(gl.MAX_TEXTURE_SIZE);
  const ground = compile(gl, shader.screen, shader.floor);
  const glass = compile(gl, shader.window, shader.glass);
  const beam = compile(gl, shader.beam, shader.thread);
  const sparks = compile(gl, shader.spark, shader.mote);
  const cellPanel = compile(gl, shader.window, shader.cellGlow);
  const chipPanel = compile(gl, shader.window, shader.chipGlow);
  const chipLink = compile(gl, shader.chipBus, shader.thread);
  const blur = compile(gl, shader.screen, shader.blur);
  const blend = compile(gl, shader.screen, shader.compose);
  function makeVao() {
    const v = gl.createVertexArray();
    const b = gl.createBuffer();
    gl.bindVertexArray(v);
    gl.bindBuffer(gl.ARRAY_BUFFER, b);
    for (let i = 0; i < 5; i++) {
      gl.enableVertexAttribArray(i);
      gl.vertexAttribPointer(i, i === 4 ? 4 : 3, gl.FLOAT, false, 64, i*12);
      gl.vertexAttribDivisor(i, 1);
    }
    gl.bindVertexArray(null);
    return [v, b];
  }
  const [vao, buf] = makeVao();
  const [chipVao, chipBuf] = makeVao();
  const [cellVao, cellBuf] = makeVao();
  const instances = new Float32Array(256*16);
  const chipInstances = new Float32Array(64*16);
  const cellInstances = new Float32Array(1024*16);
  const marks = new Float32Array(16*3);
  let cellCount = 0, squares = false;
  let cellFrame;
  const unitState = new Float32Array(5*4);
  const coreLevel = new Float32Array(24);
  const busA = new Float32Array(buses.length*4);
  const busB = new Float32Array(buses.length*4);
  buses.forEach((b, i) => {
    busA.set([...b.a, b.bank], i*4);
    busB.set([...b.b, b.dir], i*4);
  });
  let chipCount = 0;
  let image, temp, bloom, density;
  gl.blendFunc(gl.ONE,gl.ONE_MINUS_SRC_ALPHA);
  function size(cam, ratio) {
    density = Math.min(ratio,limit/Math.max(cam.w,cam.h));
    const w = Math.max(1, Math.round(cam.w*density)), h = Math.max(1,Math.round(cam.h*density));
    if (image && w === image.w && h === image.h) return;
    for (const t of [image,temp,bloom]) if (t) {
      gl.deleteTexture(t.tex); gl.deleteFramebuffer(t.fb);
    }
    canvas.width = w;
    canvas.height = h;
    const div = Math.max(3, Math.round(density*4));
    image = target(gl,w,h);
    temp = target(gl,Math.ceil(w/div),Math.ceil(h/div));
    bloom = target(gl,temp.w,temp.h);
  }
  function bind(t) {
    gl.bindFramebuffer(gl.FRAMEBUFFER, t?.fb ?? null);
    gl.viewport(0,0,t?.w ?? image.w,t?.h ?? image.h);
  }
  function texture(unit, t) {
    gl.activeTexture(gl.TEXTURE0 + unit);
    gl.bindTexture(gl.TEXTURE_2D,t.tex);
  }
  function camera(u, cam) {
    gl.uniformMatrix3fv(u.axes,false,cam.matrix);
    gl.uniform4f(u.lens,cam.w,cam.h,cam.scale,cam.y);
    gl.uniform1f(u.distanceToEye,cam.distance);
    gl.uniform1f(u.density,density);
  }
  function path(u, scene, time) {
    const { selected: p, lanes, committed } = scene;
    gl.uniform1f(u.time,time);
    gl.uniform1f(u.lanes,lanes);
    gl.uniform1f(u.committed,committed);
    gl.uniform3f(u.anchor,p.u[0]*.78,0,p.u[2]*.78);
    gl.uniform1f(u.height,p.v[1]);
    gl.uniform1f(u.selected,p.t);
  }
  function panels(scene, cam) {
    let count = 0;
    function put(c, u, v, p, material) {
      const i = count++ * 16;
      instances.set(c,i); instances.set(u,i+3);
      instances.set(v,i+6); instances.set(p.color,i+9);
      instances[i+12] = material;
      instances[i+13] = +p.selected;
      instances[i+14] = p.end ? 1 : 0;
      instances[i+15] = p.t ?? 0;
    }
    if (!scene.chip) for (const p of scene.faces) {
      const c = at(p,0,-1);
      c[1] -= .66;
      put(c,[p.u[0]*1.65,0,p.u[2]*1.65],[0,.66,0],p,1);
    }
    // The board's backplane precedes its packages. Draw the chosen wafer
    // last so a narrow viewing angle cannot hide the selection.
    const sorted = scene.faces.slice().sort((a,b) => {
      if (scene.chip) {
        if ((a.id < 0) !== (b.id < 0)) return a.id < 0 ? -1 : 1;
      } else if (a.selected !== b.selected) return a.selected ? 1 : -1;
      return cam.depth(a.c)-cam.depth(b.c);
    });
    for (const p of sorted) {
      put(p.c,p.u,p.v,p,p.material);
      // A wafer seen edge-on still has a luminous edge. The vertex shader
      // clips this thin strip once the face covers enough pixels.
      if (!scene.chip) put(p.c,p.u,p.v,p,5);
    }
    const u = glass();
    gl.uniform1f(u.clarity,Math.min(1, .18 + cam.scale/114) * clamp(1 - (scene.faces.length - 40)*.00875,.79,1));
    camera(u,cam);
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER,instances,gl.DYNAMIC_DRAW,0,count*16);
    gl.drawArraysInstanced(gl.TRIANGLE_STRIP,0,4,count);
    gl.bindVertexArray(null);
    if (scene.chip && scene.blocks) {
      chipCount = scene.blocks.length;
      const ordered = scene.blocks.slice().sort((a,b) => cam.depth(a.c)-cam.depth(b.c));
      ordered.forEach((p, idx) => {
        const i = idx * 16;
        chipInstances.set(p.c, i); chipInstances.set(p.u, i+3);
        chipInstances.set(p.v, i+6); chipInstances.set(p.color, i+9);
        chipInstances[i+12] = 4;
        chipInstances[i+13] = +p.selected;
        chipInstances[i+14] = p.unitIndex ?? 0;
        chipInstances[i+15] = p.id;
      });
      gl.bindBuffer(gl.ARRAY_BUFFER, chipBuf);
      gl.bufferData(gl.ARRAY_BUFFER, chipInstances, gl.DYNAMIC_DRAW, 0, chipCount*16);
    }
  }
  function cache(scene,cam) {
    bind(image);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.enable(gl.BLEND);
    const g = ground();
    gl.uniform1f(g.aspect,cam.w/cam.h);
    gl.uniform1f(g.horizon,scene.chip ? .43 : .49);
    gl.drawArrays(gl.TRIANGLES,0,3);
    panels(scene,cam);
    if (!scene.chip && scene.lanes) {
      const u = beam();
      camera(u,cam);
      path(u,scene,0);
      // Keep a faint common filament for every row. Only the dynamic
      // lights emphasize committed rows. No recache on acceptance changes.
      gl.uniform1f(u.committed,scene.lanes === 16 ? 0 : scene.lanes);
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP,0,514,scene.lanes);
    }
    gl.disable(gl.BLEND);
    const u = blur();
    bind(temp);
    texture(0,image);
    gl.uniform2f(u.stride,1/temp.w,0);
    gl.drawArrays(gl.TRIANGLES,0,3);
    bind(bloom);
    texture(0,temp);
    gl.uniform2f(u.stride,0,1/temp.h);
    gl.drawArrays(gl.TRIANGLES,0,3);
  }
  function render(scene, cam, f, time, ratio, dirty) {
    if (gl.isContextLost()) return;
    if (dirty || !image) {
      size(cam,ratio);
      cache(scene,cam);
    }
    bind(null);
    const u = blend();
    texture(1,bloom);
    texture(0,image);
    gl.uniform1i(u.bloom,1);
    gl.drawArrays(gl.TRIANGLES,0,3);
    if (!scene.chip && !scene.lanes) return;
    gl.enable(gl.BLEND);
    if (scene.chip) {
      const state = scene.chipDisplay;
      for (let i = 0; i < 5; i++) {
        const b = state?.banks[i];
        unitState[i*4] = b ? b.level : (i === 0 ? .72 : .4);
        unitState[i*4+1] = b ? b.secondary : 0;
        unitState[i*4+2] = b ? b.warn : 0;
        unitState[i*4+3] = b ? b.flow : (i === 0 ? .72 : .4);
      }
      if (state?.coreLevels) coreLevel.set(state.coreLevels);
      else coreLevel.fill(1);
      const cl = chipLink();
      camera(cl, cam);
      gl.uniform4fv(cl.busA, busA);
      gl.uniform4fv(cl.busB, busB);
      gl.uniform4fv(cl.unitState, unitState);
      gl.uniform1f(cl.time, time);
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 64, buses.length);
      const cp = chipPanel();
      camera(cp, cam);
      gl.uniform1f(cp.time, time);
      gl.uniform4fv(cp.unitState, unitState);
      gl.uniform1fv(cp.coreLevel, coreLevel);
      gl.bindVertexArray(chipVao);
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, chipCount);
      gl.bindVertexArray(null);
      const s = sparks();
      camera(s, cam);
      gl.uniform1f(s.time, time);
      gl.uniform4fv(s.unitState, unitState);
      gl.uniform3fv(s.focusPoint, scene.beacon.c);
      gl.uniform1i(s.kind, 4);
      gl.drawArrays(gl.POINTS, 0, 1);
      gl.uniform4fv(s.busA, busA);
      gl.uniform4fv(s.busB, busB);
      gl.uniform1i(s.kind, 5);
      gl.drawArraysInstanced(gl.POINTS, 0, software ? 6 : 10, buses.length);
    } else {
      // By the record itself: another capture can have the same run and step.
      if (dirty || f !== cellFrame) {
        cellFrame = f;
        cellCount = fillLayerSquares(scene, f, cellInstances);
        squares = cellCount > 0;
        if (!squares) cellCount = fillLayerSheets(scene, f, cellInstances);
        if (cellCount > 0) {
          gl.bindBuffer(gl.ARRAY_BUFFER, cellBuf);
          gl.bufferData(gl.ARRAY_BUFFER, cellInstances, gl.DYNAMIC_DRAW, 0, cellCount * 16);
        }
      }
      if (cellCount > 0) {
        const cp = cellPanel();
        camera(cp, cam);
        gl.uniform1f(cp.time, time);
        gl.bindVertexArray(cellVao);
        gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, cellCount);
        gl.bindVertexArray(null);
      }
      const s = sparks(), p = scene.selected;
      camera(s,cam);
      path(s,scene,time);
      gl.uniform1i(s.kind,0);
      gl.drawArraysInstanced(gl.POINTS,0,software ? 105 : 163,scene.lanes);
      gl.uniform1i(s.kind,1);
      gl.drawArrays(gl.POINTS,0,scene.lanes);
      gl.uniform1i(s.kind,2);
      gl.drawArrays(gl.POINTS,0,2);
      if (!squares) {
        const length = lights(f,p.id,marks);
        gl.uniform1i(s.kind,3);
        gl.uniform3fv(s.marks,marks);
        gl.uniform3fv(s.focusPoint,p.c);
        gl.uniform3fv(s.basisU,p.u);
        gl.uniform3fv(s.basisV,p.v);
        gl.drawArrays(gl.POINTS,0,length);
      }
    }
    gl.disable(gl.BLEND);
  }
  // Bound render-ahead. During a slow camera move coalesce input into
  // the next frame instead of queueing increasingly stale poses. A zero
  // timeout only tests a fence from a previous browser frame.
  const fences = [];
  function ready() {
    if (fences.length < 3 || gl.isContextLost()) return true;
    const fence = fences[0];
    if (gl.clientWaitSync(fence,0,0) === gl.TIMEOUT_EXPIRED) return false;
    fences.shift();
    gl.deleteSync(fence);
    return true;
  }
  function submit(...args) {
    render(...args);
    const fence = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE,0);
    if (fence) fences.push(fence);
  }
  return { device, software, ready, render:submit, name: 'WebGL 2' };
}
