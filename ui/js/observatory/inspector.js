// The observatory's detail panel for the part a reader picked.
import { bankUnits, banks } from './geometry.js';
import { chipActivity, unitActivity, unitLevel } from './chip.js';
import {
  bf16, cellBytes, cellCoverage, cellValue, clamp, expertCount, layerCounts, layerPeaks, logRange, ms,
  routed, routeSlots, sampledRows, topCells,
} from './trace.js';

const $ = id => document.getElementById(id);
const number = n => n.toLocaleString('en-US');
function text(node, value) {
  const next = String(value);
  if (node && node.textContent !== next) node.textContent = next;
}
const label = (id, value) => text($(id), value);
const stats = `<dl class="stats"></dl>`;

function table(root, entries) {
  const list = root.querySelector('.stats');
  if (list.childElementCount !== entries.length) {
    list.replaceChildren(...entries.map(() => {
      const div = document.createElement('div');
      div.append(document.createElement('dt'), document.createElement('dd'));
      return div;
    }));
  }
  entries.forEach(([key, value], i) => {
    text(list.children[i].firstChild, key);
    text(list.children[i].lastChild, value ?? '—');
  });
}

// Luminance-monotonic ramp (deep navy -> indigo -> cyan -> near-white): readable for
// deuteranopia, protanopia, tritanopia and grayscale. Orange (#ff8238) marks nonfinite.
const ramp = [[15, 30, 65], [81, 67, 194], [14, 205, 217], [221, 255, 254]];
function color(value, top) {
  if (value == null) return '#ff8238';
  const t = Math.min(2.999, 3 * Math.log1p(value) / top);
  const n = Math.floor(t);
  const rgb = ramp[n].map((a, i) => Math.round(a + (ramp[n + 1][i] - a) * (t - n)));
  return 'rgb(' + rgb.join(',') + ')';
}
function cellRampColor(byte, lo, span) {
  if (byte === 0) return 'rgb(14,26,54)';
  if (byte >= 255) return '#ff8238';
  const norm = clamp((byte - lo) / span, 0, 1);
  const t = Math.min(2.999, 3 * norm);
  const n = Math.floor(t);
  const rgb = ramp[n].map((a, i) => Math.round(a + (ramp[n + 1][i] - a) * (t - n)));
  return 'rgb(' + rgb.join(',') + ')';
}

function gridShape(count) {
  const cols = count % 16 === 0 && count <= 256 ? 16 : Math.ceil(Math.sqrt(count));
  const rows = Math.ceil(count / cols);
  return { cols, rows };
}

function groupRange(id, count, hidden) {
  const start = Math.floor((id * hidden) / count);
  const end = Math.floor(((id + 1) * hidden) / count) - 1;
  return start === end ? `ch ${start}` : `ch ${start}–${end}`;
}

function groupCaption(cells) {
  const exact = cells.hidden % cells.count === 0;
  const per = exact ? number(cells.hidden / cells.count) : `${Math.floor(cells.hidden / cells.count)}–${Math.ceil(cells.hidden / cells.count)}`;
  return `${number(cells.count)} groups of ${per} channels (${number(cells.hidden)} total), strongest |BF16| of each · committed row ${cells.row + 1}`;
}

// Reusable all-layers firing canvas: shows every decoder layer of the current step at once
// (routed experts across all layers, dense 256-cell channel map across all layers, or compact
// layer tiles from bf16_peaks when cell data is absent). Clicking any layer selects it.
function allLayersView(canvas, labelEl, pick) {
  const ctx = canvas.getContext('2d');
  let state = null;

  function paint() {
    if (!state) return;
    const { f, layer } = state;
    const r = canvas.getBoundingClientRect();
    if (!r.width || !r.height) return;
    const d = Math.min(2, devicePixelRatio || 1);
    const pw = Math.round(r.width * d), ph = Math.round(r.height * d);
    if (canvas.width !== pw || canvas.height !== ph) {
      canvas.width = pw;
      canvas.height = ph;
    }
    ctx.setTransform(d, 0, 0, d, 0, 0);
    ctx.fillStyle = '#040c20';
    ctx.fillRect(0, 0, r.width, r.height);

    if (f.routes) {
      const experts = expertCount(f);
      const rowH = r.height / f.layers;
      const colW = r.width / experts;
      for (let l = 0; l < f.layers; l++) {
        if (l % 2 === 1) {
          ctx.fillStyle = 'rgba(20,40,80,0.22)';
          ctx.fillRect(0, l * rowH, r.width, rowH);
        }
        const ids = f.routes[l];
        const sel = l === layer;
        ctx.fillStyle = sel ? '#b8fff9' : '#38f9e2';
        for (let j = 0; j < ids.length; j++) {
          const x = ids[j] * colW;
          const w = Math.max(colW, 2.2);
          ctx.fillRect(x, l * rowH, w, Math.max(rowH * 0.92, 1.2));
        }
      }
      ctx.strokeStyle = '#cefbff';
      ctx.lineWidth = 1;
      ctx.strokeRect(0.5, layer * rowH + 0.5, r.width - 1, Math.max(rowH - 1, 1.5));
      ctx.fillStyle = '#5fffee';
      ctx.fillRect(0, layer * rowH, 3, Math.max(rowH, 2));
      return;
    }

    const bytes = cellBytes(f);
    if (bytes && f.cells) {
      const { count } = f.cells;
      let lo = 254, hi = 1;
      for (let i = 0; i < bytes.length; i++) {
        const b = bytes[i];
        if (b > 0 && b < 255) {
          if (b < lo) lo = b;
          if (b > hi) hi = b;
        }
      }
      const span = Math.max(8, hi - lo);
      // Render exact pixel map via offscreen ImageData when dense (crisp, fast, zero blur).
      const img = ctx.createImageData(count, f.layers);
      const px = img.data;
      for (let i = 0; i < bytes.length; i++) {
        const b = bytes[i];
        let cr, cg, cb;
        if (b === 0) {
          cr = 8; cg = 17; cb = 38;
        } else if (b >= 255) {
          cr = 255; cg = 130; cb = 56;
        } else {
          const norm = clamp((b - lo) / span, 0, 1);
          const t = Math.min(2.999, 3 * norm);
          const n = Math.floor(t);
          const a = ramp[n], e = ramp[n + 1], f0 = t - n;
          cr = Math.round(a[0] + (e[0] - a[0]) * f0);
          cg = Math.round(a[1] + (e[1] - a[1]) * f0);
          cb = Math.round(a[2] + (e[2] - a[2]) * f0);
        }
        const o = i * 4;
        px[o] = cr; px[o + 1] = cg; px[o + 2] = cb; px[o + 3] = 255;
      }
      if (!allLayersView.off) allLayersView.off = document.createElement('canvas');
      const off = allLayersView.off;
      if (off.width !== count || off.height !== f.layers) {
        off.width = count;
        off.height = f.layers;
      }
      off.getContext('2d').putImageData(img, 0, 0);
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(off, 0, 0, r.width, r.height);
      const rowH = r.height / f.layers;
      ctx.strokeStyle = '#cefbff';
      ctx.lineWidth = 1;
      ctx.strokeRect(0.5, layer * rowH + 0.5, r.width - 1, Math.max(rowH - 1, 1.5));
      ctx.fillStyle = '#5fffee';
      ctx.fillRect(0, layer * rowH, 3, Math.max(rowH, 2));
      return;
    }

    if (f.bf16_peaks) {
      // Compact tile grid of all layers from committed bf16_peaks (no invented cells).
      const cols = Math.ceil(Math.sqrt(f.layers));
      const rows = Math.ceil(f.layers / cols);
      const peaks = layerPeaks(f), range = logRange(peaks);
      const gap = 2;
      const tw = (r.width - gap * (cols + 1)) / cols;
      const th = (r.height - gap * (rows + 1)) / rows;
      for (let l = 0; l < f.layers; l++) {
        const c = l % cols, rr = Math.floor(l / cols);
        const x = gap + c * (tw + gap), y = gap + rr * (th + gap);
        ctx.fillStyle = color(peaks[l], range);
        ctx.fillRect(x, y, tw, th);
        if (l === layer) {
          ctx.strokeStyle = '#ffffff';
          ctx.lineWidth = 1.5;
          ctx.strokeRect(x + 0.5, y + 0.5, tw - 1, th - 1);
        }
      }
      return;
    }

    ctx.fillStyle = '#738bb0';
    ctx.font = '11px ui-monospace, monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText('No layer sample on this step', r.width / 2, r.height / 2);
  }

  function layerFromPoint(e) {
    if (!state) return null;
    const { f } = state;
    const r = canvas.getBoundingClientRect();
    const x = clamp(e.clientX - r.left, 0, r.width - 0.01);
    const y = clamp(e.clientY - r.top, 0, r.height - 0.01);
    if (f.routes || f.cells) {
      return clamp(Math.floor((y * f.layers) / r.height), 0, f.layers - 1);
    }
    if (f.bf16_peaks) {
      const cols = Math.ceil(Math.sqrt(f.layers));
      const rows = Math.ceil(f.layers / cols);
      const c = clamp(Math.floor((x * cols) / r.width), 0, cols - 1);
      const rr = clamp(Math.floor((y * rows) / r.height), 0, rows - 1);
      const idx = rr * cols + c;
      return idx < f.layers ? idx : f.layers - 1;
    }
    return null;
  }

  canvas.onclick = e => {
    const l = layerFromPoint(e);
    if (l != null) pick(l);
  };
  canvas.onkeydown = e => {
    if (!state || !['ArrowUp', 'ArrowDown'].includes(e.key)) return;
    e.preventDefault();
    e.stopPropagation();
    const n = state.f.layers;
    pick((state.layer + n + (e.key === 'ArrowUp' ? -1 : 1)) % n);
  };
  const resize = new ResizeObserver(paint);
  resize.observe(canvas);

  return {
    update(f, layer) {
      state = { f, layer };
      if (f.routes) {
        text(labelEl, `${f.layers} × ${expertCount(f)} · L${layer}`);
      } else if (f.cells) {
        text(labelEl, `${f.layers} × ${f.cells.count} · L${layer}`);
      } else if (f.bf16_peaks) {
        text(labelEl, `${f.layers} layers · peak |BF16| · L${layer}`);
      } else {
        text(labelEl, `${f.layers} layers · ${f.sample}`);
      }
      paint();
    },
    dispose: () => resize.disconnect(),
  };
}

// Reusable Activation peaks heat map (used by dense models always, and by routed models
// whenever their frames also carry bf16_peaks).
function peaksSection(section, pick) {
  const heat = section.querySelector('.heat-canvas');
  const ctx = heat.getContext('2d');
  const labelEl = section.querySelector('.peaks-label');
  const maxEl = section.querySelector('.peaks-max');
  const rowEl = section.querySelector('.peaks-row');
  const commitEl = section.querySelector('.peaks-commit');
  let f, layer, row = 0, rows = 1, values, top, invalid = 0;

  function paint() {
    if (!f) return;
    const r = heat.getBoundingClientRect();
    if (!r.width || !r.height) return;
    const d = Math.min(2, devicePixelRatio || 1);
    if (heat.width !== Math.round(r.width * d) || heat.height !== Math.round(r.height * d)) {
      heat.width = Math.round(r.width * d);
      heat.height = Math.round(r.height * d);
    }
    ctx.setTransform(d, 0, 0, d, 0, 0);
    ctx.clearRect(0, 0, r.width, r.height);
    if (!values) return;
    const w = r.width / rows, h = r.height / f.layers;
    const range = Math.log1p(top) || 1;
    values.forEach((v, i) => v.forEach((n, j) => {
      ctx.globalAlpha = j < f.committed || n == null ? 1 : .34;
      ctx.fillStyle = color(n, range);
      ctx.fillRect(j * w, i * h, Math.max(1, w - 1), h * .94);
    }));
    ctx.globalAlpha = 1;
    ctx.strokeStyle = '#cefbff';
    ctx.lineWidth = 1;
    ctx.strokeRect(0, layer * h, r.width, h);
    ctx.strokeRect(row * w, 0, w, r.height);
    ctx.fillStyle = 'white';
    ctx.fillRect(row * w, layer * h, w, h);
  }

  let onSelect = null;
  function select() {
    text(rowEl, values ? (row + 1) + ' / ' + rows : '—');
    text(commitEl, values ? (row < f.committed ? 'Committed' : 'Uncommitted') : '');
    paint();
    onSelect?.();
  }

  const resize = new ResizeObserver(paint);
  resize.observe(heat);
  heat.onclick = e => {
    if (!values) return;
    const r = heat.getBoundingClientRect();
    row = clamp(Math.floor((e.clientX - r.left) * rows / r.width), 0, rows - 1);
    pick(clamp(Math.floor((e.clientY - r.top) * f.layers / r.height), 0, f.layers - 1));
    select();
  };
  heat.onkeydown = e => {
    if (!values || !['ArrowLeft', 'ArrowRight'].includes(e.key)) return;
    e.preventDefault();
    e.stopPropagation();
    row = clamp(row + (e.key === 'ArrowLeft' ? -1 : 1), 0, rows - 1);
    select();
  };

  return {
    update(frame, focus, cb) {
      f = frame;
      layer = focus;
      onSelect = cb;
      rows = sampledRows(f);
      row = clamp(row, 0, rows - 1);
      values = f.bf16_peaks?.map(v => v.map(bf16));
      const flat = values?.flat();
      invalid = flat?.filter(n => n == null).length ?? 0;
      top = flat ? Math.max(...flat.filter(n => n != null), 0) : 0;
      text(labelEl, values ? f.layers + ' × ' + rows + (rows < f.rows ? ' of ' + f.rows : '') : '—');
      text(maxEl, values ? Number(top.toPrecision(4)) : '—');
      select();
    },
    selectedPeak: () => (values ? values[layer]?.[row] : undefined),
    nonfinite: () => invalid,
    hasValues: () => !!values,
    dispose: () => resize.disconnect(),
  };
}

function peaksMarkup() {
  return `
    <div class="peaks-wrap">
      <div class="split"><h3>Activation peaks</h3><span class="peaks-label"></span></div>
      <canvas class="heat-canvas" id="heat" tabindex="0" aria-label="Activation per layer and candidate row. Use left and right to select a row."></canvas>
      <div class="cells-key"><span>0</span><i class="ramp"></i><span class="peaks-max"></span><span>log scale</span></div>
      <div class="slots"><h3>Row <span class="peaks-row"></span><small class="peaks-commit"></small></h3>
      <p class="note">Peak |BF16| over the first 16 channels. Dim columns are uncommitted rows. A model whose rows the reader cannot step shows its first row. Orange marks a nonfinite sample.</p></div>
    </div>`;
}

function routes(root, pick) {
  root.innerHTML = `
    <div class="specs"><span>MoE <strong id="moe-shape"></strong></span><span>Layers <strong id="depth"></strong></span><span>Row <strong id="position"></strong></span></div>
    <div class="all-layers-wrap">
      <div class="split"><h3>All layers</h3><span class="all-layers-label"></span></div>
      <canvas class="all-layers" tabindex="0" aria-label="All decoder layers expert firings. Click or use up and down to select a layer."></canvas>
    </div>
    <div class="split"><h3>Expert matrix</h3><span id="matrix-label"></span></div>
    <div class="matrix" role="group" aria-label="Expert IDs in row-major order"></div>
    <div class="cells-key"><span><i class="key"></i><span id="active-count"></span></span><span><i class="key dim"></i><span id="idle-count"></span></span></div>
    <div class="slots">
      <h3>Selected experts <small>Slot order</small></h3>
      <div class="experts"></div>
    </div>
    ${peaksMarkup()}${stats}`;
  const grid = root.querySelector('.matrix');
  const expertsBox = root.querySelector('.experts');
  const peaksWrap = root.querySelector('.peaks-wrap');
  const allLayers = allLayersView(
    root.querySelector('.all-layers'),
    root.querySelector('.all-layers-label'),
    pick,
  );
  const peaks = peaksSection(peaksWrap, pick);
  let cells = [], slots = [], builtExperts = 0, builtK = 0;
  let locked = null, hover = null, win, currentLayer, counts, last = [];

  function highlight() {
    const id = hover ?? locked;
    for (const el of root.querySelectorAll('.focus')) el.classList.remove('focus');
    const { cols, rows } = gridShape(builtExperts || 256);
    if (id == null || !counts || !cells[id]) {
      label('matrix-label', `${rows} × ${cols}`);
      return;
    }
    cells[id].classList.add('focus');
    const j = last.indexOf(id);
    if (j >= 0 && slots[j]) slots[j].classList.add('focus');
    label('matrix-label', `#${id} · ${counts.counts[id]}/${counts.sampled}`);
  }

  function makeButton(group, expert) {
    const b = document.createElement('button');
    b.onpointerenter = () => { hover = expert(); highlight(); };
    b.onpointerleave = b.onblur = () => { hover = null; highlight(); };
    b.onfocus = () => { hover = expert(); highlight(); };
    b.onclick = () => { locked = locked === expert() ? null : expert(); highlight(); };
    group.append(b);
    return b;
  }

  function buildGrid(numExperts, k) {
    if (builtExperts === numExperts && builtK === k) return;
    builtExperts = numExperts;
    builtK = k;
    locked = hover = null;
    last = [];
    const { cols, rows } = gridShape(numExperts);
    grid.style.gridTemplateColumns = `repeat(${cols + 1}, minmax(0, 1fr))`;
    grid.style.gridTemplateRows = `repeat(${rows + 1}, minmax(0, 1fr))`;
    grid.replaceChildren();
    cells = [];
    grid.append(document.createElement('span'));
    const axis = i => {
      const span = document.createElement('span');
      span.textContent = i;
      grid.append(span);
    };
    for (let j = 0; j < cols; j++) axis(j);
    for (let i = 0; i < numExperts; i++) {
      if (!(i % cols)) axis(i / cols);
      const b = makeButton(grid, () => i);
      b.className = 'cell';
      b.tabIndex = i ? -1 : 0;
      b.setAttribute('aria-label', 'Expert ' + i);
      b.setAttribute('aria-pressed', 'false');
      b.onkeydown = e => {
        const shift = { ArrowLeft: -1, ArrowRight: 1, ArrowDown: cols, ArrowUp: -cols }[e.key];
        if (!shift) return;
        e.preventDefault();
        e.stopPropagation();
        b.tabIndex = -1;
        const next = cells[clamp(i + shift, 0, numExperts - 1)];
        next.tabIndex = 0;
        next.focus();
      };
      cells.push(b);
    }
    expertsBox.style.gridTemplateColumns = `repeat(${Math.min(8, Math.max(1, k))}, minmax(0, 1fr))`;
    expertsBox.replaceChildren();
    slots = [];
    for (let i = 0; i < k; i++) slots.push(makeButton(expertsBox, () => last[i]));
  }

  const update = (data, index, layer) => {
    const f = data.frames[index], prev = data.frames[index - 1];
    const numExperts = expertCount(f);
    const k = routeSlots(f);
    buildGrid(numExperts, k);
    if (win !== data || layer !== currentLayer) {
      counts = layerCounts(data.frames, layer);
      win = data;
      currentLayer = layer;
    }
    const ids = f.routes?.[layer] ?? [];
    const before = prev?.step === f.step - 1 && prev.routes?.[layer];
    for (const id of last) if (!ids.includes(id) && cells[id]) {
      cells[id].classList.remove('on');
      cells[id].setAttribute('aria-pressed', 'false');
    }
    for (const id of ids) if (!last.includes(id) && cells[id]) {
      cells[id].classList.add('on');
      cells[id].setAttribute('aria-pressed', 'true');
    }
    last = ids;
    slots.forEach((b, i) => {
      b.disabled = !ids.length;
      text(b, ids[i] ?? '—');
      b.title = ids.length ? `Expert ${ids[i]} · ${counts.counts[ids[i]]} sampled steps in this layer` : '';
    });
    label('moe-shape', `${k} / ${numExperts}`);
    label('active-count', ids.length ? `Selected (${ids.length})` : 'Unavailable');
    label('idle-count', ids.length ? `Unselected (${numExperts - ids.length})` : 'No sample');
    label('position', number(f.position));
    label('depth', f.layers);
    allLayers.update(f, layer);
    const hasAnyPeaks = data.frames.some(fr => fr.bf16_peaks);
    peaksWrap.hidden = !hasAnyPeaks;
    if (hasAnyPeaks) peaks.update(f, layer, null);
    highlight();
    const rows = [
      ['Distinct in window', counts.sampled ? counts.distinct + ' / ' + numExperts : null],
      ['Reused from prior step', ids.length && before ? ids.filter(id => before.includes(id)).length + ' / ' + ids.length : null],
      ['NIC readback', f.sample_us ? f.sample_us + ' µs' : null],
      ['Step duration', ms(f.wall_us) + ' ms'],
    ];
    if (hasAnyPeaks && peaks.hasValues()) {
      const sp = peaks.selectedPeak();
      rows.splice(2, 0, ['Selected peak', sp == null ? 'Nonfinite' : Number(sp.toPrecision(5))]);
    }
    table(root, rows);
  };
  update.dispose = () => {
    allLayers.dispose();
    peaks.dispose();
  };
  return update;
}

function dense(root, pick) {
  root.innerHTML = `
    <div class="specs"><span>Dense <strong id="depth"></strong></span><span>Width <strong id="width"></strong></span><span>AL <strong id="al"></strong></span></div>
    <div class="all-layers-wrap">
      <div class="split"><h3>All layers</h3><span class="all-layers-label"></span></div>
      <canvas class="all-layers" tabindex="0" aria-label="All decoder layers activation overview. Click or use up and down to select a layer."></canvas>
    </div>
    <div class="cells-section" hidden>
      <div class="split"><h3>Channel activations</h3><span id="cell-label"></span></div>
      <div class="matrix cell-matrix" role="group" aria-label="Channel group peak activations in row-major order"></div>
      <div class="cells-key">
        <span><i class="key"></i>Top 8</span>
        <span>0</span><i class="ramp"></i><span id="cell-max"></span>
      </div>
      <p class="note cell-caption" id="cell-caption"></p>
      <div class="slots">
        <h3>Strongest groups <small id="cell-coverage"></small></h3>
        <div class="experts cell-top"></div>
      </div>
    </div>
    <p class="note cell-missing" hidden>No squares here: these steps were recorded without channel data. A server that can record it does so only while this page is open. In the scene each layer glows as a whole, by its strongest sampled value.</p>
    ${peaksMarkup()}${stats}`;

  const allLayers = allLayersView(
    root.querySelector('.all-layers'),
    root.querySelector('.all-layers-label'),
    pick,
  );
  const cellsSection = root.querySelector('.cells-section');
  const cellsMissing = root.querySelector('.cell-missing');
  const grid = root.querySelector('.cell-matrix');
  const topBox = root.querySelector('.cell-top');
  const peaksWrap = root.querySelector('.peaks-wrap');
  const peaks = peaksSection(peaksWrap, pick);

  let cellButtons = [], topButtons = [], builtCount = 0;
  let locked = null, hover = null, curFrame = null, curLayer = 0, curBytes = null, curTop = [];
  let curData = null;

  function highlightCell() {
    const id = hover ?? locked;
    for (const el of cellsSection.querySelectorAll('.focus')) el.classList.remove('focus');
    const c = curFrame?.cells;
    if (id == null || !c || !curBytes || !cellButtons[id]) {
      if (c) {
        const { cols, rows } = gridShape(c.count);
        label('cell-label', `${rows} × ${cols}`);
      } else {
        label('cell-label', '—');
      }
      return;
    }
    cellButtons[id].classList.add('focus');
    const j = curTop.findIndex(x => x.id === id);
    if (j >= 0 && topButtons[j]) topButtons[j].classList.add('focus');
    const byte = curBytes[curLayer * c.count + id];
    const val = cellValue(byte);
    const valText = val == null ? 'Nonfinite' : Number(val.toPrecision(4));
    label('cell-label', `#${id} · ${groupRange(id, c.count, c.hidden)} · ${valText}`);
  }

  function makeCellButton(group, getId) {
    const b = document.createElement('button');
    b.onpointerenter = () => { hover = getId(); highlightCell(); };
    b.onpointerleave = b.onblur = () => { hover = null; highlightCell(); };
    b.onfocus = () => { hover = getId(); highlightCell(); };
    b.onclick = () => { const id = getId(); locked = locked === id ? null : id; highlightCell(); };
    group.append(b);
    return b;
  }

  function buildCellGrid(count) {
    if (builtCount === count) return;
    builtCount = count;
    locked = hover = null;
    const { cols, rows } = gridShape(count);
    grid.style.gridTemplateColumns = `repeat(${cols + 1}, minmax(0, 1fr))`;
    grid.style.gridTemplateRows = `repeat(${rows + 1}, minmax(0, 1fr))`;
    grid.replaceChildren();
    cellButtons = [];
    grid.append(document.createElement('span'));
    const axis = i => {
      const span = document.createElement('span');
      span.textContent = i;
      grid.append(span);
    };
    for (let j = 0; j < cols; j++) axis(j);
    for (let i = 0; i < count; i++) {
      if (!(i % cols)) axis(i / cols);
      const b = makeCellButton(grid, () => i);
      b.className = 'cell';
      b.tabIndex = i ? -1 : 0;
      b.setAttribute('aria-label', 'Channel group ' + i);
      b.setAttribute('aria-pressed', 'false');
      b.onkeydown = e => {
        const shift = { ArrowLeft: -1, ArrowRight: 1, ArrowDown: cols, ArrowUp: -cols }[e.key];
        if (!shift) return;
        e.preventDefault();
        e.stopPropagation();
        b.tabIndex = -1;
        const next = cellButtons[clamp(i + shift, 0, count - 1)];
        next.tabIndex = 0;
        next.focus();
      };
      cellButtons.push(b);
    }
    const k = Math.min(8, count);
    topBox.style.gridTemplateColumns = `repeat(${k}, minmax(0, 1fr))`;
    topBox.replaceChildren();
    topButtons = [];
    for (let i = 0; i < k; i++) topButtons.push(makeCellButton(topBox, () => curTop[i]?.id ?? null));
  }

  function renderStats() {
    if (!curFrame || !curData) return;
    const f = curFrame;
    const sp = peaks.selectedPeak();
    const cov = cellCoverage(curData.frames);
    const entries = [
      ['Selected peak', peaks.hasValues() ? (sp == null ? 'Nonfinite' : Number(sp.toPrecision(5))) : null],
      ['Nonfinite cells', peaks.hasValues() ? peaks.nonfinite() : null],
      ['Committed rows', f.phase === 'decode' ? f.committed + ' / ' + f.rows : null],
      ['NIC readback', f.sample_us ? f.sample_us + ' µs' : null],
    ];
    if (cov.withCells > 0) {
      entries.splice(3, 0, ['Cell coverage', `${cov.withCells} of ${cov.decode} steps`]);
    }
    table(root, entries);
  }

  const update = (data, index, focus) => {
    curData = data;
    curFrame = data.frames[index];
    curLayer = focus;
    const f = curFrame;
    const cov = cellCoverage(data.frames);
    label('width', f.step ? f.rows : '—');
    label('depth', f.layers + ' layers');
    label('al', data.al?.toFixed(2) ?? '—');
    allLayers.update(f, focus);

    if (cov.withCells > 0) {
      cellsSection.hidden = false;
      cellsMissing.hidden = true;
      const c = f.cells;
      const bytes = cellBytes(f);
      curBytes = bytes;
      if (c && bytes) {
        buildCellGrid(c.count);
        const offset = focus * c.count;
        let lo = 254, hi = 1;
        for (let i = 0; i < c.count; i++) {
          const b = bytes[offset + i];
          if (b > 0 && b < 255) {
            if (b < lo) lo = b;
            if (b > hi) hi = b;
          }
        }
        const span = Math.max(8, hi - lo);
        curTop = topCells(bytes, offset, c.count, topButtons.length);
        const topSet = new Set(curTop.map(x => x.id));
        for (let i = 0; i < c.count; i++) {
          const b = bytes[offset + i];
          const btn = cellButtons[i];
          const isTop = topSet.has(i);
          const isNf = b >= 255;
          btn.classList.toggle('on', isTop && !isNf);
          btn.classList.toggle('nonfinite', isNf);
          btn.setAttribute('aria-pressed', String(isTop));
          btn.style.background = isTop && !isNf ? '' : cellRampColor(b, lo, span);
        }
        topButtons.forEach((btn, i) => {
          const item = curTop[i];
          btn.disabled = !item;
          text(btn, item ? item.id : '—');
          if (item) {
            const v = cellValue(item.v);
            btn.title = `Group #${item.id} (${groupRange(item.id, c.count, c.hidden)}) · ${v == null ? 'Nonfinite' : Number(v.toPrecision(4))}`;
          } else {
            btn.title = '';
          }
        });
        const maxVal = cellValue(hi);
        label('cell-max', maxVal == null ? 'Nonfinite' : Number(maxVal.toPrecision(4)));
        label('cell-caption', groupCaption(c));
        label('cell-coverage', cov.withCells < cov.decode ? `cells: ${cov.withCells} of ${cov.decode} steps` : `Layer ${focus}`);
      } else {
        curTop = [];
        for (const btn of cellButtons) {
          btn.classList.remove('on', 'nonfinite');
          btn.style.background = '';
          btn.setAttribute('aria-pressed', 'false');
        }
        topButtons.forEach(btn => { btn.disabled = true; text(btn, '—'); btn.title = ''; });
        label('cell-max', '—');
        label('cell-caption', `No cell sample on this step (${f.sample}).`);
        label('cell-coverage', `cells: ${cov.withCells} of ${cov.decode} steps`);
      }
      highlightCell();
    } else {
      cellsSection.hidden = true;
      cellsMissing.hidden = false;
      curBytes = null;
      curTop = [];
    }

    peaks.update(f, focus, renderStats);
    renderStats();
  };
  update.dispose = () => {
    allLayers.dispose();
    peaks.dispose();
  };
  return update;
}

function hardware(root, pick) {
  root.innerHTML = `<div class="specs"><span>Direct</span><span>Physical busy <strong>Unavailable</strong></span><span>Temperature <strong>Unavailable</strong></span></div>
    <div class="bank-list"></div>
    <div class="unit-picker">
      <div class="split"><h3 id="unit-picker-title">Units</h3><span id="unit-step"></span></div>
      <div class="unit-grid" role="group" aria-label="Units in the selected bank. Choose one to inspect it."></div>
    </div>
    <div class="unit-readout">
      <div class="split"><h3 id="unit-title"></h3><span id="unit-badge"></span></div>
      <div class="unit-meter"><i id="unit-meter-fill"></i></div>
      <div class="unit-meta"><span>Display signal <strong id="unit-level"></strong></span></div>
      <div class="sram-usage" hidden>
        <div class="split"><h3>Planned SRAM</h3><span id="sram-pct"></span></div>
        <div class="sram-bar"><i id="sram-used-fill"></i></div>
        <div class="unit-meta"><span>Used <strong id="sram-used"></strong></span><span>Free <strong id="sram-free"></strong></span><span>Capacity <strong id="sram-cap"></strong></span></div>
      </div>
      <canvas class="unit-history" role="img" aria-label="Display signal for the selected unit over recent steps"></canvas>
      <div class="unit-meta"><span id="unit-hist-label"></span><span>Mean <strong id="unit-mean"></strong></span><span>Peak <strong id="unit-peak"></strong></span></div>
      <p class="note" id="bank-note"></p>
    </div>${stats}`;
  const buttons = banks.map((bank, i) => {
    const b = document.createElement('button');
    b.className = 'bank';
    b.style.setProperty('--tone', bank.color);
    const n = document.createElement('strong'), title = document.createElement('span'), sm = document.createElement('small');
    n.textContent = bank.count;
    title.textContent = bank.name;
    sm.textContent = bank.label;
    b.append(n, title, sm);
    root.querySelector('.bank-list').append(b);
    b.onclick = () => pick({ bank: i, unit: 0 });
    return { b, s: sm, label: bank.label };
  });
  const grid = root.querySelector('.unit-grid');
  const historyCanvas = root.querySelector('.unit-history');
  const hctx = historyCanvas.getContext('2d');
  const toneOf = bank => banks[bank].color;
  let builtBank = -1, unitButtons = [], histLevels = [], histTone = '#32ffb2', histWarn = false;
  const history = new WeakMap();

  function paintHistory() {
    const r = historyCanvas.getBoundingClientRect();
    if (!hctx || !r.width || !r.height || !histLevels.length) return;
    const d = Math.min(2, devicePixelRatio || 1);
    const pw = Math.round(r.width * d), ph = Math.round(r.height * d);
    if (historyCanvas.width !== pw || historyCanvas.height !== ph) {
      historyCanvas.width = pw;
      historyCanvas.height = ph;
    }
    hctx.setTransform(d, 0, 0, d, 0, 0);
    hctx.fillStyle = '#040c20';
    hctx.fillRect(0, 0, r.width, r.height);
    const w = r.width / histLevels.length;
    histLevels.forEach((v, i) => {
      const h = Math.max(1, v * (r.height - 4));
      hctx.fillStyle = histWarn && i === histLevels.length - 1 ? '#ff944d' : histTone;
      hctx.globalAlpha = i === histLevels.length - 1 ? 1 : .45 + .5 * v;
      hctx.fillRect(i * w + .5, r.height - h, Math.max(1, w - 1), h);
    });
    hctx.globalAlpha = 1;
    hctx.strokeStyle = '#cefbff';
    hctx.lineWidth = 1;
    const lx = (histLevels.length - 1) * w;
    hctx.strokeRect(lx + .5, .5, Math.max(1, w - 1), r.height - 1);
  }
  const resize = new ResizeObserver(paintHistory);
  resize.observe(historyCanvas);

  function buildUnits(bank) {
    builtBank = bank;
    const count = bankUnits[bank];
    grid.style.gridTemplateColumns = `repeat(${Math.min(count, 8)}, minmax(0, 1fr))`;
    grid.replaceChildren();
    unitButtons = [];
    for (let u = 0; u < count; u++) {
      const b = document.createElement('button');
      b.className = 'unit';
      b.style.setProperty('--tone', toneOf(bank));
      b.textContent = bank === 0 ? 'ARC' : bank === 4 ? 'SRAM' : u;
      b.title = unitActivityTitle(bank, u);
      b.setAttribute('aria-label', unitActivityTitle(bank, u));
      b.onclick = () => pick({ bank, unit: u });
      grid.append(b);
      unitButtons.push(b);
    }
  }
  function unitActivityTitle(bank, u) {
    return bank === 0 ? 'ARC 49 · NIC observer' : bank === 4 ? 'Shared SRAM · 48 MiB'
      : `${banks[bank].name.replace(/s$/, '')} ${u}`;
  }
  // History uses the display level, which depends only on the current frame.
  function activityAt(frame) {
    let activity = history.get(frame);
    if (!activity) {
      activity = chipActivity(frame);
      history.set(frame, activity);
    }
    return activity;
  }

  const update = ({ frames }, index, { bank, unit }) => {
    const f = frames[index], prev = frames[index - 1];
    const activity = chipActivity(f, prev);
    history.set(f, activity);
    const detail = unitActivity(f, prev, bank, unit, activity);
    label('focus', detail.label);
    buttons.forEach(({ b, s, label: unitLabel }, i) => {
      const pressed = String(i === bank);
      if (b.getAttribute('aria-pressed') !== pressed) b.setAttribute('aria-pressed', pressed);
      const st = activity.banks[i];
      b.style.setProperty('--level', st.level.toFixed(2));
      b.dataset.state = st.warn ? 'warn' : st.standby ? 'standby' : 'ok';
      text(s, `${unitLabel} · ${st.badge}`);
    });
    if (builtBank !== bank) buildUnits(bank);
    unitButtons.forEach((b, u) => {
      const pressed = String(u === unit);
      if (b.getAttribute('aria-pressed') !== pressed) b.setAttribute('aria-pressed', pressed);
      b.style.setProperty('--level', unitLevel(activity, bank, u).toFixed(2));
      b.dataset.state = u === unit && detail.warn ? 'warn' : detail.standby && u === unit ? 'standby' : 'ok';
    });
    text($('unit-picker-title'), bankUnits[bank] > 1 ? `${banks[bank].name} · ${bankUnits[bank]} units` : banks[bank].name);
    text($('unit-step'), `Step ${number(f.step)} · ${f.phase}`);
    text($('unit-title'), detail.title);
    text($('unit-badge'), detail.badge);
    $('unit-meter-fill').style.transform = `scaleX(${detail.level.toFixed(3)})`;
    $('unit-meter-fill').style.background = detail.warn ? '#ff944d' : toneOf(bank);
    text($('unit-level'), Math.round(detail.level * 100) + '%');
    const sramBox = root.querySelector('.sram-usage');
    sramBox.hidden = !detail.sram;
    if (detail.sram) {
      const { capacity, used, free } = detail.sram;
      const mib = bytes => (bytes / 1048576).toLocaleString('en-US', { maximumFractionDigits: 4 }) + ' MiB';
      const share = used == null ? null : used / capacity;
      $('sram-used-fill').style.transform = `scaleX(${share ?? 0})`;
      text($('sram-cap'), mib(capacity));
      text($('sram-pct'), share == null ? 'Unavailable' : (share * 100).toFixed(1) + '% used');
      text($('sram-used'), used == null ? '—' : mib(used));
      text($('sram-free'), free == null ? '—' : mib(free));
    }
    const from = Math.max(0, index - 47);
    histLevels = [];
    for (let j = from; j <= index; j++) histLevels.push(unitLevel(activityAt(frames[j]), bank, unit));
    histTone = toneOf(bank);
    histWarn = detail.warn;
    const mean = histLevels.reduce((a, v) => a + v, 0) / histLevels.length;
    text($('unit-hist-label'), `Last ${histLevels.length} steps`);
    text($('unit-mean'), Math.round(mean * 100) + '%');
    text($('unit-peak'), Math.round(Math.max(...histLevels) * 100) + '%');
    paintHistory();
    text($('bank-note'), detail.note);
    table(root, detail.rows);
  };
  update.dispose = () => resize.disconnect();
  return update;
}

export function inspector(pick) {
  const root = $('inspect-body');
  let mode, update;
  return (data, index, chip, focus) => {
    const f = data.frames[index];
    const next = chip ? hardware : routed(f) ? routes : dense;
    if (mode !== next) {
      update?.dispose?.();
      mode = next;
      update = mode(root, pick);
    }
    if (!chip) label('focus', 'Layer ' + focus);
    update(data, index, focus);
  };
}
