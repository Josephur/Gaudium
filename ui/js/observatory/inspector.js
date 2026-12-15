import { banks } from './geometry.js';
import { bf16, clamp, layerCounts, ms } from './trace.js';

const $ = id => document.getElementById(id);
const number = n => n.toLocaleString('en-US');
function text(node, value) {
  const next = String(value);
  if (node.textContent !== next) node.textContent = next;
}
const label = (id, value) => text($(id),value);
const stats = `<dl class="stats"></dl>`;
function table(root, entries) {
  const list = root.querySelector('.stats');
  if (list.childElementCount !== entries.length) {
    list.replaceChildren(...entries.map(() => {
      const div = document.createElement('div');
      div.append(document.createElement('dt'),document.createElement('dd'));
      return div;
    }));
  }
  entries.forEach(([key,value],i) => {
    text(list.children[i].firstChild,key);
    text(list.children[i].lastChild,value ?? '—');
  });
}
function routes(root) {
  root.innerHTML = `
    <div class="specs"><span>MoE <strong>8 / 256</strong></span><span>Layers <strong>40</strong></span><span>Row <strong id="position"></strong></span></div>
    <div class="split"><h3>Expert matrix</h3><span id="matrix-label"></span></div>
    <div class="matrix" role="group" aria-label="Expert IDs in row-major order"></div>
    <div class="cells-key"><span><i class="key"></i><span id="active-count"></span></span><span><i class="key dim"></i><span id="idle-count"></span></span></div>
    <div class="slots">
      <h3>Selected experts <small>Slot order</small></h3>
      <div class="experts"></div>
    </div>${stats}`;
  const grid = root.querySelector('.matrix');
  const cells = [], slots = [];
  let locked = null, hover = null, window, currentLayer, counts, last = [];
  function highlight() {
    const id = hover ?? locked;
    for (const el of root.querySelectorAll('.focus')) el.classList.remove('focus');
    if (id == null || !counts) { label('matrix-label','16 × 16'); return; }
    cells[id].classList.add('focus');
    const j = last.indexOf(id);
    if (j >= 0) slots[j].classList.add('focus');
    label('matrix-label',`#${id} · ${counts.counts[id]}/${counts.sampled}`);
  }
  function cell(group, expert) {
    const b = document.createElement('button');
    b.onpointerenter = () => { hover = expert(); highlight(); };
    b.onpointerleave = b.onblur = () => { hover = null; highlight(); };
    b.onfocus = () => { hover = expert(); highlight(); };
    b.onclick = () => { locked = locked === expert() ? null : expert(); highlight(); };
    group.append(b);
    return b;
  }
  grid.append(document.createElement('span'));
  const axis = i => {
    const span = document.createElement('span');
    span.textContent = i;
    grid.append(span);
  };
  for (let j=0;j<16;j++) axis(j);
  for (let i=0;i<256;i++) {
    if (!(i%16)) axis(i/16);
    const b = cell(grid,()=>i);
    b.className = 'cell';
    b.tabIndex = i ? -1 : 0;
    b.setAttribute('aria-label','Expert '+i);
    b.setAttribute('aria-pressed','false');
    b.onkeydown = e => {
      const shift = {ArrowLeft:-1, ArrowRight:1, ArrowDown:16, ArrowUp:-16}[e.key];
      if (!shift) return;
      e.preventDefault();
      e.stopPropagation();
      b.tabIndex = -1;
      const next = cells[clamp(i+shift,0,255)];
      next.tabIndex = 0;
      next.focus();
    };
    cells.push(b);
  }
  for (let i=0;i<8;i++) slots.push(cell(root.querySelector('.experts'),()=>last[i]));
  return (data, index, layer) => {
    if (window !== data || layer !== currentLayer) {
      counts = layerCounts(data.frames,layer);
      window = data;
      currentLayer = layer;
    }
    const f = data.frames[index], prev = data.frames[index-1];
    const ids = f.routes?.[layer] ?? [];
    const before = prev?.step === f.step-1 && prev.routes?.[layer];
    for (const id of last) if (!ids.includes(id)) {
      cells[id].classList.remove('on');
      cells[id].setAttribute('aria-pressed','false');
    }
    for (const id of ids) if (!last.includes(id)) {
      cells[id].classList.add('on');
      cells[id].setAttribute('aria-pressed','true');
    }
    last = ids;
    slots.forEach((b,i) => {
      b.disabled = !ids.length;
      text(b,ids[i] ?? '—');
      b.title = ids.length ? `Expert ${ids[i]} · ${counts.counts[ids[i]]} sampled steps in this layer` : '';
    });
    label('active-count', ids.length ? 'Selected (8)' : 'Unavailable');
    label('idle-count', ids.length ? 'Unselected (248)' : 'No sample');
    label('position',number(f.position));
    highlight();
    table(root,[
      ['Distinct in window', counts.sampled ? counts.distinct+' / 256' : null],
      ['Reused from prior step', ids.length && before ? ids.filter(id=>before.includes(id)).length+' / 8' : null],
      ['NIC readback', f.sample_us ? f.sample_us+' µs' : null],
      ['Step duration', ms(f.wall_us)+' ms'],
    ]);
  };
}

const ramp = [[15,30,65],[81,67,194],[14,205,217],[221,255,254]];
function color(value, top) {
  if (value == null) return '#ff8238';
  const t = Math.min(2.999,3*Math.log1p(value)/top);
  const n = Math.floor(t);
  const rgb = ramp[n].map((a,i)=>Math.round(a+(ramp[n+1][i]-a)*(t-n)));
  return 'rgb('+rgb.join(',')+')';
}
function dense(root,pick) {
  root.innerHTML = `
    <div class="specs"><span>Dense <strong>64 layers</strong></span><span>Width <strong id="width"></strong></span><span>AL <strong id="al"></strong></span></div>
    <div class="split"><h3>Activation peaks</h3><span id="matrix-label"></span></div>
    <canvas id="heat" tabindex="0" aria-label="Activation per layer and candidate row. Use left and right to select a row."></canvas>
    <div class="cells-key"><span>0</span><i class="ramp"></i><span id="max"></span><span>log scale</span></div>
    <div class="slots"><h3>Row <span id="row"></span><small id="commit"></small></h3>
    <p class="note">Peak |BF16| over the first 16 channels. Dim columns are uncommitted rows. Orange marks a nonfinite sample.</p></div>${stats}`;
  const heat = $('heat'), ctx = heat.getContext('2d');
  let f, layer, row = 0, values, top, invalid;
  function paint() {
    if (!f) return;
    const r = heat.getBoundingClientRect();
    const d = Math.min(2,devicePixelRatio);
    if (heat.width !== Math.round(r.width*d) || heat.height !== Math.round(r.height*d)) {
      heat.width = Math.round(r.width*d);
      heat.height = Math.round(r.height*d);
    }
    ctx.setTransform(d,0,0,d,0,0);
    ctx.clearRect(0,0,r.width,r.height);
    if (!values) return;
    const w = r.width/f.rows, h = r.height/f.layers;
    const range = Math.log1p(top) || 1;
    values.forEach((v,i) => v.forEach((n,j) => {
      ctx.globalAlpha = j < f.committed || n == null ? 1 : .34;
      ctx.fillStyle = color(n, range);
      ctx.fillRect(j*w,i*h,w-1,h*.94);
    }));
    ctx.globalAlpha = 1;
    ctx.strokeStyle = '#cefbff';
    ctx.lineWidth = 1;
    ctx.strokeRect(0,layer*h,r.width,h);
    ctx.strokeRect(row*w,0,w,r.height);
    ctx.fillStyle = 'white';
    ctx.fillRect(row*w,layer*h,w,h);
  }
  function select() {
    const v = values?.[layer][row];
    label('row',values ? (row+1)+' / '+f.rows : '—');
    label('commit',values ? (row < f.committed ? 'Committed' : 'Uncommitted') : '');
    table(root,[
      ['Selected peak', values ? (v == null ? 'Nonfinite' : Number(v.toPrecision(5))) : null],
      ['Nonfinite cells',invalid],
      ['Committed rows',f.phase === 'decode' ? f.committed+' / '+f.rows : null],
      ['NIC readback',f.sample_us ? f.sample_us+' µs' : null],
    ]);
    paint();
  }
  const resize = new ResizeObserver(paint);
  resize.observe(heat);
  heat.onclick = e => {
    if (!values) return;
    const r = heat.getBoundingClientRect();
    row = clamp(Math.floor((e.clientX-r.left)*f.rows/r.width),0,f.rows-1);
    pick(clamp(Math.floor((e.clientY-r.top)*f.layers/r.height),0,f.layers-1));
    select();
  };
  heat.onkeydown = e => {
    if (!values || !['ArrowLeft','ArrowRight'].includes(e.key)) return;
    e.preventDefault();
    e.stopPropagation();
    row = clamp(row+(e.key==='ArrowLeft' ? -1 : 1),0,f.rows-1);
    select();
  };
  const update = (data,index,focus) => {
    f = data.frames[index];
    layer = focus;
    row = clamp(row,0,f.rows-1);
    values = f.bf16_peaks?.map(v=>v.map(bf16));
    const flat = values?.flat();
    invalid = flat?.filter(n=>n==null).length;
    top = flat ? Math.max(...flat) : 0;
    label('width',f.step ? f.rows : '—');
    label('al',data.al?.toFixed(2) ?? '—');
    label('matrix-label',values ? '64 × '+f.rows : '—');
    label('max', values ? Number(top.toPrecision(4)) : '—');
    select();
  };
  update.dispose = () => resize.disconnect();
  return update;
}

function hardware(root,pick) {
  root.innerHTML = `<div class="specs"><span>Direct</span><span>Physical busy <strong>Unavailable</strong></span></div>
    <div class="bank-list"></div>
    <div class="bank-readout"><h3 id="bank-title"></h3><p class="note" id="bank-note"></p></div>${stats}`;
  const buttons = banks.map((bank,i) => {
    const b = document.createElement('button');
    b.className = 'bank';
    b.style.setProperty('--tone',bank.color);
    const n = document.createElement('strong'), s = document.createElement('small');
    n.textContent = bank.count;
    s.textContent = bank.label;
    b.append(n,bank.name,s);
    root.querySelector('.bank-list').append(b);
    b.onclick = () => pick(i);
    return b;
  });
  return ({frames},index,bank) => {
    const f = frames[index];
    buttons.forEach((b,i)=>{
      const pressed = String(i===bank);
      if (b.getAttribute('aria-pressed') !== pressed) b.setAttribute('aria-pressed',pressed);
    });
    label('bank-title',banks[bank].name);
    label('bank-note',[
      'ARC 49 samples completed outputs asynchronously. Its readback interval can overlap inference.',
      'Two matrix pairs. Descriptor counts describe the target report per reporting ARC. They do not measure execution time.',
      'The 24 tensor processors are shown for orientation. These submissions span the entire target program.',
      'The device has eight embedded DMA engines. A program can use a subset. Transfers may fall outside submissions.',
      'On-chip memory capacity. This capture does not measure live occupancy, HBM traffic or bandwidth.',
    ][bank]);
    const common = [['Target runs', f.target.runs],['Target submit',ms(f.target.submit_us)+' ms'],
      ['Draft submit',ms(f.draft.submit_us)+' ms'],['Wall outside submits', f.wall_us >= f.target.submit_us + f.draft.submit_us ?
        ms(f.wall_us-f.target.submit_us-f.draft.submit_us)+' ms' : null]];
    table(root, bank === 0 ? [
      ['Sample',f.sample],['NIC readback',f.sample_us ? number(f.sample_us)+' µs' : null],
      ['ARC ticks',f.arc_ticks ? number(f.arc_ticks) : null],['Dropped frames',f.dropped],
    ] : bank === 1 ? [
      ['Patched',number(f.target.patched)],['Skipped',number(f.target.skipped)],
      ['Passthrough',number(f.target.passthrough)],['Submit doorbell',number(f.target.doorbell_ns)+' ns'],
    ] : common);
  };
}

export function inspector(pick) {
  const root = $('inspect-body');
  let mode, update;
  return (data,index,chip,focus) => {
    const f = data.frames[index];
    const next = chip ? hardware : f.layers === 40 ? routes : dense;
    if (mode !== next) {
      update?.dispose?.();
      mode = next;
      update = mode(root,pick);
    }
    label('focus',chip ? 'Gaudi 2' : 'Layer '+focus);
    update(data,index,focus);
  };
}
