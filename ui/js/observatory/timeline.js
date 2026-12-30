// The observatory's time axis.
import { clamp, ms, split } from './trace.js';

const $ = id => document.getElementById(id);
const put = (id, text) => {
  const el = $(id);
  if (el.textContent !== text) el.textContent = text;
};
const n = x => x.toLocaleString('en-US');
export function scale(values,tokens) {
  const low = Math.min(...values);
  const high = Math.max(...values);
  const pad = Math.max(tokens ? 0 : 8,(high-low)*.2);
  const min = tokens ? 0 : Math.max(0, low-pad);
  const span = Math.max(1,high-min);
  const unit = 10**Math.floor(Math.log10(span/4));
  const inc = Math.max(1,unit*[1,2,2.5,5,10].find(x => 4*x*unit >= span));
  const begin = Math.floor(min/inc)*inc;
  const ticks = Math.max(1,Math.ceil((high-begin)/inc));
  return { begin, ticks, inc, end:begin+ticks*inc };
}

export function timeline(seek) {
  const chart = $('chart'), slider = $('scrub'), ctx = chart.getContext('2d');
  const tip = $('tip'), plot = chart.parentElement;
  let data, index, tokens = false, left, width, dx;
  function paint() {
    if (!data) return;
    const {frames} = data;
    const r = chart.getBoundingClientRect();
    if (r.width < 4 || r.height < 4) return;
    const d = Math.min(2, devicePixelRatio);
    chart.width = Math.round(r.width*d);
    chart.height = Math.round(r.height*d);
    ctx.setTransform(d,0,0,d,0,0);
    const top = 14, bottom = 24, h = Math.max(1,r.height-top-bottom);
    const values = frames.map(f => tokens ? f.committed : f.wall_us);
    const {begin, ticks, inc, end} = scale(values,tokens);
    const precision = inc % 1000 === 0 ? 0 : inc % 100 === 0 ? 1 : inc % 10 === 0 ? 2 : 3;
    const label = x => tokens ? n(x) : (x/1000).toFixed(precision);
    const size = clamp(r.width/120,10,13);
    ctx.font = size+'px Jet, monospace';
    left = Math.ceil(Math.max(ctx.measureText(label(begin)).width,ctx.measureText(label(end)).width))+13;
    const right = 8;
    width = Math.max(1,r.width-left-right);
    dx = width/frames.length;
    plot.style.setProperty('--left',left+'px');
    plot.style.setProperty('--right',right+'px');
    ctx.textAlign = 'right';
    ctx.fillStyle = '#d0e0fc';
    ctx.strokeStyle = '#263b59';
    ctx.lineWidth = .7;
    for (let j=ticks;j>=0;j--) {
      if (h/ticks < 14 && j !== ticks && j%2) continue;
      const y = top+h*(1-j/ticks);
      ctx.fillText(label(begin+inc*j),left-10,y+size*.36);
      ctx.beginPath();
      ctx.moveTo(left,y);
      ctx.lineTo(r.width-right,y);
      ctx.stroke();
    }
    const glow = ctx.createLinearGradient(0,top,0,top+h);
    glow.addColorStop(0,'#8bfff0');
    glow.addColorStop(.53,'#1ee3ca');
    glow.addColorStop(1,'#0a6967');
    ctx.shadowColor = '#00ffcd70';
    ctx.shadowBlur = d*5;
    const bar = Math.max(.8,Math.min(dx*.65,44));
    // Coalesce subpixel columns for long imported windows. Preserve the
    // highest observation in each column and flag every missing sample.
    const stride = Math.ceil(1/dx);
    for (let i=0;i<values.length;i+=stride) {
      let v = values[i], gap = false;
      for (let j=i;j<Math.min(i+stride,values.length);j++) {
        v = Math.max(v,values[j]);
        gap ||= !['ok','prefill'].includes(frames[j].sample) ||
          (j ? frames[j].step !== frames[j-1].step+1 : data.all[0].step === 0 && frames[0].step > 1);
      }
      const height = Math.max(1.5,(v-begin)/(end-begin)*h);
      ctx.fillStyle = gap ? '#ffa866' : glow;
      ctx.fillRect(left+dx*(i+.5)-bar/2,top+h-height,bar,height);
    }
    ctx.shadowBlur = 0;
    ctx.textAlign = 'center';
    ctx.fillStyle = '#c3d8fa';
    const spacing = Math.max(1,Math.ceil(width/Math.max(70,ctx.measureText(n(frames.at(-1).step)).width+23)));
    const count = Math.min(spacing,frames.length);
    for (let j=0;j<count;j++) {
      const i = count > 1 ? Math.round(j*(frames.length-1)/(count-1)) : 0;
      const text = n(frames[i].step), w = ctx.measureText(text).width/2;
      const x = left+dx*(i+.5);
      ctx.fillRect(x,top+h,1,5);
      ctx.fillText(text,clamp(x,left+w-4,r.width-w),r.height-4);
    }
    marker();
  }
  function slide(i) {
    index = i;
    $('playhead').style.transform = 'translate3d('+(left+dx*(index+.5)-1)+'px,0,0)';
  }
  function marker() {
    if (!data) return;
    const f = data.frames[index];
    slide(index);
    slider.value = index;
    slider.setAttribute('aria-valuetext','Step '+n(f.step)+', '+ms(f.wall_us)+' milliseconds');
    put('time-step', f.step ? 'Step '+n(f.step) : 'Prefill');
    put('wall',ms(f.wall_us)+' ms');
    const {target,draft,outside} = split(f);
    put('target-time',ms(target)+' ms');
    put('draft-time',draft ? ms(draft)+' ms' : '—');
    put('outside',outside == null ? '—' : ms(outside)+' ms');
  }
  slider.oninput = () => seek(+slider.value);
  slider.onpointermove = e => {
    if (!data) return;
    const x = e.clientX-slider.getBoundingClientRect().left;
    const i = clamp(Math.floor(x/dx),0,data.frames.length-1);
    const f = data.frames[i];
    tip.textContent = `Step ${n(f.step)} · ${ms(f.wall_us)} ms · ${f.committed} tok` +
      (f.sample === 'ok' ? '' : ' · '+f.sample);
    tip.hidden = false;
    const half = Math.min(tip.offsetWidth/2,chart.clientWidth/2);
    tip.style.left = clamp(left+x,half,chart.clientWidth-half)+'px';
  };
  slider.onpointerleave = () => { tip.hidden = true; };
  $('chart-mode').onclick = () => {
    tokens = !tokens;
    $('chart-mode').querySelector('span').textContent = tokens ? 'Tokens' : 'Latency';
    put('metric',tokens ? 'Committed tokens' : 'Step duration (ms)');
    paint();
  };
  put('metric','Step duration (ms)');
  new ResizeObserver(paint).observe(chart);
  document.fonts.ready.then(paint);
  function update(next,i) {
    index = i;
    if (next !== data) {
      data = next;
      slider.max = data.frames.length-1;
      $('breakdown').disabled = !data.count;
      put('coverage',`${n(data.valid)}/${n(data.count+data.gaps)} captured`);
      $('coverage').classList.toggle('warning',data.valid !== data.count+data.gaps);
      paint();
    } else marker();
  }
  return { update, slide };
}
