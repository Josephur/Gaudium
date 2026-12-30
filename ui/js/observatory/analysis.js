// The numbers beside the observatory's picture.
import { ms, split, timing } from './trace.js';

const n = x => x.toLocaleString('en-US');
const duration = x => x == null ? '—' : (x < 100000 ? (x/1000).toFixed(3) : ms(x))+' ms';

// This dialog always refers to a paused window, including when following a
// server. Jumping into one of its slow steps keeps the same run selected.
export function analyze(data, current, modal, seek) {
  const t = timing(data), last = data.frames.at(-1);
  const parts = [
    ['Target', t.target, '#36ebd7'],
    ['Draft', t.draft, '#ae83ff'],
    ['Outside', t.outside, '#65aaff'],
  ];
  const valid = t.wall > 0 && t.outside != null;
  const pct = x => valid ? (100*x/t.wall).toFixed(1)+'%' : '—';
  const status = [...t.status].map(([key,count])=>n(count)+' '+key).join(' · ');
  const gaps = data.gaps ? ' · '+n(data.gaps)+' missing' : '';
  const selected = split(current).outside;
  const host = current.host;
  function phases(phase, outside) {
    if (!phase) return '<p>This capture has no host phase measurements.</p>';
    const {prepare_us,upload_us,readout_us} = phase;
    const rest = outside == null ? null : outside - prepare_us - upload_us - readout_us;
    const values = [['Prepare',prepare_us],['Upload',upload_us],['Readout',readout_us],
      ['Remaining',rest == null || rest < 0 ? null : rest]];
    return values.map(([name,x]) => '<span>'+name+'<strong>'+
      (x == null ? '—' : x <= 9999 ? n(x)+' µs' : duration(x))+'</strong></span>').join('');
  }
  const read = t.read == null ? '—' : n(t.read)+' µs';
  modal('Decode timing',`
    <div class="analysis">
      <p>${n(data.count)} steps · ${n(data.committed)} tokens · ${data.al.toFixed(2)} tokens/step</p>
      <div class="quantiles">
        <div>Median<strong>${duration(data.p50)}</strong></div>
        <div>p95<strong>${duration(data.p95)}</strong></div>
        <div>NIC median<strong>${read}</strong></div>
      </div>
      <h3>Wall time <span>${duration(t.wall)}</span></h3>
      <div class="shares" ${valid ? '' : 'hidden'}>${parts.map(([,x,color])=>
        `<i style="background:${color}; flex:${x}"></i>`).join('')}</div>
      <div class="buckets">${parts.map(([name,x,color])=>`
        <div><i style="color:${color}"></i>${name}<strong>${duration(x)}</strong><span>${pct(x)}</span></div>`).join('')}</div>
      <p>Submissions include waits. Outside covers the rest of each step. NIC readback can overlap both.</p>
      <div class="host-head">
        <h3>Outside submissions</h3>
        <button id="scope">Step ${n(current.step)}</button>
      </div>
      <div id="phases">${phases(host,selected)}</div>
      <h3>Slowest steps <span>Choose to inspect</span></h3>
      <div id="outliers">${t.slowest.map(({f})=>`
        <button><strong>Step ${n(f.step)}</strong><span>${f.committed} tok</span><strong>${duration(f.wall_us)}</strong><b>→</b></button>`).join('')}</div>
      <p>Samples · ${status}${gaps}<br>Dropped in this run · ${n(last.dropped)}</p>
    </div>`);
  let totals = false;
  const scope = document.getElementById('scope');
  scope.title = 'Switch between the selected step and the full window';
  scope.onclick = () => {
    totals = !totals;
    scope.textContent = totals ? 'Window' : 'Step '+n(current.step);
    document.getElementById('phases').innerHTML = totals ? phases(t.host,t.outside) : phases(host,selected);
  };
  const list = document.getElementById('outliers');
  for (const [i,button] of Array.from(list.children).entries()) {
    button.onclick = () => { list.closest('dialog').close(); seek(t.slowest[i].index); };
  }
}
