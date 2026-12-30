// Draws the observatory on a flat canvas where WebGL is missing.
import { at, banks, buses } from './geometry.js';
import { cellBytes, expertCount, sheetLevels, topCells } from './trace.js';

// Browsers with WebGL disabled still get the same projected layers,
// selection and camera. Repaint only on data, interaction or resize.
export function fallback(canvas) {
  const ctx = canvas.getContext('2d');
  function render(scene,cam,f,_time,ratio) {
    const w = Math.round(cam.w*ratio), h = Math.round(cam.h*ratio);
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    ctx.setTransform(ratio,0,0,ratio,0,0);
    ctx.clearRect(0,0,cam.w,cam.h);
    ctx.lineJoin = 'round';
    const state = scene.chipDisplay ?? scene.chipGoal;
    const sheets = scene.chip ? null : sheetLevels(f);
    if (scene.chip && state) {
      for (const bus of buses) {
        const b = state.banks[bus.bank];
        if (!b || b.flow <= .02) continue;
        ctx.beginPath();
        ctx.moveTo(...cam.project(bus.a));
        ctx.lineTo(...cam.project(bus.b));
        ctx.strokeStyle = b.warn ? '#ff7c38' : banks[bus.bank].color;
        ctx.globalAlpha = .16 + .68 * b.flow;
        ctx.lineWidth = 1 + 1.4 * b.flow;
        ctx.stroke();
      }
      ctx.globalAlpha = 1;
    }
    const draw = p => {
      ctx.beginPath();
      for (const [x,y] of [[-1,-1],[1,-1],[1,1],[-1,1]]) {
        ctx.lineTo(...cam.project(at(p,x,y)));
      }
      ctx.closePath();
      let color = p.color.map(n => Math.round(255*n));
      let level = .5;
      if (scene.chip && p.id >= 0 && state) {
        const b = state.banks[p.id];
        level = b.level * (p.id === 2 && state.coreLevels ? state.coreLevels[p.unitIndex ?? 0] : 1);
        if (b.warn) color = [255, 130, 56];
      }
      const sheet = sheets?.[p.id];
      if (sheet === null) color = [255, 130, 56];
      const rgb = color.join(' ');
      const fillAlpha = scene.chip
        ? (p.id < 0 ? .18 : (.08 + .42 * level + (p.selected ? .14 : 0)))
        : (p.selected ? .38 : sheets ? .04 + .17 * (sheet ?? 1)**2 : .06);
      ctx.fillStyle = 'rgb('+rgb+' / '+fillAlpha.toFixed(2)+')';
      ctx.strokeStyle = ctx.shadowColor = 'rgb('+rgb+')';
      ctx.globalAlpha = scene.chip && p.id >= 0 ? (.32 + .68 * level) : 1;
      ctx.shadowBlur = p.selected ? 12 : (scene.chip && p.id >= 0 ? 2 + 9 * level : 3);
      ctx.lineWidth = p.selected ? 2 : 1;
      ctx.fill(); ctx.stroke();
      ctx.globalAlpha = 1;
      if (!scene.chip) {
        ctx.fillStyle = 'rgb('+rgb+' / .64)';
        ctx.shadowBlur = 0;
        for (let x = -7.5; x < 8; x++) for (let y = -13.5; y < 14; y++) {
          const [px,py] = cam.project(at(p,x/8,y/14));
          ctx.fillRect(px,py,.95,.95);
        }
        if (f && f.sample === 'ok') {
          const ids = f.routes?.[p.id];
          const bytes = !ids ? cellBytes(f) : null;
          let items = null;
          if (ids) {
            const n = expertCount(f);
            const cols = n % 16 === 0 && n <= 256 ? 16 : Math.ceil(Math.sqrt(Math.max(1, n)));
            const rows = Math.ceil(Math.max(1, n) / cols);
            items = ids.slice(0, 16).map(id => ({ col: id % cols, row: Math.floor(id / cols), cols, rows, alpha: p.selected ? .95 : .7 }));
          } else if (bytes && f.cells) {
            const count = f.cells.count;
            const cols = count % 16 === 0 && count <= 256 ? 16 : Math.ceil(Math.sqrt(Math.max(1, count)));
            const rows = Math.ceil(Math.max(1, count) / cols);
            const top = topCells(bytes, p.id * count, count, 8);
            const peak = top[0]?.v || 1;
            items = top.map(({ id, v }) => ({ col: id % cols, row: Math.floor(id / cols), cols, rows, alpha: (p.selected ? .95 : .7) * Math.min(1, .4 + .6 * (v / peak)) }));
          }
          if (items) {
            const padU = .84, padV = .86, sc = p.selected ? .94 : .86;
            const uLen = Math.hypot(p.u[0], p.u[1], p.u[2]);
            const vLen = Math.max(1e-4, Math.hypot(p.v[0], p.v[1], p.v[2]));
            for (const it of items) {
              const cx = (((it.col + .5) / it.cols) * 2 - 1) * padU;
              const cy = (1 - ((it.row + .5) / it.rows) * 2) * padV;
              const hu = (padU / it.cols) * sc;
              const hv = Math.min((padV / it.rows) * sc, hu * (uLen / vLen) * 1.28);
              ctx.beginPath();
              for (const [dx, dy] of [[-hu, -hv], [hu, -hv], [hu, hv], [-hu, hv]]) {
                ctx.lineTo(...cam.project(at(p, cx + dx, cy + dy)));
              }
              ctx.closePath();
              ctx.fillStyle = p.selected ? `rgba(18, 255, 232, ${it.alpha.toFixed(2)})` : `rgba(${rgb.split(' ').join(',')}, ${it.alpha.toFixed(2)})`;
              ctx.fill();
            }
          }
        }
      }
    };
    for (const p of scene.faces) if (scene.chip || !p.selected) draw(p);
    if (scene.chip) return;
    draw(scene.selected);
    for (let i = 0; i < scene.lanes; i++) {
      const f = i/Math.max(1,scene.lanes-1)-.5;
      ctx.strokeStyle = ctx.shadowColor = '#51fff3';
      ctx.globalAlpha = i < scene.committed ? .84 : .35;
      ctx.beginPath();
      for (const p of scene.faces) {
        const gain = Math.exp(-72*(p.t-scene.selected.t)**2);
        ctx.lineTo(...cam.project(at(p,gain*.77,f*gain*1.4 + .04*Math.sin(i+23*p.t))));
      }
      ctx.shadowBlur = 6;
      ctx.lineWidth = 1;
      ctx.stroke();
    }
    ctx.globalAlpha = 1;
  }
  return { render, name: 'Canvas 2D', device: 'WebGL 2 is unavailable in this browser.', software: true };
}
