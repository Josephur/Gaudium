import { at } from './geometry.js';

// Browsers with WebGL disabled still get the same projected layers,
// selection and camera. Repaint only on data, interaction or resize.
export function fallback(canvas) {
  const ctx = canvas.getContext('2d');
  function render(scene,cam,_f,_time,ratio) {
    const w = Math.round(cam.w*ratio), h = Math.round(cam.h*ratio);
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    ctx.setTransform(ratio,0,0,ratio,0,0);
    ctx.clearRect(0,0,cam.w,cam.h);
    ctx.lineJoin = 'round';
    const draw = p => {
      ctx.beginPath();
      for (const [x,y] of [[-1,-1],[1,-1],[1,1],[-1,1]]) {
        ctx.lineTo(...cam.project(at(p,x,y)));
      }
      ctx.closePath();
      const color = p.color.map(n => Math.round(255*n)).join(' ');
      ctx.fillStyle = 'rgb('+color+' / '+(p.selected ? '.38' : scene.chip ? '.2' : '.06')+')';
      ctx.strokeStyle = ctx.shadowColor = 'rgb('+color+')';
      ctx.shadowBlur = p.selected ? 12 : 3;
      ctx.lineWidth = p.selected ? 2 : 1;
      ctx.fill(); ctx.stroke();
      if (!scene.chip) {
        ctx.fillStyle = 'rgb('+color+' / .64)';
        ctx.shadowBlur = 0;
        for (let x = -7.5; x < 8; x++) for (let y = -13.5; y < 14; y++) {
          const [px,py] = cam.project(at(p,x/8,y/14));
          ctx.fillRect(px,py,.95,.95);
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
