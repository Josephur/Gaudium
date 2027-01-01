// Where every part of the card stands in the observatory.
//
// World units and projection are shared by the GPU, hit testing and accessible
// labels. The circuit board is a resource key, not a physical floor plan.
export const banks = [
  { name: 'NIC observer', count: 1, color: '#ffbc62', label: 'ARC 49' },
  { name: 'Matrix engines', count: 4, color: '#a687ff', label: 'MME' },
  { name: 'Tensor cores', count: 24, color: '#37e6ff', label: 'TPC' },
  { name: 'Data movers', count: 8, color: '#ff79d4', label: 'eDMA' },
  { name: 'Shared SRAM', count: '48 MiB', color: '#32ffb2', label: 'SRAM' },
];
export const rgb = hex => [1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16) / 255);
// How many individually clickable units each bank has on the board, in banks order.
export const bankUnits = [1, 4, 24, 8, 1];
const dot = (a, b) => a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
export const at = (p, u, v) => p.c.map((n, i) => n + u*p.u[i] + v*p.v[i]);
const colors = ['#00ffdf','#009dff','#7355ff','#b24aff','#764bff','#12a0ff','#00efdf',
  '#009dff','#465cff','#9c48ff','#c955ff','#ff8467','#ffbf43'].map(rgb);

function spectrum(t) {
  const x = Math.min(colors.length - 1.0001, t * (colors.length - 1));
  const i = Math.floor(x);
  return colors[i].map((n, j) => n + (colors[i+1][j] - n)*(x-i));
}

export function camera(w, h, yaw, pitch, zoom, chip) {
  const s = Math.sin(yaw), c = Math.cos(yaw), a = Math.sin(pitch), b = Math.cos(pitch);
  const right = [c, 0, -s], up = [-s*a, b, -c*a], back = [s*b, a, c*b];
  const scale = zoom * (chip ? Math.min(w/9.4, h/8.4) : Math.min(w/10.55, h/3.72));
  const distance = chip ? 16 : 25;
  const y = h * (chip ? .478 : .494);
  function project(p) {
    const k = scale * distance / (distance - dot(p, back));
    return [w*.5 + dot(p, right)*k, y - dot(p, up)*k];
  }
  const matrix = new Float32Array([...right, ...up, ...back]);
  return { project, matrix, w, h, scale, y, distance, depth: p => dot(p, back) };
}

export function stack(count, layer, aspect) {
  const height = Math.min(1.34, Math.max(.64, 1.75 / aspect));
  const plates = [];
  for (let i = 0; i < count; i++) {
    const t = i / (count-1);
    const selected = i === layer;
    const r = (.56 + .28*t) * (selected ? 1.25 : 1);
    const h = (.61 + 1.16*t) * height;
    plates.push({
      id: i, c: [-5.01 + 9.33*t, (t-.5)*.74*height, 0], u: [.48*r, 0, .88*r], v: [0,h,0],
      color: selected ? rgb('#00ffdc') : spectrum(t), selected,
      material: 0, end: !i || i === count-1, t,
    });
  }
  return plates;
}

export function board(selected, selectedUnit = null) {
  const faces = [], blocks = [];
  const copper = rgb('#377ad2');
  const unitCounts = [0, 0, 0, 0, 0];
  function block(x, z, w, d, y, id) {
    const color = id < 0 ? copper : rgb(banks[id].color);
    const unitIndex = id >= 0 ? unitCounts[id]++ : 0;
    const c = [x, y, z], u = [w,0,0], v = [0,0,d];
    const top = { c, u, v, color, id, unitIndex,
      selected: selected === id && (selectedUnit == null || selectedUnit === unitIndex),
      material: id < 0 ? 2 : 4 };
    const base = id < 0 ? -.51 : -.23;
    for (const side of [-1, 1]) {
      const face = { ...top, material: 3, v: [0, (y-base)/2, 0] };
      faces.push({ ...face, c: [x+side*w, (y+base)/2, z], u: v },
        { ...face, c: [x, (y+base)/2, z+side*d], u });
    }
    faces.push(top);
    if (id >= 0) blocks.push(top);
  }
  block(0, 0, 3.88, 2.63, -.23, -1);
  block(0, 0, .42, 2.24, .12, 4);
  for (const x of [-1, 1]) {
    for (const z of [-1, 1]) {
      block(2.8*x, 1.39*z, .71, .78, .25, 1);
      for (let i = 0; i < 6; i++) {
        block((.82 + (i % 3)*.445)*x, (.63 + Math.floor(i/3)*.63)*z, .176, .261, .08, 2);
      }
      for (let i = 0; i < 2; i++) block((.95 + i*.692)*x, 1.965*z, .3, .217, -.008, 3);
    }
  }
  block(2.79, 0, .56, .345, .18, 0);
  return { faces, blocks };
}

// Rectilinear PCB bus segments linking SRAM (center) to MME, TPC, eDMA and ARC 49.
export const buses = (() => {
  const list = [];
  list.push({ a: [.42, .12, 0], b: [2.23, .18, 0], bank: 0, dir: 1 });
  for (const x of [-1, 1]) {
    for (const z of [-1, 1]) {
      list.push({ a: [.42*x, .12, 1.635*z], b: [2.09*x, .22, 1.635*z], bank: 1, dir: 1 });
      list.push({ a: [.42*x, .12, .945*z], b: [1.71*x, .08, .945*z], bank: 2, dir: 1 });
      list.push({ a: [.42*x, .12, 1.965*z], b: [1.64*x, -.008, 1.965*z], bank: 3, dir: -1 });
    }
  }
  return list;
})();

function pickBlock(items, cam, x, y) {
  let best = null, score = Infinity;
  for (const p of items) {
    const [a,b,c,d] = [[-1,-1],[1,-1],[1,1],[-1,1]].map(([u,v]) => cam.project(at(p,u,v)));
    const sides = [a,b,c,d,a];
    const crosses = sides.slice(0,4).map(([l,t], i) =>
      (x-l)*(sides[i+1][1]-t) - (y-t)*(sides[i+1][0]-l));
    if (crosses.some(n => n > 0) && crosses.some(n => n < 0)) continue;
    const [px, py] = cam.project(p.c);
    const dist = (px-x)**2 + (py-y)**2;
    if (dist < score) { score = dist; best = p; }
  }
  return best;
}

export function hit(items, cam, x, y) {
  const p = pickBlock(items, cam, x, y);
  return p ? p.id : null;
}

// The specific board unit under the pointer: which bank, and which unit in it.
export function hitUnit(items, cam, x, y) {
  const p = pickBlock(items, cam, x, y);
  return p && p.id >= 0 ? { bank: p.id, unit: p.unitIndex ?? 0 } : null;
}
