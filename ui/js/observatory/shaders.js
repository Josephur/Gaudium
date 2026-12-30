// The observatory's WebGL shaders.
//
// Premultiplied glass and additive light. Pixel distances use derivatives
// so the rims stay fine at fractional zoom and during dynamic resolution.
const prologue = `#version 300 es
precision highp float;
`;
const camera = `
uniform mat3 axes;
uniform vec4 lens; // CSS width, height, focal scale, focus Y
uniform float distanceToEye;
uniform float density;
vec4 project(vec3 p) {
  vec3 v = p * axes;
  float w = 1. - v.z / distanceToEye;
  return vec4(v.xy * (2. * lens.z) / lens.xy + vec2(0., 1. - 2.*lens.w/lens.y)*w, 0., w);
}
`;
export const screen = prologue + `
out vec2 uv;
void main() {
  uv = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
  gl_Position = vec4(uv * 2. - 1., 0., 1.);
}
`;

export const floor = prologue + `
in vec2 uv;
out vec4 o;
uniform float aspect;
uniform float horizon;
void main() {
  float z = horizon - uv.y;
  if (z <= 0.) discard;
  vec2 ground = vec2((uv.x-.5)*aspect, .6) / (z+.06);
  vec2 p = ground * 2.3;
  vec2 line = abs(fract(p-.5)-.5)/max(fwidth(p), vec2(.0001));
  float grid = max(0., 1.-min(line.x,line.y));
  float edge = smoothstep(.015,.18,z)*(1.-smoothstep(.28,.73,z));
  vec3 ice = mix(vec3(.04,.60,.85), vec3(.29,.32,1.), uv.x);
  o = vec4(ice * (.19*grid*edge+.021*edge), edge*.1);
}
`;

export const window = prologue + camera + `
layout(location=0) in vec3 origin;
layout(location=1) in vec3 u;
layout(location=2) in vec3 v;
layout(location=3) in vec3 shade;
layout(location=4) in vec4 style;
out vec2 uv;
flat out vec3 tone;
flat out vec4 surface;
void main() {
  vec2 corner = vec2(gl_VertexID & 1, gl_VertexID >> 1)*2.-1.;
  uv = corner * (style.x == 0. ? vec2(1.44,1.12) : vec2(1.));
  gl_Position = project(origin + uv.x*u + uv.y*v);
  tone = shade;
  surface = style;
  if (style.x == 5.) {
    vec4 a = project(origin+v), b = project(origin-v);
    vec2 axis = (a.xy/a.w-b.xy/b.w)*lens.xy;
    vec2 side = normalize(vec2(-axis.y,axis.x)+vec2(1e-8));
    vec4 l = project(origin-u), r = project(origin+u);
    float width = .5*density*abs(dot(side,lens.xy*(r.xy/r.w-l.xy/l.w)));
    surface.w = 1.-smoothstep(1.5,8.,width);
    gl_Position = corner.y > 0. ? a : b;
    gl_Position.xy += side*corner.x*gl_Position.w*8./(lens.xy*density);
    if (width >= 8.) gl_Position = vec4(2.,2.,0.,1.);
  }
}
`;

export const glass = prologue + `
in vec2 uv;
flat in vec3 tone;
flat in vec4 surface; // material, selected, endpoint, position
out vec4 o;
uniform float density;
uniform float clarity;
float random(vec2 p) {
  vec3 a = fract(vec3(p.xyx)*vec3(.1031,.1030,.0973));
  a += dot(a,a.yzx+33.33);
  return fract((a.x+a.y)*a.z);
}
float sdf(vec2 p, vec2 b, float r) {
  vec2 q = abs(p) - b + r;
  return length(max(q,0.)) + min(max(q.x,q.y),0.) - r;
}
float dots(vec2 p) {
  vec2 delta = (fract(p)-.5)/max(fwidth(p), vec2(.0001));
  return exp2(-3.7*dot(delta,delta)/(density*density));
}
void main() {
  float mat = surface.x;
  float picked = surface.y;
  float end = surface.z;
  float t = surface.w;
  vec2 q = uv*.5+.5;
  if (mat == 1.) {
    // A reflection fades and scatters away from the foot of each wafer.
    float depth = 1.-q.y;
    float ripple = random(floor(gl_FragCoord.xy/vec2(1.,1.7)));
    float sheen = exp2(-4.*depth) * (.86 + .14*ripple);
    float r = abs(uv.x + depth*.28 + depth*(ripple-.5)*.25);
    float strip = exp2(-r*4.) + exp2(-abs(r-.64)*24.)*.78;
    o = vec4(tone*sheen*strip*(.45*clarity + picked*.77 + end*.36), 0.);
    return;
  }
  if (mat == 5.) {
    float d = abs(uv.x)*4.;
    float edge = (exp2(-1.8*d*d)+.24*exp2(-d*1.17))*t;
    o = vec4((tone+vec3(.13))*edge*(.94+.78*picked),.57*edge);
    return;
  }
  if (mat >= 2.) {
    // Oblique, beveled metallic packages and a lithographic backplane.
    vec2 width = max(fwidth(uv),vec2(.0001));
    vec2 dist = (1.-abs(uv))/width;
    float edge = max(0.,min(dist.x,dist.y)) / density;
    float metal = .11 + .09*q.y + .07*q.x;
    vec3 fill = vec3(.006,.016,.054) + tone*metal;
    float glow = exp2(-edge*.34);
    float line = 1.-smoothstep(.22,1.3,edge);
    if (mat == 2.) {
      vec2 trace = q*vec2(64.,44.);
      vec2 lanes = abs(fract(trace)-.5)/max(fwidth(trace),vec2(.0001));
      float grid = max(0.,1.-min(lanes.x,lanes.y));
      fill = vec3(.018,.047,.12) + tone*(.26*grid + .76*dots(trace));
      vec2 track = abs(uv)*vec2(120.,80.);
      vec2 bus = abs(fract(track)-.5)/max(fwidth(track),vec2(.0001));
      if (track.y < 6. || abs(track.x-18.) < 3. || abs(track.y-52.) < 3.) {
        fill += vec3(.17,.73,1.)*.76*max(0.,1.-min(bus.x,bus.y));
      }
    } else if (mat == 3.) {
      fill = tone * (.022 + .045*q.y + .06*pow(max(0.,cos(uv.x*55.)),6.));
    } else {
      vec2 p = q * 12.;
      float etch = max(0.,1.-abs(fract(p.y)-.5)/max(.01,fwidth(p.y)));
      float detail = (etch*.25+dots(p))*(.45+.45*random(floor(p)));
      fill = vec3(.004,.012,.036) + tone * (.035 + .025*q.y + detail*.12 + picked*.16);
    }
    float g = mat >= 3. ? .06 : .22;
    float rim = mat >= 3. ? .24 : .92;
    float spec = mat >= 3. ? .07 : .2;
    o = vec4(fill + tone*(g*glow + rim*line + picked*.45*glow) + vec3(spec*line),1.);
    return;
  }
  vec2 size = vec2(.415,1.);
  float s = sdf(uv*size, size, .084);
  float dist = s / (max(.00001,fwidth(s))*density);
  float edge = abs(dist);
  float mask = 1.-smoothstep(-.55,.55,dist);
  float rim = 1.-smoothstep(.09,.95 + .52*picked + .24*end,edge);
  float glow = exp2(-edge * (.74 - .29*picked));
  float light = pow(max(0.,q.y),6.) + pow(max(0.,1.-q.y),16.);
  vec2 pattern = q*vec2(16., floor(27.+t*29.));
  float dotGrid = dots(pattern)*(.48+.68*random(floor(pattern)+t));
  float detail = mask*dotGrid*(.54*clarity + picked*.7)*(1.-smoothstep(2.,5.,fwidth(pattern.x)));
  float fresnel = pow(abs(uv.x),6.);
  float wash = .025 + .025*q.x + .066*light + .047*fresnel;
  float opacity = .136 + .055*light + .52*picked + .12*end;
  vec3 fill = tone * (wash*(1.+1.2*picked) + .027*picked) + vec3(.002,.004,.012);
  vec3 shine = tone * (.21*glow + picked*.73*glow + .36*rim + .29*light*rim + .26*end*rim);
  shine += vec3(.63,.93,1.) * (.07*rim + .27*light*rim + .79*rim*picked);
  shine += (tone + vec3(.19))*detail;
  float lightScale = mix(clarity,1.,picked);
  o = vec4((fill*mask + shine)*lightScale, min(1., mask*opacity + .53*rim + .42*detail));
}
`;

const paths = camera + `
uniform vec3 anchor;
uniform float height;
uniform float selected;
uniform float lanes;
uniform float committed;
uniform float time;
out vec3 tint;
out float power;
float rand(float x) { return fract(sin(x*318.19+2.76)*3521.4); }
vec3 path(float t, float lane) {
  float fan = lanes == 1. ? 0. : (lane/(lanes-1.)-.5)*1.42;
  float off = t - selected;
  float focus = exp2(-off*off * (off < 0. ? 187. : 97.));
  float tail = sin(t*3.14159);
  float phase = lane*2.4 + 33.*t;
  vec3 center = vec3(-5.01+9.33*t, (t-.5)*.74*height/(.61+1.16*selected), 0.);
  vec3 base = vec3(0., sin(phase)*.117 + fan*.12 + .038*cos(13.*t), .078*cos(lane+t*27.))*tail;
  vec3 target = vec3(0., fan*height, 0.) + anchor;
  return center + mix(base, target, focus);
}
void light(float t, float lane) {
  float d = abs(t-selected);
  float weight = lane < committed ? 1. : .31;
  vec3 cyan = vec3(.07,.9,1.);
  vec3 ice = mix(cyan,vec3(.18,.41,1.), smoothstep(.58,.9,t));
  ice = mix(ice,vec3(1.,.44,.11),smoothstep(.905,.985,t));
  tint = mix(ice,vec3(.02,1.,.9), exp2(-d*22.));
  power = weight * min(1., 11./lanes) * (.53 + .73*exp2(-d*16.));
}
`;

// Beam paths are cached with the plates. Only the drifting sparks and the
// data points need a new draw for each animation frame.
export const beam = prologue + paths + `
out float side;
void main() {
  float t = float(gl_VertexID / 2)/256.;
  float lane = float(gl_InstanceID);
  side = float(gl_VertexID & 1)*2.-1.;
  light(t,lane);
  vec4 p = project(path(t,lane));
  p.y += side*7.*p.w/lens.y;
  gl_Position = p;
  power *= .82 + .18*sin(t*1060.+lane*12.);
}
`;
export const thread = prologue + `
in vec3 tint;
in float power;
in float side;
out vec4 o;
void main() {
  float d = abs(side);
  float key = exp2(-d*d*56.);
  o = vec4((tint*(.64*key + .38*exp2(-d*5.)) + vec3(key*.21))*power,0.);
}
`;

export const spark = prologue + paths + `
uniform int kind;
uniform vec3 marks[16]; // local U, V and intensity
uniform vec3 focusPoint;
uniform vec3 basisU;
uniform vec3 basisV;
uniform vec4 unitState[5];
uniform vec4 busA[13];
uniform vec4 busB[13];
out float shape;
void main() {
  float lane = float(gl_InstanceID);
  float i = float(gl_VertexID);
  float seed = i + lane*178.;
  float a = rand(seed), b = rand(seed+9401.);
  float t = fract(a + time*(.096+.07*b));
  float size;
  vec3 p;
  shape = 0.;
  light(t, lane);
  if (kind == 0) {
    p = path(t,lane);
    float spread = (i < 93. ? .024 : .39) * (1. - exp2(-abs(t-selected)*43.));
    p.yz += (vec2(rand(seed+44.),b)-.5)*spread;
    size = 2.6 + rand(seed+626.)*4.;
    power *= (.3+.65*b+.35*sin(time*2.9+seed)) * (i < 93. ? 1. : .55);
  } else if (kind == 1) {
    p = path(selected,i);
    size = 27.;
    power = (i < committed ? 1. : .26)*(.91+.09*sin(i+time*3.));
    tint = vec3(0.,1.,.91);
    shape = 1.;
  } else if (kind == 2) {
    p = path(i,0.);
    size = 92.;
    tint = i == 0. ? vec3(0.,1.,.9) : vec3(1.,.46,.08);
    power = .95+.05*sin(time*2.7);
    shape = 2.;
  } else if (kind == 3) {
    vec3 mark = marks[gl_VertexID];
    p = focusPoint + basisU*mark.x + basisV*mark.y;
    size = 12.;
    tint = vec3(0.,1.,.84);
    power = mark.z;
    shape = 1.;
  } else if (kind == 4) {
    vec4 st = unitState[0];
    p = focusPoint;
    size = mix(42., 78., st.x);
    vec3 okTone = vec3(1., .46, .06);
    vec3 warnTone = vec3(1., .24, .05);
    tint = mix(okTone, warnTone, st.z);
    float pulse = st.z > .5 ? (.55 + .45*sin(time*6.5)) : (.85 + .15*sin(time*3.));
    power = (.12 + .88*st.x) * pulse;
    shape = 2.;
  } else {
    int bus = gl_InstanceID;
    vec4 A = busA[bus], B = busB[bus];
    int bank = int(A.w + .5);
    vec4 st = unitState[bank];
    float flow = st.w;
    float dir = B.w;
    float u = fract(a + time * (.18 + .52 * flow) * (0.8 + 0.3 * b) * dir);
    p = mix(A.xyz, B.xyz, u);
    p.y += .02;
    size = 4.2 + 5.5 * flow * (.6 + .4*b);
    vec3 baseTint = bank == 0 ? vec3(1., .74, .38)
      : bank == 1 ? vec3(.65, .53, 1.)
      : bank == 2 ? vec3(.22, .9, 1.)
      : vec3(1., .47, .83);
    tint = mix(baseTint, vec3(1., .44, .12), st.z * .75);
    power = flow * (.45 + .65 * sin(u * 3.14159)) * (.68 + .32 * sin(time * 3. + seed));
    shape = 0.;
  }
  gl_PointSize = max(1., size*density*clamp(lens.z/97.,.54,1.6));
  gl_Position = project(p);
}
`;

export const chipGlow = prologue + `
in vec2 uv;
flat in vec3 tone;
flat in vec4 surface; // bank, selected, unitIndex, 0
out vec4 o;
uniform float density;
uniform float time;
uniform vec4 unitState[5];
uniform float coreLevel[24];
float random(vec2 p) {
  vec3 a = fract(vec3(p.xyx)*vec3(.1031,.1030,.0973));
  a += dot(a,a.yzx+33.33);
  return fract((a.x+a.y)*a.z);
}
float dots(vec2 p) {
  vec2 delta = (fract(p)-.5)/max(fwidth(p), vec2(.0001));
  return exp2(-3.7*dot(delta,delta)/(density*density));
}
void main() {
  int bank = int(surface.w + .5);
  float picked = surface.y;
  int idx = int(surface.z + .5);
  vec4 st = unitState[bank];
  float act = st.x;
  vec2 q = uv * .5 + .5;
  float shimmer = 1.;
  if (bank == 2) {
    act *= coreLevel[clamp(idx, 0, 23)];
    shimmer = .88 + .12 * sin(time * 3.6 + float(idx) * .7);
  } else if (bank == 1) {
    float pairWave = .86 + .14 * sin(time * 4.2 + float(idx) * 1.57);
    act *= mix(1., pairWave, clamp(st.y * 2., 0., 1.));
    shimmer = .9 + .1 * sin(time * 2.4 + q.x * 4. + float(idx));
  } else if (bank == 3) {
    float pair = floor(float(idx) * .5);
    float sub = st.z > .5 ? 1. : (.58 + .42 * max(0., cos(time * 3.4 + pair * 1.4)));
    act *= sub;
    shimmer = st.z > .5 ? (.72 + .28 * sin(time * 6.)) : 1.;
  } else if (bank == 4) {
    float wave = .75 + .25 * sin(q.y * 12. - time * 4.5);
    float wave2 = .75 + .25 * sin(q.y * 12. + time * 4.5);
    shimmer = .65 + .35 * max(wave, wave2);
  } else {
    shimmer = st.z > .5 ? (.65 + .35 * sin(time * 6.5)) : (.85 + .15 * sin(time * 3.5));
  }
  vec2 width = max(fwidth(uv), vec2(.0001));
  vec2 dist = (1. - abs(uv)) / width;
  float edge = max(0., min(dist.x, dist.y)) / density;
  float glow = exp2(-edge * .26);
  float line = 1. - smoothstep(.2, 1.35, edge);
  vec2 p = q * (bank == 4 ? vec2(6., 26.) : vec2(10., 10.));
  float grid = dots(p) * (.55 + .45 * random(floor(p)));
  vec3 c = tone;
  if (bank == 1 && st.y > .05) {
    c = mix(c, vec3(.44, .76, 1.), st.y * .45 * (.5 + .5 * sin(time * 3. + float(idx))));
  }
  c = mix(c, vec3(1., .46, .12), st.z * (.58 + .32 * sin(time * 5.8)));
  float power = act * shimmer;
  vec3 body = c * ((.24 + .32 * grid) * power + .18 * picked * act);
  vec3 rim = (c * (.72 * line + .48 * glow) + vec3(.25 * line)) * (power + .25 * picked * act);
  o = vec4((body + rim) * 1.05, 0.);
}
`;

export const chipBus = prologue + camera + `
uniform vec4 busA[13];
uniform vec4 busB[13];
uniform vec4 unitState[5];
uniform float time;
out vec3 tint;
out float power;
out float side;
void main() {
  int bus = gl_InstanceID;
  float t = float(gl_VertexID / 2) / 31.;
  side = float(gl_VertexID & 1) * 2. - 1.;
  vec4 A = busA[bus], B = busB[bus];
  int bank = int(A.w + .5);
  vec4 st = unitState[bank];
  float flow = st.w;
  float dir = B.w;
  vec3 pos = mix(A.xyz, B.xyz, t);
  pos.y += .015;
  vec3 span = normalize(B.xyz - A.xyz);
  vec4 p = project(pos);
  vec4 p2 = project(pos + span * .05);
  vec2 d = normalize(p2.xy / p2.w - p.xy / p.w + vec2(1e-6));
  vec2 perp = vec2(-d.y, d.x);
  p.xy += perp * side * 9. * p.w / lens.xy;
  gl_Position = p;
  vec3 baseTint = bank == 0 ? vec3(1., .74, .38)
    : bank == 1 ? vec3(.65, .53, 1.)
    : bank == 2 ? vec3(.22, .9, 1.)
    : vec3(1., .47, .83);
  tint = mix(baseTint, vec3(1., .44, .12), st.z * .75);
  float pulse = .4 + .6 * sin(t * 18. - time * (2.5 + 6.5 * flow) * dir);
  power = (.08 + .84 * flow * pulse) * sin(t * 3.14159);
}
`;
export const cellGlow = prologue + `
in vec2 uv;
flat in vec3 tone;
flat in vec4 surface; // material (6 square, 7 whole sheet), selected, intensity, layer t
out vec4 o;
uniform float time;
void main() {
  float picked = surface.y;
  float power = surface.z;
  float t = surface.w;
  float phaseA = fract(time * .36);
  float phaseB = fract(phaseA + .5);
  float dA = min(abs(t - phaseA), 1. - abs(t - phaseA));
  float dB = min(abs(t - phaseB), 1. - abs(t - phaseB));
  float crest = max(exp2(-dA * dA * 36.), .72 * exp2(-dB * dB * 36.));
  if (surface.x == 7.) {
    // One soft light over the whole sheet: a single value per layer was recorded.
    vec2 r = max(abs(uv*vec2(.415,1.)) - vec2(.331,.916), 0.);
    float edge = dot(r,r)*142.; // 1 on the rounded rim of the sheet
    if (edge > 1.) discard;
    float lit = (.18+.82*power) * (.1+.9*crest*crest) * (picked > .5 ? .6 : 1.);
    float body = .27 - .06*dot(uv,uv);
    float line = edge*edge*edge*edge*.5;
    o = vec4((mix(tone,vec3(.86,1.,.98),.22)*body + tone*line) * lit,0.);
    return;
  }
  vec2 q = abs(uv);
  vec2 b = vec2(.82);
  vec2 d2 = max(q - b, 0.);
  float sd = length(d2) + min(max(q.x - b.x, q.y - b.y), 0.) - .14;
  float fill = 1. - smoothstep(-.06, .08, sd);
  float rim = exp2(-max(0., sd + .04) * 9.5);
  float wave = .46 + .54 * crest;
  float amp = power * (picked > .5 ? max(.92, wave) : wave * .88);
  vec3 core = mix(tone, vec3(.86, 1., .98), picked > .5 ? .58 : .32);
  vec3 col = core * fill * (picked > .5 ? 1.35 : 1.02) + tone * rim * (picked > .5 ? .72 : .42);
  o = vec4(col * amp, 0.);
}
`;

export const mote = prologue + `
in vec3 tint;
in float shape;
in float power;
out vec4 o;
void main() {
  vec2 d = gl_PointCoord*2.-1.;
  float r = dot(d,d);
  float core = shape == 2. ? 115. : shape == 1. ? 21. : 9.;
  float a = exp2(-r*core);
  vec3 c = (vec3(1.24)+tint)*a + tint*(.62*exp2(-5.*r));
  if (shape == 2.) {
    float crosshair = exp2(-abs(d.y)*99.) + .4*exp2(-abs(d.x)*140.);
    c += crosshair*exp2(-r*5.)*(vec3(.6)+tint);
  }
  o = vec4(c*power,0.);
}
`;

// Two separable, bilinear passes at reduced resolution soften the rim
// lights. No multisample resolve, floating-point targets or GPU readback.
export const blur = prologue + `
uniform sampler2D image;
uniform vec2 stride;
in vec2 uv;
out vec4 o;
void main() {
  vec4 c = texture(image,uv)*.227027;
  c += (texture(image,uv+stride*1.384615)+texture(image,uv-stride*1.384615))*.316216;
  c += (texture(image,uv+stride*3.230769)+texture(image,uv-stride*3.230769))*.07027;
  o = c;
}
`;
export const compose = prologue + `
uniform sampler2D image;
uniform sampler2D bloom;
in vec2 uv;
out vec4 o;
void main() {
  vec4 base = texture(image,uv);
  vec3 soft = texture(bloom,uv).rgb;
  o = vec4(base.rgb + soft*.61,base.a);
}
`;
