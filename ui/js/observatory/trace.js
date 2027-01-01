// Reads and checks the observatory's records.
//
// Each accepted frame comes from the same versioned stream as the agent CLI.
// An incomplete sample is a gap. No expert IDs or firing times are inferred.
export const SCHEMA = 'gaudium.observatory.v1';
export const MAX_FRAMES = 4096;
// The depth the reader keeps, the widest step of any engine and the most lanes of a load, with room.
const MAX_LAYERS = 64, MAX_ROWS = 64, MAX_LANES = 64;
export const LIVE_PAGE_MS = 350;
// A page in a hidden tab asks less often, but well within the 10 s for which the server goes on
// recording cells. Recording costs the model a little each step, so a forgotten tab stops asking.
export const HIDDEN_PAGE_MS = 4000;
export const HIDDEN_LIMIT_MS = 15*60000;
// The steps of another lane a run is waited for before it counts as over.
const WAITS = 8;

// Pace a received page at the recorded readout times. Limit the delay
// after a slow poll to one interval. Advancing by timestamps coalesces
// fast steps on slow displays without inventing data between observations.
export function livePlayback(frames, previous) {
  const last = frames.at(-1);
  const origin = Math.max(
    frames[0].elapsed_us, last.elapsed_us - LIVE_PAGE_MS*1000,
    previous?.run === last.run ? previous.elapsed_us : 0,
  );
  let index = 0;
  return ms => {
    const until = origin + Math.max(0,ms)*1000;
    while (index+1 < frames.length && frames[index+1].elapsed_us <= until) index++;
    return index;
  };
}
export const clamp = (n, min, max) => Math.min(max, Math.max(min, n));
export const ms = us => (us / 1000).toFixed(us < 100000 ? 2 : 1);
export const bf16 = bits => bits >= 0x7f80 ? null :
  (bits & 127 | (bits < 128 ? 0 : 128)) * 2 ** (Math.max(1, bits >> 7) - 134);
export const CELL_ENCODING = 'bf16-u8-v1';
// Gaudi 2 on-chip SRAM capacity. A frame may optionally carry `sram_used`
// (bytes of it the step's program planned); most captures do not.
export const SRAM_CAPACITY = 48 * 1024 * 1024;
export const cellValue = byte => byte === 0 ? 0 : byte >= 255 ? null : bf16(0x3800 + (byte << 4));

const B64 = new Int8Array(128).fill(-1);
for (let i = 0; i < 64; i++) B64['ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/'.charCodeAt(i)] = i;

export function decodeBase64(text) {
  if (typeof text !== 'string' || !text.length || text.length % 4) throw new Error('Invalid base64');
  const pad = text.endsWith('==') ? 2 : text.endsWith('=') ? 1 : 0;
  const out = new Uint8Array((text.length >> 2) * 3 - pad);
  let j = 0;
  for (let i = 0; i < text.length; i += 4) {
    const a = text.charCodeAt(i), b = text.charCodeAt(i + 1), c = text.charCodeAt(i + 2), d = text.charCodeAt(i + 3);
    const last = i + 4 === text.length;
    const va = a < 128 ? B64[a] : -1, vb = b < 128 ? B64[b] : -1;
    const vc = last && pad >= 2 && c === 61 ? 0 : (c < 128 ? B64[c] : -1);
    const vd = last && pad >= 1 && d === 61 ? 0 : (d < 128 ? B64[d] : -1);
    if (va < 0 || vb < 0 || vc < 0 || vd < 0) throw new Error('Invalid base64');
    const n = (va << 18) | (vb << 12) | (vc << 6) | vd;
    out[j++] = (n >> 16) & 255;
    if (j < out.length) out[j++] = (n >> 8) & 255;
    if (j < out.length) out[j++] = n & 255;
  }
  return out;
}

const cellCache = new WeakMap();
export function cellBytes(f) {
  if (!f?.cells) return null;
  let bytes = cellCache.get(f.cells);
  if (!bytes) {
    bytes = decodeBase64(f.cells.data);
    cellCache.set(f.cells, bytes);
  }
  return bytes;
}

export function topCells(bytes, offset, count, k = 8) {
  const best = [];
  for (let i = 0; i < count; i++) {
    const v = bytes[offset + i];
    if (!v) continue;
    let pos = best.length;
    while (pos > 0 && v > best[pos - 1].v) pos--;
    if (pos < k) {
      best.splice(pos, 0, { id: i, v });
      if (best.length > k) best.pop();
    }
  }
  return best;
}

// The strongest committed value of each layer. A nonfinite one is null.
export const layerPeaks = f => f.bf16_peaks?.map(row => {
  let best = 0;
  for (let j = 0; j < Math.min(row.length, f.committed); j++) {
    const v = bf16(row[j]);
    if (v == null) return null;
    if (v > best) best = v;
  }
  return best;
});
export const logRange = values => Math.log1p(Math.max(0, ...values.filter(v => v != null))) || 1;

// How bright the whole sheet of each layer is, from 0 to 1, on a step that recorded no
// experts and no cells. It says nothing about single channels.
export function sheetLevels(f) {
  if (f?.sample !== 'ok' || f.routes || f.cells || !f.bf16_peaks) return null;
  const peaks = layerPeaks(f), range = logRange(peaks);
  return peaks.map(v => v == null ? null : Math.log1p(v) / range);
}

export const expertCount = f => f?.experts ?? 256;
export const routeSlots = f => f?.routes?.[0]?.length ?? 8;

function numbers(input, names) {
  const result = {};
  for (const key of names.split(' ')) {
    if (!Number.isSafeInteger(input?.[key]) || input[key] < 0 || input[key] >= 2**48) throw new Error('Invalid trace field ' + key);
    result[key] = input[key];
  }
  return result;
}

// What a frame samples: expert slots or activation peaks. The engine names it.
// Captures of before it did are told apart by the one routed model of that time.
export const routed = f => 'kind' in f ? f.kind === 'routed' : f.model === 'Qwen4-35B-A3B';
// Rows of the step the reader sampled: its leading ones, or all of them.
export const sampledRows = f => f.sampled_rows ?? f.rows;

export function frame(input) {
  const { schema, run, phase, backend, model, precision, sample } = input ?? {};
  const moe = routed(input ?? {});
  if (schema !== SCHEMA || typeof run !== 'string' || !/^[\w.-]{1,80}$/.test(run) ||
      backend !== 'direct' || !['BF16', 'FP8', 'FP8-WO-BF16', 'HYBRID-MOE-FP8', 'LBF16'].includes(precision) ||
      typeof model !== 'string' || !/^[^\p{Cc}]{1,120}$/u.test(model) ||
      ('kind' in input && !['routed', 'dense'].includes(input.kind)) ||
      !['prefill', 'ok', 'idle', 'invalid', 'late', 'busy', 'fault'].includes(sample)) {
    throw new Error('Expected a Gaudium Direct v1 capture');
  }
  const f = { schema, run, phase, backend, model, precision, sample,
    ...numbers(input, 'step layers position rows committed prompt reused wall_us elapsed_us ttft_us arc sample_us arc_ticks dropped') };
  if ('kind' in input) f.kind = input.kind;
  if ('experts' in input) {
    Object.assign(f, numbers(input, 'experts'));
    if (!moe || f.experts < 1 || f.experts > 4096) throw new Error('Invalid expert count');
  }
  if ('lane' in input || 'lanes' in input) {
    Object.assign(f, numbers(input, 'lane lanes'));
    if (f.lane >= f.lanes || f.lanes > MAX_LANES) throw new Error('Invalid lane');
  }
  const prefill = f.step === 0;
  if (f.arc !== 49 || f.layers < 1 || f.layers > MAX_LAYERS || f.reused > f.prompt || !f.prompt ||
      f.committed < 1 || (prefill && f.committed !== 1) || f.ttft_us > f.elapsed_us || f.wall_us > f.elapsed_us ||
      phase !== (prefill ? 'prefill' : 'decode') || (sample === 'prefill') !== prefill ||
      (!prefill && (f.rows < 1 || f.rows > MAX_ROWS || f.committed > f.rows))) {
    throw new Error('Inconsistent step geometry');
  }
  for (const part of ['target', 'draft']) {
    f[part] = numbers(input[part], 'runs submit_us doorbell_ns increments patched skipped passthrough');
  }
  if ('host' in input) f.host = numbers(input.host, 'prepare_us upload_us readout_us');
  if ('sram_used' in input) {
    Object.assign(f, numbers(input, 'sram_used'));
    if (f.sram_used > SRAM_CAPACITY) throw new Error('Invalid SRAM usage');
  }
  if ('sram_capacity' in input) {
    Object.assign(f, numbers(input, 'sram_capacity'));
    if (!f.sram_capacity || f.sram_capacity > SRAM_CAPACITY ||
        (f.sram_used != null && f.sram_used > f.sram_capacity)) {
      throw new Error('Invalid SRAM capacity');
    }
  }
  const hasRoutes = 'routes' in input, hasPeaks = 'bf16_peaks' in input, hasCells = 'cells' in input;
  if (sample !== 'ok') {
    if (hasRoutes || hasPeaks || hasCells) throw new Error('Inconsistent sample payload');
  } else if (moe) {
    if (!hasRoutes || hasCells) throw new Error('Inconsistent sample payload');
  } else if (hasRoutes || !hasPeaks) {
    throw new Error('Inconsistent sample payload');
  }
  if (sample === 'ok') {
    if (hasRoutes) {
      const experts = f.experts ?? 256;
      const data = input.routes;
      const k = Array.isArray(data?.[0]) ? data[0].length : 0;
      if (!Array.isArray(data) || data.length !== f.layers || k < 1 || k > experts ||
          !data.every(row => Array.isArray(row) && row.length === k && new Set(row).size === k &&
            row.every(v => Number.isInteger(v) && v >= 0 && v < experts))) {
        throw new Error('Invalid layer data');
      }
      f.routes = data;
    }
    if (hasPeaks) {
      if ('sampled_rows' in input) {
        Object.assign(f, numbers(input, 'sampled_rows'));
        if (f.sampled_rows < 1 || f.sampled_rows > f.rows) throw new Error('Invalid sampled rows');
      }
      const data = input.bf16_peaks;
      const cols = sampledRows(f);
      if (!Array.isArray(data) || data.length !== f.layers ||
          !data.every(row => Array.isArray(row) && row.length === cols &&
            row.every(v => Number.isInteger(v) && v >= 0 && v < 32768))) {
        throw new Error('Invalid layer data');
      }
      if (input.channels !== 16) throw new Error('Unexpected sample width');
      f.channels = 16;
      f.bf16_peaks = data;
    } else if ('sampled_rows' in input) {
      throw new Error('Invalid sampled rows');
    }
    if (hasCells) {
      const c = input.cells;
      const nums = numbers(c, 'count hidden row');
      if (nums.count < 1 || nums.count > 256 || nums.hidden < nums.count || nums.hidden > 65536 ||
          nums.row >= f.committed || c?.encoding !== CELL_ENCODING || typeof c?.data !== 'string') {
        throw new Error('Invalid cell data');
      }
      const bytes = decodeBase64(c.data);
      if (bytes.length !== f.layers * nums.count) throw new Error('Invalid cell data');
      f.cells = { ...nums, encoding: CELL_ENCODING, data: c.data };
      cellCache.set(f.cells, bytes);
    }
  }
  return f;
}

export function parseTrace(text) {
  const s = text.trim();
  if (!s) throw new Error('This trace is empty');
  let parsed;
  try { parsed = JSON.parse(s); }
  catch {
    const lines = s.split(/\n/).filter(line => line.trim());
    if (lines.length > MAX_FRAMES) throw new Error('Open a window of up to 4,096 records');
    parsed = lines.map(line => JSON.parse(line));
  }
  if (parsed?.frames && parsed.schema !== SCHEMA) throw new Error('Unknown trace schema');
  const data = Array.isArray(parsed) ? parsed : parsed?.frames ?? [parsed];
  if (!Array.isArray(data) || !data.length) throw new Error('This trace has no steps');
  if (data.length > MAX_FRAMES) throw new Error('Open a window of up to 4,096 records');
  return ordered(data.map(frame));
}

// Check across page boundaries too. A suffix may begin mid-run.
export function ordered(records) {
  const last = new Map();
  for (const f of records) {
    const prev = last.get(f.run);
    if (prev && (f.step <= prev.step || f.elapsed_us < prev.elapsed_us || f.dropped < prev.dropped || prev.model !== f.model ||
        prev.layers !== f.layers || routed(prev) !== routed(f) ||
        prev.precision !== f.precision || prev.lane !== f.lane || f.prompt !== prev.prompt || f.ttft_us !== prev.ttft_us)) {
      throw new Error('Trace steps are out of order or mixed');
    }
    last.set(f.run, f);
  }
  return records;
}

// The run a live view follows. Several lanes write their steps in turn, so the shown run stays until
// its lane takes another request, or the other lanes went on for some steps without it.
export function followed(records, shown) {
  const latest = records.at(-1).run;
  const at = records.findLastIndex(f => f.run === shown);
  if (at < 0) return latest;
  const since = new Map();
  for (const f of records.slice(at+1)) {
    if (f.lane === records[at].lane) return latest;
    since.set(f.run, (since.get(f.run) ?? 0) + 1);
  }
  return Math.max(0, ...since.values()) > WAITS ? latest : shown;
}

// The newest records a live view keeps: as many steps of every lane as of one.
export const kept = records => records.slice(-Math.min(MAX_FRAMES, 512*(records.at(-1)?.lanes ?? 1)));

// A prefill result predicts the first token. Only decode steps belong on
// the same millisecond axis. Retain TTFT separately, including cropped runs.
export function windowFor(records, selectedRun) {
  const run = selectedRun ?? records.at(-1)?.run;
  const all = records.filter(f => f.run === run);
  const decode = all.filter(f => f.phase === 'decode');
  const frames = decode.length ? decode : all;
  const latencies = decode.map(f => f.wall_us).sort((a, b) => a - b);
  const total = key => decode.reduce((n, f) => n + f[key], 0);
  const committed = total('committed');
  const wall = total('wall_us');
  const valid = decode.filter(f => f.sample === 'ok').length;
  const gaps = all.at(-1).step - all[0].step + 1 - all.length;
  return { all, frames, valid, gaps, count: decode.length, committed,
    tps: wall ? committed * 1e6 / wall : null,
    p50: latencies[Math.ceil(latencies.length * .5) - 1] ?? null,
    p95: latencies[Math.ceil(latencies.length * .95) - 1] ?? null,
    al: decode.length ? committed / decode.length : null };
}

export function layerCounts(frames, layer) {
  const experts = frames.find(f => f.experts)?.experts ?? 256;
  const counts = new Uint16Array(experts);
  let sampled = 0;
  for (const f of frames) {
    const row = f.routes?.[layer];
    if (!row) continue;
    sampled++;
    for (const id of row) if (id < experts) counts[id]++;
  }
  return { counts, sampled, distinct: counts.filter(Boolean).length, experts };
}

export function cellCoverage(frames) {
  let decode = 0, withCells = 0;
  for (const f of frames) {
    if (f.phase !== 'decode') continue;
    decode++;
    if (f.cells) withCells++;
  }
  return { withCells, decode };
}

export function split(f) {
  const target = f.target.submit_us, draft = f.draft.submit_us;
  const outside = f.wall_us - target - draft;
  return { target, draft, outside: outside >= 0 ? outside : null };
}

// Same wall buckets and nearest-rank percentiles as the offline agent report.
// Calculate on demand so playback never sorts all rows for a single repaint.
export function timing(data) {
  let wall = 0, target = 0, draft = 0, outside = 0;
  const samples = [], status = new Map();
  let host = { prepare_us:0, upload_us:0, readout_us:0 };
  const slowest = [];
  for (const [index, f] of data.frames.entries()) {
    if (f.phase !== 'decode') continue;
    const parts = split(f);
    wall += f.wall_us;
    target += parts.target;
    draft += parts.draft;
    if (parts.outside == null) outside = null;
    else if (outside != null) outside += parts.outside;
    if (f.host && host) {
      host.prepare_us += f.host.prepare_us;
      host.upload_us += f.host.upload_us;
      host.readout_us += f.host.readout_us;
    } else host = null;
    if (f.sample_us) samples.push(f.sample_us);
    status.set(f.sample, (status.get(f.sample) ?? 0) + 1);
    slowest.push({index, f, ...parts});
  }
  slowest.sort((a,b) => b.f.wall_us - a.f.wall_us);
  samples.sort((a,b) => a-b);
  return {wall, target, draft, outside, host, slowest:slowest.slice(0,5), status,
    read:samples[Math.ceil(samples.length/2)-1] ?? null};
}
