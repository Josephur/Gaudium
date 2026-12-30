// Which parts of the card a recorded step used.
import { bf16, clamp } from './trace.js';

const n = x => x.toLocaleString('en-US');
const msShort = us => (us / 1000).toFixed(us < 10000 ? 2 : 1) + ' ms';

// Summarize the recorded step evidence for each logical Gaudi 2 bank
// without fabricating physical busy percentages or HBM bandwidth.
export function chipActivity(f, prev) {
  const wall = Math.max(1, f.wall_us);
  const targetSub = f.target.submit_us;
  const draftSub = f.draft.submit_us;
  const totalSub = targetSub + draftSub;
  const submitShare = clamp(totalSub / wall, 0, 1);
  const outsideUs = f.wall_us >= totalSub ? f.wall_us - totalSub : null;
  const outsideShare = outsideUs == null ? 0 : clamp(outsideUs / wall, 0, 1);
  const prefill = f.phase === 'prefill';

  const totalDesc = f.target.patched + f.target.passthrough + f.draft.patched + f.draft.passthrough;
  const patchedDesc = f.target.patched + f.draft.patched;
  const patchedRatio = totalDesc ? patchedDesc / totalDesc : 0;
  const draftRatio = totalSub ? draftSub / totalSub : 0;
  const increments = f.target.increments + f.draft.increments;
  const runs = f.target.runs + f.draft.runs;

  let reuseCount = null;
  let reuseTotal = null;
  const coreLevels = new Float32Array(24);
  if (f.routes) {
    const bins = new Float32Array(24);
    let reused = 0, slotsTotal = 0;
    const okPrev = prev?.step === f.step - 1 && prev.routes;
    for (let l = 0; l < f.routes.length; l++) {
      const row = f.routes[l];
      const prior = okPrev ? prev.routes[l] : null;
      slotsTotal += row.length;
      for (let j = 0; j < row.length; j++) {
        const id = row[j];
        bins[(l * row.length + id) % 24] += 1;
        if (prior?.includes(id)) reused++;
      }
    }
    if (okPrev) {
      reuseCount = reused;
      reuseTotal = slotsTotal;
    }
    const peak = Math.max(1, ...bins);
    for (let i = 0; i < 24; i++) coreLevels[i] = 0.42 + 0.58 * (bins[i] / peak);
  } else if (f.bf16_peaks) {
    const bins = new Float32Array(24);
    const counts = new Float32Array(24);
    let maxVal = 0;
    let nonfinite = 0;
    for (let l = 0; l < f.bf16_peaks.length; l++) {
      const row = f.bf16_peaks[l];
      const b = Math.floor((l * 24) / f.bf16_peaks.length);
      for (let j = 0; j < row.length; j++) {
        const val = bf16(row[j]);
        if (val == null) {
          nonfinite++;
          bins[b] += 12;
        } else {
          if (val > maxVal) maxVal = val;
          bins[b] += Math.log1p(val);
        }
        counts[b]++;
      }
    }
    const means = Array.from(bins, (v, i) => (counts[i] ? v / counts[i] : 0));
    const lo = Math.min(...means);
    const hi = Math.max(...means);
    const span = Math.max(0.25, hi - lo);
    const acceptScale = 0.55 + 0.45 * clamp(f.committed / Math.max(1, f.rows), 0, 1);
    for (let i = 0; i < 24; i++) {
      coreLevels[i] = (0.45 + 0.55 * ((means[i] - lo) / span)) * acceptScale;
    }
    coreLevels.peakMag = maxVal;
    coreLevels.nonfinite = nonfinite;
  } else {
    const base = prefill ? 0.92 : 0.45;
    for (let i = 0; i < 24; i++) coreLevels[i] = base;
  }

  // Bank 0: ARC 49 (NIC observer)
  const arcStandby = f.sample === 'prefill';
  const arcWarn = !arcStandby && f.sample !== 'ok';
  const arcScale = f.sample_us ? clamp(Math.log10(1 + f.sample_us) / 3.5, 0.35, 1) : 0;
  const arcLevel = arcStandby
    ? 0.06
    : arcWarn
      ? 0.88
      : clamp(0.45 + 0.55 * arcScale, 0.45, 1);
  const arcFlow = arcStandby
    ? 0
    : arcWarn
      ? 0.28
      : clamp(0.42 + 0.58 * (f.sample_us / 2000), 0.42, 1);

  // Bank 1: MME (4 matrix engines)
  const descScale = clamp(Math.log10(1 + totalDesc) / 5.0, 0, 1);
  const mmeLevel = clamp(submitShare * (0.45 + 0.55 * descScale), 0.05, 1);

  // Bank 2: TPC (24 tensor cores)
  const incScale = clamp(Math.log10(1 + increments) / 3.3, 0, 1);
  const tpcLevel = clamp(submitShare * (0.35 + 0.65 * incScale), 0.05, 1);

  // Bank 3: eDMA (8 data movers / host & outside-submit transfers)
  const hostIo = f.host ? f.host.upload_us + f.host.readout_us : 0;
  const prefillTokens = prefill ? Math.max(0, f.prompt - f.reused) : 0;
  const ioScale = clamp(Math.log10(1 + hostIo + prefillTokens * 20) / 3.5, 0.16, 0.85);
  const edmaWarn = !prefill && outsideShare > 0.25;
  const outsideBoost = outsideShare * (prefill ? 0.45 : 0.92);
  const edmaLevel = clamp(Math.max(ioScale * (0.42 + 0.58 * submitShare), outsideBoost), 0.12, 1);

  // Bank 4: SRAM (48 MiB shared workspace)
  const widthScale = 0.52 + 0.48 * clamp(Math.log2(Math.max(1, f.rows)) / Math.log2(48), 0, 1);
  const sramLevel = clamp(submitShare * widthScale, 0.06, 1);

  const subPct = Math.round(submitShare * 100) + '% sub';
  const outPct = Math.round(outsideShare * 100) + '% out';
  const banks = [
    {
      level: arcLevel,
      secondary: f.sample_us ? clamp(f.sample_us / wall, 0, 1) : 0,
      warn: arcWarn ? 1 : 0,
      standby: arcStandby,
      flow: arcFlow,
      badge: arcStandby ? 'Standby' : arcWarn ? f.sample : (f.sample_us ? n(f.sample_us) + ' µs' : 'OK'),
    },
    {
      level: mmeLevel,
      secondary: draftRatio > 0 ? draftRatio : patchedRatio,
      warn: 0,
      standby: false,
      flow: mmeLevel,
      badge: subPct,
    },
    {
      level: tpcLevel,
      secondary: f.rows > 1 ? clamp(f.committed / f.rows, 0, 1) : (reuseTotal ? reuseCount / reuseTotal : 0),
      warn: 0,
      standby: false,
      flow: tpcLevel,
      badge: n(increments) + ' inc',
    },
    {
      level: edmaLevel,
      secondary: outsideShare,
      warn: edmaWarn ? 1 : 0,
      standby: false,
      flow: edmaLevel,
      badge: edmaWarn ? outPct : prefill ? n(prefillTokens) + ' tok' : f.host ? n(hostIo) + ' µs' : n(runs) + (runs === 1 ? ' run' : ' runs'),
    },
    {
      level: sramLevel,
      secondary: f.rows > 1 ? clamp(f.committed / f.rows, 0, 1) : 1,
      warn: 0,
      standby: false,
      flow: sramLevel,
      badge: f.rows + (f.rows === 1 ? ' row' : ' rows'),
    },
  ];

  return {
    banks,
    coreLevels,
    summary: {
      wall,
      totalSub,
      submitShare,
      outsideUs,
      outsideShare,
      totalDesc,
      patchedDesc,
      patchedRatio,
      draftRatio,
      increments,
      runs,
      hostIo,
      prefillTokens,
      reuseCount,
      reuseTotal,
      peakMag: coreLevels.peakMag ?? null,
      nonfinite: coreLevels.nonfinite ?? null,
      subText: msShort(totalSub),
    },
  };
}
