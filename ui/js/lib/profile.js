// What the readout says about the card's memory traffic and the time of a step, from the `profile` block of a live record
// (docs/profiling.md). The block names what its numbers rest on: the words follow it, so nothing modelled is shown as measured.
import { fmt1, fmt2, fmtGBs } from './stats.js';

export const HBM_SPEC = 2450;   // GB/s: Gaudi 2 HBM2E, vendor specification

const LANES = 'With several requests at once it is the whole card\'s traffic.';

// Whether a record says something of the reply's steps; the one of a prompt, or of the re-render after a reply, does not.
export const hasStepProfile = (rec) => !!(rec && rec.profile && rec.profile.step_ms != null);

// The HBM line: the rate (null: none), its share of what the model's cards can do in %, the words beside it and where they come from.
export function hbmLine(prof, live) {
  const hbm = prof && prof.hbm;
  if (hbm) {
    const step = hbm.gb_per_step == null ? '' : ` · ${fmt1(hbm.gb_per_step)} GB/step`;
    const from = prof.hbm_basis ? `HBM traffic, ${prof.hbm_basis}: ${fmtGBs(hbm.read_gbps)} read, ${fmtGBs(hbm.write_gbps)} written.`
      : 'HBM traffic of the decode launches, modelled from the graph, not measured.';
    const cards = hbm.cards || 1;
    const spec = cards > 1 ? `${cards} x 2.45 TB/s` : '2.45 TB/s';
    const share = (100 * hbm.gbps) / (HBM_SPEC * cards);
    return { gbps: hbm.gbps, share, text: `${Math.round(share)}% of ${spec}${step}`, title: `${from} ${LANES}${prof.hbm_why ? ` Not counted: ${prof.hbm_why}.` : ''}` };
  }
  if (prof && prof.hbm_why) return { gbps: null, text: `not counted: ${prof.hbm_why}`, title: `The card's own count of its HBM traffic is missing: ${prof.hbm_why}.` };
  return { gbps: null, text: live ? 'waiting for the profile' : 'no profile recorded', title: 'HBM traffic while the reply is written.' };
}

// The parts of one step in ms, or null. They add up to the step: what a split over the launch alone leaves out is idle time.
export function stepParts(prof) {
  const s = prof && prof.split_ms;
  if (!s) return null;
  const [verify, drafts, readout, other] = [s.verify, s.drafts, s.readout, s.other].map((ms) => ms || 0);
  return { verify, drafts, readout, other: Math.max(other, (prof.step_ms || 0) - verify - drafts - readout) };
}

// What the split rests on, in few words.
export const splitBasis = (prof) => (!prof || !prof.split_basis ? '' : /^host clock/.test(prof.split_basis) ? 'split: timed on the host' : 'split: modelled from HBM bytes');

// The lines of the profile in the Engine & Model dialog.
export function profileLines(prof) {
  const hbm = hbmLine(prof, false);
  const rows = [['HBM flow', hbm.gbps == null ? hbm.text : `${fmtGBs(hbm.gbps)} (${hbm.text})`, hbm.title]];
  const busy = prof.busy_pct == null ? '' : `, device busy ${fmt1(prof.busy_pct)}%`;
  rows.push(['step', prof.step_ms == null ? '–' : `${fmt2(prof.step_ms)} ms${busy}`, prof.timing_basis || '']);
  const p = stepParts(prof);
  if (p) rows.push(['its time', Object.entries(p).map(([k, ms]) => `${k} ${fmt2(ms)}`).join(' · ') + ' ms', prof.split_basis || '']);
  if (prof.host) rows.push(['host', `enqueue ${Math.round(prof.host.enqueue_us)} µs, launch ${Math.round(prof.host.launch_us)} µs`, '']);
  return rows;
}
