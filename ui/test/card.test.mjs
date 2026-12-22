// Unit tests of the card-queue line a waiting message shows (no DOM): node --test ui/test/
import test from 'node:test';
import assert from 'node:assert/strict';
import { queueLine, busyInfo, telemetryLine } from '../js/lib/card.js';

const queued = (q) => ({ state: 'queued', card_queue: { member: 'queued', position: 2, eta_s: 340, eta_basis: 'history', holder: { owner: 'dev/sweep', note: 'K sweep', stuck: false }, ...q } });

test('a waiting message says its place, the wait and what the wait rests on', () => {
  assert.equal(queueLine(queued({})), 'Position 2 in the card queue, about 6 min (from past jobs). dev/sweep (K sweep) has the card.');
  assert.equal(queueLine(queued({ eta_s: 45 })), 'Position 2 in the card queue, about 45 s (from past jobs). dev/sweep (K sweep) has the card.');
  assert.match(queueLine(queued({ eta_basis: 'lease' })), /at most about 6 min \(from the jobs' leases\)/);
  // no invented number when there is none
  assert.equal(queueLine(queued({ position: null, eta_s: null, holder: null })), 'In the card queue.');
});

test('a stuck card says that a person decides', () => {
  assert.match(queueLine(queued({ eta_s: null, holder: { owner: 'dev/x', stuck: true } })), /stuck: dev\/x .* a person/);
});

test('outside the queue, or with the card, there is no line', () => {
  assert.equal(queueLine({ state: 'queued' }), null);
  assert.equal(queueLine({ state: 'ready', card_queue: { member: 'held' } }), null);
  assert.equal(queueLine(null), null);
});

test('busyInfo explains missing-recipe compilation and advances elapsed time', () => {
  const b = busyInfo({ state: 'ready', busy: 'compile recipe g_q4_pf_gdn_mme_T1024_fp8', busy_for_s: 120 }, 1000, 6000);
  assert.equal(b.kind, 'compile');
  assert.equal(b.recipe, 'g_q4_pf_gdn_mme_T1024_fp8');
  assert.equal(b.headline, 'Compiling missing recipe');
  assert.equal(b.elapsed, 125);
  assert.match(b.body, /g_q4_pf_gdn_mme_T1024_fp8/);
  assert.match(b.body, /cached on disk/);

  const other = busyInfo({ state: 'ready', busy: 'packing weights', busy_for_s: 3 }, 1000, 1000);
  assert.equal(other.kind, 'busy');
  assert.equal(other.headline, 'Working on the host');
  assert.equal(other.elapsed, 3);

  assert.equal(busyInfo({ state: 'ready', busy: null, busy_for_s: null }, 1000, 2000), null);
  assert.equal(busyInfo(null), null);
});

test('card readings: power, temperature and utilization, or the reason they are missing', () => {
  assert.equal(telemetryLine(null), null);
  const ok = telemetryLine({ source: 'management library, device 0', power_w: 151.4, temp_c: 47, util_pct: 112, age_s: 1.2, error: null });
  assert.equal(ok.text, 'card 151 W · 47 °C · 112% util');
  assert.match(ok.title, /derived from power: it can exceed 100%/);
  assert.equal(ok.ok, true);
  // a power sensor gives power only, and says nothing of utilization
  const p = telemetryLine({ source: 'power sensor', power_w: 90, temp_c: null, util_pct: null, age_s: 0.5, error: null });
  assert.equal(p.text, 'card 90 W');
  assert.doesNotMatch(p.title, /100%/);
  // fail-soft: the reason is shown, not hidden
  const bad = telemetryLine({ source: 'management library, device 0', power_w: null, temp_c: null, util_pct: null, age_s: null, error: 'cannot load libhlml.so' });
  assert.equal(bad.text, 'card readings unavailable');
  assert.match(bad.title, /No card readings: cannot load libhlml\.so/);
  assert.equal(bad.ok, false);
  assert.match(telemetryLine({ power_w: 80, temp_c: null, util_pct: null, error: 'temperature (error 3)' }).text, /partly unread/);
});
