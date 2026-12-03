// Unit tests of the card-queue line a waiting message shows (no DOM): node --test ui/test/
import test from 'node:test';
import assert from 'node:assert/strict';
import { queueLine } from '../js/lib/card.js';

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
