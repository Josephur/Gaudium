// The day the page names to a model whose template writes the date into the prompt (lib/tree.js chatDay, lib/api.js buildBody):
// this browser's day, kept while the chat is in use, and a new one after 12 hours without a message. node --test ui/test/
import test from 'node:test';
import assert from 'node:assert/strict';
import { newConversation, activePath, addChild, chatDay } from '../js/lib/tree.js';
import { buildBody } from '../js/lib/api.js';
import { importConversations, listConversations, loadTree } from '../js/lib/db.js';

// runs `f` where the browser's clock is in `zone`
function inZone(zone, f) {
  const before = process.env.TZ;
  process.env.TZ = zone;
  try { return f(); } finally { if (before === undefined) delete process.env.TZ; else process.env.TZ = before; }
}
const NEW_YORK = 'America/New_York', AUCKLAND = 'Pacific/Auckland';
const HOUR = 3600 * 1000;
const EVENING = Date.UTC(2026, 11, 25, 0, 30);   // 7:30 PM of December 24 in New York
const dayOf = (chat, now) => chatDay(chat.conv, chat.messages, now);
// a message and its reply at `now`, as the page adds them: the chat's day is settled first and stays with it (app.js forTurn)
function turn(chat, now) {
  const conv = { ...chat.conv, day: dayOf(chat, now) };
  const last = activePath(chat.messages, conv.root).pop();
  const messages = addChild(chat.messages, last ? last.id : conv.root, { id: `u${now}`, role: 'user', content: 'x', created: now });
  return { conv, messages: addChild(messages, `u${now}`, { id: `a${now}`, role: 'assistant', created: now, segments: [] }) };
}
const begun = (now = EVENING) => turn(newConversation(now - 72 * HOUR), now);   // (its empty chat was opened days before)

test('a chat begins with the local day, not that of UTC', () => {
  const day = (zone) => inZone(zone, () => begun().conv.day);
  assert.equal(day(NEW_YORK), '2026-12-24');
  assert.equal(day('UTC'), '2026-12-25');
  assert.equal(day(AUCKLAND), '2026-12-25');
  assert.equal(inZone(NEW_YORK, () => begun(Date.UTC(2027, 0, 5, 17)).conv.day), '2027-01-05');
});

test('the day stays over midnight and changes after 12 hours without a message', () => inZone(NEW_YORK, () => {
  let chat = begun();
  assert.equal(dayOf(chat, EVENING + 5 * HOUR), '2026-12-24');   // half past midnight
  assert.equal(dayOf(chat, EVENING + 12 * HOUR - 1), '2026-12-24');
  assert.equal(dayOf(chat, EVENING + 12 * HOUR), '2026-12-25');
  // the pause counts from the last message, whatever branch it is in
  chat = turn(chat, EVENING + 11 * HOUR);
  assert.equal(chat.conv.day, '2026-12-24');
  assert.equal(dayOf(chat, EVENING + 22 * HOUR), '2026-12-24');
  chat = { ...chat, messages: addChild(chat.messages, chat.conv.root, { id: 'other', role: 'user', content: 'y', created: EVENING + 20 * HOUR }) };
  assert.equal(dayOf(chat, EVENING + 31 * HOUR), '2026-12-24');
  assert.equal(dayOf(chat, EVENING + 32 * HOUR), '2026-12-26');
  // a rest within one day changes nothing
  chat = begun(EVENING - 19 * HOUR);
  assert.deepEqual([chat.conv.day, dayOf(chat, EVENING)], ['2026-12-24', '2026-12-24']);
}));

test('two days later a chat takes the day it is then, and keeps that one', () => inZone(NEW_YORK, () => {
  let chat = turn(begun(), EVENING + 48 * HOUR);
  assert.equal(chat.conv.day, '2026-12-26');
  for (let h = 58; h < 200; h += 10) chat = turn(chat, EVENING + h * HOUR);   // never 12 hours without a message
  assert.equal(chat.conv.day, '2026-12-26');
}));

test('another time zone changes the day only after the 12 hours', () => {
  const chat = inZone(NEW_YORK, () => begun());
  inZone(AUCKLAND, () => {
    assert.equal(dayOf(chat, EVENING + HOUR), '2026-12-24');
    assert.equal(dayOf(chat, EVENING + 12 * HOUR), '2026-12-26');
  });
  // flown west, it can be an earlier day
  const south = inZone(AUCKLAND, () => begun(EVENING - 12 * HOUR));
  assert.deepEqual([south.conv.day, inZone(NEW_YORK, () => dayOf(south, EVENING))], ['2026-12-25', '2026-12-24']);
});

test('an imported chat takes the present day and keeps it, whatever its file holds', async () => {
  const odd = [undefined, null, String(EVENING), 'x', NaN, {}, -1e15, 1.7e15, 1.7e18, EVENING - HOUR];
  const conversations = odd.map((created) => {
    const { conv, messages } = begun();
    return { conv: { ...conv, title: String(created), day: 'NaN-NaN-NaN' }, messages: Object.fromEntries(Object.entries(messages).map(([id, m]) => [id, { ...m, created }])) };
  });
  assert.equal(await importConversations({ format: 'gaudium-ui', version: 1, conversations }), odd.length);
  for (const conv of await listConversations()) {
    const messages = await loadTree(conv.id);
    inZone(NEW_YORK, () => {
      const chat = turn({ conv, messages }, EVENING);
      assert.deepEqual([chat.conv.day, dayOf(chat, EVENING + 11 * HOUR)], ['2026-12-24', '2026-12-24'], conv.title);
    });
  }
});

test('a request names the day of its settings, and the custom JSON wins', () => {
  assert.equal('gaudium_date' in buildBody([], { thinking: 'on' }), false);
  assert.equal(buildBody([], { thinking: 'on', day: '2026-12-24' }).gaudium_date, '2026-12-24');
  assert.equal(buildBody([], { thinking: 'on', day: '2026-12-24', custom: '{"gaudium_date":"2000-01-01"}' }).gaudium_date, '2000-01-01');
});
