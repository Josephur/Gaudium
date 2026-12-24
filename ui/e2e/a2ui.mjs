// Interactive interfaces (A2UI) in the real page: a scripted reply holds an interface with every component, which is
// filled in, sent back and updated; then a reply full of mistakes and hostile values. The reply comes from a stand-in for
// `fetch` in the page, so the whole way through the chat (stream, blocks, drawing, the next turn) is the real one.
import { writeFileSync, mkdirSync } from 'node:fs';
import { join } from 'node:path';

const CATALOG = 'https://a2ui.org/specification/v1_0/catalogs/basic/catalog.json';
const PIXEL = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==';
const p = (path) => ({ '@path': path });
const call = (name, args) => ({ '@call': name, args });
const block = (msgs) => `<a2ui-json>\n${JSON.stringify(msgs)}\n</a2ui-json>`;
const text = (id, t, more) => ({ id, component: 'Text', text: t, ...more });

const GALLERY = [{ version: '1.0', createSurface: { surfaceId: 'trip', catalogId: CATALOG, components: [
  { id: 'root', component: 'Card', child: 'col' },
  { id: 'col', component: 'Column', children: ['head', 'facts', 'tabs', 'line', 'buttons'] },
  { id: 'head', component: 'Row', align: 'center', children: ['icon', 'title', 'face'] }, { id: 'icon', component: 'Icon', name: 'calendarToday' }, text('title', '## Plan a trip', { weight: 1 }),
  { id: 'face', component: 'Image', url: PIXEL, variant: 'avatar', description: 'Guide' },
  { id: 'facts', component: 'Row', children: ['f1', 'f2'] }, { id: 'f1', component: 'Card', child: 'f1t', weight: 1 }, { id: 'f2', component: 'Card', child: 'f2c', weight: 1 },
  text('f1t', call('formatString', { value: '**${/who}** travels on ${formatDate(value: /when, format: \'EEEE, d MMMM\')}' })),
  { id: 'f2c', component: 'Column', children: ['f2a', 'f2b'] }, text('f2a', call('formatCurrency', { value: p('/price'), currency: 'EUR' })), text('f2b', 'per person, two lines of small print to make this card higher', { variant: 'caption' }),
  { id: 'tabs', component: 'Tabs', tabs: [{ title: 'Details', child: 'form' }, { title: 'Stops', child: 'stops' }] },
  { id: 'form', component: 'Column', children: ['name', 'mail', 'class', 'extras', 'people', 'when', 'news', 'note'] },
  { id: 'name', component: 'TextField', label: 'Name', value: p('/name'), placeholder: 'As in the passport', '@checks': [{ condition: call('required', { value: p('/name') }), message: 'A name is required.' }] },
  { id: 'mail', component: 'TextField', label: 'E-mail', value: p('/mail'), '@checks': [{ condition: call('email', { value: p('/mail') }) }], '@accessibility': { label: 'Your e-mail address', description: 'We send the tickets there' } },
  { id: 'class', component: 'ChoicePicker', label: 'Class', displayStyle: 'chips', options: [{ label: 'First', value: '1' }, { label: 'Second', value: '2' }], value: p('/class') },
  { id: 'extras', component: 'ChoicePicker', label: 'Extras', variant: 'multipleSelection', options: [{ label: 'Bicycle', value: 'bike' }, { label: 'Seat', value: 'seat' }], value: p('/extras') },
  { id: 'people', component: 'Slider', label: 'Travellers', min: 1, max: 8, steps: 1, value: p('/people') },
  { id: 'when', component: 'DateTimeInput', label: 'Day', enableDate: true, value: p('/when') },
  { id: 'news', component: 'CheckBox', label: 'Tell me about delays', value: p('/news') },
  { id: 'note', component: 'TextField', variant: 'longText', label: 'Note', value: p('/note') },
  { id: 'stops', component: 'List', children: { path: '/stops', componentId: 'stop' } }, { id: 'stop', component: 'Row', children: ['stopn', 'stopt'] },
  text('stopn', call('formatString', { value: '${@index(offset: 1)}.' })), text('stopt', p('city')),
  { id: 'line', component: 'Divider' },
  { id: 'buttons', component: 'Row', justify: 'spaceBetween', children: ['terms', 'go'] },
  { id: 'terms', component: 'Modal', trigger: 'termsb', content: 'termst' }, { id: 'termsb', component: 'Button', variant: 'borderless', child: 'termsl', action: { event: { name: 'terms' } } }, text('termsl', 'Terms'), text('termst', '### Terms\nBring your passport.'),
  { id: 'go', component: 'Button', variant: 'primary', child: 'gol', action: { event: { name: 'book_trip', context: { name: p('/name'), class: p('/class'), people: p('/people') } } }, '@checks': [{ condition: call('and', { values: [call('required', { value: p('/name') }), call('email', { value: p('/mail') })] }), message: 'Fill in the name and the e-mail.' }] },
  text('gol', 'Book'),
], dataModel: { who: 'Ada', name: '', mail: '', class: ['2'], extras: [], people: 2, when: '2026-05-04', price: 89.5, news: false, note: '', stops: [{ city: 'Cologne' }, { city: 'Vienna' }] } } }];

const BROKEN = [
  { version: '1.0', createSurface: { surfaceId: 'bad', catalogId: CATALOG, components: [
    { id: 'root', component: 'Column', children: ['a', 'b', 'c', 'd', 'e', 'ghost'] }, { id: 'a', component: 'Carousel', images: [] }, { id: 'b', component: 'Accordion', children: ['bt'] }, text('bt', 'Kept inside'),
    text('c', '<img src=x onerror="window.__hacked=1"><script>window.__hacked=2</script>[x](javascript:window.__hacked=3) ![pic](/health) [ok](https://example.com/a)'),
    { id: 'd', component: 'Image', url: 'javascript:window.__hacked=4', description: 'Never loaded' }, { id: 'e', component: 'constructor' }], dataModel: {} } },
  { version: '1.0', updateDataModel: { surfaceId: 'bad', path: '/__proto__/hacked', value: 1 } },
  { version: '1.0', createSurface: { surfaceId: 'loop', catalogId: CATALOG, components: [{ id: 'root', component: 'Card', child: 'root' }] } },
];
const REPLIES = [`Tell me about the trip:\n\n${block(GALLERY)}`,
  `Booked.\n\n${block([{ version: '1.0', updateComponents: { surfaceId: 'trip', components: [{ id: 'root', component: 'Card', child: 'done' }, text('done', call('formatString', { value: '## Booked for ${/name}' }))] } }])}`,
  `Look:\n\n${block(BROKEN)}\n\nThat was it.`];

// runs in the page: the next chat requests are answered with `replies`, in small pieces; the bodies are kept
function standIn(replies) {
  const real = window.fetch; window.__sent = []; window.__hacked = 0;
  window.fetch = async (url, o) => {
    if (!String(url).includes('/v1/chat/completions') || !o || !o.body) return real(url, o);
    window.__sent.push(JSON.parse(o.body));
    const content = replies.shift() || 'Nothing more.'; const enc = new TextEncoder();
    const chunk = (delta, finish_reason = null) => enc.encode(`data: ${JSON.stringify({ id: 'x', object: 'chat.completion.chunk', created: 1, model: 'x', choices: [{ index: 0, delta, finish_reason }] })}\n\n`);
    const body = new ReadableStream({ async start(c) {
      for (let i = 0; i < content.length; i += 97) { c.enqueue(chunk({ content: content.slice(i, i + 97) })); if (i % 970 === 0) await new Promise((r) => setTimeout(r, 5)); }
      c.enqueue(chunk({}, 'stop')); c.enqueue(enc.encode('data: [DONE]\n\n')); c.close();
    } });
    return new Response(body, { status: 200, headers: { 'Content-Type': 'text/event-stream' } });
  };
}

export async function a2uiChecks({ page, check, eq, ok, shots }) {
  const S = (id) => `document.querySelector('[data-a2ui-surface="${id}"]')`;
  const type = (sel, v) => page.eval(`(() => { const e = ${S('trip')}.querySelector(${JSON.stringify(sel)}); e.focus(); e.value = ${JSON.stringify(v)}; e.dispatchEvent(new Event('input', { bubbles: true })); e.blur(); })()`);
  const button = (id, label) => `[...${S(id)}.querySelectorAll('button')].find((b) => b.textContent.trim() === '${label}')`;
  const picture = async (name) => {
    if (!shots) return;
    mkdirSync(shots, { recursive: true });
    for (const [size, width] of [['wide', 1280], ['narrow', 390]]) for (const theme of ['light', 'dark']) {
      await page.send('Emulation.setDeviceMetricsOverride', { mobile: false, width, height: 1500, deviceScaleFactor: 1 });
      await page.eval(`document.documentElement.dataset.theme = '${theme}'`);
      await page.eval(`(${width < 900} && document.querySelector('.shell.rail-open .scrim')?.click())`);
      await page.eval(`new Promise((r) => setTimeout(r, 250))`);
      const s = await page.send('Page.captureScreenshot', { format: 'png' });
      writeFileSync(join(shots, `${name}-${size}-${theme}.png`), Buffer.from(s.data, 'base64'));
    }
    await page.send('Emulation.clearDeviceMetricsOverride');
    await page.eval(`document.querySelector('.shell.rail-closed') && document.querySelector('[aria-label="Toggle the sidebar"]').click()`);
    await page.eval(`delete document.documentElement.dataset.theme`);
  };
  const newChat = `[...document.querySelectorAll('.rail-actions button')].find((b) => b.textContent.includes('New chat'))`;

  await check('an interface in a reply is drawn, checked, filled in and sent back', async () => {
    await page.eval(`(() => { const k = 'gaudium-ui.settings.v1'; const s = JSON.parse(localStorage.getItem(k) || '{}'); s.a2ui = true; s.builtinTools = false; localStorage.setItem(k, JSON.stringify(s)); })()`);
    await page.send('Page.reload');
    await page.until(`!!document.querySelector('#composer-input') && !!${newChat}`, 'the page after the reload');
    await page.eval(`${newChat}.click()`);
    await page.until(`document.querySelectorAll('.msg').length === 0`, 'an empty chat');
    await page.eval(`(${standIn.toString()})(${JSON.stringify(REPLIES)})`);
    await page.send_message('I want to travel.');
    await page.until(`!!${S('trip')} && ${S('trip')}.textContent.includes('Plan a trip')`, 'the interface');
    await page.idle();
    eq(await page.eval(`JSON.stringify(window.__sent[0].gaudium_a2ui)`), JSON.stringify({ '1.0': { supportedCatalogIds: [CATALOG] } }), 'the declaration in the request');
    eq(await page.eval(`!!document.querySelector('.a2-problems')`), false, 'a list of mistakes');
    ok(await page.eval(`${S('trip')}.textContent.includes('Monday, 4 May') && /89[.,]50/.test(${S('trip')}.textContent)`), 'the date and the price');
    eq(await page.eval(`${button('trip', 'Book')}.disabled`), true, 'Book is off while the form is empty');
    eq(await page.eval(`${S('trip')}.querySelector('input[aria-label="Your e-mail address"]')?.getAttribute('aria-description')`), 'We send the tickets there', 'the accessibility text');
    // models write `steps` for the size of a step: read as one part, the slider could only stand at 1 or 8
    eq(await page.eval(`${S('trip')}.querySelector('input[type=range]').value`), '2', 'the place of the slider');
    await picture('form');
    await type('input[placeholder="As in the passport"]', 'Ada'); await type('input[aria-label="Your e-mail address"]', 'ada');
    await page.until(`${S('trip')}.textContent.includes('valid email address')`, 'the message of the failed check');
    await type('input[aria-label="Your e-mail address"]', 'ada@example.com');
    await page.eval(`[...${S('trip')}.querySelectorAll('.a2-chip')].find((b) => b.textContent === 'First').click()`);
    await page.until(`!${button('trip', 'Book')}.disabled && ${S('trip')}.textContent.includes('Ada travels')`, 'the form to pass');
    // tabs by keyboard; the dialog takes the focus and gives it back
    await page.eval(`${S('trip')}.querySelector('[role=tablist]').dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowRight', bubbles: true }))`);
    await page.until(`${S('trip')}.textContent.includes('Vienna') && ${S('trip')}.textContent.includes('2.')`, 'the second tab with the template');
    await page.eval(`${button('trip', 'Terms')}.click()`);
    await page.until(`document.activeElement?.getAttribute('role') === 'dialog' && document.activeElement.textContent.includes('passport')`, 'the dialog');
    await page.eval(`window.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape' }))`);
    await page.until(`!document.querySelector('.a2-dialog') && document.activeElement?.textContent.trim() === 'Terms'`, 'the focus back on the trigger');
    await page.eval(`${button('trip', 'Book')}.click()`);
    await page.until(`${S('trip')}?.textContent.includes('Booked for Ada')`, 'the updated interface');
    await page.idle();
    const back = await page.eval(`window.__sent[1].messages.at(-1).content`);
    const m = JSON.parse((typeof back === 'string' ? back : back[0].text).replace(/<\/?a2ui-json>/g, ''));
    eq(JSON.stringify([m.version, m.action.name, m.action.surfaceId, m.action.sourceComponentId, m.action.context]), JSON.stringify(['1.0', 'book_trip', 'trip', 'go', { name: 'Ada', class: ['1'], people: 2 }]), 'the action');
    ok(await page.eval(`[...document.querySelectorAll('.a2-stub')].some((x) => x.textContent.includes('updated later'))`), 'the first reply points to the update');
  });

  await check('a faulty interface is drawn as far as it goes, with its mistakes named, and runs nothing', async () => {
    await page.send_message('And now a bad one.');
    await page.until(`!!${S('bad')}`, 'the interface');
    await page.idle();
    const t = await page.eval(`${S('bad')}.textContent`);
    ok(t.includes('cannot be shown (“Carousel”)') && t.includes('Kept inside'), `the parts that can be drawn: ${t}`);
    ok(await page.eval(`${S('loop')}.textContent.includes('contains itself')`), 'the loop is named');
    ok(await page.eval(`document.querySelector('.a2-problems summary').textContent.includes('mistakes')`), 'the list of mistakes');
    ok(await page.eval(`[...document.querySelectorAll('.msg.assistant')].pop().textContent.includes('That was it.')`), 'the text after it');
    await page.eval(`document.querySelector('.a2-problems').open = true`);
    await picture('faulty');
    eq(await page.eval(`window.__hacked + ' ' + ({}).hacked + ' ' + document.querySelectorAll('.a2-surface script, .a2-surface [onerror], .a2-surface a:not([href^="https://example.com"]), .a2-surface img').length + ' ' + document.querySelectorAll('.a2-surface a').length`), '0 undefined 0 1', 'script run, prototype changed, unsafe elements, safe links');
    await page.eval(`(() => { const k = 'gaudium-ui.settings.v1'; const s = JSON.parse(localStorage.getItem(k)); delete s.a2ui; localStorage.setItem(k, JSON.stringify(s)); })()`);
    await page.send('Page.reload');
    await page.until(`!!document.querySelector('#composer-input')`, 'the composer after the reload');
  });
}
