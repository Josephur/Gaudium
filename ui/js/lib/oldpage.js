// A page left open over an update of the server keeps running its old code. The server writes the identity of the page's files
// into the page (`<meta name="gaudium-page">`) and names it in its `hello` event, which comes with every new connection: two
// different ones mean that this page is old (docs/ui.md 2).

export function ownPage(doc = globalThis.document) {
  const m = doc && doc.querySelector('meta[name="gaudium-page"]');
  return (m && m.getAttribute('content')) || null;
}

// Old: both are known and differ. A server that names none (or serves another page) never makes a page old.
export function isOld(own, hello) {
  const now = hello && hello.ui && hello.ui.page;
  return !!(own && now && own !== now);
}

const KEY = 'gaudium-ui.reload';
const draftKey = (id) => 'gaudium-ui.draft.' + id;

// This tab's own store, or null where the browser denies it (asking for it may already throw).
function tabStore() { try { return globalThis.sessionStorage || null; } catch { return null; } }

// Remembers for the reload which chat is open and the text of the message box. A chat that the new page could not read again is
// kept whole: one without a message is in no list yet, and with `stored` false this browser keeps no chats at all. Returns
// whether the chat and the text will be there again.
export function keepForReload({ conv, messages, saved }, text, { stored = true, store = tabStore() } = {}) {
  try {
    store.setItem(draftKey(conv.id), text);
    store.setItem(KEY, JSON.stringify(saved && stored ? { open: conv.id } : { open: null, fresh: { conv, messages }, listed: !!saved }));
    return store.getItem(draftKey(conv.id)) === text;
  } catch { return false; }
}

// What the page kept before its reload; read once, null for any other start.
export function takeKept(store = tabStore()) {
  try {
    const x = JSON.parse(store.getItem(KEY) || 'null');
    store.removeItem(KEY);
    return x && (x.open || (x.fresh && x.fresh.conv && x.fresh.conv.id && x.fresh.messages)) ? x : null;
  } catch { return null; }
}

// What a reload would lose, in words; null: nothing. `chats`: how many the browser does not store.
export function lossText({ textKept, text, files, editing, chats = 0 }) {
  const lost = [];
  if (chats) lost.push(`${chats === 1 ? 'a chat' : `${chats} chats`} of the list (this browser stores no chats)`);
  if (text.trim() && !textKept) lost.push('the text in the message box (this browser stores nothing for this page)');
  if (files) lost.push(files === 1 ? 'the attached file' : `the ${files} attached files`);
  if (editing) lost.push('the message you are editing');
  if (!lost.length) return null;
  const list = lost.length === 1 ? lost[0] : `${lost.slice(0, -1).join(', ')} and ${lost[lost.length - 1]}`;
  return `The reload does not keep ${list}.${text.trim() && textKept ? ' The text in the message box stays.' : ''}`;
}
