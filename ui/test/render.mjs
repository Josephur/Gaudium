// Renders a component of the page without a browser, for tests that read what the user would see: the vendored preact on a small
// stand-in for the document, with only what preact itself calls.
import { register } from 'node:module';

const vendor = (f) => new URL('../vendor/' + f, import.meta.url).href;
const at = { preact: vendor('preact/preact.module.js'), 'preact/hooks': vendor('preact/hooks.module.js'), htm: vendor('htm/htm.module.js') };
// the import map of index.html, and no HTML cleaner: it needs a real document, and a test here reads no HTML
register('data:text/javascript,' + encodeURIComponent(`const at = ${JSON.stringify(at)};
export const resolve = (name, ctx, next) => next(name.endsWith('/purify.es.mjs') ? 'data:text/javascript,export default { addHook() {}, sanitize: (html) => html }' : at[name] || name, ctx);`));

class El {
  constructor(name) { this.localName = name; this.nodeType = name === '#text' ? 3 : 1; this.childNodes = []; this.attributes = []; this.attrs = {}; this.style = {}; this.parentNode = null; this.data = ''; }
  get firstChild() { return this.childNodes[0] || null; }
  get nextSibling() { const l = this.parentNode ? this.parentNode.childNodes : []; return l[l.indexOf(this) + 1] || null; }
  insertBefore(n, ref) { n.remove(); const i = ref ? this.childNodes.indexOf(ref) : -1; this.childNodes.splice(i < 0 ? this.childNodes.length : i, 0, n); n.parentNode = this; return n; }
  appendChild(n) { return this.insertBefore(n, null); }
  removeChild(n) { this.childNodes.splice(this.childNodes.indexOf(n), 1); n.parentNode = null; return n; }
  remove() { if (this.parentNode) this.parentNode.removeChild(this); }
  contains(n) { while (n && n !== this) n = n.parentNode; return !!n; }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  removeAttribute(k) { delete this.attrs[k]; }
  addEventListener() {}
  removeEventListener() {}
  get textContent() { return this.nodeType === 3 ? this.data : this.childNodes.map((c) => c.textContent).join(''); }
}
globalThis.document = { createElementNS: (_, name) => new El(name), createElement: (name) => new El(name), createTextNode: (t) => Object.assign(new El('#text'), { data: t }), addEventListener() {}, removeEventListener() {} };

// Every element under `root` for which `fits` holds, in the order of the page.
export function all(root, fits) { return root.childNodes.flatMap((c) => [...(c.nodeType === 1 && fits(c) ? [c] : []), ...all(c, fits)]); }
// Whether the element is switched off, as an attribute or a property.
export const off = (el) => el.disabled === true || 'disabled' in el.attrs;
// The element tree of `component` with `props` as it is first drawn. Effects do not run: they work with the browser.
export async function draw(component, props) {
  const { h, render, options } = await import('preact');
  options.requestAnimationFrame = () => {};
  const root = new El('div');
  render(h(component, props), root);
  return root;
}
