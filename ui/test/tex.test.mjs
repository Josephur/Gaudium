// Unit tests of the KaTeX compatibility rewrite (no DOM): node --test ui/test/
import test from 'node:test';
import assert from 'node:assert/strict';
import { katexColumnSpec, katexCompat } from '../js/lib/tex.js';
import katex from '../vendor/katex/katex.mjs';

const render = (tex) => katex.renderToString(tex, { displayMode: true, throwOnError: true, strict: 'ignore' });

// the array a model wrote for Gauss's sum (LaTeX's @{..} separator, which KaTeX refuses)
const GAUSS = String.raw`\begin{array}{r@{\quad}l}
S_n &= 1 + 2 + 3 + \dots + (n-1) + n \\
+\quad S_n &= n + (n-1) + (n-2) + \dots + 2 + 1 \\
\hline
2S_n &= (n+1) + (n+1) + \dots + (n+1)
\end{array}`;

test('KaTeX refuses the array as written, and renders it after the rewrite', () => {
  assert.throws(() => render(GAUSS), /Unknown column alignment: @/);
  const fixed = katexCompat(GAUSS);
  assert.ok(fixed.startsWith(String.raw`\begin{array}{rl}`));
  assert.doesNotThrow(() => render(fixed));
});

test('column specs KaTeX accepts are left alone', () => {
  for (const spec of ['rl', 'c|c', 'l:c:r', ' r | l ', '']) assert.equal(katexColumnSpec(spec), spec);
  const ok = String.raw`\begin{array}{c|c} 1 & 2 \end{array}`;
  assert.equal(katexCompat(ok), ok);
  assert.equal(katexCompat('x^2 + y^2'), 'x^2 + y^2');
});

test('separators and cell hooks are dropped, nested braces included', () => {
  assert.equal(katexColumnSpec(String.raw`r@{\quad}l`), 'rl');
  assert.equal(katexColumnSpec('@{}l@{}'), 'l');
  assert.equal(katexColumnSpec(String.raw`c@{\hspace{1em}}c`), 'cc');
  assert.equal(katexColumnSpec('r!{=}l'), 'rl');
  assert.equal(katexColumnSpec(String.raw`>{\bfseries}r<{:}l`), 'rl');
});

test('paragraph, repeated and unknown columns become KaTeX columns', () => {
  assert.equal(katexColumnSpec('p{2cm}l'), 'll');
  assert.equal(katexColumnSpec('m{1in}|b{3em}'), 'l|l');
  assert.equal(katexColumnSpec('*{3}{c}'), 'ccc');
  assert.equal(katexColumnSpec('*{2}{r@{}l}|c'), 'rlrl|c');
  assert.equal(katexColumnSpec('X'), 'l');
  assert.equal(katexColumnSpec('*{100000}{c}').length, 64);
});

test('every array in a formula is fixed, darray and a position argument too', () => {
  const tex = String.raw`\left(\begin{array}[t]{c@{\;}c} 1 & 2 \end{array}\right) + \begin{darray}{*{2}{c}} a & b \end{darray}`;
  const fixed = katexCompat(tex);
  assert.equal(fixed, String.raw`\left(\begin{array}{cc} 1 & 2 \end{array}\right) + \begin{darray}{cc} a & b \end{darray}`);
  assert.doesNotThrow(() => render(fixed));
});

test('an unclosed spec is left for KaTeX to report', () => {
  const broken = String.raw`\begin{array}{r@{\quad l} a \end{array}`;
  assert.equal(katexCompat(broken), broken);
});
