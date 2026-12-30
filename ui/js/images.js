// The image page: its form, the request and the picture it shows.
import { getProps, setApiKey } from './lib/api.js';
import { renderImage } from './lib/images.js';

const el = (id) => document.getElementById(id);
const model = el('model'), status = el('status'), files = el('files'), make = el('make');
let models = [], current;
function select() {
  const entry = models[model.selectedIndex];
  if (!entry) return;
  el('steps').value = entry.steps;
  el('steps').readOnly = entry.fixed_steps;
  el('references').hidden = !entry.image_editing;
  if (!entry.image_editing) files.value = '';
  make.disabled = false;
  status.textContent = 'Ready';
}
async function connect(event) {
  event?.preventDefault();
  make.disabled = true;
  setApiKey(el('key').value);
  model.replaceChildren();
  try {
    models = (await getProps()).data.filter((m) => m.image_generation);
    for (const m of models) model.add(new Option(m.id + ' · ' + m.precision.toUpperCase(), m.id));
    if (!models.length) throw new Error('No image models are available.');
    select();
  } catch (e) { status.textContent = e.message; }
}
el('auth').onsubmit = connect;
model.onchange = select;
files.onchange = () => { make.textContent = files.files.length ? 'Edit image' : 'Generate'; };
el('stop').onclick = () => current?.abort();
el('composer').onsubmit = async (event) => {
  event.preventDefault();
  if (current || make.disabled) return;
  current = new AbortController();
  const progress = el('progress');
  make.disabled = el('auth').querySelector('button').disabled = model.disabled = true;
  el('stop').hidden = progress.hidden = false;
  progress.removeAttribute('value');
  status.textContent = 'Preparing image…';
  try {
    const fields = { prompt: el('prompt').value, model: model.value, seed: Number(el('seed').value),
      steps: Number(el('steps').value), size: el('width').value + 'x' + el('height').value,
      background: el('alpha').checked ? 'transparent' : 'opaque' };
    const url = await renderImage(fields, [...files.files], current.signal, (step, total) => {
      progress.max = total;
      progress.value = step;
      status.textContent = step === total ? 'Decoding image…' : 'Step ' + step + ' of ' + total;
    });
    el('result').src = el('download').href = url;
    el('result').hidden = el('download').hidden = false;
    el('empty').hidden = true;
    status.textContent = fields.size + ' · Seed ' + fields.seed;
  } catch (e) {
    status.textContent = current.signal.aborted ? 'Cancelled' : e.message;
  } finally {
    el('stop').hidden = progress.hidden = true;
    make.disabled = el('auth').querySelector('button').disabled = model.disabled = false;
    current = null;
  }
};
connect();
