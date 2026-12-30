// One image request to the server, with its progress.
import { authHeaders } from './api.js';
import { request } from './net.js';
import { readSSE } from './stream.js';

export async function renderImage(fields, files, signal, progress, fetcher = fetch) {
  const data = { ...fields, stream: true };
  const edit = files.length > 0;
  const body = edit ? new FormData() : JSON.stringify(data);
  if (edit) {
    for (const [key, value] of Object.entries(data)) body.append(key, String(value));
    for (const file of files) body.append('image[]', file);
  }
  const headers = authHeaders(edit ? {} : { 'Content-Type': 'application/json' });
  const response = await request(edit ? '/v1/images/edits' : '/v1/images/generations',
    { method: 'POST', headers, body, signal }, fetcher);
  let png;
  await readSSE(response, (line) => {
    if (line === '[DONE]') return;
    const item = JSON.parse(line);
    if (item.error) throw new Error(item.error.message);
    if (item.type === 'image.progress') progress(item.step, item.steps);
    else png = item.data?.[0]?.b64_json;
  }, signal);
  signal.throwIfAborted();
  if (!png) throw new Error('The stream ended without an image.');
  return 'data:image/png;base64,' + png;
}
