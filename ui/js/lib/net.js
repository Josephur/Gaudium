// Every request of the page to its own server goes through `request`: one place says what a failure means, in plain words
// (no DOM; tested in ui/test/net.test.mjs).
export const UNREACHABLE = 'The server is not reachable. It is restarting or down.';

// Answers of a proxy or tunnel whose server is away. The server itself uses 503 too, with a message of its own.
const AWAY = [502, 503, 504, 520, 521, 522, 523, 524, 525, 526, 530];
// What a server says to every request while it stops (server/mod.rs): it is as good as away, the next one is to be asked.
export const STOPPING = 'the server is stopping';
const ownMessage = (body) => (body && body.error && typeof body.error.message === 'string' && body.error.message) || '';
export const isAway = (status, body) => AWAY.includes(status) && ['', STOPPING].includes(ownMessage(body));

export class HttpError extends Error {
  constructor(status, body) {
    const away = isAway(status, body);
    super(away ? UNREACHABLE : ownMessage(body) || `The server did not accept this request (code ${status}).`);
    this.status = status; this.type = (body && body.error && body.error.type) || ''; this.body = body; this.unreachable = away;
  }
}

const lost = () => Object.assign(new Error(UNREACHABLE), { unreachable: true });
// a fetch, or the reading of its answer, that broke: the browsers' own words for it
const broke = (e) => e instanceof TypeError || /Failed to fetch|NetworkError|network error|Load failed/i.test(String(e && e.message));
export const isUnreachable = (e) => !!e && e.name !== 'AbortError' && (e.unreachable === true || (e.status == null && broke(e)));

// fetch(), but a failure is an error in plain words: `unreachable` when the server is away, else `status` and the server's message
export async function request(path, opts, fetcher = fetch) {
  let r;
  try { r = await fetcher(path, opts); } catch (e) { throw e && e.name === 'AbortError' ? e : lost(); }
  if (r.ok) return r;
  let body = null;
  try { body = await r.json(); } catch { body = null; }
  throw new HttpError(r.status, body);
}
export async function requestJson(path, opts, fetcher = fetch) {
  const r = await request(path, opts, fetcher);
  try { return await r.json(); } catch (e) {
    if (e instanceof SyntaxError) throw new Error('The server sent an answer this page cannot read.');
    throw e && e.name === 'AbortError' ? e : lost();
  }
}

export const pauseFor = (ms) => new Promise((r) => setTimeout(r, ms));

// Runs `attempt` again while the server is away; with `busy`, also while it answers 409 (a reply or a load holds the engine).
// `waiting('server' | 'busy' | '')` follows the wait. `stopped()` ends it with the last error; any other error passes through.
export async function persist(attempt, { waiting = () => {}, stopped = () => false, busy = false, pause = pauseFor, every = 1500 } = {}) {
  for (;;) {
    try { const value = await attempt(); waiting(''); return value; } catch (e) {
      const why = isUnreachable(e) ? 'server' : busy && e.status === 409 ? 'busy' : '';
      if (!why || stopped()) { waiting(''); throw e; }
      waiting(why);
      await pause(every);
      if (stopped()) { waiting(''); throw e; }
    }
  }
}
