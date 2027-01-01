// What the button of the model screen starts: it changes the configuration if that is asked, loads the model and follows it to
// its end. It lives outside the screen, so the screen can be closed while it runs (no DOM; tested in ui/test/setup.test.mjs).
import { isUnreachable, persist, pauseFor } from './net.js';
import { sameFormats } from './formats.js';
import { tokens } from './setup.js';

// `api`: read(action, data) and change(action, data) of /gaudium/engine, load(model, disabled), engine(), fusion(), setFusion(mode),
// stopping() (what a server that stops waits for, or null).
// A plan that changes something has `earlier`: { context, formats, room, head, disabled } as the server has them before it.
// `onChange(job)` after every step, `onEngine(status)` with every engine record read. `job`: { plan, step, waiting, stops, since, ended, error }.
// The server's own words, as a sentence: "The server was asked to stop and waits until its worker has closed the card."
export function stopLine(now) {
  const words = now?.error?.message;
  if (!words) return '';
  return words[0].toUpperCase() + words.slice(1) + '.';
}
// How long it has waited: apart from the sentence, which would else be read out again with every second.
export const stopTime = (now) => now?.waited_s >= 0 && now.limit_s ? `${now.waited_s} s so far, at most ${now.limit_s} s` : '';

// Is the file `name` the draft of the plan? The server puts the formats into the name of a new one: "coding.dfusion" becomes
// "coding.bf16.dflash2.dfusion".
export const isDraft = (name, plan) => name === plan.head || !!plan.create && name.startsWith(plan.head.replace(/dfusion$/, '')) && name.endsWith('.dfusion');

// Is the server away because this job has just asked for its restart? One that takes longer than this is told as away.
const RESTART_MS = 120000;
export const restarting = (job, now = Date.now()) => !!job && !job.ended && job.waiting === 'server' && !!job.restart && now - job.restart < RESTART_MS;

export function setupJobs({ api, onChange = () => {}, onEngine = () => {}, pause = pauseFor }) {
  let job = null, stop = false;
  const tell = (change) => { job = { ...job, ...change }; onChange(job); };
  // A server can take minutes to stop, because its worker closes the card first. It says so in /health, asked at every try.
  const waiting = (why) => {
    if (job.waiting !== why) tell({ waiting: why, stops: '', since: '' });
    if (why !== 'server' || !api.stopping) return;
    const { plan } = job;
    api.stopping().then((now) => {
      const stops = stopLine(now), since = stopTime(now);
      // (the job may have ended and gone before this answer came)
      if (job?.plan === plan && job.waiting === 'server' && (job.stops !== stops || job.since !== since)) tell({ stops, since });
    });
  };
  const hold = (attempt, busy = false) => persist(attempt, { waiting, stopped: () => stop, busy, pause });
  const setup = () => hold(() => api.read('setup'));

  const sameRoom = (row, room) => row.slotsSet === room.slots && row.imagesSet === room.images
    && (room.kept === undefined || row.keptSet === room.kept)
    && (room.ple === undefined || (row.pleSet ?? null) === room.ple)
    && (room.drafts === undefined || (row.draftsSet ?? null) === room.drafts);

  // Does the server run with what the plan asked for?
  async function applied(plan, now) {
    const row = now.profiles.find((r) => r.id === plan.target);
    if (plan.undo) {
      const back = row && row.context === plan.context && (!plan.formats || sameFormats(row.formats, plan.formats))
        && (!plan.room || sameRoom(row, plan.room))
        && (plan.head === undefined || ((await hold(() => api.read('heads', { id: plan.target }))).heads.find((h) => h.current)?.name || '') === plan.head);
      return back ? '' : 'the server did not take them.';
    }
    if (!row) return 'The server refused this model and kept its earlier configuration.';
    if (plan.context && row.context !== plan.context) return 'The server could not start with this context. It kept its earlier configuration.';
    if (plan.room && !sameRoom(row, plan.room)) {
      const tiers = plan.room.kept !== undefined && row.keptSet !== plan.room.kept
        || plan.room.ple !== undefined && (row.pleSet ?? null) !== plan.room.ple
        || plan.room.drafts !== undefined && (row.draftsSet ?? null) !== plan.room.drafts;
      return `The server could not start with these ${tiers ? 'load settings' : 'slots and images'}. It kept its earlier configuration.`;
    }
    if (plan.formats && !sameFormats(row.formats, plan.formats)) return `The server could not start with these formats. It kept its earlier configuration.${row.formatsLost ? ' ' + row.formatsLost : ''}`;
    if (plan.head && !(await hold(() => api.read('heads', { id: plan.target }))).heads.some((h) => h.current && isDraft(h.name, plan))) {
      return 'The server could not use this DFusion draft. It kept its earlier configuration.';
    }
    return '';
  }

  // Changes the configuration; the server restarts for it. The answer can get lost in a restart, so before the change is sent
  // again the server is asked whether it is there already. Resolves with the new server process.
  async function configure(plan) {
    let base = plan.instance, lost = false, sent = 0;
    const views = plan.views !== undefined ? { live_views: plan.views } : {};
    const change = () => (plan.undo ? api.change('undo', { id: plan.target, change: plan.change, disabled_taps: plan.disabled, ...views }) : plan.register ? api.change('register', { ...plan.register, disabled_taps: plan.disabled, ...views })
      : api.change(plan.head ? 'select_head' : plan.formats ? 'set_formats' : 'set_context', { id: plan.target, disabled_taps: plan.disabled, ...views,
        ...(plan.head && { head: plan.head, create: !!plan.create }), ...(plan.context && { context: plan.context }), ...plan.room, ...(plan.formats && { formats: plan.formats }) }));
    tell({ step: 'Checking the configuration…' });
    await hold(async () => {
      if (lost) {
        const now = await api.read('setup');
        if (now.instance !== base) {
          const wrong = await applied(plan, now);
          if (!wrong) return;
          if (sent > 1) throw new Error(wrong);   // taken twice, refused twice
          base = now.instance;
        }
        lost = false;
      }
      try {
        sent++;
        const reply = await change();
        if (!plan.undo) plan.change = reply?.change;
      } catch (e) { lost = isUnreachable(e); if (!lost) sent--; throw e; }
    }, true);
    tell({ step: 'Restarting the server with the new configuration…', restart: Date.now() });
    for (;;) {
      const now = await setup();
      if (now.instance !== base) {
        const wrong = await applied(plan, now);
        if (wrong) throw new Error(wrong);
        tell({ restart: 0 });
        return now.instance;
      }
      if (stop) throw new Error('Stopped.');
      await pause(1000);
    }
  }

  // Loads the model and waits for the end. A load that a restart of the server cut off is asked for again. After the restart of a
  // change the server loads the model by itself: that load is followed, not asked for a second time.
  async function load(plan, changed = false) {
    const { target } = plan;
    tell({ step: `Loading ${plan.label}…` });
    for (;;) {
      const now = changed && await hold(() => api.engine()), own = now && now.load;
      if (now) onEngine(now);
      changed = false;
      // (a record of a load that is over says nothing about the one that is wanted)
      const follow = own && own.by === 'screen' && own.model === target && (own.active || own.error || now.state === 'ready' && now.resident === target);
      if (!follow) {
        const { status } = await hold(() => api.load(target, plan.disabled, ...(plan.views !== undefined ? [plan.views] : [])), true);
        if (status) onEngine(status);
      }
      let away = false, quiet = 0;
      for (;;) {
        const e = await hold(async () => { try { return await api.engine(); } catch (x) { away = away || isUnreachable(x); throw x; } });
        onEngine(e);
        const l = e.load;
        const moving = (l && l.active) || !!e.switching_to || ['queued', 'loading', 'stopping'].includes(e.state);
        if (!moving) {
          if (e.state === 'ready' && e.resident === target) return;
          if (away) break;
          if (l && l.error && l.model === target) throw new Error(l.error);
          if (e.state === 'failed' && e.last_error) throw new Error(e.last_error);
          if (l && l.model !== target) throw new Error(`${l.model} was loaded in between, by someone else. Press the button again to load ${plan.label}.`);
          if (++quiet > 2) throw new Error(`${plan.label} did not stay loaded.`);
        }
        await pause(1500);
      }
    }
  }

  async function run(plan) {
    let resized = false;
    const changes = !!(plan.register || plan.head || plan.context || plan.room || plan.formats);
    try {
      if (changes) { plan.instance = await configure(plan); resized = !!plan.earlier; }
      await load(plan, changes);
      resized = false;
      if (plan.mode) {
        const status = await hold(() => api.fusion());
        // (a draft of other formats is left out by the server itself)
        const off = plan.mode === 'disabled' && status.enabled === false;
        if (!off && status.model !== plan.target) throw new Error('The DFusion model changed. Open this screen again to check the selection.');
        if (!off) await hold(() => api.setFusion(plan.mode));
      }
      tell({ ended: 'ok', step: '', waiting: '' });
    } catch (e) {
      let error = e.message;
      if (resized && !stop && !plan.change) {
        error += ' The server did not return a change ID. Check the current settings before trying again.';
      } else if (resized && !stop) {   // what was chosen passed the server's checks and then did not load: back to what ran before
        // (one saved state on the server, put back in one step: context, slots, images, formats and draft)
        const { earlier } = plan, size = !plan.formats && !plan.room && !plan.head;
        const was = size ? `${tokens(earlier.context)} tokens` : 'its earlier settings';
        tell({ step: `This ${size ? 'size' : 'choice'} did not load. Going back to ${was}…` });
        try {
          const old = { target: plan.target, label: plan.label, instance: plan.instance, edits: plan.edits, change: plan.change, undo: true, disabled: earlier.disabled, ...(earlier.views !== undefined && { views: earlier.views }), context: earlier.context,
            formats: earlier.formats, room: earlier.room, head: plan.head ? earlier.head : undefined };
          await configure(old); await load(old, true);
          error += ` The model is back at ${was}.`;
        } catch (again) { error += ` The earlier settings could not be restored: ${again.message}`; }
      }
      tell({ ended: stop ? 'stopped' : 'error', error: stop ? '' : error, step: '', waiting: '' });
    }
  }

  return {
    get: () => job,
    running: () => !!job && !job.ended,
    // Resolves when the job has ended; a second start while one runs is refused.
    start(plan) {
      if (job && !job.ended) return null;
      // Only the answer to this job's edit can identify what to undo, even if a restart lost the answer.
      plan = { ...plan, change: null };
      stop = false; job = { plan, step: '', waiting: '', stops: '', since: '', restart: 0, ended: '', error: '' };
      return run(plan);
    },
    // Ends a wait. A load the server has started goes on.
    stop() { stop = true; },
    clear() { if (job && job.ended) { job = null; onChange(job); } },
  };
}
