// What the button of the model screen starts: it changes the configuration if that is asked, loads the model and follows it to
// its end. It lives outside the screen, so the screen can be closed while it runs (no DOM; tested in ui/test/setup.test.mjs).
import { isUnreachable, persist, pauseFor } from './net.js';
import { tokens } from './setup.js';

// `api`: read(action, data) and change(action, data) of /gaudium/engine, load(model, disabled), engine(), fusion(), setFusion(mode).
// `onChange(job)` after every step, `onEngine(status)` with every engine record read. `job`: { plan, step, waiting, ended, error }.
export function setupJobs({ api, onChange = () => {}, onEngine = () => {}, pause = pauseFor }) {
  let job = null, stop = false;
  const tell = (change) => { job = { ...job, ...change }; onChange(job); };
  const waiting = (why) => { if (job.waiting !== why) tell({ waiting: why }); };
  const hold = (attempt, busy = false) => persist(attempt, { waiting, stopped: () => stop, busy, pause });
  const setup = () => hold(() => api.read('setup'));

  // Does the server run with what the plan asked for?
  async function applied(plan, now) {
    const row = now.profiles.find((r) => r.id === plan.target);
    if (!row) return 'The server refused this model and kept its earlier configuration.';
    if (plan.context && row.context !== plan.context) return 'The server could not start with this context. It kept its earlier configuration.';
    if (plan.head && !(await hold(() => api.read('heads', { id: plan.target }))).heads.some((h) => h.name === plan.head && h.current)) {
      return 'The server could not use this DFusion draft. It kept its earlier configuration.';
    }
    return '';
  }

  // Changes the configuration; the server restarts for it. The answer can get lost in a restart, so before the change is sent
  // again the server is asked whether it is there already. Resolves with the new server process.
  async function configure(plan) {
    let base = plan.instance, lost = false, sent = 0;
    const change = () => (plan.register ? api.change('register', plan.register)
      : api.change(plan.head ? 'select_head' : 'set_context', { id: plan.target,
        ...(plan.head && { head: plan.head, create: !!plan.create }), ...(plan.context && { context: plan.context }) }));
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
      try { sent++; await change(); } catch (e) { lost = isUnreachable(e); if (!lost) sent--; throw e; }
    }, true);
    tell({ step: 'Restarting the server with the new configuration…' });
    for (;;) {
      const now = await setup();
      if (now.instance !== base) {
        const wrong = await applied(plan, now);
        if (wrong) throw new Error(wrong);
        return now.instance;
      }
      if (stop) throw new Error('Stopped.');
      await pause(1000);
    }
  }

  // Loads the model and waits for the end. A load that a restart of the server cut off is asked for again.
  async function load(plan) {
    const { target } = plan;
    tell({ step: `Loading ${plan.label}…` });
    for (;;) {
      const { status } = await hold(() => api.load(target, plan.disabled), true);
      if (status) onEngine(status);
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
    try {
      if (plan.register || plan.head || plan.context) { plan.instance = await configure(plan); resized = !!plan.before; }
      await load(plan);
      resized = false;
      if (plan.mode) {
        const status = await hold(() => api.fusion());
        if (status.model !== plan.target) throw new Error('The DFusion model changed. Open this screen again to check the selection.');
        await hold(() => api.setFusion(plan.mode));
      }
      tell({ ended: 'ok', step: '', waiting: '' });
    } catch (e) {
      let error = e.message;
      if (resized && !stop) {   // the new size passed the server's checks and then did not load: back to the old one
        tell({ step: `This size did not load. Going back to ${tokens(plan.before)} tokens…` });
        try {
          const old = { ...plan, head: '', register: null, context: plan.before };
          await configure(old); await load(old);
          error += ` The model is back at ${tokens(plan.before)} tokens.`;
        } catch (again) { error += ` The old size could not be restored: ${again.message}`; }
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
      stop = false; job = { plan, step: '', waiting: '', ended: '', error: '' };
      return run(plan);
    },
    // Ends a wait. A load the server has started goes on.
    stop() { stop = true; },
    clear() { if (job && job.ended) { job = null; onChange(job); } },
  };
}
