// UI settings, kept in localStorage (per browser). Empty sampling fields = the server's defaults (generation_config.json).
export const DEFAULTS = {
  apiKey: '',
  system: '',
  theme: 'system',            // system | light | dark
  thinking: 'on',             // on | off
  effort: 'default',          // default | a level of the model's template (/props chat_template_caps.reasoning_effort_levels)
  showReasoning: 'stream',    // stream: open while it streams, then folds | always | never
  temperature: '', top_k: '', top_p: '', min_p: '', seed: '', max_tokens: '',
  presence_penalty: '', frequency_penalty: '', repetition_penalty: '', thinking_budget: '',
  format: 'text', schema: '', // text | json | schema (response_format), with the schema as typed
  answers: '',                // answers to one message (`n`), each a branch ('': 1)
  stop: '', bias: '',         // stop texts, one per line; token biases, "number value" per line
  promptCache: 'on', coupled: 'on', draftTrunc: 'on', ignoreEos: 'off',
  loopGuard: 'default', loopRepeats: '', loopTokens: '',   // default (the server's) | off | own
  toolChoice: 'auto', parallelTools: 'on',
  method: 'default',          // gaudium_method: default (greedy -> engine greedy default, sampled -> sampled default) or a loaded run
  byModel: {},                // the settings of a reply by model id (lib/options.js): values that differ from the ones above
  draftTokens: {},            // gaudium_draft_tokens by model id: 'auto', 'off', '3' or 'max:3'; no entry = the server's default (lib/drafts.js)
  sendReasoning: true,        // send earlier turns' reasoning back (the template re-renders it; prefix reuse matches)
  pdfMode: 'text',            // text | images
  videoFps: 2,                // frames per second of video time drawn from an attached video file (the model's own rate is 2)
  videoMaxFrames: 64,         // at most this many frames of one video file (a longer video is sampled more thinly)
  videoMaxSide: 768,          // the longer side of a drawn frame in pixels (0 = the video's own size)
  pasteToFile: 2500,          // pasted text longer than this becomes a text attachment (0 = never)
  telemetry: true,            // the live strip under a streaming reply
  builtinTools: true,         // get_datetime
  askTools: true,             // ask before running a tool
  maxToolTurns: 12,
  autoCompact: true,          // compact the conversation before a turn that would pass compactAt % of the context (docs/ui.md 10)
  compactAt: 90,              // percent of the context: the conversation + the draft + the reply's reserve
  a2ui: false,                // interactive interfaces: declare this page's A2UI renderer in requests (the server must offer it).
                              // TESTING DEFAULT: on while A2UI is being tried out; set back to false before a release (AGENTS.md 10)
  insight: true,              // the panels of the NIC-core features, on a server that offers them (lib/insight.js)
  ghost: true,                // ghost drafts: the drafts of each speculative step in grey ahead of the reply, on a server that offers them (lib/ghost.js)
  xray: false,                // Brain Scan X-Ray mode: request top_logprobs, shade tokens by Shannon entropy, hover branches, click-to-fork, MoE routing overlay
  xrayTop: '',                // the likeliest tokens X-Ray asks for at each place ('': 5)
  custom: '',                 // extra request JSON (merged last)
  mcpServers: [],             // [{id, name, url, headers, proxy, enabled, enabledTools, disabledTools}]
  allowedTools: [],           // tools that run without asking ("server/tool")
};

const KEY = 'gaudium-ui.settings.v1';
export function loadSettings() {
  try { const s = JSON.parse(localStorage.getItem(KEY) || '{}'); return { ...DEFAULTS, ...s }; } catch { return { ...DEFAULTS }; }
}
export function saveSettings(s) {
  try { localStorage.setItem(KEY, JSON.stringify(s)); } catch { /* storage blocked: settings last for this tab */ }
}
export function applyTheme(theme) {
  const r = document.documentElement;
  if (theme === 'light' || theme === 'dark') r.setAttribute('data-theme', theme); else r.removeAttribute('data-theme');
}
export function effectiveDark() {
  const t = document.documentElement.getAttribute('data-theme');
  if (t) return t === 'dark';
  return window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches;
}

// the docked live readout shrunk to one line (a per-browser view choice, apart from the request settings)
const DOCK_KEY = 'gaudium-ui.dock.collapsed';
export function loadDockCollapsed() { try { return localStorage.getItem(DOCK_KEY) === '1'; } catch { return false; } }
export function saveDockCollapsed(v) { try { localStorage.setItem(DOCK_KEY, v ? '1' : '0'); } catch { /* storage blocked: lasts for this tab */ } }

// the part of the model insights shown (a tab of js/ui/insight.js), kept the same way
const TAB_KEY = 'gaudium-ui.insight.tab';
export function loadInsightTab() { try { return localStorage.getItem(TAB_KEY); } catch { return null; } }
export function saveInsightTab(id) { try { localStorage.setItem(TAB_KEY, id); } catch { /* storage blocked: lasts for this tab */ } }

// whether an Observatory in a hidden tab goes on asking the server, and with that recording (js/observatory/source.js)
export const BACKGROUND_KEY = 'gaudium-ui.observatory.background';
let ownBackground; // the choice of this tab where storage is blocked
export function loadBackground() { try { return ownBackground ?? localStorage.getItem(BACKGROUND_KEY) !== '0'; } catch { return true; } }
export function saveBackground(v) { try { localStorage.setItem(BACKGROUND_KEY, v ? '1' : '0'); ownBackground = undefined; } catch { ownBackground = v; } }
