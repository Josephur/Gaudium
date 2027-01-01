// The settings of a reply (Settings, Replies): the groups of lib/options.js, a mark at each value that differs from the default, and
// one button that puts them all back. A setting the loaded model cannot use stays in place, switched off, with the reason.
import { html, cx } from './h.js';
import { Field, Seg, Changed } from './fields.js';
import { DraftPick } from './drafts.js';
import { GROUPS, OPTIONS, wrongValue, blocked, answersNote } from '../lib/options.js';
import { answersMax } from '../lib/answers.js';
import { draftHelp } from '../lib/drafts.js';
import { thinkingFixed } from '../lib/model.js';
import { methodInfo, greedyOnly } from '../lib/stats.js';
import { methodPickLabel } from '../lib/methods.js';

function TextOption({ o, value, changed, set }) {
  const wrong = wrongValue(o, value), id = 's-' + o.key;
  return html`<${Field} id=${id} label=${o.label} changed=${changed} help=${html`${wrong ? html`<span class="wrong" role="alert">${wrong}</span> ` : null}${o.help}`}>
    <textarea id=${id} rows=${o.kind === 'json' ? 6 : 2} spellcheck="false" value=${value} placeholder=${o.placeholder || ''} aria-invalid=${!!wrong} aria-describedby=${id + '-help'} onInput=${(e) => set(o.key, e.target.value)}></textarea></${Field}>`;
}

function NumberOption({ o, value, dflt, changed, set, why }) {
  const wrong = wrongValue(o, value), id = 's-' + o.key;
  return html`<${Field} id=${id} label=${o.label} changed=${changed} help=${why || (wrong ? html`<span class="wrong" role="alert">${wrong}</span>` : o.help)}>
    <input id=${id} type="number" disabled=${!!why} min=${o.min} max=${o.max} step=${o.whole ? 1 : 'any'} inputmode=${o.whole ? 'numeric' : 'decimal'} value=${value} aria-invalid=${!!wrong} aria-describedby=${id + '-help'}
      placeholder=${o.empty || (dflt != null ? `default: ${dflt}` : 'default')} onInput=${(e) => set(o.key, e.target.value)} /></${Field}>`;
}

export function ReplyOptions({ settings, set, props, model, changed, idle = [], onReset, tools = 0, methods, efforts, greedyOnlyList, greedyMethod, sampledMethod, drafts, onDrafts, greedy = false, ghost = false, insight = false }) {
  const most = answersMax(props), s = { ...settings, answersMax: most };
  const def = (props && props.default_generation_settings && props.default_generation_settings.params) || {};
  const guard = (props && props.loop_guard) || {};
  const guardDefault = (key) => ({ loopRepeats: guard.repeats || null, loopTokens: guard.tokens || null })[key];
  const isChanged = (key) => changed.some((o) => o.key === key);
  const fixed = thinkingFixed(props);
  const row = (o, control, help) => html`<div class=${cx('field', isChanged(o.key) && 'changed')}><span class="lbl">${o.label}${isChanged(o.key) ? html`<${Changed} />` : null}</span>${control}<div class="help">${help}</div></div>`;
  const special = {
    thinking: (o) => row(o, html`<${Seg} label="Thinking" value=${s.thinking} disabled=${!!fixed} onChange=${(v) => set('thinking', v)} options=${[['on', 'On'], ['off', 'Off']]} />`, fixed || 'The model reasons before it answers.'),
    effort: (o) => row(o, html`<${Seg} label="Effort" value=${s.effort} disabled=${!efforts.length || s.thinking === 'off'} onChange=${(v) => set('effort', v)} options=${[['default', 'Default'], ...efforts.map((l) => [l, l[0].toUpperCase() + l.slice(1)])]} />`,
      !efforts.length ? 'This model has no effort levels.' : s.thinking === 'off' ? 'Thinking is off.' : 'How long the model reasons.'),
    draftTokens: (o) => html`<${Field} id="s-drafts" label=${o.label} changed=${isChanged(o.key)} help=${`How many tokens the drafter guesses ahead in each step. ${draftHelp(drafts.range, drafts.range && drafts.range.max ? methodInfo(greedyMethod || sampledMethod || '').short : '')}${drafts.why && drafts.range && drafts.range.max ? ` ${drafts.why}` : ''}`}>
      <${DraftPick} id="s-drafts" plan=${drafts} onPick=${onDrafts} /></${Field}>`,
    method: (o) => html`<${Field} id="s-method" label=${o.label} changed=${isChanged(o.key)} help=${methods.length > 1 ? 'Which of the loaded ways to draft is used. One marked “greedy” runs at temperature 0.' : `The loaded model has one way to draft${methods.length || greedyMethod || sampledMethod ? `: ${methodInfo(methods[0] || greedyMethod || sampledMethod).label}` : ''}.`}>
      <select id="s-method" value=${s.method} disabled=${methods.length < 2} onChange=${(e) => set('method', e.target.value)}><option value="default">engine default</option>${methods.length > 1 ? methods.map((m) => html`<option value=${m}>${methodPickLabel(m)} (${m})${greedyOnly(m, greedyOnlyList) ? ' · greedy' : ''}</option>`) : null}</select></${Field}>`,
  };
  const field = (o) => {
    if (special[o.key]) return special[o.key](o);
    if (o.key === 'answers') {   // the range is the server's own (an older one does not say it)
      const note = answersNote({ ...s, ghost, insight }, { tools, greedy });
      o = { ...o, ...(most > 1 ? { max: most } : {}), help: html`${note ? html`<span role="status">${note}</span> ` : null}${o.help}` };
    }
    const why = blocked(o.key, s, { tools }), c = isChanged(o.key);
    if (o.choices) return row(o, html`<${Seg} label=${o.label} value=${s[o.key]} disabled=${!!why} onChange=${(v) => set(o.key, v)} options=${o.choices} />`, why || o.help);
    if (o.kind) return html`<${TextOption} key=${o.key} o=${o} value=${s[o.key]} changed=${c} set=${set} />`;
    return html`<${NumberOption} key=${o.key} o=${o} value=${s[o.key]} dflt=${o.param ? def[o.param] : guardDefault(o.key)} changed=${c} set=${set} why=${why} />`;
  };
  return html`<div class="opt-head">
      <span role="status">${changed.length ? `${changed.length} ${changed.length === 1 ? 'setting differs' : 'settings differ'} from the default` : 'Everything is at its default'}${model ? html` for <b>${model}</b>` : null}.${idle.length ? ` Saved, but not in use now: ${idle.map((o) => o.label).join(', ')}.` : ''}</span>
      <button class="btn" id="s-reset" disabled=${!changed.length && !idle.length} onClick=${onReset}>Reset to defaults</button>
    </div>
    ${GROUPS.map((g) => { const own = OPTIONS.filter((o) => o.group === g.id && (!o.only || o.only(s)));
      const body = html`${g.help ? html`<p class="notice">${g.help}</p>` : null}<div class="grid2">${own.map(field)}</div>`;
      return g.folded ? html`<details class="opt-group" open=${own.some((o) => isChanged(o.key))}><summary><h3>${g.name}</h3></summary>${body}</details>`
        : html`<section class="opt-group" aria-labelledby=${'g-' + g.id}><h3 id=${'g-' + g.id}>${g.name}</h3>${body}</section>`; })}`;
}
