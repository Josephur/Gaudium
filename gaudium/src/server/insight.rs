//! The readouts of the features on the NIC cores (`--context-radar`) on the wire.
//!
//! Nothing here changes a response of a server without the features, and with them only a
//! request that asks (`"gaudium_insight": true`, as the Web UI does when `/props` offers it)
//! gets them:
//!
//! - `/props` carries `"insight": {"radar": {...}, "request_field": "gaudium_insight"}`;
//! - the chunks of the request's stream carry, when a readout arrived since the last chunk,
//!   one more top-level member beside `timings`:
//!   `"gaudium_insight": {"radar": {"step", "from", "to", "chunk_tokens", "n", "heat", "top",
//!   "core_us"}}`;
//! - `GET /gaudium/insight/passage?from=<position>&to=<position>` returns the text of a run of
//!   positions of the last such request's context, for a click on the minimap.
//!
//! `heat` is one byte per chunk (base64): how far the chunk's score stands above the middle of
//! all chunks' scores in that step, in robust units, 255 for the top of the scale. The scores
//! themselves are sums of pre-softmax attention scores over a chunk (`nic::radar`): a similarity
//! of the step's queries to the chunk as a whole, not the attention the model paid.
//! Everything here is presentation of a readout; it decides nothing.

use crate::json::JsonValue;
use std::sync::Arc;

use crate::model_spec::ModelFamily;
use crate::nic::insight::{Item, ProbeFrame, RadarFrame, SteerFrame};
use crate::nic::options::{self, Unavailable};
use crate::steer::{Ask, Control, Steering};

/// The request field that asks for the readouts.
pub const REQUEST_FIELD: &str = "gaudium_insight";

/// The request field that sets the request's own steering control (`--steer`).
pub const STEER_FIELD: &str = "gaudium_steer";

/// Robust standard deviations above the middle that give full heat.
const FULL_HEAT: f64 = 8.0;

/// Does this server offer readouts at all (for some model)?
pub fn offered() -> bool {
    let o = options::configured();
    o.radar || o.asks_probes() || o.asks_steer()
}

/// Why model `id` has no steering on a server that asked for it (no file is named for it), before
/// its load has said so.
const NO_PATCH: &str = "no patch file is named for this model";

/// The steering of model `id` if it runs for the model: a patch is named for it, was read, and
/// the model's load did not leave the feature off.
pub fn steering_of(off: Option<&[Unavailable]>, id: &str) -> Option<Arc<Steering>> {
    if off_reason(off, options::STEER_FLAG).is_some() {
        return None;
    }
    options::get().steer_for(Some(id)).and_then(|p| crate::steer::loaded(&p))
}

fn num(x: f64) -> String {
    if x.is_finite() {
        format!("{x:.4}")
    } else {
        "0".to_string()
    }
}

fn control_json(c: &Control) -> String {
    format!("{{\"enabled\":{},\"mode\":\"{}\",\"alpha\":{}}}", c.enabled, c.mode.word(), num(c.alpha))
}

/// A patch with its live control, as `/props` and the admin route show it. `family`
/// decides whether the engine's decode step applies the dose (`steer::apply_status_for`).
pub fn steering_json(st: &Steering, family: ModelFamily) -> String {
    let p = &st.patch;
    let q = crate::json::quote_json;
    let numbers = |d: &crate::steer::Direction| {
        format!(
            "\"threshold\":{},\"mean_base\":{},\"std_base\":{},\"mean_target\":{},\"quant_cos\":{}",
            num(d.threshold),
            num(d.mean_base),
            num(d.std_base),
            num(d.mean_target),
            num(d.quant_cos)
        )
    };
    let layers: Vec<String> = p.layers.iter().map(|l| format!("{{\"layer\":{},{}}}", l.layer, numbers(&l.dir))).collect();
    let prompt: Vec<String> = p.prompt.iter().map(|r| format!("{{\"name\":{},\"back\":{},\"cos\":{},{}}}", q(&r.name), r.back, num(p.cos_to_trigger(&r.dir)), numbers(&r.dir))).collect();
    let apply = crate::steer::apply_status_for(family);
    format!(
        "{{\"enabled\":true,\"request_field\":\"{STEER_FIELD}\",\"name\":{},\"title\":{},\"what\":{},\"base_label\":{},\"target_label\":{},\
         \"hidden\":{},\"layers\":[{}],\"trigger_layer\":{},\"prompt\":[{}],\
         \"rule\":{{\"alpha\":{},\"release\":{},\"ramp\":{},\"hold\":{}}},\"alpha_range\":[{},{}],\
         \"control\":{},\"core\":{},\"apply\":{{\"wired\":{},\"why\":{}}}}}",
        q(&p.name),
        q(&p.title),
        q(&p.what),
        q(&p.base_label),
        q(&p.target_label),
        p.hidden,
        layers.join(","),
        p.layers[p.trigger].layer,
        prompt.join(","),
        num(p.rule.alpha),
        num(p.rule.release),
        num(p.rule.ramp),
        p.rule.hold.map_or("null".to_string(), |h| h.to_string()),
        num(p.alpha_min),
        num(p.alpha_max),
        control_json(&st.control()),
        crate::nic::layout::ARC_PATCHER,
        apply.wired,
        q(if apply.wired { "" } else { apply.why }),
    )
}

/// What `/props` says of steering for model `id`, whose load left `off`: the patch with its
/// layers, calibration, rule and live control; or why the model is served without it.
fn steer_json(off: Option<&[Unavailable]>, id: &str, family: ModelFamily) -> String {
    let o = options::configured();
    if !o.asks_steer() {
        return "{\"enabled\":false}".to_string();
    }
    if off_reason(off, options::STEER_FLAG).is_some() {
        return feature_json(true, off, options::STEER_FLAG);
    }
    match steering_of(off, id) {
        Some(st) => steering_json(&st, family),
        None => format!("{{\"enabled\":false,\"unavailable\":{}}}", crate::json::quote_json(NO_PATCH)),
    }
}

/// Pure core of [`steer_ask`]: refuses per-request `gaudium_steer` when steering is absent or
/// when the engine of `family` does not apply the projection and the
/// resolved control enables steering (`ctl.enabled == true`). Explicitly turning steering off
/// (`{"enabled": false}`) stays accepted on every engine with `--steer`.
// TODO(proof #1217): any per-request gaudium_steer enabling steering on an engine where
// `apply_status_for` is `wired: false` is rejected with a clear error, while disabling steering
// (`ctl.enabled == false`) is accepted on every steered engine.
fn steer_ask_with(
    val: &JsonValue,
    st: Option<&Steering>,
    off: Option<&[Unavailable]>,
    family: ModelFamily,
) -> Result<Option<Ask>, String> {
    let Some(field) = val.get(STEER_FIELD) else {
        return Ok(None);
    };
    let Some(st) = st else {
        let why = off_reason(off, options::STEER_FLAG).unwrap_or(NO_PATCH);
        return Err(format!("{STEER_FIELD}: this model is served without steering ({why})"));
    };
    let ask = Ask::parse(field).map_err(|e| format!("{STEER_FIELD}: {e}"))?;
    let ctl = st.control().with(&ask, &st.patch).map_err(|e| format!("{STEER_FIELD}: {e}"))?;
    let apply = crate::steer::apply_status_for(family);
    if !apply.wired && ctl.enabled {
        return Err(format!("{STEER_FIELD}: steering is not applied on this engine ({})", apply.why));
    }
    // TODO(proof #1217): any per-request gaudium_steer pins all three resolved fields
    // (enabled, mode, alpha) once so resumed runs (e.g. thinking-budget cut) keep the same values.
    Ok(Some(Ask {
        enabled: Some(ctl.enabled),
        mode: Some(ctl.mode),
        alpha: Some(ctl.alpha),
    }))
}

/// The request's own steering control: `Ok(None)` when it names none, the fields it names, or
/// why they are refused (a server or a model without steering, an engine that does not apply the
/// projection, or a field or a dose the patch does not take). Nothing is accepted and dropped.
pub fn steer_ask(
    val: &JsonValue,
    off: Option<&[Unavailable]>,
    id: &str,
    family: ModelFamily,
) -> Result<Option<Ask>, String> {
    if val.get(STEER_FIELD).is_none() {
        return Ok(None);
    }
    if !options::get().asks_steer() {
        return Err(format!("{STEER_FIELD}: this server was started without {}", options::STEER_FLAG));
    }
    let st = steering_of(off, id);
    steer_ask_with(val, st.as_deref(), off, family)
}

/// The admin route's change of the live control of model `id`: the patch as `/props` shows it
/// after the change, or why it is refused.
pub fn steer_set(
    val: &JsonValue,
    off: Option<&[Unavailable]>,
    id: &str,
    family: ModelFamily,
) -> Result<String, String> {
    if !options::get().asks_steer() {
        return Err(format!("this server was started without {}", options::STEER_FLAG));
    }
    let Some(st) = steering_of(off, id) else {
        return Err(format!("model '{id}' is served without steering ({})", off_reason(off, options::STEER_FLAG).unwrap_or(NO_PATCH)));
    };
    let ask = Ask::parse_route(val)?;
    st.set(&ask)?;
    Ok(steering_json(&st, family))
}

/// Why model `id` has no probes on a server that asked for the mind reader (no file is named for
/// it), before its load has said so.
const NO_PROBES: &str = "no probes file is named for this model";
/// Why a model that makes its own probes shows none before its first load.
const NOT_CALIBRATED: &str = "this model's probes are made when it first loads (--mind-reader auto)";

/// What `/props` says of the mind reader for model `id`, whose load left `off`: the layer and,
/// for each probe of the model's own file, what it tells apart and what it was measured to be
/// worth on held-out prompts; or why the model was loaded without it.
/// Why a model with `--mind-reader <id>=off` has no mind reader.
const PROBES_OFF_WHY: &str = "turned off for this model (--mind-reader <model id>=off)";
/// Why a model whose mind reader was switched off on the model screen has none.
const PROBES_DISABLED_WHY: &str = "turned off for this model";

fn format_mind_reader_enabled(set: &crate::nic::probes::ProbeSet) -> String {
    let probes: Vec<String> = set
        .probes
        .iter()
        .map(|p| {
            format!(
                "{{\"name\":{},\"title\":{},\"applies_to\":{},\"what\":{},\"held_out\":{{\"rows\":{},\"accuracy\":{:.4},\"baseline\":{:.4},\"auc\":{:.4}}}}}",
                crate::json::quote_json(&p.name),
                crate::json::quote_json(&p.title),
                crate::json::quote_json(&p.applies_to),
                crate::json::quote_json(&p.what),
                p.held_out.rows,
                p.held_out.accuracy,
                p.held_out.baseline,
                p.held_out.auc
            )
        })
        .collect();
    let origin = if set.fingerprint.is_none() { ",\"origin\":\"unknown\"" } else { "" };
    format!("{{\"enabled\":true,\"layer\":{}{origin},\"probes\":[{}]}}", set.layer, probes.join(","))
}

#[cfg(test)]
fn mind_reader_json(off: Option<&[Unavailable]>, id: &str) -> String {
    let disabled = options::selected_disabled_for(id);
    mind_reader_json_for(options::configured(), options::for_disabled(disabled), off, id, disabled)
}

fn mind_reader_json_for(
    configured: &options::Options,
    effective: &options::Options,
    off: Option<&[Unavailable]>,
    id: &str,
    disabled: u8,
) -> String {
    if !configured.asks_probes() && !configured.probes_off_for(id) {
        return "{\"enabled\":false}".to_string();
    }
    if disabled & 4 != 0 {
        if configured.probes_off_for(id) {
            return format!("{{\"enabled\":false,\"unavailable\":{}}}", crate::json::quote_json(PROBES_OFF_WHY));
        }
        if off_reason(off, options::PROBES_FLAG).is_some() {
            return feature_json(true, off, options::PROBES_FLAG);
        }
        return format!("{{\"enabled\":false,\"unavailable\":{}}}", crate::json::quote_json(PROBES_DISABLED_WHY));
    }
    if !configured.asks_probes() {
        return "{\"enabled\":false}".to_string();
    }
    if off_reason(off, options::PROBES_FLAG).is_some() {
        return feature_json(true, off, options::PROBES_FLAG);
    }
    let Some(set) = crate::nic::probes::of_options(effective, Some(id)) else {
        let why = if effective.probes_for(Some(id)).is_some_and(|p| options::probes_auto(&p)) {
            NOT_CALIBRATED
        } else {
            NO_PROBES
        };
        return format!("{{\"enabled\":false,\"unavailable\":{}}}", crate::json::quote_json(why));
    };
    format_mind_reader_enabled(&set)
}

/// Why `flag`, asked for, is off for a model whose load left `off` (`None`: the model has not been
/// loaded in this process, so its load has not decided yet).
fn off_reason<'a>(off: Option<&'a [Unavailable]>, flag: &str) -> Option<&'a str> {
    off?.iter().find(|u| u.flag == flag).map(|u| u.why.as_str())
}

/// One feature's member: `{"enabled": true}`, or `{"enabled": false}` with `"unavailable"`, the
/// reason, when it was asked for and this model was loaded without it.
fn feature_json(asked: bool, off: Option<&[Unavailable]>, flag: &str) -> String {
    match (asked, off_reason(off, flag)) {
        (true, Some(why)) => format!("{{\"enabled\":false,\"unavailable\":{}}}", crate::json::quote_json(why)),
        (on, _) => format!("{{\"enabled\":{on}}}"),
    }
}

/// The `insight` member of `/props` for a model whose load left `off` (led by a comma), or
/// nothing on a server without a feature. `decided`: false until the model has been loaded in
/// this process (its load decides whether a feature asked for runs on it).
#[cfg(test)]
pub fn props_member(off: Option<&[Unavailable]>, id: &str, family: ModelFamily) -> String {
    props_member_for(off, id, family, options::selected_disabled_for(id))
}

/// [`props_member`] evaluated against model `id`'s own `disabled` tap mask rather than whichever
/// model is resident on the card right now.
pub fn props_member_for(
    off: Option<&[Unavailable]>,
    id: &str,
    family: ModelFamily,
    disabled: u8,
) -> String {
    let configured = options::configured();
    let effective = options::for_disabled(disabled);
    let observe = family == ModelFamily::NemoChonk && configured.observatory;
    let start_off = configured
        .probes_by_model
        .iter()
        .any(|(m, p)| m == id && options::probes_off(p));
    if !offered() && !start_off && !observe {
        return String::new();
    }
    let observer = if observe {
        format!(
            ",\"observatory\":{}",
            feature_json(effective.observatory, off, options::OBSERVATORY_FLAG)
        )
    } else {
        String::new()
    };
    format!(
        ",\"insight\":{{\"request_field\":\"{REQUEST_FIELD}\",\"decided\":{},\"radar\":{},\"mind_reader\":{},\"steer\":{}{observer}}}",
        off.is_some(),
        feature_json(effective.radar, off, options::RADAR_FLAG),
        mind_reader_json_for(configured, effective, off, id, disabled),
        steer_json(off, id, family)
    )
}

/// Does the mind reader or steering run for model `id` (their panels need the reply's token
/// texts)?
pub fn wants_tokens_for(off: Option<&[Unavailable]>, id: &str, disabled: u8) -> bool {
    (options::for_disabled(disabled).probes_for(Some(id)).is_some()
        && off_reason(off, options::PROBES_FLAG).is_none())
        || steering_of(off, id).is_some()
}

/// Does the request ask for the readouts, and does the server offer one for this model (whose
/// load left `off`)?
#[cfg(test)]
pub fn asked(val: &JsonValue, off: Option<&[Unavailable]>, id: &str, family: ModelFamily) -> bool {
    asked_for(val, off, id, family, options::selected_disabled_for(id))
}

pub fn asked_for(
    val: &JsonValue,
    off: Option<&[Unavailable]>,
    id: &str,
    family: ModelFamily,
    disabled: u8,
) -> bool {
    let effective = options::for_disabled(disabled);
    let observer = family == ModelFamily::NemoChonk
        && effective.observatory
        && off_reason(off, options::OBSERVATORY_FLAG).is_none();
    let radar = effective.radar && off_reason(off, options::RADAR_FLAG).is_none();
    // (`wants_tokens_for`: the mind reader or steering runs for the model)
    (radar || observer || wants_tokens_for(off, id, disabled))
        && val.get(REQUEST_FIELD).and_then(JsonValue::as_bool) == Some(true)
}


fn median(sorted: &[f64]) -> f64 {
    let n = sorted.len();
    if n == 0 {
        0.0
    } else if n % 2 == 1 {
        sorted[n / 2]
    } else {
        (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0
    }
}

/// One byte of heat per chunk: 0 for a chunk at or below the middle of the step's scores (or
/// without a summary), rising to 255 at [`FULL_HEAT`] robust standard deviations above it.
pub fn radar_heat(scores: &[i32]) -> Vec<u8> {
    let mut vals: Vec<f64> = scores.iter().filter(|&&s| s != i32::MIN).map(|&s| f64::from(s)).collect();
    if vals.len() < 2 {
        return vec![0; scores.len()];
    }
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mid = median(&vals);
    let mut dev: Vec<f64> = vals.iter().map(|x| (x - mid).abs()).collect();
    dev.sort_by(|a, b| a.partial_cmp(b).unwrap());
    // the median absolute deviation as a standard deviation; a flat step lights nothing
    let spread = (median(&dev) * 1.4826).max((vals[vals.len() - 1] - vals[0]) / 1e6);
    scores
        .iter()
        .map(|&s| {
            if s == i32::MIN || spread <= 0.0 {
                0
            } else {
                (((f64::from(s) - mid) / spread / FULL_HEAT).clamp(0.0, 1.0) * 255.0).round() as u8
            }
        })
        .collect()
}

fn rows_json(rows: &[Vec<Option<f32>>]) -> String {
    let rows: Vec<String> = rows
        .iter()
        .map(|r| {
            format!(
                "[{}]",
                r.iter()
                    .map(|x| match x {
                        Some(v) => format!("{:.3}", if v.is_finite() { *v } else { 0.0 }),
                        None => "null".to_string(),
                    })
                    .collect::<Vec<_>>()
                    .join(",")
            )
        })
        .collect();
    format!("[{}]", rows.join(","))
}

/// One step's steering readings: per row (reply token `from` + row) and layer the hidden row's
/// `h . r` before the projection (`dot`) and length (`norm`), the rule's dose before the rows
/// (`alpha_in`) and after each (`alpha`), the rule's state and counts, and the dose the
/// projection ran with for these rows (`applied`; absent where no step applies one). A frame
/// with `"prompt": true` is the prompt boundary's: one row, the prompt's last token, or with
/// `"reading": {"i", "x"}` the token of the patch's prompt reading `i`, whose own value `x` gave
/// the verdict (its threshold and means are in `/props`); `dot` is the trigger layer's there too.
fn steer_frame_json(f: &SteerFrame) -> String {
    let fin = |x: f32| if x.is_finite() { x } else { 0.0 };
    let applied = f.applied.map_or(String::new(), |a| format!(",\"applied\":{:.4}", fin(a)));
    let prompt = if f.prompt { ",\"prompt\":true" } else { "" };
    let reading = f.reading.map_or(String::new(), |(i, x)| format!(",\"reading\":{{\"i\":{i},\"x\":{:.3}}}", fin(x)));
    format!(
        "{{\"step\":{},\"from\":{},\"dot\":{},\"norm\":{},\"alpha_in\":{:.4},\"alpha\":[{}],\"armed\":{},\"fired\":{},\"fired_all\":{},\"rows_all\":{},\"mode\":\"{}\",\"sat\":{},\"core_us\":{:.0}{applied}{prompt}{reading}}}",
        f.step,
        f.gen_from,
        rows_json(&f.dot),
        rows_json(&f.norm),
        fin(f.alpha_in),
        f.alpha.iter().map(|&a| format!("{:.4}", fin(a))).collect::<Vec<_>>().join(","),
        f.armed,
        f.fired,
        f.fired_all,
        f.rows_all,
        f.mode,
        f.saturated,
        fin(f.core_us)
    )
}

/// One step's probe values: `{"from": <reply token of the first row>, "v": [[value per probe] per row]}`.
fn probes_json(f: &ProbeFrame) -> String {
    let rows: Vec<String> = f
        .values
        .iter()
        .map(|r| format!("[{}]", r.iter().map(|x| format!("{:.3}", if x.is_finite() { *x } else { 0.0 })).collect::<Vec<_>>().join(",")))
        .collect();
    format!("{{\"step\":{},\"from\":{},\"v\":[{}],\"core_us\":{:.0}}}", f.step, f.gen_from, rows.join(","), f.core_us)
}

fn radar_json(f: &RadarFrame) -> String {
    let heat = radar_heat(&f.scores);
    let mut top: Vec<(usize, u8)> = heat.iter().copied().enumerate().filter(|&(_, h)| h > 0).collect();
    top.sort_by_key(|&(c, h)| (std::cmp::Reverse(h), c));
    let top: Vec<String> = top.iter().take(8).map(|(c, h)| format!("[{c},{h}]")).collect();
    format!(
        "{{\"step\":{},\"from\":{},\"to\":{},\"chunk_tokens\":{},\"n\":{},\"heat\":\"{}\",\"top\":[{}],\"core_us\":{:.0}}}",
        f.step,
        f.gen_from,
        f.gen_to,
        f.chunk_tokens,
        f.scores.len(),
        crate::base64::encode(&heat),
        top.join(","),
        f.core_us
    )
}

/// The `gaudium_insight` member of a chunk (led by a comma) for what arrived since the last
/// chunk, or nothing. Of several radar score sets only the newest goes out: each replaces the
/// one before on the minimap. `tokens`: the texts of the reply tokens generated since the last
/// chunk and the index of the first (the mind reader's panel shows its values token by token).
/// `none`: why some of the request's steps give no readout (sent once, with the first chunk
/// after it is known).
pub fn chunk_member(items: &[Item], tokens: Option<(u64, &[String])>, job: u64, none: Option<&str>) -> String {
    let radar = items.iter().rev().find_map(|i| match i {
        Item::Radar(f) => Some(f),
        Item::Probes(_) | Item::Steer(_) => None,
    });
    // every probe frame goes out: each is the readout of other tokens
    let probes: Vec<String> = items
        .iter()
        .filter_map(|i| match i {
            Item::Probes(f) => Some(probes_json(f)),
            Item::Radar(_) | Item::Steer(_) => None,
        })
        .collect();
    // and every steering frame
    let steer: Vec<String> = items
        .iter()
        .filter_map(|i| match i {
            Item::Steer(f) => Some(steer_frame_json(f)),
            Item::Radar(_) | Item::Probes(_) => None,
        })
        .collect();
    // the request the readouts are of: a passage is asked for by this number
    let mut parts = vec![format!("\"job\":{job}")];
    if let Some(f) = radar {
        parts.push(format!("\"radar\":{}", radar_json(f)));
    }
    if !probes.is_empty() {
        parts.push(format!("\"probes\":[{}]", probes.join(",")));
    }
    if !steer.is_empty() {
        parts.push(format!("\"steer\":[{}]", steer.join(",")));
    }
    if let Some(why) = none {
        parts.push(format!("\"unavailable\":{}", crate::json::quote_json(why)));
    }
    if let Some((from, t)) = tokens.filter(|(_, t)| !t.is_empty()) {
        let texts: Vec<String> = t.iter().map(|x| crate::json::quote_json(x)).collect();
        parts.push(format!("\"tokens\":{{\"from\":{from},\"t\":[{}]}}", texts.join(",")));
    }
    if parts.len() == 1 {
        String::new()
    } else {
        format!(",\"{REQUEST_FIELD}\":{{{}}}", parts.join(","))
    }
}

/// The context of a request that asked for readouts: what a click on its minimap shows.
#[derive(Debug, Clone, Default)]
pub struct Context {
    pub job: u64,
    pub model: usize,
    pub ids: Vec<i32>,
}

/// Contexts kept for passages: the requests that may still be on a screen (several run at once
/// in lanes, and a reply's minimap stays clickable after it ends).
const HELD: usize = 8;

/// The contexts of the last requests that asked for readouts, each under its own job: a passage
/// is answered from the context of the request whose readouts were clicked, never another's.
#[derive(Debug, Default)]
pub struct Contexts {
    held: std::collections::VecDeque<Context>,
}

impl Contexts {
    /// A request that asked for readouts begins: its context is kept (the oldest kept one goes
    /// when more than [`HELD`] are).
    pub fn begin(&mut self, ctx: Context) {
        self.held.retain(|c| c.job != ctx.job);
        self.held.push_back(ctx);
        while self.held.len() > HELD {
            self.held.pop_front();
        }
    }

    /// The reply's tokens join the context of request `job` (if it is still kept).
    pub fn extend(&mut self, job: u64, tokens: &[i32]) {
        if let Some(c) = self.held.iter_mut().find(|c| c.job == job) {
            c.ids.extend_from_slice(tokens);
        }
    }

    /// The context of request `job`, or of the newest request when no job is named.
    pub fn get(&self, job: Option<u64>) -> Option<&Context> {
        match job {
            Some(j) => self.held.iter().find(|c| c.job == j),
            None => self.held.back(),
        }
    }
}

/// The positions `[from, to)` of `ctx` a passage request may show: inside the context, at most
/// `limit` of them.
pub fn passage_range(ctx: &Context, from: u64, to: u64, limit: u64) -> Option<(usize, usize)> {
    let n = ctx.ids.len() as u64;
    (from < to && from < n).then(|| (from as usize, to.min(n).min(from + limit) as usize))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_request_keeps_its_own_context() {
        let mut c = Contexts::default();
        assert!(c.get(None).is_none());
        c.begin(Context { job: 1, model: 0, ids: vec![1, 2] });
        c.begin(Context { job: 2, model: 1, ids: vec![7] });
        c.extend(1, &[3]);
        c.extend(2, &[8, 9]);
        assert_eq!(c.get(Some(1)).unwrap().ids, vec![1, 2, 3]);
        assert_eq!((c.get(Some(2)).unwrap().model, c.get(Some(2)).unwrap().ids.clone()), (1, vec![7, 8, 9]));
        assert_eq!(c.get(None).unwrap().job, 2);
        assert!(c.get(Some(3)).is_none());
        // only the newest are kept
        for j in 3..3 + HELD as u64 {
            c.begin(Context { job: j, model: 0, ids: vec![] });
        }
        assert!(c.get(Some(1)).is_none() && c.get(Some(2)).is_none());
        assert!(c.get(Some(3)).is_some());
        c.extend(1, &[5]);
    }

    fn steering() -> Steering {
        let file = crate::steer::tests::file(24, &[14, 30], ",\"trigger_layer\":30,\"target_label\":\"refusal\",\"rule\":{\"alpha\":0.9,\"hold\":3}");
        Steering::new(crate::steer::SteerPatch::parse(&file).unwrap())
    }

    #[test]
    fn props_show_a_patch_with_its_calibration_rule_and_live_control() {
        let st = steering();
        let v = crate::json::parse_json(&steering_json(&st, ModelFamily::Gemma4)).unwrap();
        let f = |k: &str| v.get(k).and_then(JsonValue::as_f64);
        assert_eq!(v.get("enabled").and_then(JsonValue::as_bool), Some(true));
        assert_eq!(v.get("request_field").and_then(JsonValue::as_str), Some(STEER_FIELD));
        assert_eq!(v.get("name").and_then(JsonValue::as_str), Some("dimmer"));
        assert_eq!(v.get("target_label").and_then(JsonValue::as_str), Some("refusal"));
        assert_eq!((f("hidden"), f("trigger_layer"), f("core")), (Some(24.0), Some(30.0), Some(48.0)));
        let layers = v.get("layers").and_then(JsonValue::as_array).unwrap();
        assert_eq!(layers.len(), 2);
        let l = &layers[1];
        let lf = |k: &str| l.get(k).and_then(JsonValue::as_f64).unwrap();
        assert_eq!((lf("layer"), lf("threshold"), lf("mean_base"), lf("std_base"), lf("mean_target")), (30.0, 6.0, 2.0, 1.5, 10.0));
        assert!(lf("quant_cos") > 0.99);
        let r = v.get("rule").unwrap();
        assert_eq!(r.get("alpha").and_then(JsonValue::as_f64), Some(0.9));
        assert_eq!(r.get("hold").and_then(JsonValue::as_f64), Some(3.0));
        let range = v.get("alpha_range").and_then(JsonValue::as_array).unwrap();
        assert_eq!((range[0].as_f64(), range[1].as_f64()), (Some(-0.5), Some(1.5)));
        // off until it is turned on; the change shows at once
        let c = v.get("control").unwrap();
        assert_eq!((c.get("enabled").and_then(JsonValue::as_bool), c.get("mode").and_then(JsonValue::as_str)), (Some(false), Some("auto")));
        st.set(&Ask { enabled: Some(true), mode: Some(crate::steer::Mode::Manual), alpha: Some(0.25) }).unwrap();
        let v = crate::json::parse_json(&steering_json(&st, ModelFamily::Gemma4)).unwrap();
        let c = v.get("control").unwrap();
        assert_eq!(
            (c.get("enabled").and_then(JsonValue::as_bool), c.get("mode").and_then(JsonValue::as_str), c.get("alpha").and_then(JsonValue::as_f64)),
            (Some(true), Some("manual"), Some(0.25))
        );
        // every family says truthfully whether its step applies the dose, and why not
        for fam in [
            ModelFamily::Gemma4,
            ModelFamily::Gemma4Assistant,
            ModelFamily::Qwen3,
            ModelFamily::Qwen35Dense,
            ModelFamily::Qwen35Moe,
            ModelFamily::Qwen3Moe,
            ModelFamily::Qwen4Moe,
            ModelFamily::Inkling2,
            ModelFamily::MuseGlimmer,
        ] {
            let v = crate::json::parse_json(&steering_json(&st, fam)).unwrap();
            let a = v.get("apply").unwrap();
            let wired = a.get("wired").and_then(JsonValue::as_bool).unwrap();
            assert_eq!(wired, crate::steer::apply_status_for(fam).wired, "{fam:?}");
            assert!(wired || !a.get("why").and_then(JsonValue::as_str).unwrap().is_empty(), "{fam:?}");
            let ask_req = crate::json::parse_json("{\"gaudium_steer\":{\"enabled\":true,\"mode\":\"manual\",\"alpha\":0.5}}").unwrap();
            let ask_res = steer_ask_with(&ask_req, Some(&st), None, fam);
            assert_eq!(ask_res.is_ok(), wired, "gaudium_steer on {fam:?}: {ask_res:?}");
            // Turning steering off for one request is accepted on every engine (including ones that apply no dose).
            let off_req = crate::json::parse_json("{\"gaudium_steer\":{\"enabled\":false}}").unwrap();
            let off_res = steer_ask_with(&off_req, Some(&st), None, fam).unwrap().unwrap();
            assert_eq!(off_res.enabled, Some(false), "enabled=false on {fam:?}");
            // Plain requests without gaudium_steer are always allowed even where no dose is applied.
            let plain_req = crate::json::parse_json("{\"messages\":[]}").unwrap();
            assert_eq!(steer_ask_with(&plain_req, Some(&st), None, fam), Ok(None));
        }
        // a rule held for the rest of the request has no count
        let st = Steering::new(crate::steer::SteerPatch::parse(&crate::steer::tests::file(24, &[3], "")).unwrap());
        let v = crate::json::parse_json(&steering_json(&st, ModelFamily::Gemma4)).unwrap();
        assert!(matches!(v.get("rule").unwrap().get("hold"), Some(JsonValue::Null)));
    }

    #[test]
    fn a_server_without_steering_refuses_the_request_field_and_the_route() {
        // (the options are the process's: none here)
        let j = |s: &str| crate::json::parse_json(s).unwrap();
        assert_eq!(steer_ask(&j("{\"messages\":[]}"), None, "m", ModelFamily::Gemma4), Ok(None));
        let e = steer_ask(&j("{\"gaudium_steer\":{\"enabled\":true}}"), None, "m", ModelFamily::Gemma4).unwrap_err();
        assert!(e.contains(STEER_FIELD) && e.contains(options::STEER_FLAG), "{e}");
        let e = steer_set(&j("{\"enabled\":true}"), None, "m", ModelFamily::Gemma4).unwrap_err();
        assert!(e.contains(options::STEER_FLAG), "{e}");
        assert!(steering_of(None, "m").is_none());
        assert_eq!(steer_json(None, "m", ModelFamily::Gemma4), "{\"enabled\":false}");
    }

    #[test]
    fn steering_frames_go_out_whole_beside_the_other_readouts() {
        use crate::nic::insight::SteerFrame;
        let sf = |step: u64, from: u64| {
            Item::Steer(SteerFrame {
                step,
                base: 0,
                gen_from: from,
                dot: vec![vec![Some(1.5), Some(-0.25)], vec![Some(f32::NAN), Some(12.0)]],
                norm: vec![vec![Some(40.0), Some(41.0)], vec![Some(42.0), Some(43.5)]],
                alpha_in: 0.0,
                alpha: vec![0.5, 1.0],
                armed: true,
                fired: 1,
                fired_all: 3,
                rows_all: 14,
                mode: "auto",
                saturated: 2,
                core_us: 38.4,
                applied: None,
                prompt: false,
                reading: None,
            })
        };
        let rf = Item::Radar(RadarFrame { step: 1, gen_from: 2, gen_to: 4, chunk_tokens: 32, scores: vec![1, 5, 2, 1], exp: 0, core_us: 300.0 });
        let m = chunk_member(&[sf(0, 0), rf, sf(1, 2)], None, 9, None);
        let v = crate::json::parse_json(&format!("{{\"x\":1{m}}}")).unwrap();
        let i = v.get(REQUEST_FIELD).unwrap();
        assert!(i.get("radar").is_some() && i.get("probes").is_none());
        let frames = i.get("steer").and_then(JsonValue::as_array).unwrap();
        assert_eq!(frames.len(), 2);
        let f = &frames[1];
        assert_eq!((f.get("step").and_then(JsonValue::as_i64), f.get("from").and_then(JsonValue::as_i64)), (Some(1), Some(2)));
        let dot = f.get("dot").and_then(JsonValue::as_array).unwrap();
        assert_eq!(dot[0].as_array().unwrap()[0].as_f64(), Some(1.5));
        // a value JSON cannot carry goes out as 0
        assert_eq!(dot[1].as_array().unwrap()[0].as_f64(), Some(0.0));
        assert_eq!(f.get("norm").and_then(JsonValue::as_array).unwrap()[1].as_array().unwrap()[1].as_f64(), Some(43.5));
        let alpha: Vec<f64> = f.get("alpha").and_then(JsonValue::as_array).unwrap().iter().filter_map(JsonValue::as_f64).collect();
        assert_eq!(alpha, vec![0.5, 1.0]);
        assert_eq!(f.get("armed").and_then(JsonValue::as_bool), Some(true));
        assert_eq!(
            (f.get("fired").and_then(JsonValue::as_i64), f.get("fired_all").and_then(JsonValue::as_i64), f.get("rows_all").and_then(JsonValue::as_i64)),
            (Some(1), Some(3), Some(14))
        );
        assert_eq!((f.get("mode").and_then(JsonValue::as_str), f.get("sat").and_then(JsonValue::as_i64), f.get("core_us").and_then(JsonValue::as_i64)), (Some("auto"), Some(2), Some(38)));
        // a model whose steps apply no dose says nothing of one, and a step frame is no prompt frame
        assert!(f.get("applied").is_none() && f.get("prompt").is_none());
    }

    #[test]
    fn a_frame_says_the_dose_its_projection_ran_with_and_whether_it_is_the_prompts() {
        use crate::nic::insight::SteerFrame;
        let frame = |applied: Option<f32>, prompt: bool| {
            Item::Steer(SteerFrame {
                step: 0,
                base: 0,
                gen_from: 0,
                dot: vec![vec![None, Some(72.1), Some(0.0)]],
                norm: vec![vec![None, Some(140.0), Some(10.0)]],
                alpha_in: 0.0,
                alpha: vec![1.0],
                armed: true,
                fired: 1,
                fired_all: 1,
                rows_all: 1,
                mode: "auto",
                saturated: 0,
                core_us: 204.0,
                applied,
                prompt,
                reading: prompt.then_some((1, 52.5)),
            })
        };
        let m = chunk_member(&[frame(Some(1.0), true), frame(Some(0.0), false), frame(Some(f32::NAN), false)], None, 9, None);
        let v = crate::json::parse_json(&format!("{{\"x\":1{m}}}")).unwrap();
        let frames = v.get(REQUEST_FIELD).and_then(|i| i.get("steer")).and_then(JsonValue::as_array).unwrap();
        assert_eq!(frames.len(), 3);
        // the prompt boundary's frame: the dose the reply begins with
        assert_eq!((frames[0].get("applied").and_then(JsonValue::as_f64), frames[0].get("prompt").and_then(JsonValue::as_bool)), (Some(1.0), Some(true)));
        // a dose of 0 that ran is said (it is not "no dose applied"), and a step frame carries no "prompt"
        assert_eq!(frames[1].get("applied").and_then(JsonValue::as_f64), Some(0.0));
        assert!(frames[1].get("prompt").is_none());
        // an unread layer serializes as JSON null, distinct from a real 0.0 measurement
        let dot0 = frames[0].get("dot").and_then(JsonValue::as_array).unwrap()[0].as_array().unwrap();
        assert_eq!((matches!(dot0[0], JsonValue::Null), dot0[1].as_f64(), dot0[2].as_f64()), (true, Some(72.1), Some(0.0)));
        let norm0 = frames[0].get("norm").and_then(JsonValue::as_array).unwrap()[0].as_array().unwrap();
        assert_eq!((matches!(norm0[0], JsonValue::Null), norm0[1].as_f64(), norm0[2].as_f64()), (true, Some(140.0), Some(10.0)));
        // which of the patch's prompt readings the prompt's row was read with
        let r = frames[0].get("reading").unwrap();
        assert_eq!((r.get("i").and_then(JsonValue::as_f64), r.get("x").and_then(JsonValue::as_f64)), (Some(1.0), Some(52.5)));
        assert!(frames[1].get("reading").is_none());
        // a value JSON cannot carry goes out as 0
        assert_eq!(frames[2].get("applied").and_then(JsonValue::as_f64), Some(0.0));
    }

    #[test]
    fn a_model_without_probes_of_its_own_says_so() {
        // (the options are the process's: none here, so the mind reader is not asked for)
        assert_eq!(mind_reader_json(None, "m"), "{\"enabled\":false}");
        let raw = crate::nic::probes::tests::file(24, 1);
        let unfp = crate::nic::probes::ProbeSet::parse(&raw).unwrap();
        assert!(unfp.fingerprint.is_none());
        let json_unfp = format_mind_reader_enabled(&unfp);
        assert!(json_unfp.contains("\"origin\":\"unknown\""), "{json_unfp}");
        let with_fp = crate::nic::probes::ProbeSet::parse(
            &raw.replacen('{', "{\"calibration\":{\"fingerprint\":\"abc123\"},", 1),
        )
        .unwrap();
        assert_eq!(with_fp.fingerprint.as_deref(), Some("abc123"));
        let json_fp = format_mind_reader_enabled(&with_fp);
        assert!(!json_fp.contains("\"origin\""), "{json_fp}");

        // per-model mind reader states report each model's own switch (start option or model page)
        let cfg = options::Options {
            probes_file: Some(options::PROBES_AUTO.into()),
            probes_by_model: vec![("b".into(), options::PROBES_OFF.into())],
            ..options::Options::default()
        };
        let eff_on = options::Options {
            probes_file: Some(options::PROBES_AUTO.into()),
            probes_by_model: vec![("b".into(), options::PROBES_ON.into())],
            ..options::Options::default()
        };
        let eff_off = options::Options::default();
        assert_eq!(
            mind_reader_json_for(&cfg, &eff_off, None, "b", 4),
            format!("{{\"enabled\":false,\"unavailable\":{}}}", crate::json::quote_json(PROBES_OFF_WHY))
        );
        assert_eq!(
            mind_reader_json_for(&cfg, &eff_off, None, "a", 4),
            format!("{{\"enabled\":false,\"unavailable\":{}}}", crate::json::quote_json(PROBES_DISABLED_WHY))
        );
        assert_eq!(
            mind_reader_json_for(&cfg, &eff_on, None, "b", 0),
            format!("{{\"enabled\":false,\"unavailable\":{}}}", crate::json::quote_json(NOT_CALIBRATED))
        );
    }

    #[test]
    fn a_feature_left_off_for_a_model_says_why() {
        let off = [Unavailable { flag: options::RADAR_FLAG, why: "not supported by the \"G\" engine".to_string() }];
        assert_eq!(
            feature_json(true, Some(&off), options::RADAR_FLAG),
            "{\"enabled\":false,\"unavailable\":\"not supported by the \\\"G\\\" engine\"}"
        );
        // not decided yet, or decided on: as asked
        assert_eq!(feature_json(true, None, options::RADAR_FLAG), "{\"enabled\":true}");
        assert_eq!(feature_json(true, Some(&[]), options::RADAR_FLAG), "{\"enabled\":true}");
        // not asked for: off, with no reason
        assert_eq!(feature_json(false, Some(&off), options::RADAR_FLAG), "{\"enabled\":false}");
        assert_eq!(off_reason(Some(&off), "--mind-reader"), None);
    }

    #[test]
    fn heat_marks_what_stands_out() {
        // a flat field with one chunk far above it and one below
        let mut s = vec![1000i32; 64];
        for (i, x) in s.iter_mut().enumerate() {
            *x += (i as i32 % 7) - 3;
        }
        s[10] = 5000;
        s[20] = -3000;
        s[30] = i32::MIN;
        let h = radar_heat(&s);
        assert_eq!(h.len(), 64);
        assert_eq!(h[10], 255);
        assert_eq!((h[20], h[30]), (0, 0));
        assert!(h.iter().enumerate().all(|(i, &x)| i == 10 || x < 64), "{h:?}");
    }

    #[test]
    fn a_flat_step_or_a_single_chunk_lights_nothing() {
        assert_eq!(radar_heat(&[7; 16]), vec![0; 16]);
        assert_eq!(radar_heat(&[42]), vec![0]);
        assert_eq!(radar_heat(&[]), Vec::<u8>::new());
        assert_eq!(radar_heat(&[i32::MIN, i32::MIN, 5]), vec![0, 0, 0]);
    }

    #[test]
    fn heat_is_the_same_whatever_the_scale() {
        let a: Vec<i32> = (0..40).map(|i| (i * i) % 97 + if i == 5 { 4000 } else { 0 }).collect();
        let b: Vec<i32> = a.iter().map(|x| x * 16).collect();
        assert_eq!(radar_heat(&a), radar_heat(&b));
    }

    #[test]
    fn the_member_carries_the_newest_score_set() {
        let frame = |step: u64, hot: usize| {
            let mut scores = vec![10i32, 12, 9, 11, 10, 13, 8, 10];
            scores[hot] = 900;
            Item::Radar(RadarFrame { step, gen_from: step * 4, gen_to: step * 4 + 4, chunk_tokens: 32, scores, exp: -3, core_us: 271.6 })
        };
        assert_eq!(chunk_member(&[], None, 7, None), "");
        let m = chunk_member(&[frame(0, 1), frame(1, 6)], None, 7, None);
        let v = crate::json::parse_json(&format!("{{{}}}", &m[1..])).unwrap();
        assert_eq!(v.get(REQUEST_FIELD).unwrap().get("job").and_then(JsonValue::as_i64), Some(7));
        let r = v.get(REQUEST_FIELD).unwrap().get("radar").unwrap();
        assert_eq!(r.get("step").and_then(JsonValue::as_i64), Some(1));
        assert_eq!((r.get("from").and_then(JsonValue::as_i64), r.get("to").and_then(JsonValue::as_i64)), (Some(4), Some(8)));
        assert_eq!(r.get("n").and_then(JsonValue::as_i64), Some(8));
        assert_eq!(r.get("chunk_tokens").and_then(JsonValue::as_i64), Some(32));
        // eight heat bytes; chunk 6 is the hottest
        let heat = crate::vision::media::base64_decode(r.get("heat").and_then(JsonValue::as_str).unwrap()).unwrap();
        assert_eq!(heat.len(), 8);
        assert_eq!(heat[6], 255);
        let top = r.get("top").and_then(JsonValue::as_array).unwrap();
        assert_eq!(top[0].as_array().unwrap()[0].as_i64(), Some(6));
    }

    #[test]
    fn every_probe_frame_goes_out_beside_the_newest_scores() {
        let pf = |step: u64, from: u64| Item::Probes(ProbeFrame { step, base: 0, gen_from: from, values: vec![vec![0.5, -1.25], vec![f32::NAN, 2.0]], core_us: 160.0 });
        let rf = Item::Radar(RadarFrame { step: 1, gen_from: 2, gen_to: 4, chunk_tokens: 32, scores: vec![1, 5, 2, 1], exp: 0, core_us: 300.0 });
        let m = chunk_member(&[pf(0, 0), rf, pf(1, 2)], None, 1, None);
        let v = crate::json::parse_json(&format!("{{{}}}", &m[1..])).unwrap();
        let i = v.get(REQUEST_FIELD).unwrap();
        assert!(i.get("radar").is_some());
        let p = i.get("probes").and_then(JsonValue::as_array).unwrap();
        assert_eq!(p.len(), 2);
        assert_eq!(p[1].get("from").and_then(JsonValue::as_i64), Some(2));
        let rows = p[0].get("v").and_then(JsonValue::as_array).unwrap();
        assert_eq!(rows[0].as_array().unwrap()[1].as_f64(), Some(-1.25));
        // a value that is not a number goes out as 0, never as invalid JSON
        assert_eq!(rows[1].as_array().unwrap()[0].as_f64(), Some(0.0));
        // probes alone
        let m = chunk_member(&[pf(3, 9)], None, 1, None);
        assert!(m.contains("\"probes\"") && !m.contains("\"radar\""));
        // token texts ride along, quoted as JSON
        let toks = vec!["He".to_string(), "\"llo\n".to_string()];
        let m = chunk_member(&[], Some((7, &toks)), 1, None);
        let v = crate::json::parse_json(&format!("{{{}}}", &m[1..])).unwrap();
        let t = v.get(REQUEST_FIELD).unwrap().get("tokens").unwrap();
        assert_eq!(t.get("from").and_then(JsonValue::as_i64), Some(7));
        assert_eq!(t.get("t").and_then(JsonValue::as_array).unwrap()[1].as_str(), Some("\"llo\n"));
        assert_eq!(chunk_member(&[], Some((7, &[])), 1, None), "");
        // a request some of whose steps give no readout is told why
        let m = chunk_member(&[], None, 4, Some("why"));
        assert_eq!(m, ",\"gaudium_insight\":{\"job\":4,\"unavailable\":\"why\"}");
    }

    #[test]
    fn passages_stay_inside_the_context() {
        let ctx = Context { job: 1, model: 0, ids: (0..100).collect() };
        assert_eq!(passage_range(&ctx, 32, 64, 4096), Some((32, 64)));
        assert_eq!(passage_range(&ctx, 96, 128, 4096), Some((96, 100)));
        assert_eq!(passage_range(&ctx, 100, 132, 4096), None);
        assert_eq!(passage_range(&ctx, 10, 10, 4096), None);
        assert_eq!(passage_range(&ctx, 0, 100, 16), Some((0, 16)));
    }

    #[test]
    fn partial_steer_ask_pins_all_three_resolved_fields() {
        let dir = vec![1.0f32; 128];
        let (weights, w_unit, quant_cos) = crate::steer::quantise(&dir);
        let d = crate::steer::Direction {
            direction: dir,
            weights,
            w_unit,
            quant_cos,
            threshold: 0.5,
            mean_base: 0.0,
            std_base: 1.0,
            mean_target: 1.0,
        };
        let patch = crate::steer::SteerPatch {
            name: "pin-test".into(),
            title: "Pin".into(),
            what: "test".into(),
            base_label: "b".into(),
            target_label: "t".into(),
            model: "m".into(),
            hidden: 128,
            x_base: 127,
            layers: vec![crate::steer::Layer { layer: 1, dir: d }],
            trigger: 0,
            prompt: vec![],
            rule: crate::steer::RuleSpec { alpha: 1.25, release: 0.2, ramp: 0.0, hold: None },
            alpha_min: -4.0,
            alpha_max: 4.0,
        };
        let st = crate::steer::Steering::new(patch);
        st.set(&Ask { enabled: Some(true), mode: Some(crate::steer::Mode::Manual), alpha: Some(1.0) }).unwrap();
        let partial = Ask { enabled: Some(true), mode: Some(crate::steer::Mode::Manual), alpha: None };
        let ctl = st.control().with(&partial, &st.patch).unwrap();
        let resolved = Ask { enabled: Some(ctl.enabled), mode: Some(ctl.mode), alpha: Some(ctl.alpha) };
        st.set(&Ask { enabled: None, mode: None, alpha: Some(2.0) }).unwrap();
        let after = st.control().with(&resolved, &st.patch).unwrap();
        assert_eq!(after.alpha, 1.0);
        assert!(after.enabled && after.mode == crate::steer::Mode::Manual);
    }
}
