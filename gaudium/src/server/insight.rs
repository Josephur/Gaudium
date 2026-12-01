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
use crate::nic::insight::{Item, RadarFrame};
use crate::nic::options::{self, Unavailable};

/// The request field that asks for the readouts.
pub const REQUEST_FIELD: &str = "gaudium_insight";

/// Robust standard deviations above the middle that give full heat.
const FULL_HEAT: f64 = 8.0;

/// Does this server offer readouts at all (for some model)?
pub fn offered() -> bool {
    options::get().radar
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
pub fn props_member(off: Option<&[Unavailable]>) -> String {
    if !offered() {
        return String::new();
    }
    format!(
        ",\"insight\":{{\"request_field\":\"{REQUEST_FIELD}\",\"decided\":{},\"radar\":{}}}",
        off.is_some(),
        feature_json(options::get().radar, off, options::RADAR_FLAG)
    )
}

/// Does the request ask for the readouts, and does the server offer one for this model (whose
/// load left `off`)?
pub fn asked(val: &JsonValue, off: Option<&[Unavailable]>) -> bool {
    let on = options::get().radar && off_reason(off, options::RADAR_FLAG).is_none();
    on && val.get(REQUEST_FIELD).and_then(JsonValue::as_bool) == Some(true)
}

const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

fn base64(data: &[u8]) -> String {
    let mut s = String::with_capacity(data.len().div_ceil(3) * 4);
    for c in data.chunks(3) {
        let v = (u32::from(c[0]) << 16) | (u32::from(*c.get(1).unwrap_or(&0)) << 8) | u32::from(*c.get(2).unwrap_or(&0));
        s.push(B64[(v >> 18) as usize] as char);
        s.push(B64[((v >> 12) & 63) as usize] as char);
        s.push(if c.len() > 1 { B64[((v >> 6) & 63) as usize] as char } else { '=' });
        s.push(if c.len() > 2 { B64[(v & 63) as usize] as char } else { '=' });
    }
    s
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
        base64(&heat),
        top.join(","),
        f.core_us
    )
}

/// The `gaudium_insight` member of a chunk (led by a comma) for what arrived since the last
/// chunk, or nothing. Of several radar score sets only the newest goes out: each replaces the
/// one before on the minimap. `job`: the request the readouts are of (a passage is asked for by
/// this number).
pub fn chunk_member(items: &[Item], job: u64) -> String {
    let radar = items.iter().rev().map(|i| match i {
        Item::Radar(f) => f,
    }).next();
    match radar {
        Some(f) => format!(",\"{REQUEST_FIELD}\":{{\"job\":{job},\"radar\":{}}}", radar_json(f)),
        None => String::new(),
    }
}

/// The context of the last request that asked for readouts: what a click on the minimap shows.
#[derive(Debug, Clone, Default)]
pub struct Context {
    pub job: u64,
    pub model: usize,
    pub ids: Vec<i32>,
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
        assert_eq!(chunk_member(&[], 7), "");
        let m = chunk_member(&[frame(0, 1), frame(1, 6)], 7);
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
    fn passages_stay_inside_the_context() {
        let ctx = Context { job: 1, model: 0, ids: (0..100).collect() };
        assert_eq!(passage_range(&ctx, 32, 64, 4096), Some((32, 64)));
        assert_eq!(passage_range(&ctx, 96, 128, 4096), Some((96, 100)));
        assert_eq!(passage_range(&ctx, 100, 132, 4096), None);
        assert_eq!(passage_range(&ctx, 10, 10, 4096), None);
        assert_eq!(passage_range(&ctx, 0, 100, 16), Some((0, 16)));
    }

    #[test]
    fn base64_pads() {
        assert_eq!(base64(b""), "");
        assert_eq!(base64(b"f"), "Zg==");
        assert_eq!(base64(b"fo"), "Zm8=");
        assert_eq!(base64(b"foo"), "Zm9v");
    }
}
