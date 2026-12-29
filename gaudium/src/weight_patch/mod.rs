//! Declarative checkpoint edits. Only startup can read files. Model code resolves each
//! selector to a concrete checkpoint tensor and supplies its natural (unpacked) BF16 bytes.

use crate::fp8::{bf16_to_f32, f32_to_bf16_rne};
use crate::json::{parse_json, JsonValue as J};
use crate::model_spec::{ModelFamily, ModelSpec};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::{Arc, OnceLock};

pub const FLAG: &str = "--weight-patch";
pub const LIVE: &str = "--allow-runtime-patch";
const MAX_FILE: u64 = 64 << 20;

pub mod view;

#[derive(Default)]
pub struct Options {
    /// What the command line names and [`Options::install`] reads: the flag, the model id and the file.
    named: Vec<(&'static str, Option<String>, String)>,
    live: BTreeMap<Option<String>, Vec<Arc<Patch>>>,
    files: BTreeMap<Option<String>, Arc<Patch>>,
}

static OPTIONS: OnceLock<Options> = OnceLock::new();

pub fn options() -> &'static Options {
    #[cfg(not(test))]
    let first = Options::default;
    #[cfg(test)]
    let first = tests::served;
    OPTIONS.get_or_init(first)
}

impl Options {
    /// Takes one option from the front of `args`. Its file is read by [`Options::install`],
    /// so a command line that asks for help reads none.
    pub fn take_one(&mut self, args: &mut Vec<String>) -> Result<bool, String> {
        let Some(flag @ (FLAG | LIVE)) = args.get(1).map(String::as_str) else {
            return Ok(false);
        };
        let arg = args
            .get(2)
            .filter(|s| !s.starts_with("--") && !s.is_empty())
            .ok_or_else(|| format!("{flag} needs [model id=]<file>"))?;
        let (id, file) = match arg.split_once('=') {
            Some(("", _)) | Some((_, "")) => return Err(format!("{flag}: empty model id or file")),
            Some((id, f)) => (Some(id.to_owned()), f),
            None => (None, arg.as_str()),
        };
        self.named.push((if flag == LIVE { LIVE } else { FLAG }, id, file.to_owned()));
        args.drain(1..=2);
        Ok(true)
    }

    /// Reads the named files in the order of the command line.
    fn read(&mut self) -> Result<(), String> {
        for (flag, id, file) in std::mem::take(&mut self.named) {
            let patch = Patch::read(Path::new(&file)).map_err(|e| format!("{flag} {file}: {e}"))?;
            if flag == LIVE {
                let list = self.live.entry(id).or_default();
                if list.iter().any(|p| p.name == patch.name) {
                    return Err(format!("{LIVE}: duplicate patch name '{}'", patch.name));
                }
                list.push(Arc::new(patch));
            } else if self.files.insert(id, Arc::new(patch)).is_some() {
                return Err(format!(
                    "{flag}: give at most one file per model and one default"
                ));
            }
        }
        Ok(())
    }

    pub fn install(mut self, mode: Option<&str>) -> Result<(), String> {
        self.read()?;
        if self.files.is_empty() && self.live.is_empty() {
            return Ok(());
        }
        if !self.live.is_empty() && mode != Some("--serve") {
            return Err(format!("{LIVE} requires --serve"));
        }
        match mode {
            Some("--serve") => (),
            Some("--generate") if self.files.keys().all(Option::is_none) => (),
            _ => {
                return Err(format!(
                    "{FLAG} needs --generate or --serve (model ids require --serve)"
                ))
            }
        }
        OPTIONS
            .set(self)
            .map_err(|_| format!("{FLAG}: already configured"))
    }

    pub fn for_model(&self, id: Option<&str>) -> Option<Arc<Patch>> {
        id.and_then(|s| self.files.get(&Some(s.to_owned())))
            .or_else(|| self.files.get(&None))
            .cloned()
    }

    pub fn live_for(&self, id: &str) -> Vec<Arc<Patch>> {
        self.live
            .get(&Some(id.to_owned()))
            .or_else(|| self.live.get(&None))
            .cloned()
            .unwrap_or_default()
    }

    /// Only the five Direct owners that load a patched view can edit checkpoint tensors.
    pub fn validate_aliases(
        &self,
        cfg: &crate::server::ServerConfig,
        owners: [&[String]; crate::engine::direct_target::FAMILIES.len()],
    ) -> Result<(), String> {
        self.validate_restored_aliases(cfg, owners, |_| false)
    }

    pub(crate) fn validate_restored_aliases(
        &self,
        cfg: &crate::server::ServerConfig,
        [q3, q4, mg, g4, ik2, _nc]: [&[String]; crate::engine::direct_target::FAMILIES.len()],
        skipped: impl Fn(&str) -> bool,
    ) -> Result<(), String> {
        let direct = [q3, q4, mg, g4, ik2].concat();
        self.validate_restored(&cfg.models, &direct, cfg.mock_engine.is_some(), false, skipped)
    }

    pub fn validate_server(
        &self,
        models: &[crate::server::ModelSpecEntry],
        direct: &[String],
        mock: bool,
        build_only: bool,
    ) -> Result<(), String> {
        self.validate_restored(models, direct, mock, build_only, |_| false)
    }

    fn validate_restored(
        &self,
        models: &[crate::server::ModelSpecEntry],
        direct: &[String],
        mock: bool,
        build_only: bool,
        skipped: impl Fn(&str) -> bool,
    ) -> Result<(), String> {
        if self.files.is_empty() && self.live.is_empty() {
            return Ok(());
        }
        if mock || build_only {
            return Err("weight patches require a real weight load".into());
        }
        let initial = self.files.iter().filter_map(|(id, patch)| {
            Some((id.as_deref()?, FLAG, patch))
        });
        let live = self.live.iter().filter_map(|(id, patches)| {
            Some((id.as_deref()?, patches))
        }).flat_map(|(id, patches)| patches.iter().map(move |patch| (id, LIVE, patch)));
        for (id, flag, patch) in initial.chain(live) {
            if models.iter().any(|m| m.id == id) {
                continue;
            }
            if !skipped(id) {
                return Err(format!("weight patches: unknown model '{id}'"));
            }
            eprintln!(
                "[server] WARNING: {flag} '{}' unused for model '{id}' because its registry entry was skipped",
                patch.name
            );
        }
        for m in models {
            self.validate_alias(&m.id, &m.dir, direct.contains(&m.id))?;
        }
        Ok(())
    }

    pub(crate) fn validate_alias(&self, id: &str, dir: &Path, patched_view: bool) -> Result<(), String> {
        let initial = self.for_model(Some(id));
        let live = self.live_for(id);
        if patched_view {
            for patch in initial.iter().chain(&live) {
                view::check(dir, patch).map_err(|e| format!("{id}: {e}"))?;
            }
        } else if initial.is_some() || !live.is_empty() {
            validate_model(dir, &crate::engine::model_spec(dir)?)?;
        }
        Ok(())
    }
}

pub(crate) fn validate_model(path: &Path, spec: &ModelSpec) -> Result<(), String> {
    if spec.family != ModelFamily::Gemma4
        || spec.fp8_quantized
        || crate::gguf::looks_like_gguf(path)
    {
        return Err(format!(
            "{FLAG} requires a Direct model whose loader reads edited weights, or a Gemma 4 BF16 Safetensors checkpoint (got {:?})",
            spec.family
        ));
    }
    Ok(())
}

#[derive(Debug)]
pub struct Patch {
    pub name: String,
    edits: Vec<Edit>,
    /// Of the file's text.
    digest: [u8; 32],
}

#[derive(Debug)]
pub(crate) struct Edit {
    tensor: String,
    /// Which matrices of a stack (a tensor of three or more dimensions); all without it.
    stack: Option<(usize, usize)>,
    rows: Option<(usize, usize)>,
    cols: Option<(usize, usize)>,
    strength: f64,
    op: Op,
}

#[derive(Debug)]
enum Op {
    Scale(f64),
    Add(Vec<f32>),
    Replace(Vec<f32>),
    Zero,
    LowRank {
        rank: usize,
        a: Vec<f32>,
        b: Vec<f32>,
    },
    Project {
        direction: Vec<f64>,
        preserve_norm: bool,
    },
}

fn fields(o: &J, allowed: &[&str]) -> Result<(), String> {
    let mut keys = BTreeSet::new();
    for (key, _) in o.as_object().ok_or("expected an object")? {
        if !allowed.contains(&key.as_str()) || !keys.insert(key) {
            return Err(format!("unknown or repeated field '{key}'"));
        }
    }
    Ok(())
}

fn string<'a>(o: &'a J, k: &str) -> Result<&'a str, String> {
    o.get(k)
        .and_then(J::as_str)
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| format!("missing or empty '{k}'"))
}

fn scalar(v: &J) -> Result<f64, String> {
    v.as_f64()
        .filter(|x| (*x as f32).is_finite())
        .ok_or_else(|| "expected a finite f32 number".into())
}

fn values(o: &J, k: &str) -> Result<Vec<f32>, String> {
    let v = o.get(k).ok_or_else(|| format!("missing '{k}'"))?;
    let floats: Vec<f32> = match v {
        J::Str(s) => {
            let bytes = crate::vision::media::base64_decode(s).ok_or("invalid base64")?;
            let (words, tail) = bytes.as_chunks::<4>();
            if !tail.is_empty() {
                return Err(format!("'{k}' needs whole little-endian f32 values"));
            }
            words.iter().map(|w| f32::from_le_bytes(*w)).collect()
        }
        J::Array(a) => a
            .iter()
            .map(|x| scalar(x).map(|x| x as f32))
            .collect::<Result<_, _>>()?,
        _ => vec![scalar(v)? as f32],
    };
    if floats.is_empty() || !floats.iter().all(|x| x.is_finite()) {
        return Err(format!("empty or non-finite '{k}'"));
    }
    Ok(floats)
}

fn index(v: &J) -> Result<usize, String> {
    match v {
        J::Int(n) if *n >= 0 => usize::try_from(*n).map_err(|_| "index overflow".into()),
        _ => Err("expected a nonnegative integer".into()),
    }
}

fn span(o: &J, key: &str) -> Result<Option<(usize, usize)>, String> {
    let Some(v) = o.get(key) else { return Ok(None) };
    if let Some([a, b]) = v.as_array() {
        let (a, b) = (index(a)?, index(b)?);
        if a < b {
            return Ok(Some((a, b)));
        }
    }
    Err(format!("'{key}' needs [start,end] with start < end"))
}

impl Patch {
    fn read(path: &Path) -> Result<Self, String> {
        use std::io::Read;
        let mut buf = String::new();
        std::fs::File::open(path)
            .and_then(|f| f.take(MAX_FILE + 1).read_to_string(&mut buf))
            .map_err(|e| e.to_string())?;
        if buf.len() as u64 > MAX_FILE {
            return Err("patch exceeds 64 MiB".into());
        }
        Self::parse(&buf)
    }

    pub fn parse(json: &str) -> Result<Self, String> {
        let root = parse_json(json).map_err(|e| e.to_string())?;
        fields(&root, &["format", "name", "title", "what", "weights"])?;
        if string(&root, "format")? != crate::steer::FORMAT {
            return Err("expected gaudium-patch-1".into());
        }
        let name = string(&root, "name")?.to_owned();
        let list = root
            .get("weights")
            .and_then(J::as_array)
            .filter(|a| !a.is_empty())
            .ok_or("expected nonempty 'weights' array")?;
        let edits = list
            .iter()
            .enumerate()
            .map(|(i, e)| Edit::parse(e).map_err(|e| format!("weights[{i}]: {e}")))
            .collect::<Result<_, _>>()?;
        let mut h = crate::synapse::recipe_cache::Sha256::new();
        h.update(json.as_bytes());
        Ok(Self { name, edits, digest: h.finalize() })
    }

    pub(crate) fn resolve(
        &self,
        prefix: &str,
        layers: usize,
    ) -> Result<BTreeMap<String, Vec<&Edit>>, String> {
        let mut out = BTreeMap::<String, Vec<&Edit>>::new();
        for e in &self.edits {
            let name = e.tensor.strip_prefix(prefix).unwrap_or(&e.tensor);
            if let Some(rest) = name.strip_prefix("layers.{") {
                let (range, tail) = rest
                    .split_once("}.")
                    .ok_or("expected layers.{first..last}.weight")?;
                let (a, b) = range
                    .split_once("..")
                    .ok_or("expected inclusive layer range")?;
                let parse = |x: &str| x.parse::<usize>().map_err(|_| "invalid layer index");
                let (a, b) = (parse(a)?, parse(b)?);
                if a > b || b >= layers {
                    return Err(format!("layer range '{range}' outside {layers} layers"));
                }
                for l in a..=b {
                    out.entry(format!("layers.{l}.{tail}")).or_default().push(e)
                }
            } else {
                out.entry(name.to_owned()).or_default().push(e);
            }
        }
        Ok(out)
    }
}

impl Edit {
    fn parse(o: &J) -> Result<Self, String> {
        let tensor = string(o, "tensor")?.to_owned();
        let mut keys = vec!["tensor", "op", "stack", "rows", "cols", "strength"];
        let op = match string(o, "op")? {
            "zero" => Op::Zero,
            "scale" => {
                keys.push("value");
                Op::Scale(scalar(o.get("value").ok_or("missing scale value")?)?)
            }
            "add" => {
                keys.push("value");
                Op::Add(values(o, "value")?)
            }
            "replace" => {
                keys.push("value");
                Op::Replace(values(o, "value")?)
            }
            "low_rank_add" => {
                keys.extend(["rank", "a", "b"]);
                let rank = index(o.get("rank").ok_or("missing rank")?)?;
                if rank == 0 {
                    return Err("rank must be positive".into());
                }
                Op::LowRank {
                    rank,
                    a: values(o, "a")?,
                    b: values(o, "b")?,
                }
            }
            "project_out" => {
                keys.extend(["direction", "preserve_norm"]);
                let d = values(o, "direction")?;
                if d.iter().all(|&x| x == 0.) {
                    return Err("zero direction".into());
                }
                let direction = d.into_iter().map(f64::from).collect();
                let preserve_norm = o
                    .get("preserve_norm")
                    .map(|v| v.as_bool().ok_or("expected boolean preserve_norm"))
                    .transpose()?
                    .unwrap_or(false);
                Op::Project {
                    direction,
                    preserve_norm,
                }
            }
            op => return Err(format!("unknown weight operation '{op}'")),
        };
        fields(o, &keys)?;
        let strength = o.get("strength").map(scalar).transpose()?.unwrap_or(1.0);
        Ok(Self {
            tensor,
            stack: span(o, "stack")?,
            rows: span(o, "rows")?,
            cols: span(o, "cols")?,
            strength,
            op,
        })
    }

    /// Whether this edit is for matrix `at` of a stack (0 where there is no stack).
    fn takes(&self, at: usize) -> bool {
        self.stack.is_none_or(|(a, b)| (a..b).contains(&at))
    }

    /// Refuses a matrix of `shape` this edit does not fit, alone or in a stack of `stack` matrices.
    // TODO(rusty-bends-overhaul): an edit that passes selects elements of the tensor only, and has a
    // value for each of them.
    fn check(&self, stack: Option<usize>, shape: &[u64]) -> Result<(), String> {
        match (self.stack, stack) {
            (Some(_), None) => return Err("'stack' is for tensors of three or more dimensions".into()),
            (Some((_, b)), Some(n)) if b > n => return Err(format!("'stack' ends at {b}, the tensor holds {n} matrices")),
            _ => (),
        }
        self.part(shape).map(drop)
    }

    /// The elements this edit selects of a matrix of `shape`, and the matrix's height and width.
    fn part(&self, shape: &[u64]) -> Result<[usize; 6], String> {
        let (height, width) = match shape {
            [] => (1, 1),
            [n] => (*n, 1),
            [n, m] => (*n, *m),
            _ => return Err("expected scalar, vector or matrix".into()),
        };
        let (height, width) = (height as usize, width as usize);
        let (r, end) = self.rows.unwrap_or((0, height));
        let (c, right) = self.cols.unwrap_or((0, width));
        if end > height || right > width || r >= end || c >= right {
            return Err(format!("slice outside {shape:?}"));
        }
        let (n, m) = (end - r, right - c);
        match &self.op {
            Op::Project { direction, .. } if direction.len() != n => {
                Err(format!("direction must have {n} elements"))
            }
            Op::LowRank { rank, a, b }
                if rank.checked_mul(n) != Some(a.len()) || rank.checked_mul(m) != Some(b.len()) =>
            {
                Err(format!("expected factors [{n},{rank}] and [{rank},{m}]"))
            }
            Op::Add(v) | Op::Replace(v) if v.len() != 1 && v.len() != n * m => {
                Err(format!("expected a scalar or {} elements", n * m))
            }
            _ => Ok([height, width, r, c, n, m]),
        }
    }

    // TODO(rusty-bends-overhaul): every selected element and factor lies in its checked shape,
    // outside bytes are unchanged and the rounded result is always finite.
    #[cfg(test)]
    pub(crate) fn apply(&self, bytes: &mut [u8], shape: &[u64], dose: f64) -> Result<(), String> {
        self.check(None, shape)?;
        self.edit(bytes, shape, dose)
    }

    /// [`Self::apply`] for one matrix of a stack.
    fn edit(&self, bytes: &mut [u8], shape: &[u64], dose: f64) -> Result<(), String> {
        let [height, width, r, c, n, m] = self.part(shape)?;
        if height.checked_mul(width).and_then(|n| n.checked_mul(2)) != Some(bytes.len()) {
            return Err("BF16 byte count mismatch".into());
        }
        let s = self.strength * dose;
        if s == 0.0 {
            return Ok(());
        }
        let data = bytes.as_chunks_mut::<2>().0;
        let read = |b: [u8; 2]| f64::from(bf16_to_f32(u16::from_le_bytes(b)));
        let mut row = vec![0.; m];
        let mut dot = vec![0.; m];
        if let Op::Project { direction, .. } = &self.op {
            for (i, &d) in direction.iter().enumerate() {
                let start = (r + i) * width + c;
                for (y, &x) in dot.iter_mut().zip(&data[start..start + m]) {
                    *y += d * read(x)
                }
            }
            // Divide once by d^T d. Normalising d twice can leave a tiny residual on
            // an annihilated row which norm preservation would amplify.
            let squared = direction.iter().map(|x| x * x).sum::<f64>();
            for y in &mut dot {
                *y /= squared;
            }
        }
        for i in 0..n {
            let start = (r + i) * width + c;
            let dst = &mut data[start..start + m];
            let mut norm = 0.;
            for (j, y) in row.iter_mut().enumerate() {
                let x = read(dst[j]);
                if !x.is_finite() {
                    return Err("non-finite checkpoint weight".into());
                }
                norm += x * x;
                let value = |v: &[f32]| f64::from(v[if v.len() == 1 { 0 } else { i * m + j }]);
                let delta = match &self.op {
                    Op::Scale(k) => x * (k - 1.),
                    Op::Add(v) => value(v),
                    Op::Replace(v) => value(v) - x,
                    Op::Zero => -x,
                    Op::LowRank { rank, a, b } => (0..*rank)
                        .map(|k| f64::from(a[i * rank + k]) * f64::from(b[k * m + j]))
                        .sum(),
                    Op::Project { direction, .. } => -direction[i] * dot[j],
                };
                *y = match &self.op {
                    Op::Replace(v) if s == 1. => value(v),
                    Op::Scale(k) if s == 1. => x * k,
                    _ => x + s * delta,
                };
            }
            if let Op::Project {
                preserve_norm: true,
                ..
            } = &self.op
            {
                let new = row.iter().map(|x| x * x).sum::<f64>();
                if new <= norm * f64::EPSILON.powi(2) && norm != 0. {
                    return Err("cannot preserve the norm of an annihilated row".into());
                }
                let ratio = if new == 0. { 1. } else { (norm / new).sqrt() };
                for x in &mut row {
                    *x *= ratio
                }
            }
            for (b, &y) in dst.iter_mut().zip(&row) {
                let word = f32_to_bf16_rne(y as f32);
                if !bf16_to_f32(word).is_finite() {
                    return Err("result overflows BF16".into());
                }
                *b = word.to_le_bytes()
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;

/// Failure after device I/O begins invalidates the resident engine. A rejected request
/// leaves its weights unchanged.
#[derive(Debug)]
pub enum LiveError {
    Rejected(String),
    Device(String),
}

/// The live patch of the resident model, and the ones Direct models are to be loaded with.
#[derive(Debug, Default)]
pub struct Active {
    /// What the resident model runs with.
    pub selection: Selection,
    /// What a load of a Direct model runs with, by the model's index.
    pub wanted: BTreeMap<usize, Selection>,
    /// The folder the resident Direct model reads from.
    pub view: Option<view::View>,
    /// One made for the next load, before the resident model goes.
    pub ready: Option<view::View>,
}

impl Active {
    pub fn wanted(&self, model: usize) -> Selection {
        self.wanted.get(&model).cloned().unwrap_or_default()
    }
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Selection {
    pub name: Option<String>,
    pub strength: f64,
}

impl Selection {
    pub fn parse(body: &J) -> Result<Self, String> {
        fields(body, &["model", "weights"])?;
        let w = body.get("weights").ok_or("missing weights")?;
        fields(w, &["name", "strength"])?;
        if w.get("name") == Some(&J::Null) && w.get("strength").is_none() {
            return Ok(Self::default());
        }
        let name = string(w, "name")?.to_owned();
        let strength = w.get("strength").map(scalar).transpose()?.unwrap_or(1.);
        if !(0.0..=1.0).contains(&strength) {
            return Err("weight strength must be in [0,1]".into());
        }
        Ok(Self {
            name: Some(name),
            strength,
        })
    }
}
