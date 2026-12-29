//! Replay the projection subset of a BF16 step at its actual SRAM addresses.
//! The capture holds activations only. All weights come from the model packer.
use super::super::{split_layer, ModelSpec, SafetensorsStore};
use crate::engine::{fp8_pack::ExtPacker, packer::WeightPacker, qwen4::packer::Qwen4Packer};
use super::{
    device, finite,
    planner::{Attention, DecodePlan, Tile},
    sha256_hex, EXPERTS, HEADER, POISON,
};
use crate::synapse::ffi::SynDataType;
use g2cf_exec::arena::{Arena, Span, SRAM_BYTES};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::File,
    io::Read,
    path::Path,
};

type Result<T> = std::result::Result<T, String>;
const LEGACY: &[u8; 8] = b"Q4HOT\x01\0\0";
const ATTENTION: &[u8; 8] = b"Q4HOT\x02\0\0";
pub(super) const MAGIC: &[u8; 8] = b"Q4HOT\x03\0\0";
const LAYERS: usize = 40;
const WIDTH: usize = 256;
pub(super) type Rows<'a> = BTreeMap<&'a str, &'a [u8]>;

#[derive(Clone, PartialEq, Eq)]
pub(super) struct Field {
    pub ty: SynDataType,
    pub dims: Vec<u64>,
    pub bytes: u64,
    pub kv: bool,
}

impl Field {
    pub(super) fn bf16(n: u64) -> Self {
        Self {
            ty: SynDataType::Bf16,
            dims: vec![n / 2, 1],
            bytes: n,
            kv: false,
        }
    }
    /// The router's scores of a row, which are f32.
    fn scores() -> Self {
        Self { ty: SynDataType::Float, dims: vec![WIDTH as u64, 1], bytes: 4 * WIDTH as u64, kv: false }
    }
}

struct Projection {
    node: String,
    op: Attention,
    a: Span,
    b: Option<Span>,
    c: Span,
}

pub(super) struct Schema {
    pub fields: BTreeMap<String, Field>,
    attention: Vec<Projection>,
    tiles: Vec<Tile>,
    hot: BTreeMap<String, Span>,
    scratch: Span,
}

impl Schema {
    // TODO(rusty-bends-overhaul): Replay only complete one-tile products, with input/output inside the live scratch slab.
    #[cfg(test)]
    pub fn new(spec: &ModelSpec) -> Result<Self> {
        Self::for_version(spec, MAGIC)
    }

    fn for_version(spec: &ModelSpec, version: &[u8]) -> Result<Self> {
        if version != MAGIC && version != ATTENTION && version != LEGACY {
            return Err("unknown hot projection capture version".into());
        }
        let p = DecodePlan::build(spec)?;
        let mut a = Arena::sram(SRAM_BYTES).map_err(|e| e.to_string())?;
        let scratch = a
            .scratch(p.scratch_bytes, g2cf_exec::arena::CACHE_LINE)
            .map_err(|e| e.to_string())?;
        let mut fields = BTreeMap::new();
        let mut tiles = Vec::new();
        let mut seen = BTreeSet::new();
        for t in p.tiles {
            if t.resident.is_none() && !t.weight.ends_with("_W_router") {
                continue;
            }
            if t.column != 0
                || t.second.is_some()
                || t.routed_slot.is_some()
                || !seen.insert(t.weight.clone())
                || t.input.overlaps(t.output)
                || !scratch.contains(t.input)
                || !scratch.contains(t.output)
            {
                return Err(format!("invalid hot projection {}", t.node));
            }
            let result = if t.f32 { Field::scores() } else { Field::bf16(t.output.bytes()) };
            for (name, field) in [(&t.source, Field::bf16(t.input.bytes())), (&t.destination, result)] {
                if fields
                    .insert(name.clone(), field.clone())
                    .is_some_and(|v| v != field)
                {
                    return Err(format!("ambiguous projection row {name}"));
                }
            }
            tiles.push(t);
        }
        for l in 0..LAYERS {
            if fields.get(&format!("L{l}_rlogit")) != Some(&Field::scores()) {
                return Err(format!("missing layer {l} router"));
            }
            fields.insert(
                format!("L{l}_rid"),
                Field {
                    ty: SynDataType::Int32,
                    dims: vec![EXPERTS as u64, 1],
                    bytes: (4 * EXPERTS) as u64,
                    kv: false,
                },
            );
        }
        if tiles.len() != 190 || tiles.iter().filter(|t| t.resident.is_some()).count() != 172 {
            return Err("incomplete resident projection inventory".into());
        }
        let mut attention = Vec::new();
        if version != LEGACY {
            // Only the persistent indexer cache comes from HBM. The graph fixes
            // the full input and output planes, including any padded KV rows.
            for (node, op) in p.attention {
                let sizes = op.sizes();
                let mut placement = [None; 3];
                for (i, name) in op.operands.iter().enumerate() {
                    let kv = i == 1 && op.shape.batch == 1;
                    let ty = if i == 2 {
                        SynDataType::Float
                    } else {
                        SynDataType::Bf16
                    };
                    let field = Field {
                        ty,
                        dims: op.dims[i].clone(),
                        bytes: sizes[i],
                        kv,
                    };
                    if fields.insert(name.clone(), field).is_some() {
                        return Err(format!("ambiguous attention field {name}"));
                    }
                    if !kv {
                        let s = p
                            .activations
                            .get(name)
                            .ok_or("missing attention scratch")?
                            .span;
                        if !scratch.contains(s) || s.bytes() != sizes[i] {
                            return Err(format!("incorrect attention placement {name}"));
                        }
                        placement[i] = Some(s);
                    }
                }
                let [Some(a), b, Some(c)] = placement else {
                    return Err("missing QSA operands".into());
                };
                attention.push(Projection { node, op, a, b, c });
            }
            if attention.len() != 30 {
                return Err("incomplete FP32 attention inventory".into());
            }
        }
        if version == MAGIC {
            super::hc::extend_capture(&p.hc, &mut fields)?;
        }
        Ok(Self {
            attention,
            fields,
            tiles,
            hot: p.hot,
            scratch,
        })
    }

    pub fn bytes(&self) -> usize {
        self.fields.values().map(|f| f.bytes as usize).sum()
    }

    pub fn validate<'a>(&'a self, data: &'a [u8]) -> Result<Rows<'a>> {
        if data.len() != self.bytes() {
            return Err("incorrect hot projection capture size".into());
        }
        let mut rows = BTreeMap::new();
        let mut rest = data;
        for (name, field) in &self.fields {
            let (row, tail) = rest.split_at(field.bytes as usize);
            rest = tail;
            if field.ty == SynDataType::Bf16 {
                finite(&[row])?;
            } else if field.ty == SynDataType::Float
                && row
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .any(|w| !f32::from_le_bytes(*w).is_finite())
            {
                return Err(format!("nonfinite attention result {name}"));
            }
            rows.insert(name.as_str(), row);
        }
        for l in 0..LAYERS {
            let ids = selected(rows[format!("L{l}_rlogit").as_str()])?;
            if ids.map(u32::to_le_bytes).concat() != rows[format!("L{l}_rid").as_str()] {
                return Err(format!("layer {l} expert IDs differ from Wave"));
            }
        }
        Ok(rows)
    }
}

// A host oracle for selection only. The production TPC kernel also computes
// route weights, which require coefficient tables and are not emulated here.
// TODO(rusty-bends-overhaul): Finite f32 logits sort descending, signed zeros tie and lower IDs win.
pub(super) fn selected(logits: &[u8]) -> Result<[u32; EXPERTS]> {
    let scores: Vec<f32> = logits.as_chunks::<4>().0.iter().map(|w| f32::from_le_bytes(*w)).collect();
    if logits.len() != WIDTH * 4 {
        return Err("incorrect router width".into());
    }
    if scores.iter().any(|v| !v.is_finite()) {
        return Err("nonfinite router scores".into());
    }
    let mut ids: [u32; WIDTH] = std::array::from_fn(|i| i as u32);
    let score = |id: u32| scores[id as usize];
    ids.sort_unstable_by(|&a, &b| score(b).partial_cmp(&score(a)).unwrap().then(a.cmp(&b)));
    let mut top: [u32; EXPERTS] = ids[..EXPERTS].try_into().unwrap();
    top.sort_unstable();
    Ok(top)
}

pub(super) struct Sample<'a> {
    pub tile: &'a Tile,
    pub input: &'a [u8],
    pub expected: &'a [u8],
    pub ids: Option<&'a [u8]>,
    pub offset: u64,
    pub size: u64,
}

pub(super) struct AttentionSample<'a> {
    pub node: &'a str,
    pub op: &'a Attention,
    pub a: Span,
    pub b: Option<Span>,
    pub c: Span,
    pub input: [&'a [u8]; 2],
    pub expected: &'a [u8],
    pub offset: u64,
}

pub(super) struct Replay<'a> {
    pub attention: Vec<AttentionSample<'a>>,
    pub sram: Vec<u8>,
    pub hbm: Vec<u8>,
    pub scratch: Span,
    pub samples: Vec<Sample<'a>>,
}

fn range(base: Span, span: Span) -> Result<std::ops::Range<usize>> {
    if !base.contains(span) {
        return Err("weight outside its SRAM allocation".into());
    }
    let offset = (span.address() - base.address()) as usize;
    Ok(offset..offset + span.bytes() as usize)
}

// TODO(rusty-bends-overhaul): Every hot parameter is written once, preserving scratch and all alignment gaps.
pub(super) fn prepare<'a>(
    schema: &'a Schema,
    rows: Rows<'a>,
    packer: &Qwen4Packer<'_>,
) -> Result<Replay<'a>> {
    let base = Arena::sram(SRAM_BYTES)
        .map_err(|e| e.to_string())?
        .backing();
    let mut sram = vec![POISON; SRAM_BYTES as usize];
    let mut hbm = Vec::new();
    let mut samples = Vec::new();
    let mut live = vec![schema.scratch];
    for &span in schema.hot.values() {
        if !base.contains(span) || live.iter().any(|&s| span.overlaps(s)) {
            return Err("overlapping or invalid resident weight".into());
        }
        live.push(span);
    }
    let mut pending = schema.hot.clone();
    for tile in &schema.tiles {
        let source = packer.pack_weight(&tile.weight)?;
        finite(&[&source])?;
        let packed = tile.pack(&source, None)?;
        if let Some(span) = pending.remove(&tile.weight) {
            if tile.resident != Some(span) || span.bytes() != packed.len() as u64 {
                return Err(format!("incorrect hot weight size {}", tile.weight));
            }
            sram[range(base, span)?].copy_from_slice(&packed);
        } else if tile.resident.is_some() {
            return Err("duplicate hot matrix".into());
        }
        let ids = if let Some((l, "W_router")) = split_layer(&tile.weight) {
            Some(rows[format!("L{l}_rid").as_str()])
        } else {
            None
        };
        samples.push(Sample {
            tile,
            input: rows[tile.source.as_str()],
            expected: rows[tile.destination.as_str()],
            ids,
            offset: hbm.len() as u64,
            size: packed.len() as u64,
        });
        hbm.extend_from_slice(&packed);
    }
    // Non-MME parameters retain the exact TPC layout of the regular loader.
    for (name, span) in pending {
        let data = packer.pack_weight(&name)?;
        if data.len() as u64 != span.bytes() {
            return Err(format!("incorrect parameter size {name}"));
        }
        sram[range(base, span)?].copy_from_slice(&data);
    }
    let mut attention = Vec::new();
    for proj in &schema.attention {
        let [a, b, c] = proj.op.operands.each_ref().map(|s| rows[s.as_str()]);
        let offset = hbm.len() as u64;
        if proj.b.is_none() {
            hbm.extend_from_slice(b);
        }
        attention.push(AttentionSample {
            node: &proj.node,
            op: &proj.op,
            a: proj.a,
            b: proj.b,
            c: proj.c,
            input: [a, b],
            expected: c,
            offset,
        });
    }
    Ok(Replay {
        attention,
        sram,
        hbm,
        scratch: schema.scratch,
        samples,
    })
}

/// Validate the complete capture and pack all checkpoint tensors before opening SCAL.
pub fn replay_hot(path: &Path, model: &Path) -> Result<()> {
    replay(path, model, None)
}

/// Validate the real residual, RMSNorm and mixer products in one mixed stock SCAL session.
pub fn replay_hc(path: &Path, model: &Path, kernels: &Path, h6: &Path) -> Result<()> {
    replay(path, model, Some((kernels, h6)))
}

fn replay(path: &Path, model: &Path, hc: Option<(&Path, &Path)>) -> Result<()> {
    let mut spec =
        ModelSpec::from_config_file(model.join("config.json")).map_err(|e| e.to_string())?;
    spec.moe_routed = true;
    let mut file = File::open(path).map_err(|e| e.to_string())?;
    let mut header = [0; HEADER];
    file.read_exact(&mut header).map_err(|e| e.to_string())?;
    let schema = Schema::for_version(&spec, &header[..MAGIC.len()])?;
    if hc.is_some() && &header[..MAGIC.len()] != MAGIC {
        return Err("HC replay requires a version 3 capture".into());
    }
    let mut data = Vec::with_capacity(schema.bytes() + 1);
    file.take(schema.bytes() as u64 + 1)
        .read_to_end(&mut data)
        .map_err(|e| e.to_string())?;
    if data.len() != schema.bytes() || header[MAGIC.len()..] != *sha256_hex(&data).as_bytes() {
        return Err("invalid hot projection capture version, size or SHA-256".into());
    }
    let rows = schema.validate(&data)?;
    let store = SafetensorsStore::open(model).map_err(|e| e.to_string())?;
    let ext = ExtPacker::new(&store, &spec, Default::default(), None);
    let mut base = WeightPacker::new(&store, &spec);
    base.ext = Some(&ext);
    let packer = Qwen4Packer::with_base(base, &spec);
    if let Some((kernels, h6)) = hc {
        let plan = DecodePlan::build(&spec)?;
        let replay = prepare(&schema, rows.clone(), &packer)?;
        return super::hc::run(&plan, rows, replay, kernels, h6).map_err(|e| e.to_string());
    }
    let replay = prepare(&schema, rows, &packer)?;
    device::hot::run(replay)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::qwen4::tests::spec_35b;

    #[test]
    fn router_ties_and_signed_zero_choose_the_same_lower_ids_as_wave() {
        let mut scores = vec![0; WIDTH * 4];
        scores[..4].copy_from_slice(&(-0.0f32).to_le_bytes());
        assert_eq!(selected(&scores).unwrap(), [0, 1, 2, 3, 4, 5, 6, 7]);
        scores[1020..].copy_from_slice(&1f32.to_le_bytes());
        scores[12..16].copy_from_slice(&(-1f32).to_le_bytes());
        assert_eq!(selected(&scores).unwrap(), [0, 1, 2, 4, 5, 6, 7, 255]);
        // (scores that BF16 makes equal differ)
        scores[80..84].copy_from_slice(&f32::from_bits(1).to_le_bytes());
        assert_eq!(selected(&scores).unwrap(), [0, 1, 2, 4, 5, 6, 20, 255]);
        assert!(selected(&scores[..1020]).is_err());
        scores[20..24].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(selected(&scores).is_err());
    }

    #[test]
    fn exact_hot_placement_and_all_routes_are_checked() {
        let schema = Schema::new(&spec_35b()).unwrap();
        let mut bytes = Vec::new();
        let mut changed = 0;
        let mut fp32 = None;
        for f in schema.fields.values() {
            if f.ty != SynDataType::Int32 {
                if f.ty == SynDataType::Float {
                    fp32 = Some(bytes.len());
                }
                bytes.resize(bytes.len() + f.bytes as usize, 0);
            } else {
                changed = bytes.len();
                bytes.extend((0..8u32).flat_map(u32::to_le_bytes));
            }
        }
        assert_eq!(schema.bytes(), bytes.len());
        schema.validate(&bytes).unwrap();
        assert!(schema.validate(&bytes[1..]).is_err());
        assert_eq!(
            Schema::for_version(&spec_35b(), LEGACY).unwrap().bytes() + HEADER,
            1_648_152
        );
        assert_eq!(
            Schema::for_version(&spec_35b(), ATTENTION).unwrap().bytes() + HEADER,
            51_342_872
        );
        assert!(Schema::for_version(&spec_35b(), b"unknown!").is_err());
        let i = fp32.unwrap();
        bytes[i..i + 4].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(schema.validate(&bytes).is_err());
        bytes[i..i + 4].fill(0);
        bytes[changed] = 7;
        assert!(schema.validate(&bytes).is_err());
        let mut values = 0;
        for t in &schema.tiles {
            values += t.output.bytes() / if t.f32 { 4 } else { 2 };
            if let Some(span) = t.resident {
                let g = t.bind(span, None).unwrap();
                assert_eq!(g.matrix_spans()[1], (span.address(), span.bytes()));
                let other = schema
                    .hot
                    .values()
                    .find(|&&x| x.bytes() == span.bytes() && x != span)
                    .unwrap();
                assert!(t.bind(*other, None).is_err());
                assert!(t.bind(t.input, None).is_err());
            } else {
                assert!(t.weight.ends_with("_W_router"));
                assert!(t.bind(schema.hot["L0_W_router"], None).is_err());
            }
        }
        assert_eq!(values, 80 * 4 + 40 + 30 * 128 + 40 * 256);
    }
}
