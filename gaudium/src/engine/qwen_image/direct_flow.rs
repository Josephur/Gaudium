//! F32 flow operations between the BF16 or row-scaled FP8 projections.
//! A resident KV bank holds short conditioning sequences. Longer sequences
//! use the same attention program with host-backed KV and a shared panel.
use super::*;
mod matrix;
mod paired;
mod replay;
use crate::engine::{
    direct_abi::{pin, TableKernel, TableKernels, TableTexts},
    direct_graph::{copies, exact, rows_space},
    rope::row_bytes,
};
use dit::{Angles, Kv, Prefix};
use g2cf_exec::{
    arena::Span,
    packets::{
        dag::{Node, Operation},
        PacketError,
    },
    runtime::dag::{DagSession, ResidentBuffer},
    tpc::{
        Element::{Bf16, Fp8_143, F32, I32},
        Operand::{Input, Output},
        Tensor,
    },
};
pub(super) use paired::Member;
use paired::{stripe, Stripe};
use replay::{region, Key as ProgramKey};
pub(super) use replay::{Pages, Programs};
use weights::Matrix;

const ROW: u64 = (D * 4) as u64;
const HEAD: u64 = (DH * 4) as u64;
const TILE: usize = 128;
const PAIR_ROWS: usize = 2 * TILE;
const BANK: usize = 2048;
// 32 KiB prompt, template, ten 1 Mi pixel references and a 5 Mi pixel target.
const KEYS: usize = 98_304;
const W: u32 = D as u32;
const H: u32 = DH as u32;
const HEADS: u32 = W / H;

// Both formats restore F32 Q/K/V before attention. The precision
// choice affects the projections, never the head layouts.
pub(super) fn matrix_enabled(
    precision: WeightPrecision,
    lanes: usize,
    f32: Option<&std::ffi::OsStr>,
) -> Result<bool> {
    match f32.map(std::ffi::OsStr::to_str) {
        None | Some(Some("0")) => {
            Ok(lanes == 1 && matches!(precision, WeightPrecision::Bf16 | WeightPrecision::Fp8))
        }
        Some(Some("1")) => Ok(false),
        _ => Err("GAUDIUM_IMAGE_F32_ATTENTION must be 0 or 1".into()),
    }
}

#[test]
fn matrix_selection() {
    use WeightPrecision::{Bf16, Fp8};
    for precision in [Bf16, Fp8] {
        assert!(matrix_enabled(precision, 1, None).unwrap());
        assert!(matrix_enabled(precision, 1, Some("0".as_ref())).unwrap());
        assert!(!matrix_enabled(precision, 1, Some("1".as_ref())).unwrap());
        assert!(!matrix_enabled(precision, 2, None).unwrap());
    }
    assert!(!matrix_enabled(WeightPrecision::Auto, 1, None).unwrap());
    assert!(matrix_enabled(Bf16, 1, Some("yes".as_ref())).is_err());
}

pub(super) fn table(matrix: bool) -> &'static [TableKernel] {
    if matrix {
        &TABLE
    } else {
        &TABLE[..matrix::SPLIT]
    }
}

pub(super) static TABLE: [TableKernel; 11] = [
    TableKernel {
        file: "image_stream_gaudi2.o",
        pin: pin(
            "adee1336bf5febe3345a2dd8786a91f0adbc11f58ffabb77c84ed17f599c8ecd8073c2e64a3762617bf2b1716560050b",
        ),
        operands: &[Input(F32), Input(F32), Input(F32), Output(F32)],
        scalars: 1,
        validate: |t, s, sp| {
            let n = rows(t, TILE)?;
            if !matches!(s, [0 | 1]) {
                return Err(PacketError::Job);
            }
            exact(
                t,
                &[(F32, &[W, n]), (F32, &[W, n]), (F32, &[W]), (F32, &[W, n])],
                1,
                [n, 1],
                sp,
            )
        },
    },
    TableKernel {
        file: "image_heads_gaudi2.o",
        pin: pin(
            "a42c0d1d5381282fd874bf080cbf69acef6be355751664092fc816df73399d5bd391e0be0a488fed5e02c259817b08bd",
        ),
        operands: &[Input(F32), Input(F32), Input(F32), Output(F32)],
        scalars: 0,
        validate: |t, _, sp| {
            let n = rows(t, TILE)?;
            exact(
                t,
                &[(F32, &[W, n]), (F32, &[H]), (F32, &[2 * H, n]), (F32, &[W, n])],
                1,
                [n * HEADS, 1],
                sp,
            )
        },
    },
    TableKernel {
        file: "image_attention_gaudi2.o",
        pin: pin(
            "6673f72551bc3da68a1aa4aff7d633760faf9712a5e3543a5ff233be74d63965379f047057dafbf2f31a85e5cc1fdfe9",
        ),
        operands: &[Input(F32), Input(F32), Input(F32), Input(I32), Output(F32)],
        scalars: 0,
        validate: |t, _, sp| {
            let n = rows(t, TILE)?;
            let k = t.get(1).ok_or(PacketError::Job)?.size[1];
            if k < n || k as usize > KEYS {
                return Err(PacketError::Job);
            }
            exact(
                t,
                &[(F32, &[W, n]), (F32, &[W, k]), (F32, &[W, k]), (I32, &[n]), (F32, &[W, n])],
                1,
                [n * HEADS, 1],
                sp,
            )
        },
    },
    TableKernel {
        file: "image_pack_gaudi2.o",
        pin: pin(
            "4118d6a64a4395e62d02967ea238cde00c33f0ac79329294f50a4ef01ccbf65b58ebdc07ef59470fd043ac83027b8bff",
        ),
        operands: &[Input(F32), Output(Bf16), Output(F32)],
        scalars: 0,
        validate: |t, _, sp| pack_views(t, sp, Bf16),
    },
    TableKernel {
        file: "image_pack8_gaudi2.o",
        pin: pin(
            "1c70e96f8b0e4b1434c1255f9a26048f107c4f6a44dc68a62a9769a0ffe567d88bdf1202dafd3aa89a27e620bf0dcc8f",
        ),
        operands: &[Input(F32), Output(Fp8_143), Output(F32)],
        scalars: 0,
        validate: |t, _, sp| pack_views(t, sp, Fp8_143),
    },
    TableKernel {
        file: "image_restore_gaudi2.o",
        pin: pin(
            "93dabe493a3fcbf9ba2a034d98349af5e01b7c0c15a4065a3fd6545ba2724d27eaea88a99e6afa39edfdf58cda5cb603",
        ),
        operands: &[Input(Bf16), Input(F32), Input(F32), Output(F32)],
        scalars: 0,
        validate: |t, _, sp| {
            let w = t.get(3).ok_or(PacketError::Job)?.size[0];
            let n = rows(t, projection_limit(w))?;
            if !matches!(w, 64 | 4096 | 12288 | 16384) {
                return Err(PacketError::Job);
            }
            exact(t, &[(Bf16, &[w.max(128), n]), (F32, &[64, n]),
                (F32, &[w]), (F32, &[w, n])], 1, [n, 1], sp)
        },
    },
    TableKernel {
        file: "image_mix_gaudi2.o",
        pin: pin(
            "4f7fbd0253d520669e9a541d7e4b0d2ecfb6f92f3db276d77c17eb500955f01c4e9728e2525a6fcc99851cd4a4702cdf",
        ),
        operands: &[Input(F32), Input(F32), Output(F32)],
        scalars: 2,
        validate: |t, s, sp| {
            let n = rows(t, if s == [1, 0] { PAIR_ROWS } else { TILE })?;
            let w = match s {
                [0, 0] => W,
                [1, 0] => FF as u32,
                [2, b] if (-1.0..=0.0).contains(&f32::from_bits(*b)) => Z as u32,
                _ => return Err(PacketError::Job),
            };
            let dim: &[u32] = &[w, n];
            exact(t, &[(F32, dim); 3], 1, [n, 1], sp)
        },
    },
    matrix::PACK,
    matrix::MERGE,
    crate::engine::direct_vit::head::SOFTMAX_KERNEL,
    crate::engine::direct_vit::head::WIDE_SOFTMAX_KERNEL,
];

// TODO(proof #1217): every launch covers only complete rows and fits the allocated panel.
fn rows(t: &[Tensor], limit: usize) -> std::result::Result<u32, PacketError> {
    let n = t.first().ok_or(PacketError::Job)?.size[1];
    if n == 0 || n as usize > limit {
        return Err(PacketError::Job);
    }
    Ok(n)
}

fn projection_limit(width: u32) -> usize {
    if width == W || width == FF as u32 {
        PAIR_ROWS
    } else {
        TILE
    }
}

// TODO(proof #1217): every pack covers whole 256-element groups or one padded 64-channel latent.
fn pack_views(
    t: &[Tensor],
    sp: &g2cf_exec::tpc::IndexSpace,
    el: g2cf_exec::tpc::Element,
) -> std::result::Result<(), PacketError> {
    let w = t.first().ok_or(PacketError::Job)?.size[0];
    let n = rows(t, projection_limit(w))?;
    if !matches!(w, 64 | 256 | 4096 | 12288) {
        return Err(PacketError::Job);
    }
    exact(
        t,
        &[(F32, &[w, n]), (el, &[w.max(128), n]), (F32, &[64, n])],
        2,
        [n, 1],
        sp,
    )
}

// TODO(proof #1217): only resident DiT products need one F32 scale per real FP8 output channel.
pub(super) fn channel_bytes(key: &str, m: Matrix) -> Result<u64> {
    if m.fp8
        && [
            "transformer_blocks.",
            "img_in.",
            "proj_out.",
            "time_text_embed.",
            "modulation.",
            "norm_out.",
        ]
        .iter()
        .any(|p| key.starts_with(p))
    {
        let n = u32::try_from(m.n).map_err(err)?;
        if n == 0 || !n.is_multiple_of(64) {
            return Err("unaligned DiT channel scale vector".into());
        }
        Ok(4 * u64::from(n))
    } else {
        Ok(0)
    }
}

const TARGET: usize = 5 * 1024 * 1024 / (SCALE * SCALE);
const LATENT: u64 = (Z * 4) as u64;
const PANEL: u64 = ROW * TILE as u64;
const FULL: u64 = ROW * KEYS as u64;
// TODO(proof #1217): the same aligned sizes drive preflight and the sole allocation of each scratch buffer.
macro_rules! workspace {
    ($ty:ident, $sizes:ident; $($name:ident:$bytes:expr),+ $(,)?) => {
        struct $ty {$( $name: ResidentBuffer, )+}
        const $sizes:&[u64]=&[$( ($bytes).next_multiple_of(4096), )+];
        impl $ty {
            fn load(mut alloc: impl FnMut(u64)->Result<ResidentBuffer>)->Result<Self>{
                Ok(Self {$( $name:alloc(($bytes).next_multiple_of(4096))?, )+})
            }
        }
    }
}

workspace! { Workspace, SIZES;
    x: FULL, queries: FULL, k: FULL, v: FULL,
    a:PANEL, b:PANEL, c:PANEL,
    gate:3*PANEL, up:3*PANEL, hidden:3*PANEL,
    time:200u64*256*4,
    scales:256*TILE as u64, unit:4*ROW,
}

// Only persistent target state is private. Projections and attention use
// the same scratch on the owner thread, including during conditioning.
workspace! { Target, TARGET_SIZES;
    angles:2*HEAD*KEYS as u64, ends:4*KEYS as u64,
    even:LATENT*TARGET as u64, odd:LATENT*TARGET as u64,
}

struct Lane {
    target: Target,
    bank: Vec<[ResidentBuffer; 2]>,
}

pub(super) struct Files {
    pub texts: TableTexts,
    pub matrix: bool,
    pub replay: bool,
}

// TODO(proof #1217): replay and the shared scale area are selected together for a single lane before opening a device.
pub(super) fn replay_enabled(lanes: usize, setting: Option<&std::ffi::OsStr>) -> Result<bool> {
    match setting.map(std::ffi::OsStr::to_str) {
        None | Some(Some("1")) => Ok(lanes == 1),
        Some(Some("0")) => Ok(false),
        _ => Err("GAUDIUM_IMAGE_REPLAY must be 0 or 1".into()),
    }
}

#[test]
fn only_single_lane_flow_replays() {
    assert!(replay_enabled(1, None).unwrap());
    assert!(replay_enabled(1, Some("1".as_ref())).unwrap());
    assert!(!replay_enabled(1, Some("0".as_ref())).unwrap());
    assert!(!replay_enabled(2, None).unwrap());
    assert!(!replay_enabled(2, Some("1".as_ref())).unwrap());
    assert!(replay_enabled(1, Some("yes".as_ref())).is_err());
}

pub(super) struct Flow<'k> {
    kernels: TableKernels<'k>,
    work: Workspace,
    attention: Option<Span>,
    replay: bool,
    lanes: Vec<Lane>,
    mods: ResidentBuffer,
    final_gain: ResidentBuffer,
    norm: Vec<[ResidentBuffer; 2]>,
}

pub(super) fn budget(layers: usize, lanes: usize) -> [u64; 3] {
    let count = lanes as u64;
    [
        SIZES.iter().sum::<u64>() + count * (TARGET_SIZES.iter().sum::<u64>() + 5 * ROW),
        2 * ROW * BANK as u64 * layers as u64 * count,
        2 * HEAD * layers as u64,
    ]
}

impl<'k> Flow<'k> {
    pub fn load(
        session: &mut DagSession,
        model: &Model,
        files: &'k Files,
        check: impl Fn() -> Result<()>,
    ) -> Result<Self> {
        check()?;
        let kernels = files.texts.stage(session).map_err(err)?;
        let mut alloc = |bytes| session.alloc_hbm_aligned(bytes, 256).map_err(err);
        let work = Workspace::load(&mut alloc)?;
        let mut lanes = Vec::with_capacity(model.lanes);
        for _ in 0..model.lanes {
            let target = Target::load(&mut alloc)?;
            let mut bank = vec![];
            for _ in 0..model.config.layers {
                bank.push([alloc(ROW * BANK as u64)?, alloc(ROW * BANK as u64)?]);
            }
            lanes.push(Lane { target, bank });
        }
        let mods = alloc(4 * ROW * model.lanes as u64)?;
        let final_gain = alloc(ROW * model.lanes as u64)?;
        let mut norm = vec![];
        for _ in 0..model.config.layers {
            norm.push([alloc(HEAD)?, alloc(HEAD)?]);
        }
        for (i, pair) in norm.iter().enumerate() {
            check()?;
            for (name, &buf) in ["q", "k"].into_iter().zip(pair) {
                let w = model
                    .weights
                    .vector(&format!("transformer_blocks.{i}.attn.norm_{name}.weight"))?;
                session.upload_range(buf, 0, &row_bytes(&w)).map_err(err)?;
            }
        }
        session
            .upload_range(work.unit, 0, &row_bytes(&vec![1.; 4 * D]))
            .map_err(err)?;
        let attention = if files.matrix {
            Some(
                session
                    .alloc_sram_aligned(matrix::SRAM, 256)
                    .map_err(err)?
                    .span(),
            )
        } else {
            None
        };
        eprintln!(
            "image flow precision={} native_fp8={} lanes={} matrix_attention={} replay={}",
            model.precision(), model.native_fp8(), model.lanes, files.matrix, files.replay
        );
        Ok(Self {
            attention,
            replay: files.replay,
            kernels,
            work,
            lanes,
            mods,
            final_gain,
            norm,
        })
    }
}

// TODO(proof #1217): every KV view is bounded by its own panel and the mask sees only initialized keys.
fn mask(n: usize, prefix: usize, visible: Option<&[usize]>) -> Result<Vec<u32>> {
    let count = n
        .checked_add(prefix)
        .filter(|&v| v <= KEYS)
        .ok_or("image attention key limit")?;
    if n == 0
        || visible.is_some_and(|v| {
            prefix != 0 || v.len() != n || v.iter().enumerate().any(|(i, &j)| j <= i || j > n)
        })
    {
        return Err("invalid image attention mask".into());
    }
    Ok(visible.map_or_else(
        || vec![count as u32; n],
        |v| v.iter().map(|&j| j as u32).collect(),
    ))
}
pub(super) fn check_keys(n: usize) -> Result<()> {
    if n > KEYS {
        return Err("image conditioning and target exceed attention workspace".into());
    }
    Ok(())
}
// TODO(proof #1217): each row contains exactly its own sigma's 256 features in the projected batch order.
fn time_rows(sigmas: &[f32], capacity: usize) -> Result<Vec<f32>> {
    if sigmas.is_empty() || sigmas.len() > capacity {
        return Err("invalid image timestep batch".into());
    }
    Ok(sigmas.iter().flat_map(|&t| dit::time_features(t)).collect())
}

fn span(buf: ResidentBuffer, at: usize, n: usize) -> Result<Span> {
    buf.span()
        .subspan(at as u64 * ROW, n as u64 * ROW)
        .map_err(err)
}
impl Device<'_> {
    fn read_rows(&mut self, buf: ResidentBuffer, n: usize, width: usize) -> Result<Vec<f32>> {
        self.read_at(buf, 0, n, width)
    }
    fn read_at(
        &mut self,
        buf: ResidentBuffer,
        first: usize,
        n: usize,
        width: usize,
    ) -> Result<Vec<f32>> {
        let mut values = Vec::with_capacity(n * width);
        let row = (width * 4) as u64;
        let rows = crate::engine::direct_load::UPLOAD_CHUNK / row as usize;
        for at in (0..n).step_by(rows) {
            self.check()?;
            let bytes = (n - at).min(rows) as u64 * row;
            let raw = self
                .session
                .download_range(buf, (first + at) as u64 * row, bytes)
                .map_err(err)?;
            values.extend(
                raw.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&v| f32::from_le_bytes(v)),
            );
        }
        if values.iter().any(|v| !v.is_finite()) {
            return Err("nonfinite image flow result".into());
        }
        Ok(values)
    }

    fn launch(
        &mut self,
        idx: usize,
        views: &[(Span, &[u32])],
        s: &[u32],
        points: u32,
    ) -> Result<()> {
        self.check()?;
        let f = self.flow.ok_or("missing flow kernels")?;
        self.reusable(
            TABLE[idx].file,
            || ProgramKey::launch(idx, views, s, points),
            |session, pages| {
                let prog = session
                    .prepare(|b| {
                        let launch = f.kernels.launch(b, idx, views, s, rows_space(points))?;
                        let nodes = b.with_data_dependencies(vec![Node {
                            op: Operation::Tpc(launch),
                            after: vec![],
                        }])?;
                        pages.check(&nodes)?;
                        Ok(nodes)
                    })
                    .map_err(err)?;
                Ok((prog, None))
            },
        )
        .map(|_| ())
    }
    fn copy_kv(&mut self, i: usize, n: usize, save: bool, base: usize) -> Result<()> {
        let f = self.flow.unwrap();
        let pair = |j, work| -> Result<_> {
            let a = span(f.lanes[self.lane].bank[i][j], 0, n)?;
            let b = span(work, base, n)?;
            Ok(if save { (b, a) } else { (a, b) })
        };
        let spans = [pair(0, f.work.k)?, pair(1, f.work.v)?];
        self.reusable(
            "prefix copy",
            || Some(ProgramKey::Copy(spans.map(|(a, b)| (region(a), region(b))))),
            |session, pages| {
                let prog = session
                    .prepare(|b| {
                        let mut nodes = vec![];
                        for (src, dst) in spans {
                            nodes.extend(copies(src, dst)?);
                        }
                        let nodes = b.with_data_dependencies(nodes)?;
                        pages.check(&nodes)?;
                        Ok(nodes)
                    })
                    .map_err(err)?;
                Ok((prog, None))
            },
        )
        .map(|_| ())
    }
    fn put_rows(&mut self, dst: ResidentBuffer, offset: u64, data: &[f32]) -> Result<()> {
        let chunk = crate::engine::direct_load::UPLOAD_CHUNK;
        for (i, bytes) in row_bytes(data).chunks(chunk).enumerate() {
            self.check()?;
            self.session
                .upload_range(dst, offset + (i * chunk) as u64, bytes)
                .map_err(err)?;
        }
        Ok(())
    }

    // One program owns both conversion boundaries of the MME. The next
    // projection can reuse the two panels only after this program drains.
    fn project(&mut self, key: &str, n: usize, x: Span, y: Span) -> Result<()> {
        self.projects(n, x, [(key, y)])
    }

    fn projects<const N: usize>(
        &mut self,
        n: usize,
        x: Span,
        targets: [(&str, Span); N],
    ) -> Result<()> {
        self.projects_to(n, x, targets, None)
    }

    fn projects_to<const N: usize>(
        &mut self,
        n: usize,
        x: Span,
        targets: [(&str, Span); N],
        value_tail: Option<Span>,
    ) -> Result<()> {
        self.check()?;
        let f = self.flow.unwrap();
        let mut outputs = [None; N];
        for (out, (key, y)) in outputs.iter_mut().zip(targets) {
            let key = format!("{key}.weight");
            let m = *self
                .model
                .weights
                .matrices
                .get(&key)
                .ok_or_else(|| format!("unplanned {key}"))?;
            let w = &self.weights[&key];
            if m.fp8 != w.channel.is_some() {
                return Err(format!("wrong channel scales for {key}"));
            }
            *out = Some(Projection {
                matrix: m,
                weight: w.buf.span(),
                channel: w.channel.unwrap_or(f.work.unit.span()),
                y,
            });
        }
        let outputs = outputs.map(Option::unwrap);
        // Paired QKV must retain both lanes' V. The timestep inputs are
        // dead after batch_time and refreshed before the next round.
        let scales = if n <= TILE {
            f.work.scales
        } else if N == 3 {
            f.work.time
        } else {
            f.work.v
        };
        let buffers = [self.input.span(), self.output.span(), scales.span()];
        self.reusable(
            targets.first().map_or("projection", |t| t.0),
            || ProgramKey::projection(n, buffers, x, &outputs, value_tail),
            |session, pages| {
                let prog = direct::prepare_projection(
                    session,
                    n,
                    outputs.iter().map(|p| p.matrix),
                    Some(pages),
                    |b| {
                        let bind = crate::engine::direct_graph::Bind::Card(b, &f.kernels);
                        projection(
                            |k, v| bind.launch(k, v, &[], rows_space(v[0].1[1])),
                            n,
                            buffers,
                            x,
                            &outputs,
                            value_tail,
                        )
                    },
                )?;
                Ok((prog, None))
            },
        )
        .map(|_| ())
    }

    fn mix(
        &mut self,
        mode: u32,
        delta: f32,
        n: usize,
        width: usize,
        x: Span,
        y: Span,
        out: Span,
    ) -> Result<()> {
        let dims = [width as u32, n as u32];
        self.launch(
            6,
            &[(x, &dims), (y, &dims), (out, &dims)],
            &[mode, delta.to_bits()],
            n as u32,
        )
    }

    fn stream(&mut self, n: usize, x: Span, y: Option<Span>, gain: Span, out: Span) -> Result<()> {
        let dim = [W, n as u32];
        self.launch(
            0,
            &[(x, &dim), (y.unwrap_or(x), &dim), (gain, &[W]), (out, &dim)],
            &[y.is_some() as u32],
            n as u32,
        )
    }

    // One projection row per active request, in the scheduler's batch order.
    pub fn batch_time(&mut self, sigmas: &[f32]) -> Result<()> {
        let f = self.flow.ok_or("image lanes require Direct flow")?;
        let times = time_rows(sigmas, f.lanes.len())?;
        self.put_rows(f.work.time, 0, &times)?;
        self.time(0, sigmas.len())
    }

    fn time(&mut self, step: usize, n: usize) -> Result<()> {
        let f = self.flow.unwrap();
        let w = &f.work;
        let a = span(w.a, 0, n)?;
        let b = span(w.b, 0, n)?;
        let time = panel(w.time, step, n, 256 * 4)?;
        self.project("time_text_embed.timestep_embedder.linear_1", n, time, a)?;
        self.mix(0, 0., n, D, a, a, b)?;
        self.project("time_text_embed.timestep_embedder.linear_2", n, b, a)?;
        self.mix(0, 0., n, D, a, a, b)?;
        self.project("modulation.1", n, b, span(f.mods, 0, n * 4)?)?;
        self.project("norm_out.linear", n, b, span(f.final_gain, 0, n)?)
    }

    fn geometry(&mut self, angles: &Angles, ends: &[u32]) -> Result<()> {
        let w = &self.flow.unwrap().lanes[self.lane].target;
        if angles.split || angles.pairs.len() != ends.len() * DH / 2 {
            return Err("invalid image position rows".into());
        }
        let mut data = Vec::with_capacity(ends.len() * 2 * DH);
        for row in angles.pairs.chunks_exact(DH / 2) {
            data.extend(row.iter().flat_map(|&(_, c)| [c, c]));
            data.extend(row.iter().flat_map(|&(s, _)| [-s, s]));
        }
        self.put_rows(w.angles, 0, &data)?;
        let bytes = ends
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>();
        self.session.upload_range(w.ends, 0, &bytes).map_err(err)
    }

    fn heads(&mut self, src: Span, norm: Span, angles: Span, dst: Span, len: usize) -> Result<()> {
        let dim = [W, len as u32];
        self.launch(
            1,
            &[
                (src, &dim),
                (norm, &[H]),
                (angles, &[2 * H, len as u32]),
                (dst, &dim),
            ],
            &[],
            len as u32 * HEADS,
        )
    }
    fn restore_prefix(&mut self, i: usize, prefix: Option<&Kv>, base: usize) -> Result<()> {
        let w = &self.flow.unwrap().work;
        let past = prefix.map_or(0, |p| p.rows);
        if let Some(p) = prefix {
            if past <= BANK {
                self.copy_kv(i, past, false, base)?;
            } else {
                if p.k.len() != past * D || p.v.len() != past * D {
                    return Err("incomplete conditioning".into());
                }
                self.put_rows(w.k, base as u64 * ROW, &p.k)?;
                self.put_rows(w.v, base as u64 * ROW, &p.v)?;
            }
        }
        Ok(())
    }

    fn layer(
        &mut self,
        i: usize,
        n: usize,
        prefix: Option<&Kv>,
        side: Option<Stripe>,
    ) -> Result<()> {
        self.restore_prefix(i, prefix, 0)?;
        let f = self.flow.unwrap();
        let w = &f.work;
        let past = prefix.map_or(0, |p| p.rows);
        let attn = format!("transformer_blocks.{i}.attn");
        let target = &f.lanes[self.lane].target;
        let base = 4 * self.mod_row.unwrap_or(0);
        let gain = |j| span(f.mods, base + j, 1);
        // Populate every K and V before the first query can see the target.
        for (at, len) in tiles(n) {
            let a = span(w.a, 0, len)?;
            let b = span(w.b, 0, len)?;
            self.stream(len, span(w.x, stripe(at, side), len)?, None, gain(0)?, a)?;
            let angles = panel(target.angles, at, len, 2 * HEAD)?;
            let q = format!("{attn}.to_q");
            let k = format!("{attn}.to_k");
            let v = format!("{attn}.to_v");
            let values = span(w.v, past + at, len)?;
            let joined = self.variant.flow();
            let key_temp = if joined { span(w.c, 0, len)? } else { b };
            if joined {
                self.projects(len, a, [(&q, b), (&k, key_temp), (&v, values)])?;
                self.counts.qkv += 1;
            }
            for (j, (name, src, dst)) in [
                (&q, b, span(w.queries, stripe(at, side), len)?),
                (&k, key_temp, span(w.k, past + at, len)?),
            ]
            .into_iter()
            .enumerate()
            {
                if !joined {
                    self.project(name, len, a, src)?;
                }
                self.heads(src, f.norm[i][j].span(), angles, dst, len)?;
            }
            if !joined {
                self.project(&v, len, a, values)?;
            }
        }
        self.attend(i, n, side, 0, n + past)
    }

    fn attend(
        &mut self,
        i: usize,
        n: usize,
        side: Option<Stripe>,
        key_base: usize,
        total: usize,
    ) -> Result<()> {
        let f = self.flow.unwrap();
        let w = &f.work;
        let keys = [W, total as u32];
        let out_key = format!("transformer_blocks.{i}.attn.to_out.0");
        let target = &f.lanes[self.lane].target;
        let base = 4 * self.mod_row.unwrap_or(0);
        let gain = |j| span(f.mods, base + j, 1);
        let mlp = format!("transformer_blocks.{i}.img_mlp");
        let mixed = if side.is_none() && key_base == 0 {
            f.attention
                .zip(matrix::Plan::new(n, total))
                .map(|(sram, p)| p.run(self, sram))
                .transpose()?
        } else {
            None
        };
        for (at, len) in tiles(n) {
            let dim = [W, len as u32];
            let x = span(w.x, stripe(at, side), len)?;
            let a = span(w.a, 0, len)?;
            let b = span(w.b, 0, len)?;
            let c = span(w.c, 0, len)?;
            let input = if let Some(output) = mixed {
                output
                    .subspan(at as u64 * ROW, len as u64 * ROW)
                    .map_err(err)?
            } else {
                self.launch(
                    2,
                    &[
                        (span(w.queries, stripe(at, side), len)?, &dim),
                        (span(w.k, key_base, total)?, &keys),
                        (span(w.v, key_base, total)?, &keys),
                        (panel(target.ends, at, len, 4)?, &[len as u32]),
                        (a, &dim),
                    ],
                    &[],
                    len as u32 * HEADS,
                )?;
                a
            };
            self.project(&out_key, len, input, b)?;
            if side.is_some() && self.model.pair_mlp {
                // Q is dead after this attention tile. Keep its residual
                // there and place normalized MLP inputs in adjacent stripes.
                let residual = span(w.queries, stripe(at, side), len)?;
                self.stream(len, x, Some(b), gain(1)?, residual)?;
                self.stream(len, residual, None, gain(2)?, x)?;
                continue;
            }
            self.stream(len, x, Some(b), gain(1)?, c)?;
            self.stream(len, c, None, gain(2)?, a)?;
            self.mlp(
                &mlp,
                len,
                a,
                b,
                [
                    span(w.gate, 0, 3 * len)?,
                    span(w.up, 0, 3 * len)?,
                    span(w.hidden, 0, 3 * len)?,
                ],
            )?;
            self.stream(len, c, Some(b), gain(3)?, x)?;
        }
        Ok(())
    }

    fn mlp(
        &mut self,
        mlp: &str,
        len: usize,
        a: Span,
        b: Span,
        [gate, up, hidden]: [Span; 3],
    ) -> Result<()> {
        let gate_key = format!("{mlp}.gate_layer");
        let up_key = format!("{mlp}.proj");
        if self.variant.flow() {
            self.projects(len, a, [(&gate_key, gate), (&up_key, up)])?;
            self.counts.mlp += 1;
        } else {
            self.project(&gate_key, len, a, gate)?;
            self.project(&up_key, len, a, up)?;
        }
        self.mix(1, 0., len, FF, gate, up, hidden)?;
        self.project(&format!("{mlp}.out"), len, hidden, b)?;
        Ok(())
    }

    pub fn condition(
        &mut self,
        rows: &[f32],
        angles: &Angles,
        visible: &[usize],
    ) -> Result<Vec<Kv>> {
        let f = self.flow.unwrap();
        let w = &f.work;
        let n = visible.len();
        let ends = mask(n, 0, Some(visible))?;
        if rows.len() != n * D {
            return Err("invalid conditioning rows".into());
        }
        self.geometry(angles, &ends)?;
        self.put_rows(w.x, 0, rows)?;
        self.put_rows(w.time, 0, &dit::time_features(0.))?;
        self.time(0, 1)?;
        let mut cache = Vec::with_capacity(f.norm.len());
        for i in 0..f.norm.len() {
            self.owner
                .live
                .set_notes(format!("conditioning layer {}/{}", i + 1, f.norm.len()));
            self.layer(i, n, None, None)?;
            let (k, v) = if n <= BANK {
                self.copy_kv(i, n, true, 0)?;
                (vec![], vec![])
            } else {
                (self.read_rows(w.k, n, D)?, self.read_rows(w.v, n, D)?)
            };
            cache.push(Kv { rows: n, k, v });
        }
        Ok(cache)
    }

    pub fn start_target(
        &mut self,
        p: &Prefix,
        r: &Request,
        noise: &[f32],
        sigmas: &[f32],
    ) -> Result<()> {
        let f = self.flow.unwrap();
        let w = &f.work;
        let past = p.kv.first().ok_or("empty image prefix")?.rows;
        if p.kv.len() != f.norm.len()
            || p.kv.iter().any(|v| v.rows != past)
            || noise.len() != r.tokens() * Z
            || !(2..=201).contains(&sigmas.len())
        {
            return Err("inconsistent image target".into());
        }
        let ends = mask(r.tokens(), past, None)?;
        let angles = Angles::image(&dit::grid(p.frame, r.width / SCALE, r.height / SCALE));
        self.geometry(&angles, &ends)?;
        if f.attention.is_some() && matrix::Plan::new(r.tokens(), past + r.tokens()).is_some() {
            let ranges = [0u32.to_le_bytes(), ends[0].to_le_bytes()]
                .concat()
                .repeat(r.tokens());
            self.session
                .upload_range(f.lanes[self.lane].target.ends, (4 * TARGET) as u64, &ranges)
                .map_err(err)?;
        }
        if f.lanes.len() == 1 {
            let times = time_rows(&sigmas[..sigmas.len() - 1], 200)?;
            self.put_rows(w.time, 0, &times)?;
        }
        self.put_rows(f.lanes[self.lane].target.even, 0, noise)
    }

    pub fn denoise(
        &mut self,
        p: &Prefix,
        n: usize,
        step: usize,
        delta: f32,
        mut trace: Option<&mut Vec<u8>>,
    ) -> Result<()> {
        if self.marked.is_some() {
            self.release_programs()?;
        }
        if self.mod_row.is_none() {
            self.time(step, 1)?;
        }
        self.input_rows(n, step, None)?;
        self.programs.active = self.flow.is_some_and(|f| f.replay)
            && !self.programs.disabled
            && self.marked.is_none()
            && self.model.lanes == 1
            && self.mod_row.is_none()
            && p.kv.iter().all(|kv| kv.rows <= BANK);
        self.programs.begin_step(step);
        for (i, kv) in p.kv.iter().enumerate() {
            self.layer(i, n, Some(kv), None)?;
            if let Some(bytes) = trace.as_mut() {
                self.trace_row(0, bytes)?;
            }
        }
        self.programs.active = false;
        self.programs.layers_done();
        self.output_rows(n, step, delta, None)?;
        self.programs.step_done();
        Ok(())
    }

    fn trace_row(&mut self, at: usize, bytes: &mut Vec<u8>) -> Result<()> {
        bytes.extend(
            self.read_at(self.flow.unwrap().work.x, at, 1, D)?
                .into_iter()
                .flat_map(|v| crate::fp8::f32_to_bf16_rne(v).to_le_bytes()),
        );
        Ok(())
    }

    fn input_rows(&mut self, n: usize, step: usize, side: Option<Stripe>) -> Result<()> {
        let f = self.flow.unwrap();
        let w = &f.work;
        let src = f.lanes[self.lane].target.latents(step).0;
        for (at, len) in tiles(n) {
            self.project(
                "img_in",
                len,
                panel(src, at, len, LATENT)?,
                span(w.x, stripe(at, side), len)?,
            )?;
        }
        Ok(())
    }

    fn output_rows(
        &mut self,
        n: usize,
        step: usize,
        delta: f32,
        side: Option<Stripe>,
    ) -> Result<()> {
        let f = self.flow.unwrap();
        let w = &f.work;
        let (src, dst) = f.lanes[self.lane].target.latents(step);
        let gain = span(f.final_gain, self.mod_row.unwrap_or(0), 1)?;
        for (at, len) in tiles(n) {
            let a = span(w.a, 0, len)?;
            let velocity = panel(w.b, 0, len, LATENT)?;
            self.stream(len, span(w.x, stripe(at, side), len)?, None, gain, a)?;
            self.project("proj_out", len, a, velocity)?;
            self.mix(
                2,
                delta,
                len,
                Z,
                panel(src, at, len, LATENT)?,
                velocity,
                panel(dst, at, len, LATENT)?,
            )?;
        }
        Ok(())
    }

    pub fn finish_target(&mut self, n: usize, steps: usize) -> Result<Vec<f32>> {
        self.read_rows(
            self.flow.unwrap().lanes[self.lane].target.latents(steps).0,
            n,
            Z,
        )
    }
}

impl Target {
    // TODO(proof #1217): step i reads bank i mod 2 and writes the other, so the final read uses the step count.
    fn latents(&self, i: usize) -> (ResidentBuffer, ResidentBuffer) {
        if i % 2 == 0 {
            (self.even, self.odd)
        } else {
            (self.odd, self.even)
        }
    }
}

fn tiles(n: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..n).step_by(TILE).map(move |at| (at, (n - at).min(TILE)))
}

// TODO(proof #1217): every live view is a checked subspan, including short tails and padded MME rows.
fn panel(b: ResidentBuffer, at: usize, n: usize, bytes: u64) -> Result<Span> {
    b.span()
        .subspan(at as u64 * bytes, n as u64 * bytes)
        .map_err(err)
}

#[derive(Clone, Copy)]
struct Projection {
    matrix: Matrix,
    weight: Span,
    channel: Span,
    y: Span,
}

// TODO(proof #1217): only equal input shapes and formats share a pack. Each product and restore owns distinct output bytes.
// TODO(proof #1217): only three D-by-D products may split V, with disjoint destinations partitioning all rows and scales.
fn projection(
    bind: impl Fn(usize, &[(Span, &[u32])]) -> crate::engine::direct_graph::Result<Operation>,
    n: usize,
    [input, output, scales]: [Span; 3],
    x: Span,
    targets: &[Projection],
    value_tail: Option<Span>,
) -> crate::engine::direct_graph::Result<Vec<Node>> {
    let qkv = targets.len() == 3 && targets.iter().all(|p| p.matrix.k == D && p.matrix.n == D);
    let mlp = targets.len() == 1
        && matches!(
            (targets[0].matrix.k, targets[0].matrix.n),
            (D, FF) | (FF, D)
        );
    if n == 0
        || n > PAIR_ROWS
        || targets.is_empty()
        || (n > TILE && !mlp && !(qkv && value_tail.is_some()))
    {
        return Err("invalid projection tile".into());
    }
    if let Some(tail) = value_tail {
        if !qkv
            || tail.bytes() == 0
            || tail.bytes() % ROW != 0
            || tail.bytes() > PANEL
            || targets[2].y.bytes() > PANEL
            || tail.bytes() >= n as u64 * ROW
            || targets[2].y.bytes() != n as u64 * ROW - tail.bytes()
            || targets.iter().any(|p| p.y.overlaps(tail))
        {
            return Err("invalid image V split".into());
        }
    }
    let m = targets[0].matrix;
    let input = input.subspan(0, (n * m.pitch() * if m.fp8 { 1 } else { 2 }) as u64)?;
    let scales = scales.subspan(0, (n * 256) as u64)?;
    let count = n as u32;
    let pack = bind(
        3 + m.fp8 as usize,
        &[
            (x, &[m.k as u32, count]),
            (input, &[m.pitch() as u32, count]),
            (scales, &[64, count]),
        ],
    )?;
    let mut nodes = Vec::with_capacity(1 + 2 * targets.len() + usize::from(value_tail.is_some()));
    nodes.push(Node {
        op: pack,
        after: vec![],
    });
    let mut offset = 0;
    for (i, target) in targets.iter().enumerate() {
        let Projection {
            matrix,
            weight,
            channel,
            y,
        } = *target;
        if matrix.k != m.k || matrix.fp8 != m.fp8 || targets[..i].iter().any(|p| p.y.overlaps(y)) {
            return Err("incompatible shared image projections".into());
        }
        let m = matrix;
        let output = output.subspan(offset, (n * m.columns() * 2) as u64)?;
        offset += output.bytes();
        let channel = channel.subspan(0, (m.n * 4) as u64)?;
        nodes.push(direct::product(m, n, [input, weight, output])?);
        let mut restore =
            |start: usize, rows: usize, dst: Span| -> crate::engine::direct_graph::Result<()> {
                let stride = (m.columns() * 2) as u64;
                let count = rows as u32;
                let op = bind(
                    5,
                    &[
                        (
                            output.subspan(start as u64 * stride, rows as u64 * stride)?,
                            &[m.columns() as u32, count],
                        ),
                        (
                            scales.subspan(start as u64 * 256, rows as u64 * 256)?,
                            &[64, count],
                        ),
                        (channel, &[m.n as u32]),
                        (dst, &[m.n as u32, count]),
                    ],
                )?;
                nodes.push(Node { op, after: vec![] });
                Ok(())
            };
        if let Some(tail) = value_tail.filter(|_| i == 2) {
            let first = (y.bytes() / ROW) as usize;
            restore(0, first, y)?;
            restore(first, n - first, tail)?;
        } else {
            restore(0, n, y)?;
        }
    }
    Ok(nodes)
}

#[test]
fn flow_contracts_and_conditioning_bounds() {
    use crate::engine::direct_abi::host_table;
    use g2cf_exec::{
        arena::Arena,
        tpc::{Cache, KERNEL_BYTES},
    };
    let files = std::env::var_os("GAUDIUM_KERNELS")
        .map(|dir| TableTexts::load(&TABLE, Path::new(&dir)).unwrap());
    let code = host_table(&TABLE, files.as_ref()).unwrap();
    let mut a = Arena::hbm(0x1001_6000_8000_0000, 12 << 30).unwrap();
    let window = a.persistent(KERNEL_BYTES, KERNEL_BYTES).unwrap();
    for fp8 in [false, true] {
        for (n, k, w, count) in [
            (1, 256, D, 1),
            (2, 256, D, 1),
            (16, D, 4 * D, 1),
            (7, D, D, 1),
            (1, D, 4 * D, 1),
            (127, Z, D, 1),
            (128, D, Z, 1),
            (128, D, FF, 1),
            (128, FF, D, 1),
            (1, D, D, 3),
            (127, D, D, 3),
            (128, D, D, 3),
            (1, D, FF, 2),
            (127, D, FF, 2),
            (128, D, FF, 2),
        ] {
            let m = Matrix { n: w, k, fp8 };
            let mut owned = vec![window];
            let mut take = |bytes| {
                let span = a.persistent(bytes, 256).unwrap();
                owned.push(span);
                span
            };
            let x = take((n * k * 4) as u64);
            let buffers = [take(3 * PANEL), take(16 * PANEL), take(256 * TILE as u64)];
            let mut targets: Vec<_> = (0..count)
                .map(|_| Projection {
                    matrix: m,
                    weight: take(m.bytes()),
                    channel: take(4 * ROW),
                    y: take((n * w * 4) as u64),
                })
                .collect();
            let bind = |idx: usize,
                        views: &[(Span, &[u32])]|
             -> crate::engine::direct_graph::Result<Operation> {
                let tensors = views
                    .iter()
                    .map(|&(buf, dims)| Tensor::dense(buf, dims).unwrap())
                    .collect::<Vec<_>>();
                Ok(Operation::Tpc(code[idx].launch(
                    &owned,
                    window,
                    &tensors,
                    &[],
                    rows_space(n as u32),
                    Cache::Prefetch,
                )?))
            };
            let nodes = projection(bind, n, buffers, x, &targets, None).unwrap();
            let graph =
                g2cf_exec::packets::dag::Dag::with_data_dependencies(nodes, &owned).unwrap();
            assert_eq!(graph.len(), 1 + 2 * count);
            for i in 0..count {
                let product = 1 + 2 * i;
                assert_eq!(graph[product].after, [0]);
                assert!(graph[product + 1].after.contains(&product));
            }
            if count > 1 {
                let mut short = buffers;
                short[1] = buffers[1]
                    .subspan(0, (n * m.columns() * 2 * count - 256) as u64)
                    .unwrap();
                assert!(projection(bind, n, short, x, &targets, None).is_err());
                targets[1].matrix.fp8 = !fp8;
                assert!(projection(bind, n, buffers, x, &targets, None).is_err());
                targets[1].matrix = m;
                targets[1].y = targets[0].y;
                assert!(projection(bind, n, buffers, x, &targets, None).is_err());
            }
            assert_eq!(
                channel_bytes("transformer_blocks.0.attn.to_q.weight", m).unwrap(),
                if fp8 { (4 * w) as u64 } else { 0 }
            );
        }
    }
    assert_eq!(tiles(129).collect::<Vec<_>>(), [(0, 128), (128, 1)]);
    assert!(SIZES.iter().all(|s| s % 4096 == 0));
    let mut tensor = |dims: &[u32]| {
        let bytes = dims.iter().fold(4u64, |p, &d| p * d as u64);
        Tensor::dense(a.persistent(bytes, 256).unwrap(), dims).unwrap()
    };
    for n in [1, 127, 128] {
        let x = tensor(&[W, n]);
        let out = tensor(&[W, n]);
        let gain = tensor(&[W]);
        let head = tensor(&[H]);
        let cs = tensor(&[2 * H, n]);
        let ends = tensor(&[n]);
        let dim = [W, if n == 128 { KEYS as u32 } else { n + 8192 }];
        let (k, v) = (tensor(&dim), tensor(&dim));
        let bind = |index: usize, ts: &[Tensor], words: &[u32], points| {
            let mut owned = vec![window];
            for t in ts {
                if !owned.contains(&t.buffer) {
                    owned.push(t.buffer);
                }
            }
            code[index].launch(
                &owned,
                window,
                ts,
                words,
                rows_space(points),
                Cache::Prefetch,
            )
        };
        bind(6, &[x, x, out], &[0, 0], n).unwrap();
        let z = tensor(&[Z as u32, n]);
        let next = tensor(&[Z as u32, n]);
        bind(6, &[z, z, next], &[2, (-0.1f32).to_bits()], n).unwrap();
        assert!(bind(6, &[z, z, z], &[2, 0], n).is_err());
        assert!(bind(6, &[z, z, next], &[2, f32::NAN.to_bits()], n).is_err());
        bind(0, &[x, x, gain, out], &[0], n).unwrap();
        bind(0, &[x, x, gain, out], &[1], n).unwrap();
        assert!(bind(0, &[x, x, gain, out], &[2], n).is_err());
        bind(1, &[x, head, cs, out], &[], n * HEADS).unwrap();
        assert!(bind(1, &[x, head, cs, x], &[], n * HEADS).is_err());
        bind(2, &[x, k, v, ends, out], &[], n * HEADS).unwrap();
        assert!(bind(2, &[x, k, x, ends, out], &[], n * HEADS).is_err());
        assert!(bind(2, &[x, k, v, ends, out], &[], n).is_err());
    }
    assert_eq!(mask(4, 0, Some(&[1, 3, 3, 4])).unwrap(), [1, 3, 3, 4]);
    assert_eq!(mask(2, BANK, None).unwrap(), [2050, 2050]);
    assert!(mask(2, 0, Some(&[1, 3])).is_err());
    assert!(mask(2, 1, Some(&[1, 2])).is_err());
    assert!(mask(1, KEYS, None).is_err());
    assert!(check_keys(KEYS + 1).is_err());
    assert_eq!(budget(32, 1)[1], 2 << 30);
}

#[test]
fn base_and_turbo_batch_rows_match_individual_schedules() {
    use config::Schedule;
    for schedule in [
        Schedule::Dynamic {
            base: 0.5,
            slope: 0.0001,
            terminal: 0.02,
        },
        Schedule::Saved(vec![1., 0.98, 0.95, 0.92, 0.89, 0.84, 0.70, 0.41]),
    ] {
        let other_steps = if matches!(schedule, Schedule::Dynamic { .. }) {
            Some(12)
        } else {
            None
        };
        let a = schedule.grid(4096, None).unwrap();
        let b = schedule.grid(1024, other_steps).unwrap();
        let one_a = time_rows(&a[..a.len() - 1], 200).unwrap();
        let one_b = time_rows(&b[..b.len() - 1], 200).unwrap();
        for i in 0..b.len() - 1 {
            let rows = time_rows(&[b[i], a[i]], 2).unwrap();
            assert_eq!(rows[..256], one_b[256 * i..256 * (i + 1)]);
            assert_eq!(rows[256..], one_a[256 * i..256 * (i + 1)]);
        }
    }
    assert!(time_rows(&[], 2).is_err());
    assert!(time_rows(&[1., 0.5, 0.25], 2).is_err());
}
