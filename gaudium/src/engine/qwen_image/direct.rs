//! The card session of an image load, and its matrix products.
//!
//! One stock Direct-SCAL owner per load. Projection and flow panels, KV
//! banks and the optional reference tower are all charged before open.
use super::super::{
    direct_close, direct_dense,
    direct_graph::Take,
    direct_hbm, direct_load,
    direct_owner::{self, Owner},
    direct_trace,
    direct_vit::{
        qwen_vl::{self, QwenVision},
        DirectVit, Tower,
    },
    mem_report::MemReport,
    shared::lease::Lease,
};
use super::*;
use crate::{
    fp8::{bf16_to_f32, f32_to_bf16_rne, quantize_rows_bf16},
    decisions::HbmCat,
};
use g2cf_exec::{
    arena::Span,
    packets::dag::{Node, Operation},
    runtime::dag::{DagBinder, DagSession, PreparedDag, ResidentBuffer},
    tpc::{Coefficients, H6_VERSION},
};
use std::{
    collections::BTreeMap,
    sync::atomic::{AtomicBool, Ordering},
};
use weights::Matrix;
mod lanes;
#[cfg(test)]
pub(crate) use lanes::host;
pub(crate) use lanes::ImageJob;

pub(super) const TILE: usize = 1024;
pub(super) const PANEL: u64 = (TILE * 4 * D * 2) as u64;

pub(super) struct Resident {
    pub buf: ResidentBuffer,
    pub channel: Option<Span>,
    scale: Vec<f32>,
}

pub(super) struct Device<'a> {
    pub(super) marked: Option<direct_trace::Marked>,
    pub(super) programs: direct_flow::Programs,
    pub lane: usize,
    pub mod_row: Option<usize>,
    pub variant: rapid::Variant,
    pub counts: rapid::Counts,
    pub model: &'a Model,
    pub owner: &'a Owner,
    pub session: &'a mut DagSession,
    pub cancelled: &'a (dyn Fn() -> bool + Sync),
    pub input: ResidentBuffer,
    pub output: ResidentBuffer,
    pub weights: &'a BTreeMap<String, Resident>,
    pub flow: Option<&'a direct_flow::Flow<'a>>,
}

// TODO(proof #1217): each upload initializes one complete padded tile and exactly the scales read by its product.
fn check_tile(m: Matrix, rows: usize, bytes: usize, scales: usize) -> Result<()> {
    if !(1..=TILE).contains(&rows)
        || bytes != rows * m.pitch() * if m.fp8 { 1 } else { 2 }
        || bytes as u64 > PANEL
        || scales != if m.fp8 { rows } else { 0 }
    {
        return Err("invalid packed image tile".into());
    }
    Ok(())
}

// TODO(proof #1217): every product fits both scratch panels and uses exactly its admitted weight span.
pub(super) fn product(m: Matrix, rows: usize, spans: [Span; 3]) -> Result<Node> {
    if rows == 0
        || rows > TILE
        || spans[0].bytes() < (rows * m.pitch() * if m.fp8 { 1 } else { 2 }) as u64
        || spans[2].bytes() < (rows * m.columns() * 2) as u64
        || spans[1].bytes() != m.bytes()
        || spans[0].overlaps(spans[2])
        || spans[1].overlaps(spans[2])
        || spans[0].overlaps(spans[1])
    {
        return Err("invalid image projection views".into());
    }
    let f = if m.fp8 {
        direct_dense::fp8_nk
    } else {
        direct_dense::bf16_nk
    };
    let gemm = f(rows as u32, m.pitch() as u32, m.columns() as u32, spans)
        .map_err(|e| format!("image projection {m:?}: {e:?}"))?;
    Ok(Node {
        op: Operation::Gemm(gemm),
        after: vec![],
    })
}

// The binder must know the signalling mode before it stages a TPC pack.
// All image products use dense HBM operands. Only whole panels can exceed
// the ordinary walk's column limit. Compare against the SDK in the bind test.
// TODO(proof #1217): every wide panel, including a paired flow projection, gets stock tiled signalling.
fn tiled(rows: usize, m: Matrix) -> bool {
    rows.is_multiple_of(256) && m.columns() > direct_dense::ROUTED_COLUMNS as usize
}

pub(super) fn prepare_projection(
    session: &mut DagSession,
    rows: usize,
    mut matrices: impl Iterator<Item = Matrix>,
    pages: Option<&direct_flow::Pages>,
    build: impl FnOnce(&DagBinder<'_>) -> crate::engine::direct_graph::Result<Vec<Node>>,
) -> Result<PreparedDag> {
    let wide = matrices.any(|m| tiled(rows, m));
    let bind = |b: &DagBinder<'_>| {
        let nodes = build(b)?;
        let nodes = if wide {
            b.with_tiled_dependencies(nodes)?
        } else {
            b.with_data_dependencies(nodes)?
        };
        if let Some(pages) = pages {
            pages.check(&nodes)?;
        }
        Ok(nodes)
    };
    if wide {
        session.prepare_tiled_windows(bind)
    } else {
        session.prepare(bind)
    }
    .map_err(err)
}

/// How one prepared program runs and is released, and what its caller learns. `Device` does it on
/// the card. The host tests have a device without one, so that they take the same way.
trait Dispatch {
    type Program;
    /// The last look before the program starts: not cancelled, and the card is still ours.
    fn ready(&self) -> Result<()>;
    fn execute(&mut self, kind: &str, program: &Self::Program) -> Result<()>;
    fn release(&mut self, program: Self::Program) -> Result<()>;

    // TODO(proof #1217): a program is released exactly once, whether it ran or not.
    fn run_released(&mut self, kind: &str, program: Self::Program) -> Result<()> {
        let run = self.ready().and_then(|()| self.execute(kind, &program));
        // A failed release must end the whole session even when a client
        // cancelled between preparation and dispatch.
        self.release(program).and(run)
    }

    fn run_projection(&mut self, place: &Tile, program: Self::Program) -> Result<()> {
        self.run_released("host projection", program)
            .map_err(|e| place.failed(e))
    }
}

/// The rows of one host projection, to name in an error.
struct Tile<'a> {
    key: &'a str,
    first: u32,
    count: usize,
}

impl Tile<'_> {
    // TODO(proof #1217): a cancellation leaves every context unchanged, so its callers still know it.
    fn failed(&self, e: String) -> String {
        if e == CANCELLED {
            return e;
        }
        let Self { key, first, count } = self;
        format!("image projection {key} at {first}+{count}: {e}")
    }
}

impl Dispatch for Device<'_> {
    type Program = g2cf_exec::runtime::dag::PreparedDag;
    fn ready(&self) -> Result<()> {
        self.check()
    }
    fn execute(&mut self, kind: &str, program: &Self::Program) -> Result<()> {
        match &mut self.marked {
            Some(marked) => marked
                .run_checked(self.session, kind, program)
                .map_err(err),
            None => direct_trace::run_drained(self.session, &[program]).map_err(err),
        }
    }
    fn release(&mut self, program: Self::Program) -> Result<()> {
        self.session.release(program).map_err(err)
    }
}

impl Device<'_> {
    pub fn check(&self) -> Result<()> {
        if (self.cancelled)() {
            return Err(CANCELLED.into());
        }
        self.owner.lease.before_program()
    }
    pub fn run(&mut self, kind: &str, program: g2cf_exec::runtime::dag::PreparedDag) -> Result<()> {
        self.run_released(kind, program)
    }
    pub fn linear(&mut self, key: &str, x: &[f32]) -> Result<Vec<f32>> {
        let key = format!("{key}.weight");
        let m = *self
            .model
            .weights
            .matrices
            .get(&key)
            .ok_or_else(|| format!("unplanned {key}"))?;
        if x.is_empty() || !x.len().is_multiple_of(m.k) {
            return Err(format!("wrong input size for {key}"));
        }
        self.linear_tiles(&key, m, x.len() / m.k, |first, count| {
            let mut input = vec![0u16; count * m.pitch()];
            for (a, b) in input
                .chunks_mut(m.pitch())
                .zip(x[first * m.k..].chunks_exact(m.k))
            {
                for (v, &x) in a.iter_mut().zip(b) {
                    *v = f32_to_bf16_rne(x)
                }
            }
            if m.fp8 {
                let (bytes, scales, _) = quantize_rows_bf16(&input, count, m.pitch(), threads())?;
                Ok((bytes, scales))
            } else {
                Ok((
                    input.into_iter().flat_map(u16::to_le_bytes).collect(),
                    vec![],
                ))
            }
        })
    }

    pub fn convolution(
        &mut self,
        key: &str,
        rows: usize,
        width: usize,
        pack: impl Fn(usize, usize, usize) -> Result<Vec<u8>>,
    ) -> Result<Vec<f32>> {
        let key = format!("{key}.weight");
        let m = *self
            .model
            .weights
            .matrices
            .get(&key)
            .ok_or_else(|| format!("unplanned {key}"))?;
        if m.fp8 || m.k != width || rows == 0 || rows > TILE {
            return Err(format!("invalid BF16 patch shape for {key}"));
        }
        self.linear_tiles(&key, m, rows, |first, count| {
            Ok((pack(first, count, m.pitch())?, vec![]))
        })
    }

    fn linear_tiles(
        &mut self,
        key: &str,
        m: Matrix,
        rows: usize,
        pack: impl Fn(usize, usize) -> Result<(Vec<u8>, Vec<f32>)>,
    ) -> Result<Vec<f32>> {
        let w = &self.weights[key];
        let mut y = Vec::with_capacity(rows * m.n);
        for (first, count) in direct_dense::row_blocks(rows.try_into().map_err(err)?) {
            self.check()?;
            let count = count as usize;
            let t = std::time::Instant::now();
            let (bytes, scales) = pack(first as usize, count)?;
            self.counts.vae_pack_us += t.elapsed().as_micros();
            check_tile(m, count, bytes.len(), scales.len())?;
            let t = std::time::Instant::now();
            self.session
                .upload_range(self.input, 0, &bytes)
                .map_err(err)?;
            self.counts.vae_upload_us += t.elapsed().as_micros();
            drop(bytes);
            let node = product(
                m,
                count,
                [self.input.span(), w.buf.span(), self.output.span()],
            )?;
            let place = Tile { key, first, count };
            let t = std::time::Instant::now();
            let program = prepare_projection(self.session, count, std::iter::once(m), None, |_| {
                Ok(vec![node])
            })
            .map_err(|e| place.failed(e))?;
            self.counts.vae_prepare_us += t.elapsed().as_micros();
            let t = std::time::Instant::now();
            self.run_projection(&place, program)?;
            self.counts.vae_run_us += t.elapsed().as_micros();
            let t = std::time::Instant::now();
            let raw = self
                .session
                .download_range(self.output, 0, (count * m.columns() * 2) as u64)
                .map_err(err)?;
            self.counts.vae_download_us += t.elapsed().as_micros();
            for (i, row) in raw.chunks_exact(2 * m.columns()).enumerate() {
                for (j, b) in weights::bf16(row).take(m.n).enumerate() {
                    let value = bf16_to_f32(b) * if m.fp8 { w.scale[j] * scales[i] } else { 1. };
                    if !value.is_finite() {
                        return Err(format!("nonfinite output from {key}"));
                    }
                    y.push(value)
                }
            }
        }
        Ok(y)
    }
}

// TODO(proof #1217): the DiT channel vectors fill one buffer exactly, with every start aligned for both upload and tensor use.
fn channel_total(matrices: &BTreeMap<String, Matrix>) -> Result<u64> {
    matrices.iter().try_fold(0u64, |total, (key, &m)| {
        let bytes = direct_flow::channel_bytes(key, m)?;
        total
            .checked_add(bytes)
            .ok_or_else(|| "image scale size overflow".into())
    })
}

#[test]
fn channel_vectors_partition_one_buffer() {
    use g2cf_exec::arena::Arena;
    let projection = |n| Matrix { n, k: D, fp8: true };
    let mut matrices = BTreeMap::from([
        ("model.text.weight".into(), projection(D)),
        ("proj_out.weight".into(), projection(Z)),
        ("img_in.weight".into(), projection(D)),
        (
            "transformer_blocks.0.x.weight".into(),
            Matrix {
                n: FF,
                k: D,
                fp8: false,
            },
        ),
    ]);
    let total = channel_total(&matrices).unwrap();
    assert_eq!(total, 4 * (D + Z) as u64);
    let mut a = Arena::hbm(0x1001_6000_8000_0000, 1 << 20).unwrap();
    let mut cursor = Take {
        from: a.persistent(total, 256).unwrap(),
        used: 0,
    };
    let a = cursor.take(D as u32, 1, 4).unwrap();
    let b = cursor.take(Z as u32, 1, 4).unwrap();
    assert!(!a.overlaps(b) && b.address().is_multiple_of(256));
    assert_eq!(cursor.used, total);
    assert!(cursor.take(1, 1, 4).is_err());
    for invalid in [1, usize::MAX] {
        matrices.insert("proj_out.weight".into(), projection(invalid));
        assert!(channel_total(&matrices).is_err());
    }
}

// TODO(proof #1217): upload and inference use exactly the matrices, panels and optional tower charged here.
fn plan(
    matrices: &BTreeMap<String, Matrix>,
    tower: Option<&Tower>,
    flow_layers: usize,
    lanes: usize,
) -> Result<(MemReport, u64)> {
    let mut report = MemReport::new();
    for (name, m) in matrices {
        report.add(
            HbmCat::CatWeights,
            if name.starts_with("model.") {
                "text"
            } else if name.starts_with("decoder.")
                || name.starts_with("encoder.")
                || name.contains("quant_conv")
            {
                "vae"
            } else {
                "transformer"
            },
            name,
            m.bytes(),
        );
    }
    if flow_layers > 0 {
        let channels = channel_total(matrices)?;
        report.add(HbmCat::CatWeights, "flow", "FP8 channel scales", channels);
    }
    report.add(HbmCat::CatScratch, "projection", "panels", 2 * PANEL);
    if flow_layers > 0 {
        let [panels, bank, norm] = direct_flow::budget(flow_layers, lanes);
        report.add(
            HbmCat::CatScratch,
            "flow",
            "attention and stream panels",
            panels,
        );
        report.add(HbmCat::CatKv, "flow", "conditioning bank", bank);
        report.add(HbmCat::CatWeights, "flow", "head norms", norm);
    }
    if let Some(t) = tower {
        let [weights, scratch] = DirectVit::hbm_split(t).map_err(err)?;
        report.add(HbmCat::CatWeights, "vision", "tower", weights);
        report.add(HbmCat::CatScratch, "vision", "workspace", scratch);
    }
    let arena = report.total_bytes().next_multiple_of(4096);
    Ok((crate::engine::shared::session_size::stock_report(report, arena)?.0, arena))
}

impl Model {
    pub(super) fn report(&self, tower: Option<&Tower>, flow: bool) -> Result<(MemReport, u64)> {
        plan(
            &self.weights.matrices,
            tower,
            if flow { self.config.layers } else { 0 },
            self.lanes,
        )
    }

    fn edit_files(tower: &Tower, kernels: &Path) -> Result<Vec<u8>> {
        if kernels.as_os_str().is_empty() {
            return Err("image editing requires --kernels or GAUDIUM_KERNELS".into());
        }
        DirectVit::preflight(tower, kernels).map_err(err)?;
        let path = crate::engine::direct_target::default_h6().ok_or("image editing requires GAUDIUM_H6")?;
        let path = crate::engine::direct_target::h6_file(path).map_err(err)?;
        direct_load::load_h6(&path).map_err(err)
    }

    fn tower(&self) -> Result<Tower> {
        let v = &self.config.vision;
        qwen_vl::tower(v, super::REFERENCE_PIXELS / (v.patch * v.patch))
    }
    fn texts(&self, kernels: &Path) -> Result<Option<direct_flow::Files>> {
        let matrix = direct_flow::matrix_enabled(
            self.weights.precision,
            self.lanes,
            std::env::var_os("GAUDIUM_IMAGE_F32_ATTENTION").as_deref(),
        )?;
        let replay = direct_flow::replay_enabled(
            self.lanes,
            std::env::var_os("GAUDIUM_IMAGE_REPLAY").as_deref(),
        )?;
        if kernels.as_os_str().is_empty() {
            return Ok(None);
        }
        crate::engine::direct_abi::TableTexts::load(direct_flow::table(matrix), kernels)
            .map(|texts| {
                Some(direct_flow::Files {
                    texts,
                    matrix,
                    replay,
                })
            })
            .map_err(err)
    }
    pub(crate) fn with_lanes(
        mut self,
        lanes: u64,
        kernels: &Path,
        [qkv, mlp]: [Option<&std::ffi::OsStr>; 2],
    ) -> Result<Self> {
        self.lanes = lanes::count(lanes, !kernels.as_os_str().is_empty())?;
        self.pair_qkv = lanes::pair_enabled(self.lanes, qkv)?;
        self.pair_mlp = lanes::pair_enabled(self.lanes, mlp)?;
        Ok(self)
    }

    pub(crate) fn validate_files(&self, kernels: &Path, edits: bool) -> Result<()> {
        let tower = edits.then(|| self.tower()).transpose()?;
        let texts = self.texts(kernels)?;
        self.report(tower.as_ref(), texts.is_some())?;
        if let Some(t) = tower {
            Self::edit_files(&t, kernels)?;
        }
        Ok(())
    }
    fn scale_bytes(&self) -> u64 {
        self.weights
            .matrices
            .values()
            .filter(|m| m.fp8)
            .map(|m| m.n as u64 * 4)
            .sum()
    }

    pub(crate) fn prepare(&self, r: &Request) -> Result<Prepared> {
        let sigmas = self.config.schedule.grid(r.tokens(), r.steps)?;
        let prompt = dit::Prompt::new(self, r)?;
        let host = prompt.host_bytes(self.config.layers, r)?;
        crate::hostmem::check_load(&[crate::hostmem::Stage {
            what: "image pipeline",
            keeps: host,
            scratch: 2 << 30,
        }])?;
        Ok(Prepared {
            sigmas,
            prompt,
            host,
        })
    }
    pub(crate) fn generate(
        &self,
        r: &Request,
        kernels: &Path,
        failed: &AtomicBool,
        cancel: &(dyn Fn() -> bool + Sync),
        progress: impl FnMut(usize, usize, Option<Observation>) -> Result<()>,
    ) -> Result<Vec<u8>> {
        let prepared = self.prepare(r)?;
        self.with_resident(
            kernels,
            !r.images.is_empty(),
            failed,
            None,
            cancel,
            |session| session.render(r, prepared, cancel, progress),
        )
    }

    // The opener, reporter and all device handles stay on this thread until close.
    pub(crate) fn with_resident<T>(
        &self,
        kernels: &Path,
        edits: bool,
        failed: &AtomicBool,
        grant: direct_owner::Grant<'_>,
        cancel: &(dyn Fn() -> bool + Sync),
        serve: impl FnOnce(&mut ResidentSession<'_>) -> Result<T>,
    ) -> Result<T> {
        let tower = edits.then(|| self.tower()).transpose()?;
        let texts = self.texts(kernels)?;
        let (report, arena) = self.report(tower.as_ref(), texts.is_some())?;
        let h6 = tower
            .as_ref()
            .map(|t| Self::edit_files(t, kernels))
            .transpose()?;
        let coeffs = h6
            .as_ref()
            .map(|v| Coefficients::verify(H6_VERSION, v))
            .transpose()
            .map_err(err)?;
        if cancel() || failed.load(Ordering::Acquire) {
            return Err("image open cancelled or disabled".into());
        }
        // Preloading via /models/load also pays the packing and retained scale costs.
        crate::hostmem::check_load(&[crate::hostmem::Stage {
            what: "image weight upload",
            keeps: self.scale_bytes(),
            scratch: 2 << 30,
        }])?;
        self.weights.unchanged()?;
        // The listener holds its own ticket. A standalone process uses its environment grant.
        let lease = match grant {
            Some((name, dir)) => Lease::acquire_at(Some(std::process::id()), name.to_owned(), dir)?,
            None => direct_owner::acquire(None)?,
        };
        let owner = Owner::with_lease(&self.root, 1, &report, lease)?;
        let config = direct_owner::stock_config(arena)?;
        owner.lease.before_program()?;
        // TODO(proof #1217): a failed open or unconfirmed drain forbids a second open on any alias.
        let poison = |_: &String| failed.store(true, Ordering::Release);
        let opened = DagSession::open_stock_sram(config)
            .map_err(err)
            .inspect_err(poison)?;
        let mut session = direct_hbm::on_its_card(opened).inspect_err(poison)?;
        let live = &owner.live;

        let result = (|| {
            owner.lease.verify()?;
            direct_trace::configure_sob_audit(&mut session).map_err(err)?;
            if let Some(c) = coeffs {
                session.install_h6(&c).map_err(err)?;
            }
            let check = || {
                if cancel() {
                    return Err("cancelled during image load".into());
                }
                owner.lease.before_program()
            };
            let mut upload = live.weight_upload();
            let mut weights = BTreeMap::new();
            let total = if texts.as_ref().is_some_and(|t| t.replay) {
                channel_total(&self.weights.matrices)?
            } else {
                0
            };
            let channels = (total != 0)
                .then(|| session.alloc_hbm_aligned(total, 256))
                .transpose()
                .map_err(err)?;
            let mut cursor = channels.map(|b| Take {
                from: b.span(),
                used: 0,
            });
            for (idx, (key, &m)) in self.weights.matrices.iter().enumerate() {
                check()?;
                live.set_notes(format!(
                    "upload {}/{} {key}",
                    idx + 1,
                    self.weights.matrices.len()
                ));
                let (bytes, scale) = self.weights.pack(key, m)?;
                let buf = session.alloc_hbm_aligned(m.bytes(), 256).map_err(err)?;
                for (i, part) in bytes.chunks(direct_load::UPLOAD_CHUNK).enumerate() {
                    check()?;
                    session
                        .upload_range(buf, (i * direct_load::UPLOAD_CHUNK) as u64, part)
                        .map_err(err)?;
                    upload.completed(part.len());
                }
                let bytes = direct_flow::channel_bytes(key, m)?;
                let channel = if texts.is_some() && bytes != 0 {
                    let (dst, offset, view) =
                        if let (Some(dst), Some(c)) = (channels, cursor.as_mut()) {
                            let offset = c.used;
                            let view = c
                                .take(u32::try_from(m.n).map_err(err)?, 1, 4)
                                .map_err(err)?;
                            (dst, offset, view)
                        } else {
                            let dst = session.alloc_hbm_aligned(bytes, 256).map_err(err)?;
                            (dst, 0, dst.span())
                        };
                    let data = crate::engine::rope::row_bytes(&scale);
                    if data.len() as u64 != bytes {
                        return Err("wrong DiT scale count".into());
                    }
                    session.upload_range(dst, offset, &data).map_err(err)?;
                    upload.completed(data.len());
                    Some(view)
                } else {
                    None
                };
                weights.insert(
                    key.clone(),
                    Resident {
                        buf,
                        scale,
                        channel,
                    },
                );
            }
            if cursor.is_some_and(|c| c.used != total) {
                return Err("incomplete image scale upload".into());
            }
            let input = session.alloc_hbm_aligned(PANEL, 256).map_err(err)?;
            let output = session.alloc_hbm_aligned(PANEL, 256).map_err(err)?;
            drop(upload);
            let flow = texts
                .as_ref()
                .map(|files| direct_flow::Flow::load(&mut session, self, files, check))
                .transpose()?;
            let vision = if let Some(tower) = tower {
                check()?;
                live.set_notes("loading reference encoder");
                Some(
                    QwenVision::load(
                        &mut session,
                        kernels,
                        &self.weights.text,
                        &self.config.vision,
                        tower,
                        None,
                    )
                    .map_err(err)?,
                )
            } else {
                None
            };
            live.set_phase("idle", "image weights resident");
            let result = check().and_then(|_| {
                serve(&mut ResidentSession {
                    model: self,
                    owner: &owner,
                    session: &mut session,
                    input,
                    output,
                    weights,
                    flow,
                    vision: vision.as_ref(),
                    cached: (0..self.lanes).map(|_| None).collect(),
                    screen: None,
                })
            });
            let released = vision.map_or(Ok(()), |v| v.release(&mut session));
            direct_close::both(result, released).map_err(err)
        })();
        live.set_phase("unloading", "draining image session");
        let close = session.close();
        if close.is_err() {
            failed.store(true, Ordering::Release);
        }
        direct_owner::finish_command(result.as_ref().map(|_| ()).map_err(Clone::clone), close)?;
        result
    }
}

pub(crate) struct Prepared {
    host: u64,
    sigmas: Vec<f32>,
    prompt: dit::Prompt,
}

impl Prepared {
    pub(crate) fn steps(&self) -> usize {
        self.sigmas.len() - 1
    }
}

// Ownership by one immutable model load scopes this key to the checkpoint,
// resolved precision, layout, alias and kernel version. Nothing survives close.
#[derive(PartialEq, Eq)]
struct Key {
    ids: Vec<i32>,
    rgba: bool,
    // TODO(proof #1217): prefix reuse requires identical ordered input bytes and resized grids.
    references: Vec<([u8; 48], usize, usize)>,
}
impl Key {
    fn new(ids: &[i32], r: &Request) -> Self {
        Self {
            ids: ids.to_vec(),
            rgba: r.rgba,
            references: r.images.iter().map(|i| (i.digest, i.w, i.h)).collect(),
        }
    }
}

pub(crate) struct ResidentSession<'a> {
    model: &'a Model,
    owner: &'a Owner,
    session: &'a mut DagSession,
    input: ResidentBuffer,
    output: ResidentBuffer,
    weights: BTreeMap<String, Resident>,
    flow: Option<direct_flow::Flow<'a>>,
    vision: Option<&'a QwenVision>,
    cached: Vec<Option<(Key, dit::Prefix)>>,
    pub(super) screen: Option<rapid::Sample>,
}
impl ResidentSession<'_> {
    fn device<'a>(
        &'a mut self,
        lane: usize,
        cancel: &'a (dyn Fn() -> bool + Sync),
    ) -> (
        Device<'a>,
        &'a mut [Option<(Key, dit::Prefix)>],
        &'a mut Option<rapid::Sample>,
    ) {
        let dev = Device {
            marked: None,
            programs: direct_flow::Programs::default(),
            lane,
            mod_row: None,
            counts: rapid::Counts::default(),
            variant: self
                .screen
                .as_ref()
                .map_or(rapid::Variant::Control, |s| s.variant),
            model: self.model,
            owner: self.owner,
            session: self.session,
            cancelled: cancel,
            input: self.input,
            output: self.output,
            weights: &self.weights,
            flow: self.flow.as_ref(),
        };
        (dev, &mut self.cached, &mut self.screen)
    }

    pub(crate) fn render(
        &mut self,
        r: &Request,
        prepared: Prepared,
        cancel: &(dyn Fn() -> bool + Sync),
        mut progress: impl FnMut(usize, usize, Option<Observation>) -> Result<()>,
    ) -> Result<Vec<u8>> {
        let Prepared { sigmas, prompt, .. } = prepared;
        let live = &self.owner.live;
        if self.model.lanes != 1 {
            return Err("use image lane scheduler".into());
        }
        let vision = self.vision;
        let (mut dev, caches, screen) = self.device(0, cancel);
        let cached = &mut caches[0];
        dev.check()?;
        // A timed replay must include the complete conditioning pass, including edits.
        if screen.is_some() {
            *cached = None;
        }
        live.begin_request(prompt.ids.len() as u64, "flow", "encoding image prompt");
        let result = (|| {
            let prefix = dev.condition_prompt(vision, cached, &prompt, r)?;
            if let Some(s) = screen.as_mut() {
                s.conditioned();
            }
            let mut latent = dit::noise(r.seed, r.tokens() * Z);
            if dev.flow.is_some() {
                dev.start_target(prefix, r, &latent, &sigmas)?;
            }
            for (step, pair) in sigmas.windows(2).enumerate() {
                live.set_phase(
                    "decode",
                    format!("denoising {}/{}", step + 1, sigmas.len() - 1),
                );
                let mut sample = dev.sample();
                let trace = sample.as_mut().map(|(_, b)| b);
                let delta = pair[1] - pair[0];
                if dev.flow.is_some() {
                    dev.marked = direct_trace::mark_step();
                    dev.denoise(prefix, r.tokens(), step, delta, trace)?;
                    if let Some(marked) = dev.marked.take() {
                        marked.finish("image denoise");
                    }
                } else {
                    let velocity = prefix.velocity(&mut dev, r, &latent, pair[0], trace)?;
                    for (x, v) in latent.iter_mut().zip(velocity) {
                        *x += delta * v;
                    }
                }
                if let Some(s) = screen.as_mut() {
                    s.step();
                }
                live.step(1, 0, 0);
                let observation = dev.observation(sample);
                progress(step + 1, sigmas.len() - 1, observation)?;
            }
            dev.programs.report();
            dev.release_programs()?;
            live.set_phase("decode", "decoding RGBA");
            dev.check()?;
            if dev.flow.is_some() {
                latent = dev.finish_target(r.tokens(), sigmas.len() - 1)?;
            }
            if let Some(s) = screen.as_mut() {
                s.decoding(&latent);
            }
            let png = vae::decode(&mut dev, r, latent)?;
            if let Some(s) = screen.as_mut() {
                s.counts = dev.counts;
            }
            dev.check()?;
            Ok(png)
        })();
        dev.programs.report_unfinished();
        let released = dev.release_programs();
        end_render(live, released, result)
    }
}

/// Reports how a render ended. It has no way to ask whether its request was stopped since.
fn end_render<T>(
    live: &crate::live_report::LiveReporter,
    released: Result<()>,
    result: Result<T>,
) -> Result<T> {
    let result = released.and(result);
    live.end_request_with(outcome(&result));
    live.set_phase("idle", "image weights resident");
    result
}

type Sample = (std::time::Instant, Vec<u8>);
impl Device<'_> {
    fn condition_prompt<'a>(
        &mut self,
        vision: Option<&QwenVision>,
        cached: &'a mut Option<(Key, dit::Prefix)>,
        prompt: &dit::Prompt,
        r: &Request,
    ) -> Result<&'a dit::Prefix> {
        let key = Key::new(&prompt.ids, r);
        let live = &self.owner.live;
        // TODO(proof #1217): invalidate before any bank write and publish only a complete prefix of this exact key.
        if cached.as_ref().is_some_and(|(old, _)| old == &key) {
            live.set_cached(prompt.ids.len() as u64);
        } else {
            *cached = None;
            let visual = if r.images.is_empty() {
                vec![]
            } else {
                let refs = r.images.iter().map(|i| &i.patches).collect::<Vec<_>>();
                vision
                    .ok_or("reference encoder not loaded")?
                    .encode(self.session, None, &refs, self.cancelled)
                    .map_err(|e| format!("reference encoder: {e}"))?
                    .ok_or(CANCELLED)?
            };
            let prefix = prompt.encode(self, r, &visual)?;
            self.check()?;
            *cached = Some((key, prefix));
            live.prefill_progress(prompt.ids.len() as u64);
        }
        Ok(&cached.as_ref().unwrap().1)
    }
    fn sample(&self) -> Option<Sample> {
        (crate::nic::options::get().observatory && crate::observatory::is_watched()).then(|| {
            (
                std::time::Instant::now(),
                Vec::with_capacity(self.model.config.layers * D * 2),
            )
        })
    }
    fn observation(&self, sample: Option<Sample>) -> Option<Observation> {
        sample.map(|(start, raw)| Observation {
            elapsed: start.elapsed(),
            first_row: raw,
            layers: self.model.config.layers,
        })
    }
}

#[test]
fn projection_dag() {
    use g2cf_exec::arena::Arena;
    for fp8 in [false, true] {
        let mut a = Arena::hbm(0x1001_6000_8000_0000, 1 << 30).unwrap();
        let i = a.persistent(PANEL, 256).unwrap();
        let o = a.persistent(PANEL, 256).unwrap();
        let short = a.persistent(128, 256).unwrap();
        for (n, k) in [(D, Z), (Z, D), (4 * D, D), (D, FF), (1152, 1152 * 9)] {
            let m = Matrix { n, k, fp8 };
            let w = a.persistent(m.bytes(), 256).unwrap();
            for count in [1, 127, 256, 1024] {
                let node = product(m, count, [i, w, o]).unwrap();
                g2cf_exec::packets::dag::Dag::with_data_dependencies(vec![node], &[i, w, o])
                    .unwrap();
            }
            assert!(product(m, 256, [short, w, o]).is_err());
            assert!(product(m, 256, [i, w, short]).is_err());
            assert!(product(m, 1, [i, w, i]).is_err());
            let (report, arena) =
                plan(&BTreeMap::from([("img_in.weight".into(), m)]), None, 0, 1).unwrap();
            assert_eq!(arena, m.bytes() + 2 * PANEL);
            assert_eq!(report.total_bytes(), arena + crate::engine::shared::session_size::STOCK_RESERVE);
            assert!(product(m, 1025, [i, w, o]).is_err());
        }
    }
}

#[test]
fn conditioning_is_scoped_to_exact_inputs() {
    let mut r = Request::new("red".into(), "32x32", 1, None, false).unwrap();
    let key = Key::new(&[10, 20], &r);
    r.seed = 77;
    r.steps = Some(12);
    r.width = 64;
    assert!(key == Key::new(&[10, 20], &r));
    assert!(key != Key::new(&[20, 10], &r));
    r.rgba = true;
    assert!(key != Key::new(&[10, 20], &r));
    let no_refs = Key::new(&[10, 20], &r);
    let reference = |bytes: &[u8]| Reference {
        digest: g2cf_proto::crypto::sha384(bytes),
        patches: PreparedImage {
            src_width: 32,
            src_height: 32,
            width: 32,
            height: 32,
            grid_h: 2,
            grid_w: 2,
            row_len: 1,
            merge: 2,
            pixels: vec![0; 4],
        },
        rgba: vec![],
        w: 32,
        h: 32,
    };
    r.images = vec![reference(b"first"), reference(b"second")];
    let both = Key::new(&[10, 20], &r);
    assert!(both != no_refs);
    r.images[0].w = 64;
    let landscape = Key::new(&[10, 20], &r);
    r.images[0].w = 32;
    r.images[0].h = 64;
    let portrait = Key::new(&[10, 20], &r);
    assert!(both != landscape && both != portrait && landscape != portrait);
    r.images[0].h = 32;
    r.images.reverse();
    assert!(both != Key::new(&[10, 20], &r));
    r.images = vec![reference(b"first"), reference(b"third")];
    assert!(both != Key::new(&[10, 20], &r));
    let (_, arena) = plan(&BTreeMap::new(), None, 32, 1).unwrap();
    assert_eq!(
        arena,
        (2 * PANEL + direct_flow::budget(32, 1).iter().sum::<u64>()).next_multiple_of(4096)
    );
}

#[test]
fn packed_tile_must_initialize_every_row() {
    for fp8 in [false, true] {
        let m = Matrix { n: 4, k: 129, fp8 };
        let bytes = 256 * 7 * if fp8 { 1 } else { 2 };
        let scales = if fp8 { 7 } else { 0 };
        assert!(check_tile(m, 7, bytes, scales).is_ok());
        for (n, b, s) in [
            (0, 0, 0),
            (7, bytes - 1, scales),
            (7, bytes + 1, scales),
            (7, bytes, scales + 1),
            (TILE + 1, bytes, scales),
        ] {
            assert!(check_tile(m, n, b, s).is_err())
        }
    }
}

#[test]
fn every_text_and_edit_length_binds_with_its_stock_panel_policy() {
    use g2cf_exec::{
        arena::Arena,
        packets::{dag::Dag, PacketError, SyncPool},
    };
    // The template and image pads count against the same encoder limit.
    // A block's bindings depend on its row count, never on the row offset.
    const LIMIT: usize = 262_144;
    let mut bound = vec![false; LIMIT + 1];
    let mut seen = [false; TILE + 1];
    let commands = Arena::hbm(0x1001_6000_5000_0000, 8 << 20)
        .unwrap()
        .backing();
    let pool = SyncPool::new(0x1000_007f_fc50_0000, 512, 8, 640, 24).unwrap();
    let bind = |rows: usize| {
        for fp8 in [false, true] {
            let mut arena = Arena::hbm(0x1001_6001_0000_0000, 1 << 30).unwrap();
            let input = arena.persistent(PANEL, 256).unwrap();
            let output = arena.persistent(PANEL, 256).unwrap();
            for (n, k) in [(D, D), (1024, D), (FF, D), (D, FF), (D, Z)] {
                let m = Matrix { n, k, fp8 };
                let views = [input, arena.persistent(m.bytes(), 256).unwrap(), output];
                let node = product(m, rows, views).unwrap();
                let Operation::Gemm(g) = &node.op else {
                    unreachable!()
                };
                assert_eq!(tiled(rows, m), g.requires_stock_tiling());
                if tiled(rows, m) {
                    // An ordinary list used to pass dependency inference but fail at bind.
                    let nodes = Dag::with_tiled_dependencies(vec![node], &views).unwrap();
                    assert!(matches!(
                        Dag::new(&nodes, &views, commands, &[], &pool),
                        Err(PacketError::Sync)
                    ));
                    assert!(Dag::tiled_window_pages(&nodes, &[], 128).unwrap() > 0);
                } else {
                    let nodes = Dag::with_data_dependencies(vec![node], &views).unwrap();
                    Dag::new(&nodes, &views, commands, &[], &pool).unwrap();
                }
            }
        }
    };
    // Prove every suffix by induction. Each leading tile binds once, then
    // the remaining rows have exactly the plan of the shorter sequence.
    bound[0] = true;
    for len in 1..=LIMIT {
        let (first, rows) = direct_dense::row_blocks(len as u32).next().unwrap();
        let rows = rows as usize;
        assert!(first == 0 && rows > 0 && rows <= len && bound[len - rows]);
        if !seen[rows] {
            bind(rows);
            seen[rows] = true;
        }
        bound[len] = true;
    }
    for pads in [0, 256, 1024, 10 * 1024] {
        assert!((1..=LIMIT - pads).all(|text| bound[text + pads]));
    }
}
