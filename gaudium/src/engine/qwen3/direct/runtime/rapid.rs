//! Replay the owner’s own serial, paired, paged and whole programs.
use super::*;
use crate::engine::{
    rapid_family::{self, Budget, Config, Resident},
    rope::RopePlan,
};
type Reply<T> = std::result::Result<T, String>;

// TODO(rusty-bends-overhaul): allocate whole KV pages covering the logical trial limit.
fn capacity(logical: u32) -> u64 {
    u64::from(logical).next_multiple_of(super::super::KV_CHUNK)
}

fn load(c: &Config) -> Result<Load> {
    let mut cfg = c.engine_config()?;
    cfg.max_ctx = capacity(c.context);
    let cfg = super::super::engine::kept_config(&cfg, false)?;
    let (proposals, _, model) = super::super::engine::proposals(&cfg)?;
    if !matches!(proposals, super::super::engine::Proposals::Plain) {
        return Err("Rapid requires Qwen3 text generation without a drafter".into());
    }
    let rope = RopePlan::new(&model.rope_facts(), cfg.rope_scaling)?;
    rope.check_ctx(cfg.max_ctx, super::super::KV_CHUNK)?;
    Ok(Load {
        cfg,
        proposals,
        model,
        rope,
        remote: None,
        group: None,
        calib: None,
        steer: None,
        vision: None,
        h6: c.h6.clone(),
        nic: None,
        teardown: Default::default(),
    })
}
pub(crate) fn check(c: &Config) -> Reply<Budget> {
    (|| -> Result<_> {
        let l = load(c)?;
        rapid_family::check_tokens(&c.tokens, l.model.vocab)?;
        let cfg = &l.cfg;
        eprintln!(
            "Rapid Qwen3 serving tiles, {} logical positions in {} allocated",
            c.context, cfg.max_ctx
        );
        let (_, layout) = l.proposals.layout_observed_steered(
            &l.model,
            cfg.max_ctx,
            keeps(cfg),
            tall(cfg),
            observed(cfg),
            watched(cfg, &l.model),
            None,
        )?;
        let profile = command_profile(&l.model, &layout, keeps(cfg), false, None, None, [0, 0])?;
        let offers = command_sets(profile, &layout)?;
        let (_, ledger) = memory(
            &layout,
            0,
            offers.last().ok_or("no Direct command plans")?.plan,
        )?;
        Ok(Budget {
            blocks: l.model.n_layers as usize,
            usable: c.usable,
            arena: layout.bytes,
            weights: layout.weight_bytes,
            overhead: ledger[4],
        })
    })()
    .map_err(|e| e.to_string())
}
pub(crate) fn run(c: &Config) -> Reply<()> {
    crate::signals::register_direct()?;
    load(c)
        .and_then(|load| rapid_family::recording(|| super::run(load, Work::Rapid(c))))
        .map_err(|e| e.to_string())
}

struct Adapter<'a, 'r> {
    r: &'a mut Runner<'r>,
    odd: bool,
    free: Option<usize>,
}
pub(super) fn screen(c: &Config, r: &mut Runner<'_>) -> Result<()> {
    let mut a = Adapter {
        r,
        odd: false,
        free: None,
    };
    rapid_family::screen(c, &mut a)?;
    rapid_family::retire_selected(a.r.s, &mut a.free)
}

impl Adapter<'_, '_> {
    // TODO(rusty-bends-overhaul): a paired tile crosses both state banks and reads the last valid late row.
    fn prompt(&mut self, ids: &[i32]) -> Result<()> {
        let ids: Vec<_> = ids.iter().map(|&id| id as u32).collect();
        let mut pos = 0;
        while pos < ids.len() {
            check_stop()?;
            match self.r.next_tile(pos, ids.len(), self.odd) {
                NextTile::One(w, rows) => {
                    let mut padded = [0u32; 512];
                    padded[..rows].copy_from_slice(&ids[pos..pos + rows]);
                    self.r.prompt(
                        &padded[..w],
                        pos as u32,
                        self.odd,
                        rows,
                        pos + rows == ids.len(),
                        false,
                    )?;
                    pos += rows;
                    self.odd = !self.odd;
                }
                pair => {
                    let (w, rows) = match pair {
                        NextTile::Pair(rows) => {
                            self.r.paired_prompt(pos, &ids[pos..pos + rows], false)?;
                            (ROWS, rows)
                        }
                        NextTile::Tall => {
                            self.r.paired_tall(pos, &ids[pos..pos + 1024], false, None)?;
                            (512, 1024)
                        }
                        _ => unreachable!(),
                    };
                    self.r.put("cursor", &[(pos + w) as u32])?;
                    pos += rows;
                    self.r
                        .prompt_votes(w as u32, true, rows - w, pos == ids.len(), true)?;
                    self.odd = false;
                }
            }
            self.r.live.prefill_progress(pos as u64);
        }
        Ok(())
    }
}
impl Resident for Adapter<'_, '_> {
    fn control_pages(&self) -> Option<usize> {
        Some(self.r.s.free_command_pages())
    }
    fn rebind(&mut self, _: usize, _: usize) -> Reply<()> {
        let lease = self.r.lease;
        rapid_family::bind_selected(self.r.s, || Ok(lease.before_program()?))
            .map_err(|e| e.to_string())
    }
    fn retire(&mut self) -> Reply<()> {
        self.r
            .verify()
            .and_then(|_| rapid_family::retire_selected(self.r.s, &mut self.free))
            .map_err(|e| e.to_string())
    }
    fn reset(&mut self, prefix: &[i32]) -> Reply<()> {
        self.odd = false;
        self.r
            .counters
            .before_step(self.r.s)
            .map_err(|e| e.to_string())?;
        self.r
            .reset()
            .and_then(|_| self.prompt(prefix))
            .map_err(|e| e.to_string())
    }
    fn forward(&mut self, ids: &[i32], pos: usize, decode: bool) -> Reply<()> {
        rapid_family::measured(|| match (decode, ids, pos) {
            (true, [id], _) => self
                .r
                .launch(&[*id as u32], pos as u32, self.odd, 0)
                .map(drop),
            (false, [_, ..], 0) => self.prompt(ids),
            _ => Err("invalid Qwen3 Rapid input".into()),
        })
        .map_err(|e| e.to_string())
    }
    fn scores(&mut self) -> Reply<Vec<f32>> {
        Ok(self
            .r
            .logits(1, 0)
            .map_err(|e| e.to_string())?
            .unwrap_or_default()
            .into_iter()
            .map(crate::fp8::bf16_to_f32)
            .collect())
    }
}

#[cfg(test)]
#[test]
fn rapid_allocates_complete_kv_pages_without_rounding_down() {
    for n in [1, 1024, 4095, 4096, 4097, 8192, u32::MAX] {
        let room = capacity(n);
        assert_eq!(room % super::super::KV_CHUNK, 0);
        assert!(room - u64::from(n) < super::super::KV_CHUNK);
    }
}

#[test]
fn rapid_control_binds_serving_bf16_tiles_and_step() -> Result<()> {
    use super::super::{engine::Proposals, tests::model};
    let spec = model(false).0;
    for (ctx, tall) in [(4096, false), (8192, true)] {
        let build = || -> Result<_> {
            let (gs, l) = Proposals::Plain
                .layout_observed_steered(&spec, ctx, true, tall, false, None, None)?;
            let slab = g2cf_exec::arena::Arena::hbm(0x1001_6000_8000_0000, l.bytes)?.backing();
            let mut lib = step::Library::unread();
            let mut sections = vec![];
            let mut paired = 0;
            for (w, g) in gs {
                if w == 256 && l.pairs() {
                    paired = stagger::paired(
                        &g,
                        l.bind(slab, w, false)?,
                        &mut lib,
                        std::path::Path::new(""),
                    )?
                    .len();
                }
                if w == 1 || w == l.prompt_rows {
                    sections.extend(step::lower(
                        &g,
                        l.bind(slab, w, false)?,
                        &mut lib,
                        std::path::Path::new(""),
                        false,
                    )?);
                }
            }
            Ok((l.prompt_rows, paired, sections))
        };
        let (width, pairs, serving) = build()?;
        assert_eq!(width, if tall { 512 } else { 256 });
        assert!(!serving.is_empty());
        let (w, n, rapid) = rapid_family::recording(|| rapid_family::control(512, 0, build))?;
        assert_eq!((w, n, rapid.len()), (width, pairs, serving.len()));
        assert!(rapid.iter().zip(&serving).all(|(a, b)| a.identical(b)));
    }
    Ok(())
}
