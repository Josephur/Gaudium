//! Rebind the plain single-lane programs on a drained, resident Gemma load.
use super::super::engine::admit;
use super::{Beside, Emit, Kernels, OnCard, Resident, ResidentBuffer, TableTexts, Widths, KERNELS};
use crate::engine::{
    direct_owner::Owner,
    rapid_family::{self, Budget, Config},
};

pub(crate) fn check(c: &Config) -> Result<Budget, String> {
    let a = admit(&c.engine_config()?, Some(c.usable), false)?;
    rapid_family::check_tokens(&c.tokens, a.d.vocab)?;
    a.check_host([])?;
    let arena = a.layout.total().next_multiple_of(4096);
    Ok(Budget {
        blocks: a.d.n_layers,
        usable: c.usable,
        arena,
        weights: a.layout.bytes.weights,
        overhead: a
            .total
            .checked_sub(arena)
            .ok_or("Gemma 4 arena exceeds the load plan")?,
    })
}

pub(crate) fn run(c: &Config) -> Result<(), String> {
    let a = admit(&c.engine_config()?, Some(c.usable), false)?;
    a.check_host([])?;
    crate::signals::register_direct()?;
    let texts = TableTexts::load(&KERNELS, &c.kernels).map_err(|e| e.to_string())?;
    let files = a.files(&c.engine_config()?)?;
    let h6 = super::load_h6(&c.h6).map_err(|e| e.to_string())?;
    let coeffs = super::Coefficients::verify(super::H6_VERSION, &h6).map_err(|e| e.to_string())?;
    let owner = Owner::open(&c.model, 1, &a.report, None)?;
    let beside = Beside {
        bytes: a.beside_bytes(),
        fp8: a.fp8.as_ref(),
        suppress: a.suppress.clone(),
        ..Default::default()
    };
    let mut retained = None;
    let r = Resident::open_with_texts(
        &a.spec,
        &a.d,
        &c.model,
        &files,
        &c.kernels,
        coeffs,
        a.ctx,
        beside,
        &owner.live,
        &owner.lease,
        &texts,
        Some(&mut retained),
    )
    .map_err(|e| e.to_string())?;
    drop(files);
    let (kernels, sram) = retained.expect("successful load retained Rapid handles");
    let mut adapter = Adapter {
        r,
        kernels,
        sram,
        owner: &owner,
        tokens: &c.tokens,
        dir: &c.kernels,
        free: None,
    };
    owner.live.set_phase("ready", "Rapid Gemma 4 ready");
    let result = rapid_family::screen(c, &mut adapter);
    owner.live.set_phase("closing", "Rapid Gemma 4");
    let closed = adapter.r.close().map_err(|e| format!("Gemma 4 close: {e}"));
    owner.live.set_phase("idle", "closed");
    rapid_family::finish(result, closed)
}

struct Adapter<'k> {
    r: Resident,
    kernels: Kernels<'k>,
    sram: ResidentBuffer,
    owner: &'k Owner,
    tokens: &'k [i32],
    dir: &'k std::path::Path,
    free: Option<usize>,
}

impl Adapter<'_> {
    fn release(&mut self) -> super::Result<()> {
        let r = &mut self.r;
        self.owner.lease.before_program()?;
        r.session.finish_uploads()?;
        // TODO(rusty-bends-overhaul): keep the serving list program's pages reserved even when a partial bind needs a full reset.
        if r.progs.is_none() {
            if r.lanes.is_some()
                || r.stage.is_some()
                || r.vit.is_some()
                || r.hearing.is_some()
                || r.taps.is_some()
                || r.lane_taps.is_some()
                || r.steer.is_some()
            {
                return Err("Rapid requires an isolated Gemma 4 text load".into());
            }
            r.lister = super::Lister::none();
            r.session.reset_programs()?;
            r.lister = super::Lister::build(
                &mut r.session,
                self.dir,
                u32::try_from(r.layout.d.vocab)?,
                &[(r.hbm, r.layout.capped, r.layout.lists)],
            )?;
        } else if let Some(old) = r.progs.take() {
            old.all()
                .into_iter()
                .fold(Ok(()), |done, dag| done.and(r.session.release(dag)))?;
        }
        rapid_family::check_pages(&mut self.free, r.session.free_command_pages())?;
        Ok(())
    }
    fn rebuild(&mut self) -> super::Result<()> {
        let r = &mut self.r;
        let emit = Emit::new(&self.kernels, &r.layout);
        let mut binder = OnCard {
            session: &mut r.session,
            emit: &emit,
            made: 0,
            copies: &mut |_| Ok(()),
        };
        r.progs = Some(super::build_programs(
            &emit,
            &Widths::default(),
            None,
            &|what| self.owner.live.set_phase("loading", what),
            &mut binder,
        )?);
        Ok(())
    }

    fn clear(&mut self) -> super::Result<()> {
        self.owner.lease.before_program()?;
        let state = super::state_span(&self.r.layout, self.r.hbm.span())?;
        super::zero_spans(&mut self.r.session, self.sram, [state])?;
        Ok(())
    }

    fn prefill(&mut self, ids: &[i32]) -> super::Result<()> {
        let ids: Vec<_> = ids.iter().map(|&t| t as u32).collect();
        let mut done = 0;
        while done < ids.len() {
            done = self.r.prompt_tiles(
                &ids,
                &super::Placed::default(),
                done,
                true,
                &self.owner.lease,
            )?;
            self.owner.live.prefill_progress(done as u64);
        }
        Ok(())
    }
}

impl rapid_family::Resident for Adapter<'_> {
    fn retire(&mut self) -> Result<(), String> {
        self.release().map_err(|e| e.to_string())
    }
    fn control_pages(&self) -> Option<usize> {
        Some(self.r.session.free_command_pages())
    }
    fn rebind(&mut self, _: usize, _: usize) -> Result<(), String> {
        self.rebuild().map_err(|e| e.to_string())
    }
    fn reset(&mut self, prefix: &[i32]) -> Result<(), String> {
        self.clear().map_err(|e| e.to_string())?;
        let prompt = if prefix.is_empty() {
            rapid_family::rows()
        } else {
            prefix.len()
        };
        self.owner
            .live
            .begin_request(prompt as u64, "K=0", "Rapid Gemma 4");
        if !prefix.is_empty() {
            self.prefill(prefix).map_err(|e| e.to_string())?;
            // Greedy serving already has the last pick on the card. Stage Rapid's forced token before timing.
            let id = self
                .tokens
                .get(prefix.len())
                .ok_or("missing Gemma decode token")?;
            self.r.set_token(*id as u32).map_err(|e| e.to_string())?;
        }
        Ok(())
    }
    fn forward(&mut self, ids: &[i32], pos: usize, decode: bool) -> Result<(), String> {
        match (decode, ids) {
            (true, &[_]) => {
                self.owner.live.set_phase("decode", "Rapid Gemma 4");
                self.r
                    .step(pos as u32, &self.owner.lease)
                    .map_err(|e| e.to_string())?;
                self.owner.live.step(1, 0, 0);
            }
            (false, _) if pos == 0 => self.prefill(ids).map_err(|e| e.to_string())?,
            _ => return Err("Gemma 4 requires uncached prefill or a single decode row".into()),
        }
        self.r.token().map_err(|e| e.to_string())?;
        Ok(())
    }
    fn end_sample(&self, status: &str) {
        self.owner.live.end_request_with(status);
    }
    fn scores(&mut self) -> Result<Vec<f32>, String> {
        Ok(self
            .r
            .logits(0)
            .map_err(|e| e.to_string())?
            .chunks_exact(2)
            .map(|b| crate::fp8::bf16_to_f32(u16::from_le_bytes([b[0], b[1]])))
            .collect())
    }
}
