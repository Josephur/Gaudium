//! Texts to vectors, on the prompt programs alone. Short texts share a tile, each at its own
//! positions; a longer one runs through the ordinary prompt tiles on its own. The card gives the
//! normed last layer of every row, and the host pools, cuts and normalizes the rows it needs.
use super::*;
use crate::{
    engine::{direct_close::NOT_FINITE, direct_trace::host_part, embed as pack, EmbedOpts, EmbedReport},
    model_spec::PoolingType,
    vision::PreparedImage,
};
use super::super::layout::{PACK_BOUNDS, PACK_POS, PACK_ROWS};
use std::{
    ops::Range,
    sync::{atomic::AtomicBool, Arc},
};

type Reply<T> = std::result::Result<T, String>;

/// A batch of texts to embed.
pub(in super::super) struct Embedding {
    pub texts: Vec<Vec<i32>>,
    /// The images of every text; empty where no text has one.
    pub images: Vec<Vec<PreparedImage>>,
    pub opts: EmbedOpts,
    pub stop: Arc<AtomicBool>,
    /// The vectors, or why these texts have none; a failure of the card outside it.
    pub reply: SyncSender<Reply<Reply<EmbedReport>>>,
}

/// The rows of a text of `len` rows that its vector is made of.
fn pooled(kind: PoolingType, len: usize) -> Range<usize> {
    match kind {
        PoolingType::Last => len.saturating_sub(1)..len,
        PoolingType::Cls => 0..len.min(1),
        PoolingType::Mean => 0..len,
    }
}

/// The mean of the pooled rows of one text, which may come from several tiles.
// TODO(rusty-bends-overhaul): every pooled row of a text is added once, and no other row is.
struct Pool {
    rows: Range<usize>,
    sum: Vec<f64>,
    seen: usize,
}
impl Pool {
    fn new(kind: PoolingType, len: usize, hidden: usize) -> Self {
        Self { rows: pooled(kind, len), sum: vec![0.0; hidden], seen: 0 }
    }
    /// The pooled rows of the text within `tile`, both counted from the text's first row.
    fn within(&self, tile: Range<usize>) -> Range<usize> {
        let start = self.rows.start.clamp(tile.start, tile.end);
        start..self.rows.end.clamp(start, tile.end)
    }
    fn add(&mut self, bytes: &[u8]) {
        for row in bytes.chunks_exact(self.sum.len() * 2) {
            for (sum, b) in self.sum.iter_mut().zip(row.as_chunks::<2>().0) {
                *sum += pack::bf16_to_f64(u16::from_le_bytes(*b));
            }
            self.seen += 1;
        }
    }
    /// Whether every sum is a number.
    fn finite(&self) -> bool {
        self.sum.iter().all(|x| x.is_finite())
    }
    fn finish(mut self, opts: &EmbedOpts) -> Reply<Vec<f32>> {
        if self.seen != self.rows.len() || self.seen == 0 {
            return Err(format!("{} of {} rows of a text were read", self.seen, self.rows.len()));
        }
        self.sum.iter_mut().for_each(|x| *x /= self.seen as f64);
        pack::finalize_embedding_row(&self.sum, opts.dimensions, opts.normalize)
    }
}

/// Rows between two pooled ones that are read along with them: a read costs about as much by
/// itself as this many rows of 8 KiB.
const READ_ALONG: usize = 4;

/// The reads that bring the rows `wanted`, which lie in order: near ones share a read.
// TODO(rusty-bends-overhaul): every wanted range lies within one read, and the reads are in order.
fn reads(wanted: &[Range<usize>]) -> Vec<Range<usize>> {
    let mut out: Vec<Range<usize>> = vec![];
    for r in wanted {
        match out.last_mut() {
            Some(last) if r.start <= last.end + READ_ALONG => last.end = last.end.max(r.end),
            _ => out.push(r.clone()),
        }
    }
    out
}

/// The narrowest tile that holds `rows` rows of packed texts.
fn pack_width(rows: usize) -> u32 {
    [64, 128, 256].into_iter().find(|&w| rows <= w as usize).unwrap_or(PACK_ROWS)
}

/// The ordinary tiles of a text read alone, as `(first row, rows, width, paired)`. `tall`: the
/// load has 512-row tiles; else two tiles of 256 rows run together where they fit one page. `images`:
/// the text holds image rows, which the programs of a pair cannot place.
// TODO(rusty-bends-overhaul): the tiles cover the text once in order, and no tile passes the
// next multiple of its width.
fn tiles(len: usize, tall: bool, images: bool) -> Vec<(usize, usize, usize, bool)> {
    let (mut pos, mut out) = (0, vec![]);
    while pos < len {
        let (n, w, pair) = if tall && tall_tile(512, pos, len, early_tiles()) {
            (512, 512, false)
        } else if let Some(n) = pair_len(pos, len.min(MAX as usize), false, images) {
            (n, ROWS, true)
        } else {
            let w = prompt_width(len - pos);
            (w.min(len - pos), w, false)
        };
        out.push((pos, n, w, pair));
        pos += n;
    }
    out
}

impl Runner<'_> {
    /// Answers one batch. An error is the card's: the owner retires.
    pub(super) fn answer(&mut self, load: &Load, encoder: Option<(&mut Encoder, &mut KeptImages)>, mut job: Embedding) -> Result<()> {
        let tokens: usize = job.texts.iter().map(Vec::len).sum();
        self.live.begin_request(tokens as u64, super::super::engine::label(load.model.family), "embeddings");
        let images = std::mem::take(&mut job.images);
        let result = self.no_images_left().and_then(|()| self.embed(load, encoder, images, &job));
        self.live.end_request_with(match &result {
            Ok(Ok(_)) => "done",
            Ok(Err(e)) if e == pack::CANCELLED => "cancelled",
            _ => "error",
        });
        match result {
            Ok(answer) => {
                let _ = job.reply.send(Ok(answer));
                Ok(())
            }
            Err(e) => {
                let failed = Failed::from(e);
                let _ = job.reply.send(Err(failed.to_string()));
                Err(failed.into())
            }
        }
    }

    fn embed(
        &mut self,
        load: &Load,
        mut encoder: Option<(&mut Encoder, &mut KeptImages)>,
        mut images: Vec<Vec<PreparedImage>>,
        job: &Embedding,
    ) -> Result<Reply<EmbedReport>> {
        let begin = Instant::now();
        let limit = self.layout.context();
        if !self.layout.packs() {
            return Err("this load has no embedding programs".into());
        }
        if let Err(e) = pack::check_inputs(&job.texts, &job.opts, self.layout.geom.vocab, self.layout.geom.hidden, limit) {
            return Ok(Err(e));
        }
        let kind = job.opts.pooling.unwrap_or(load.model.pooling);
        let hidden = self.layout.geom.hidden as usize;
        // TODO(rusty-bends-overhaul): invalid `embed_batch` is refused, never clamped; valid sizes
        // above `PACK_ROWS` pack tiles at `PACK_ROWS` and read longer texts alone, as documented.
        let cap = (pack::normalize_embed_batch(load.cfg.embed_batch)? as usize).min(PACK_ROWS as usize);
        let lengths: Vec<usize> = job.texts.iter().map(Vec::len).collect();
        let mut vectors: Vec<Vec<f32>> = vec![vec![]; lengths.len()];
        let (mut done, mut batches) = (0, 0);

        images.resize_with(lengths.len(), Vec::new);
        // a text with images is read alone, like one past a packed tile
        let alone: Vec<bool> = lengths.iter().zip(&images).map(|(&n, own)| n > cap || !own.is_empty()).collect();
        let short: Vec<usize> = (0..lengths.len()).filter(|&i| !alone[i]).collect();
        let bins = pack::plan_packed_batches(&short.iter().map(|&i| pack::slot(lengths[i], cap)).collect::<Vec<_>>(), cap);
        let bins: Vec<Vec<usize>> = bins.into_iter().map(|bin| bin.into_iter().map(|k| short[k]).collect()).collect();
        if !bins.is_empty() {
            self.positions(load, cap as u64)?;
        }
        for bin in bins {
            if self.stopping(job, done)? {
                return Ok(Err(pack::CANCELLED.into()));
            }
            let clock = Instant::now();
            let texts: Vec<&[i32]> = bin.iter().map(|&i| &job.texts[i][..]).collect();
            let spans = self.packed_tile(&texts, cap)?;
            let clock = host_part("tile", clock);
            batches += 1;
            let mut pools: Vec<Pool> = spans.iter().map(|&(a, b)| Pool::new(kind, b - a, hidden)).collect();
            let wanted: Vec<Range<usize>> = spans.iter().zip(&pools).map(|(s, p)| s.0 + p.rows.start..s.0 + p.rows.end).collect();
            // Every program behind these rows has had its full counter check.
            self.s.audit_sobs()?;
            let reads = reads(&wanted).into_iter().map(|r| Ok((r.start, self.read_rows("h_final", r)?))).collect::<Result<Vec<_>>>()?;
            let clock = host_part("rows", clock);
            let one = hidden * 2;
            for ((own, mut pool), &i) in wanted.iter().zip(pools.drain(..)).zip(&bin) {
                let Some((from, rows)) = reads.iter().rev().find(|(from, _)| *from <= own.start) else {
                    return Err("a pooled row nobody read".into());
                };
                pool.add(rows.get((own.start - from) * one..(own.end - from) * one).ok_or("a pooled row nobody read")?);
                // (packed texts write no cache of a layer: nothing of them reaches another request)
                if !pool.finite() {
                    return Ok(Err(NOT_FINITE.into()));
                }
                match pool.finish(&job.opts) {
                    Ok(v) => vectors[i] = v,
                    Err(e) => return Ok(Err(e)),
                }
                done += lengths[i];
            }
            host_part("pooling", clock);
        }
        for (i, text) in job.texts.iter().enumerate().filter(|&(i, _)| alone[i]) {
            let ids: Vec<u32> = text.iter().map(|&id| id as u32).collect();
            let mut clock = Instant::now();
            let own = std::mem::take(&mut images[i]);
            let shown = !own.is_empty();
            if shown {
                let (Some(vs), Some((encoder, kept))) = (&load.vision, encoder.as_mut()) else {
                    return Ok(Err("this load takes no images".into()));
                };
                self.lease.before_program()?;
                let limits = [self.layout.geom.vocab, limit];
                let encoded = Images::encode(encoder, kept, self.s, None, vs, &ids, own, limits, &|| stopped(&job.stop));
                clock = host_part("images", clock);
                match encoded {
                    Ok(own) => self.positions_of(load, ids.len() as u64, Some((own, vs.mrope_section)))?,
                    Err(Fault::Device(e)) => return Err(format!("Direct vision encoder: {e}").into()),
                    Err(Fault::Request(_)) if stopped(&job.stop) => return Ok(Err(pack::CANCELLED.into())),
                    Err(Fault::Request(e)) => return Ok(Err(e)),
                }
            } else {
                self.positions(load, ids.len() as u64)?;
            }
            clock = host_part("positions", clock);
            // (which also clears the rows an earlier text's images added behind the first layers)
            self.reset()?;
            host_part("reset", clock);
            let mut pool = Pool::new(kind, ids.len(), hidden);
            let mut odd = false;
            // (a text that is cancelled leaves rows nobody looked at)
            let doubt = std::mem::replace(&mut self.doubt, true);
            for (pos, n, w, pair) in tiles(ids.len(), self.layout.tall(), shown) {
                if self.stopping(job, done)? {
                    return Ok(Err(pack::CANCELLED.into()));
                }
                let own = &ids[pos..pos + n];
                if pair {
                    // (two tiles leave the parity where it was)
                    self.paired_prompt(pos, own, false)?;
                } else {
                    let mut tile = vec![0; w];
                    tile[..n].copy_from_slice(own);
                    self.deep_rows(pos as u32, w)?;
                    self.tile(&tile, pos as u32, odd, n, pos + n == ids.len(), false, None)?;
                    odd = !odd;
                }
                let parts = if pair { vec![("h_final", 0..ROWS), ("#late.h_final", ROWS..n)] } else { vec![("h_final", 0..n)] };
                for (field, part) in parts {
                    let want = pool.within(pos + part.start..pos + part.end);
                    if !want.is_empty() {
                        let first = pos + part.start;
                        let rows = self.rows(field, want.start - first..want.end - first)?;
                        pool.add(&rows);
                    }
                }
                batches += if pair { 2 } else { 1 };
                done += n;
            }
            self.doubt = doubt;
            // (this one lies in the caches)
            if !pool.finite() {
                return Err(self.not_finite().into());
            }
            match pool.finish(&job.opts) {
                Ok(v) => vectors[i] = v,
                Err(e) => return Ok(Err(e)),
            }
        }
        // (the last launch has drained: what remains is its report)
        self.stopping(job, done)?;
        Ok(Ok(EmbedReport { embeddings: vectors, prompt_tokens: done, elapsed_ms: begin.elapsed().as_secs_f64() * 1e3, batches }))
    }

    /// Clears the rows the images of the last request added behind the first layers, however that
    /// request ended: packed texts upload no such rows, and their tiles add what they find there.
    // TODO(rusty-bends-overhaul): no tile of a batch adds an image row of an earlier request.
    fn no_images_left(&mut self) -> Result<()> {
        match self.images.take() {
            Some(_) => self.reset(),
            None => Ok(()),
        }
    }

    /// Makes the rotary tables hold the positions of a text of `len` rows.
    fn positions(&mut self, load: &Load, len: u64) -> Result<()> {
        self.positions_of(load, len, None)
    }

    /// [`Self::positions`] of a text with these images, whose tower has these M-RoPE sections.
    fn positions_of(&mut self, load: &Load, len: u64, images: Option<(Images, [u64; 3])>) -> Result<()> {
        let (form, _) = load.rope.choose(len, 0, self.layout.context());
        let (images, sections) = images.unzip();
        self.install_positions(&load.model, &load.rope, form, sections, images, rope_need(len, 0, &[]))?;
        Ok(())
    }

    /// Uploads what the tile of `w` rows from `pos` adds behind the first layers. A text without
    /// images adds the zeros of the last reset.
    fn deep_rows(&mut self, pos: u32, w: usize) -> Result<()> {
        let Some(images) = &self.images else { return Ok(()) };
        for layer in 0..images.deep() {
            let tile = deep_tile(images, layer, pos, [w, self.layout.hidden_row() as usize], self.layout.context())?;
            let at = self.checked(&super::super::deep_rows(layer), tile.len() as u64)?;
            self.lease.before_program()?;
            self.s.upload_range(self.slab, at, &tile)?;
        }
        Ok(())
    }

    /// Reports `done` rows and says whether the batch is to stop at this drained boundary.
    fn stopping(&mut self, job: &Embedding, done: usize) -> Result<bool> {
        self.live.prefill_progress(done as u64);
        let asked = self.remote.map(|r| r.prompt_progress(done as u64, 0)).transpose()?.unwrap_or(false);
        Ok(asked || stopped(&job.stop))
    }

    /// Rows `rows` of a tile's normed last layer.
    fn rows(&mut self, field: &str, rows: Range<usize>) -> Result<Vec<u8>> {
        // Every program behind this result has had its full counter check.
        self.s.audit_sobs()?;
        self.read_rows(field, rows)
    }

    /// [`Self::rows`] behind the caller's audit.
    fn read_rows(&mut self, field: &str, rows: Range<usize>) -> Result<Vec<u8>> {
        let one = self.layout.hidden_row();
        let at = self.checked(field, rows.end as u64 * one)? + rows.start as u64 * one;
        self.s.download_range(self.slab, at, rows.len() as u64 * one)
    }

    /// Runs one tile of whole texts, each on its [`pack::slot`], and returns the rows of each. A text with images never comes here.
    // TODO(rusty-bends-overhaul): the texts lie one behind the other within the tile, and a row
    // reads the rows of its own text up to itself; a padding row reads the first row alone.
    fn packed_tile(&mut self, texts: &[&[i32]], cap: usize) -> Result<Vec<(usize, usize)>> {
        let clock = Instant::now();
        // (the last text needs no more rows than it has)
        let used = texts.split_last().map_or(0, |(last, before)| before.iter().map(|t| pack::slot(t.len(), cap)).sum::<usize>() + last.len());
        if texts.iter().any(|t| t.is_empty()) || !(1..=PACK_ROWS as usize).contains(&used) {
            return Err("packed texts do not fit a tile".into());
        }
        let w = pack_width(used);
        let t = w as usize;
        let (mut ids, mut pos, mut bounds) = (vec![0; t * 4], vec![0; t * 4], vec![0; t * 8]);
        let spans = pack::fill_packed_metadata(texts, |n| pack::slot(n, cap), t, &mut ids, &mut pos, &mut bounds);
        for (field, data) in [("ids", &ids), (PACK_POS, &pos), (PACK_BOUNDS, &bounds)] {
            let at = self.checked(field, data.len() as u64)?;
            self.lease.before_program()?;
            self.s.upload_range(self.slab, at, data)?;
        }
        let mut marked = crate::engine::direct_trace::mark_step();
        host_part("inputs", clock);
        for part in self.packed.get(&w).ok_or("unprepared packed tile")? {
            let Part::Run(cmd) = part else { return Err("a packed tile attends within itself only".into()) };
            self.lease.before_program()?;
            if let Some(m) = &mut marked {
                m.run(self.s, &cmd.name, &cmd.program)?;
            } else {
                let r = self.s.run(&cmd.program)?;
                cmd.check(&r)?;
            }
        }
        if let Some(m) = marked {
            m.finish(&format!("{w} rows of packed texts"));
        }
        Ok(spans)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_tiles_of_a_text_cover_it_once() {
        for tall in [false, true] {
            for len in (1..=9000).step_by(37).chain([512, 513, 4095, 4096, 4097, 8192]) {
                let mut at = 0;
                for (pos, n, w, pair) in tiles(len, tall, false) {
                    assert_eq!(pos, at);
                    assert!(n > 0 && n <= w * if pair { 2 } else { 1 } && pos % w == 0, "{len}: {pos} {n} {w}");
                    assert!(!pair || (w == ROWS && n > ROWS && pos + 2 * ROWS <= MAX as usize));
                    assert!(pos + n == len || n == w * if pair { 2 } else { 1 });
                    assert!(w < 512 || tall);
                    at += n;
                }
                assert_eq!(at, len);
            }
        }
        assert_eq!([1, 64, 65, 256, 257, 512].map(pack_width), [64, 64, 128, 256, 512, 512]);
    }

    #[test]
    fn near_rows_share_a_read_and_every_wanted_row_is_in_one() {
        let last = |lens: &[usize]| lens.iter().scan(0, |at, n| { *at += n; Some(*at - 1..*at) }).collect::<Vec<_>>();
        assert_eq!(reads(&last(&[55, 55, 55])), [54..55, 109..110, 164..165]);
        assert_eq!(reads(&last(&[2; 256])), [1..512]);
        assert_eq!(reads(&[0..10, 10..30]), [0..30]);
        assert!(reads(&[]).is_empty());
        for lens in [vec![1, 1, 7, 2, 90, 5, 6, 4], vec![512], (1..=31).collect()] {
            let (wanted, got) = (last(&lens), reads(&last(&lens)));
            assert!(got.windows(2).all(|w| w[0].end < w[1].start));
            assert!(wanted.iter().all(|w| got.iter().filter(|r| r.start <= w.start && w.end <= r.end).count() == 1));
        }
    }

    #[test]
    fn a_pool_reads_its_own_rows_from_every_tile() {
        use PoolingType::*;
        let row = |x: f32| [half(x), half(2.0 * x)].concat();
        fn half(x: f32) -> Vec<u8> {
            crate::fp8::f32_to_bf16_rne(x).to_le_bytes().to_vec()
        }
        let opts = EmbedOpts { normalize: false, ..EmbedOpts::default() };
        for (kind, want) in [(Last, 9.0), (Cls, 0.0), (Mean, 4.5)] {
            let mut p = Pool::new(kind, 10, 2);
            for tile in [0..4, 4..8, 8..10] {
                let own = p.within(tile);
                p.add(&own.flat_map(|r| row(r as f32)).collect::<Vec<_>>());
            }
            assert_eq!(p.finish(&opts).unwrap(), [want, 2.0 * want]);
        }
        let mut short = Pool::new(Mean, 3, 2);
        short.add(&row(1.0));
        assert!(short.finish(&opts).is_err());
        let mut bad = Pool::new(Last, 1, 2);
        bad.add(&[0xc0, 0x7f, 0, 0]);
        assert!(bad.finish(&opts).is_err());
    }
}
