//! Samples of a slice, taken while an upload stages it ([`ChunkHeads`]).

/// The first bytes of every chunk of one uploaded slice, taken from the staging ring as the
/// upload fills it.
///
/// Some host tables are keyed by a hash over such samples of a matrix the load uploads anyway.
/// Taking them here costs one small copy per chunk; taking them from the mapping afterwards costs
/// a page fault per chunk and, for a matrix the upload read with direct I/O, a second read of the
/// drive. The samples stand for a slice only when [`Self::heads_of`] accepts it: the same
/// address and length as the uploaded one, every byte of it staged once and in order.
pub struct ChunkHeads {
    /// Address and length of the sampled slice.
    pub(super) src: (usize, usize),
    pub(super) step: usize,
    pub(super) width: usize,
    /// Chunk `i`'s head at `[i * width..]`.
    pub(super) heads: Vec<u8>,
    /// Bytes of the slice staged so far (the pieces arrive in order, each byte once).
    next: usize,
    ok: bool,
}

impl ChunkHeads {
    /// For `src` in chunks of `step` bytes, `width` bytes each (`0 < width <= step`).
    pub fn new(src: &[u8], step: usize, width: usize) -> Self {
        let ok = width > 0 && width <= step;
        // Each chunk contributes at most its own length, including the final partial chunk.
        let bytes = if ok {
            src.len() / step * width + (src.len() % step).min(width)
        } else {
            0
        };
        Self {
            src: (src.as_ptr() as usize, src.len()),
            step,
            width,
            heads: vec![0u8; bytes],
            next: 0,
            ok,
        }
    }

    /// The heads of `src` as an upload in pieces took them, all in order. `None` when they are not
    /// as many bytes as `src` has.
    pub fn taken(src: &[u8], step: usize, width: usize, heads: Vec<u8>) -> Option<Self> {
        let want = Self::new(src, step, width);
        (want.ok && want.heads.len() == heads.len()).then_some(Self { heads, next: src.len(), ..want })
    }

    /// `staged` = the ring's copy of the piece of the slice that starts at `piece`.
    // TODO(proof #1217): complete() only after the pieces covered [0, len) exactly once,
    // in order; every head byte then equals the slice's byte at the same offset.
    pub fn feed(&mut self, piece: *const u8, staged: &[u8]) {
        let off = (piece as usize).wrapping_sub(self.src.0);
        let in_order = off == self.next
            && off
                .checked_add(staged.len())
                .is_some_and(|end| end <= self.src.1);
        if !self.ok || !in_order {
            self.ok = false;
            return;
        }
        let end = off + staged.len();
        let mut i = off / self.step;
        while i * self.step < end {
            let c0 = i * self.step;
            let (lo, hi) = (c0.max(off), (c0 + self.width).min(end));
            if lo < hi {
                self.heads[i * self.width + (lo - c0)..i * self.width + (hi - c0)]
                    .copy_from_slice(&staged[lo - off..hi - off]);
            }
            i += 1;
        }
        self.next = end;
    }

    /// Every byte of the slice was staged, once and in order.
    pub fn complete(&self) -> bool {
        self.ok && self.next == self.src.1
    }

    /// `bytes[c * step..][..width]` (shorter at the end of `bytes`) for every chunk `c` of
    /// `bytes.chunks(step)`, in order, without reading `bytes`. `None` unless `bytes` is the
    /// sampled slice itself (address and length), the samples are complete and they hold this
    /// grid (`step` a multiple of the sampled step, `width` no more than the sampled width):
    /// the caller then reads `bytes`.
    pub fn heads_of(
        &self,
        bytes: &[u8],
        step: usize,
        width: usize,
    ) -> Option<impl Iterator<Item = &[u8]>> {
        let same = (bytes.as_ptr() as usize, bytes.len()) == self.src;
        if !same || !self.complete() || width == 0 || width > self.width {
            return None;
        }
        if step == 0 || !step.is_multiple_of(self.step) {
            return None;
        }
        let (len, every, w) = (self.src.1, step / self.step, self.width);
        Some((0..len.div_ceil(step)).map(move |c| {
            let at = c * every * w;
            &self.heads[at..at + width.min(len - c * step)]
        }))
    }

    /// Reads `probes` chunks of `bytes`, evenly spread and the last one included, and compares
    /// them with the samples: a check of the whole path (file, offsets, order) that costs a
    /// handful of pages.
    pub fn agrees_with(&self, bytes: &[u8], probes: usize) -> bool {
        let Some(heads) = self.heads_of(bytes, self.step, self.width) else {
            return false;
        };
        let chunks = bytes.len().div_ceil(self.step);
        let every = chunks.div_ceil(probes.max(1)).max(1);
        heads.enumerate().all(|(c, head)| {
            let at = c * self.step;
            (c % every != 0 && c + 1 != chunks) || head == &bytes[at..at + head.len()]
        })
    }
}
