//! Consume all eight down-projection rows in SRAM using the Wave reduction.
//! The shared expert and router weights come from the parallel branches.
use super::{
    experts::{tpc_page, Page, ONE},
    finite, EXPERTS, PAGE, POISON,
};
use crate::synapse::ffi::SynDataType;
use g2cf_exec::{
    arena::{Arena, Span, CACHE_LINE, SRAM_BYTES},
    packets::PacketError,
    tpc::{Authenticated, Cache, Element::*, KernelSpec, Operand::*, Tensor, KERNEL_BYTES},
};
type Result<T> = std::result::Result<T, String>;
pub(super) const SPACE: u64 = 16 << 10;
const INPUTS: usize = 3;
const FIELDS: usize = INPUTS + 1;
pub(super) const DATA: [(&str, SynDataType, [u64; 2]); FIELDS] = [
    ("L0_mw_pos", SynDataType::Int32, [8, 1]),
    ("L0_rw", SynDataType::Float, [8, 1]),
    ("L0_mo", SynDataType::Bf16, [2048, 1]),
    ("L0_mlp_sr", SynDataType::Bf16, [2048, 1]),
];

pub(super) const fn bytes(i: usize) -> usize {
    let (_, ty, [x, y]) = DATA[i];
    (x * y) as usize
        * if matches!(ty, SynDataType::Bf16) {
            2
        } else {
            4
        }
}
pub(super) const SIZE: usize = {
    let mut i = 0;
    let mut len = 0;
    while i < FIELDS {
        len += bytes(i);
        i += 1;
    }
    len
};

// TODO(rusty-bends-overhaul): The slot map is the exact K=0 permutation and every FP32 weight is finite.
pub(super) fn validate(data: &[u8]) -> Result<()> {
    if data.len() != SIZE {
        return Err("incorrect expert reduction size".into());
    }
    let (pos, rest) = data.split_at(bytes(0));
    for (slot, word) in pos.as_chunks::<4>().0.iter().enumerate() {
        if u32::from_le_bytes(*word) != slot as u32 {
            return Err("noncanonical K=0 slot position".into());
        }
    }
    let (w, bf16) = rest.split_at(bytes(1));
    if w.as_chunks::<4>()
        .0
        .iter()
        .any(|&b| !f32::from_le_bytes(b).is_finite())
    {
        return Err("nonfinite route weight".into());
    }
    finite(&[bf16])
}

// Audited with the TPC disassembler. This exact text has no special-function
// lookup instructions. Do not admit lookup programs before coefficient setup.
pub(super) const NAME: &str = "moe_mcomb_gaudi2.o";
pub(super) const KERNEL: KernelSpec<'static> = KernelSpec {
    text_sha384: [
        0x82, 0x72, 0x02, 0x68, 0xf6, 0xf6, 0x88, 0x94, 0xb5, 0x8c, 0x70, 0x81, 0xaf, 0x2c, 0x11,
        0xeb, 0xfb, 0xf2, 0x82, 0xbe, 0x41, 0x3f, 0x8a, 0xb9, 0x40, 0x8e, 0xd7, 0xe2, 0x0b, 0xd8,
        0xd9, 0xb5, 0x93, 0xee, 0x2b, 0x08, 0xb0, 0xf8, 0xc4, 0x61, 0x28, 0x44, 0x05, 0x8f, 0x30,
        0x6f, 0xd4, 0x65,
    ],
    operands: &[
        Input(Bf16),
        Input(I32),
        Input(F32),
        Input(Bf16),
        Output(Bf16),
    ],
    scalar_words: 1,
    validate: |t, s, g| {
        let dims = [[2048, 8], [8, 1], [8, 1], [2048, 1], [2048, 1]];
        if t.len() != dims.len() || s != [8] || g != &ONE {
            return Err(PacketError::Job);
        }
        for (tensor, shape) in t.iter().zip(dims) {
            if *tensor != Tensor::dense(tensor.buffer, &shape)? {
                return Err(PacketError::Job);
            }
        }
        Ok(())
    },
};

pub(super) struct Reduction {
    pub start: Vec<u8>,
    expected: Vec<u8>,
    pub(super) fields: Vec<Tensor>,
}
impl Reduction {
    // TODO(rusty-bends-overhaul): Inputs are immutable, guards separate every tensor, and reference outputs are never uploaded.
    pub fn new(span: Span, data: &[u8]) -> Result<Self> {
        let base = Arena::sram(SRAM_BYTES)
            .map_err(|e| e.to_string())?
            .backing();
        Self::in_region(base, span, data)
    }

    pub(super) fn in_region(base: Span, span: Span, data: &[u8]) -> Result<Self> {
        validate(data)?;
        if span.bytes() != SPACE || !base.contains(span) {
            return Err("invalid handoff reservation".into());
        }
        let mut start = vec![POISON; SPACE as usize];
        let mut expected = start.clone();
        let mut fields = vec![];
        let mut offset = CACHE_LINE;
        let mut source = 0;
        for (i, (_, _, shape)) in DATA.iter().enumerate() {
            let n = bytes(i);
            let region = span.subspan(offset, n as u64).map_err(|e| e.to_string())?;
            let view =
                Tensor::dense(region, &shape.map(|x| x as u32)).map_err(|e| e.to_string())?;
            fields.push(view);
            let range = offset as usize..offset as usize + n;
            let src = &data[source..source + n];
            expected[range.clone()].copy_from_slice(src);
            if i < INPUTS {
                start[range].copy_from_slice(src);
            }
            source += n;
            offset = (offset + n as u64).next_multiple_of(CACHE_LINE) + CACHE_LINE;
        }
        if offset > SPACE {
            return Err("reduction guard outside reservation".into());
        }
        Ok(Self {
            start,
            expected,
            fields,
        })
    }
    pub fn verify(&self, bytes: &[u8]) -> Result<()> {
        if bytes != self.expected {
            let first = bytes.iter().zip(&self.expected).position(|(a, b)| a != b);
            return Err(format!(
                "expert reduction data or guard changed at byte {first:?}"
            ));
        }
        Ok(())
    }
    pub fn program(
        &self,
        kernel: &Authenticated<'_>,
        code: Span,
        page: Span,
        products: Span,
    ) -> Result<Page> {
        let sram = Arena::sram(SRAM_BYTES)
            .map_err(|e| e.to_string())?
            .backing();
        if products.bytes() != super::ROW as u64 * EXPERTS as u64
            || !sram.contains(products)
            || self.fields.iter().any(|t| t.buffer.overlaps(products))
            || page.bytes() != PAGE
            || code.bytes() != KERNEL_BYTES
        {
            return Err("invalid expert reduction memory".into());
        }
        let y = Tensor::dense(products, &[2048, 8]).map_err(|e| e.to_string())?;
        let t = &self.fields;
        let launch = kernel
            .launch(
                &[sram, code, page],
                code,
                &[y, t[0], t[1], t[2], t[3]],
                &[EXPERTS as u32],
                ONE,
                Cache::Prefetch,
            )
            .map_err(|e| e.to_string())?;
        let (job, image) = tpc_page(page, &launch)?;
        Ok(Page { page, image, job })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn reference() -> Vec<u8> {
        let mut x = vec![0; SIZE];
        for i in 0..8 {
            x[i * 4] = i as u8;
        }
        x
    }
    #[test]
    fn reduction_rejects_wrong_text_and_overlapping_programs() {
        use g2cf_exec::kernel::Kernel;
        let text = [0; 32];
        assert!(KERNEL.authenticate(Kernel::binary(&text).unwrap()).is_err());
        let mut spec = KERNEL;
        spec.text_sha384 = g2cf_proto::crypto::sha384(&text);
        let kernel = spec.authenticate(Kernel::binary(&text).unwrap()).unwrap();
        let mut arena = Arena::sram(SRAM_BYTES).unwrap();
        let storage = arena.scratch(SPACE, CACHE_LINE).unwrap();
        let y = arena.scratch((2048 * 8 * 2) as u64, CACHE_LINE).unwrap();
        let mut hbm = Arena::hbm(0x1001_6000_5000_0000, 1 << 20).unwrap();
        let code = hbm.persistent(KERNEL_BYTES, KERNEL_BYTES).unwrap();
        let pages = hbm.persistent(PAGE, PAGE).unwrap();
        let h = Reduction::new(storage, &reference()).unwrap();
        let cmd = h.program(&kernel, code, pages, y).unwrap();
        assert_eq!(cmd.job.program, pages.address());
        assert_eq!(cmd.job.completions, 24);
        assert!(!cmd.job.per_engine);
        assert!(h.program(&kernel, code, pages, h.fields[0].buffer).is_err());
        assert!(h
            .program(&kernel, code, code.subspan(0, PAGE).unwrap(), y)
            .is_err());
    }
    #[test]
    fn malformed_positions_scales_and_short_data_fail() {
        let mut x = reference();
        validate(&x).unwrap();
        assert!(validate(&x[1..]).is_err());
        x[0] = 1;
        assert!(validate(&x).is_err());
        x[0] = 0;
        x[32..36].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(validate(&x).is_err());
    }
    #[test]
    fn reference_never_initializes_outputs_and_inactive_bytes_are_guarded() {
        let mut arena = Arena::sram(SRAM_BYTES).unwrap();
        let storage = arena.scratch(SPACE, CACHE_LINE).unwrap();
        let h = Reduction::new(storage, &reference()).unwrap();
        for t in &h.fields[INPUTS..] {
            let off = (t.buffer.address() - storage.address()) as usize;
            assert!(h.start[off..off + t.buffer.bytes() as usize]
                .iter()
                .all(|&x| x == POISON));
        }
        assert!(h.verify(&h.start).is_err());
        h.verify(&h.expected).unwrap();
        let mut bad = h.expected.clone();
        bad[0] = 0;
        assert!(h.verify(&bad).is_err());
        assert!(Reduction::new(storage.subspan(0, SPACE - 128).unwrap(), &reference()).is_err());
    }
}
