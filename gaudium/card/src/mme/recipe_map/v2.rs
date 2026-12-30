//! The activation map for the second bucket protocol of the MME firmware, read from a compiled recipe.
//!
//! Mode 3 replaces A, B, COUT0, two valid-element bounds and (FP8 only)
//! the exponent bias. It cannot repair a tiled, strided or transposed A/C.
//! Reconstruct the static register state independently for both engines.
//!
//! Tier B: Gaudi Grimoire, Gaudi 2 `specs/gaudi2/mme.h` (Mme::Desc,
//! MmeTensorDesc, MmeAguCoreDesc), `gaudi2_packets.h` (WREG forms).
//! Tier C: offline observations of 1.24.2 Qwen4 Wave recipes. The single
//! GEMM canary instead matches the G2CFirm V2 live fixture (Tier A).

use super::*;

/// Offsets into the launch workspace, in layer-major, then wave-major order.
/// A later wave can reuse storage. Never infer one wave's addresses from another.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WaveBuffersV2 {
    pub w12_a: u64,
    pub w12_c: u64,
    pub w3_a: u64,
    pub w3_c: u64,
}

pub fn parse_and_extract_wave_v2(
    bytes: &[u8],
    expected: &[WaveLayerExpectation],
    kernels: &WaveKernelDigests,
    static_m: u32,
) -> Result<(RecipeWaveMap, Vec<WaveBuffersV2>), String> {
    let audit = Audit::wave(expected, kernels.layout, static_m)?;
    let acts = parse_activations(bytes, Some(&audit))?;
    let map = extract_wave_map(&acts, expected, kernels)?;
    // extract_wave_map verified the same A/C starts and strides on both
    // engines against the actual gather, SwiGLU and combine tensor addresses.
    let mut buffers = Vec::new();
    for layer in &map.layers {
        for wave in 0..layer.n_waves {
            let w12 = layer.rtr_off + wave * layer.wave_stride;
            let w3 = w12 + layer.wave_slots;
            buffers.push(WaveBuffersV2 {
                w12_a: workspace(&acts.operand_a_eng0, w12)?,
                w12_c: workspace(&acts.operand_c_eng0, w12)?,
                w3_a: workspace(&acts.operand_a_eng0, w3)?,
                w3_c: workspace(&acts.operand_c_eng0, w3)?,
            });
        }
    }
    Ok((map, buffers))
}

// TODO(rusty-bends-overhaul): Only section 0 offsets bind to the launch's HBM workspace.
fn workspace(ops: &[Option<(OperandASpace, u64)>], i: u32) -> Result<u64, String> {
    match ops.get(i as usize) {
        Some(Some((OperandASpace::Section(0), off))) => Ok(*off),
        _ => Err(format!(
            "MME V2 activation {i} requires an HBM workspace operand"
        )),
    }
}

const FIRST: u32 = 0xb028; // brains, immediately after the matrix bases
const BIAS: u32 = 0xb298;
const WORDS: usize = ((BIAS - FIRST) / 4 + 1) as usize;
type Template = [u32; WORDS];

const fn index(reg: u32) -> usize {
    ((reg - FIRST) / 4) as usize
}

pub(super) enum Audit<'a> {
    Dense,
    Wave {
        names: HashMap<&'a str, usize>,
        templates: Box<[[Template; 2]; 2]>,
        fp8: bool,
    },
}

impl<'a> Audit<'a> {
    fn wave(
        expected: &'a [WaveLayerExpectation],
        layout: WaveTpcLayout,
        m: u32,
    ) -> Result<Self, String> {
        let fp8 = layout == WaveTpcLayout::Fp8;
        let mut names = HashMap::new();
        let input = u64::from(m) * if fp8 { 1 } else { 2 };
        let output = u64::from(m) * 2;
        // TODO(rusty-bends-overhaul): Each activation is a whole Qwen4 W12 or W3 template.
        if expected.is_empty() || !(1..=16).contains(&m) {
            return Err(format!(
                "MME V2 unsupported decode template height {m} or empty plan"
            ));
        }
        for e in expected {
            if !(1..=2).contains(&e.n_waves)
                || !(1..=64).contains(&e.wave_slots)
                || e.w12_a_stride != 2048 * input
                || e.w12_c_stride != 1024 * output
                || e.w3_a_stride != 512 * input
                || e.w3_c_stride != 2048 * output
                || names.insert(e.w12_tensor.as_str(), 0).is_some()
                || names.insert(e.w3_tensor.as_str(), 1).is_some()
            {
                return Err("MME V2 requires unique, contiguous Qwen4 W12 and W3 templates".into());
            }
        }
        let templates = Box::new([0, 1].map(|engine| {
            [
                wave_template(engine, fp8, m, false),
                wave_template(engine, fp8, m, true),
            ]
        }));
        Ok(Self::Wave {
            names,
            templates,
            fp8,
        })
    }

    pub(super) fn shadow(&self, engine: u32) -> Shadow<'_> {
        Shadow {
            audit: self,
            engine: engine as usize,
            image: [None; WORDS],
            fresh: 0,
            after_wave: false,
            switched: false,
        }
    }
}

// K, N and strides below are elements. B is stored as N rows of K (GEMM
// transpose-B). Both engines split N, each side of an engine producing
// 256 columns per iteration. W3 repeats in N, never in M or K.
// TODO(rusty-bends-overhaul): The two engines cover each valid output row once, with COUT1 off.
fn wave_template(engine: u32, fp8: bool, m: u32, w3: bool) -> Template {
    let (k, n) = if w3 { (512, 2048) } else { (2048, 1024) };
    let padded = m.next_multiple_of(2);
    let repeat = u32::from(w3);
    let mut words = [0; WORDS];
    let mut put = |reg, values: &[u32]| {
        let start = index(reg);
        words[start..start + values.len()].copy_from_slice(values);
    };
    // Brains, header, routing. Input dtype BF16 (9) or FP8-143 (12),
    // BF16 output, no inter-descriptor accumulation or second store.
    let header = if fp8 { 0x9c7e_0803 } else { 0x997e_0803 };
    put(
        FIRST,
        &[
            0xc0c0_c0c0 | repeat,
            0x00c2_c0c0,
            header,
            0x0102_0000,
            0x1075_9c3f,
            0x1035_9cbf,
        ],
    );
    // validElements[5], loopStride[5], roiSize[4], spatialStrides[4],
    // then four zero start offsets. Only the traversal rounds M to even.
    let tensor = |width, size, step0, step1, roi0, roi1, spatial| {
        [
            width, size, size, size, size, step0, step1, size, size, size, roi0, roi1, size, size,
            spatial, size, size, size,
        ]
    };
    put(0xb040, &tensor(k, m * k, 0, 128 * k, k, padded * k, 2 * k));
    put(0xb098, &tensor(k, n * k, 0, 1024 * k, k, n * k, k));
    put(0xb0f0, &tensor(n, m * n, 1024, 128 * n, 256, padded * n, n));
    put(0xb148, &[0x1bf7f, 0, 0x8000_0001, 0, 0x8000_0001]);
    // AGU offsets. Each of the four B ports takes a 64-column stripe.
    for side in 0..2 {
        let col = engine * 512 + side * 256;
        put(0xb160 + side * 20, &[side * k]);
        for (port, stripe) in [3, 0, 1, 2].into_iter().enumerate() {
            put(
                0xb188 + side * 20 + port as u32 * 40,
                &[(col + 64 * stripe) * k],
            );
        }
        for port in 0..2 {
            put(0xb22c + side * 20 + port * 40, &[col + port * 128]);
        }
    }
    put(0xb224, &[padded / 2 - 1, 63]);
    put(
        0xb27c,
        &[
            padded - 1,
            repeat,
            0x0069_000d,
            0x00ed_00ad,
            0x12d,
            0,
            repeat,
            if fp8 { 0x77 } else { 0 },
        ],
    );
    words
}

// The dense canary has the same K and N as W12 but stores B in K x N
// order. FP8 reads two interleaved rows of 128 columns per side.
fn dense_template(engine: u32) -> Template {
    let mut words = wave_template(engine, true, 16, false);
    words[index(0xb030)] = 0x9c7e_0801;
    words[index(0xb098)] = 1024;
    words[index(0xb0ac)] = 1024;
    words[index(0xb0b0)] = 0;
    words[index(0xb0c0)] = 128;
    for side in 0..2 {
        let col = engine * 512 + side * 256;
        for (port, stripe) in [3, 0, 1, 2].into_iter().enumerate() {
            let i = index(0xb184 + side * 20 + port as u32 * 40);
            words[i] = col + (stripe / 2) * 128;
            words[i + 1] = (stripe % 2) * 1024;
        }
    }
    words[index(0xb228)] = 1023;
    words[index(0xb284)] = 0x0069_0005;
    words
}

pub(super) struct Shadow<'a> {
    audit: &'a Audit<'a>,
    engine: usize,
    image: [Option<u32>; WORDS],
    fresh: u16,
    after_wave: bool,
    switched: bool,
}

impl Shadow<'_> {
    // TODO(rusty-bends-overhaul): No predicated, relocated or partial geometry update can pass.
    pub(super) fn observe(
        &mut self,
        source: u32,
        packet: &[u8],
        dw0: u32,
        dw1: u32,
    ) -> Result<(), String> {
        // Each yielded group must relinquish the static CQ exactly once,
        // after its last write, or the WD could commit a partial template.
        if self.switched {
            return Err("MME V2 packet after static CQ switch".into());
        }
        self.switched = dw1 & QMAN_SWITCH_BIT != 0;
        let (reg, count, offset) = match (dw1 >> 24) & 31 {
            QMAN_OP_WREG32 => ((dw1 >> 8) & 0xffff, 1, 0),
            QMAN_OP_WREG_BULK => ((dw1 >> 8) & 0xffff, 2 * (dw0 & 0xffff), 8),
            QMAN_OP_WREG64_SHORT | QMAN_OP_WREG64_LONG => {
                // The caller resolves both words of these base-relative writes.
                let reg = ((dw1 >> 10) & 0x3fff) << 2;
                if !matches!(
                    reg,
                    MME_REG_BASE_ADDR_A | MME_REG_BASE_ADDR_B | MME_REG_BASE_ADDR_C
                ) {
                    return Err(format!("MME V2 unexpected WREG64 target {reg:#x}"));
                }
                self.fresh |= 3 << ((reg - MME_REG_BASE_ADDR_C) / 4);
                return Ok(());
            }
            _ => return Ok(()),
        };
        if reg >= BIAS + 4 || reg + 4 * count <= MME_REG_BASE_ADDR_C {
            return Ok(());
        }
        if source != 1 || reg % 4 != 0 || dw1 & 0x3f != 0 {
            return Err(format!("MME V2 unsupported static write at {reg:#x}"));
        }
        for j in 0..count {
            let r = reg + 4 * j;
            let word = read_u32_le(packet, offset + j as usize * 4)?;
            if (MME_REG_BASE_ADDR_C..FIRST).contains(&r) {
                self.fresh |= 1 << ((r - MME_REG_BASE_ADDR_C) / 4);
            } else if (FIRST..=BIAS).contains(&r) {
                self.image[index(r)] = Some(word);
                self.fresh |= match r {
                    0xb044 => 1 << 6,
                    0xb0f4 => 1 << 7,
                    BIAS => 1 << 8,
                    _ => 0,
                };
            }
        }
        Ok(())
    }

    pub(super) fn finish(&mut self, operand_b: Option<&str>) -> Result<(), String> {
        if !std::mem::take(&mut self.switched) {
            return Err("MME V2 missing terminal static CQ switch".into());
        }
        let fresh = std::mem::take(&mut self.fresh);
        match self.audit {
            Audit::Dense => self.check_template(&dense_template(self.engine as u32)),
            Audit::Wave {
                names,
                templates,
                fp8,
            } => {
                if let Some(&phase) = operand_b.and_then(|name| names.get(name)) {
                    self.check_template(&templates[self.engine][phase])?;
                    self.after_wave = true;
                } else if std::mem::take(&mut self.after_wave) {
                    // BF16 does not patch bias. Every other overridden register
                    // must be reloaded even if the compiler believes it unchanged.
                    let mask = if *fp8 { 0x1ff } else { 0xff };
                    if fresh & mask != mask {
                        return Err(format!(
                            "dense descriptor inherits Wave registers ({fresh:#x}/{mask:#x})"
                        ));
                    }
                }
                Ok(())
            }
        }
    }

    fn check_template(&self, expected: &Template) -> Result<(), String> {
        for (i, (&got, &want)) in self.image.iter().zip(expected).enumerate() {
            if got != Some(want) {
                return Err(format!(
                    "register {:#x} = {got:#x?}, expected {want:#x}",
                    FIRST + i as u32 * 4
                ));
            }
        }
        Ok(())
    }
}

// The isolated 1.24.2 GEMM can have an unyielded TPC initialization blob.
// Match both exact command lists and that blob, never the relocated bases.
pub(super) fn dense_initialization_only(ts: &[u8], td: &[u8], patch: &[u8]) -> bool {
    ts.len() == 256
        && td.len() == 256
        && patch.len() == 160
        && sha256_hex(&[ts, td, &patch[32..]].concat())
            == "b6f955edd05ca39d0042ef8f9a84f70fe078ddff44090a88986e47697057608c"
}

pub fn audit_dense_fp8(bytes: &[u8]) -> Result<(), String> {
    let acts = parse_activations(bytes, Some(&Audit::Dense))?;
    let address = |name: &str| {
        acts.persist_tensor_addrs
            .get(name)
            .map(|&(sec, off)| (OperandASpace::Section(sec), off))
            .ok_or_else(|| format!("MME V2 dense canary missing {name}"))
    };
    let (a, b, c) = (address("A")?, address("B")?, address("C")?);
    if acts.total_mme_acts != 1
        || !acts.tpc_acts.is_empty()
        || a.0 == b.0
        || a.0 == c.0
        || b.0 == c.0
        || (a.1 | b.1 | c.1) != 0
        || acts.operand_a_eng0 != [Some(a)]
        || acts.operand_a_eng1 != [Some(a)]
        || acts.operand_b != [Some(("B".into(), 0))]
        || acts.operand_c_eng0 != [Some(c)]
        || acts.operand_c_eng1 != [Some(c)]
    {
        return Err("MME V2 dense canary requires one GEMM, A/B/C at distinct tensor starts and no TPC work".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layer() -> WaveLayerExpectation {
        WaveLayerExpectation {
            meta_tensor: "meta".into(),
            rtr_tensor: "router".into(),
            w12_tensor: "W12".into(),
            w3_tensor: "W3".into(),
            n_waves: 1,
            wave_slots: 64,
            w12_a_stride: 2048 * 8,
            w12_c_stride: 1024 * 16,
            w3_a_stride: 512 * 8,
            w3_c_stride: 2048 * 16,
            fp8_scales: None,
        }
    }

    #[test]
    fn templates_match_both_engine_shadows() {
        // SHA-256 of the 157 little-endian register values 0xb028..=0xb298
        // observed offline in the 1.24.2 T=8 Qwen4 Wave verification recipes.
        let mut snapshots = Vec::new();
        for fp8 in [false, true] {
            for engine in [0, 1] {
                for w3 in [false, true] {
                    snapshots.extend(
                        wave_template(engine, fp8, 8, w3)
                            .into_iter()
                            .flat_map(u32::to_le_bytes),
                    );
                }
            }
        }
        assert_eq!(
            sha256_hex(&snapshots),
            "dda202f33f40ed39f41a196a698e3254ce810933ecb637c0d821434bcfb2dca1"
        );

        // Independent snapshots from the live dense-bias canary.
        for (engine, expected) in [
            (
                0,
                "191dad9aa36517fa90362f85d6b5def6e9dc04d9cf7220f2369e53b5e5e52790",
            ),
            (
                1,
                "19a1408a398ba81adb2e6d9c80454ede68b3ad53b04a869d1ac2ba15f46ba3c8",
            ),
        ] {
            let bytes: Vec<_> = dense_template(engine)
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect();
            assert_eq!(sha256_hex(&bytes), expected);
        }
    }

    #[test]
    fn missing_or_changed_word_on_either_engine_refuses_the_patch() {
        let layers = [layer()];
        let audit = Audit::wave(&layers, WaveTpcLayout::Fp8, 8).unwrap();
        for engine in [0, 1] {
            let mut state = audit.shadow(engine);
            let image = wave_template(engine, true, 8, false);
            state.image = image.map(Some);
            for i in 0..WORDS {
                for invalid in [None, Some(image[i] ^ 1)] {
                    state.image[i] = invalid;
                    state.switched = true;
                    assert!(state.finish(Some("W12")).is_err());
                }
                state.image[i] = Some(image[i]);
            }
            state.switched = true;
            state.finish(Some("W12")).unwrap();
            // Descriptor shadow reuse is legal inside the same bucket group.
            state.switched = true;
            state.finish(Some("W12")).unwrap();
            // All three bases, both bounds and FP8 bias must be refreshed.
            for bit in 0..9 {
                state.after_wave = true;
                state.switched = true;
                state.fresh = 0x1ff ^ (1 << bit);
                assert!(state.finish(Some("dense")).is_err());
            }
            state.after_wave = true;
            state.switched = true;
            state.fresh = 0x1ff;
            state.finish(Some("dense")).unwrap();
        }
    }

    #[test]
    fn static_write_requires_unconditional_geometry_and_terminal_switch() {
        let mut s = Audit::Dense.shadow(0);
        let ctl = QMAN_OP_WREG32 << 24 | BIAS << 8;
        let pkt = 0x77u32.to_le_bytes();
        for bad in [ctl | 1, ctl | 0x20, ctl | (1 << 8)] {
            assert!(s.observe(1, &pkt, 0x77, bad).is_err());
        }
        assert!(s.observe(0, &pkt, 0x77, ctl).is_err());
        assert!(s
            .observe(1, &[0; 8], 1, QMAN_OP_WREG_BULK << 24 | FIRST << 8)
            .is_err());
        assert!(s.finish(None).is_err());
        s.observe(1, &pkt, 0x77, ctl | QMAN_SWITCH_BIT).unwrap();
        assert_eq!(s.image[index(BIAS)], Some(0x77));
        assert!(s.observe(1, &pkt, 0x77, ctl).is_err());
        assert!(s.finish(None).is_err());
        assert!(!dense_initialization_only(&[0; 256], &[0; 256], &[0; 160]));
    }

    #[test]
    fn workspace_geometry_and_shape_must_match() {
        let ops = [
            Some((OperandASpace::Section(0), 128)),
            Some((OperandASpace::Section(1), 128)),
            Some((OperandASpace::Raw, 128)),
            None,
        ];
        assert_eq!(workspace(&ops, 0), Ok(128));
        for i in 1..=4 {
            assert!(workspace(&ops, i).is_err());
        }
        let mut layers = [layer()];
        for m in [0, 7, 17] {
            assert!(Audit::wave(&layers, WaveTpcLayout::Fp8, m).is_err());
        }
        assert!(Audit::wave(&layers, WaveTpcLayout::Bf16, 8).is_err());
        layers[0].n_waves = u32::MAX;
        assert!(Audit::wave(&layers, WaveTpcLayout::Fp8, 8).is_err());
        layers[0].n_waves = 2;
        layers[0].wave_slots = u32::MAX;
        assert!(Audit::wave(&layers, WaveTpcLayout::Fp8, 8).is_err());
        layers[0].wave_slots = 64;
        layers[0].w3_c_stride += 1;
        assert!(Audit::wave(&layers, WaveTpcLayout::Fp8, 8).is_err());
        assert!(Audit::wave(&[layer(), layer()], WaveTpcLayout::Fp8, 8).is_err());
    }

    #[test]
    fn v2_rejects_null_commit_and_stock_patches() {
        let dma = ECB_CMD_SCHED_DMA | (2 << 5) | (MME_WD_CTXT_BYTES as u32) << 8;
        let mut ctxt = [0; MME_WD_CTXT_BYTES];
        let mut words = [16 << 8, dma, 0, ECB_CMD_WD_FENCE_AND_EXE];
        let decode = |w: [u32; 4], c: &[u8]| {
            let list: Vec<_> = w.into_iter().flat_map(u32::to_le_bytes).collect();
            decode_dynamic_mme_wds(&list, c, true)
        };
        ctxt[..4].copy_from_slice(&0x83ffu32.to_le_bytes());
        assert!(decode(words, &ctxt).is_err());
        ctxt[..4].copy_from_slice(&0x03ffu32.to_le_bytes());
        assert_eq!(decode(words, &ctxt).unwrap().len(), 1);
        words[3] |= 1 << 17;
        assert!(decode(words, &ctxt).is_err());
    }
}
