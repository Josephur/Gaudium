//! FP8 non-expert weights & FP8 KV-cache scaling helpers for Inkling 2 (`engine::inkling2`).
//!
//! Only the four attention projections of every layer (`W_qx`, `W_kx`, `W_vx`, `W_o`) run in FP8
//! (`fp8_143`, per-output-channel row scales + per-site static cast scales):
//! - Routed experts (`W13`, `W2`) already run quantized in W4 (NVFP4) / W8 (MXFP8).
//! - Small control/router/head projections (`W_router`, `W_sink`, `W_gd_*`, `W_gf_*`, `W_head`) stay
//!   BF16/F32 so token identity and routing decisions remain exact.
//! - Calibration (`--fp8-calibrate`) runs the BF16 prefill recipes and reads back `A_xq`,
//!   `A_xk`/`A_xv` (when distinct), and `A_core` per layer application (`A<a>_*`).

use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use super::packer::IkPacker;
use super::{ik_heads_width, IkDims};
use crate::core::kv_cache::ik_kv8_fit_mul;
use crate::engine::fp8_graph::{
    site_of_cast_scale, split_layer_name, ActCalibrator, WeightPrecision,
};
use crate::fp8::{cache_load_fp8, cache_store_fp8, quantize_rows_bf16, ActScale};
use crate::synapse::device::HpuDevice;
use crate::verified::IkPrecReq;

/// Layer projections quantized to `fp8_143` under `--precision fp8` for Inkling 2.
pub const IK_FP8_WEIGHTS: &[&str] = &["W_qx", "W_kx", "W_vx", "W_o"];

/// Converts CLI/config [`WeightPrecision`] to the verified Bend enum [`IkPrecReq`], refusing
/// precision modes not wired for Inkling 2.
pub fn trunk_prec_req(p: WeightPrecision) -> Result<IkPrecReq, String> {
    // TODO(rusty-bends-overhaul): extend IkPrecReq / ikf_decide_weights if hybrid-moe-fp8 is wired for Inkling 2
    match p {
        WeightPrecision::Auto => Ok(IkPrecReq::IkPrecAuto),
        WeightPrecision::Bf16 => Ok(IkPrecReq::IkPrecBf16),
        WeightPrecision::Fp8 => Ok(IkPrecReq::IkPrecFp8),
        WeightPrecision::HybridMoeFp8 => Err(
            "--precision hybrid-moe-fp8 is currently only wired for Qwen4-MoE (not Inkling2); use auto, bf16, or fp8"
                .into(),
        ),
        WeightPrecision::Fp8WoBf16 => Err("--precision fp8-wo-bf16 runs on Direct Qwen4 only (not Inkling2); use auto, bf16, or fp8".into()),
        WeightPrecision::Lbf16 => Err(
            "--precision lbf16 is currently only wired for Direct Muse Glimmer (not Inkling2); use auto, bf16, or fp8"
                .into(),
        ),
    }
}

/// Whether tensor `name` (`L<l>_<W>`) is one of Inkling 2's FP8-quantized projections.
pub fn is_ik_fp8_weight(name: &str) -> bool {
    matches!(split_layer_name(name), Some((Some(_), what)) if IK_FP8_WEIGHTS.contains(&what))
}

/// `(output channels N, input features K)` of layer `l`'s matrix `what` (device layout `{K, N}`).
pub fn ik_matrix_shape(d: &IkDims, l: usize, what: &str) -> Option<(u64, u64)> {
    match what {
        "W_qx" => Some((d.qw, d.hid)),
        "W_kx" | "W_vx" => Some((d.kxw(d.layer_sliding(l)), d.hid)),
        "W_o" => Some((d.hid, ik_heads_width(d.nh))),
        _ => None,
    }
}

/// Every activation site name required in the trunk calibration table for `d`.
pub fn required_trunk_sites(d: &IkDims) -> Vec<String> {
    let mut sites = Vec::new();
    for a in d.run_apps() {
        sites.push(format!("A{}_xq", a.index));
        if !a.sliding || a.msgs {
            sites.push(format!("A{}_xk", a.index));
            sites.push(format!("A{}_xv", a.index));
        }
        sites.push(format!("A{}_core", a.index));
    }
    sites
}

/// Validates that `act` contains every trunk site required by `d`.
pub fn check_trunk_act_table(
    d: &IkDims,
    act: &BTreeMap<String, ActScale>,
    path: &Path,
) -> Result<(), String> {
    let missing: Vec<String> = required_trunk_sites(d)
        .into_iter()
        .filter(|s| !act.contains_key(s))
        .collect();
    if !missing.is_empty() {
        return Err(format!(
            "Inkling 2 FP8 activation-scale table {} is missing {} site(s) (first: '{}'); regenerate with `gaudium --fp8-calibrate`",
            path.display(),
            missing.len(),
            missing[0]
        ));
    }
    Ok(())
}

/// Deterministic power-of-two FP8 KV-cache multipliers `(q_mul_s, q_mul_g, k_mul, v_mul, p_mul)`:
/// derived from `qk_clip`, `tau(max_ctx)`, RMS-norm bound `sqrt(128)`, and `max(P) = 1.0`.
pub fn kv8_multipliers(d: &IkDims, max_ctx: u64) -> Result<(f32, f32, f32, f32, f32), String> {
    let x = ((max_ctx.max(1) as f32) / (d.log_floor.max(1) as f32)).max(1.0);
    let tau_max = 1.0 + d.log_alpha * x.ln();
    let q_mul_s = ik_kv8_fit_mul(d.qk_clip, false)?;
    let q_mul_g = ik_kv8_fit_mul(d.qk_clip * tau_max, false)?;
    let k_mul = ik_kv8_fit_mul(d.qk_clip, false)?;
    let v_mul = ik_kv8_fit_mul(128.0f32.sqrt(), false)?;
    let p_mul = ik_kv8_fit_mul(1.0, true)?;
    Ok((q_mul_s, q_mul_g, k_mul, v_mul, p_mul))
}

/// Counters of one FP8 weight pack pass.
#[derive(Debug, Clone, Copy, Default)]
pub struct IkFp8Stats {
    pub matrices: usize,
    pub from_cache: usize,
    pub codes: u64,
    pub seconds: f64,
}

/// Device-weight packer for Inkling 2 under `--precision fp8`, wrapping [`IkPacker`].
pub struct IkFp8Packer<'a, 'p> {
    base: &'p IkPacker<'a>,
    dims: &'p IkDims,
    act: BTreeMap<String, ActScale>,
    cache_dir: Option<PathBuf>,
    threads: usize,
    memo: RefCell<Option<(String, Vec<f32>)>>,
    stats: RefCell<IkFp8Stats>,
}

impl<'a, 'p> IkFp8Packer<'a, 'p> {
    pub fn new(
        base: &'p IkPacker<'a>,
        dims: &'p IkDims,
        act: BTreeMap<String, ActScale>,
        cache_dir: Option<PathBuf>,
    ) -> Self {
        let threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .clamp(1, 16);
        Self {
            base,
            dims,
            act,
            cache_dir,
            threads,
            memo: RefCell::new(None),
            stats: RefCell::new(IkFp8Stats::default()),
        }
    }

    pub fn stats(&self) -> IkFp8Stats {
        *self.stats.borrow()
    }

    fn cache_key(&self, name: &str, what: &str) -> String {
        // W_vx permutes value rows differently when KV8 is active; keep its cache distinct.
        if what == "W_vx" && self.dims.kv_fp8 {
            format!("{name}_kv8")
        } else {
            name.to_owned()
        }
    }

    fn quantised(&self, name: &str, l: usize, what: &str) -> Result<(Vec<u8>, Vec<f32>), String> {
        let (n, k) = ik_matrix_shape(self.dims, l, what)
            .ok_or_else(|| format!("'{name}' is not an FP8 matrix of Inkling 2"))?;
        let (n, k) = (n as usize, k as usize);
        let ckey = self.cache_key(name, what);
        let t0 = Instant::now();
        if let Some(dir) = &self.cache_dir {
            if let Some(hit) = cache_load_fp8(dir, &ckey, n, k)
                .map_err(|e| format!("read FP8 cache {}: {e}", dir.display()))?
            {
                let mut st = self.stats.borrow_mut();
                st.matrices += 1;
                st.from_cache += 1;
                st.codes += (n * k) as u64;
                st.seconds += t0.elapsed().as_secs_f64();
                return Ok(hit);
            }
        }
        let bf = self.base.pack(name)?;
        if bf.len() != n * k * 2 {
            return Err(format!(
                "weight '{name}' has {} bytes, expected BF16 {n} x {k}",
                bf.len()
            ));
        }
        let vals: Vec<u16> = bf
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| u16::from_le_bytes(c))
            .collect();
        drop(bf);
        let (w8, scale, _) = quantize_rows_bf16(&vals, n, k, self.threads)
            .map_err(|e| format!("weight '{name}': {e}"))?;
        if let Some(dir) = &self.cache_dir {
            cache_store_fp8(dir, &ckey, &w8, &scale)
                .map_err(|e| format!("write FP8 cache {}: {e}", dir.display()))?;
        }
        let mut st = self.stats.borrow_mut();
        st.matrices += 1;
        st.codes += (n * k) as u64;
        st.seconds += t0.elapsed().as_secs_f64();
        Ok((w8, scale))
    }

    /// Packs device weight or static activation-scale tensor `name`.
    pub fn pack(&self, name: &str) -> Result<Cow<'a, [u8]>, String> {
        if !self.dims.fp8 {
            return self.base.pack(name);
        }
        if name.starts_with('A') && (name.ends_with("_cs") || name.ends_with("_sa")) {
            let (site, is_cs) = site_of_cast_scale(name).ok_or_else(|| {
                format!("unexpected Inkling 2 activation scale tensor '{name}'")
            })?;
            let a = self.act.get(site).ok_or_else(|| {
                format!("Inkling 2 FP8 table has no site '{site}' (tensor '{name}')")
            })?;
            let v = if is_cs { a.cs() } else { a.sa() };
            return Ok(Cow::Owned(v.to_le_bytes().to_vec()));
        }
        let Some((Some(l), what)) = split_layer_name(name) else {
            return self.base.pack(name);
        };
        if let Some(w) = what.strip_suffix("_scale") {
            if IK_FP8_WEIGHTS.contains(&w) {
                let wname = &name[..name.len() - "_scale".len()];
                let memo = self.memo.borrow_mut().take();
                let scale = match memo {
                    Some((m, s)) if m == wname => s,
                    _ => self.quantised(wname, l, w)?.1,
                };
                let mut out = Vec::with_capacity(scale.len() * 4);
                for s in scale {
                    out.extend_from_slice(&s.to_le_bytes());
                }
                return Ok(Cow::Owned(out));
            }
        }
        if IK_FP8_WEIGHTS.contains(&what) {
            let (w8, scale) = self.quantised(name, l, what)?;
            *self.memo.borrow_mut() = Some((name.to_owned(), scale));
            return Ok(Cow::Owned(w8));
        }
        self.base.pack(name)
    }
}

/// Folds the attention input/output sites of prefill application `app_idx` (`tv` valid rows) into `cal`.
/// The caller has synchronised the compute stream after the application's launch.
#[allow(clippy::too_many_arguments)]
pub(crate) fn calibrate_ik_app(
    cal: &mut ActCalibrator,
    dev: &HpuDevice,
    d: &IkDims,
    scratch: &BTreeMap<String, u64>,
    app_idx: usize,
    sliding: bool,
    msgs: bool,
    rows: u64,
) -> Result<(), String> {
    let obs = |cal: &mut ActCalibrator, key: &str, site: &str, feat: u64| -> Result<(), String> {
        let &addr = scratch
            .get(key)
            .ok_or_else(|| format!("calibration: prefill scratch has no buffer '{key}'"))?;
        cal.observe(dev, site, addr, feat, rows)
    };
    obs(cal, "A_xq", &format!("A{app_idx}_xq"), d.hid)?;
    if !sliding || msgs {
        obs(cal, "A_xk", &format!("A{app_idx}_xk"), d.hid)?;
        obs(cal, "A_xv", &format!("A{app_idx}_xv"), d.hid)?;
    }
    obs(cal, "A_core", &format!("A{app_idx}_core"), ik_heads_width(d.nh))?;
    if app_idx == 0 {
        cal.add_rows(rows);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::inkling2::packer::{ExpertRows, IkSource};
    use crate::verified::IkPrecReq;

    struct DummyIkSource;

    impl IkSource for DummyIkSource {
        fn bf16(&self, _suffix: &str, shape: &[u64]) -> Result<Cow<'_, [u8]>, String> {
            let elems: usize = shape.iter().map(|&x| x as usize).product();
            let mut out = Vec::with_capacity(elems * 2);
            for i in 0..elems {
                let bits: u16 = if i % 2 == 0 { 0x3F80 } else { 0xBF80 };
                out.extend_from_slice(&bits.to_le_bytes());
            }
            Ok(Cow::Owned(out))
        }

        fn f32s(&self, _suffix: &str, elems: u64) -> Result<Vec<f32>, String> {
            Ok(vec![0.0; elems as usize])
        }

        fn experts(
            &self,
            _l: usize,
            _key: &str,
            _ne: u64,
            _rows: u64,
            _cols: u64,
        ) -> Result<Box<dyn ExpertRows + '_>, String> {
            Err("unused in FP8 non-expert packer test".into())
        }
    }

    fn test_dims(fp8: bool, kv_fp8: bool) -> IkDims {
        IkDims::from_spec(&super::super::tests::mini(), 8)
            .unwrap()
            .with_fp8(fp8)
            .with_kv_fp8(kv_fp8, 262_144)
            .unwrap()
    }

    #[test]
    fn trunk_prec_req_and_fp8_weight_names() {
        assert_eq!(trunk_prec_req(WeightPrecision::Auto).unwrap(), IkPrecReq::IkPrecAuto);
        assert_eq!(trunk_prec_req(WeightPrecision::Bf16).unwrap(), IkPrecReq::IkPrecBf16);
        assert_eq!(trunk_prec_req(WeightPrecision::Fp8).unwrap(), IkPrecReq::IkPrecFp8);
        let err = trunk_prec_req(WeightPrecision::HybridMoeFp8).unwrap_err();
        assert!(err.contains("hybrid-moe-fp8") && err.contains("Inkling2"), "{err}");

        for name in ["L0_W_qx", "L5_W_kx", "L5_W_vx", "L11_W_o"] {
            assert!(is_ik_fp8_weight(name), "{name}");
        }
        for name in ["L0_W_sink", "L0_W_router", "L0_W_gate", "W_head", "embed"] {
            assert!(!is_ik_fp8_weight(name), "{name}");
        }

        let d = test_dims(true, false);
        assert_eq!(ik_matrix_shape(&d, 0, "W_qx"), Some((d.qw, d.hid)));
        assert_eq!(ik_matrix_shape(&d, 0, "W_kx"), Some((d.kxw(true), d.hid)));
        assert_eq!(ik_matrix_shape(&d, 5, "W_vx"), Some((d.kxw(false), d.hid)));
        assert_eq!(
            ik_matrix_shape(&d, 0, "W_o"),
            Some((d.hid, ik_heads_width(d.nh)))
        );
        assert_eq!(ik_matrix_shape(&d, 0, "W_router"), None);
    }

    #[test]
    fn required_trunk_sites_and_table_validation() {
        let d = test_dims(true, false);
        let sites = required_trunk_sites(&d);
        assert!(sites.contains(&"A0_xq".to_string()));
        assert!(!sites.contains(&"A0_xk".to_string()));
        assert!(sites.contains(&"A5_xk".to_string()));
        assert!(sites.contains(&"A5_xv".to_string()));
        assert!(sites.contains(&"A5_core".to_string()));

        let mut act = BTreeMap::new();
        for s in &sites {
            act.insert(
                s.clone(),
                ActScale {
                    k: 1,
                    amax: 1.0,
                    rms: 0.25,
                },
            );
        }
        check_trunk_act_table(&d, &act, Path::new("/tmp/act_scales_lc.txt")).unwrap();
        act.remove("A5_xk");
        let err = check_trunk_act_table(&d, &act, Path::new("/tmp/act_scales_lc.txt")).unwrap_err();
        assert!(err.contains("A5_xk"), "{err}");
    }

    #[test]
    fn kv8_multipliers_are_exact_powers_of_two() {
        let d = test_dims(false, true);
        let (qs, qg, k, v, p) = kv8_multipliers(&d, 262_144).unwrap();
        for (name, val) in [("qs", qs), ("qg", qg), ("k", k), ("v", v), ("p", p)] {
            assert!(val > 0.0 && val.is_finite(), "{name}={val}");
            assert_eq!(val.to_bits() & ((1 << 23) - 1), 0, "{name}={val} not pow2");
        }
        assert!(qg <= qs, "qg={qg} qs={qs}");
    }

    #[test]
    fn fp8_packer_w_vx_cache_key_and_memo() {
        let src = DummyIkSource;
        let d_bfkv = test_dims(true, false);
        let d_kv8 = test_dims(true, true);
        let base_bfkv = IkPacker::new(&src, &d_bfkv, 8192);
        let base_kv8 = IkPacker::new(&src, &d_kv8, 8192);

        let mut act = BTreeMap::new();
        act.insert(
            "A0_xq".to_string(),
            ActScale {
                k: -2,
                amax: 0.5,
                rms: 0.1,
            },
        );
        let tmp = std::env::temp_dir().join(format!("gaudium_ikfp8_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let p_bfkv = IkFp8Packer::new(&base_bfkv, &d_bfkv, act.clone(), Some(tmp.clone()));
        let p_kv8 = IkFp8Packer::new(&base_kv8, &d_kv8, act, Some(tmp.clone()));
        assert_eq!(p_bfkv.cache_key("L0_W_vx", "W_vx"), "L0_W_vx");
        assert_eq!(p_kv8.cache_key("L0_W_vx", "W_vx"), "L0_W_vx_kv8");
        assert_eq!(p_kv8.cache_key("L0_W_qx", "W_qx"), "L0_W_qx");

        // Cast scales
        let cs = p_kv8.pack("A0_xq_cs").unwrap();
        let sa = p_kv8.pack("A0_xq_sa").unwrap();
        assert_eq!(cs.len(), 4);
        assert_eq!(sa.len(), 4);

        // Quantized pack populates memo & disk cache, distinct for kv8 vs bfkv
        let w = p_kv8.pack("L0_W_vx").unwrap();
        let s = p_kv8.pack("L0_W_vx_scale").unwrap();
        assert_eq!(w.len(), (d_kv8.kxw(true) * d_kv8.hid) as usize);
        assert_eq!(s.len(), (d_kv8.kxw(true) * 4) as usize);
        assert_eq!(p_kv8.stats().matrices, 1);

        let p_kv8_2 = IkFp8Packer::new(&base_kv8, &d_kv8, BTreeMap::new(), Some(tmp.clone()));
        let _ = p_kv8_2.pack("L0_W_vx").unwrap();
        assert_eq!(p_kv8_2.stats().from_cache, 1);

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
