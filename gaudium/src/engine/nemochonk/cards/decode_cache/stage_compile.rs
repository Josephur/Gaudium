//! The stand-in launches of a plan that is only looked at.

use super::stage_plan::PinnedLauncher;
use crate::engine::direct_abi::Pinned;
use crate::engine::nemochonk::experts::direct_kernels::{KernelLauncher, K};
use g2cf_exec::arena::{Span, CACHE_LINE};
use g2cf_exec::tpc::{IndexSpace, Launch, Tensor};

/// Span-and-kernel discovery launcher used strictly by the offline probe pass (never submitted).
pub(in crate::engine::nemochonk::cards) struct ProbeLauncher(Launch);

impl ProbeLauncher {
    pub(in crate::engine::nemochonk::cards) fn new() -> Result<Self, String> {
        dummy_launch().map(Self)
    }
}

impl KernelLauncher for ProbeLauncher {
    fn launch(
        &self,
        _k: K,
        _v: &[(Span, &[u32])],
        _sc: &[u32],
        _sp: IndexSpace,
    ) -> Result<Launch, String> {
        Ok(self.0.clone())
    }
}
impl PinnedLauncher for ProbeLauncher {
    fn launch_pinned(&self, _p: &Pinned, _t: &[Tensor], _sc: &[u32]) -> Result<Launch, String> {
        Ok(self.0.clone())
    }
}

/// Zero-cost placeholder `Launch` used strictly by the span-discovery probe pass (never submitted).
pub(in crate::engine::nemochonk::cards) fn dummy_launch() -> Result<Launch, String> {
    use crate::engine::direct_abi::ONE;
    use g2cf_exec::arena::Arena;
    use g2cf_exec::kernel::Kernel;
    use g2cf_exec::tpc::{Cache, Element, KernelSpec, Operand, Tensor, KERNEL_BYTES};
    static NO_TEXT: [u8; 32] = [0; 32];
    let data = Arena::hbm(0x1001_6080_0000_0000, CACHE_LINE)
        .map_err(|e| format!("probe data arena: {e}"))?
        .backing();
    let code = Arena::hbm(0x1001_60f8_0000_0000, KERNEL_BYTES)
        .map_err(|e| format!("probe code arena: {e}"))?
        .backing();
    let spec = KernelSpec {
        text_sha384: g2cf_proto::crypto::sha384(&NO_TEXT),
        operands: &[Operand::Input(Element::I32)],
        scalar_words: 0,
        validate: |_, _, _| Ok(()),
    };
    let kernel = Kernel::binary(&NO_TEXT).map_err(|e| format!("probe kernel: {e}"))?;
    let k = spec
        .authenticate(kernel)
        .map_err(|e| format!("probe authenticate: {e}"))?;
    let t = Tensor::dense(
        data.subspan(0, 4).map_err(|e| format!("probe tensor span: {e}"))?,
        &[1],
    )
    .map_err(|e| format!("probe tensor: {e}"))?;
    k.launch(&[data, code], code, &[t], &[], ONE, Cache::Prefetch)
        .map_err(|e| format!("probe launch: {e}"))
}
