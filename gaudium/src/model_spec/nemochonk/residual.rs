//! What each sublayer reads from the wide-residual stream and writes to it.

use super::{cadd, SpecError};
use super::tensor::TensorSpec;

/// Point along a decoder block's execution at which the `num_residuals` wide residual streams
/// are read or updated.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ResidualStage {
    /// Streams entering the block before its mixer writes.
    BlockInput,
    /// Streams after the mixer writes its update (before the FFN writes).
    PostMixer,
    /// Streams leaving the block after its final sublayer write.
    BlockOutput,
    /// Streams leaving the final trunk block, consumed by `wide_residual_readout` + `norm`.
    FinalOutput,
}

/// Sublayer that reads and RMS-normalizes a weighted mix of the `num_residuals` residual streams:
/// `x = sum_s sigmoid(read_logit[s]) * R[s]`, followed by `RMSNorm(x; norm_weight, norm_eps)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ResidualConsumer {
    /// Feeds the block's mixer (`GDP` or `SparseMqa`). Always reads [`ResidualStage::BlockInput`].
    Mixer,
    /// Feeds the shortcut routed-MoE branch (router `gate` + `routed_expert_down_proj`).
    /// Always reads [`ResidualStage::BlockInput`] (parallel with the mixer; does NOT wait for the
    /// mixer's residual write!).
    ShortcutRoutedMoe,
    /// Feeds a dense FFN (`-`). Always reads [`ResidualStage::PostMixer`].
    DenseFfn,
    /// Feeds the shared expert of a shortcut MoE block (`E`). Always reads
    /// [`ResidualStage::PostMixer`] (after the mixer writes!).
    SharedExpert,
    /// Final readout after the last trunk block (`wide_residual_readout` + `norm`).
    FinalReadout,
}

/// Sublayer output written back into all `num_residuals` residual streams:
/// `R'[s] = (1 - max_forget * sigmoid(-retention_logit[s])) * R[s] + 2 * sigmoid(write_logit[s]) * u`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ResidualProducer {
    /// Mixer output (`GDP` or `SparseMqa`).
    Mixer,
    /// Dense clamped squared-ReLU FFN output.
    DenseFfn,
    /// Sum of shortcut routed-expert output and shared-expert output (`u_routed + u_shared`).
    CombinedMoe,
}

/// One wide-residual read + RMSNorm edge.
#[derive(Debug, Clone, PartialEq)]
pub struct ResidualReadRef {
    pub read_logit: TensorSpec,
    pub norm_weight: TensorSpec,
    pub source: ResidualStage,
    pub consumer: ResidualConsumer,
}

impl ResidualReadRef {
    pub fn bytes(&self) -> Result<u64, SpecError> {
        cadd(
            self.read_logit.bytes()?,
            self.norm_weight.bytes()?,
            "residual read tensors",
        )
    }

    pub(super) fn push_tensors(&self, out: &mut Vec<TensorSpec>) {
        out.push(self.read_logit.clone());
        out.push(self.norm_weight.clone());
    }
}

/// One wide-residual write (retention decay + write projection) edge.
#[derive(Debug, Clone, PartialEq)]
pub struct ResidualWriteRef {
    pub write_logit: TensorSpec,
    pub retention_logit: TensorSpec,
    pub max_forget: f64,
    pub producer: ResidualProducer,
    pub stage_out: ResidualStage,
}

impl ResidualWriteRef {
    pub fn bytes(&self) -> Result<u64, SpecError> {
        cadd(
            self.write_logit.bytes()?,
            self.retention_logit.bytes()?,
            "residual write tensors",
        )
    }

    fn push_tensors(&self, out: &mut Vec<TensorSpec>) {
        out.push(self.write_logit.clone());
        out.push(self.retention_logit.clone());
    }
}

/// Exact wide-residual read/write schedule for one decoder block.
///
/// Order of operations inside a block:
/// - **Mixer-only (`M`)**:
///   1. `reads[0]` (`Mixer` ← `BlockInput`) → mixer → `writes[0]` (`Mixer` → `BlockOutput`).
/// - **Mixer + Dense FFN (`M-`)**:
///   1. `reads[0]` (`Mixer` ← `BlockInput`) → mixer → `writes[0]` (`Mixer` → `PostMixer`).
///   2. `reads[1]` (`DenseFfn` ← `PostMixer`) → dense FFN → `writes[1]` (`DenseFfn` → `BlockOutput`).
/// - **Mixer + Shortcut MoE (`ME` or `*E`)**:
///   1. `reads[0]` (`Mixer` ← `BlockInput`) and `reads[1]` (`ShortcutRoutedMoe` ← `BlockInput`)
///      both read `BlockInput` before the mixer writes!
///   2. Mixer writes `writes[0]` (`Mixer` → `PostMixer`).
///   3. `reads[2]` (`SharedExpert` ← `PostMixer`) reads `PostMixer` for the shared expert.
///   4. `writes[1]` (`CombinedMoe` = `u_routed + u_shared` → `BlockOutput`) updates `PostMixer`.
#[derive(Debug, Clone, PartialEq)]
pub struct BlockResidualFlow {
    pub reads: Vec<ResidualReadRef>,
    pub writes: Vec<ResidualWriteRef>,
}

impl BlockResidualFlow {
    pub fn bytes(&self) -> Result<u64, SpecError> {
        let mut total = 0u64;
        for r in &self.reads {
            total = cadd(total, r.bytes()?, "block residual reads")?;
        }
        for w in &self.writes {
            total = cadd(total, w.bytes()?, "block residual writes")?;
        }
        Ok(total)
    }

    pub(super) fn push_tensors(&self, out: &mut Vec<TensorSpec>) {
        for r in &self.reads {
            r.push_tensors(out);
        }
        for w in &self.writes {
            w.push_tensors(out);
        }
    }
}
