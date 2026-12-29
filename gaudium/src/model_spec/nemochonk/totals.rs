//! Counts of blocks, bytes of weights, and the list of all tensors.

use super::{cadd, NemoChonkSpec, SpecError};
use super::block::{BlockSpec, TensorGroup};
use super::drafter_vision::MtpLayerTensors;
use super::tensor::TensorSpec;

impl NemoChonkSpec {
    /// Number of GDP linear-attention blocks in the trunk.
    pub fn num_gdp_blocks(&self) -> usize {
        self.blocks.iter().filter(|b| b.kind.is_gdp()).count()
    }

    /// Number of Sparse MQA attention blocks in the trunk.
    pub fn num_sparse_mqa_blocks(&self) -> usize {
        self.blocks.iter().filter(|b| b.kind.is_sparse_mqa()).count()
    }

    /// Number of dense clamped squared-ReLU FFN blocks in the trunk.
    pub fn num_dense_ffn_blocks(&self) -> usize {
        self.blocks.iter().filter(|b| b.kind.has_dense_ffn()).count()
    }

    /// Number of shortcut latent MoE blocks in the trunk.
    pub fn num_moe_blocks(&self) -> usize {
        self.blocks.iter().filter(|b| b.kind.has_moe()).count()
    }

    /// Bytes for token embeddings, final readout (`wide_residual_readout` + `norm`), and LM head.
    pub fn embed_and_head_bytes(&self) -> Result<u64, SpecError> {
        let e = self.tok_embeddings.bytes()?;
        let r = self.final_readout.bytes()?;
        let o = self.output.bytes()?;
        cadd(cadd(e, r, "embed + readout")?, o, "embed + readout + head")
    }

    /// Sum of checkpoint weight bytes over all trunk decoder blocks (excluding embeddings, head,
    /// MTP, and vision).
    pub fn trunk_blocks_weight_bytes(&self) -> Result<u64, SpecError> {
        let mut total = 0u64;
        for b in &self.blocks {
            total = cadd(total, b.weight_bytes()?, "trunk blocks total bytes")?;
        }
        Ok(total)
    }

    /// Sum of checkpoint weight bytes for the language trunk (embeddings + blocks + readout + head).
    pub fn trunk_weight_bytes(&self) -> Result<u64, SpecError> {
        cadd(
            self.embed_and_head_bytes()?,
            self.trunk_blocks_weight_bytes()?,
            "trunk weight bytes",
        )
    }

    /// Checkpoint weight bytes for the MTP drafter (0 if absent).
    pub fn mtp_weight_bytes(&self) -> Result<u64, SpecError> {
        match &self.mtp_weights {
            Some(m) => m.weight_bytes(),
            None => Ok(0),
        }
    }

    /// Checkpoint weight bytes for the vision tower and projector (0 if absent).
    pub fn vision_weight_bytes(&self) -> Result<u64, SpecError> {
        match &self.vision_weights {
            Some(v) => v.weight_bytes(),
            None => Ok(0),
        }
    }

    /// Exact total byte count across every tensor in the checkpoint (matches
    /// `consolidated.safetensors.index.json` `metadata.total_size`).
    // TODO(rusty-bends-overhaul): prove total_weight_bytes equals sum over all_tensors().bytes().
    pub fn total_weight_bytes(&self) -> Result<u64, SpecError> {
        let t = self.trunk_weight_bytes()?;
        let m = self.mtp_weight_bytes()?;
        let v = self.vision_weight_bytes()?;
        cadd(cadd(t, m, "trunk + mtp bytes")?, v, "total checkpoint bytes")
    }
}

impl NemoChonkSpec {
    /// Shard filename holding `tensor_name` when this spec was loaded with a safetensors index.
    pub fn shard_of(&self, tensor_name: &str) -> Option<&str> {
        self.weight_shards.get(tensor_name).map(String::as_str)
    }

    /// The tensors of [`Self::all_tensors`] in its order, one block or drafter layer at a time.
    pub(super) fn tensor_groups(&self) -> impl Iterator<Item = TensorGroup<'_>> {
        let mut head = vec![self.tok_embeddings.clone()];
        self.final_readout.push_tensors(&mut head);
        head.push(self.output.clone());
        let drafter = self.mtp_weights.iter().flat_map(|m| {
            let mut shared = Vec::new();
            m.push_shared_tensors(&mut shared);
            std::iter::once((shared, None)).chain(m.layers.iter().map(MtpLayerTensors::group))
        });
        let encoder = self.vision_weights.iter().map(|v| {
            let mut all = Vec::new();
            v.push_tensors(&mut all);
            (all, None)
        });
        std::iter::once((head, None)).chain(self.blocks.iter().map(BlockSpec::group)).chain(drafter).chain(encoder)
    }

    /// Materializes every tensor specification across the entire checkpoint.
    ///
    /// Note: includes every individual routed expert tensor (`num_moe_blocks * num_experts * 4`
    /// plus MTP experts); call when validating or indexing tensors, not in hot decode loops.
    pub fn all_tensors(&self) -> Vec<TensorSpec> {
        let mut out = Vec::with_capacity(self.total_tensor_count);
        for (tensors, experts) in self.tensor_groups() {
            out.extend(tensors);
            out.extend(experts.into_iter().flat_map(|e| e.tensor_specs(None)));
        }
        if !self.weight_shards.is_empty() {
            for t in &mut out {
                if t.shard.is_none() {
                    t.shard = self.weight_shards.get(&t.name).cloned();
                }
            }
        }
        out
    }
}
