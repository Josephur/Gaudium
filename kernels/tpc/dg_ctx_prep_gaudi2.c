// gaudium_dg_ctx_prep: DFlash2 context-K preparation for one drafter layer.
// Per-head RMSNorm (with weights) + half-split RoPE on K, then K/V scatter into
// the layer's drafter KV cache. V uses the interleaved vpos layout of mg_softmax.
// in0 k bf16 {1024, T}, in1 v bf16 {1024, T}, in2 cursor i32 {1},
// in3 rope_c bf16 {128, MAX_CTX}, in4 rope_s bf16 {128, MAX_CTX}, in5 kw bf16 {128},
// out0 k_cache bf16 {128, MAX_CTX, 8}, out1 v_cache bf16 {128, MAX_CTX, 8}.
// index space {T}. scalars: T, eps_bits, ring (0=linear, >0=SWA ring size).
#include "dg_prep.h"
