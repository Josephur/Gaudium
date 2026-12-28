// gaudium_dg_attn_prep: DFlash2 drafter Q/K per-head RMSNorm (with weights),
// half-split RoPE (theta = 500000 via the shared target tables), and K/V scatter.
// V rows are scattered into interleaved 128-row order matching mg_softmax's
// bf16 probability layout: vpos(pos) = (pos & ~127) | ((pos & 63) << 1) | ((pos >> 6) & 1).
// in0 q bf16 {4096, T}, in1 k bf16 {1024, T}, in2 v bf16 {1024, T}, in3 cursor i32 {1},
// in4 rope_c bf16 {128, MAX_CTX}, in5 rope_s bf16 {128, MAX_CTX},
// in6 qw bf16 {128}, in7 kw bf16 {128},
// out0 q_out bf16 {128, 4*T, 8}, out1 k_cache bf16 {128, MAX_CTX, 8}, out2 v_cache bf16 {128, MAX_CTX, 8}.
// index space {T}. scalars: T, eps_bits, ring (0=linear, >0=SWA ring size).
#define DG_QUERY
#include "dg_prep.h"
