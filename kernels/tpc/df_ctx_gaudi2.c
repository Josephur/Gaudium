// gaudium_df_ctx: DFlash2 context K/V for T verified rows: the drafter's per-layer K/V projections of hidden_norm(fc(target
// features)) -> k_norm -> RoPE at position cur + depth[t] -> K cache slot cur + t, V cache row perm(cur + t).
//   fix {2} = (src, dst) slot pair or (-1, -1): before writing, copy K/V of slot src to slot dst (an accepted TREE LEAF of the
//   previous step moves to its chain position). Single writer of the caches inside a recipe.
//  in0 kc bf16 {1024, T}  in1 vc bf16 {1024, T}  in2 kn_w f32 {128} (lane order)  in3 rope_c f32 {128, Lmax}  in4 rope_s
//  in5 cursor int32 {1}  in6 depth int32 {>= T}  in7 fix int32 {2}
//  out0 kcache bf16 {128, Lmax, 8}  out1 vcache bf16 {128, Lmax, 8}.   index space: 8 kv heads.  scalars: T
#define DF_SLOT(pos) (pos)
#include "df_ctx_body.h"
