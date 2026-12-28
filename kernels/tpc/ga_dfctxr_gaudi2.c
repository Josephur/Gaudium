// gaudium_ga_dfctxr: the context K / V rows of a DFlash drafter's WINDOWED layer into RINGS.
// The ring build of gaudium_df_ctx. For T verified rows, project hidden_norm(fc(target features)),
// apply k_norm and RoPE at position
// cur + depth[t] -> K ring slot (cur + t) & (C - 1), V ring row perm(slot). C = the rings' second dimension, a power of two: a layer
// that looks back a bounded window keeps a bounded state, whatever the context. fix {2} = (src, dst) or (-1, -1) as in gaudium_df_ctx
// (a chain passes (-1, -1)). Single writer of the rings inside a recipe.
//  in0 kc bf16 {1024, T}  in1 vc bf16 {1024, T}  in2 kn_w f32 {128} (lane order)  in3 rope_c f32 {128, Lpos}  in4 rope_s
//  in5 cursor int32 {1}  in6 depth int32 {>= T}  in7 fix int32 {2}
//  out0 kring bf16 {128, C, 8}  out1 vring bf16 {128, C, 8}.   index space: 8 kv heads.  scalars: T
#define DF_SLOT(pos) ((pos) & (get_dim_size(kcache, 1) - 1))
#include "df_ctx_body.h"
