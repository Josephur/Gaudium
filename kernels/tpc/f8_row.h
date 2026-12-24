// Rows of an FP8 K/V cache and of the queries that meet it.
// F8_ROW stores 256 channels as fp8_143, byte c for channel c of the bf16 row {lo, hi}: rounded half to even, saturating at +-240.
// VPERM8 is the row of position j in a V cache whose weights come from the FP8 softmax kernels (-DKV8): byte 4 l + k of a 256-byte
// vector of weights is column 64 k + l of the scores.
// VPAIR8 is that row for the weights of attn_softmax8: byte 2 i + h of a 256-byte vector is column 128 h + i.
#ifndef GAUDIUM_F8_ROW_H
#define GAUDIUM_F8_ROW_H
#define F8_ROW(c_, t_, lo_, hi_) { bfloat256 _w; _w.v1 = (lo_); _w.v2 = (hi_); \
        v_f8_st_tnsr((c_), t_, v_convert_bf16_to_f8_all_b(_w, SW_LINEAR | SW_RHNE | SW_CLIP_FP)); }
#define VPERM8(j) (((j) & ~255) + 4 * ((j) & 63) + (((j) >> 6) & 3))
#define VPAIR8(j) (((j) & ~255) + 2 * ((j) & 127) + (((j) >> 7) & 1))
// Entries of the layer's scale table (`core/kv_cache.rs`, `Kv8Layer::table_bytes`).
#define KV8_Q 0
#define KV8_K 4
#define KV8_V 8
#define KV8_SCORE 16
#define KV8_STATS 17
#define KV8_AT(i_, t_) ({ int5 _kc = {(i_), 0, 0, 0, 0}; s_f32_ld_g(gen_addr(_kc, t_)); })
#endif
