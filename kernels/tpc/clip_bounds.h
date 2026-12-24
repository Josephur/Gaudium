// The bounds some checkpoints were trained with around their projections. A build with -DCLIP reads them from a table of f32 pairs
// (low, high) and holds values inside them; any other build leaves the values as they are.
#ifdef CLIP
#define CLIP_VALUE(t, i) ({ const int5 _at = {(i), 0, 0, 0, 0}; const float64 _v = s_f32_ld_g(gen_addr(_at, t)); _v; })
#define CLIP_BOUNDS(name, i) const float64 name##_lo = CLIP_VALUE(bounds, 2 * (i)), name##_hi = CLIP_VALUE(bounds, 2 * (i) + 1);
#define CLIP_TO(name, v) v_f32_min_b(v_f32_max_b((v), name##_lo), name##_hi)
// the same on bf16 values, which the bounds are exact for
#define CLIP_BF16(v) ({ float128 _w; _w.v1 = (v); _w.v2 = _w.v1; v_convert_f32_to_bf16_all_b(_w); })
#define CLIP_BOUNDS_BF16(name, i) const bfloat128 name##_lo = CLIP_BF16(CLIP_VALUE(bounds, 2 * (i))), name##_hi = CLIP_BF16(CLIP_VALUE(bounds, 2 * (i) + 1));
#define CLIP_TO_BF16(name, v) v_bf16_min_b(v_bf16_max_b((v), name##_lo), name##_hi)
#else
#define CLIP_BOUNDS(name, i)
#define CLIP_TO(name, v) (v)
#define CLIP_BOUNDS_BF16(name, i)
#define CLIP_TO_BF16(name, v) (v)
#endif
