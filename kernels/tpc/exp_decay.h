// e^d for d <= 0 as the kernels use it, in place of the vendor's v_exp_f32. That one is off by a factor of ~2 at exactly 42 inputs in
// [-104, 0] (one per odd k in -121..-1, x log2 e just below k; x = -0.693147182 gives 1.0; exhaustive card scan == libtpcsim).
// EXPD: Cody-Waite reduction and a degree-6 polynomial, max 1 ulp on [-87, 0], none of those errors, 13 VPU ops after the clamp instead
// of 29, no table. Inputs below -87 give e^-87, and so does a NaN: callers that can meet one keep it themselves.
// DEXP is EXPD; -DVENDOR_EXP restores v_exp_f32 (A/B builds).
#pragma once
#define EXPD(d_) ({ float64 _d = v_f32_max_b((d_), -87.0f); \
    float64 _z = v_f32_nearbyint_b(_d * 1.44269504088896341f, SW_RHNE, 0, 1, 0); \
    float64 _r = v_f32_mac_b(_z, -0.693359375f, _d, 0, 1, 0); _r = v_f32_mac_b(_z, 2.12194440e-4f, _r, 0, 1, 0); \
    float64 _p = v_f32_mac_b(_r, 0.0013836704893037677f, (float64)0.008374780416488647f, 0, 1, 0); \
    _p = v_f32_mac_b(_p, _r, (float64)0.04166822507977486f, 0, 1, 0); _p = v_f32_mac_b(_p, _r, (float64)0.1666642129421234f, 0, 1, 0); \
    _p = v_f32_mac_b(_p, _r, (float64)0.49999991059303284f, 0, 1, 0); _p = v_f32_mac_b(_p, _r, (float64)1.0f, 0, 1, 0); \
    _p = v_f32_mac_b(_p, _r, (float64)1.0f, 0, 1, 0); \
    int64 _n = v_i32_shl_b(v_convert_f32_to_i32_b(_z, SW_RHNE, 0, 1, 0), 23, 0, 0, 1, 0); \
    int64 _b = v_i32_add_b(*(int64*)&_p, _n, 0, 0, 1, 0); *(float64*)&_b; })
#ifdef VENDOR_EXP
#define DEXP(x) v_exp_f32(x)
#else
#define DEXP(x) EXPD(x)
#endif
// DEXP that keeps a NaN
#define DEXP_NAN(x) ({ const float64 _x = (x); v_f32_sel_neq_f32_b(_x, _x, _x, DEXP(_x)); })
