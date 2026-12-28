// LBF16-4E v7, Gaudi 2. Inputs are high-byte codes, literal low bytes, LUT and
// aligned escape pairs. Output 4 is dense BF16 [512, rows].
// One box per active worker. For G = rows / 2, S0 = G / 24, S1 = G % 24.
// Worker w handles groups w, w + 24, ... and pairs [S(2+w), S(3+w)).
// No other worker writes either row of a group. Prefix offsets use 100 B
// of private scalar local memory and are ready before the vector loop.
// Prefetch up to nine 128-byte lines, then advance within the worker's
// range in the pair loops. The vector loop issues 18 bundles per two rows.
	.text
	.globl	main
	.p2align	1
	.type	main,@function
main:
	// Set IRF32_COMPATIBILITY, KERNEL_CONFIG bit 24. The 25 prefix
	// values in S2..S26 are copied into private SLM before scalar reuse.
	event vpu 0xff; nop; nop; nop
	nop; nop; nop; cache_invalidate lu
	ld_l mmio S29, 0x538; nop; nop; nop
	nop; nop; nop; nop
	nop; nop; nop; nop
	nop; nop; nop; nop
	nop; or.i32 S29, S29, 0x1000000; nop; nop
	nop; nop; nop; nop
	nop; nop; nop; nop
	nop; nop; nop; nop
	nop; nop; nop; nop
	nop; nop; nop; nop
	nop; nop; nop; nop
	nop; nop; nop; st_l mmio 0x538, S29
	nop; nop; nop; nop
	nop; nop; nop; nop
	nop; nop; nop; nop
	nop; nop; nop; nop

	set_indx I3, b11111, 0x0; mov_irf_dim 0x1 S27, I0; mov V1, V_LANE_ID_8; st_l 0x0, S2
	ld_tnsr V0, 0x2, I3; mov_irf_dim 0x1 S28, I1; nop; st_l 0x4, S3
	set_indx I5, b11111, 0x0; nop; nop; st_l 0x8, S4
	set_indx I6, b11111, 0x0; nop; nop; st_l 0xc, S5
	set_indx I7, b11111, 0x0; shl.i32 S30, S27, 0x2; nop; st_l 0x10, S6
	set_indx I8, b11111, 0x0; cmp_leq.i32 SP1, S28, 0x0; nop; st_l 0x14, S7
	set_indx I11, b11111, 0x0; cmp_less.i32 SP5, S27, S1; nop; st_l 0x18, S8
	nop; jmpr .L_done, SP1; nop; nop
	nop; nop; nop; nop
	set_indx I12, b11111, 0x0; nop; nop; st_l 0x1c, S9
	set_indx I13, b11111, 0x0; add.i32 S31, S30, 0x4; nop; st_l 0x20, S10
	set_indx I14, b11111, 0x0; mov.i32 S7, S0; nop; st_l 0x24, S11
	set_indx I15, b11111, 0x0; shl.i32 S1, S27, 0x1; nop; st_l 0x28, S12
	nop; nop; and.i8 V1, V1, 0x3f; nop
	nop; nop; nop; st_l 0x2c, S13
	nop; nop; nop; st_l 0x30, S14
	nop; add.i32 S7, S7, 0x1, SP5; nop; st_l 0x34, S15
	set_indx I5, b00010, S1; add.i32 S2, S1, 0x1; nop; st_l 0x38, S16
	set_indx I6, b00010, S1; nop; nop; st_l 0x3c, S17
	nop; nop; nop; nop
	set_indx I7, b00010, S1; nop; nop; st_l 0x40, S18
	set_indx I8, b00010, S1; sub.i32 S7, S7, 0x1; nop; st_l 0x44, S19
	set_indx I11, b00010, S2; nop; nop; st_l 0x48, S20
	set_indx I12, b00010, S2; nop; nop; st_l 0x4c, S21
	set_indx I13, b00010, S2; nop; nop; st_l 0x50, S22
	set_indx I14, b00010, S2; nop; nop; st_l 0x54, S23
	nop; nop; nop; st_l 0x58, S24
	nop; nop; nop; st_l 0x5c, S25
	nop; nop; nop; st_l 0x60, S26
	nop; add.i32 S1, S1, 0x30; nop; nop
	set_indx I6, b00001, 0x80; nop; nop; set_indx I12, b00001, 0x80
	set_indx I7, b00001, 0x100; nop; nop; set_indx I13, b00001, 0x100
	set_indx I8, b00001, 0x180; nop; nop; set_indx I14, b00001, 0x180
	nop; nop; nop; nop
	ld_l S14, S30; nop; nop; nop
	ld_l S15, S31; nop; nop; nop
	nop; nop; nop; nop
	nop; nop; nop; nop
	nop; nop; nop; nop
	nop; sub.i32 S16, S15, S14; nop; nop
	nop; sub.i32 S18, S15, 0x1; nop; nop
	nop; shr.i32 S19, S14, 0x4; nop; nop
	nop; and.i32 S17, S14, -0x10; nop; nop
	nop; cmp_leq.i32 SP4, S16, 0x0; nop; nop
	nop; shr.i32 S20, S18, 0x4; nop; nop
	nop; jmpr .L_vec_start, SP4; nop; nop
	nop; nop; nop; nop
	set_indx I15, b00010, S14; nop; nop; nop
	gen_addr dt=int8 AD0, 0x3, I15; sub.i32 S19, S20, S19; nop; nop
	nop;                            nop;                       nop;                   nop
	nop;                            nop;                       nop;                   nop
	nop;                            nop;                       nop;                   nop
	nop;                            add.i32 S19, S19, 0x1;     nop;                   nop
	nop;                            nop;                       nop;                   nop
	nop;                            nop;                       nop;                   nop
	nop;                            nop;                       nop;                   nop
	nop;                            min.i32 S19, S19, 0x9;     nop;                   nop
	nop;                            nop;                       nop;                   nop
	nop;                            nop;                       nop;                   nop
	nop;                            nop;                       nop;                   nop
	loop S19, 0, -1, >, .L_pf_done
	nop;                            nop;                       nop;                   nop
.L_pf_loop:
	set_indx I15, b00010, S17;      add.i32 S17, S17, 0x10;    nop;                   nop
	gen_addr dt=int8 AD3, 0x3, I15; nop;                       nop;                   nop
	nop;                            nop;                       nop;                   nop
	nop;                            nop;                       nop;                   nop
	nop;                            nop;                       nop;                   nop
	nop;                            nop;                       nop;                   nop
	nop;                            nop;                       nop;                   nop
	nop;                            nop;                       nop;                   nop
	prefetch AD3;                   nop;                       nop;                   nop
.L_pf_done:
	// Reset I15 = {0,0,0,0,0} for lookahead prefetch in .L_esc4 (S17 = next un-prefetched 128B line)
	nop;                            set_indx I15, b11111, 0x0; nop;                   nop


.L_vec_start:
    // Each byte shuffle preserves its even (low) byte and replaces its odd
    // byte from one of two dictionary results. Both selectors of a pair
    // must agree on the 32-byte subgroup, including the disabled selector.
	nop; mov.i32 S29, 0x30; nop; nop
	nop; nop; and.i16 V1, V1, 0x3e3f; nop
	nop; nop; nop; nop
	nop; nop; nop; nop
	nop; nop; nop; nop
	nop; nop; or.i16 V30, V1, 0x8000; nop
	nop; nop; or.i16 V31, V1, 0x8100; nop
	// Initial two rows. Scalar addresses for the next pair advance by 48 rows.
	ld_tnsr V2, 0x0, I5; add.i32 S2, S2, 0x30; nop; nop
	ld_tnsr UNPCK_8_TO_16 unpack V4, 0x1, I5; cmp_less.i32 SP2, S16, 0x18; nop; nop
	ld_tnsr UNPCK_8_TO_16 unpack V5, 0x1, I6; nop; nop; nop
	nop; nop; nop; nop
	ld_tnsr UNPCK_8_TO_16 unpack V6, 0x1, I7; nop; shr.u8 V3, V2, 0x4; nop
	ld_tnsr UNPCK_8_TO_16 unpack V7, 0x1, I8; nop; or.i8 V2, V2, 0x80; nop
	nop; nop; nop; nop
	nop; nop; nop; nop
	nop; nop; or.i8 V3, V3, 0x80; nop
	ld_tnsr V14, 0x0, I11; nop; shuffle.u8 V8, V0, V2; nop
	ld_tnsr UNPCK_8_TO_16 unpack V16, 0x1, I11; nop; nop; nop
	ld_tnsr UNPCK_8_TO_16 unpack V17, 0x1, I12; nop; nop; nop
	nop; nop; shuffle.u8 V9, V0, V3; nop
	ld_tnsr UNPCK_8_TO_16 unpack V18, 0x1, I13; nop; shr.u8 V15, V14, 0x4; nop
	ld_tnsr UNPCK_8_TO_16 unpack V19, 0x1, I14; nop; or.i8 V14, V14, 0x80; nop
	nop; nop; shuffle.u8 V4, V8, V30; nop
	nop; nop; shuffle.u8 V5, V8, V31; st_tnsr 0x4, I5, V4
	nop; set_indx I5, b00010, S1; or.i8 V15, V15, 0x80; st_tnsr 0x4, I6, V5
	loop S7, 0, -1, >, .L_epilog
	nop; nop; nop; nop
.L_loop:
    // Overlap one packed index load and four widening low-byte loads
    // per row. The two worker rows use disjoint index and data registers.
	ld_tnsr V2, 0x0, I5; set_indx I6, b00010, S1; shuffle.u8 V20, V0, V14; nop
	ld_tnsr UNPCK_8_TO_16 unpack V4, 0x1, I5; nop; shuffle.u8 V6, V9, V30; nop
	ld_tnsr UNPCK_8_TO_16 unpack V5, 0x1, I6; nop; shuffle.u8 V7, V9, V31; st_tnsr 0x4, I7, V6
	nop; set_indx I7, b00010, S1; shuffle.u8 V21, V0, V15; st_tnsr 0x4, I8, V7
	ld_tnsr UNPCK_8_TO_16 unpack V6, 0x1, I7; set_indx I8, b00010, S1; shr.u8 V3, V2, 0x4; nop
	ld_tnsr UNPCK_8_TO_16 unpack V7, 0x1, I8; add.i32 S1, S1, S29; or.i8 V2, V2, 0x80; nop
	nop; nop; shuffle.u8 V16, V20, V30; nop
	nop; nop; shuffle.u8 V17, V20, V31; st_tnsr 0x4, I11, V16
	nop; set_indx I11, b00010, S2; or.i8 V3, V3, 0x80; st_tnsr 0x4, I12, V17
	ld_tnsr V14, 0x0, I11; set_indx I12, b00010, S2; shuffle.u8 V8, V0, V2; nop
	ld_tnsr UNPCK_8_TO_16 unpack V16, 0x1, I11; nop; shuffle.u8 V18, V21, V30; nop
	ld_tnsr UNPCK_8_TO_16 unpack V17, 0x1, I12; nop; shuffle.u8 V19, V21, V31; st_tnsr 0x4, I13, V18
	nop; set_indx I13, b00010, S2; shuffle.u8 V9, V0, V3; st_tnsr 0x4, I14, V19
	ld_tnsr UNPCK_8_TO_16 unpack V18, 0x1, I13; set_indx I14, b00010, S2; shr.u8 V15, V14, 0x4; nop
	ld_tnsr UNPCK_8_TO_16 unpack V19, 0x1, I14; add.i32 S2, S2, S29; or.i8 V14, V14, 0x80; nop
	nop; nop; shuffle.u8 V4, V8, V30; nop
	nop; nop; shuffle.u8 V5, V8, V31; st_tnsr 0x4, I5, V4
	nop; set_indx I5, b00010, S1; or.i8 V15, V15, 0x80; st_tnsr 0x4, I6, V5
.L_epilog:
	nop; set_indx I6, b00010, S1; shuffle.u8 V20, V0, V14; nop
	nop; nop; shuffle.u8 V6, V9, V30; nop
	nop; nop; shuffle.u8 V7, V9, V31; st_tnsr 0x4, I7, V6
	nop; set_indx I7, b00010, S1; shuffle.u8 V21, V0, V15; st_tnsr 0x4, I8, V7
	nop; set_indx I8, b00010, S1; nop; nop
	nop; add.i32 S1, S1, S29; nop; nop
	nop; nop; shuffle.u8 V16, V20, V30; nop
	nop; nop; shuffle.u8 V17, V20, V31; st_tnsr 0x4, I11, V16
	nop; nop; nop; st_tnsr 0x4, I12, V17
	nop; nop; nop; nop
	nop; nop; shuffle.u8 V18, V21, V30; nop
	nop; nop; shuffle.u8 V19, V21, V31; st_tnsr 0x4, I13, V18
	nop; nop; nop; st_tnsr 0x4, I14, V19
	// At least 24 pairs. Prime eight, then retire sixteen per 41 bundles.
	// Each five-bundle group loads two pairs, splits the preceding two,
	// writes the older even pair and finishes an odd pair two groups later.
	// Locations rotate every two groups, values and late rows every four.
	// Patches are disjoint by construction. The short loop takes the tail.
	nop; cmp_leq.i32 SP1, S16, 0x0; nop; nop
	nop; nop; nop; nop
	nop; jmpr .L_short, SP2; nop; nop
	nop; nop; nop; nop
	set_indx I2, b11111, 0x0; sub.i32 S26, S16, 0x8; nop; set_indx I3, b11111, 0x0
	set_indx I4, b11111, 0x0; nop; nop; set_indx I5, b11111, 0x0
	nop; nop; nop; nop
	nop; nop; nop; nop
	nop; shr.i32 S19, S26, 0x4; nop; nop
	nop; and.i32 S16, S26, 0xf; nop; nop
	ld_g inc_4 S2, AD0; nop; nop; nop
	ld_g inc_4 S21, AD0; nop; nop; nop
	ld_g inc_4 S3, AD0; nop; nop; nop
	ld_g inc_4 S22, AD0; nop; nop; nop
	nop; nop; nop; nop
	ld_g inc_4 S4, AD0; and.i32 S6, S2, 0xfff; nop; nop
	ld_g inc_4 S23, AD0; shr.i32 S10, S2, 0xc; nop; nop
	ld_g inc_4 S5, AD0; and.i32 S7, S3, 0xfff; nop; nop
	ld_g inc_4 S24, AD0; shr.i32 S11, S3, 0xc; nop; nop
	nop; nop; nop; nop
	ld_g inc_4 S2, AD0; and.i32 S8, S4, 0xfff; nop; nop
	ld_g inc_4 S25, AD0; shr.i32 S12, S4, 0xc; nop; set_indx I2, b00001, S6
	ld_g inc_4 S3, AD0; and.i32 S9, S5, 0xfff; nop; set_indx I2, b00010, S10
	ld_g inc_4 S26, AD0; shr.i32 S13, S5, 0xc; nop; st_tnsr_s 0x4, I2, S21
	nop; nop; nop; set_indx I3, b00001, S7
	ld_g inc_4 S4, AD0; and.i32 S6, S2, 0xfff; nop; nop
	ld_g inc_4 S27, AD0; shr.i32 S10, S2, 0xc; nop; set_indx I4, b00001, S8
	ld_g inc_4 S5, AD0; and.i32 S7, S3, 0xfff; nop; set_indx I4, b00010, S12
	ld_g inc_4 S28, AD0; shr.i32 S29, S3, 0xc; nop; st_tnsr_s 0x4, I4, S23
	set_indx I3, b00010, S11; nop; nop; set_indx I5, b00001, S9
	loop S19, 0, -1, >, .L_drain
	nop; nop; nop; nop
	ld_g inc_4 S2, AD0; and.i32 S8, S4, 0xfff; nop; st_tnsr_s 0x4, I3, S22
	ld_g inc_4 S21, AD0; shr.i32 S12, S4, 0xc; nop; set_indx I2, b00001, S6
	ld_g inc_4 S3, AD0; and.i32 S9, S5, 0xfff; nop; set_indx I2, b00010, S10
	ld_g inc_4 S22, AD0; shr.i32 S30, S5, 0xc; nop; st_tnsr_s 0x4, I2, S25
	set_indx I5, b00010, S13; min.i32 S20, S17, S18; nop; set_indx I3, b00001, S7
	ld_g inc_4 S4, AD0; and.i32 S6, S2, 0xfff; nop; st_tnsr_s 0x4, I5, S24
	ld_g inc_4 S23, AD0; shr.i32 S10, S2, 0xc; nop; set_indx I4, b00001, S8
	ld_g inc_4 S5, AD0; and.i32 S7, S3, 0xfff; nop; set_indx I4, b00010, S12
	ld_g inc_4 S24, AD0; shr.i32 S11, S3, 0xc; nop; st_tnsr_s 0x4, I4, S27
	set_indx I3, b00010, S29; add.i32 S17, S17, 0x10; nop; set_indx I5, b00001, S9
	// Reuse the last valid prefetch address on entry, then advance one line.
	prefetch AD3; nop; nop; set_indx I15, b00010, S20
	ld_g inc_4 S2, AD0; and.i32 S8, S4, 0xfff; nop; st_tnsr_s 0x4, I3, S26
	ld_g inc_4 S25, AD0; shr.i32 S12, S4, 0xc; nop; set_indx I2, b00001, S6
	ld_g inc_4 S3, AD0; and.i32 S9, S5, 0xfff; nop; set_indx I2, b00010, S10
	ld_g inc_4 S26, AD0; shr.i32 S13, S5, 0xc; nop; st_tnsr_s 0x4, I2, S21
	set_indx I5, b00010, S30; nop; nop; set_indx I3, b00001, S7
	ld_g inc_4 S4, AD0; and.i32 S6, S2, 0xfff; nop; st_tnsr_s 0x4, I5, S28
	ld_g inc_4 S27, AD0; shr.i32 S10, S2, 0xc; nop; set_indx I4, b00001, S8
	ld_g inc_4 S5, AD0; and.i32 S7, S3, 0xfff; nop; set_indx I4, b00010, S12
	ld_g inc_4 S28, AD0; shr.i32 S29, S3, 0xc; nop; st_tnsr_s 0x4, I4, S23
	set_indx I3, b00010, S11; set_indx I5, b00001, S9; nop; gen_addr dt=int8 AD3, 0x3, I15
	ld_g inc_4 S2, AD0; and.i32 S8, S4, 0xfff; nop; st_tnsr_s 0x4, I3, S22
	ld_g inc_4 S21, AD0; shr.i32 S12, S4, 0xc; nop; set_indx I2, b00001, S6
	ld_g inc_4 S3, AD0; and.i32 S9, S5, 0xfff; nop; set_indx I2, b00010, S10
	ld_g inc_4 S22, AD0; shr.i32 S30, S5, 0xc; nop; st_tnsr_s 0x4, I2, S25
	set_indx I5, b00010, S13; nop; nop; set_indx I3, b00001, S7
	ld_g inc_4 S4, AD0; and.i32 S6, S2, 0xfff; nop; st_tnsr_s 0x4, I5, S24
	ld_g inc_4 S23, AD0; shr.i32 S10, S2, 0xc; nop; set_indx I4, b00001, S8
	ld_g inc_4 S5, AD0; and.i32 S7, S3, 0xfff; nop; set_indx I4, b00010, S12
	ld_g inc_4 S24, AD0; shr.i32 S11, S3, 0xc; nop; st_tnsr_s 0x4, I4, S27
	set_indx I3, b00010, S29; nop; nop; set_indx I5, b00001, S9
	ld_g inc_4 S2, AD0; and.i32 S8, S4, 0xfff; nop; st_tnsr_s 0x4, I3, S26
	ld_g inc_4 S25, AD0; shr.i32 S12, S4, 0xc; nop; set_indx I2, b00001, S6
	ld_g inc_4 S3, AD0; and.i32 S9, S5, 0xfff; nop; set_indx I2, b00010, S10
	ld_g inc_4 S26, AD0; shr.i32 S13, S5, 0xc; nop; st_tnsr_s 0x4, I2, S21
	set_indx I5, b00010, S30; nop; nop; set_indx I3, b00001, S7
	ld_g inc_4 S4, AD0; and.i32 S6, S2, 0xfff; nop; st_tnsr_s 0x4, I5, S28
	ld_g inc_4 S27, AD0; shr.i32 S10, S2, 0xc; nop; set_indx I4, b00001, S8
	ld_g inc_4 S5, AD0; and.i32 S7, S3, 0xfff; nop; set_indx I4, b00010, S12
	ld_g inc_4 S28, AD0; shr.i32 S29, S3, 0xc; nop; st_tnsr_s 0x4, I4, S23
	set_indx I3, b00010, S11; nop; nop; set_indx I5, b00001, S9
.L_drain:
	// No more data loads. Complete the pending patches before the remainder.
	nop; and.i32 S8, S4, 0xfff; nop; st_tnsr_s 0x4, I3, S22
	nop; shr.i32 S12, S4, 0xc; nop; set_indx I2, b00001, S6
	nop; and.i32 S9, S5, 0xfff; nop; set_indx I2, b00010, S10
	nop; shr.i32 S30, S5, 0xc; nop; st_tnsr_s 0x4, I2, S25
	set_indx I5, b00010, S13; nop; nop; set_indx I3, b00001, S7
	nop; cmp_leq.i32 SP1, S16, 0x0; nop; st_tnsr_s 0x4, I5, S24
	nop; nop; nop; set_indx I4, b00001, S8
	nop; nop; nop; set_indx I4, b00010, S12
	nop; nop; nop; st_tnsr_s 0x4, I4, S27
	set_indx I3, b00010, S29; nop; nop; set_indx I5, b00001, S9
	nop; nop; nop; st_tnsr_s 0x4, I3, S26
	nop; nop; nop; nop
	nop; nop; nop; nop
	nop; nop; nop; nop
	set_indx I5, b00010, S30; nop; nop; nop
	nop; nop; nop; st_tnsr_s 0x4, I5, S28
.L_short:
	// Patch aligned pairs after this worker has issued all vector stores.
	// S16 = p1 - p0. For nonempty ranges AD0 points to t_esc_data[p0].
	nop; jmpr .L_done, SP1; nop; nop
	nop; nop; nop; nop

	set_indx I2, b11111, 0x0; cmp_less.i32 SP1, S16, 0x4; nop; set_indx I3, b11111, 0x0
	set_indx I4, b11111, 0x0; nop;                        nop; set_indx I5, b11111, 0x0
	nop;                      nop;                        nop; nop
	nop;                      nop;                        nop; nop
	nop;                      ash.i32 S1, S16, -0x2, !SP1; nop; nop
	nop;                      nop;                        nop; nop
	nop;                      nop;                        nop; nop
	nop;                      nop;                        nop; nop
	nop;                      max.i32 S1, S1, 0x1, !SP1;  nop; nop
	nop;                      nop;                        nop; nop
	nop;                      nop;                        nop; nop
	nop;                      nop;                        nop; nop
	loop S1, 0, -1, >, .L_esc_rem, !SP1
	nop;                      nop;                        nop; nop
.L_esc4:
	// 17 bundles / 4 escapes = 4.25 cyc/escape, with range-checked lookahead prefetch.
	// Unconditional gen_addr on clamped min(S17, p1-1) avoids LDU/STU shared-predicate conflict with ld_g!
	ld_g inc_4 S1, AD0;  min.i32 S20, S17, S18;      nop; nop
	ld_g inc_4 S2, AD0;  cmp_less.i32 SP5, S17, S15; nop; nop
	ld_g inc_4 S3, AD0;  add.i32 S17, S17, 0x4;      nop; nop
	ld_g inc_4 S4, AD0;  nop;                        nop; nop
	ld_g inc_4 S5, AD0;  and.i32 S6, S1, 0xfff;      nop; set_indx I15, b00010, S20
	ld_g inc_4 S7, AD0;  shr.i32 S1, S1, 0xc;        nop; gen_addr dt=int8 AD3, 0x3, I15
	ld_g inc_4 S8, AD0;  and.i32 S9, S3, 0xfff;      nop; nop
	ld_g inc_4 S10, AD0; shr.i32 S3, S3, 0xc;        nop; nop
	set_indx I2, b00001, S6;  and.i32 S11, S5, 0xfff; nop; nop
	set_indx I2, b00010, S1;  shr.i32 S5, S5, 0xc;    nop; nop
	set_indx I5, b00001, S9;  and.i32 S1, S8, 0xfff;  nop; st_tnsr_s 0x4, I2, S2
	set_indx I5, b00010, S3;  shr.i32 S2, S8, 0xc;    nop; nop
	prefetch AD3, SP5;        set_indx I4, b00001, S11; nop; nop
	set_indx I4, b00010, S5;  nop;                    nop; st_tnsr_s 0x4, I5, S4
	set_indx I3, b00001, S1;  nop;                    nop; st_tnsr_s 0x4, I4, S7
	nop;                      set_indx I3, b00010, S2; nop; nop
	nop;                      nop;                    nop; st_tnsr_s 0x4, I3, S10
.L_esc_rem:
	nop; and.i32 S1, S16, -0x4; nop; nop
	nop; nop; nop; nop
	nop; nop; nop; nop
	nop; nop; nop; nop
	loop S1, S16, 1, <, .L_done
	nop; nop; nop; nop
.L_esc1:
	ld_g inc_4 S0, AD0; nop; nop; nop
	ld_g inc_4 S1, AD0; nop; nop; nop
	nop; nop; nop; nop
	nop; nop; nop; nop
	nop; and.i32 S2, S0, 0xfff; nop; nop
	nop; shr.i32 S0, S0, 0xc; nop; nop
	nop; nop; nop; nop
	nop; nop; nop; nop
	nop; set_indx I2, b00001, S2; nop; nop
	nop; set_indx I2, b00010, S0; nop; nop
	nop; nop; nop; st_tnsr_s 0x4, I2, S1
.L_done:
	nop; nop; nop; nop
	nop; nop; nop; nop
	nop; halt; halt; nop
	nop; nop; nop; nop
	nop; nop; nop; nop
	nop; nop; nop; nop
	nop; nop; nop; nop
	nop; nop; nop; nop
	nop; nop; nop; nop
$func_end0:
	.size	main, ($func_end0)-main

.section .tpc_metadata
	version: DD 20
	specialFunctionUsed: DB 0
	printfUsed: DB 0
	lockUnLock: DB 0
	mmioUsed: DB 1
	march: DW G2
	paramsNum: DB 27
	printfTensorID: DB 0xE
	numberOfThreads: DB 1
	directMMIOAccess: DB 0
	targetSpecific: DB 0
	dnorm: DB 0
	scalarLd[3]: DB 1
	duplicateTensors: DQ 0
	genAddrTensorMask[3]: DB 1
	regIDUsed: DB 0
	irf32Mode: DB 1
	unsetSmallVLM: DB 0

.section .source
	.incbin "lbf16_4e_asm_pf_gaudi2.s"
