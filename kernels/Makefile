# Gaudium Gaudi 2 TPC-C kernels & Synapse GC glue build.
# Run on a host/container with the Intel Gaudi SDK (tpc-clang + /usr/include/habanalabs).
#
#   make -j"$(nproc)"         Build all TPC-C kernels + the glue plugins (libgaudium_tpc.so, _ga, _st, _ik)
#   make -j"$(nproc)" qwen3   Build the minimal Qwen3-8B kernel subset + libgaudium_tpc.so
#   make glue                 Build only the Synapse Graph Compiler glue plugins
#   make clean                Remove built kernel artifacts in $(KDIR)
#   make sim-run              Run kernels on the SDK's TPC simulator against host references (no card; docs/kernel-sim.md);
#                             SIM_CASES="attn_vpair ..." runs only these cases

SHELL      := /bin/bash
ROOT       := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
BUILD      ?= $(abspath $(ROOT)/../build)
KDIR       := $(abspath $(BUILD)/kernels)
TPC_SRC    := $(ROOT)/tpc
GLUE_SRC   := $(ROOT)/glue
TPC_CC     ?= tpc-clang
CXX        ?= g++
HABANA_INC ?= /usr/include/habanalabs

.PHONY: all qwen3 glue clean sim-run
# kernels.mk (included next) starts with per-ELF rules: without this a bare `make` would build only its first object
.DEFAULT_GOAL := all

include $(TPC_SRC)/kernels.mk

all: $(KERNEL_OBJS) $(KDIR)/libgaudium_tpc.so $(KDIR)/libgaudium_ga.so $(KDIR)/libgaudium_st.so $(KDIR)/libgaudium_ik.so $(KDIR)/libgaudium_sp.so $(KDIR)/libgaudium_sr.so $(KDIR)/libgaudium_mme.so

glue: $(KDIR)/libgaudium_tpc.so $(KDIR)/libgaudium_ga.so $(KDIR)/libgaudium_st.so $(KDIR)/libgaudium_ik.so $(KDIR)/libgaudium_sp.so $(KDIR)/libgaudium_sr.so $(KDIR)/libgaudium_mme.so

QWEN3_OBJS := \
  $(KDIR)/attn128_prep_g8q4_gaudi2.o \
  $(KDIR)/attn128_prepp_g8q4_gaudi2.o \
  $(KDIR)/attn128_post_g8q4_gaudi2.o \
  $(KDIR)/attn128_combine_gaudi2.o \
  $(KDIR)/attn128_combinex_gaudi2.o \
  $(KDIR)/attn128_combine_pair_gaudi2.o \
  $(KDIR)/attn_softmax_chunk_gaudi2.o \
  $(KDIR)/attn_softmax_chunkx_gaudi2.o \
  $(KDIR)/attn_softmax_pack_gaudi2.o \
  $(KDIR)/add_norm_gaudi2.o \
  $(KDIR)/add_normp_gaudi2.o \
  $(KDIR)/zero_gaudi2.o \
  $(KDIR)/samp_bmax_gaudi2.o \
  $(KDIR)/samp_init_gaudi2.o \
  $(KDIR)/samp_part_gaudi2.o \
  $(KDIR)/samp_red_gaudi2.o \
  $(KDIR)/samp_gumbel_gaudi2.o \
  $(KDIR)/samp_final_gaudi2.o

qwen3: $(QWEN3_OBJS) $(KDIR)/libgaudium_tpc.so

$(KDIR):
	@mkdir -p $@

# TPC simulator check (no card; docs/kernel-sim.md): the cases of sim/sim_check.cpp run on the SDK's TPC simulator
# (habanalabs-tools), instantiated through this glue, against host references
HABANA_TOOLS ?= /usr/lib/habanatools
$(KDIR)/sim_check: $(ROOT)/sim/sim_check.cpp | $(KDIR)
	$(CXX) -O1 -std=c++17 -I$(HABANA_TOOLS)/include -I$(HABANA_INC) $< -o $@ -L$(HABANA_TOOLS) -ltpc_tests_core_ext -ldl

# the objects of vit_clip, ga_audio, direct_shortlist, direct_row_list, draft_fp8 and ga_kv8, read by name (sim_check says which one is missing)
SIM_NAMED_OBJS := $(IMAGE_OBJS) $(patsubst %,$(KDIR)/%_gaudi2.o,ga_argmax ga_softmax_ring ga_softmax_ringx ik_argmax ik_margmax ik_softcap ik_mcap ga_gelu vit_join_clip vit_gated_gelu_clip vit_normheads_clip vit_sandwich_clip ga_act ga_act_clip ga_biasnorm ga_lnrelu ga_lnrelu_pad ga_relattn ga_relattn_clip ga_resnorm \
  ga_resnorm_clip ga_resnorm_bare_clip ga_rmsnorm ga_rmsnorm_clip ga_subsample ga_subsample_taps direct_row_cat direct_rows_plan direct_rows_plan_from direct_rows_plan_listed direct_rows_plan_listed_from direct_rows_plan8 direct_rows_plan8_listed direct_rows_plan8_listed_from direct_rows_one direct_rows_one_fp8 \
  direct_mcomb_columns moe_mcomb moe_mgather moe_wave_gather_fp8 direct_swiglu_fp8 direct_swiglup_fp8 direct_swiglu_rows_fp8 moe_wave_swiglu moe_wave_swiglup moe_wave_comb_fp8 moe_wave_combp_fp8 direct_rows_copy direct_rows_copy48 direct_rows_copy_list direct_rows_group_from direct_rows_group56_from direct_ids8 direct_ik_act direct_ik_act_fp8 direct_mcomb_pieces_fp8 ik_deq_w4_gu_k ik_deq_w4_dn_k ik_deq_w8_gu_k ik_deq_w8_dn_k ik_deq_w4_gu_f ik_deq_w4_dn_f ik_deq_w8_gu_f ik_deq_w8_dn_f ik_softmaxh ik_qpreph ik_kvpreph ik_combineh ik_gin ik_mgate ik_softmax ik_dkv ik_dcomb direct_shortlist1 direct_shortlist2 direct_row_list direct_f32_rows df_conv dg_ungroup mg_rmsnorm \
  ga_prep ga_prepk ga_qprep ga_prep_kv8 ga_prepk_kv8 ga_qprep_kv8 attn_softmax8t ga_core8 ga_core8_fp8 ga_core8_oct ga_core8_fp8_oct ga_halves ga_core8_half ga_core8_fp8_half \
  attn_softmax8_tree attn_softmax8_ring_tree attn_softmax16_tree attn_softmax16_ring_tree mg_attn_prep_vp_tree mg_attn_prep_v8_tree ds_softmax df_softmax ds_softr df_softr \
  mxfp4_deq mxfp4_deq_sel mxfp4_deq_w1_live mxfp4_deq_w2_live mxfp4_mv_w1 mxfp4_mv_w2 nc_route nc_route_p nc_relu2 nc_relu2_p2 nc_wave_plan nc_wave_count nc_wave_sum nc_wave_place nc_wres_init nc_wres_read_norm nc_wres_write nc_wres_write2 nc_wres_read_norm_fp8 nc_relu2_fp8 nc_wres_write_s nc_wres_write2_s nc_bf16_to_fp8_row nc_fp8_descale_bf16 v2_mxfp4_deq_fp8 v2_mxfp4_deq_fp8_w2 v2_split_2row v2_relu2_split v2_comb_2row v2_route_plan v2_plan_count v2_plan_place v2_copy_fp8_w1 v2_copy_fp8_w2)
# the head counts and norms of the other families in attn_out and resnorm, <object>:<source>:<flags, joined by +>: built for the simulator only
SIM_SHAPES := attn_out_g4q6:attn_out_gaudi2.c:-DATT_GATE_AT=ATT_GATE+-DBF16 attn_out_g2q8_fp8:attn_out_gaudi2.c:-DATT_GATE_AT=ATT_GATE+-DATT_NKV=2+-DATT_GQ=8 \
  attn_out_d128_g8q4:attn_out_gaudi2.c:-DATT_DH=128+-DATT_NKV=8+-DATT_GQ=4+-DBF16 attn_out_d128_g8q4_fp8:attn_out_gaudi2.c:-DATT_DH=128+-DATT_NKV=8+-DATT_GQ=4 \
  resnorm:resnorm_gaudi2.c:-DBF16 resnorm_fp8:resnorm_gaudi2.c: resnorm_scale:resnorm_gaudi2.c:-DSCALE+-DBF16 resnorm_scale_fp8:resnorm_gaudi2.c:-DSCALE
SIM_SHAPE_OBJS := $(foreach k,$(SIM_SHAPES),$(KDIR)/$(word 1,$(subst :, ,$(k)))_gaudi2.o) $(patsubst %,$(KDIR)/%_gaudi2.o,ga_resnorms ga_resnorm_fp8 ga_resnorms_fp8)
define SIM_SHAPE_RULE
$$(KDIR)/$(1)_gaudi2.o: $$(TPC_SRC)/$(2) $$(TPC_SRC)/attn_shape.h $$(TPC_SRC)/sigmoid_lut.h $$(TPC_SRC)/mg_norm.h | $$(KDIR)
	cd $$(TPC_SRC) && $$(TPC_CC) -march=gaudi2 -O2 $(subst +, ,$(3)) -x c++ -c $(2) -o $$@
endef
$(foreach k,$(SIM_SHAPES),$(eval $(call SIM_SHAPE_RULE,$(word 1,$(subst :, ,$(k))),$(word 2,$(subst :, ,$(k))),$(word 3,$(subst :, ,$(k))))))
sim-run: $(KDIR)/gdn_gate_gaudi2.o $(KDIR)/gdn_gate_rows_gaudi2.o $(KDIR)/gdn_post_widez_gaudi2.o $(KDIR)/gdn_post_wide_fp8_gaudi2.o $(KDIR)/gdn_post_wide_gaudi2.o $(KDIR)/gdn_post_wide_k16r2_gaudi2.o $(KDIR)/gdn_postd_k16r2_gaudi2.o $(KDIR)/gdn_postd_gaudi2.o $(KDIR)/gdn_postdz_gaudi2.o $(KDIR)/gdn_postdpz_gaudi2.o \
         $(ATTN_COLS_OBJS) $(VIT_OBJS) $(ATTN_ROWS_OBJS) $(KDIR)/attn_prep_g2q8_gaudi2.o \
         $(KDIR)/mg_attn_prep_gaudi2.o $(KDIR)/mg_attn_prep_vp_gaudi2.o $(KDIR)/mg_attn_prep_v8_gaudi2.o \
         $(KDIR)/attn_softmax16_bf_gaudi2.o $(KDIR)/attn_softmax16_ring_gaudi2.o $(KDIR)/attn_softmax8_gaudi2.o $(KDIR)/attn_softmax8_ring_gaudi2.o $(KDIR)/attn_softmax16poly_gaudi2.o \
         $(KDIR)/attn128_combine_vp_gaudi2.o $(KDIR)/attn128_combine_vp_acc_gaudi2.o $(KDIR)/attn128_combine_vp_oct_gaudi2.o \
         $(KDIR)/mg_rmsnorm_both_gaudi2.o $(KDIR)/df_conv_fp8_gaudi2.o $(KDIR)/dg_ungroup_fp8_gaudi2.o \
         $(KDIR)/mg_swiglu_bf16_gaudi2.o $(KDIR)/mg_swiglu_fp8_gaudi2.o $(KDIR)/mg_attn_gate_gaudi2.o $(KDIR)/mg_attn_gate_f32_gaudi2.o $(KDIR)/mg_attn_gate_f32_fp8_gaudi2.o $(KDIR)/mg_attn_out_gaudi2.o $(KDIR)/mg_attn_out_fp8_gaudi2.o $(KDIR)/mg_post_norm_add_gaudi2.o $(KDIR)/mg_rmsnorm_fp8_gaudi2.o $(KDIR)/mg_resnorm_gaudi2.o $(KDIR)/mg_resnorm_fp8_gaudi2.o $(SIM_SHAPE_OBJS) $(KDIR)/mg_logit_softcap_gaudi2.o \
         $(KDIR)/gdn_f32r_gaudi2.o $(KDIR)/direct_gdn_f32rc_gaudi2.o $(KDIR)/gdn_f32v_gaudi2.o $(KDIR)/gdn_f32b_gaudi2.o $(KDIR)/direct_gdn_f32bc_gaudi2.o $(GDN_GRID_OBJS) $(GDN_CHUNKS_OBJS) $(GDP_OBJS) $(DSA_OBJS) $(WRES_FUSED_OBJS) $(DRAFT_SHORTLIST_OBJS) $(DRAFT_GROUP_OBJS) \
         $(KDIR)/direct_silu_gaudi2.o $(KDIR)/direct_swiglu_gaudi2.o $(KDIR)/direct_embed_gaudi2.o $(KDIR)/ga_softcap_gaudi2.o $(KDIR)/ga_softcap_ban_gaudi2.o $(KDIR)/ga_ple_gaudi2.o $(KDIR)/direct_wave_plan_gaudi2.o $(KDIR)/direct_rows_count_gaudi2.o $(KDIR)/direct_rows_sum_gaudi2.o $(KDIR)/direct_rows_place_gaudi2.o $(KDIR)/direct_silup_gaudi2.o $(KDIR)/direct_embedp_gaudi2.o $(KDIR)/qsa_prep_gaudi2.o $(KDIR)/qsa_prepo_gaudi2.o $(KDIR)/attn_prep_g2q8_gaudi2.o $(KDIR)/attn_prepo_g2q8_gaudi2.o $(KDIR)/attn_prepov8_g2q8_gaudi2.o \
  $(KDIR)/ple_gather_gaudi2.o $(KDIR)/libgaudium_mme.so $(KDIR)/moe_wave_plan_gaudi2.o $(KDIR)/moe_wave_plan_fp8_gaudi2.o \
  $(KDIR)/gdn_relayout_gaudi2.o $(KDIR)/gdn_relayouts_gaudi2.o \
  $(KDIR)/gdn_gatec_gaudi2.o $(KDIR)/gdn_gatecv_gaudi2.o $(KDIR)/gdn_prepa_gaudi2.o $(KDIR)/gdn_prepb_gaudi2.o $(KDIR)/gdn_preps_gaudi2.o $(KDIR)/gdn_prep2s_gaudi2.o \
  $(KDIR)/moe_expand_gaudi2.o $(KDIR)/moe_expand2_gaudi2.o $(KDIR)/moe_expandd_gaudi2.o $(KDIR)/moe_hot_gaudi2.o $(KDIR)/moe_pack_ids_gaudi2.o $(KDIR)/attn_vappend8_gaudi2.o $(KDIR)/attn_vnat_gaudi2.o $(KDIR)/attn_vnat8_gaudi2.o $(KDIR)/attn_softmax16_gaudi2.o $(KDIR)/attn_softmax16p8_gaudi2.o $(KDIR)/attn_combine_gaudi2.o $(KDIR)/attn_combinex_gaudi2.o $(KDIR)/attn_combine_pair_gaudi2.o \
  $(KDIR)/attn128_prep_g8q4_gaudi2.o $(KDIR)/attn128_prepp_g8q4_gaudi2.o $(KDIR)/attn128_combine_gaudi2.o $(KDIR)/attn128_combinex_gaudi2.o $(KDIR)/attn128_combine_pair_gaudi2.o $(KDIR)/attn_softmax_pack_gaudi2.o \
  $(KDIR)/attn_prep_gaudi2.o $(KDIR)/attn_prepq_gaudi2.o $(KDIR)/attn_prepr_gaudi2.o $(KDIR)/attn_preprk8_gaudi2.o $(KDIR)/attn_preprk8q_gaudi2.o $(KDIR)/attn_kexp8_gaudi2.o $(KDIR)/attn_stagek8_gaudi2.o $(KDIR)/attn_qs16_gaudi2.o $(KDIR)/sim_check $(KDIR)/zero_gaudi2.o $(KDIR)/add_norm_gaudi2.o $(KDIR)/add_normp_gaudi2.o $(KDIR)/add_norm_fp8_gaudi2.o $(KDIR)/add_norm_fp8y_gaudi2.o $(KDIR)/attn_post_f32_gaudi2.o $(KDIR)/attn_post_f32_fp8_gaudi2.o $(KDIR)/gdn_postd_gaudi2.o $(KDIR)/gdn_postd_fp8_gaudi2.o $(KDIR)/df_topk1_gaudi2.o $(KDIR)/df_topk2_gaudi2.o \
  $(KDIR)/qsa_select_gaudi2.o $(KDIR)/qsa_selectb_gaudi2.o $(KDIR)/qsa_pack_gaudi2.o $(KDIR)/qsa_flat_softmax_gaudi2.o $(KDIR)/qsa_flat_softmaxp_gaudi2.o $(KDIR)/attn_v4dq_gaudi2.o $(KDIR)/attn_prep_k8v4_gaudi2.o $(KDIR)/attn_softmax_chunk_k8v4_gaudi2.o $(KDIR)/attn_softmax_chunkx_k8v4_gaudi2.o $(KDIR)/attn_combine_k8v4_gaudi2.o $(KDIR)/attn_combinex_k8v4_gaudi2.o $(KDIR)/attn_combine_pair_k8v4_gaudi2.o \
  $(KDIR)/moe_ar2_expand_gaudi2.o $(KDIR)/moe_ar3_expand_gaudi2.o $(KDIR)/moe_ar4_expand_gaudi2.o $(KDIR)/moe_ar2_expandd_gaudi2.o $(KDIR)/moe_ar3_expandd_gaudi2.o $(KDIR)/moe_ar4_expandd_gaudi2.o \
  $(KDIR)/moe_act_gaudi2.o $(KDIR)/moe_act_fp8_gaudi2.o $(KDIR)/hc_combine_gaudi2.o $(KDIR)/hc_combine_fp8_gaudi2.o $(KDIR)/hc_comb_norm_gaudi2.o $(KDIR)/hc_comb_norm_fp8_gaudi2.o \
  $(KDIR)/attn_post_f32_g2q8_gaudi2.o $(KDIR)/attn_post_f32_fp8_g2q8_gaudi2.o $(KDIR)/gdn_postd_k16r2s_gaudi2.o $(KDIR)/gdn_postd_fp8_k16r2_gaudi2.o $(KDIR)/gdn_postd_fp8_k16r2s_gaudi2.o \
  $(KDIR)/moe_idx_gu_gaudi2.o $(KDIR)/moe_idx_gu_fp8_gaudi2.o $(KDIR)/moe_route_gaudi2.o $(KDIR)/moe_routesg_gaudi2.o $(KDIR)/hc_norm_gaudi2.o \
  $(KDIR)/moe_idx_dn_gaudi2.o $(KDIR)/moe_idx_dn_fp8_gaudi2.o $(KDIR)/moe_idx_sum_gaudi2.o $(KDIR)/hc_comb_normp_gaudi2.o $(KDIR)/hc_comb_normp_fp8_gaudi2.o $(KDIR)/hc_mix_gaudi2.o $(KDIR)/hc_mixref_gaudi2.o $(KDIR)/qsa_gather_gaudi2.o $(KDIR)/qsa_gatherp_gaudi2.o $(KDIR)/qsa_gatherv8_gaudi2.o $(KDIR)/qsa_gatherpv8_gaudi2.o \
  $(KDIR)/qsa_sp_softmax_gaudi2.o $(KDIR)/qsa_sp_softmaxp_gaudi2.o $(KDIR)/qsa_sp_out_gaudi2.o $(KDIR)/qsa_sp_outp_gaudi2.o \
  $(foreach k,qsa_score qsa_selectr qsa_selectrs qsa_near qsa_nearv8 qsa_flat_valuesv8 qsa_sp_softmaxn qsa_sp_softmaxg,$(KDIR)/$(k)_gaudi2.o) \
  $(KDIR)/moe_wave_comb_fp8_gaudi2.o $(KDIR)/moe_wave_combp_fp8_gaudi2.o \
  $(KDIR)/steer_gaudi2.o $(KDIR)/libgaudium_tpc.so $(KDIR)/libgaudium_st.so $(KDIR)/libgaudium_sr.so \
  $(foreach k,mix mixf norm mixn mixfn mgatef mgatefn save conva convas convm convms w4_comb kvprep kvpreps route_r route_rp w4_plan,$(KDIR)/ik_$(k)_gaudi2.o) \
  $(KDIR)/ik_deq_w4_gu_gaudi2.o $(KDIR)/ik_deq_w4_dn_gaudi2.o $(KDIR)/ik_deq_w8_gu_gaudi2.o $(KDIR)/ik_deq_w8_dn_gaudi2.o $(KDIR)/libgaudium_ik.so $(SIM_NAMED_OBJS)
	LD_LIBRARY_PATH=$(HABANA_TOOLS)$${LD_LIBRARY_PATH:+:$$LD_LIBRARY_PATH} $(KDIR)/sim_check $(KDIR) $(SIM_CASES)

clean:
	rm -rf $(KDIR)
