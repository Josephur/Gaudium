# Gaudium Gaudi 2 TPC-C kernel builds.
# Run on a host/container with the Intel Gaudi SDK's tpc-clang.
#
#   make -j"$(nproc)"         Build all TPC-C kernel objects
#   make -j"$(nproc)" qwen3   Build the Qwen3-8B kernel subset
#   make clean                Remove built kernel artifacts in $(KDIR)
#   make sim-run              Run kernels on the SDK's TPC simulator against host references (no card; docs/kernel-sim.md);
#                             SIM_CASES="attn_vpair ..." runs only these cases

SHELL      := /bin/bash
ROOT       := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
BUILD      ?= $(abspath $(ROOT)/../build)
KDIR       := $(abspath $(BUILD)/kernels)
TPC_SRC    := $(ROOT)/tpc
TPC_CC     ?= tpc-clang

.PHONY: all qwen3 clean
# kernels.mk (included next) starts with per-ELF rules: without this a bare `make` would build only its first object
.DEFAULT_GOAL := all

include $(TPC_SRC)/kernels.mk

all: $(KERNEL_OBJS)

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

qwen3: $(QWEN3_OBJS)

$(KDIR):
	@mkdir -p $@

# Source archives omit the simulator, which only runs from a checkout.
-include $(ROOT)/sim/simulator.mk

clean:
	rm -rf $(KDIR)
