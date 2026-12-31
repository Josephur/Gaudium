# TPC kernels on the simulator

`make -C kernels sim-run` runs Gaudium TPC kernels on the TPC simulator of the Intel Gaudi SDK
(`habanalabs-tools`: `libtpc_tests_core_ext.so` and its headers under `/usr/lib/habanatools`),
without a card, and compares their outputs with host references and SDK kernels.

```bash
make -C kernels -j"$(nproc)" sim-run                  # builds what it needs, then runs every case
make -C kernels -j"$(nproc)" sim-run SIM_CASES="zero add_norm"   # runs only the named cases
build/kernels/sim_check build/kernels add_norm        # one case
```

`sim_check.cpp` uses two launch formats. Direct cases specify an object, an index space and
scalar arguments. Other cases use the graph GUID launch fixtures under `kernels/sim/fixtures/`
to construct the same descriptors that those graphs used. Both run with
`tpc_tests::RunSimulation`, which also checks index-space access patterns. A case prints
`pass` with the simulated cycle count, or what differed. The fixtures build only for
`sim-run` and live under `build/kernels/sim/`. Run these tests from a source checkout.

| Case | Kernel | Checks |
|---|---|---|
| `zero` | `gaudium_zero` (`zero_gaudi2.c`) | a `{64, 2048}` block filled with other values is all zero afterwards |
| `attn_softmax16_fp8` | `gaudium_attn_softmax16` | all 512 lookup mantissas match the original rounded BF16 polynomial, and FP8 probabilities and FP32 statistics match the BF16-polynomial kernel on whole, partially visible and empty chunks |
| `gdn_relayout` | `gaudium_gdn_relayout` | every FP32 word of 48 recurrent state heads agrees with the host layout in both directions, including a read from a nonzero slot |
| `gdn_valid_rows` | `gaudium_gdn_gate` (chunked, `-DVALID`), `gaudium_gdn_prepa` + `gaudium_gdn_prepb`, `gaudium_gdn_prep` (row-parallel and per-block, slotted) | a tile padded from Te to W rows with the slot pair `[slot, Te]` leaves the same bits as an unpadded Te-row tile in every row of its chunks and in the conv state, and zero rows past them (100/192, 150/192, 64/128, 1/8, 300/384, 192/192); a full tile's gate equals the three-input build's |
| `direct_gdn_grid_r2_*`, `direct_gdn_grid_r3_*` | `gdn_grid_*`, `gdn_grid_tile_*`, `gdn_grid_wide_*` | steps of 1 to 16 rows with random accepted counts, padded tiles of 32 and 64 rows from any start and the build for whole chunks leave the same output rows and the same state, bit for bit, as the definition in `gdn_grid.h` computed row by row, across chunk ends, with every fifth step run twice and the state a step writes full of NaN before it, and padding rows come out as zeros (32 and 48 value heads). The rows of one key head are so small that its products lie around 2^-126. `*_1_slot`: a state of one slot, which steps of one row write over. The simulator makes a store visible at once, so it cannot show a missing fence |
| `direct_gdn_one_*` | `gdn_one*` | a layer of one row in one launch leaves the convolution's rows, the state, the rows of the chunk and the output of `gdn_prepg_*`, `gdn_gate`, `gdn_grid_*` and `gdn_postd*` behind each other, bit for bit, over nine positions of which one ends a chunk, for one and two slots, with both gates and both forms of the output. The builds `gdn_ones*`, which take both sides of the kept rows in one operand, leave the same |
| `direct_gdn_chunks_r2`, `direct_gdn_chunks_r3` | `gdn_coef_*`, `gdn_rows`, `gdn_next`, `gdn_out` | with the products between them, which the matrix engines take on the card, done by the host: a tile of several chunks leaves the output rows and the state of the same definition, bit for bit |
| `direct_gdn_last_r2`, `direct_gdn_last_r3` | `gdn_last` | a tile whose prompt ends after 64 to 255 of 256 rows leaves the state in front of the last chunk and its rows so that a step of `gdn_grid_*` goes on with the bits of the definition. `direct_gdn_chunks_*` runs it on a full tile, where it leaves the state of `gdn_next` and no rows |
| `direct_gdn_operands_r2` | `gdn_prepg_k16r2`, `gdn_prepj_k16r2` | both layouts of the operands, by row for `gdn_grid_*` and as the stacks of the products, hold the same bits |
| `direct_gdn_two_r2`, `direct_gdn_two_r3` | `direct_prompt_prepa`, `gdn_unitj_*` | the operands of a wide tile in two steps, the convolution and then the norm of q and k, hold the bits of `gdn_prepg_*` in every row of the prompt and zeros behind it (256, 129, 64 and 1 of 256 rows), with the same convolution state |
| `direct_gdn_wide` | `gdn_gate_rows`, `gdn_post_wide*` | the gate and the output norm of tiles of 64 to 512 rows, whose rows the cores share, against `gdn_gate`, `gdn_postdpz`, `gdn_postd_fp8` and `gdn_postd_k16r2`: the same bits |
| `attn_vnat8` | `gaudium_attn_vnat8` | every BF16 input encoding goes through the original V row reorder and the SDK cast kernels; the FP8 output matches byte for byte at 128 and 256 channels, and a retained update leaves preceding chunks untouched |
| `attn_softmax_chunkx` | Direct paged attention with BF16 probabilities | Compares probabilities and both FP32 statistics with the single-row staged kernel for full, causal and empty pages, including nonfinite inputs, different aligned bases and odd row counts. |
| `attn_softmax_pack` | `gaudium_attn_softmax_pack` (`attn_softmax_chunk_gaudi2.c -DPACKED`) | the probabilities and statistics of packed texts of 1 to 1,400 rows against the formula, with a NaN in every score a row must not read, rows without keys, a text across two pieces of 128 keys and tiles whose rows score only the keys of their own block; a row has the same bits whether or not its neighbours run with it. Prints the simulated cycles of a row |
| `ga_softmax_ring` | `ga_softmax_ring`, `ga_softmax_ringx` (`ga_softmax_ring_gaudi2.c`, Direct, no glue) | Gemma 4's softmax over the ring of a sliding layer against the same operations on the host, bit for bit: rings of 256 to 4,096 slots that fill, are full and wrap round their end, boxes that leave one, two or three rows over, images that see the rows behind them, a NaN in every slot a row must not see. Also prints the cycles of a row |
| `attn_combine_pair` | `gaudium_attn_combine` and `gaudium_attn128_combine` | plain, unrolled and paired prefill modes select their respective kernels and agree byte for byte for five rows, masked chunks and lane-dependent sums |
| `add_norm` | `gaudium_fused_add_norm` (`add_norm_gaudi2.c`, zero-centred weights) | the residual sums bit for bit, the normalised rows within one BF16 unit of the host reference, and at most 1 % of them one unit off (0 measured) |
| `add_norm_plain` | the same with plain weights (`add_normp_gaudi2.o`, node parameter 1 = 1) | the same, with the two roundings of the plain form |
| `direct_rows_small` | `direct_rows_plan*`, `direct_rows_plan8*`, `direct_rows_copy*` | the slots of one to eight rows against a plain model of them, a bad route number and rows with the routes of another included; words outside a launch stay as they are, for the copies of the words too |
| `direct_rows_one` | `direct_rows_one`, `direct_rows_one_fp8` | a step of one row in one program leaves the bytes of the planner and the gather |
| `direct_rows_fp8` | `direct_swiglup_fp8`, `direct_swiglu_rows_fp8`, `moe_wave_swiglup`, `moe_wave_combp_fp8` | the builds that ask for all words of a row together, against the ordinary ones, for slots of one to eight rows: the same bytes |
| `direct_mcomb_columns` | `direct_mcomb_columns` | the combine whose cores share the channels of a row, against the one with a core a row: the same bytes |
| `moe_expand` | `gaudium_moe_expand`, `gaudium_moe_expand2` (`moe_expand_gaudi2.c`, without and with `-DTWO`) | every FP8 code times block scales of both expert matrix shapes matches the host expansion bit for bit (a zero weight is +0), codes by the source index and scales by the expert, the entries no expert is named for are left alone, and the two-tensor form reads a source index past the slots from the staged codes |
| `moe_pack_ids` | `gaudium_moe_pack_ids` (`moe_pack_ids_gaudi2.c`) | each routed expert gets one entry, the first assignment's, and every assignment points at its expert's entry |
| `ik_deq` | `gaudium_ik_deq_{w4,w8}_{gu,dn}` (`ik_deq_gaudi2.c`) | an Inkling 2 layer's packed routed experts (the packer's lane, column and scale layout) expand to the BF16 gate, up and down matrices of the dense prefill form, bit-exact, in the channel pair order the three share; prints the simulated cycles per 256-lane vector |
| `ik_merged` | the merged Direct builds of a decode step (`ik_mixn`, `ik_mixfn`, `ik_mgatefn`, `ik_convas`, `ik_convms`, `ik_kvpreps`, `ik_route_rp`) | each writes byte for byte what the separate launches it replaces write (rows, history rings, K/V rows, plan and weights), on one and three rows (the plan: one), at ring positions before, across and after a wrap; prints the simulated cycles of both forms |
| `qsa_select` | `gaudium_qsa_select` (`qsa_select_gaudi2.c`, without and with `-DBITMAP`) | every selection mask word and every block bitmap word matches a plain sort by score and block index, for five score patterns (distinct, eight levels, sparse with both zeros, a tie over half the row, all equal) at 513 to 65,535 blocks, several rows, and the history mode; words the kernel must not write keep their fill |
| `qsa_select_wide` | the same | the same at 65,536 to 622,592 blocks (the kernel's limit: a context of 2,490,368 positions), where the keys of most blocks no longer fit in local memory |
| `qsa_bad_key` | `gaudium_qsa_score`, then `gaudium_qsa_select` and the copy behind it | rows whose products hold damaged values (NaN of both signs, both infinities, huge numbers, any word): the scores carry no sign, the selection takes exactly its budget of blocks and only blocks the row has, words it must not write keep their fill, and the copy leaves no slot with what an earlier request put there |
| `vit_normheads` | `vit_normheads` (`vit_normheads_gaudi2.c`, Direct, no glue) | every head row's norm, weight and rotation against the formula in double precision: the sum of its two BF16 parts for queries and keys, one part for values; a row of zeros stays zero |
| `vit_sandwich` | `vit_sandwich` (`vit_sandwich_gaudi2.c`, Direct, no glue) | the residual stream within 1e-4 of `x + rms(y) g1`, where `y` comes in two F32 parts, and the normed rows of it in two BF16 parts; a zero sublayer output leaves the stream as it was |
| `vit_softmax` | `vit_softmax` (`vit_softmax_gaudi2.c`, Direct, no glue) | the weights of rows with different key ranges against the formula, zero outside the range, for 2,560 and 8,192 keys. Also prints the cycles of each |
| `ga_ple` | `gaudium_ga_ple` (`ga_ple_gaudi2.c`, Direct, no glue) | the per-layer inputs of the Gemma 4 E sizes against the reference chain with its BF16 roundings, for 128 to 384 channels, 1 to 35 layers and 1 or 9 rows: ids at both ends of the table's two halves, ids outside the table (their own row is zero) and a block of zeros; at most one unit of the larger term off, and at most 2 % of the values |
| `direct_ds_base8` | `ds_base8` (`ds_tail_gaudi2.c -DBASE8`, Direct, no glue) | DSpine's base scores from the FP8 output matrix hold the bits of `ds_base` over the same matrix in BF16, and follow the formula in double precision, for 256, 4,096 and 5,120 channels, with a NaN in every row that no candidate names. An id that is no row scores -3e38 and leaves the others as they are. Prints the cycles of both |
| `ga_argmax`, `ik_argmax`, `ik_margmax` | `ga_argmax`, `ik_argmax`, `ik_margmax` (`*_gaudi2.c`, Direct, no glue) | greedy lowest-index argmax across positive, all-negative and tied rows; any NaN or +/-Inf in `0..V`/`0..NV` (or BF16 sum overflow in `ik_margmax`) outputs `0` (`NO_PICK`), while NaN/+/-Inf in padded tail slots beyond `V`/`NV` are ignored |
| `ik_softcap`, `ik_mcap` | `ik_softcap`, `ik_mcap` (`*_gaudi2.c`, Direct, no glue) | Inkling 2 logit softcap (`cap=30` and `cap=0`): finite values match the host reference, non-finite valid inputs (and BF16 sum overflow in `ik_mcap`) output quiet NaN (`0x7FC0`), and padded tail slots `>= NV` stay finite `0xFF7F` |
| `vit_join` | `vit_join`, `vit_join_clip` (`vit_join_gaudi2.c`, Direct, no glue) | both BF16 parts of every value of every head at its place beside the others: the first the value rounded with ties to even, the second what that leaves |
| `check_is_sharp` | the kernel against three wrong references: the other weight form, the plain form without its first rounding, a norm of the unrounded sum | each must fail: proves the comparison sees those errors |

## What it does not see

The simulator models the TPC's instructions and numerics, not its timing or its store queue: a
store is visible to the next load at once. A hazard that only shows on the card (the "stale
zeros" note in `add_norm_gaudi2.c`) is out of its reach, and so is anything about the graph the
kernel runs in. The regression gate ([docs/gate.md](gate.md)) covers the kernels on the card. Two more
differences were measured:

- **S0 right behind a move into it.** A load in the instruction after a load-unit move into S0
  (`mov.f32 S0, S28`, then `ld_l_v V4, S0`) still sees the old S0 on the card. Other registers are right.
  tpc-clang does not know the difference. `gaudium/tests/direct_kernel_sources.rs` looks for the pair when
  pins are renewed. If it finds one, change the order of the loads around it.
- **Sums at the edge of the normal range.** The simulator turns every exact result of an FP32 multiply-add
  below 2^-126 into 0. The card rounds it first, so one within 2^-150 of 2^-126 becomes 2^-126.
  `gdn_grid.h` avoids such sums.
- **A load of what the same launch has stored.** Measured with `gdn_grid`: a vector load of an address that a
  vector store of the same launch wrote can bring the old bytes when other work loads the memory. It happened in up
  to 18 % of the launches of one case and in none of others with the same code. The semaphore pair the TPC user
  guide names for this (`aso` on the vector pipe, then on the scalar pipe) changed nothing. So a kernel keeps what
  it still needs in local memory or registers, and never reads its own output back. To test it, fill the output with
  NaN before the call, as `case_direct_gdn_grid` does.

One more difference was measured: on the card, a vector load of an address that the same launch has
stored can bring the old bytes when other work loads the memory, and the semaphore pair of the TPC user
guide (`aso`) does not help. So a kernel keeps what it still needs in local memory or registers and never
reads its own output back. `cargo test --test kernel_read_back` names every pinned kernel that loads and
stores the same operand.

## In CI

The hosted CI installs `habanalabs-tools` to compile the kernels and runs `sim-run` after the
compile check. Nothing of the SDK is cached or uploaded, and `sim_check` stays in
`build/kernels/`, which never reaches a release.

## Adding a case

Add a case to `sim_check.cpp`. Fill host buffers, call `simulate()` with the kernel object,
inputs, outputs, scalar words and explicit launch geometry, then compare with a C++
reference. Add the object to the prerequisites of `sim-run` in
`kernels/sim/simulator.mk`. Existing GUID cases set their fixture inputs in `main`.
