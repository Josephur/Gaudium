# One Direct-SCAL program per token for Qwen4

On one HL-225, running both 20-layer bodies and the prediction head as
a single resident program per token brought the opt-in BF16 K=0
Direct-SCAL decoder to **140.7 decode and 74.6 wall tok/s at 7.106 ms
per token**. The matched
[Wave MME control](direct-wave-control.md#matched-input-processing)
measured 130.00 decode and 68.44 wall tok/s at 7.692 ms. Outputs are
unchanged: every full BF16 vocabulary row we compared is bit-identical
to the Wave reference. The decoder stays an experimental CLI option and
the serving path is unchanged.

## What changed

`--q4-direct-plan token` needs `--q4-direct-g2r1 reports` and the
public [G2CFirm SDK at 48a97cef](https://github.com/Josephur/G2CFirm-SDK/tree/48a97cef4bc6759539c83eff9d21f75025b799b6),
exported from G2CFirm `0bce714642703b94ea6f89599d31375634a303b1`.
The measured `eng_g2cf_mme.bin` is the SDK's default G2R1 image, SHA-256
`ff0373702979000347be001e8e23f8721648cb4aeb4d15c769dac179d762419c`.
The earlier [paired G2R1 image](direct-g2r1.md#what-changed) is still
accepted and runs the same programs more slowly.

* **One program per predicted token.** Each state parity has one
  program holding 1,567 nodes: both bodies and the head. A prefill row
  that predicts nothing runs a 1,500-node program without the head.
  The earlier schedules submit two bodies and a head separately.
* **Mixed pipeline.** The SDK packs ordinary matrix work, paired
  reductions and the routed expert trains behind checked waits, with
  up to 64 descriptors per engine in a dispatch. A token takes 53
  completion increments in one window. A 20-layer body took 222
  increments on the earlier pipeline.
* **Whole-token scratch.** The SDK admits one assignment of each
  scratch byte within a graph, so no activation can reuse another's
  bytes inside the token. The hot weight set is unchanged (20,485,632
  bytes). Scratch is 28,871,168 bytes, inside the 29,845,760 bytes the
  two-body layout reserves. To fit, the key and value cache gathers of
  the seven attention layers from layer 15 on move to HBM
  (14 × 2,228,224 bytes).
* **Shared routes and run table.** Both parities publish the same
  routes at the same cursor. They share one cleared 10,240-byte route
  span and one Compact run table of 121 records.
* **Host setup.** Both MME cores are read together during idle setup,
  the run table continues from the idle cursor, and a verified idle
  state carries to the next submission. With three or more host CPUs
  the completion wait first polls the mapped counter for up to 10 ms.
  That holds one host core during decode. Every per-row activation and
  completion check still runs.
* **Firmware.** The default image defers the wait for TPC signals on
  stock descriptors, where the earlier image waited before each one.

The measured build refused `--q4-resume-prefill`. The
[G2CFirm guide](../../g2cfirm.md) describes the later saved-prompt path.
Other model families and the server do not accept the Direct-SCAL switches.

## Scorecard

Tier A, December 13, 2026, 9:51–9:55 AM EST, one HL-225, release build
of this change, context 4,096, greedy K=0, one row, BF16 dense weights,
BF16 expert weights, BF16 `lm_head`, BF16 KV and recurrent state. Two
independent leases each ran the
[six prompts](direct-wave-control.md#matched-input-processing) twice in
one process. The inputs were the same token IDs after chat formatting
(36, 173, 116, 127, 97 and 80 tokens). The 36-token prompt warms the
decoder and is excluded. Values are medians over the ten scored
requests of each lease. Both leases produced the same 1,460 output IDs
as the Wave control.

| Execution | Decode tok/s | Wall tok/s | ms/step | TTFT ms | Prefill tok/s | GB/s | Peak | GiB |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| Wave, one prefill row then K=0 (control, earlier) | 130.00 | 68.44 | 7.692 | 893.2 | 129.9 | 897.6 | 36.64% | 66.06 |
| Direct, paired reports and TPC trains (earlier) | 76.44 | 41.15 | 13.082 | 1,449.4 | 80.0 | 527.8 | 21.54% | 65.58 |
| Direct, token program, first lease | 140.72 | 74.64 | 7.106 | 812.6 | 142.8 | 971.6 | 39.66% | 65.61 |
| Direct, token program, second lease | 140.74 | 74.63 | 7.106 | 812.8 | 142.7 | 971.6 | 39.66% | 65.61 |

AL is 1.000 (no speculation). GB/s uses the same logical bytes per row
as the Wave control, including SRAM hits, against the 2,450 GB/s peak.
It is not a hardware counter. Against the control, the token program
is 8.2% faster on decode and 9.1% faster on wall time, and takes
0.586 ms less per token.

Per decode row the process reported 7.044 ms for the submitted
sequence and 7.007 ms from submission to drain. About 0.10 ms per
token is left for the three small row uploads, sampling and readback.

### Memory

The HBM plan is 65.61 GiB in 1,024 buffers: 65.26 GiB weights,
0.09 GiB KV, 0.18 GiB recurrent state, 0.03 GiB step buffers and
0.05 GiB SCAL commands, kernels and tables. The model slab is
70,396,500,992 bytes, 31,195,136 more than the two-body layout because
of the moved gathers. SRAM holds 20,485,632 hot bytes and 28,871,168
scratch bytes. The session uses 1,628 command pages, 409 for each token
program. Context is fixed at 4,096 for this decoder.

## Where the gain came from

Tier A, December 13, 2026, 5:00–9:00 AM EST. These rows are
development builds of the same decoder on the same card, prompts and
method, one change at a time, each as two independent leases. All
matched the 1,460 reference IDs. Only the last row is the release
build of this change.

| Step | Image | Decode tok/s | ms/step | Submit to drain ms |
|:--|:--|--:|--:|--:|
| Three programs, long windows | paired | 118.00 / 118.03 | 8.47 | 7.828 |
| Three programs, mixed pipeline | paired | 125.64 / 125.59 | 7.96 | 7.398 |
| One 40-layer body and a head | paired | 127.01 / 126.95 | 7.88 | |
| One program per token | paired | 128.45 / 128.49 | 7.784 | 7.415 |
| Deferred TPC wait | `6607b9e1` | 135.39 / 135.30 | 7.39 | 7.014 |
| Shared run table | `6607b9e1` | 138.45 / 138.48 | 7.22 | |
| Carried idle state | `6607b9e1` | 139.70 / 139.71 | 7.16 | |
| Completion spin | `6607b9e1` | 140.69 / 140.67 | 7.108 | 7.008 |
| Default image | `ff037370` | 140.74 / 140.74 | 7.106 | 7.005 |
| Release build of this change | `ff037370` | 140.72 / 140.73 | 7.106 | 7.007 |

`6607b9e1` and `ff037370` are the first eight digits of two accepted
G2R1 digests in the pinned SDK. The mixed pipeline removed most of the
per-window completion round trips. Joining the programs removed two
idle setups and two completion waits per token. The deferred wait
removed about 0.40 ms of MME idle time inside the device span. The
three host options removed about 0.28 ms of host time between tokens.

Sharing one route span between parities instead of two was neutral
(135.51 / 135.53 against 135.38 / 135.50) and is kept because it lets
both parities share the run table.

The device span is now 7.007 ms. The Wave control's
[MME or TPC busy time](direct-wave-control.md#where-to-look-for-the-remaining-time)
is 6.086 ms per row for the same work, so roughly 0.9 ms of each token
is still engine idle time inside the program.

## Correctness

Tier A, December 13, 2026, 9:49–9:59 AM EST, release build of this
change with the default image, each in its own lease.

* **Full vocabulary.** On the
  [16-token prefix and 1,708 forced positions](direct-decode.md#full-vocabulary-comparison),
  the SHA-256 of every complete BF16 logit row matched the one-row Wave
  reference, with all 1,708 top-20 lists and all 532 fork checks. Mean
  NLL was 1.293489, PPL 3.645483 and top-1 68.85%, the reference values.
  Host argmax disagreed on zero rows. A separate 32-row run matched
  the same reference before any timing.
* **Generated text.** Both timed leases produced all 1,460 reference
  IDs. Seven further prompts (math, JSON, tool call, code, and one
  3,800-token retrieval prompt each at 10%, 50% and 90% depth)
  produced the same 164 IDs as the reference, with the host argmax
  agreeing on every row.
* **Device health.** No NaN was reported and the kernel log showed no
  ECC, MMU or RAZWI fault during any lease.

Because every compared row is bit-identical, perplexity, KL and task
accuracy equal those of the BF16 Wave reference.

## Reproduce

Follow [the G2R1 procedure](direct-g2r1.md#reproduce) with the SDK
revision above, the default image staged privately as
`eng_g2cf_mme.bin`, and these switches:

```bash
reader=(--q4-direct-g2r1 reports)
plan=(--q4-direct-plan token)
```

Keep at least three host CPUs available to the process for the
completion spin. With fewer the decoder still runs and waits in the
kernel instead.

## Later SDK snapshot

The pin later moved to the public
[G2CFirm SDK at 5e8a28f1](https://github.com/Josephur/G2CFirm-SDK/tree/5e8a28f1267e135cf4bfe14d58ce3f292eeec32b),
exported from G2CFirm `5770bcbbfe286f36556da4bc8d14ef961960b4b5`. Its
default `eng_g2cf_mme.bin`, SHA-256
`abcfd127b63ac2b985c24cb216f023143fa94d4f27f7c113450822e39751ba05`,
has an assembly command loop and retained profiles in one image. The
earlier digests are still accepted. The same inputs and checks were
repeated with a release build at the new pin, with no decoder change.

| Image | Decode tok/s | ms/step | Sequence ms | Submit to drain ms |
|:--|--:|--:|--:|--:|
| `ff037370`, earlier pin | 140.72 / 140.73 | 7.106 | 7.044 | 7.007 |
| `abcfd127`, this pin | 140.80 / 140.77 | 7.102 / 7.104 | 7.041 / 7.040 | 7.004 / 7.003 |

The token program is within 0.004 ms per step of the earlier image,
which is inside run-to-run spread. The firmware's own gains are in
command-loop time; this program already spends its span waiting on
engine work, so they do not show here. Exactness is unchanged: all
1,460 timed IDs match, 32 smoke rows and 1,708 forced BF16 rows match
in full with 0 host mismatches (NLL 1.293489, PPL 3.645483, top-1
68.85%), and the seven fidelity prompts match all 164 reference IDs.
The HBM plan is unchanged at 65.61 GiB.
