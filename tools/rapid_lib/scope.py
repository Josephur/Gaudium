"""What Rapid can show and what it cannot. One text for `rapid scope` and for the guide."""
from . import plans

TEXT = """\
Rapid answers one question. Of several versions of **one prefill or decode program**, on **one loaded model**, which give the control's output, and which run faster? Everything else is outside it.

Work that Rapid cannot express is measured directly under AGENTS.md §5. That work is not second-class. Nobody needs a Rapid result to propose it, to test it or to merge it.

**Good at. Use it first for these.**

- Screening many versions of one prefill or decode program on one model load: operation order (`priority` weights or a custom Python scheduler via `order`) and replaced `.c` and `.s` TPC kernels on every model, plus chaining, issue order, tile width, and tiles in flight on NemoChonk.
- Rejecting a wrong program in seconds (bit-exact final-logit check against the control on real tokens) and deduplicating candidates that compile to the same program.
- Screening a changed program over a long real text (`--replay`, `1 + N` checked positions per 4,096-token block, 33 by default) and getting a first closeness screen for new arithmetic (equal-token share, KL lower bound, perplexity ratio).

**Works, with limits. Read the limit before you use the number.**

- **Stage timing.** One prompt tile or one decode step at one context depth, 2–20 samples on one load. Ranks leads above ~3% against that load's control; not a serving speed.
- **Replay timing and checks.** Single-run read/generate figures are indicative only (control fill and `--full`; quick mode prints no candidate speed). Compares tokens and score digests at checked positions, not K/V rows or (on single-card families) state between blocks.
- **Quick mode** ({windows}). Control fills the context once; candidates replay only windows at both ends and around 8K, 32K, 64K, 128K, 250K, and 512K from the control's rows. Faults outside the windows or needing candidate-built history are missed; `--full` checks every block.
- **Gemma 4, Inkling 2, Muse, Qwen3/3.6/3.8, Holo4, Qwen4.** One card, BF16 weights and K/V, one lane, K=0, operation order and replaced `.c`/`.s`/`.o` TPC kernels (no tile/chain/pipeline/time switches or `--baseline`). Models without quick mode fill the whole context per candidate. Inkling 2 in a context of 32,768 to 262,144 tokens reads its prompt page by page: a replay that changes the prompt programs is refused there (#1360), changed decode steps run.
- **NemoChonk wide command area (#745, #1245).** Rapid omits the MTP block and runs every NemoChonk load trunk-only in the 128 MiB common command area (`GAUDIUM_NEMO_WIDE_COMMANDS=0`, 1,024-row tiles). One-card Nano up to 262,144 context serves wider tiles even without MTP, so preflight and `report` print in capitals that Rapid's control is `GAUDIUM_NEMO_WIDE_COMMANDS=0` (one-card Nano above 262,144 is not affected). Served four-card Flash keeps the MTP block resident on the last rank (giving different last-rank memory and placement inputs from Rapid's trunk-only load) and chooses its command area at load time: MTP-disabled loads (`--draft-model <id>=off`) keep the 128 MiB common area (1,024-row tiles), while eligible one-lane loads with active built-in MTP and `--draft-head fp8` (up to 1,048,576 context) choose the 224 MiB wide command area with co-resident 1,024- and 4,096-row tiles (the 65,536-token unread cutoff selects the tile width within that area, and a K=0 request on that active-MTP load uses the very same plan as K=3). `plan` and `report` state all three configurations explicitly.
- **Formats, command memory, multi-card, and time.** The engine resolves weight formats (printed in preflight and every report; name them with every number). Full command memory reuses the control's spare programs and refuses candidates that run different programs. Multi-card is NemoChonk only (1–8 workers in both batch and `live` modes; 1-card Nano and 4-card Flash batch card-qualified; multi-card `live` and non-NemoChonk `live` are host-tested pending on-card qualification). Leases are 12–25 min (up to 90 min with `--replay`); rounds that will not fit are not started. Untested replay lengths print a warning before any card is taken.

**Not good at. It runs, but the answer is weak. Use the named tool.**

- **New arithmetic quality:** use `tools/quality/quality.py` and the task suites (replay uses one text and one greedy path).
- **Small gains (< ~3%):** use a matched, repeated end-to-end run.
- **Whole-request speed:** a stage gain shrinks end to end by that stage's share of the request.
- **Finding the bottleneck:** Rapid compares programs; profile first (AGENTS.md §1a).

**Cannot do. Do not use Rapid for these, and do not read its output as evidence for them.**

- **Generation from scratch.** Replies past per-block generated tokens (default 32, max 512), sampling, penalties, constrained output, or stop rules. Every generated replay token receives the control's token. `REPLAY EXACT` is not a generation result.
- **Drafting and speculation.** DFlash2, DSpine, MTP, prompt lookup, accepted tokens per step, or any K > 0.
- **Serving.** HTTP, streaming, TTFT, concurrent requests, multiple lanes, batching, prefix reuse, prompt store, or media.
- **Load-time or Rust/interface changes.** Weight or K/V format comparisons, context/memory plans, card count/placement, engine builds, Rust code outside prefill/decode programs, firmware, cross-card transfers, or new kernel interfaces (a replaced kernel keeps its original operands, shapes, scalars, and launch contract).
- **Release proof.** A context, reply, or speed counts only after AGENTS.md §5 ladder runs (8K, 32K, 64K, 128K, 250K, and model max) generated from scratch, without drafts and with them.
"""


def text():
    """The statement, naming the models that have quick mode."""
    return TEXT.format(windows="models " + ", ".join(plans.WINDOWS))
