"""What Rapid can show and what it cannot. One text for `rapid scope` and for the guide."""
from . import plans

TEXT = """\
Rapid answers one question. Of several versions of **one prefill or decode program**, on **one loaded model**, which give the control's output, and which run faster? Everything else is outside it.

Work that Rapid cannot express is measured directly under AGENTS.md §5. That work is not second-class. Nobody needs a Rapid result to propose it, to test it or to merge it.

**Good at. Use it first for these.**

- Trying many versions of a prefill or decode program on one model load. On every model: the order of operations, by priority weights or by your own scheduler on captured graphs. On NemoChonk also chaining, issue order, tile width, tiles in flight and replaced TPC kernels.
- Rejecting a wrong program in seconds. A timed screen compares every score of the tile or step bit for bit with the control's, on the same real tokens.
- Finding candidates that compile to the same program, so that each is counted once.
- Checking that a changed program still gives the control's tokens and scores deep in a long context (`--replay`), on one load. By default it compares the token and every score at 33 places in each block of 4,096 positions.
- A first figure for new arithmetic over a long text (`--replay` with a replaced kernel): the share of equal tokens, a lower bound of the KL divergence from the control, and a perplexity ratio from one place a block.

**Works, with limits. Read the limit before you use the number.**

- **Speed of a stage.** One prompt tile or one decode step at one context depth, 2 to 20 samples, on one load. It ranks candidates against the control of that load and shows leads above about 3 %. It is not a serving speed.
- **Speed in a replay.** One run per arm, so indicative only, and only for a whole fill: the control's, and a candidate's with `--full`. It shows where a program slows down with depth. Quick mode prints no candidate speed. Every block ends in a ragged tile and a readout. That is the program mix of a long conversation, not of one long prompt.
- **What a replay compares.** Tokens and scores at the checked places. It compares no K/V row, and on the single-card models no state between blocks. A wrong row that no checked place reads passes.
- **Context length of a replay.** Any multiple of 4,096 up to the model's rated context is accepted. The guide lists the longest replay that has run on a card for each model. Beyond that length a replay is untested, and the plan says so before a card is taken. Qwen4 at 1,048,576 does not load at all: the engine refuses the load on the card (issue 748). The context a model is loaded with can change the programs the engine builds: Qwen4 loaded for 1,048,576 reads prompts with other programs than Qwen4 loaded for 262,144. A replay qualifies a candidate for the programs of its own load only, so replay in a load of the context that is served.
- **Quick mode of a replay** ({windows}). The control fills the context once. A candidate is checked only in windows at both ends and around 8K, 32K, 64K, 128K, 250K and 512K, from the rows the control wrote. A fault outside the windows, or one that needs the candidate's own rows over the whole context, is missed. `--full` checks every block and costs one fill per candidate.
- **Gemma 4, Inkling 2, Muse, Qwen3 and Qwen4.** One card, BF16 weights and K/V, one lane, K=0, changes of order only. No kernel replacement, no tile, chain or pipeline choice, no baseline. Those of them without quick mode fill the whole context with every candidate of a replay.
- **A load whose command memory is full.** Gemma 4 31B at 262,144 fills its command memory with spare programs, and the order of a candidate can change the pages a program takes. A candidate is built with the control's spare programs, so that both run the same programs, and the report says so. A served build of that order can make a few other spare programs. On Gemma 4, Inkling 2, Muse, Qwen3 and Qwen4 a candidate that runs other programs than the control is refused alone with that reason.
- **Several cards.** NemoChonk only, 1 to 8 workers. One-card Nano and four-card Flash have card evidence.
- **The command area of NemoChonk.** Rapid runs every NemoChonk load in the common command area, with prompt tiles of 1,024 rows. The engine by itself serves one lane on one card from its wide command area, with wider prompt tiles, in the formats it measured them with and up to 262,144 context. For such a load the control is the program of `GAUDIUM_NEMO_WIDE_COMMANDS=0`, not the one the engine serves by itself. The off-card check and the report say so in capitals. Four-card Flash and loads above 262,144 context are served from the common area and are not affected.
- **Formats.** Rapid runs the formats the engine resolves for the load and cannot change them. The single-card models load BF16 weights and K/V. One-card Nano runs its experts in FP8 beside BF16 dense weights and K/V. The off-card check (`run --prepare-only`) and every report print them. Name them with every number.
- **Time.** A session lasts 12 to 25 minutes, a replay up to 90. Book what the plan needs, never the maximum as a margin: the off-card check prints the need where the site has past sessions. A timed round that does not fit is not started and says so. In a replay the control's fill always runs first. Candidates that do not fit behind it are not started, and the report keeps the fill. A fill that outlasts the lease itself ends the session without a result.

**Not good at. It runs, but the answer is weak. Use the named tool.**

- **Is new arithmetic good enough?** The replay figures come from one text and one greedy path. `tools/quality/quality.py` and the task suites decide.
- **Small gains.** Below about 3 % a stage timing is noise. Use a matched end-to-end run with repeats.
- **The gain of a whole request.** A stage saving shows smaller end to end, by the share of the request that the stage takes.
- **Where the time goes.** Rapid compares programs. It does not find the bottleneck. Profile first (AGENTS.md §1a).

**Cannot do. Do not use Rapid for these, and do not read its output as evidence for them.**

- **Generation from scratch.** A reply longer than the tokens generated per block (32 by default, 512 at most), sampling, penalties, constrained output and stop rules. A replay reads its text, and every generated token is fed the control's token. `REPLAY EXACT` is not a generation result.
- **Drafting and speculation.** DFlash2, DSpine, MTP, prompt lookup, accepted tokens per step, any K above 0.
- **Serving.** HTTP, streaming, time to first token, concurrent requests, more than one lane, batching, prefix reuse, the prompt store, media.
- **Anything fixed at load.** Weight formats and their conversion, the K/V format, the memory and context plan, the checkpoint, the card count and placement, the engine build. One session has one load. Compare two loads with direct runs.
- **Changes outside the prefill and decode programs.** Engine code in Rust, the loader, the sampler, tokenization, model math that needs new tensors or new weights, firmware, transfers between cards.
- **A new kernel interface.** A replaced kernel keeps the original operands, shapes, scalars and launch contract.
- **Proof for release.** A context, a reply or a speed counts only after the ladder runs of AGENTS.md §5: 8,192, 32,768, 65,536, 131,072 and 250,000 tokens and the model's maximum, generated from scratch, without drafts and with them.
"""


def text():
    """The statement, naming the models that have quick mode."""
    return TEXT.format(windows="models " + ", ".join(plans.WINDOWS))
