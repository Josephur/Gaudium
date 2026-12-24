# Ghost drafts (`--ghost-drafts`)

An opt-in view of speculative decoding: while a reply streams in the Web UI, the drafts the
drafter proposed for the step running now show in faint grey after the text. When the step
lands, the drafts the model kept are already part of the text, and the rest fade out, struck
through. Under the reply a line counts the drafts shown, how many were kept, their share, and how
many were kept per step.

It is off by default and only for clients that ask. It reads what the engine already has and
changes no token: a reply is the same with ghost drafts on or off (greedy and sampled, text and
images).

## Turning it on

```
gaudium --serve ... --ghost-drafts
```

`GET /props` then carries `"ghost_drafts": {"enabled": true}` for each model whose engine reports
its drafts (the Qwen3 / Qwen3.5 / Qwen3.8 and Qwen4 engines, and on Direct also Muse Glimmer,
Gemma 4 and Inkling 2; not the graph engines of Gemma 4 or Inkling 2), and the Web UI shows a
**Ghost drafts** checkbox in its settings (on by default once offered). A server without the
flag adds nothing to `/props`, and the checkbox is not shown.

## On the wire

A streamed chat request (`/v1/chat/completions`, `"stream": true`, one choice) asks with
`"gaudium_ghost": true`. Its chunks then may carry a `gaudium_ghost` member:

```
data: {"id":..,"object":"chat.completion.chunk",..,"choices":[],"gaudium_ghost":{"draft":{"width":15,"tokens":[" the"," cat"," sat"]}}}

data: {"id":..,"choices":[{"index":0,"delta":{"content":" the cat"},"finish_reason":null}],"timings":{..},
       "gaudium_ghost":{"settle":{"solid":1,"faded":2},"draft":{"width":7,"tokens":[" on"," the"]}}}
```

- `draft`: the drafts the step running now verifies, as text pieces, one per token, that
  continue the reply's text. `width` is the step's verify width (the pieces can be fewer: see
  below).
- `settle`: what became of the last draft shown when its step landed. Its first `solid` pieces
  are text now (normally in the same chunk's `delta`; text the reply's output parser holds back,
  such as the start of a possible stop string or tag, follows in a later chunk), the next `faded`
  were rejected.
- A draft read before the report of the step it follows rides on that step's chunk. A draft read
  when every step so far was reported goes out at once in a chunk of its own, with
  `"choices":[]`.

Nothing else in the stream changes, and a request that does not ask, or any request to a server
without the flag, gets a byte-identical stream. Other APIs (completions, Messages, Responses),
`n > 1`, `--parallel` lanes of the graph engines, MTP tree steps and engines that offer no drafts in
`/props` send none. Direct Gemma 4 and Inkling 2 draft and verify in one submission, so their drafts
arrive together with the tokens they became; the other engines send them while the step runs.

## What is shown

- The pieces stop at the first special or added token, or an id outside the vocabulary: an image
  pad, an end-of-turn or a tag never shows as a ghost.
- They are read from a copy of the reply's incremental decoder, so the bytes of an unfinished
  character held back by the real stream finish the first piece, and the real decoder is never
  touched.
- The drafts shown are rows `1..=n` of the step's block of ids, where `n` is the narrowest of
  the step's verify width, the drafts it may accept (the gate's valid rows, when the gate is on),
  the tokens the request may still generate, and the block's draft rows
  (`ghost_rows` in `gaudium/verified/ghost.bend`).
- `solid` is the number of shown drafts the step both accepted and handed over before the reply
  ended; `faded` is the rest (`ghost_solid`, `ghost_faded`).

## How the engine reads them

For single-request Qwen4 DFlash2 and MTP, the engine already holds the next verify inputs on
the host. It previews the selected width just before submitting that step. The previous step
has finished and reported, so each preview gets its own chunk. This adds no device transfers.
The MTP agreement gate selects the width before the preview.

Several Direct lanes (`--parallel`) that draft say what each lane's step verifies just before the
step starts (Qwen4), or ahead of its tokens where the card drafts and verifies in one go. Only a lane
whose request asked says anything, so the other lanes' steps are as before.

For Qwen3 and Qwen3.8 the previous step wrote the block of ids on the card. The engine reads
rows `0..=n` of that block back on the copy stream after the writing step has completed:

- while collecting a step, for the step already in flight behind it (that step only reads the
  block now);
- right after launching a step when no older step is in flight.

The read is a few dozen bytes per step, only for a request that asked. Nothing goes back to the
card, so the steps and their tokens are the same.

## Cost

Measured on the card with the configuration in the pull request that added the feature
(Qwen3.8-27B FP8 weights, DSpine adaptive widths): see its description for the numbers.
