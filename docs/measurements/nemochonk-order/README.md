# Four-card NemoChonk prompt and writing order

A single paired screen on four Gaudi 2 cards used the Flash 422B preview
(revision `5941d164b2d55751022d52304750b9878eafac29`), Direct with compact
reports, one lane and 262144 context. Both loads used V2 FP8 routed experts,
BF16 dense and shared weights, BF16 target head, BF16 KV, FP8 index and full
FP8 draft head with BF16 draft layers and file draft experts.

The first load chained 1024-row prompt tiles and used polish-burst for writing.
The second used separate programs and explicit Time order. Rates are tokens/s
for fresh prompts and MTP-3 writing, excluding the first token from decode.
Each run forced 192 greedy tokens past any EOS. The token IDs matched across
orders and against a K=0 replay of each kept prefix. The three longer prompts
also retrieved all three passkeys. Marked probes ran separately.

| Input tokens | Chained prefill | Time prefill | Chained decode | Time decode |
|---:|---:|---:|---:|---:|
| 8192 | 3363.14 | 3008.42 | 72.57 | 71.08 |
| 32768 | 4408.95 | 3681.68 | 61.03 | 59.24 |
| 131072 | 4008.27 | 3833.22 | 55.83 | 52.90 |
| 256000 | 3722.03 | 3599.25 | 60.57 | 59.13 |

Transfers were slower in the Time run, especially at 32768 tokens. Rank 2
spent 37.16 ms per tile receiving and sending data versus 17.73 ms in the
chained run. The observed rate difference includes that variation. These
measurements cannot isolate the effect of the schedule or establish a gain
over the original Listed order. Reverse the load order and repeat with
independent prompts before drawing that conclusion.
