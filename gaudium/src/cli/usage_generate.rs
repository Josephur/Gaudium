//! CLI help text (environment variables, `--generate`, and `--embed` options).

pub(super) fn print_tail() {
    println!(
        "Live status environment variables:\n\
         \x20 GAUDI_LIVE_DIR        Job JSON directory (GAUDI_LIVE=0 disables this copy).\n\
         \x20                       Device engines also report to an installed /etc/gaudium-live link.\n\
         \x20                       Neither setting disables the card-lock check (GAUDI_CARDLOCK_DIR).\n\
         \x20 GAUDIUM_LIVE_ROOT     Used when GAUDI_LIVE_DIR is unset: the records go to\n\
         \x20                       <root>/.cardlock/live\n\
         \x20 GAUDI_LIVE_TAG        First part of the record's file name, <tag>.<pid>.json (default:\n\
         \x20                       the host name)\n\
         \x20 GAUDI_CARD_OWNER      Owner name written in the record (default: server/<engine>). The\n\
         \x20                       engine opens the card only while there is no card-lock holder\n\
         \x20                       record, or the record names this owner and is not STUCK; it\n\
         \x20                       notes its phase only in such a record of its own (never creates\n\
         \x20                       one); without this variable no record is the engine's own\n\
         \x20 GAUDIUM_CARD_CONTROL  The control node of this process's card (/dev/accel/accel_controlD<N>),\n\
         \x20                       asked for its memory and, with --card-queue, whether a compute\n\
         \x20                       context exists. Default: the machine's only card. With several\n\
         \x20                       cards a load is refused until one is named here, or when the\n\
         \x20                       driver opens another one. scan:<file> with --card-queue: look for\n\
         \x20                       processes holding <file> (tests)\n\
         \x20 GAUDI_CARD_BEAT, GAUDI_CARD_YIELDS  Set by the server for the queue tool it runs\n\
         \x20                       (--card-queue): the renewals are heartbeats, and the holder\n\
         \x20                       gives the card back by itself when a job waits\n\
         \x20 GAUDIUM_MOCK_DEVICE   With --mock-engine: <file>[,<seconds>]: hold <file> open as a fake\n\
         \x20                       device while the mock engine is loaded, and take that many\n\
         \x20                       seconds to load (card-sharing tests)\n\
         \x20 GAUDI_CARDLOCK_DIR    Card-lock directory whose holder record the engine reads before\n\
         \x20                       it opens the card and notes its phase in (never creates or\n\
         \x20                       removes; default: the parent of a records directory named `live`,\n\
         \x20                       even when the records are off or that directory does not exist)\n\
         \x20 GAUDI_CARD_NO_HBM_REPORT  1 = do not publish the device memory in use to\n\
         \x20                       /dev/shm/mem_usage_accel<N>\n\
         \x20 GAUDI_CARD_ACCEL_INDEX  The <N> of that file (default: the number of the card in use).\n\
         \x20                       It names the card as well where GAUDIUM_CARD_CONTROL does not\n\
         \n\
         Engine environment variables:\n\
         \x20 GAUDIUM_SPEC_DEFER    1: collect each dense Qwen speculative step before submitting the next\n\
         \x20 GAUDIUM_REQUEST_RESET Device state zeroed before each request: auto (default), dirty\n\
         \x20                       or full (see --request-reset under Generate options)\n\
         \x20 GAUDIUM_UPLOAD_DIRECT 0 = never read weight files with direct I/O at load (default:\n\
         \x20                       weight bytes that are not in the page cache are read directly)\n\
         \x20 GAUDIUM_LOAD_THREADS  The same as --load-threads\n\
         \x20 GAUDIUM_RATTLE        Only in a build with the feature rattle (tools/rattle/cargo): the\n\
         \x20                       language of the parts that exist in two. rattle (default), rust,\n\
         \x20                       or both = run each call in both, compare the answers, use Rust's\n\
         \x20 GAUDIUM_ACQUIRE_RETRIES  Attempts to acquire the card at start, 2 s apart (default: 10)\n\
         \x20 GAUDIUM_PIN_STALL_S   Seconds per started GiB a pin of host memory for the device may\n\
         \x20                       take before the log says [pin] STALL with the host's memory\n\
         \x20                       figures, again at every further deadline (default: 60). Report\n\
         \x20                       only: the engine goes on waiting. A pinned region of 1 GiB or\n\
         \x20                       more, or with a slow piece, gets one [pin] line with its times\n\
         \x20 GAUDIUM_CIRCUIT_BREAKER_TEST_NAN  Test hook: <n> plants a NaN in decode step n of\n\
         \x20                       every request (0 = the first) where --circuit-breaker reads it\n\
         \x20                       (the host-read logits row; with --circuit-breaker-nic the row\n\
         \x20                       the NIC core scans, which nothing reads after its step)\n\
         \x20 GAUDIUM_PREFILL_LOGITS_DUMP  A grading tool (Gemma 4): <dir> writes every request's\n\
         \x20                       logits row for the token after the prompt (BF16, one value per\n\
         \x20                       vocabulary entry) to <dir>/logits-<n>.bf16, n counting the\n\
         \x20                       process's requests from 0 (tools/steer/dimmer.py card reads\n\
         \x20                       them for the divergence a steering dose causes)\n\
         \x20 GAUDIUM_RADAR_DUMP    1 = --generate prints every readout of the NIC-core features of a\n\
         \x20                       request (default: a summary)\n\
         \x20 GAUDIUM_CARD_LAUNCH   The command that starts a program with one card in its sight, for\n\
         \x20                       --cards: {{pci}} and {{module}} in it stand for the card's address\n\
         \x20                       and module number, and the program follows it (no default)\n\
         \x20 GAUDIUM_CHILD_PROGRAM  For a program that links Gaudium as a library: the absolute path\n\
         \x20                       of the gaudium program of the same build, which runs that\n\
         \x20                       program's workers, FP8 calibration and video decoder in processes\n\
         \x20                       of their own. A load that needs one and has no such program is\n\
         \x20                       refused before anything starts. gaudium itself runs them and\n\
         \x20                       reads no such variable (no default)\n\
         \x20 GAUDIUM_CHILD_CONTRACT_PROBE  Not a setting: Gaudium sets it for the one process it\n\
         \x20                       asks with --child-contract, so a program that is not gaudium and\n\
         \x20                       loads a model there is refused instead of asking itself again\n\
         \x20 GAUDIUM_CARD_BOARD    A file in host memory, new for every start, over which 2 to 8\n\
         \x20                       processes on a card each read the prompt of --generate\n\
         \x20                       --q4-direct together, block by block in turn. All get the same\n\
         \x20                       request, and GAUDI_CARD_STAGE_RANK (0 writes the reply) and\n\
         \x20                       GAUDI_CARD_WORLD_SIZE. Without pictures, kept prompts,\n\
         \x20                       readouts and steering (default: one card)\n\
         \x20 GAUDIUM_STEER_ROWS_DUMP  A calibration tool (Gemma 4 with --steer): <dir> writes the\n\
         \x20                       steered layer's rows of the last 16 tokens of every prompt\n\
         \x20                       whose reading is taken (BF16, before the projection) to\n\
         \x20                       <dir>/rows-<n>.bf16, n counting from 0 (tools/steer/dimmer.py\n\
         \x20                       reading makes a prompt reading from them)\n\
         \x20 GAUDIUM_STEER_VERIFY  1 = Direct steering diagnostic: read back the unsteered and\n\
         \x20                       steered residual rows at the steering layer after each decode\n\
         \x20                       step and verify every BF16 element against host arithmetic\n\
         \x20 GAUDIUM_DIRECT_STOCK_CONFIG  Absolute stock-sram.json path for stock Qwen3.8\n\
         \x20                       and Muse Glimmer server workers alongside Qwen4.\n\
         \x20                       Overrides the inherited SCAL patch and clears the private\n\
         \x20                       image path in those children only.\n\
         \x20 GAUDIUM_DIRECT_ROUTED_PROFILE  Absolute directory with the config.json and\n\
         \x20                       images/ of the G2R1 Reports MME image, alone or beside\n\
         \x20                       the NIC image (a --q4-direct-nic profile), for the server\n\
         \x20                       workers of Direct models that route experts. Unset:\n\
         \x20                       they inherit SCAL_CFG_OVERRIDE_PATH and\n\
         \x20                       HABANA_SCAL_BIN_PATH. Needed beside --mme-buckets-v2.\n\
         \x20                       An --ik2-direct model or Qwen3.6-35B-A3B on several\n\
         \x20                       lanes has 224 MiB for commands instead of 128: the\n\
         \x20                       server makes it a private\n\
         \x20                       copy of a profile with the NIC image. One without that\n\
         \x20                       image needs a config-wide.json.\n\
         \x20 GAUDIUM_LANE_STORES   0 = several lanes of a Direct engine\n\
         \x20                       keep their prompts in the lanes alone, not on the\n\
         \x20                       card beside them (--prefix-park-gb), in host memory\n\
         \x20                       (--cache-ram) or on disk (--prompt-store). Default: they do.\n\
         \x20 GAUDIUM_SHARED_TABLES  Where a worker of --cards finds the lookup tables its server\n\
         \x20                       keeps in host memory once for all cards, with commas between\n\
         \x20                       them. The server sets it for each worker it starts.\n\
         \x20 GAUDIUM_DIRECT_CACHE_RAM  Bytes of host memory a Direct worker may keep\n\
         \x20                       prompts in. The server sets it for each worker it starts:\n\
         \x20                       what its other models have left of --cache-ram.\n\
         \x20 GAUDIUM_MG_KERNELS    Directory of the Muse Glimmer Direct-SCAL TPC kernels\n\
         \x20                       (mg_*_gaudi2.o). Without it they come from --kernels\n\
         \x20                       where it holds them, else from mg-kernels beside the\n\
         \x20                       binary or build/mg-kernels.\n\
         \x20 GAUDIUM_MG_DRAFT_DEBUG Set (any value) = log per-cycle Muse Glimmer DFlash2\n\
         \x20                       draft/target token comparisons to stderr.\n\
         \x20 GAUDIUM_MG_PF_PROF   Tile starts, e.g. 7680,32256 = after a Muse Glimmer load, print the\n\
         \x20                       host and device time split of single and paired prefill tiles there,\n\
         \x20                       and of a one-row step and a drafted block.\n\
         \x20 GAUDIUM_MG_PF_PAIR   0 = disable two-tile staggered MME/TPC paired prefill on Muse Glimmer\n\
         \x20                       Direct and run single 512-row prompt tiles.\n\
         \x20 GAUDIUM_MG_LANE_PAGES  1 or 0 = batched Muse Glimmer Direct lanes of 8192 tokens\n\
         \x20                       or fewer use, or do not use, the paged layout, which reads\n\
         \x20                       prompts in 512-row tiles between the other lanes' steps\n\
         \x20                       (default: up to 16 lanes use it; more keep the single-shot\n\
         \x20                       layout, which reads a prompt one row per step).\n\
         \x20 GAUDIUM_DIRECT_SKIP  mme or tpc = timing run: build the prompt programs of Muse\n\
         \x20                       Glimmer and every program of Qwen3.8 Direct without the\n\
         \x20                       matrix-engine operations or without the kernel launches. The\n\
         \x20                       output is meaningless; a Muse Glimmer load uploads no weights\n\
         \x20                       and ends after GAUDIUM_MG_PF_PROF.\n\
         \x20 GAUDIUM_DIRECT_OP_PROF  1 = at the load of a Muse Glimmer Direct model print what\n\
         \x20                       each operation of its prompt, step and drafter programs costs\n\
         \x20                       run alone, a launch and the first one, beside the time the\n\
         \x20                       program order counts for it and the operations it waits for,\n\
         \x20                       and what some of them cost together.\n\
         \x20 GAUDIUM_DIRECT_PROMPT_ROWS  <rows>[@<position>] = test run: at most this many prompt\n\
         \x20                       rows in one program of Muse Glimmer Direct from the position\n\
         \x20                       on (1, 16, 512, 1024). The reply must not depend on it.\n\
         \x20 GAUDIUM_DIRECT_STEP_ORDER  listed or critical = the launch order of the operations of\n\
         \x20                       Inkling 2 Direct decode steps. listed keeps the order the step was\n\
         \x20                       lowered in. critical: between two routed expert products, which keep\n\
         \x20                       their places, the ready operation with the longest way to the end of\n\
         \x20                       the step goes first, and matrix products and kernels take turns.\n\
         \x20                       Default: critical on one card without a display, steering or a dump,\n\
         \x20                       up to these loaded contexts per lane: BF16 weights and K/V with 1 lane\n\
         \x20                       528,384 positions, with 2 lanes 135,168 and with 4 lanes 69,632; FP8\n\
         \x20                       experts (BF16 otherwise) with 1 lane 262,144. All other loads: listed.\n\
         \x20                       Only the launch order changes (token-identical). It holds\n\
         \x20                       for one-row steps, drafter blocks, the rows that check drafts and the\n\
         \x20                       steps several lanes share, not for prompt programs.\n\
         \x20 GAUDIUM_DIRECT_STEP_PROF  first,count = print the device and host time of Muse\n\
         \x20                       Glimmer Direct decode submissions first..first+count (one-row\n\
         \x20                       steps, block passes and drafter programs, counted together)\n\
         \x20                       and the host time of a draft cycle's parts between them. On\n\
         \x20                       a one-lane --q3-direct model: the matrix-engine, kernel, joint\n\
         \x20                       and idle time of those steps by kind of program (a prompt tile\n\
         \x20                       that runs alone, its readout or a decode step; pairs of tiles\n\
         \x20                       are not counted). On a --q4-direct-model: the same of the\n\
         \x20                       steps that write, with the time of each kind of operation.\n\
         \x20                       On exact NemoChonk, count cached decode and MTP submissions\n\
         \x20                       together. Report MME and TPC queue coverage and time outside\n\
         \x20                       both queues. Marked calls include trace costs. Set\n\
         \x20                       GAUDIUM_NEMO_PROFILE=1 for stage and draft times, host gaps\n\
         \x20                       between calls on a rank and mean accepted drafts in --generate.\n\
         \x20                       Several windows: first,count;first,count.\n\
         \x20                       Set at all (0,0), an --ik2-direct model also prints each\n\
         \x20                       program it prepares and, at its end, its steps by shape\n\
         \x20                       with their mean time.\n\
         \x20 GAUDIUM_DIRECT_ENGINE_TRACE  <file> = of the steps GAUDIUM_DIRECT_STEP_PROF marks\n\
         \x20                       on a Direct model, every other one runs unchanged while the\n\
         \x20                       card notes when each vector core starts and stops, and the\n\
         \x20                       others give the times of their queues. Every process writes\n\
         \x20                       <file>.<process id>, a line of JSON a program. Marked steps\n\
         \x20                       take longer, their tokens are the same, and the load does not\n\
         \x20                       count its memory traffic. The matrix engines give no signals:\n\
         \x20                       their work shows as time between kernels.\n\
         \x20 GAUDIUM_PAGES_BENCH  Parts mme,tpc,unit,shapes,rows,dense,trace,overlap,numbers = before a Muse Glimmer Direct\n\
         \x20                       load, time the building blocks of paged prompt attention on\n\
         \x20                       scratch memory, print them and stop without loading a model.\n\
         \x20                       numbers = compare each stage with the CPU instead.\n\
         \x20 GAUDIUM_PAGES_BENCH_DENSE  KxN pairs, e.g. 6656x4096,6656x19968 = the projections\n\
         \x20                       of the dense part (default: those of a 6,656-wide model).\n\
         \x20 GAUDIUM_MG_TIMING    Set (any value) to log timing for the first four Muse Glimmer\n\
         \x20                       DFlash2 cycles.\n\
         \x20 GAUDIUM_MG_FP8_TRACE Set (any value) to log each layer's FP8 weight exponents and\n\
         \x20                       scale table while a Muse Glimmer --precision fp8 load uploads.\n\
         \x20 GAUDIUM_SYNAPSE_LIB   The SynapseAI library to load, tried before\n\
         \x20                       /usr/lib/habanalabs/libSynapse.so and the loader's search path\n\
         \x20 GAUDIUM_<KERNEL>_ELF  One TPC kernel's ELF file, read by the graph-compiler glue. When\n\
         \x20                       unset, the engine sets it to that kernel's file in the kernels\n\
         \x20                       directory\n\
         \x20 GAUDIUM_W4_GLUE_DEBUG Set (any value) = the graph-compiler glue of the MoE W4 kernels\n\
         \x20                       prints the tensor shapes of a node it refuses\n\
         Read when the engine is built, not when it runs:\n\
         \x20 GAUDIUM_BUILD_COMMIT  The commit `gaudium --version` and the web page show after the\n\
         \x20                       version (release builds set it; unset = the version alone)\n\
         SDK environment variables the engine reads and completes:\n\
         \x20 GC_KERNEL_PATH        The engine puts its glue libraries first, keeps the entries\n\
         \x20                       already there and adds the SDK's TPC kernel library\n\
         \x20 HABANA_SCAL_BIN_PATH / HABANA_PLUGINS_LIB_PATH\n\
         \x20                       Left as set; when unset, set to the SDK's usual directories if\n\
         \x20                       those exist\n\
         \x20 HABANA_SCAL_DEBUG_BIN_PATH\n\
         \x20                       Must be unset for --mme-firmware and Direct-SCAL image checks\n\
         \x20 HABANA_PROFILE        The SDK profiler's settings. --profile-steps sets its own when\n\
         \x20                       this is unset\n\
         SDK environment variables the engine sets only with --no-comm-layer (left as they are\n\
         without it):\n\
         \x20 ENABLE_EXPERIMENTAL_FLAGS  Set to true (the runtime takes INIT_HCCL_ON_ACQUIRE only with it)\n\
         \x20 INIT_HCCL_ON_ACQUIRE  Set to false: the runtime skips its communication layer at the\n\
         \x20                       device acquire\n\
         SDK environment variable the engine sets only with --check-placement:\n\
         \x20 DUMP_POST_GRAPHS      Set to the flag's directory: the graph compiler writes its\n\
         \x20                       record of each compiled graph there\n\
         Measurement switches of the graph compiler (not for serving; each is part of the recipe\n\
         fingerprints it touches):\n\
         \x20 GAUDIUM_GC_SET        `NAME=value[,NAME=value..]`: graph-compiler settings applied to\n\
         \x20                       the graphs this process compiles (set for the compile, then\n\
         \x20                       restored); GAUDIUM_GC_ONLY limits them to recipes whose name\n\
         \x20                       starts with one of its `|`-separated prefixes; GAUDIUM_GC_TRACE\n\
         \x20                       prints each setting's previous value\n\
         \x20 GAUDIUM_HALFPROBE_GC  Sets of such settings (sets separated by `;`) that --prefill\n\
         \x20                       halfprobe=N times on the tile layers, each against the default\n\
         \x20 GAUDIUM_HALFPROBE_SEQS_LIN / GAUDIUM_HALFPROBE_SEQS_ATTN\n\
         \x20                       `name=order[;name=order..]`: node orders of the two-body\n\
         \x20                       (DeltaNet / attention first half + second half) recipes for\n\
         \x20                       halfprobe to time. An order is `B:node` runs (body F or G up to\n\
         \x20                       and including the node, `*` = the rest) and `B=node` single\n\
         \x20                       nodes, `,`-separated; a leading `~` orders only the named nodes\n\
         \x20 GAUDIUM_HALFPROBE_NCH KV chunks the probe's attention recipes read (default 1; the\n\
         \x20                       prompt must have filled them)\n\
         \x20 GAUDIUM_HALFPROBE_CHUNK  1 = halfprobe also times the DeltaNet chunk GEMMs alone with\n\
         \x20                       f32 and with BF16 operands\n\
         Qwen prefill environment variables:\n\
         \x20 GAUDIUM_PREFILL       Prefill levers `k=v,..` when --prefill is not given (see --prefill\n\
         \x20                       under Generate options). Changes the compiled tile recipes; with\n\
         \x20                       BF16 weights streams may differ between settings at exact BF16\n\
         \x20                       logit ties, s16 > 0 is not token-identical to s16=0.\n\
         \x20 GAUDIUM_VERIFY_S16    Opt-in half-width (BF16 scores, 128-lane EXP16) decode/verify\n\
         \x20                       attention core (1 = enable on BF16 KV layers; default off).\n\
         \x20 GAUDIUM_DIRECT_ROW_SPLIT  0 = issue every row-wise step of a 512-row Qwen3.8 Direct\n\
         \x20                       FP8 prompt tile whole. Default on: projections, recurrence\n\
         \x20                       output norm and gate, SwiGLU and residual norms run as two\n\
         \x20                       256-row halves so TPC and MME work overlap (token-identical).\n\
         \x20 GAUDIUM_DIRECT_EARLY_TILES  0 = run the first 4,096 rows of a Qwen3.8 Direct FP8\n\
         \x20                       prompt as 256-row pairs (256-row tiles where images are). Default:\n\
         \x20                       aligned 512-row tiles from row 0, whose paged attention runs only\n\
         \x20                       the KV pages they reach. Rounding differs between the two, so\n\
         \x20                       long FP8 replies can be worded differently (not token-identical).\n\
         \x20                       In tests both were equally close to BF16. 0 adds up to 0.2 s per\n\
         \x20                       prompt and is only needed to reproduce older FP8 replies.\n\
         \x20 GAUDIUM_DIRECT_LIST_ORDER  0 = issue the calls of each 512-row Qwen3.8 Direct FP8\n\
         \x20                       DeltaNet layer in their fixed order. Default on: the order a list\n\
         \x20                       schedule of estimated durations expects to finish first\n\
         \x20                       (token-identical).\n\
         \x20 GAUDIUM_DIRECT_PAIR512  0 = run one 512-row Qwen3.8 Direct FP8 prompt tile at a time.\n\
         \x20                       Default on: two tiles run one layer apart, each pair of layers as\n\
         \x20                       one program (token-identical).\n\
         \x20 GAUDIUM_DIRECT_PAIR512_ORDER  list = list schedule both paired layers' calls together.\n\
         \x20                       Default: each layer keeps its own order and the two engine queues\n\
         \x20                       are merged (token-identical either way).\n\
         \x20 GAUDIUM_DIRECT_PAIR512_SCORE  0 = merge the two tiles' engine queues by the earliest\n\
         \x20                       finish without dispatch barriers. Default on: more merges are\n\
         \x20                       scored with the barrier after every 64 matrix descriptors (only\n\
         \x20                       the issue order changes; token-identical).\n\
         \x20 GAUDIUM_DIRECT_DRAFT_SKIP  0 = compute the drafter context of every paired\n\
         \x20                       512-row prompt tile. Default on: a tile whose drafter ring rows\n\
         \x20                       a later tile of the same prompt overwrites skips that pass\n\
         \x20                       (token-identical).\n\
         \x20 GAUDIUM_DIRECT_SOB_AUDIT  N = after each Direct program read only the sync\n\
         \x20                       counters it signals, and all eight every N programs and\n\
         \x20                       before any result is read back. Default 64; 0 = read all\n\
         \x20                       eight after every program (token-identical).\n\
         \x20 GAUDIUM_DIRECT_MME_REPORTS  0 = the host reads the matrix engines' counters after\n\
         \x20                       each Direct program of Qwen3.6 and Inkling 2 itself.\n\
         \x20                       Otherwise their firmware sends them (token-identical).\n\
         \x20 GAUDIUM_DIRECT_PROMPT_LOOKUP  0 = disable lossless host suffix prompt lookup\n\
         \x20                       in Direct speculative decoding. Default 5 (minimum suffix\n\
         \x20                       match length; 4..=32 = custom minimum; token-identical).\n\
         \x20 GAUDIUM_DIRECT_FP8_VALUES  0 = Muse Glimmer with FP8 weights keeps BF16 attention\n\
         \x20                       probabilities and V caches. Default on: both are FP8 for prompt\n\
         \x20                       tiles, single tokens, drafted blocks and long-context lanes.\n\
         \x20                       --kv-cache bf16 or bf16-fp8 wins over it.\n\
         \x20 GAUDIUM_DIRECT_CSTAT  0 = store one maximum and one sum vector per row in the\n\
         \x20                       softmax statistics of 512-row prompt attention. Default on:\n\
         \x20                       three vectors per 64-row block, which the folds read instead\n\
         \x20                       (bit-identical unless a score is NaN).\n\
         \x20 GAUDIUM_DIRECT_DEVICE_CURSORS  0 = upload the page cursors of paired 512-row\n\
         \x20                       prompt tiles from the host before each tile's attention\n\
         \x20                       pages. Default on (with TALL_GLUE): each tile's query work\n\
         \x20                       writes them on the card (token-identical).\n\
         \x20 GAUDIUM_DIRECT_DIAGONAL  0 = run the whole last page of every paired 512-row\n\
         \x20                       prompt tile. Default on (with TALL_GLUE and CSTAT): a tile\n\
         \x20                       that starts fewer than 2048 keys into its last page copies\n\
         \x20                       that page's visible keys and values aside and attends to\n\
         \x20                       those only (token-identical).\n\
         \x20 GAUDIUM_DIRECT_TALL_GLUE  0 = run the query copy, fold and output copy of each\n\
         \x20                       attention layer of paired 512-row prompt tiles as programs\n\
         \x20                       of their own. Default on: the sections around the layer's\n\
         \x20                       pages carry them (token-identical).\n\
         \x20 GAUDIUM_DIRECT_BF16_TAILS  0 = keep four pages in the last attention group of\n\
         \x20                       Qwen3 Direct 512-row prompt tiles over BF16 keys and values.\n\
         \x20                       By default spare command pages let the tile skip unseen pages.\n\
         \x20 GAUDIUM_DIRECT_QK_AHEAD  0 = start every 4-page attention program of a 512-row\n\
         \x20                       prompt tile with its own first score product. Default on:\n\
         \x20                       the previous program of the tile computes it while its last\n\
         \x20                       softmax runs (token-identical).\n\
         \x20 GAUDIUM_Q4_DIRECT_PREFILL_COMMIT  1 (default) or 0, for Qwen4 Direct only. 1 =\n\
         \x20                       one program per prompt width instead of two, and long\n\
         \x20                       prompts read in tiles of 512 rows (256 or 128 where 512\n\
         \x20                       do not fit). 0 is for comparisons: the same replies, but\n\
         \x20                       the first 32,768 positions are read in steps of 8 rows,\n\
         \x20                       which is slower. Setting 1 without --q4-direct is an\n\
         \x20                       error.\n\
         \x20                       On a routed server it applies to every Qwen4 Direct alias\n\
         \x20                       and no other, with or without a drafter, at any context.\n\
         \x20                       The lanes of --parallel always read prompts this way.\n\
         \x20 GAUDIUM_Q4_DIRECT_PROMPT_BLOCK  Rows of a prompt that one-lane Qwen4 Direct reads\n\
         \x20                       in one pass: several 512-row tiles whose routed experts\n\
         \x20                       see the rows of all of them at once. 1024 or 2048\n\
         \x20                       (default), 0 = single tiles. Same tokens either way. It\n\
         \x20                       is off with GAUDIUM_Q4_DIRECT_PREFILL_COMMIT=0. A load without\n\
         \x20                       room for it reads single tiles and says so.\n\
         \x20 GAUDIUM_Q4_DIRECT_BLOCK_READOUT  Finish a one-lane FP8-all text block\n\
         \x20                       of four 512-row tiles with BF16 KV and converted\n\
         \x20                       weights using one final row (default 1, 0 disables).\n\
         \x20                       Keep narrow tiles for cache stops, images and steering.\n\
         \n\
         Gemma 4 environment variables:\n\
         \x20 GAUDIUM_G4_NORM       Layer RMS-norm node: row | tile | vendor (default: row; FP8 and\n\
         \x20                       --parallel > 1 require row). Changes compiled graphs; streams may\n\
         \x20                       differ between settings at exact BF16 logit ties.\n\
         \n\
         Inkling 2 environment variables (debugging; none changes a served stream unless noted):\n\
         \x20 GAUDIUM_IK_AMAX_BF16  1: decode the 4-bit expert matrices with their per-expert scale terms\n\
         \x20                       rounded to BF16 first, as the publisher's reference loader ends up\n\
         \x20                       doing (for comparisons with it; changes the weights slightly)\n\
         \x20 GAUDIUM_IK_APPS       Load and run only the first N layer applications (kernel checks)\n\
         \x20 GAUDIUM_IK_STEP_PREFILL  1: prefill the prompt one row at a time with the decode step\n\
         \x20 GAUDIUM_IK_DUMP       Directory: after the prompt, every tensor of the one-row decode step and\n\
         \x20                       the head of every K / V state is written there as <name>.bin\n\
         \x20 GAUDIUM_IK_VERIFY_CHECK  N (2..64): after a greedy request its tokens are run again in passes\n\
         \x20                       of N rows and every row's logits are compared with the one-row step's\n\
         \x20 GAUDIUM_IKV_DUMP      Directory: the vision tower writes, per image k of the first image\n\
         \x20                       request, img<k>_emb / _pre / _l00 / _l11 / _l22 (sequence rows x 1024)\n\
         \x20                       and img<k>_feat (tokens x 2304) as raw BF16 (it syncs after each one)\n\
         \x20 GAUDIUM_IK_MTP_DUMP   Directory: after the first block of the drafter (--spec mtp), every\n\
         \x20                       drafter activation and the head of its context state as <name>.bin\n\
         \n\
         Generate options:\n\
         \x20 --model <dir>         Model directory (or GAUDIUM_MODEL); or a GGUF file (Inkling 2,\n\
         \x20                       Qwen3.5 / 3.8: the MTP head from the file, else from an\n\
         \x20                       mtp*.gguf file beside it of the same model)\n\
         \x20 --kernels <dir>       Built TPC-C kernels & glue dir (or GAUDIUM_KERNELS)\n\
         \x20 --prompt <text>       Input prompt text\n\
         \x20 --prompt-ids <csv>    Raw comma-separated prompt token IDs (skips tokenizer)\n\
         \x20 --prompt-file <path>  Read the prompt text from a file (long-context prompts)\n\
         \x20 --prompt-ids-file <p> Read comma/whitespace-separated prompt token IDs from a file\n\
         \x20                       (repeatable: each file is one request on the same loaded engine)\n\
         \x20 --also-prompt-ids-file <p>  Same as a further --prompt-ids-file\n\
         \x20 --also-prompt-file <p>  One more text request on the same loaded engine (repeatable;\n\
         \x20                       formatted like --prompt, after the token-ID requests)\n\
         \x20 --chat                Wrap --prompt in the model's chat template (Qwen3 ChatML / Gemma 4 turns;\n\
         \x20                       other families: the model's own template, reasoning off with --no-think)\n\
         \x20 --no-think            Disable thinking block (with --chat)\n\
         \x20 --system <text>       System prompt (with --chat)\n\
         \x20 --q3-direct <H6>      Direct-SCAL for Qwen3.8-27B, Qwen3.6-35B-A3B and Qwen3-8B on\n\
         \x20                       Linux x86-64.\n\
         \x20                       Qwen3-8B runs in BF16 or, with --precision fp8 and a\n\
         \x20                       table from --fp8-calibrate, with FP8 weights. Those\n\
         \x20                       of Qwen3-8B and Qwen3.8-27B go with BF16 keys and FP8 values;\n\
         \x20                       --kv-cache bf16 or fp8 asks for another K/V.\n\
         \x20                       --parallel lanes run either format, up to 8 of them\n\
         \x20                       with a drafter, and take the context one lane takes. With lanes, either\n\
         \x20                       model reads a prompt in the tiles of one lane, with a decode\n\
         \x20                       step of the other lanes after each, on caches of their own\n\
         \x20                       beside the lanes'. A lane keeps the rows of its last prompt\n\
         \x20                       (--prefix-cache 0: not): a follow-up goes to the lane of its\n\
         \x20                       conversation, or takes the rows from there if that lane is\n\
         \x20                       busy, and reads only what is new. Qwen3.8-27B keeps up to\n\
         \x20                       three positions a lane for that, 0.15 GiB each, as many as\n\
         \x20                       fit. A context that does not fit is refused with\n\
         \x20                       the largest one that does. With --serve or --embed it\n\
         \x20                       also embeds texts, on one lane with BF16 or FP8 weights: an\n\
         \x20                       embedding checkpoint of this size, or --embeddings. Texts\n\
         \x20                       are packed into tiles of up to 512 tokens and a longer text\n\
         \x20                       is read alone, at every --embed-batch; NIC taps do not apply.\n\
         \x20                       Images and videos are embedded too where the checkpoint has\n\
         \x20                       a vision tower (--no-vision: text only).\n\
         \x20                       Qwen3.6-35B-A3B answers text and images on 1 to 8 lanes\n\
         \x20                       (--parallel), without a drafter or with its DFlash2\n\
         \x20                       drafter in BF16 (--spec dflash2 --draft-model DIR, seven\n\
         \x20                       drafts a step). On several lanes a lone user waits\n\
         \x20                       up to 12 % longer for a token. It runs in BF16 or,\n\
         \x20                       with --precision fp8 and such a table, with FP8 weights over\n\
         \x20                       BF16 KV: any context that is a multiple of 4096 up to 262144.\n\
         \x20                       For Qwen3.8-27B:\n\
         \x20                       Use BF16 or FP8 weights with a BF16 head. A single lane\n\
         \x20                       supports any context that is a multiple of 4096 up to\n\
         \x20                       262144; above 4096 it runs the 262144-position programs,\n\
         \x20                       with K/V caches sized to the context in 16384-row groups.\n\
         \x20                       Images are encoded on\n\
         \x20                       the card, or on the host with --vision-host. Lanes take\n\
         \x20                       them too, each encoded between the other lanes' steps.\n\
         \x20                       Supply a matching DSpine --draft-model, or a DFlash2 one\n\
         \x20                       with --spec dflash2, or omit it to run the target alone\n\
         \x20                       (K=0), or with\n\
         \x20                       --dfusion-file to learn a seed (K=7 or 15).\n\
         \x20                       In --serve, a positive --prefix-cache keeps one complete\n\
         \x20                       text prompt in HBM. Use --prefix-cache 0 to disable reuse.\n\
         \x20 --q3-direct-model <id> With --serve, select a Direct Qwen3, 3.6 or 3.8 alias by\n\
         \x20                       ID. Repeat for BF16 and FP8. Use --draft-model id=path\n\
         \x20                       for DSpine or DFlash2, known by its config.json\n\
         \x20                       (none: K=0; up to 8 lanes draft together, 7 tokens each\n\
         \x20                       a step), and --model-vision id=<N>, host or off. A staged\n\
         \x20                       --direct-nic profile is needed for NIC taps only.\n\
         \x20 --direct-nic-profile stage <nic> <dir>  Stage a guarded NIC with stock compute.\n\
         \x20 --direct-nic-profile preflight <dir>    Verify a staged profile offline.\n\
         \x20                       (--q3-nic-profile is the older spelling.)\n\
         \x20                       --q3-direct-worker is an internal socket entry point.\n\
         \x20 --direct-nic <dir>    Staged Direct NIC profile for radar, mind reader or\n\
         \x20                       observatory on every Direct backend that runs the stock\n\
         \x20                       compute firmware (--q3-direct, --mg-direct, --g4-direct).\n\
         \x20                       Several lanes have all three with --q3-direct-model,\n\
         \x20                       --mg-direct-model and --g4-direct-model.\n\
         \x20                       Qwen3.6-35B-A3B and Inkling 2 (--ik2-direct), one lane\n\
         \x20                       each, take the image from\n\
         \x20                       GAUDIUM_DIRECT_ROUTED_PROFILE instead.\n\
         \x20                       With no taps,\n\
         \x20                       just verify the profile. Without a profile, use stock NICs.\n\
         \x20                       Qwen4 Direct has its own profile (--q4-direct-nic): it\n\
         \x20                       carries another MME image.\n\
         \x20 --q3-direct-nic <dir> The older spelling of --direct-nic, for --q3-direct only.\n\
         \x20 --q4-direct <H6>      Direct-SCAL for Qwen4-35B-A3B on Linux x86-64.\n\
         \x20                       One lane takes any multiple of 4096 tokens through\n\
         \x20                       1048576, subject to HBM, with DFlash2, a DFusion seed or\n\
         \x20                       no drafter (K=0). One lane and several take text, images\n\
         \x20                       and videos (encoded on the card, or on the host with\n\
         \x20                       --model-vision id=host).\n\
         \x20                       With --dfusion-file, omit --draft-model to learn a seed.\n\
         \x20                       It runs with --q4-direct-g2r1 reports and\n\
         \x20                       --q4-direct-plan token, which are the defaults.\n\
         \x20                       Use --spec dflash2 --draft-model DIR to run the external\n\
         \x20                       drafter. It adapts K=1, 3 or 7. Pin one with --draft-k\n\
         \x20                       under --generate. Check token IDs with --compare-k0.\n\
         \x20                       Greedy uses the card argmax. Positive temperatures use\n\
         \x20                       the host sampler with --seed, --top-k, --top-p and --min-p.\n\
         \x20                       Requires a card grant, verified H6 and staged MME images.\n\
         \x20                       Another plan or reader, --q4-save-readout,\n\
         \x20                       --q4-save-prefill, --q4-resume-prefill, --profile-steps and\n\
         \x20                       --q4-direct-nic under --generate are diagnostics. They run\n\
         \x20                       an engine that reads one row a step: text at context 4096,\n\
         \x20                       no drafter.\n\
         \x20                       --generate without a drafter keeps no prompt positions\n\
         \x20                       unless --prefix-cache 1..16 is given (881 MiB each).\n\
         \x20                       Use cache_prompt=false for a fresh prefill. Run archive\n\
         \x20                       and readout capture jobs separately from prefix reuse.\n\
         \x20                       For --generate, --profile-steps records rows. Its TSV gives\n\
         \x20                       QMAN program boundaries. Supply a new path for each trace.\n\
         \x20 --q4-direct-g2r1 <parallel|reports>  With --q4-direct, require a pinned G2R1 MME\n\
         \x20                       image on both cores. Use parallel MMIO (needs two CPUs) or\n\
         \x20                       guarded reports. The default is reports with the token\n\
         \x20                       plan. With another plan or a diagnostic option it is the\n\
         \x20                       original Compact image.\n\
         \x20 --q4-direct-model <id> With --serve, select a Direct alias (BF16, or\n\
         \x20                       converted to fp8 or fp8-all). Repeatable. BF16 is the\n\
         \x20                       default. fp8 converts the routed experts only, fp8-all\n\
         \x20                       every matrix of the layers. Neither lost anything on\n\
         \x20                       1,910 published tasks. The model's own FP8 release\n\
         \x20                       runs its routed experts in FP8 by default, and in BF16\n\
         \x20                       with --precision id=bf16.\n\
         \x20                       Use reports and token. Supply a staged --q4-direct-nic\n\
         \x20                       profile for NIC taps. --draft-model id=dir selects\n\
         \x20                       adaptive DFlash2. With --dfusion-file, one lane and no\n\
         \x20                       external drafter the seed uses K=7 by default.\n\
         \x20                       Without either every request runs at K=0.\n\
         \x20                       Logprobs use K=0 on one lane. --parallel runs 2 to 64\n\
         \x20                       lanes of up to the native context. Without a drafter they\n\
         \x20                       share a step of one row each. With one, each has its own\n\
         \x20                       drafts: the lanes share a step of up to four rows each, and\n\
         \x20                       one that writes alone takes its own of up to eight. The\n\
         \x20                       log names the steps loaded. Where drafts give fewer\n\
         \x20                       tokens a second than steps without them, as measured, the\n\
         \x20                       lanes stop drafting and try again now and then. They read\n\
         \x20                       a prompt in the tiles of one lane, with a decode step of the\n\
         \x20                       other lanes after each, and keep up to three prompt\n\
         \x20                       positions a lane (--prefix-cache),\n\
         \x20                       as the lanes of --q3-direct-model do. A context that does not\n\
         \x20                       fit is refused with the largest one that does.\n\
         \x20                       --q4-direct-worker is an internal socket entry point.\n\
         \x20                       --mg-direct-worker is an internal socket entry point.\n\
         \x20                       --video-decoder is the internal entry point of the process that decodes a video.\n\
         \x20 --q4-direct-nic <dir> With --q4-direct, verify the staged scale-up NICs at boot.\n\
         \x20                       Discovery only unless a tap is requested. Requires a staged\n\
         \x20                       --q4-nic-profile directory and its process-local SCAL paths.\n\
         \x20                       For active readouts use --q4-direct-plan token and put\n\
         \x20                       the requested Direct taps before --generate or --serve.\n\
         \x20                       Radar and mind reader add synchronous work. The observatory\n\
         \x20                       reads asynchronously. No --nic-firmware or --no-comm-layer\n\
         \x20                       on a standalone Direct owner.\n\
         \x20 --q4-direct-plan <name>  With --q4-direct, choose the body schedule from windowed\n\
         \x20                       (the default of the diagnostic options), fused, tpc-trains,\n\
         \x20                       independent or token (the default otherwise). The\n\
         \x20                       shared prediction head uses the grouped schedule, except\n\
         \x20                       that token runs both bodies and the head as one program\n\
         \x20                       per predicted token. It needs --q4-direct-g2r1 reports.\n\
         \x20                       With a saved prompt, the first prediction uses only the head.\n\
         \x20                       With reports, windowed and tpc-trains stream within credits.\n\
         \x20                       Rows selected by --profile-steps use the traced submission.\n\
         \x20 --mg-direct <H6>      Direct-SCAL for Muse-Glimmer-1.5-30B on Linux x86-64.\n\
         \x20                       BF16 or FP8 dense weights (--precision fp8) on 1 to 64 lanes,\n\
         \x20                       or lossless compressed BF16 (--precision lbf16, 1 lane only:\n\
         \x20                       ~10.9 GiB less card memory, bit-exact BF16 tokens, 0.73-0.77x\n\
         \x20                       decode and 0.71-0.83x prefill speed of raw BF16, cached under\n\
         \x20                       <model>-gaudium-pc/lbf16).\n\
         \x20                       One lane holds up to 1048576 tokens of text or images, two or\n\
         \x20                       more lanes a multiple of 512 tokens each. Up to\n\
         \x20                       16 lanes, and any lane above 8192 tokens, read keys in 16384-key\n\
         \x20                       chunks, at most 64 chunks over all lanes (4 x 32768 or\n\
         \x20                       2 x 131072), and read prompts in 512-row tiles between the\n\
         \x20                       other lanes' steps. Images are encoded on\n\
         \x20                       the card (up to 8192 patches each), or on the host with\n\
         \x20                       --vision-host or --model-vision id=host. More than 16 lanes of\n\
         \x20                       up to 8192 tokens hold text, unless --model-vision names their\n\
         \x20                       alias: they then read in tiles too. FP8 needs the table that\n\
         \x20                       --fp8-calibrate --mg-direct <H6> writes; embeddings,\n\
         \x20                       lm_head and K/V stay BF16. Kernels come from\n\
         \x20                       GAUDIUM_MG_KERNELS, else --kernels, else mg-kernels beside\n\
         \x20                       the binary.\n\
         \x20                       In --serve, one lane keeps the last prompt in HBM: --prefix-cache\n\
         \x20                       positions (at most 16, about 0.15 GiB each with a drafter,\n\
         \x20                       less without) of its sliding-window K/V are copied. A follow-up\n\
         \x20                       turn resumes at the last kept multiple of 1024 tokens.\n\
         \x20                       Lanes that read prompts in tiles do so too, each with positions\n\
         \x20                       of its own (0.1 GiB each, multiples of 512 tokens), as the\n\
         \x20                       lanes of --q3-direct-model do.\n\
         \x20 --g4-direct <H6>      Direct-SCAL for Gemma 4 text checkpoints on Linux x86-64\n\
         \x20                       (--generate first). BF16 readout, BF16 weights or,\n\
         \x20                       with --precision fp8, FP8 projections and MLP (needs a table\n\
         \x20                       by --fp8-calibrate --g4-direct), BF16 K/V or, with --kv-cache\n\
         \x20                       fp8, FP8 K/V in the global layers (the sliding windows stay\n\
         \x20                       BF16; it needs no table),\n\
         \x20                       greedy or sampled. With --serve, --parallel 2 to 64 runs\n\
         \x20                       requests beside each other, with their images, videos and\n\
         \x20                       audio clips, each with its share of --max-ctx and its own\n\
         \x20                       kept prompts. With a drafter the\n\
         \x20                       lanes draft for as long as that is faster than one step\n\
         \x20                       for all of them. It runs alone or with the size's own -assistant\n\
         \x20                       drafter (--spec assistant --draft-model <dir>, --draft-k; in\n\
         \x20                       --serve --draft-model <id=dir>). --max-ctx is a multiple of 4096 up to\n\
         \x20                       the model's max_position_embeddings; a context the card does\n\
         \x20                       not hold is refused with the plan's byte counts. Block drafters\n\
         \x20                       are refused for now on every size. E2B, E4B and\n\
         \x20                       31B take images through their vision tower (0.6 GiB of HBM on\n\
         \x20                       E2B and E4B, 1.6 GiB on 31B; --no-vision leaves it out), E2B\n\
         \x20                       and E4B audio clips through their audio encoder (0.75 GiB;\n\
         \x20                       --audio-max-tokens 0 leaves it out); 12B, which has no towers,\n\
         \x20                       takes images and audio clips. All of them take videos as images\n\
         \x20                       (32 frames of at most 70 tokens, without the sound). In\n\
         \x20                       --serve, a follow-up turn resumes at the\n\
         \x20                       last kept multiple of 1024 tokens (--prefix-cache positions,\n\
         \x20                       at most 16, as many as fit behind the context; each holds the\n\
         \x20                       sliding-window K/V, 0.63 GiB on 12B, 1.56 GiB on 31B).\n\
         \x20                       With a staged --direct-nic profile it runs the NIC taps\n\
         \x20                       (the radar where a global layer has at most 1,024 key\n\
         \x20                       elements a position: 12B, not 31B).\n\
         \x20                       Kernels come from --kernels.\n\
         \x20                       With --serve, --g4-direct-model <id> selects a Gemma 4\n\
         \x20                       alias it serves (repeatable). --g4-direct-worker is an\n\
         \x20                       internal socket entry point.\n\
         \x20 --g4-direct-check     With --g4-direct: run a sliding and a global layer, and on E2B\n\
         \x20                       and E4B one of each without keys of its own, on the prompt's\n\
         \x20                       embedding (up to 40 rows, then 4 steps) against a host\n\
         \x20                       reference from the checkpoint and print the error of each. On\n\
         \x20                       E2B and E4B compare the logits that prompts of several lengths\n\
         \x20                       end with to those of tiles that leave no layer out. Then\n\
         \x20                       generate --max-new tokens greedily.\n\
         \x20 --mg-dflash2 <dir>    With --mg-direct --generate, use the matching assistant\n\
         \x20                       at K=15. With --dfusion-file, --draft-model is also\n\
         \x20                       accepted. Omit both to learn a seed with DFusion.\n\
         \x20 --mg-direct-model <id> With --serve, select a Direct Muse Glimmer alias.\n\
         \x20                       Repeat for more IDs. Use --draft-model id=dir for its\n\
         \x20                       assistant, on one lane or up to 16.\n\
         \x20 --mg-direct-verify <model> <ref> <kernels> <H6>  Verify Muse Glimmer Direct-SCAL\n\
         \x20                       kernels, layers and full-model logits against CPU references\n\
         \x20                       (opens the leased card; no server).\n\
         \x20 --nc-direct-check <mode> <kernels> <model> <H6>  Verify and time NemoChonk Direct-SCAL\n\
         \x20                       MXFP4/expert/residual kernels on one leased card (mode: kernels).\n\
         \x20                       wide-v2-compare:<flash_dir>:<ref_root> compares packed and\n\
         \x20                       expanded FP8 expert blocks and reloads using <model> for Nano.\n\
         \x20 --q3-direct-batch     Run standalone Qwen3 / Qwen3.8 Direct-SCAL batched generation.\n\
         \x20 --q4-direct-batch     Run standalone Qwen4 Direct-SCAL batched generation.\n\
         \x20                       Both require --model <dir>, --kernels <dir> and --h6 <file>.\n\
         \x20                       Use --lanes <n> for concurrency, --prompts <file> for JSONL\n\
         \x20                       requests and --out <file> for JSONL results. Qwen3 needs at\n\
         \x20                       least 2 lanes (one runs with --q3-direct), and takes\n\
         \x20                       --precision, --fp8-act and --fp8-cache.\n\
         \x20                       It takes --kv-cache bf16, bf16-fp8 or fp8. Qwen4 also\n\
         \x20                       accepts --input and --output as aliases. With --lanes 1, Qwen4\n\
         \x20                       processes up to 64 prompt tokens per step, then one token\n\
         \x20                       per decode step. More lanes run as with --q4-direct-model.\n\
         \x20                       On Qwen4 with --lanes 1, add --q4-prompt-128 to process\n\
         \x20                       128 real prompt rows at a time, or --q4-prompt-256 for\n\
         \x20                       256 real prompt rows at a time (up to 49,152 context).\n\
         \x20                       Requires the pinned direct_rows_place_gaudi2.o kernel and a\n\
         \x20                       larger workspace.\n\
         \x20                       Short tails use the regular panels. Off by default.\n\
         \x20                       Qwen4 weights: --precision bf16 (default), fp8 (the experts)\n\
         \x20                       or fp8-all, with --fp8-act <file> and --fp8-cache <dir>.\n\
         \x20                       For paired Qwen4 greedy DFlash2, add --draft-model <dir>\n\
         \x20                       --draft-k 3 --lanes 2 --max-ctx 4096 --temperature 0.\n\
         \x20                       Supply an even request count. Each pair finishes before\n\
         \x20                       either lane is reused. Sampling, --seed, --q4-prompt-128,\n\
         \x20                       --q4-prompt-256 and DFusion options are refused here.\n\
         \x20 --mg-direct-batch     Run standalone Muse Glimmer Direct-SCAL batched generation\n\
         \x20                       with --model <dir> and --h6 <file>. Supply --prompts-jsonl\n\
         \x20                       <file> or --prompt-ids-file <file>. With a token ID file,\n\
         \x20                       --repeat-prompts <n> sets the request count (default: --lanes).\n\
         \x20                       Use --out-jsonl <file> to save results. For FP8 supply\n\
         \x20                       --precision fp8 and --fp8-act <file> from one-lane calibration.\n\
         \x20                       Its values are then FP8 too; --kv-cache bf16 keeps them in BF16.\n\
         \x20                       --max-ctx is per lane, as for --mg-direct with --parallel.\n\
         \x20 --ik2-direct <H6>     Direct-SCAL for Inkling 2 on Linux x86-64 (--generate first).\n\
         \x20                       One lane, BF16 weights or, with --precision\n\
         \x20                       hybrid-moe-fp8, experts converted to FP8 at load (about\n\
         \x20                       half the memory, no calibration), BF16 K/V and readout,\n\
         \x20                       greedy or sampled. --spec mtp (--draft-k 1 to 7, default 7)\n\
         \x20                       drafts with the checkpoint's own block drafter; the reply is\n\
         \x20                       the same with and without it. --max-ctx is a multiple of\n\
         \x20                       4096 up to the model's limit; a context the card does not\n\
         \x20                       hold is refused with its bytes. A follow-up turn resumes at\n\
         \x20                       the last kept multiple of the prompt tile, 1024 tokens where\n\
         \x20                       it fits (--prefix-cache positions, as many as fit behind the\n\
         \x20                       context). FP8 dense weights are refused so far.\n\
         \x20                       With --direct-nic it has the NIC taps, on one lane and on\n\
         \x20                       several. The MME image is the one that routes\n\
         \x20                       experts (docs/g2cfirm.md, GAUDIUM_DIRECT_ROUTED_PROFILE).\n\
         \x20                       With --serve, --ik2-direct-model <id> selects an Inkling 2\n\
         \x20                       alias it serves (repeatable); with --draft-model\n\
         \x20                       <id>=mtp it drafts with the checkpoint's own drafter, and\n\
         \x20                       with --parallel its lanes share steps where that makes\n\
         \x20                       more tokens a second than steps of their own. The server\n\
         \x20                       takes images on every lane, with and without the drafter,\n\
         \x20                       encoded on the card (--vision-max-patches up to 8188, or\n\
         \x20                       --model-vision <id>=card:<patches>), and no video.\n\
         \x20 --nemochonk-direct <H6> Direct-SCAL for NemoChonk (Mistral 5) on 1..=N cards.\n\
         \x20                       Select cards strictly by PCI address with --cards <pci0,...>\n\
         \x20                       (or GAUDIUM_CARDS / IG_PCI). Default multi-card transport uses\n\
         \x20                       host memory (--nemochonk-transport host); direct card-to-card\n\
         \x20                       RDMA (nic-rawdb, nic-wtd) is off by default and requires\n\
         \x20                       --nemochonk-net-fw. --nemochonk-verify-transport enables\n\
         \x20                       per-transfer 64-bit checksums. --precision chooses the weight\n\
         \x20                       formats of the load: bf16 (default; routed experts as in the\n\
         \x20                       file), hybrid-moe-fp8 (GAUDIUM_NEMO_FP8=1: FP8 experts and FP8\n\
         \x20                       draft head) or fp8 (also GAUDIUM_NEMO_DENSE=fp8 and\n\
         \x20                       GAUDIUM_NEMO_MIXERS=fp8); attention and the experts' latent\n\
         \x20                       projections are BF16 without GAUDIUM_NEMO_FULL_FP8=1, the target's\n\
         \x20                       head without GAUDIUM_NEMO_TARGET_HEAD=fp8 and the drafter's layers\n\
         \x20                       without GAUDIUM_NEMO_DRAFTER_LAYERS=fp8. A GAUDIUM_NEMO_* setting\n\
         \x20                       that contradicts the word refuses the load before a card is\n\
         \x20                       opened; auto leaves the formats to those settings. With --serve,\n\
         \x20                       pass --nemochonk-direct-model <id> (repeatable) and\n\
         \x20                       --precision <id>=<p>.\n\
         \x20                       Host transport supports Context Radar, Mind Reader and\n\
         \x20                       Observatory with matching --direct-nic and routed NIC\n\
         \x20                       images. For SSE, request gaudium_insight=true to include\n\
         \x20                       a stream. Network transport reserves the scale-up image.\n\
         \x20 --nemochonk-load-check\n\
         \x20                       Qualify 1..=N-card NemoChonk placement, parallel weight upload,\n\
         \x20                       HBM readback spot-checks and border transport hops (--model <dir>,\n\
         \x20                       optional --cards, --max-ctx, --lanes, --no-mtp, --verify-transport).\n\
         \x20 --nemochonk-ref-check Run 1..=N-card NemoChonk Direct-SCAL inference and verify logits,\n\
         \x20                       greedy tokens, per-block streams (--dump-blocks) and 3-deep MTP\n\
         \x20                       (--test-mtp) against CPU reference dumps (--model, --kernels, --h6,\n\
         \x20                       --ref <dir>, optional --cards, --max-ctx, --lanes, --gen <n>,\n\
         \x20                       --tile-rows <n>, --bench-prefill <csv>, --bf16-kv, --fp8-kv).\n\
         \x20 --nemochonk-pipeline-check\n\
         \x20                       Qualify 1..=N-card NemoChonk multi-user pipelining (4 concurrent\n\
         \x20                       users with cancellation and streaming; --skip-multi to omit),\n\
         \x20                       built-in 3-deep MTP + prompt lookup token-for-token equality\n\
         \x20                       against K=0 (greedy and seeded sampling; --skip-mtp to omit),\n\
         \x20                       optional GDMTAPS1 capture (--tap-out <dir>, --tap-blocks <csv>),\n\
         \x20                       and per-stage step breakdowns (GAUDIUM_NEMO_PROFILE=1; set\n\
         \x20                       GAUDIUM_NEMO_NO_DECODE_CACHE=1 to bypass cached joined decode DAGs,\n\
         \x20                       GAUDIUM_NEMO_PREWARM=0 to skip load-time hot decode pre-warming,\n\
         \x20                       GAUDIUM_NEMO_FP8=0|1 for V2 FP8-143 SRAM-B experts and the\n\
         \x20                       full FP8 draft head. Per-part settings take precedence.\n\
         \x20                       With --precision auto and no weight settings, one lane on\n\
         \x20                       one or four cards uses V2 routed experts when geometry and\n\
         \x20                       reports firmware allow it. Dense and shared weights, mixers\n\
         \x20                       and the target head stay BF16. With MTP, one-lane hybrid\n\
         \x20                       loads try grouped FP8 on one card only. On four cards, or\n\
         \x20                       if groups do not fit, they try full FP8. Both fall back\n\
         \x20                       to shared BF16 to preserve the requested context.\n\
         \x20                       With two to four lanes on one card, Nano with MTP tries\n\
         \x20                       V2 experts and the full FP8 draft head together when the\n\
         \x20                       wide command area fits. Explicit formats take precedence.\n\
         \x20                       GAUDIUM_DRAFT_SHORTLIST=full-fp8 selects the full FP8 head,\n\
         \x20                       and 0 keeps the shared head. Grouped tables are cached in\n\
         \x20                       <checkpoint>-gaudium-pc/draft-groups. The loaded formats\n\
         \x20                       line reports experts=fp8-v2 or experts=file. V2 can change\n\
         \x20                       target tokens. Use --precision bf16 or\n\
         \x20                       GAUDIUM_NEMO_MOE_V2=0 for file experts.\n\
         \x20                       GAUDIUM_NEMO_LBF16_TRUNK=0|1|speed (default off) streams\n\
         \x20                       lossless BF16 trunk weights. Mode 1 keeps expanding FFNs\n\
         \x20                       raw. Experimental speed also keeps matrices raw when\n\
         \x20                       modeled unpack and synchronization costs outweigh saved\n\
         \x20                       reads. Both modes require cached BF16 execution.\n\
         \x20                       GAUDIUM_NEMO_LBF16_HEAD=0|1 packs the shared output matrix,\n\
         \x20                       GAUDIUM_NEMO_LBF16_DRAFTER=0|1 packs MTP projections (both\n\
         \x20                       default off, lossless 4E v7, BF16 execution only),\n\
         \x20                       GAUDIUM_NEMO_MOE_V2=0|1 for the V2 FP8-143 SRAM-B experts alone (a\n\
         \x20                       stage that cannot run them refuses the load before it opens its card),\n\
         \x20                       GAUDIUM_NEMO_DENSE=bf16|fp8 for the dense FFN blocks and the shared\n\
         \x20                       experts, default bf16 in every mode,\n\
         \x20                       GAUDIUM_NEMO_MIXERS=bf16|fp8 for the wide products of each\n\
         \x20                       recurrent mixer (wqkv, wo_gate, wo), default bf16 in every mode,\n\
         \x20                       GAUDIUM_NEMO_FULL_FP8=0|1 for every large product of the blocks in\n\
         \x20                       FP8 (default 0): the FP8 mode, GAUDIUM_NEMO_DENSE=fp8 and\n\
         \x20                       GAUDIUM_NEMO_MIXERS=fp8, and also the attention products (wq, wk,\n\
         \x20                       wv, wo) and the experts' latent projections (down_proj, up_proj);\n\
         \x20                       routers, decay, beta and index projections, norms, embeddings, the\n\
         \x20                       drafter's layers and the target's head stay BF16 or FP32 (the last\n\
         \x20                       two have variables of their own), and a part's own variable wins,\n\
         \x20                       GAUDIUM_NEMO_MIXERS_BF16=<block,...> for blocks whose mixer stays\n\
         \x20                       BF16 in a load that has it in FP8,\n\
         \x20                       GAUDIUM_NEMO_DRAFTER_LAYERS=bf16|fp8 for the products of the\n\
         \x20                       built-in drafter's own layers (its input projection, attention\n\
         \x20                       wq, wk, wv, wo, latent projections and shared expert), default\n\
         \x20                       bf16 in every mode, also with GAUDIUM_NEMO_FULL_FP8=1; the target\n\
         \x20                       still checks every draft, so tokens stay those of K=0,\n\
         \x20                       GAUDIUM_NEMO_TARGET_HEAD=bf16|fp8 for the target's head\n\
         \x20                       (output.weight), default bf16 in every mode, also with\n\
         \x20                       GAUDIUM_NEMO_FULL_FP8=1; with GAUDIUM_DRAFT_SHORTLIST=0 the\n\
         \x20                       drafter scores with the same FP8 head,\n\
         \x20                       GAUDIUM_NEMO_PREFILL_ROWS as another name of GAUDIUM_NEMO_PREFILL_TILE.\n\
         \x20                       In BF16 or LBF16 tiles above 1024 rows need reports firmware.\n\
         \x20                       Multi-card prompts up to 16384 tokens use tiles of at most\n\
         \x20                       1024 rows even when a larger border is allocated.\n\
         \x20                       GAUDIUM_NEMO_STAGE_BALANCE=reads balances one target step and\n\
         \x20                       one draft by fixed reads on four cards in those same formats.\n\
         \x20                       Use blocks|decode|decode-k0|fullfp8 to choose what the cut\n\
         \x20                       of a model into its cards' stages evens out: the blocks (default),\n\
         \x20                       or the time each card is busy in a decode cycle with the drafter's\n\
         \x20                       drafts (decode) or without drafts (decode-k0), or the bytes each card\n\
         \x20                       reads in a cycle of a Full-FP8 load (fullfp8); the last card then\n\
         \x20                       holds fewer blocks and prompt tiles take longer on the others,\n\
         \x20                       GAUDIUM_NEMO_PREFILL_CHAIN=0|1 to run wide prompt chunks of\n\
         \x20                       one V2 expert block as one program. Explicit 1 reserves the\n\
         \x20                       additional scratch and excludes GAUDIUM_NEMO_V2_OVERLAP=1.\n\
         \x20                       Automatic chaining tries the larger workspace first and\n\
         \x20                       keeps separate chunks if it would reduce the context.\n\
         \x20                       GAUDIUM_NEMO_STAGE_ORDER=listed|time|large-gemm-first|lbf16-pipe|bf16-burst for\n\
         \x20                       writing steps with V2 experts or with the joined BF16\n\
         \x20                       experts of GAUDIUM_NEMO_BF16_JOIN=1. Also orders checked\n\
         \x20                       exact prefill compute. Set listed for the original issue\n\
         \x20                       order. Use lbf16-pipe only with joined\n\
         \x20                       BF16 and GAUDIUM_NEMO_LBF16_TRUNK=1 or speed to issue\n\
         \x20                       independent SRAM weight fills ahead of their products.\n\
         \x20                       Use bf16-burst with joined pure BF16 or all three LBF16\n\
         \x20                       groups to issue ready matrix siblings together while\n\
         \x20                       preserving SRAM fill order, also in the MTP programs,\n\
         \x20                       GAUDIUM_NEMO_DAG_SCHED=default|large-gemm-first|chain-time|chained-priority\n\
         \x20                                              |polish-burst|chain-polish-burst|feed-polish-burst|polish-short-cover\n\
         \x20                                              |polish-v2-gentle|chain-polish-v2|feed-polish-v2\n\
         \x20                                              |chain-ticket-local|feed-ticket-local|chain-v2-burst|chain-siblings\n\
         \x20                       Explicit default preserves the settings above. With neither\n\
         \x20                       order set, cached hybrid V2 writing with BF16 KV on one\n\
         \x20                       or four cards and one lane uses chain-polish-burst for\n\
         \x20                       tiles up to 1024 rows, or polish-burst if chaining is\n\
         \x20                       off or cannot fit. Set GAUDIUM_NEMO_DAG_SCHED=default\n\
         \x20                       to disable both automatic choices.\n\
         \x20                       Other modes need V2 and the decode cache. Joined pure BF16\n\
         \x20                       on one card with neither order set uses bf16-burst for\n\
         \x20                       writing and MTP.\n\
         \x20                       large-gemm-first prioritizes large writing-step products after the\n\
         \x20                       selected stage order. polish-burst replaces the writing and cached MTP\n\
         \x20                       orders with a schedule that groups ready work with shared inputs.\n\
         \x20                       polish-short-cover favors work that fits while the other engine is busy\n\
         \x20                       in wide prefill, writing and cached MTP.\n\
         \x20                       chain-time, chained-priority, chain-polish-burst and feed-polish-burst\n\
         \x20                       require GAUDIUM_NEMO_PREFILL_CHAIN=1 and use time order for wide prefill.\n\
         \x20                       chain-time also uses time order for writing. chained-priority then favors\n\
         \x20                       ready matrix work in prefill and large products in writing.\n\
         \x20                       chain-polish-burst and feed-polish-burst use polish-burst for writing\n\
         \x20                       and cached MTP. feed-polish-burst also favors ready matrix work in prefill.\n\
         \x20                       polish-v2-gentle favors nearby ready work in wide prefill, writing\n\
         \x20                       and cached MTP. It tries moving critical operations ahead by one\n\
         \x20                       or two queue positions for up to three passes. Both cost estimates\n\
         \x20                       must hold steady or improve, and at least one must improve.\n\
         \x20                       chain-polish-v2 and feed-polish-v2 require GAUDIUM_NEMO_PREFILL_CHAIN=1.\n\
         \x20                       They apply the same passes after native time ordering in wide prefill.\n\
         \x20                       feed-polish-v2 also prioritizes ready matrix work before those passes.\n\
         \x20                       Both use polish-v2-gentle for writing and cached MTP.\n\
         \x20                       chain-ticket-local and chain-v2-burst use chain-polish-v2 wide prefill.\n\
         \x20                       feed-ticket-local uses feed-polish-v2 wide prefill. All three require\n\
         \x20                       GAUDIUM_NEMO_PREFILL_CHAIN=1 and apply the same three-pass optimization\n\
         \x20                       to writing and cached MTP. The ticket-local modes favor engine locality,\n\
         \x20                       matrix size and long remaining paths. chain-v2-burst groups ready work\n\
         \x20                       with shared inputs on the same engine.\n\
         \x20                       chain-siblings also requires GAUDIUM_NEMO_PREFILL_CHAIN=1. It uses\n\
         \x20                       chain-polish-v2 wide prefill. In writing and cached MTP it groups siblings\n\
         \x20                       even across unequal start estimates before applying the same passes,\n\
         \x20                       GAUDIUM_NEMO_PREPARE_AHEAD=1 to let a card prepare the programs of its\n\
         \x20                       next tile or step while the card before it still works on the input,\n\
         \x20                       GAUDIUM_NEMO_FINE_SCAN=1 for context buckets at 192K, 384K and 768K and\n\
         \x20                       evenly filled cores in the attention index of decode steps,\n\
         \x20                       GAUDIUM_NEMO_V2_COMPACT_HBM=0|1|speed|decode-speed (default 0).\n\
         \x20                       All opt-ins reserve packed V2 bytes and check session memory.\n\
         \x20                       1 balances weight bytes. speed balances decode and draft reads\n\
         \x20                       with prefill work. decode-speed balances one-row targets\n\
         \x20                       or four-row verification plus three drafts with MTP loaded.\n\
         \x20                       The parent builds a missing scan in <model>-gaudium-pc/nemo-v2.\n\
         \x20                       Workers require a valid scan. Refused with GAUDIUM_NEMO_MOE_V2=0,\n\
         \x20                       another GAUDIUM_NEMO_STAGE_BALANCE than blocks, or lbf16 weights,\n\
         \x20                       GAUDIUM_NEMO_MOE_SRAM=0|1 for dense and shared ReLU² in SRAM\n\
         \x20                       on 256/512/1024-row cached tiles and routed activations where\n\
         \x20                       they fit in 1-8 row joined V2 steps, default 0,\n\
         \x20                       GAUDIUM_NEMO_ASYNC_BORDERS=1 for two buffers per card border, so that a\n\
         \x20                       transfer overlaps the work on the next tile or step (default 0: one),\n\
         \x20                       GAUDIUM_NEMO_BF16_JOIN=0|1 to put the BF16 experts of writing\n\
         \x20                       steps of up to eight rows into one stage program, with\n\
         \x20                       the same BF16 arithmetic. Automatic on compatible pure BF16\n\
         \x20                       loads with reports firmware, one lane on one card, with or\n\
         \x20                       without a drafter, cached decode, no order override and tiles\n\
         \x20                       up to 1024 rows. Set 0 for separate programs. V2 excludes\n\
         \x20                       join=1, and with a drafter it needs one card and one lane.\n\
         \x20                       GAUDIUM_NEMO_V2_OVERLAP=0|1 to run part of the activation of the\n\
         \x20                       V2 experts of prompt pieces of more than 64 rows next to their\n\
         \x20                       products, in fewer programs (default 0; same tokens; needs V2\n\
         \x20                       experts: GAUDIUM_NEMO_FP8=1 or GAUDIUM_NEMO_MOE_V2=1; about\n\
         \x20                       80 MiB more scratch where the experts are 4096 wide),\n\
         \x20                       GAUDIUM_NEMO_PREFILL_SCAN_SPLIT=0|1 to leave the unused top of\n\
         \x20                       a context bucket of 128K keys or more out of the key scan of\n\
         \x20                       prompt pieces (default 0; same tokens, more command pages),\n\
         \x20                       GAUDIUM_NEMO_PREFILL_DSA_ORDER=listed|time for the order in which\n\
         \x20                       the sparse attention of prompt pieces is issued, default listed,\n\
         \x20                       GAUDIUM_NEMO_PREFILL_DAG_ORDER=listed|time for every program of\n\
         \x20                       cached prompt pieces, default listed; time issues independent\n\
         \x20                       matrix and vector work together and joins the first panel of\n\
         \x20                       the key scan to its preparation (same tokens),\n\
         \x20                       GAUDIUM_NEMO_IDX_FASTPATH=0|1 to opt into the long-context decode\n\
         \x20                       HBM index fast path (24-TPC-balanced batches and pack slices, two\n\
         \x20                       raw banks in turn, QKV/indexer overlap, one pass over 64K keys for\n\
         \x20                       prompt pieces; the score rounding stays the same), default 0,\n\
         \x20                       GAUDIUM_NEMO_PREFILL_MASK_TAIL=0|1 to run a partial prompt in one\n\
         \x20                       padded wide tile with masked state and cache writes (default on\n\
         \x20                       for one card, one lane and V2 FP8 experts outside the exact tile\n\
         \x20                       path, with 1,024-row tiles or with wider tiles of the engine's own\n\
         \x20                       choice that keep 1,024 rows resident for the rest, otherwise off. When\n\
         \x20                       enabled it overrides PREFILL_BUCKETS and reads up to 16 rows as steps),\n\
         \x20                       GAUDIUM_NEMO_PREFILL_BUCKETS=0|1 to split non-1,024 prompt tails into\n\
         \x20                       canonical cached tile widths (512..=1) and prewarm them under\n\
         \x20                       GAUDIUM_NEMO_PREWARM=1, default 0,\n\
         \x20                       GAUDIUM_NEMO_DSA_DENSE_SHORT=0|1 to bypass dsa_gather (and the redundant\n\
         \x20                       indexer scan while keeping idx_k_cache populated) when ctx <= topk and\n\
         \x20                       run batched dense MME QK/PV over contiguous KV, default 0,\n\
         \x20                       GAUDIUM_NEMO_DSA_FP8_MME=0|1 to keep gathered FP8 KV in FP8 and run\n\
         \x20                       Fp32Gemm::fp8_143 MME attention on FP8-KV prefill tiles (T >= 16),\n\
         \x20                       default 0,\n\
         \x20                       GAUDIUM_NEMO_DSA_FP8_MME_DECODE=0|1 to keep gathered FP8 KV in FP8 and\n\
         \x20                       run Fp32Gemm::fp8_143 MME attention on FP8-KV decode/verify (T = 1..=16)\n\
         \x20                       and MTP-3 drafter sparse attention, default 0,\n\
         \x20                       GAUDIUM_NEMO_DSA_CONTIG_KV=0|1 to keep the exact top-2,048 indexer mask\n\
         \x20                       while bypassing dsa_gather when 2,048 < kv_len <= 8,192 on prefill\n\
         \x20                       tiles (T >= 16) via contiguous batched MME QK/PV and\n\
         \x20                       dsa_softmax_masked_{{bf16,fp8}} (BF16 or FP8 KV), default 0,\n\
         \x20                       GAUDIUM_NEMO_PREFILL_TILE=1024|2048|4096|8192|auto for opt-in large-tile\n\
         \x20                       or adaptive MoE prefill (default 1024; 8192 requires SLOT_H=64 +\n\
         \x20                       SPLIT_MIXER=1 + POOL_PIN=1 and runs 8K in one single V2 MoE pass;\n\
         \x20                       auto picks 1024..8192 within zero-eviction command-page and HBM\n\
         \x20                       headroom, selecting 8192 only when SLOT_H=64 + SPLIT_MIXER=1 +\n\
         \x20                       POOL_PIN=1 are active and admitted),\n\
         \x20                       where the process runs on a config-wide.json beside its own Reports\n\
         \x20                       images (224 MiB for commands, 96 MiB of memory on each card) a stage\n\
         \x20                       keeps tiles of 1,024 rows beside a wider width, and each of these that\n\
         \x20                       is unset is the engine's choice: GAUDIUM_NEMO_PREFILL_TILE=auto (4096 or\n\
         \x20                       2048 rows if the command pages and the memory hold both widths for every\n\
         \x20                       user, else 1024 with a line in the log), slots of 64 rows for tiles wider\n\
         \x20                       than 1,024, GAUDIUM_NEMO_PREFILL_SPLIT_MIXER=1 and\n\
         \x20                       GAUDIUM_NEMO_PREFILL_POOL_PIN=1; a name that is set keeps its value,\n\
         \x20                       GAUDIUM_NEMO_WIDE_COMMANDS=0 keeps the engine from choosing that wide command\n\
         \x20                       area itself: unset, a load of one lane on one card without a reader, with V2\n\
         \x20                       FP8 experts beside BF16 mixers and BF16 K/V, a total context of at most 262,144 and\n\
         \x20                       no prompt store or GAUDIUM_NEMO_PREFIX_CHECKPOINTS=1, starts its stage workers\n\
         \x20                       on a private copy of their staged Reports profile with the SDK's wide patch if\n\
         \x20                       the plan with 96 MiB more on the card fits, and in the common area with a line\n\
         \x20                       in the log if not. On the same conditions, Nano with MTP and an FP8 index\n\
         \x20                       can also use the wide area for two to four lanes with 1,024-row tiles, no\n\
         \x20                       mixer split, slot height 32 and pool pinning off. Conflicting overrides\n\
         \x20                       keep the common area. Set GAUDIUM_NEMO_WIDE_COMMANDS=0 to opt out,\n\
         \x20                       GAUDIUM_NEMO_PREFILL_SLOT_H=32|64 for opt-in 64-token stacked-row V2 FP8\n\
         \x20                       prefill slots (default 32; 64 uses 2x64 bit-exact MME tiles with fewer\n\
         \x20                       expert unpacks while writing/decode steps always stay <=32),\n\
         \x20                       GAUDIUM_NEMO_GDP_HEAD_PINGPONG=0|1 for opt-in 2-group head ping-pong\n\
         \x20                       GDP prefill overlap (default 0; splits the H heads into two halves so\n\
         \x20                       MME and TPC gdp_rows/gdp_next overlap with 0 extra state HBM, bit-exact),\n\
         \x20                       GAUDIUM_NEMO_PREFILL_POOL_PIN=0|1 for opt-in pool-aware prefill cache\n\
         \x20                       eviction (default 0; drops stale prefill context buckets before compiling\n\
         \x20                       the next bucket so wide_moe_cache and decode_cache suffer zero evictions,\n\
         \x20                       trims startup decode prewarm to T=1,4 across 512/2048/8192 and lets\n\
         \x20                       canonical T=1024 wide_moe co-reside alongside warm T=4096 when headroom\n\
         \x20                       allows, throttles prepare_ahead before wide_moe eviction, and lets\n\
         \x20                       GAUDIUM_NEMO_PREFILL_TILE=auto size against single-active-bucket fit),\n\
         \x20                       GAUDIUM_NEMO_PREFILL_ADAPTIVE_TILE=0|1 for opt-in multi-card per-prompt\n\
         \x20                       tile width selection (default 0; when world_size>1 and tile_rows>512,\n\
         \x20                       picks the largest power-of-2 tile in 2048..=tile_rows supplying at least\n\
         \x20                       2*world_size tiles, 512 for short prompts <=world_size*1024, and 1024 in\n\
         \x20                       between so 4-card Flash T=4096 runs <=4K at 512, 4K..16K at 1024,\n\
         \x20                       16K..32K at 2048, and >=32K at 4096 while single-card stays on full\n\
         \x20                       tile_rows; bit-exact),\n\
         \x20                       GAUDIUM_NEMO_PREFILL_SHORT_TILE=512|1024 for opt-in multi-card short-prompt\n\
         \x20                       adaptive tile width (default 1024; 512 requires GAUDIUM_NEMO_PREFILL_ADAPTIVE_TILE=1\n\
         \x20                       and enforces a strict two-width (512 / tile_rows) policy: <=2*world_size*1024\n\
         \x20                       (<=8K on 4-card Flash) runs prewarmed T=512 (16x512 = 84.2% pipeline fill)\n\
         \x20                       while >8K stays on prewarmed full tile_rows with zero intermediate T=1024/2048\n\
         \x20                       cold-compile cliffs and zero pool thrash, bit-exact),\n\
         \x20                       GAUDIUM_NEMO_CROSS_LANE_CACHE=0|1 for opt-in cross-lane fixed-prefill DAG\n\
         \x20                       sharing and canonical wide_moe_cache protection across B=8/B=16 lanes\n\
         \x20                       (default 0; shares provably lane-invariant fixed prefill Arc<PreparedDag>\n\
         \x20                       entries via 128-bit digest + explicit arena.state/bound_lane disjointness\n\
         \x20                       proof, scales prefill_cache capacity to max(8, lanes), reclaims stale\n\
         \x20                       prefill_cache before wide_moe_cache, and runs one-off non-canonical short\n\
         \x20                       prompt widths transiently so warm canonical wide_moe_cache never thrashes),\n\
         \x20                       GAUDIUM_NEMO_PREFILL_SPLIT_MIXER=0|1 for opt-in split-width MoE prefill\n\
         \x20                       (default 0; on T=2048/4096 keeps WideMoeSchedule(V2) at full wide T while\n\
         \x20                       executing GDP, Sparse MQA, and Dense FFN as T/1024 sequential 1024-row\n\
         \x20                       sub-tiles reusing one compiled 1024-row program via eDMA slice staging,\n\
         \x20                       cutting prefill command pages ~2x-4x with bit-exact outputs so T=4096\n\
         \x20                       fits cleanly through 1M alongside GAUDIUM_NEMO_PREFILL_POOL_PIN=1),\n\
         \x20                       GAUDIUM_NEMO_PREFILL_HOIST_MIXER_GEMMS=0|1 for opt-in full-T hoisting of\n\
         \x20                       row-independent BF16 GEMMs out of the 1024-row split-mixer loop (default\n\
         \x20                       0; requires GAUDIUM_NEMO_PREFILL_SPLIT_MIXER=1; executes Dense FFN directly\n\
         \x20                       at full T with zero SplitLoop eDMA copies, hoists GDP in_proj/gdp_gate and\n\
         \x20                       wo/wres_write around the 1024-row recurrence loop, and hoists Sparse MQA\n\
         \x20                       qkv/indexer projs/idx_prep and wo/wres_write around the 1024-row DSA/KV\n\
         \x20                       loop, reusing idle block_work with 0 extra stage HBM and bit-exact outputs),\n\
         \x20                       GAUDIUM_NEMO_PREFILL_ZERO_EDMA=0|1|gdp|auto for opt-in budget-gated\n\
         \x20                       direct-offset 1024-row hoisted mixer chunks (default 0; requires both\n\
         \x20                       GAUDIUM_NEMO_PREFILL_SPLIT_MIXER=1 and GAUDIUM_NEMO_PREFILL_HOIST_MIXER_GEMMS=1;\n\
         \x20                       1 = full budget-gated GDP+Sparse across 8K..1M, gdp = GDP-only keeping\n\
         \x20                       Sparse in compact SplitLoop, auto = full GDP+Sparse at <=8K and page-delta\n\
         \x20                       capped <=3,500 pages at >8K so Nano 32K..1M has zero page bloat while\n\
         \x20                       preserving the 8K win and Flash GDP_PP=1 keeps GDP zero-eDMA across 8K..1M),\n\
         \x20                       GAUDIUM_LANE_SPREAD=1 for several users on several cards: the last\n\
         \x20                       card drafts for one user while another user's step is still on its\n\
         \x20                       way, drafted steps of different users enter one last-card cycle\n\
         \x20                       apart, and a prompt that waits on a card busy with steps gets its\n\
         \x20                       turn after four of them (same tokens; default 0, anything but 0\n\
         \x20                       and 1 is refused),\n\
         \x20                       --parallel accepts 1..=16 lanes subject to per-card memory.\n\
         \x20                       GAUDIUM_NEMO_PREFIX_CHECKPOINTS=0|1 adds a shared tile boundary\n\
         \x20                       halfway to the last reusable tile (default 0). Other values\n\
         \x20                       are refused. Requires --cache-ram or --prompt-store with saves.\n\
         \x20                       GAUDIUM_NEMO_PREFILL_INTERLEAVE=0|1 (default 0) rotates\n\
         \x20                       prompt tiles and keeps at most one tile ahead of active\n\
         \x20                       decode waves. Packed steps reuse complete groups of four\n\
         \x20                       lane slots. Other values are refused before opening.\n\
         \x20                       GAUDIUM_NEMO_PREFILL_CHUNK_FAIR=0|1 (default 0) rotates whole\n\
         \x20                       tiles when multiple prompts need prefill. Other values are refused.\n\
         \x20                       GAUDIUM_NEMO_LOOKUP_MAX=0..=15 sets the host suffix draft\n\
         \x20                       limit before built-in MTP. Default 0, or 4 with an explicit\n\
         \x20                       GAUDIUM_DIRECT_PROMPT_LOOKUP minimum. Its value 0 disables\n\
         \x20                       lookup. Each hit skips neural drafting. The anchor and drafts\n\
         \x20                       must fit the admitted verify rows on every stage.\n\
         \x20                       GAUDIUM_NEMO_WAVE_PACK=0|1 (default 0) groups five or more\n\
         \x20                       decoding lanes into stable batches of up to four. Smaller\n\
         \x20                       multi-card sets use stage balancing and measured pacing.\n\
         \x20                       Other values are refused before opening.\n\
         \x20                       GAUDIUM_NEMO_PACKED_STEP=0 disables automatic packed trunk steps\n\
         \x20                       (2..=4 ready lanes, <=16 rows). GAUDIUM_NEMO_BATCHED_DRAFT=0\n\
         \x20                       disables grouping compatible MTP depths. Both accept 1\n\
         \x20                       to enable. With GAUDIUM_NEMO_TARGET_HEAD=fp8 packed steps run only\n\
         \x20                       when asked for. GAUDIUM_NEMO_LBF16_TRUNK or _HEAD keeps them off,\n\
         \x20                       and =1 is then refused. Neither setting selects weights here.\n\
         \x20                       GAUDIUM_NEMO_MTP_MOE_V2=0|1 for the experts of the built-in drafter\n\
         \x20                       as V2 FP8 rows, default 0 in every mode, also with\n\
         \x20                       GAUDIUM_NEMO_FP8=1 and GAUDIUM_NEMO_FULL_FP8=1; the target still\n\
         \x20                       checks every draft, so tokens stay those of K=0,\n\
         \x20                       GAUDIUM_DRAFT_SHORTLIST=0|full-fp8|groups|65536..=131072 for the\n\
         \x20                       generic draft-only FP8 LM head (groups: score only the best groups\n\
         \x20                       of similar output rows and the text's recent rare tokens), default the\n\
         \x20                       full BF16 head,\n\
         \x20                       GAUDIUM_DRAFT_SHORTLIST_MAX_OOV=0.0..=1.0|off for host-side OOV\n\
         \x20                       full-head fallback, GAUDIUM_DRAFT_SHORTLIST_FULL_FP8=0|1 for full-vocab\n\
         \x20                       FP8 fallback backing).\n\
         \x20 --nemochonk-transport-bench\n\
         \x20                       Measure multi-card host-memory transport hop latency across\n\
         \x20                       PCI-selected cards (--cards <pci0,...>, --iters <n>; shared flag\n\
         \x20                       --multi-card-transport-bench).\n\
         \x20 --roce-border-qual    Qualify single-process live Gaudi 2 scale-up RoCEv2 border\n\
         \x20                       transfers (10 KiB to 16 MiB, send_recv and simultaneous\n\
         \x20                       send_recv_matrix, ComputeEdma(0), 24-slot resident directory,\n\
         \x20                       50 MHz PSOC timestamps) over 2..=8 HLS2 cards; requires\n\
         \x20                       --nemochonk-net-fw and SCAL_CFG_OVERRIDE_PATH (optional\n\
         \x20                       --cards <m0,m1,...|pci0,...>, --iters <n>, --verify-transport).\n\
         \x20 --nemochonk-card-worker <sock>\n\
         \x20                       Internal per-card Direct-SCAL subprocess spawned by the\n\
         \x20                       coordinator (shared flags --multi-card-worker and\n\
         \x20                       --multi-card-transport-worker; also --nemochonk-load-worker,\n\
         \x20                       --nemochonk-ref-worker, --nemochonk-transport-worker); scoped via\n\
         \x20                       GAUDI_CARD_PCI, GAUDI_CARD_STAGE_RANK, GAUDI_CARD_WORLD_SIZE,\n\
         \x20                       and IG_ROOT.\n\
         \x20 --g4-direct-batch     Run standalone Gemma 4 Direct-SCAL generation.\n\
         \x20 --ik2-direct-batch    Run standalone Inkling 2 Direct-SCAL generation.\n\
         \x20                       Both require --model <dir>, --kernels <dir>, --h6 <file>\n\
         \x20                       and --prompts <file>. Each JSONL row takes prompt_ids (a\n\
         \x20                       token array) or prompt (text), optional string id and\n\
         \x20                       optional max_new. --out <file> records id, prompt_tokens,\n\
         \x20                       generated_ids and stopped_by_eos in completion order.\n\
         \x20                       --lanes <n> or --parallel <n> (default 1) refills free\n\
         \x20                       lanes. --max-ctx <n> (4096 per lane) must hold each prompt\n\
         \x20                       and its reply. --max-new <n> defaults to 64.\n\
         \x20                       Use --temperature (0), --top-k (0), --top-p (1), --seed\n\
         \x20                       (42), --no-eos. Request i (from 0) uses seed XOR (i << 16).\n\
         \x20                       Gemma accepts --precision bf16 or fp8, --fp8-act <file>,\n\
         \x20                       --fp8-cache <dir> and --draft-model <assistant directory>\n\
         \x20                       with --draft-k <list> (4). Inkling accepts --draft with\n\
         \x20                       --draft-k <list> and --precision bf16 or hybrid-moe-fp8.\n\
         \x20                       Inkling needs --max-ctx in multiples of 4096. Its diagnostics\n\
         \x20                       use one greedy lane. --verbose prints token IDs and text.\n\
         \x20                       --hbm-gib <n> limits the load to n GiB (default is the\n\
         \x20                       card's HBM less SCAL's pools). If a context does not fit,\n\
         \x20                       the error includes the bytes it needs. --step-prompt\n\
         \x20                       runs it through the decode step one token at a time\n\
         \x20                       instead. --dump <dir> (or GAUDIUM_IK_DUMP) writes every step\n\
         \x20                       tensor after each prompt; GAUDIUM_IK_APPS cuts the layers.\n\
         \x20                       --profile <dir> writes every dispatch of the last step and\n\
         \x20                       prompt tile with its engine and times, and prints the time of\n\
         \x20                       that step; --profile-at <pos> takes the step at another\n\
         \x20                       position (its result is meaningless, its work is not).\n\
         \x20                       --score-last <n> scores the last n tokens of every prompt as\n\
         \x20                       its forced continuation and prints their mean NLL.\n\
         \x20                       --draft writes with the checkpoint's block drafter\n\
         \x20                       (mtp.safetensors), --draft-check every request without it\n\
         \x20                       and then with it, and fails unless both write the same\n\
         \x20                       tokens. --draft-k <list> names the draft counts a step\n\
         \x20                       chooses between by acceptance and time (1 to 7, default\n\
         \x20                       7,3,1; one count is fixed).\n\
         \x20                       --precision hybrid-moe-fp8 runs the experts in FP8 (default\n\
         \x20                       BF16).\n\
         \x20                       --plan-only prints the memory plan and packs every weight\n\
         \x20                       against it without opening the card.\n\
         \x20 --q3-direct-batch-worker, --q4-direct-batch-worker and --ik2-direct-worker are\n\
         \x20                       internal socket entry points.\n\
         \x20 --q4-save-readout <new-file>  With --q4-direct-plan token, save private hidden\n\
         \x20                       rows, full logit digests and argmax IDs for --q4-v5-readout.\n\
         \x20                       One greedy request with --max-new 1..128. Exclude capture\n\
         \x20                       runs from timings. Never publish or commit these files.\n\
         \x20 --q4-save-prefill <new-dir>  Save private BF16 Qwen4-35B-A3B Direct prompt state.\n\
         \x20                       Greedy K=0, context 4096. Use distinct prompts and exclude\n\
         \x20                       captures from timing runs.\n\
         \x20 --q4-resume-prefill <dir>  Restore matching Direct BF16 text state, K=0, context 4096.\n\
         \x20                       Use trusted local files only. Exclude restores from prefill rates.\n\
         \x20 --q4-step-prefill     Retired. Direct uses tiled prefill.\n\
         \x20 --max-new <N>         Maximum tokens to generate (default: 64)\n\
         \x20 --max-ctx <N>         Context capacity, multiple of 4096 (default: 4096)\n\
         \x20 --temperature <F>     Sampling temperature; 0 = greedy (default: 0.0)\n\
         \x20 --top-p <F>           Nucleus sampling p (default: 1.0)\n\
         \x20 --top-k <N>           Top-k sampling cap (default: 0 = off)\n\
         \x20 --min-p <F>           Min-p sampling threshold (default: 0.0)\n\
         \x20 --seed <N>            Sampling RNG seed (default: 0)\n\
         \x20                       Sampled requests sample on the card (the sampler is part of the\n\
         \x20                       recipes; the token at a position is a function of the prefix,\n\
         \x20                       the seed and the position, so speculative runs equal K=0)\n\
         \x20 --sampling <T[:top_k[:top_p[:min_p[:seed[:coupled[:check]]]]]]>  One more sampler\n\
         \x20                       setting (repeatable; T = 0 is greedy): every request runs once\n\
         \x20                       per listed setting, in place of --temperature / --top-k / --top-p /\n\
         \x20                       --min-p / --seed / --coupled / --sample-check\n\
         \x20 --coupled <0|1>       Sampled speculative requests: DSpine drafts, and the DFlash2\n\
         \x20                       drafts of Direct Muse Glimmer, are drawn with the verify's\n\
         \x20                       position noise on the drafter's own candidate scores\n\
         \x20                       (default 1). Tokens never change, only draft acceptance\n\
         \x20 --draft-trunc <0|1>   Coupled drafts also apply top-k / top-p / min-p to the drafter's\n\
         \x20                       candidates (default 1; 0 = temperature and noise only)\n\
         \x20 --sample-check        Debug: sample every row again on the host from the card's own\n\
         \x20                       logits (bit-exact CPU twin; also the coupled walk) and report\n\
         \x20                       rows / mismatches. One launch at a time: not a timing run\n\
         \x20 --compare-k0          Run every request first on the plain non-speculative K=0 loop\n\
         \x20                       of the same engine (same seed and sampler settings), then as\n\
         \x20                       configured (speculatively with --spec, enqueue-ahead K=0\n\
         \x20                       without), and report identity or the first divergence (greedy:\n\
         \x20                       with both tokens' logits at every position of the run's stream\n\
         \x20                       where K=0 would have chosen otherwise, from a teacher-forced replay)\n\
         \x20 --profile-steps <[p]A-B[@R][:file]>  Device trace of decode launches A..B (0-based; with\n\
         \x20                       a leading p: of prefill launches A..B, counted over the tile\n\
         \x20                       loop's embed and layer launches) of\n\
         \x20                       request R (default 0; with --compare-k0 the K=0 reference of a\n\
         \x20                       prompt is the request before its speculative run): prints the\n\
         \x20                       launch split by node family and engine, and the idle time by\n\
         \x20                       node transition; :file also writes the raw events (tab-separated).\n\
         \x20                       Repeatable. Recipes compile fresh (recipe cache off); a profiled\n\
         \x20                       run is not a timing result. Inkling 2 traces its single-lane\n\
         \x20                       prefill launches only (pA-B; one launch per application)\n\
         \x20 --prefill-warm <N>    Load the prefill recipes of prompt-tail lengths 1..N with the\n\
         \x20                       engine (compiling them on a recipe-cache miss) instead of inside\n\
         \x20                       the first request of each prompt length (default: 0 = first use)\n\
         \x20 --no-eos              Do not stop early on EOS token\n\
         \x20 --image <file>        Image input: JPEG, PNG, GIF (first frame), WebP, BMP or binary\n\
         \x20                       PPM, decoded as the server decodes a request's image;\n\
         \x20                       repeatable, in prompt order. An image belongs to the first\n\
         \x20                       request, or to the further request (--also-prompt-file,\n\
         \x20                       --also-prompt-ids-file, a repeated --prompt-ids-file) it follows\n\
         \x20 --image-raw <WxH:f>   Image input, raw RGB8 file with explicit size; repeatable\n\
         \x20 --vision-max-patches <N>  Largest image the vision tower is planned for, in the\n\
         \x20                       model's patches (default: the largest --image; Qwen3.5 / 3.8\n\
         \x20                       resize larger images down to fit, Inkling 2 refuses them)\n\
         \x20 --vision-gelu-bf16    Evaluate the vision tower's GELU in BF16 (default: F32);\n\
         \x20                       slightly faster, slightly less accurate image embeddings\n\
         \x20 --vision-host         Run the vision tower on the host CPU from system RAM (Qwen4-MoE\n\
         \x20                       and Qwen3.5 / 3.8): zero HBM planned for vision, host working\n\
         \x20                       memory allocated per image and freed afterwards\n\
         \x20 --vision-host-mb <N>  Host RAM budget in MiB for one host-vision image encode (default:\n\
         \x20                       0 = automatic against available host/cgroup memory minus reserve)\n\
         \x20 --dump-vision-emb <p> Write the image embeddings (tokens x hidden, raw BF16) to a file\n\
         \x20 --audio <wav>         Audio input (Gemma 4 E2B / E4B: up to 30 s; the 12B: up to\n\
         \x20                       --audio-max-tokens; a longer clip is refused),\n\
         \x20                       repeatable, in prompt order, for the first request; a text\n\
         \x20                       prompt gets one placeholder run per clip (where it writes\n\
         \x20                       <|audio|>, else in front). The clips' soft tokens land in the\n\
         \x20                       image path's feature buffer, so the image path is planned too\n\
         \x20                       (--vision-max-patches, default 4096)\n\
         \x20 --audio-max-tokens <N>  Audio soft tokens one request may hold (default with --audio:\n\
         \x20                       750, one 30 s clip; 0: no audio input); the encoder's buffers\n\
         \x20                       are planned for the longest clip it allows\n\
         \x20 --dump-audio-emb <p>  Write the audio clips' soft tokens (tokens x hidden, raw BF16)\n\
         \x20 --dump-prompt-ids     Print each expanded prompt's IDs to stderr in request order,\n\
         \x20                       once per input before repeats and sampler sweeps. The final\n\
         \x20                       text-only follow-up has its own AFTER_PROMPT_IDS line.\n\
         \x20 --repeat <N>          Run the same request N times in one process (warm timings)\n\
         \x20 --after-ids-file <p>  Then run a text-only request with these prompt token IDs, once\n\
         \x20                       per sampler setting (checks that an image request leaves no\n\
         \x20                       state behind: its AFTER TOKENS lines must equal the tokens of\n\
         \x20                       the same request on an engine that never saw an image)\n\
         \x20 --after-prompt-file <p>  The same with a text prompt, formatted like --prompt\n\
         \x20DFusion (optional for --generate, --serve and standalone Direct batches)\n\
         \x20 --dfusion-file <path>    Create or resume a private proposal head. Direct supports\n\
         \x20                         Qwen3.8-27B with DSpine, Qwen4-35B-A3B with DFlash2\n\
         \x20                         and Muse Glimmer with its DFlash2 assistant. Omit\n\
         \x20                         --draft-model to learn a seed from the target alone.\n\
         \x20                         One lane can verify and deploy proposals. Parallel\n\
         \x20                         Direct BF16 K=0 lanes can teach a seed from text.\n\
         \x20                         The three standalone Direct batch commands also teach\n\
         \x20                         at K=0. Each CLI drains examples and eligible lessons\n\
         \x20                         before close. Only input jobs go to the batch output.\n\
         \x20                         Resume with --parallel 1 for validation and use.\n\
         \x20                         For media requests, only verified replies can train.\n\
         \x20                         Use one file per target, precision and draft backend.\n\
         \x20                         A single served model needs only its Direct H6 flag.\n\
         \x20                         --build-cache --spec dfusion prepares a dense Qwen3\n\
         \x20                         recipe verifier offline without a checkpoint.\n\
         \x20 --dfusion-model <id>     Select the served model (required for multiple models).\n\
         \x20 --dfusion-modes <list>   passive,idle,autonomous in any combination, paused to\n\
         \x20                         infer only or disabled to bypass. Default idle.\n\
         \x20 --dfusion-threshold <p>  Accepted drafts / verified drafts at fixed K. Use one\n\
         \x20                         percentage (50% default) or code=90%,prose=25%.\n\
         \x20 --dfusion-source <name>  assistant (default), prompts, both or synthetic only.\n\
         \x20 --dfusion-ram <size>     Host training limit (default 64MiB). B, KiB, MiB, GiB.\n\
         \x20 --dfusion-hbm <size>     Extra training HBM ceiling (host learner uses zero).\n\
         \x20 --dfusion-max-size <n>   Learned inference head limit (default 16MiB).\n\
         \x20 --dfusion-max-params <n> Maximum trainable coefficients (integer or K/M/B).\n\
         \x20 --dfusion-min-speedup <x>  Minimum wall speedup over K=0 (default 1.05).\n\
         \x20 --dfusion-overhead <p>   Capture and CPU duty target (default 1%, maximum 4%).\n\
         \x20 --dfusion-idle-after <t> Wait before idle work (30s). Times take s, m or h.\n\
         \x20 --dfusion-autonomous-after <t>  Quiet time before synthetic lessons (2m).\n\
         \x20 --dfusion-time <t>       Background generation budget (CLI default one lesson).\n\
         \x20 --dfusion-power <W>      Defer background calls at this measured device power.\n\
         \x20 --dfusion-energy <Wh>    Estimated device energy for background calls per run.\n\
         \x20 --dfusion-sensor <path>  Read integer mW:PATH or uW:PATH for either power limit.\n\
         \x20 --dfusion-window <h-h>   UTC hours for background generation, e.g. 22-6.\n\
         \x20 --dfusion-interval <n>   Verified training examples per validation (4096).\n\
         \x20 --dfusion-rank <n>       Initial adapter rank (8).\n\
         \x20 --dfusion-max-rank <n>   Rank ceiling (32, maximum 64).\n\
         \x20 --dfusion-lr <x>         Initial learning rate (0.003).\n\
         \x20 --dfusion-lock <policy>  first locks rank on first promotion (default), fixed\n\
         \x20                         locks now, open permits resizing, frozen stops learning.\n\
         \x20 --dfusion-growth <mode>  fixed, conservative, auto (default) or aggressive.\n\
         \x20 --dfusion-shrink <mode>  on (default) or off. Respects the rank lock.\n\
         \x20 --dfusion-promote <how>  auto (default), manual or restart after validation.\n\
         \x20 --dfusion-discovery <m>  off (default), suggest or auto for recurring code.\n\
         \x20 --dfusion-discovery-min <n>  Requests before a suggestion (default 5).\n\
         \x20 --dfusion-prompts <tsv>  Training cases as category TAB prompt, one per line.\n\
         \x20 --dfusion-eval <tsv>     Disjoint held-out cases, at least three per category.\n\
         \x20 --dfusion-inspect <path> Print checkpoint metadata offline.\n\
         \x20 --dfusion-export <path> <output>  Export the active head for inference only.\n\
         \x20 --spec <method>       Speculative decoding: dspine or dflash2 (on-card block drafters),\n\
         \x20                       mtp (the target's own MTP head, hybrid Qwen3.5/3.8, dense or\n\
         \x20                       mixture-of-experts, either --moe-form), assistant (a Gemma 4\n\
         \x20                       size's own drafter checkpoint) or oracle (test: drafts from\n\
         \x20                       --oracle-file); absent = non-speculative K=0.\n\
         \x20                       A Gemma 4 model reads the drafter kind from the checkpoint:\n\
         \x20                       --spec dflash2 --draft-model <dir> runs a DFlashDraftModel\n\
         \x20                       block drafter (one --draft-k width, default 7).\n\
         \x20                       A Qwen4-MoE model: --spec dflash2 --draft-model <dir> runs a\n\
         \x20                       DFlash2DraftModel block drafter on greedy requests, each step\n\
         \x20                       verifying the --draft-k width (default 1,3,7) that acceptance\n\
         \x20                       and the widths' measured step times favour; sampled, logprob\n\
         \x20                       and teacher-forced requests decode at K=0.\n\
         \x20                       An Inkling 2 model: mtp drafts with the checkpoint's block\n\
         \x20                       drafter (mtp.safetensors beside the model; up to 7 drafts per\n\
         \x20                       block, pass --draft-k 7 for all of them). A GGUF model reads\n\
         \x20                       it from a drafter GGUF beside the model file or in a dspark/\n\
         \x20                       directory there (BF16 before Q8_0 when several match).\n\
         \x20                       Chain modes are token-identical to K=0 (sampled: same seed).\n\
         \x20                       layerskip: training-free layer-skip self-drafting (Qwen3 /\n\
         \x20                       Qwen3.5 / Qwen3.8 dense and MoE; zero extra weight HBM)\n\
         \x20 --layer-skip <sched>  Active-layer schedule for --spec layerskip (default: MoE\n\
         \x20                       keep=0.40,first=2,last=2,nomlp; deep dense >=48L\n\
         \x20                       keep=0.62,first=4,last=4; dense <48L keep=0.67,first=4,last=4;\n\
         \x20                       also supports stride=<n>, fullattn, nomlp, noattn,\n\
         \x20                       layers=<list>, or attn=<list>;mlp=<list>)\n\
         \x20 --draft-model <dir>   Drafter checkpoint directory (with --spec dspine / dflash2;\n\
         \x20                       assistant: default <model_dir>-assistant); dflash2 also takes\n\
         \x20                       the drafter's GGUF file (architecture dflash, any type)\n\
         \x20 --draft-k <N[,N..]>   Drafts verified per launch, 1..31 (default: 15; dflash2: 1..7,\n\
         \x20                       default 7, on a Qwen4-MoE model 1,3,7; mtp: at most 15,\n\
         \x20                       default 4; assistant: default 4; layerskip: 2 on MoE, 1 dense);\n\
         \x20                       several values let the engine pick a width per step from\n\
         \x20                       acceptance (mtp: every step then drafts the widest listed block;\n\
         \x20                       --parallel lanes: each lane at the narrowest or the widest\n\
         \x20                       listed in the replay form, else at the narrowest)\n\
         \x20 --sweep-draft-k       Measurement: with several --draft-k widths, run every request once\n\
         \x20                       per listed width as a fixed-width run, then once with the width\n\
         \x20                       policy (one engine load for a whole width sweep)\n\
         \x20 --tree <shape>        Verify a draft tree per launch (with --spec mtp or oracle):\n\
         \x20                       D = spine depth, D:j1-j2@r1-r2,.. adds the rank r1..r2\n\
         \x20                       candidates (2 = runner-up) at depths j1..j2, e.g. 4:1-2@2.\n\
         \x20                       Opt-in: a leaf row may differ from K=0 in the last bit, so the\n\
         \x20                       stream can fork at an exact BF16 tie; with --spec mtp an\n\
         \x20                       --oracle-file is a reference stream whose first fork is reported\n\
         \x20 --k0-first            Same as --compare-k0\n\
         \x20 --draft-vocab <N>     Draft readouts over N token ids only: the lowest ids plus the\n\
         \x20                       control-token block at the lowest EOS id (multiple of 128; 0 =\n\
         \x20                       the full vocabulary; or GAUDIUM_DRAFT_VOCAB). Default: the full\n\
         \x20                       vocabulary for dspine (as an FP8 copy of the readout when the\n\
         \x20                       drafter's FP8 table has its site) and for non-Qwen4 mtp, 98304\n\
         \x20                       for dflash2 and Qwen4-MoE mtp. A token outside the subset is never drafted (a large\n\
         \x20                       share of the tokens outside English text and code); the subset\n\
         \x20                       reads fewer bytes per block. Drafts are guesses: the output is\n\
         \x20                       unchanged, only acceptance and the step time can move\n\
         \x20 --draft-fp8 <0|1>     Drafter layers as FP8 weight GEMMs (or GAUDIUM_DRAFT_FP8). DSpine /\n\
         \x20                       Inkling 2 MTP: on by default when the drafter's activation-scale\n\
         \x20                       table exists. --mg-direct DFlash2: the target's format by default.\n\
         \x20                       --q3-direct DSpine: BF16 beside a BF16 model. Beside an FP8 one\n\
         \x20                       Qwen3.8-27B takes FP8 only, the other sizes take either.\n\
         \x20                       --q3-direct DFlash2 and the --g4-direct assistant: BF16 by\n\
         \x20                       default, FP8 beside either format.\n\
         \x20                       The verify stays as it is: the output is unchanged\n\
         \x20 --draft-head <m>      Inkling 2 MTP drafter vocabulary head precision under --draft-fp8:\n\
         \x20                       bf16 (16-bit W_head, default) or fp8 (8-bit mtw_W_head; or\n\
         \x20                       GAUDIUM_DRAFT_HEAD_FP8)\n\
         \x20 --draft-fp8-act <f>   The drafter's activation-scale table (or GAUDIUM_DRAFT_FP8_ACT;\n\
         \x20                       default <draft dir>-gaudium-pc/act_scales_ds.txt)\n\
         \x20 --draft-fp8-calibrate <f>  Calibration run for that table: the drafter runs BF16, one\n\
         \x20                       launch at a time, its GEMM input sites are read back after every\n\
         \x20                       launch and the table is written to <f> after each request\n\
         \x20 --draft-ring <0|1>    DSpine / DFlash2 context caches as rings of the checkpoint's sliding window\n\
         \x20                       instead of one row per context position: the drafter's share of\n\
         \x20                       a step then does not grow with --max-ctx (default, or\n\
         \x20                       GAUDIUM_DRAFT_RING: on when the ring kernels and their glue\n\
         \x20                       libraries are in the kernels directory). Drafts only: the output\n\
         \x20                       is unchanged\n\
         \x20 --draft-gate <p>      Experiment: the DSpine walk marks how many of its drafts are\n\
         \x20                       worth computing: those whose chain it believes right with\n\
         \x20                       probability above p (0 < p < 1; from its own candidate scores).\n\
         \x20                       The next step skips the recurrent rows past them and accepts\n\
         \x20                       no draft from a skipped row. A skipped row saves only the\n\
         \x20                       recurrent layers' share of its cost, so p is meant to be low.\n\
         \x20                       Greedy requests of a hybrid model with checkpointed verify\n\
         \x20                       rows. The output is unchanged\n\
         \x20 --draft-gate-min <N>  Drafts --draft-gate always keeps (default 1)\n\
         \x20 --draft-gate-cut <p>  With --draft-gate: the chain probability above which the walk\n\
         \x20                       trusts a draft (0 < p < 1, default 0.5, never below\n\
         \x20                       --draft-gate). The rows it trusts decide where lookup rows\n\
         \x20                       start (--draft-lookup-branch) and what the width policy learns\n\
         \x20                       from; every row above --draft-gate is still computed\n\
         \x20 --draft-gate-width <0|1>  With --draft-gate and several --draft-k widths: the\n\
         \x20                       width policy keeps its acceptance per kind of report the card\n\
         \x20                       last gave (how far the walk trusts its block, whether lookup\n\
         \x20                       rows were laid out) and chooses each step's width from the\n\
         \x20                       kind's record and the measured step times (default 1); 0 =\n\
         \x20                       one record for the whole request\n\
         \x20 --draft-share-scratch <0|1>  Experiment: the attention scores and probabilities of\n\
         \x20                       the verify rows live in the prefill scratch region instead of\n\
         \x20                       buffers of their own (default 0). A step and a prefill tile\n\
         \x20                       never run at the same time on one stream and keep nothing\n\
         \x20                       there between launches, so the plan holds the larger of the\n\
         \x20                       two needs, not their sum. DSpine chains, one stream\n\
         \x20 --draft-full-rows <R> Rows of the widest verify step that runs at every context\n\
         \x20                       length (default: the widest --draft-k step). A wider listed\n\
         \x20                       step runs while its rows x 4096-token chunks of context stay\n\
         \x20                       within R x the chunks of --max-ctx, so the plan holds the\n\
         \x20                       verify rows' attention buffers for R rows at the full context\n\
         \x20                       and the wide steps serve the shorter prompts. DSpine chains\n\
         \x20 --draft-block <N>     Experiment: run the DSpine block with N rows (the anchor and\n\
         \x20                       N - 1 drafts, 2..32) instead of the checkpoint's block_size, so\n\
         \x20                       --draft-k may list widths up to N - 1. Rows past the trained\n\
         \x20                       length are extrapolation. Drafts only: the output is unchanged\n\
         \x20 --draft-lookup <L>    Experiment: L prompt-lookup drafts after each block of a chain\n\
         \x20                       drafter (DSpine, DFlash2, an MTP head without --tree; block\n\
         \x20                       rows + L <= 32). An MTP head then drafts the widest\n\
         \x20                       --draft-k minus L tokens in every step. The card finds the most recent earlier\n\
         \x20                       place where the block's last tokens (up to 4) occurred in the\n\
         \x20                       prompt or the output so far and proposes the L tokens that\n\
         \x20                       followed; --draft-k may then list widths up to block - 1 + L.\n\
         \x20                       With --draft-gate the lookup rows run only when the walk\n\
         \x20                       trusts its whole block and a match of two or more tokens\n\
         \x20                       exists.\n\
         \x20                       Image positions are never matched or proposed. One stream\n\
         \x20                       (refused with several lanes). Drafts only: the output is\n\
         \x20                       unchanged\n\
         \x20 --draft-lookup-match <N>  Experiment, with --draft-lookup: the search counts a\n\
         \x20                       match of up to N tokens (2..16) instead of 4, so the longest\n\
         \x20                       earlier occurrence wins over a more recent short one\n\
         \x20                       (DFlash2 and MTP always count up to 16 unless told otherwise)\n\
         \x20 --draft-lookup-branch <off|cut|root>  Experiment, with --draft-lookup and\n\
         \x20                       --draft-gate: when the walk does not trust its whole block,\n\
         \x20                       the lookup rows take the rows after the drafts it trusts (cut) or after the\n\
         \x20                       verified token (root) instead of being left out, when a\n\
         \x20                       match of --draft-lookup-branch-min tokens exists there\n\
         \x20                       (default off: lookup rows only after a whole block). Without\n\
         \x20                       --draft-lookup-match the search then counts up to 16 tokens,\n\
         \x20                       so it can reach the branch's threshold; a match length below\n\
         \x20                       --draft-lookup-branch-min is refused\n\
         \x20 --draft-lookup-branch-min <N>  Match tokens --draft-lookup-branch needs (1..16,\n\
         \x20                       default 16): what a request starts with\n\
         \x20 --draft-lookup-branch-low <N>  Match tokens --draft-lookup-branch needs while the\n\
         \x20                       rows it lays out are being accepted (1..16, default 8, never\n\
         \x20                       above --draft-lookup-branch-min). A request whose output\n\
         \x20                       copies its prompt moves to this threshold; one whose lookup\n\
         \x20                       rows fail goes back to the strict one\n\
         \x20 --draft-lookup-branch-rows <L>  Most lookup rows --draft-lookup-branch lays out at\n\
         \x20                       a cut chain (default 0: as many as the step has rows)\n\
         \x20 --draft-gate-fresh <0|1>  Experiment, with --draft-gate-width: launch a step only\n\
         \x20                       after the step before it completed, so its width follows\n\
         \x20                       that step's own report (default 0: two launches in flight,\n\
         \x20                       the width follows the report one step older)\n\
         \x20 --draft-lookup-check  Debug, with --draft-lookup-match or --draft-lookup-branch:\n\
         \x20                       after every step the host recomputes the lookup rows and\n\
         \x20                       the valid rows from the request's tokens and fails the\n\
         \x20                       request when the card's differ (one launch in flight)\n\
         \x20 --width-sweep         Measurement: every request runs once per fixed verify width of\n\
         \x20                       --draft-k, then once with the width policy (compare the\n\
         \x20                       policy against the best fixed width per prompt)\n\
         \x20 --gdn-fast-rows <0|1> Checkpoint form of --gdn-verify: run the rows with the kernel\n\
         \x20                       build that takes its per-row gate scalars as vector loads\n\
         \x20                       (bit-identical; default, or GAUDIUM_GDN_FAST_ROWS: on when that\n\
         \x20                       kernel and the step glue library are in the kernels directory)\n\
         \x20 --mtp-gate            Opt-in Qwen4-MoE DFlash2 gate (or GAUDIUM_MTP_GATE=1): run a\n\
         \x20                       1-row native MTP head alongside DFlash2 and verify wide when MTP\n\
         \x20                       agrees with DFlash2's first draft, narrow when it disagrees\n\
         \x20 --k0-pipeline <0|1>   K=0 requests whose tokens the card picks (greedy, or sampled\n\
         \x20                       with the on-card sampler) decode enqueue-ahead: the next step\n\
         \x20                       is queued while the current one runs, its token fed back on\n\
         \x20                       the card (default 1, or GAUDIUM_K0_PIPELINE; same recipes and\n\
         \x20                       tokens as 0, without the host round trip per token)\n\
         \x20 --k0-hold <n>         Tokens a sampled or MoE request of that loop produces before a\n\
         \x20                       step is queued behind another (default 64, or GAUDIUM_K0_HOLD):\n\
         \x20                       a shorter answer ends with no queued step to wait for. Greedy\n\
         \x20                       requests of the dense models queue ahead from their first step\n\
         \x20 --gdn-verify <m>      Gated DeltaNet state across the verify rows of a speculative\n\
         \x20                       step (dspine / dflash2 / mtp chains; or GAUDIUM_GDN_VERIFY):\n\
         \x20                       checkpoint (default: one state checkpoint per row) or replay\n\
         \x20                       (no checkpoints: the next step re-applies the accepted rows'\n\
         \x20                       updates); both are token-identical to K=0. mme: the rows read\n\
         \x20                       the state through MME GEMMs and commit in one closed form:\n\
         \x20                       faster per row, NOT token-identical (another fp32 summation\n\
         \x20                       order: a stream may fork at a near-tie; check with --compare-k0)\n\
         \x20 --oracle-file <p>     Known continuation token IDs (with --spec oracle; repeatable,\n\
         \x20                       one per request in order)\n\
         \x20 --oracle-corrupt <csv> Generated-token indices whose oracle draft is made wrong\n\
         \x20                       (applies to the --oracle-file options that follow it; with\n\
         \x20                       --tree the leaf of that depth carries the true token)\n\
         \x20 --cache-dir <dir>     Recipe cache directory (or GAUDIUM_RECIPE_CACHE)\n\
         \x20 --no-cache            Disable on-disk compiled recipe cache\n\
         \x20 --build-cache         Compile every recipe an engine load with these options uses\n\
         \x20                       into the recipe cache, print the exact HBM plan and exit,\n\
         \x20                       WITHOUT opening the card (runs beside a process that owns it).\n\
         \x20                       A prompt's last prefill tile is padded to a ladder width (8,\n\
         \x20                       16, 32, 64, 128, 192, 256, 384, 512 ... rows; near the context's\n\
         \x20                       end it splits into such pieces), and the build compiles every\n\
         \x20                       width at every chunk count, so a text prompt of any length\n\
         \x20                       compiles nothing on first use (Qwen3, dense Qwen3.5 / 3.8\n\
         \x20                       hybrids, Qwen3.5 / 3.6 mixture-of-experts, Inkling 2, Gemma 4;\n\
         \x20                       calibration loads run unpadded tails). Gemma 4: also the decode\n\
         \x20                       steps of every context bucket and what the given images launch\n\
         \x20                       (image tiles and image sizes); it plans the widest prefill tile\n\
         \x20 --build-cache-chunks <csv>  With --build-cache on a single-stream mixture-of-experts\n\
         \x20                       --generate load with --spec: compile the speculative step\n\
         \x20                       recipes of exactly these KV chunk counts (ceil(position /\n\
         \x20                       4096)) instead of all of them (use --serve --build-cache to\n\
         \x20                       precompile --parallel lane recipes); routed-form steps take\n\
         \x20                       tens of seconds each\n\
         \x20 --precision <p>       Weight precision: auto (default: FP8 for a checkpoint of FP8 codes,\n\
         \x20                       else BF16), bf16 (an FP8 checkpoint is dequantised at load), fp8\n\
         \x20                       (a BF16 checkpoint, Gemma 4 and Qwen4-MoE included, is quantised\n\
         \x20                       at load per output channel, and so is a GGUF model of any tensor\n\
         \x20                       type, decoded first. Needs the model's activation scales: a\n\
         \x20                       Direct engine whose model has none yet measures them at its\n\
         \x20                       first start, one extra BF16 load that is made only once and\n\
         \x20                       kept beside the model, or name a table with --fp8-act.\n\
         \x20                       FP8 is a precision of its own: its K=0 stream is not the BF16 one).\n\
         \x20                       fp8 covers every matrix of the layers; of Qwen4 it covers the\n\
         \x20                       routed experts only, the rest stays BF16 and the table is\n\
         \x20                       optional (also called hybrid-moe-fp8 or moe-fp8, which Inkling 2\n\
         \x20                       takes too; not with --fp8-calibrate), and fp8-all covers every\n\
         \x20                       matrix of its layers. The embedding, the output layer and the\n\
         \x20                       norms stay BF16. Or\n\
         \x20                       lbf16 (opt-in lossless BF16 weight compression, 1-lane Direct\n\
         \x20                       Muse Glimmer only: ~10.9 GiB less card memory, bit-exact BF16\n\
         \x20                       tokens, 0.73-0.77x decode and 0.71-0.83x prefill speed of raw\n\
         \x20                       BF16, cached under <model>-gaudium-pc/lbf16; refused elsewhere).\n\
         \x20                       A Gemma 4 model given --fp8-act runs FP8 under auto\n\
         \x20 --ple-tier <SPEC>       Qwen4 PLE storage: auto, hbm, ram, nvme or a comma-separated\n\
         \x20                       split such as hbm:20%,ram:50%,nvme or ram:16g,nvme. On Direct\n\
         \x20                       Qwen4, auto/ram/nvme load in the background after ready with\n\
         \x20                       parallel disk reads for uncached rows; HBM tiers are refused.\n\
         \x20 --lm-head <p>         Readout-matrix (lm_head) precision: bf16 (default), fp8 (opt-in:\n\
         \x20                       fp8_143 codes with one power-of-two scale per vocabulary row, read\n\
         \x20                       by an FP8 GEMM: half the matrix's HBM and bytes read per step) or\n\
         \x20                       fp8-amax (the same, each row scaled by its own amax / 240). For an\n\
         \x20                       untied dense or mixture-of-experts Qwen3-family or Qwen4-MoE model\n\
         \x20                       running FP8 weights or hybrid-moe-fp8; any other load is refused\n\
         \x20                       with the reason. The cast scale of the final-norm rows is derived\n\
         \x20                       from the norm's weight (no calibration). A precision of its own:\n\
         \x20                       its K=0 stream is not the BF16 head's, and it is the reference of\n\
         \x20                       its speculation. A DSpine drafter keeps a BF16 copy of the matrix\n\
         \x20                       for its base scores\n\
         \x20 --fp8-act <file>      FP8 activation-scale table (or GAUDIUM_FP8_ACT; default:\n\
         \x20                       <model_dir>-gaudium-pc/act_scales_lc.txt)\n\
         \x20 --fp8-cache <dir>     Cache directory for the quantised FP8 matrices (or GAUDIUM_FP8_CACHE)\n\
         \x20                       Direct Muse Glimmer and Gemma 4 keep those of each\n\
         \x20                       checkpoint in a folder of its own there\n\
         \x20 --kv-cache <d>        K/V cache: bf16 (default), fp8 (FP8 q / K / V / P, half the K/V\n\
         \x20                       bytes), or k8v4 (opt-in calibration-free FP8-K + Walsh-Hadamard\n\
         \x20                       packed INT4-V with per-64-group BF16 scales, 392 B/pos/head). Dense\n\
         \x20                       Qwen3.5 / 3.8 hybrids, K=0, DSpine or DFlash2; its K=0 stream is the\n\
         \x20                       reference of its speculation; prefill runs 256-row tiles.\n\
         \x20                       A Direct Qwen3 or Qwen3.8 owner takes fp8 from 8192 positions,\n\
         \x20                       without a table, and keeps its 512-row prompt tiles. With\n\
         \x20                       FP8 weights its default is bf16-fp8: BF16 keys and FP8 values.\n\
         \x20                       Qwen3.6 with experts and Qwen4 Direct take bf16-fp8 where it\n\
         \x20                       is given, and no fp8\n\
         \x20                       Gemma 4 Direct takes fp8 for its global layers, without a table;\n\
         \x20                       its sliding rings stay BF16\n\
         \x20                       Muse Glimmer Direct keeps BF16 keys and takes bf16 or, with\n\
         \x20                       FP8 weights, bf16-fp8, its default there\n\
         \x20 --indexer-cache <d>   Sparse-attention indexer key cache (NemoChonk Direct): fp8\n\
         \x20                       (default, group-128) or bf16\n\
         \x20 --kv-scales <file>    K/V calibration table path for --kv-cache fp8, or 'auto' to force\n\
         \x20                       calibration-free analytical Cauchy-Schwarz V bounds (default:\n\
         \x20                       <model_dir>-gaudium-pc/kv_scales.txt if present, else analytical)\n\
         \x20 --rope-scaling <s>    Positions past the context the model was trained on: auto\n\
         \x20                       (default) runs a request that fits that context with the model's\n\
         \x20                       own positions and a longer one with the YaRN extension its model\n\
         \x20                       card gives (Qwen3: 4 x 32,768; Qwen3.5 / 3.6 / 3.8: 4 x 262,144),\n\
         \x20                       when --max-ctx allows more than the model's own context; off\n\
         \x20                       keeps the model's own positions and its own context; yarn runs\n\
         \x20                       every request extended, yarn:FACTOR with a factor of your own\n\
         \x20                       (yarn:2 suits texts of about twice the trained context). Qwen3,\n\
         \x20                       Qwen3.5, Qwen3.6 and Qwen3.8 models\n\
         \x20 --moe-form <f>        MoE expert execution: auto (default: routed on Inkling 2 and\n\
         \x20                       Qwen4-MoE when the geometry fits, else dense), dense (one\n\
         \x20                       masked wide MLP per layer) or routed (only the selected experts\n\
         \x20                       are read; its own token stream)\n\
         \x20 --moe-cache-mb <MB>   Routed experts (with --moe-form routed): at most MB MiB of HBM,\n\
         \x20                       the prefill's staging included (0 = off, the default)\n\
         \x20 --moe-cache-host-mb <MB>  Host memory the spilled experts may take (default: no cap;\n\
         \x20                       fewer layers spill when it is lower)\n\
         \x20 --moe-cache-tier <t>  Where the experts past --moe-cache-mb are kept: packed = on the\n\
         \x20                       card as the FP8 checkpoint's own codes, expanded as a pass\n\
         \x20                       routes to them (about half the HBM per layer); hot = packed,\n\
         \x20                       and what the cap leaves keeps experts expanded between passes\n\
         \x20                       (packed, where that is too little for a pass); packed-slots =\n\
         \x20                       every layer packed, the codes in host memory and the ones in\n\
         \x20                       use in HBM slots; slots = BF16 experts in host memory, copied\n\
         \x20                       into HBM slots when a step routes to them; auto (default) =\n\
         \x20                       the first of hot, packed-slots and slots that the cap and\n\
         \x20                       the checkpoint allow\n\
         \x20 --request-reset <m>   Device state zeroed before each request: auto (default: the\n\
         \x20                       DeltaNet start state; KV rows past the cursor are masked),\n\
         \x20                       dirty (also the KV rows earlier requests wrote) or full\n\
         \x20                       (or GAUDIUM_REQUEST_RESET; same output in every mode)\n\
         \x20 --prefix-cache <N>    Prefix reuse between the requests of one run (default: 0 = off,\n\
         \x20                       every request prefills its whole prompt): keep the recurrent\n\
         \x20                       state at N positions of the previous prompt (see --prefix-cache\n\
         \x20                       under Server options)\n\
         \x20 --prefill <k=v,..>    Prefill levers of the Qwen engines (default: all on): tile=N rows\n\
         \x20                       per tile (multiple of 64 up to 512; 0 = the widest that fits),\n\
         \x20                       mme=0|1 DeltaNet recurrence as chunked MME GEMMs, rows=0|1|2 its\n\
         \x20                       prep / norm kernels, fastexp=0|1 fast-exp tile softmax, groups=N\n\
         \x20                       attention chunk groups, s16=0|1|2 half-width attention core (BF16\n\
         \x20                       scores; 2: + FP8 P; default 2 with dense FP8 weights, else 0: it\n\
         \x20                       changes the prefill numerics), wave=0|1 full tiles two in flight\n\
         \x20                       (the halves of two tiles' layers share a launch so the MME and\n\
         \x20                       the TPCs overlap; same nodes, same output; needs the mme and\n\
         \x20                       fastexp forms), plain = every lever off, stats /\n\
         \x20                       profile = print the tile loop's host split / per-recipe times,\n\
         \x20                       halfprobe=N = measurement: after the last request, time whole\n\
         \x20                       tile layers, their halves and two halves in one recipe over N\n\
         \x20                       launches each (with --build-cache: compile them without the\n\
         \x20                       card and the recipe cache, for the compiler's own dumps)\n\
         \x20 --dump-tokens         Print generated token IDs to stderr\n\
         \x20 --force-tokens-file <p> Teacher-force this reference stream (comma/whitespace token IDs)\n\
         \x20                       and report every position where greedy K=0 disagrees, with logits,\n\
         \x20                       and, greedy, the forced tokens' NLL / perplexity (full-row softmax).\n\
         \x20                       It belongs to the first prompt and runs past EOS; the prompts\n\
         \x20                       after it generate freely.\n\
         \x20                       Given several times: the n-th belongs to the n-th request, which\n\
         \x20                       runs for its length; '-' leaves a request free, '@<n>' forces the\n\
         \x20                       reply request n (from 0) got earlier in the run. Requests count\n\
         \x20                       from the first prompt, then the token-ID ones, then the text ones\n\
         \x20 --score-rows <file>   Write the full logits row of every position a --force-tokens-file\n\
         \x20                       forces to a new file, one after another as little-endian BF16:\n\
         \x20                       tools/quality/rows.py compares two such files (KL divergence,\n\
         \x20                       top token, margins). About 0.5 MB a position at 248,320 tokens\n\
         \x20 --dump-logprobs <n>   With --force-tokens-file: print each forced token's log-probability\n\
         \x20                       and the <n> likeliest tokens of its row (0 to 20) to stderr, to\n\
         \x20                       compare two runs along one stream row by row. Requests that\n\
         \x20                       generate freely print none and keep their speed\n\
         \x20 --verbose             Print HBM, recipe compile, and timing diagnostics\n\
         \n\
         FP8 calibration options (prefill only, BF16 graphs; writes `<site> <k> <amax> <rms>` lines\n\
         and a `# texts:` line that says how the prompts were framed; without any prompt it reads\n\
         nine built-in texts: prose, code and short requests in five languages):\n\
         \x20 --model <dir>         Model directory (or GAUDIUM_MODEL)\n\
         \x20 --kernels <dir>       Built TPC-C kernels & glue dir (or GAUDIUM_KERNELS)\n\
         \x20 --prompt-ids-file <p> Calibration prompt as token IDs (repeatable)\n\
         \x20 --prompt-file <path>  Calibration prompt as text (repeatable), read as a\n\
         \x20                       conversation in the model's chat template: a user message,\n\
         \x20                       the model's answer and another user message (an embedding\n\
         \x20                       model: as an embedding request carries it)\n\
         \x20 --out <file>          Table to write (default: <model_dir>-gaudium-pc/act_scales_lc.txt)\n\
         \x20 --max-ctx <N>         Context capacity, multiple of 4096 (default and least: what the\n\
         \x20                       longest prompt needs, with the engine's reserve)\n\
         \x20 --cache-dir <dir>     Recipe cache directory (or GAUDIUM_RECIPE_CACHE)\n\
         \x20 --no-cache            Disable on-disk compiled recipe cache\n\
         \x20 --mg-direct <H6>      Calibrate Muse-Glimmer-1.5-30B on its Direct-SCAL engine: BF16\n\
         \x20                       16-row passes, every layer's operands read back (no recipes)\n\
         \x20 --g4-direct <H6>      Calibrate a Gemma 4 text checkpoint on its Direct-SCAL engine\n\
         \x20                       (no recipes; the table serves both engines)\n\
         \x20 --q3-direct <H6>      Calibrate Qwen3.8-27B, Qwen3.6-35B-A3B or Qwen3-8B on its\n\
         \x20                       Direct-SCAL engine: the ordinary BF16 prompt programs, the\n\
         \x20                       same operands read back\n\
         \x20 --q4-direct <H6>      Calibrate Qwen4-35B-A3B on its Direct-SCAL engine in the same\n\
         \x20                       way. The table has no sites of the routed experts (`me`),\n\
         \x20                       which scale their rows as they run there\n\
         \x20 --check <table>       Measure only: how many values of the prompts each scale of this\n\
         \x20                       table would clip. Fails when one clips or a site has no scale.\n\
         \x20                       (Without it the table at --out, where there is one, is held\n\
         \x20                       against the prompts before it is replaced.)\n\
         \x20 --verbose             Print HBM, recipe compile, and per-site diagnostics\n\
         \n\
         K/V calibration options (prefill only, BF16 caches; writes `layer <l> k <amax..> v <amax..>`\n\
         lines, the largest |K| and |V| per kv head; FP8 K/V takes its V multipliers from them):\n\
         \x20 --model <dir>         Model directory (or GAUDIUM_MODEL)\n\
         \x20 --kernels <dir>       Built TPC-C kernels & glue dir (or GAUDIUM_KERNELS)\n\
         \x20 --prompt-ids-file <p> Calibration prompt as token IDs (repeatable)\n\
         \x20 --prompt-file <path>  Calibration prompt as text (repeatable), read as a\n\
         \x20                       conversation in the model's chat template: a user message,\n\
         \x20                       the model's answer and another user message\n\
         \x20 --out <file>          Table to write (default: <model_dir>-gaudium-pc/kv_scales.txt)\n\
         \x20 --max-ctx <N>         Context capacity, multiple of 4096 (default and least: what the\n\
         \x20                       longest prompt needs, with the engine's reserve)\n\
         \x20 --precision <p>       Weight precision of the measuring load, as the served one: auto\n\
         \x20                       (default), bf16, fp8 or fp8-all (every matrix of Qwen4)\n\
         \x20 --fp8-act <file>      FP8 activation-scale table of an fp8 load\n\
         \x20 --fp8-cache <dir>     Cache directory for the quantised FP8 matrices\n\
         \x20 --cache-dir <dir>     Recipe cache directory (or GAUDIUM_RECIPE_CACHE)\n\
         \x20 --no-cache            Disable on-disk compiled recipe cache\n\
         \x20 --verbose             Print HBM, recipe compile, and per-layer diagnostics\n\
         \n\
         Cache trim options (--trim-cache; an entry is a <name>-<hash>.recipe file and its .sha256\n\
         sidecar, removed together; every other file in the directory is left alone and not counted;\n\
         each cache hit sets the sidecar's modification time, so recency needs no access times):\n\
         \x20 --cache-dir <dir>     Recipe cache directory (or GAUDIUM_RECIPE_CACHE)\n\
         \x20 --cache-max-gb <N>    Budget: GiB of cache entries left afterwards (decimals allowed;\n\
         \x20                       0 = every entry outside the keep window)\n\
         \x20 --cache-keep-days <D> Entries used within D days stay even over the budget (default: 1;\n\
         \x20                       an entry dated ahead of the clock counts as just used)\n\
         \x20 --dry-run             Print what would be freed, remove nothing\n\
         \n\
         Certificate options (--make-cert <dir>: writes ca.crt and ca.key, the authority, when the\n\
         directory has neither of them, and server.crt (the chain) and server.key, signed by it; the\n\
         keys get mode 0600 and no file is replaced without --cert-overwrite; prints the SHA-256\n\
         fingerprints and how to trust ca.crt on each kind of device; docs/mcp-proxy-https.md):\n\
         \x20 --cert-names <list>   Names and addresses the Web UI is opened by, comma separated\n\
         \x20                       (repeatable): host names (gaudium.lan) and IPv4 or IPv6 addresses.\n\
         \x20                       localhost, 127.0.0.1 and ::1 are always added. Default: this\n\
         \x20                       machine's host name and the address of its default route. A new\n\
         \x20                       authority may sign only for these names (and names under them),\n\
         \x20                       loopback and local-network addresses\n\
         \x20 --cert-days <N>       Days the server certificate is valid (default and most: 825, the\n\
         \x20                       longest Apple's systems accept; never past the end of the\n\
         \x20                       authority, which is valid for 10 years)\n\
         \x20 --cert-overwrite      Replace the server certificate and key that are there (a new name\n\
         \x20                       or address, or a renewal). The authority is never replaced: for a\n\
         \x20                       name it does not cover, move ca.crt and ca.key away to make a new\n\
         \x20                       one, and trust it again on each device\n\
         \n\
         Vision suite options (a row = one model and one method of the suite file; per row the\n\
         text request, every image case and the text request again, greedy and seeded sampled,\n\
         each checked for token identity to its K=0 reference, a right answer, and the text\n\
         request after the images giving the fresh engine's tokens; exit status 0 = all passed):\n\
         \x20 --models <dir>        Directory of the suite's relative model names and of {{models}}\n\
         \x20 --kernels <dir>       Built TPC-C kernels & glue dir (or GAUDIUM_KERNELS)\n\
         \x20 --cache-dir <dir>     Recipe cache directory (or GAUDIUM_RECIPE_CACHE)\n\
         \x20 --out <dir>           Prompts, each row's command line and logs, report.json\n\
         \x20                       (default: a new directory under the system temp directory)\n\
         \x20 --only <row>          Run only this model, or model/method (repeatable)\n\
         \x20 --build-cache         Compile every selected row's recipes into the recipe cache\n\
         \x20                       without the card (--build-cache rows) instead of running them\n\
         \x20 -- <options>          Further --generate options for every row\n\
         \n\
         Embed options (gaudium --embed ...; standalone single-batch embeddings to stdout):\n\
         \x20 --model <dir|gguf>    Model directory or GGUF file (or GAUDIUM_MODEL)\n\
         \x20 --kernels <dir>       Built TPC-C kernels & glue dir (or GAUDIUM_KERNELS)\n\
         \x20 --embed [<text>]      Select standalone embedding mode; optional inline text input\n\
         \x20                       (repeatable to batch multiple inputs in one invocation)\n\
         \x20 --max-ctx <N>         Maximum sequence context capacity (default: 4096)\n\
         \x20 --embed-batch <N>     Packed sequence batch budget in tokens (default: 512; 64..=4096)\n\
         \x20                       With --q3-direct texts are packed into tiles of up to 512\n\
         \x20                       tokens, and a longer text is read alone.\n\
         \x20 --q3-direct <H6>      Embed on Direct-SCAL: a Qwen3-8B embedding checkpoint (or a\n\
         \x20                       Qwen3-8B one, used for its last hidden state), with\n\
         \x20                       --max-ctx a multiple of 4096 up to 262144.\n\
         \x20 --precision <p>       Weights with --q3-direct: bf16, or fp8 with the activation\n\
         \x20                       table that --fp8-calibrate --q3-direct writes\n\
         \x20 --fp8-act <file>      That table (or GAUDIUM_FP8_ACT; default:\n\
         \x20                       <model_dir>-gaudium-pc/act_scales_lc.txt)\n\
         \x20 --fp8-cache <dir>     Cache directory for the quantised FP8 matrices (or GAUDIUM_FP8_CACHE)\n\
         \x20 --pooling <p>         Pooling override: last, mean, or cls (default: checkpoint)\n\
         \x20 --cache-dir <dir>     Recipe cache directory (or GAUDIUM_RECIPE_CACHE)\n\
         \x20 --no-cache            Disable on-disk compiled recipe cache\n\
         \x20 --build-cache         Compile embedding recipes into cache without opening the card\n\
         \x20 --mock-engine         Run without Gaudi 2 hardware (host test engine)\n\
         \x20 --verbose             Print HBM, recipe compile, and batch timing diagnostics"
    );
}
