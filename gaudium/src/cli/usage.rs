//! CLI task help and the full operator reference.

pub(super) fn print_usage() {
    print!(
        "Gaudium — Intel Gaudi 2 inference\n\
         \n\
         Usage: gaudium [global options] <command> [options]\n\
         \x20 run      Generate text from a local checkpoint\n\
         \x20 serve    Start the HTTP API and Web UI\n\
         \x20 embed    Compute embeddings and print JSON\n\
         \x20 inspect  Inspect a checkpoint on the host\n\
         \n\
         Run gaudium <command> --help for options and defaults.\n\
         Use --help-all for all flags, environment variables and operator tools.\n\
         Use --version to print the version. With no arguments, run the core self-check.\n"
    );
}

pub(super) fn command_help(selector: &str) -> fn() {
    match selector {
        "--generate" => print_run,
        "--serve" => print_serve,
        "--embed" => print_embed,
        "--inspect-model" => print_inspect,
        _ => print_operator_reference,
    }
}

fn print_run() {
    print!(
        "Usage: gaudium run --model <checkpoint> [options]\n\
         \n\
         \x20 --model <path>      Checkpoint directory (GAUDIUM_MODEL)\n\
         \x20 --kernels <dir>     Built kernels (GAUDIUM_KERNELS)\n\
         \x20 --h6 <file>         Direct coefficient file (GAUDIUM_H6)\n\
         \x20 --prompt <text>     Text input (default: \"The capital of France is\")\n\
         \x20 --prompt-file <file>  Read prompt text from a file\n\
         \x20 --chat              Apply the checkpoint's chat format\n\
         \x20 --system <text>     System message with --chat\n\
         \x20 --max-new <N>       Reply limit (default: 64 tokens)\n\
         \x20 --max-ctx <N>       Context capacity (default: 4096 tokens)\n\
         \x20 --temperature <F>   Sampling temperature (default: 0, greedy)\n\
         \x20 --precision <p>     Model-specific weight format (default: auto)\n\
         \n\
         The checkpoint selects its Direct engine.\n\
         Legacy spelling: --generate. See gaudium --help-all for backend and model options.\n"
    );
}

fn print_serve() {
    print!(
        "Usage: gaudium serve --model <id>=<checkpoint> [options]\n\
         \n\
         \x20 --model <path|id=path>  Checkpoint, optionally named (repeat for more aliases)\n\
         \x20 --kernels <dir>         Built kernels (GAUDIUM_KERNELS)\n\
         \x20 --h6 <file>             Direct coefficient file for every alias (GAUDIUM_H6)\n\
         \x20 --host <addr>           Bind address (GAUDIUM_SERVE_HOST, default 0.0.0.0)\n\
         \x20 --port <N>              HTTP port (GAUDIUM_SERVE_PORT, default 8090)\n\
         \x20 --max-ctx <N>           Default context capacity (4096 tokens)\n\
         \x20 --model-ctx <id>=<N>    Override context for one alias\n\
         \x20 --parallel <N|id=N>     Lanes globally or per alias (default: 1)\n\
         \x20 --precision <id>=<p>    Weight format for one alias (default: auto)\n\
         \x20 --ui-dir <dir>          Web UI directory (GAUDIUM_UI_DIR, default ./ui if present)\n\
         \n\
         Each checkpoint selects its Direct engine.\n\
         Legacy spelling: --serve. See gaudium --help-all for backend and operator options.\n"
    );
}

fn print_embed() {
    print!(
        "Usage: gaudium embed --model <checkpoint> --prompt <text> [options]\n\
         \n\
         \x20 --model <path>      Embedding checkpoint (GAUDIUM_MODEL)\n\
         \x20 --kernels <dir>     Built kernels (GAUDIUM_KERNELS)\n\
         \x20 --h6 <file>         Direct coefficient file (GAUDIUM_H6)\n\
         \x20 --prompt <text>     Input text (repeat to batch several inputs)\n\
         \x20 --max-ctx <N>       Context capacity (default: 4096 tokens)\n\
         \x20 --embed-batch <N>   Packed token budget (default: 512)\n\
         \x20 --pooling <p>       last, mean or cls (default: checkpoint setting)\n\
         \n\
         Legacy spelling: --embed [<text>]. See gaudium --help-all for backend options.\n"
    );
}

fn print_inspect() {
    print!(
        "Usage: gaudium inspect <checkpoint>\n\
         \n\
         Print checkpoint metadata and tensor details on the host. Accepts a Safetensors\n\
         checkpoint directory, a GGUF file or a shard of a split GGUF checkpoint.\n\
         \n\
         Legacy spelling: --inspect-model <checkpoint>.\n"
    );
}

pub(super) fn print_reference() {
    print_usage();
    for print_help in [print_run, print_serve, print_embed, print_inspect] {
        println!();
        print_help();
    }
    println!();
    print_operator_reference();
}

pub(super) fn print_operator_reference() {
    let store_n = gaudium::server::DEFAULT_RESPONSE_STORE_ENTRIES;
    let store_mb = gaudium::server::DEFAULT_RESPONSE_STORE_MIB;
    print!(
        "Gaudium — Intel Gaudi 2 Inference Engine (RustyBends v1)\n\
         \n\
         Usage:\n\
         \x20 gaudium                                   Run verified-core self-check\n\
         \x20 gaudium --inspect-model <dir|file.gguf>   Validate config.json & Safetensors, or a GGUF\n\
         \x20                                           model (a .gguf file, any shard of a split one,\n\
         \x20                                           or a directory of them without config.json):\n\
         \x20                                           metadata, tensors and weights per type\n\
         \x20 gaudium --compare-weights <A> <B> [<part>...]\n\
         \x20                                           Compare two weight sources of one model tensor by\n\
         \x20                                           tensor (a checkpoint directory; a GGUF file, under\n\
         \x20                                           the checkpoint's names for Qwen3.5 / 3.8): values\n\
         \x20                                           that differ, max and relative RMS difference (B\n\
         \x20                                           the reference), and tensors one side lacks.\n\
         \x20                                           <part>: compare only the tensors whose names\n\
         \x20                                           contain it. Exit 0 identical, 2 different. Host only\n\
         \x20 gaudium --tokenize <model_dir> <text>     Encode & round-trip decode via tokenizer.json\n\
         \x20                                           (or a GGUF model's tokenizer metadata)\n\
         \x20 gaudium --detokenize <model_dir> <ids>   Text of comma-separated token ids\n\
         \x20 gaudium --hpu-smoke                       Run live Gaudi 2 BF16 add smoke test\n\
         \x20 gaudium --doctor                          Check Gaudi 2 host readiness without opening the\n\
         \x20                                           card (kernel >= 6.8 iommu=pt, wedged D-state\n\
         \x20                                           /dev/accel/accel* holders, /dev/infiniband/uverbs*\n\
         \x20                                           accessibility, NIC pcs_link_toggles, and host\n\
         \x20                                           sysctl/THP summary; respects --no-comm-layer).\n\
         \x20                                           Exit 0 clean, 2 warnings, 1 blocked\n\
         \x20 gaudium --no-comm-layer --nic-firmware <image> --nic-selftest\n\
         \x20                                           Check the engine's firmware on the card's NIC\n\
         \x20                                           cores against the engine's own model of it, at\n\
         \x20                                           the shapes of a real model (opens the card; no\n\
         \x20                                           model is loaded; docs/nic-cores.md)\n\
         \x20 gaudium --mme-firmware <image> --mme-selftest\n\
         \x20                                           Check external MME Engine ARC firmware\n\
         \x20                                           (G2CF_MME_INDIRECT_V1) on ARC31 and ARC32:\n\
         \x20                                           MODE_PASSTHROUGH, MODE_INDEXED weight address\n\
         \x20                                           patching, MODE_ROUTED + 0xFFFF NULL_DESC skip,\n\
         \x20                                           and clean restore (opens the card; no model is\n\
         \x20                                           loaded)\n\
         \x20 gaudium --q4-direct-w12 <capture>       Replay a Qwen4 BF16 layer-0 projection on\n\
         \x20                                           stock SCAL with SRAM and HBM weights.\n\
         \x20                                           Requires Linux x86-64, an exclusive lease,\n\
         \x20                                           GAUDI_CARD_OWNER, GAUDI_CARDLOCK_DIR and the\n\
         \x20                                           pinned full-sram.json SCAL_CFG_OVERRIDE_PATH.\n\
         \x20 gaudium --q4-direct-experts <capture> <kernels>\n\
         \x20                                           Replay BF16 experts through the layer 0 sum.\n\
         \x20                                           Requires a new capture, pinned kernels\n\
         \x20                                           and the same lease and SCAL setup as above.\n\
         \x20 gaudium --q4-direct-dag <capture> <kernels>\n\
         \x20                                           Compare one resident expert graph with four\n\
         \x20                                           stages using the same BF16 expert capture.\n\
         \x20 gaudium --q4-nic-profile stage <mme-image> <nic-image> <new-dir>\n\
         \x20                         preflight <dir> | preflight-lanes | probe <dir> <H6>\n\
         \x20                       Stage a private stock-scheduler profile or verify its\n\
         \x20                       process-local SCAL settings offline. preflight-lanes\n\
         \x20                       checks the firmware several Qwen4 lanes would open with\n\
         \x20                       when no --q4-direct-nic is given. Only probe opens\n\
         \x20                       the leased card for NIC discovery and segmented HBM.\n\
         \x20 gaudium --q4-v5-experts <hbm|sram> <capture> <kernels>\n\
         \x20                                           Check one BF16 expert layer and its sum on\n\
         \x20                                           the separate V5 scheduler. Requires a lease,\n\
         \x20                                           combined.json and the matching four-image\n\
         \x20                                           V5 Compact or V5 SRAM B set. Never uses G2R1.\n\
         \x20 gaudium --q4-v5-readout <capture> <model> <kernels>\n\
         \x20                                           Verify full BF16 output rows and greedy IDs\n\
         \x20                                           with a separate V5 Compact lease and the\n\
         \x20                                           same checkpoint as --q4-save-readout.\n\
         \x20 gaudium --q4-direct-hot <capture> <model>\n\
         \x20                                           Check Qwen4 projections and attention from\n\
         \x20                                           a capture with the same checkpoint and lease.\n\
         \x20 gaudium --q4-direct-hc <capture> <model> <kernels> <H6>\n\
         \x20                                           Replay BF16 hyper-connections with a private\n\
         \x20                                           H6 table under a separate stock SCAL lease.\n\
         \x20 GAUDIUM_Q4_CAPTURE_HOT                   Private BF16 rows, KV and FP32 attention data\n\
         \x20                                           for --q4-direct-hot or --q4-direct-hc.\n\
         \x20 GAUDIUM_Q4_CAPTURE_W12                   New private file for a Qwen4-35B-A3B BF16\n\
         \x20                                           --generate run with Wave MME and no draft.\n\
         \x20                                           Contains weights and prompt-derived data.\n\
         \x20 gaudium --probe-copy [GiB]                Measure copies between the card and host memory\n\
         \x20                                           (both directions, through the pinned transfer ring\n\
         \x20                                           the host-RAM prefix cache uses; opens the card;\n\
         \x20                                           default: 2 GiB of device memory)\n\
         \x20 gaudium --probe-park-copy [GiB]           Check and measure copies inside device memory\n\
         \x20                                           (ordinary device-to-device copies and, with\n\
         \x20                                           --no-comm-layer first, the idle network DMA\n\
         \x20                                           engines that --prefix-park-copy edma uses; every\n\
         \x20                                           copy is read back and compared; opens the card;\n\
         \x20                                           default: 4 GiB of device memory)\n\
         \x20 gaudium --apply-template <model_dir> <request.json|->\n\
         \x20                                           Print the prompt a chat request renders to with\n\
         \x20                                           the model's own chat template (host only; a GGUF\n\
         \x20                                           model: its tokenizer.chat_template)\n\
         \x20 gaudium --generate-image --model <pipeline> --prompt <text> --output <new.png>\n\
         \x20                       Experimental Qwen-Image 2.1 / Turbo on stock Direct-SCAL.\n\
         \x20                       --precision auto|bf16|fp8, --size WIDTHxHEIGHT (1024x1024),\n\
         \x20                       --steps N (base 40, Turbo 8), --seed N (0), --rgba for alpha.\n\
         \x20                       FP8 saves memory. In a 512x512 Turbo test it was slower\n\
         \x20                       than BF16 and less faithful to the reference image.\n\
         \x20                       Repeat --image <file> to edit PNG, JPEG or WebP references.\n\
         \x20                       CLI and HTTP edits scale each input to the output area,\n\
         \x20                       keeping its aspect ratio on a 32-pixel grid. The reference\n\
         \x20                       area stays within 65,536 to 1,048,576 pixels per input.\n\
         \x20                       --kernels <dir> runs flow on card. Omit for host reference.\n\
         \x20                       One lane uses matrix attention for BF16 and FP8 where grids fit.\n\
         \x20                       GAUDIUM_IMAGE_F32_ATTENTION=1 keeps F32 attention instead.\n\
         \x20                       GAUDIUM_IMAGE_REPLAY=0 disables single-lane program reuse\n\
         \x20                       and packs FP8 scales in separate allocations.\n\
         \x20                       --image-latents <new.f32> saves final HWC (64 channels),\n\
         \x20                       little-endian, before VAE scaling. Single renders only.\n\
         \x20                       --rapid-image flow|vae|both screens a candidate against the\n\
         \x20                       control on one load with fresh conditioning. Requires --kernels.\n\
         \x20                       Edits require --kernels <dir> and GAUDIUM_H6 (coefficients).\n\
         \x20                       --serve --model <id>=<pipeline> --precision <id>=bf16|fp8\n\
         \x20                       serves image aliases with --parallel 1 to 16 (kernels above 1).\n\
         \x20                       GAUDIUM_IMAGE_PAIR_QKV=1 batches query, key and value\n\
         \x20                       projections across two image lanes (default off).\n\
         \x20                       GAUDIUM_IMAGE_PAIR_MLP=1 pairs compatible transformer\n\
         \x20                       MLPs on multiple lanes (default off). See docs/qwen-image.md.\n\
         \x20 Direct execution (Linux x86-64)\n\
         \x20   Generation, serving, embeddings and FP8 calibration select the Direct owner\n\
         \x20   from checkpoint metadata. Name the kernel objects with --kernels DIR or\n\
         \x20   GAUDIUM_KERNELS. Pass --h6 FILE or set GAUDIUM_H6 for the coefficient file.\n\
         \x20   A family selector such as --g4-direct FILE remains a compatible override.\n\
         \x20   The server assigns each text alias separately. An explicit family must match.\n\
         \x20   Use checkpoint directories for inference. GGUF remains available to inspect\n\
         \x20   and tokenize. Direct GGUF loading and Qwen checkpoint MTP are pending.\n\
         \n\
         \x20 gaudium --generate [options]              Run live Gaudi 2 LLM generation\n\
         \x20 gaudium --build-cache [generate options]  Compile every recipe of that configuration into\n\
         \x20                                           the recipe cache and print its exact HBM plan,\n\
         \x20                                           without opening the card (every engine with an\n\
         \x20                                           off-card build; others say so)\n\
         \x20 gaudium --serve [options]                 Start OpenAI HTTP/SSE + Gaudium Web UI server\n\
         \x20 gaudium --embed [options]                 Compute embeddings on Gaudi 2 (JSON output)\n\
         \x20 gaudium --fp8-calibrate [options]         Measure a model's FP8 activation scales (BF16 graphs)\n\
         \x20 gaudium --fp8-keep <what> <table> <new>   Copy an activation table so that an FP8 load keeps\n\
         \x20                       some matrices in BF16 (host only). <what> is a list like\n\
         \x20                       core,me:0-3: kinds of matrices, each with an optional range of\n\
         \x20                       layers. h: attention inputs, core: attention output, h2: the\n\
         \x20                       feed-forward block or shared expert, me: routed experts. Direct\n\
         \x20                       Qwen4 takes them all, Direct Gemma 4 h, core and h2 (core in\n\
         \x20                       its global layers together), dense Direct Qwen3 h2. A load\n\
         \x20                       refuses a table with a kind it cannot keep\n\
         \x20 gaudium --kv-calibrate                    Pending on Direct. No scale table is written.\n\
         \x20 gaudium --vision-suite <suite.json> [options] [-- <generate options>]\n\
         \x20                                           Vision regression suite: every model and\n\
         \x20                                           speculative method of the suite file with its\n\
         \x20                                           fixed images (gaudium/tests/vision_suite), one\n\
         \x20                                           --generate process per row, one after another\n\
         \x20                                           (this process never opens the card). Each row\n\
         \x20                                           restages the selected MME and NIC firmware\n\
         \x20                                           and rechecks it on live runs. Pass Qwen4-only\n\
         \x20                                           options only to a Qwen4 subset (--only).\n\
         \x20 gaudium --trim-cache --cache-max-gb <N> [options]\n\
         \x20                                           Remove the least recently used recipes of the\n\
         \x20                                           recipe cache until it fits N GiB (host only;\n\
         \x20                                           safe beside a server using the directory)\n\
         \x20 gaudium --make-cert <dir> [options]       Make the server's HTTPS certificate (host only): a\n\
         \x20                                           local certificate authority, made once and trusted\n\
         \x20                                           once on each device, and a server certificate\n\
         \x20                                           signed by it, for --tls-cert and --tls-key\n\
         \x20 gaudium --fp8-pack --model <dir> --fp8-cache <dir>\n\
         \x20                                           Quantise a Gemma 4 or Qwen4-MoE BF16 checkpoint's\n\
         \x20                                           matrices into an FP8 cache directory (host only, no card)\n\
         \x20 gaudium --help | -h                       Print the command overview\n\
         \x20 gaudium --help-all                        Print this full reference\n\
         \x20 gaudium --version | -V                    Print the version (and the commit of a release build)\n\
         \n\
         Options for every mode (first, before the mode, in any order:\n\
         gaudium --no-comm-layer --flight-recorder fr.bin --serve ...):\n\
         \x20 --no-comm-layer       Start the SynapseAI runtime without its collective-communication\n\
         \x20                       (multi-card) layer, which Gaudium does not use, so the device\n\
         \x20                       memory that layer holds is free for the model. Sets\n\
         \x20                       ENABLE_EXPERIMENTAL_FLAGS=true and INIT_HCCL_ON_ACQUIRE=false in\n\
         \x20                       the process environment before the runtime is loaded and says so\n\
         \x20                       in the start log; values already there are replaced and the log\n\
         \x20                       names them. Opt-in (default: the layer starts and the environment\n\
         \x20                       is left as it is). Processes the engine starts (--vision-suite\n\
         \x20                       rows) inherit the setting\n\
         \x20 --load-threads <n>    Threads that read and convert the weights of a Direct model\n\
         \x20                       while they are uploaded, 1 to 256 (default: the cores this\n\
         \x20                       process may use less one, at most 32). Each takes up to 16 MiB of\n\
         \x20                       host memory. Overrides GAUDIUM_LOAD_THREADS for the command\n\
         \x20                       and its Direct load workers\n\
         \x20 --busy-wait <us>      Opt-in (default: 0, off). The stream and event waits of a step\n\
         \x20                       first poll the runtime's query call, which reads the counter\n\
         \x20                       the driver maps into the process and never sleeps, for up to\n\
         \x20                       <us> microseconds (at most 250000), then calls the blocking wait\n\
         \x20                       as without the option. The blocking wait returns at once when\n\
         \x20                       the work has finished and alone reports a stalled, failed or\n\
         \x20                       reset device; tokens stay as they are. The waiting thread keeps\n\
         \x20                       one host core busy while it polls, and a budget shorter than a\n\
         \x20                       decode step gains nothing. The runtime writes two error lines\n\
         \x20                       to its own log for every poll that finds the work unfinished:\n\
         \x20                       start the engine with LOG_LEVEL_SYN_API=5 and\n\
         \x20                       LOG_LEVEL_SYN_STREAM=5 in its environment (the runtime then\n\
         \x20                       logs only critical lines of these two components), or the\n\
         \x20                       option makes decode slower. Measured with that: 0.4 to 1.3 %\n\
         \x20                       more tokens per second on Qwen4-35B-A3B, 0.3 % on the plain\n\
         \x20                       K = 0 loop of Qwen3.8-27B, nothing on its enqueue-ahead and\n\
         \x20                       speculative loops (docs/measurements/busy-wait/). Teardown\n\
         \x20                       drains, transfer-ring drops and MoE expert-slot waits always\n\
         \x20                       block\n\
         \x20 --flight-recorder <file>\n\
         \x20                       Diagnostic, opt-in (default: off). While the card is open, one\n\
         \x20                       engine thread maps the compute sync manager's objects read-only\n\
         \x20                       and writes every change of the runtime's launch counters (the\n\
         \x20                       per-engine signals of each launch, completion slots, launch\n\
         \x20                       counters) to a ring in <file>, a file-backed mapping that\n\
         \x20                       survives a kill, a crash or a hang. It never writes to the\n\
         \x20                       device and makes no runtime call; tokens and speed stay as they\n\
         \x20                       are. The header says whether it stopped in order. A later\n\
         \x20                       device open in the same process (a server loading again)\n\
         \x20                       continues the same file and ring. With --vision-suite each\n\
         \x20                       row's process records to flight-recorder.bin in its row\n\
         \x20                       directory instead.\n\
         \x20                       Read the file with tools/flight_recorder.py (see\n\
         \x20                       docs/flight-recorder.md)\n\
         \x20 --flight-recorder-sleep-us <N>\n\
         \x20                       Microseconds the recorder sleeps between polling passes\n\
         \x20                       (default: 200; 0 polls without a pause and keeps one host core\n\
         \x20                       busy; at most 1000000)\n\
         \x20 --flight-recorder-mib <N>\n\
         \x20                       Size of the record ring in MiB, 16 bytes per record (default:\n\
         \x20                       256; from 1 to 16384); the oldest records are overwritten. The\n\
         \x20                       file's whole size is reserved on disk at the start; without the\n\
         \x20                       room the recorder stays off and the engine runs on\n\
         \x20 --flight-recorder-nic Opt-in (default: off; needs --nic-firmware). NIC core ARC 47\n\
         \x20                       follows the counters of the compute sync manager's 16 signal\n\
         \x20                       sets about every 3 us (it only reads them) and keeps one record\n\
         \x20                       per launch: start, last progress, reset, the highest MME / TPC /\n\
         \x20                       EDMA counts and a time every 64 MME signals. The engine reads the\n\
         \x20                       records every 5 ms into the launch waterfall, which the Web UI\n\
         \x20                       draws and GET /gaudium/waterfall serves. Without it,\n\
         \x20                       --flight-recorder <file> feeds the same waterfall from the host's\n\
         \x20                       own reads (coarser). Tokens and speed stay as they are\n\
         \x20                       (docs/flight-recorder.md)\n\
         \x20 --check-placement <dir>\n\
         \x20                       Diagnostic, opt-in (default: off). Has the graph compiler write\n\
         \x20                       its record of every graph it compiles into <dir> (sets\n\
         \x20                       DUMP_POST_GRAPHS=<dir> in the process environment), compiles\n\
         \x20                       every recipe (the recipe cache is not read; it is still\n\
         \x20                       written) and refuses a recipe whose compiler workspace tensors\n\
         \x20                       share a byte with a kept tensor (a K/V cache, a ring). The\n\
         \x20                       record of a recipe that passes is deleted, a refused one's\n\
         \x20                       stays. Works with --build-cache (no card); the records are\n\
         \x20                       large (megabytes per recipe)\n\
         \x20 --nic-firmware <image>\n\
         \x20                       Opt-in (default: the card's stock NIC firmware). Loads the\n\
         \x20                       engine's own firmware (firmware/nic-core, built separately) on\n\
         \x20                       the card's NIC cores for this process, for the features that\n\
         \x20                       compute on those idle cores. Needs --no-comm-layer (the\n\
         \x20                       communication layer waits for the stock NIC firmware). The image\n\
         \x20                       is checked (size, container, the engine's tag and interface\n\
         \x20                       version) and refused otherwise. Nothing installed is written:\n\
         \x20                       the engine links the stock images and copies <image> into a\n\
         \x20                       private directory, puts it first in HABANA_SCAL_BIN_PATH, and\n\
         \x20                       appends the NIC cluster's image name to the runtime\n\
         \x20                       configuration patch SCAL_CFG_OVERRIDE_PATH names (keeping the\n\
         \x20                       operations already in it; a patch that already changes that\n\
         \x20                       cluster is refused). The stock images are taken from\n\
         \x20                       ENGINES_FW_RELEASE_BUILD, else /opt/habanalabs/engines_fw. The\n\
         \x20                       next process without the flag gets the stock firmware again.\n\
         \x20                       Tokens and speed stay as they are (docs/nic-cores.md)\n\
         \x20 --mme-firmware <image>\n\
         \x20                       Opt-in (default: the card's stock eng_mme_cmpt firmware). Loads\n\
         \x20                       external MME Engine ARC firmware implementing G2CF_MME_INDIRECT_V1\n\
         \x20                       on ARC31 (DCORE0_MME_0) and ARC32 (DCORE2_MME_0) for this process.\n\
         \x20                       The image is checked (294,956-byte engine container, all-zero\n\
         \x20                       DCCM, valid HBM reset vector, G2M1 magic) and refused otherwise.\n\
         \x20                       Nothing installed is written: <image> is copied as eng_g2cf_mme.bin\n\
         \x20                       beside links to stock images in a private directory prepended to\n\
         \x20                       HABANA_SCAL_BIN_PATH, and three RFC 6902 operations for\n\
         \x20                       /gaudi2/cores/engine_clusters/1 are appended to\n\
         \x20                       SCAL_CFG_OVERRIDE_PATH (composes cleanly with --nic-firmware and\n\
         \x20                       existing pool patches; conflicting edits on that cluster are\n\
         \x20                       refused). Both live cores must verify before any model loads.\n\
         \x20                       Starts in MODE_PASSTHROUGH and restores MODE_PASSTHROUGH\n\
         \x20                       on device teardown. On eligible BF16 and FP8 Qwen4-MoE models\n\
         \x20                       (when libgaudium_mme.so is present and max decode batch <= 64),\n\
         \x20                       requires CAP_WAIT_VIRT_TPC_SOB (refusing older images lacking\n\
         \x20                       it) and enables Wave MME routed-MoE scheduling for decode (K=0,\n\
         \x20                       batched, and speculative steps) and prefill tiles (BF16 T <= 64,\n\
         \x20                       FP8 / hybrid-moe-fp8 T <= 2048); wider BF16 prefill stays on moe_bf16\n\
         \x20 --mme-buckets-v2      Experimental Qwen4-35B-A3B variable-height Wave MME decode for\n\
         \x20                       2 through 16 rows. Requires --mme-firmware. The authenticated\n\
         \x20                       V2 image and both live cores must support CAP_INDIRECT_V2.\n\
         \x20                       Compact runs accept pinned Compact and Reports images with\n\
         \x20                       matching live capabilities on both cores. Wave uses MMIO on\n\
         \x20                       both images. V1 images and prefill keep V1 routing.\n\
         \x20                       With --serve, applies only to Qwen4-35B-A3B models. At least\n\
         \x20                       one must be configured. Other families keep their usual path.\n\
         \x20                       Models on Direct run in workers of their own and ignore it.\n\
         \x20 --observatory         Before --serve, publish a bounded Direct step stream to the\n\
         \x20                       status API at /gaudium/observatory and /ui/observatory.html.\n\
         \x20                       Use one NIC ARC for all layers. Requires the observer image in each\n\
         \x20                       Direct profile. See docs/observatory.md. Off by default.\n\
         \x20 --observatory-report <file|-> [layer]\n\
         \x20                       Summarize a Direct trace, JSON export or stream page as JSON.\n\
         \x20                       Accepts stdin (-) and an optional zero-based layer. No device.\n\
         \x20 --observatory-trace <file>\n\
         \x20                       Before --generate, write the same Direct records as JSON Lines to\n\
         \x20                       a new private file. Includes routes or sampled activation peaks.\n\
         \x20                       Requires --direct-nic or the Qwen4 token plan with --q4-direct-nic.\n\
         \x20 --context-radar       Off by default. On Wave, use --nic-firmware. On Direct, use\n\
         \x20                       --direct-nic or --q4-direct-nic. One NIC core keeps\n\
         \x20                       a summary of every chunk of the context (the summed keys of one\n\
         \x20                       attention layer) and, for each decode step, scores the step's\n\
         \x20                       queries against every summary. A request that asks\n\
         \x20                       (\"gaudium_insight\": true, as the Web UI does) gets the scores on\n\
         \x20                       its stream; the Web UI draws them as a minimap of the context.\n\
         \x20                       The scores are a similarity of the queries to each chunk as a\n\
         \x20                       whole, not the model's attention. Engines whose step taps are\n\
         \x20                       described (Qwen3 and Qwen3.5 dense and MoE, Qwen4-MoE, Gemma 4,\n\
         \x20                       Inkling 2): every decode loop of one\n\
         \x20                       stream (greedy, sampled, on-card sampler, pipelined, every\n\
         \x20                       drafter's verify, trees, prompt lookup) and, with --parallel\n\
         \x20                       above 1, the lanes' batched steps (K=0, every drafter, the\n\
         \x20                       single-row steps near a lane's end), each lane with its own\n\
         \x20                       share of the summaries and its own readouts. BF16 and FP8\n\
         \x20                       K/V. A model that cannot take it is refused, or, on a server of\n\
         \x20                       several models, loaded with the radar off (/props and the Web\n\
         \x20                       UI say why). The attention layer's query block gets three more\n\
         \x20                       buffers that the steps write in turn; tokens and speed stay as\n\
         \x20                       they are. Qwen4-MoE's steps and the batched lane steps of Gemma\n\
         \x20                       4 and Inkling 2 keep a tapped tensor in a buffer of its own\n\
         \x20                       (other recipes, same tokens); the other single-stream graphs do\n\
         \x20                       not change (docs/context-radar.md)\n\
         \x20 --context-radar-layer <l>\n\
         \x20                       The full-attention layer whose keys and queries the radar reads\n\
         \x20                       (on Inkling 2: a global application of the looped trunk;\n\
         \x20                       default: the one nearest to four fifths of the depth)\n\
         \x20 --mind-reader [auto | <probes file> | <model id>=auto | <model id>=<probes file>]\n\
         \x20                       Off by default. On Wave, use --nic-firmware. On Direct, use\n\
         \x20                       --direct-nic or --q4-direct-nic. One NIC core runs\n\
         \x20                       the file's linear probes on the hidden state of every generated\n\
         \x20                       token (the output rows of the layer the file names). A request\n\
         \x20                       that asks (\"gaudium_insight\": true) gets the values on its\n\
         \x20                       stream; the Web UI shows them token by token beside the reply.\n\
         \x20                       The file comes from tools/nic_insight/train_probes.py and carries\n\
         \x20                       each probe's held-out accuracy: a probe is a trained guess about\n\
         \x20                       the model's state, not a view into it. Same loads as\n\
         \x20                       --context-radar (a model that cannot take it, or one the probes\n\
         \x20                       are not for, is handled the same way; graphs as for\n\
         \x20                       --context-radar), tokens and speed stay as they are. A plain file is\n\
         \x20                       for every model it was made for; <model id>=<file>\n\
         \x20                       (repeatable, one per id) gives a model probes of its own, and a\n\
         \x20                       model with neither has the mind reader off (/props says why).\n\
         \x20                       A one-lane Direct model that the plain file does not fit, or\n\
         \x20                       that it was not calibrated for, runs as with auto. With no file, or with\n\
         \x20                       auto, a Direct model makes its own probes the first time\n\
         \x20                       gaudium --serve loads it (at most 160 built-in prompts and\n\
         \x20                       300 s, before the load is ready; never inside a request) and\n\
         \x20                       keeps them in <model dir>-gaudium-pc/probes.json, keyed on the\n\
         \x20                       checkpoint and precision. --generate reads that file and makes\n\
         \x20                       none (docs/mind-reader.md)\n\
         \x20 --allow-runtime-patch <file> | <model id>=<file>\n\
         \x20                       Register a named live weight patch for --serve (repeatable;\n\
         \x20                       Direct models and Gemma 4 BF16). POST /gaudium/patch while\n\
         \x20                       idle and resident to select, adjust or undo. A Direct model is\n\
         \x20                       loaded again for each change and loses its kept prompts.\n\
         \x20                       See docs/steering.md.\n\
         \x20 --weight-patch <file> | <model id>=<file>\n\
         \x20                       Apply gaudium-patch-1 weights before packing or FP8 conversion.\n\
         \x20                       BF16 Safetensors tensors of Direct models and of Gemma 4. A\n\
         \x20                       Direct load writes the edited tensors to the --cache-dir, or\n\
         \x20                       the temporary folder, while it runs. One default file, optional\n\
         \x20                       per-model overrides with --serve. See docs/steering.md.\n\
         \x20 --steer <patch file> | <model id>=<patch file>\n\
         \x20                       Opt-in (default: off; needs --nic-firmware). Activation steering\n\
         \x20                       from a patch file (format gaudium-patch-1): per layer one\n\
         \x20                       direction of the hidden state. NIC core ARC 48 reads how far\n\
         \x20                       every generated token's hidden rows point along each direction\n\
         \x20                       (the output rows of up to 16 layers), runs the file's dose rule\n\
         \x20                       on the trigger layer's readings (fire above a threshold, ramp,\n\
         \x20                       hold, release) and keeps each lane's dose in a small control\n\
         \x20                       table in device memory, for the projection\n\
         \x20                       h' = h - dose * (h . r) * r. Steering starts off: it is turned\n\
         \x20                       on, set to the rule (\"auto\") or to a fixed dose (\"manual\"),\n\
         \x20                       and turned off again without a reload, for the server by\n\
         \x20                       POST /gaudium/patch {{\"enabled\", \"mode\", \"alpha\", \"model\"?}} and\n\
         \x20                       for one request by its \"gaudium_steer\" field (refused on a\n\
         \x20                       model without steering; a request with its own \"gaudium_steer\"\n\
         \x20                       keeps that setting until it ends, and live POST /gaudium/patch\n\
         \x20                       updates affect only requests that did not name one). A request\n\
         \x20                       that asks (\"gaudium_insight\": true) gets the readings and doses\n\
         \x20                       on its stream; the Web UI shows them as a layer-by-token map\n\
         \x20                       with the control beside it. Gemma 4 and Muse Glimmer Direct\n\
         \x20                       apply the dose (text prompts; same tokens with a drafter): a\n\
         \x20                       kernel projects the trigger layer's output rows, prompt and\n\
         \x20                       reply, with the lane's dose read from device memory at every\n\
         \x20                       launch; mode auto decides at the\n\
         \x20                       prompt's last token. At dose 0 the tokens are those of a run\n\
         \x20                       without the flag. The other families read and report only\n\
         \x20                       (same loads and graphs as --mind-reader) and their tokens stay\n\
         \x20                       as they are; /props says which per model\n\
         \x20                       (insight.steer.apply). A plain file is for\n\
         \x20                       every model; <model id>=<file> (repeatable, one per id) gives a\n\
         \x20                       model a patch of its own, and a model with neither is served\n\
         \x20                       without steering (docs/steering.md)\n\
         \x20 --tap-capture <dir>   A tool for choosing layers and training probes (default: off;\n\
         \x20                       needs no firmware): the host reads the tensors named by\n\
         \x20                       --tap-capture-tensors back after every decode step and writes\n\
         \x20                       the accepted rows to <dir>/taps.bin, with each request's prompt\n\
         \x20                       and, for a captured query block, its layer's keys\n\
         \x20                       (tools/nic_insight/taps.py reads the file). A process that\n\
         \x20                       loads an engine again (a server after an idle release or with\n\
         \x20                       another model) writes taps-2.bin, taps-3.bin, ... and leaves\n\
         \x20                       the earlier files as they are. One lane (--parallel 1). Slows\n\
         \x20                       decode\n\
         \x20 --tap-capture-tensors <a,b,..>\n\
         \x20                       The step tensors to capture, each by the model's own name:\n\
         \x20                       L<l>_out (the output rows of layer l; on Qwen4-MoE L<l>_R_out,\n\
         \x20                       the layer's residual) and L<l>_qb (the query block of attention\n\
         \x20                       layer l); on Inkling 2, A<a>_out and A<a>_qb (application a of\n\
         \x20                       the looped trunk)\n\
         \x20 --circuit-breaker     Opt-in watchdog (default: off). Ends a request whose logits hold a\n\
         \x20                       NaN or an infinity, or whose reply has fallen into a repetition\n\
         \x20                       loop, with an error (\"circuit breaker: ...\"). Without nudges it\n\
         \x20                       only watches: tokens and every decode loop stay as they are. The\n\
         \x20                       loop detector runs on the host on every reply token; the logits\n\
         \x20                       the host reads (sampled on the host, penalised) are checked\n\
         \x20                       before their token is taken. Qwen3, Qwen4-MoE, Gemma 4 and\n\
         \x20                       Inkling 2 engines, one request at a time and in lanes; other\n\
         \x20                       engines say at load that they are not watched\n\
         \x20                       (docs/circuit-breaker.md)\n\
         \x20 --circuit-breaker-nic Also scan the hidden state the head reads (the last layer's\n\
         \x20                       output) of every decode step for NaNs and infinities on NIC core\n\
         \x20                       ARC 68 (needs --nic-firmware; same loads as --mind-reader). The\n\
         \x20                       decode loop never waits for the core: a trip ends the request at\n\
         \x20                       the next token\n\
         \x20 --circuit-breaker-repeat <N>\n\
         \x20                       Periods a repetition loop repeats before it trips (default: 8;\n\
         \x20                       0 turns loop detection off; at most 1024)\n\
         \x20 --circuit-breaker-span <N>\n\
         \x20                       Tokens a repetition loop spans at least before it trips\n\
         \x20                       (default: 128; at most 1048576)\n\
         \x20 --circuit-breaker-nudges <N>\n\
         \x20                       Nudges a loop gets before the request ends (default: 0). A nudge\n\
         \x20                       samples the following steps hotter (temperature +0.25 per nudge,\n\
         \x20                       at most 2; a penalised request also gets +0.15 repetition\n\
         \x20                       penalty). Changes tokens. With nudges, requests decode in the\n\
         \x20                       plain loop (no pipelined greedy loop, no speculative decoding),\n\
         \x20                       which the start log says; with the on-card sampler, and in a\n\
         \x20                       lane (--parallel above 1), a nudge cannot change the sampling\n\
         \x20                       and only delays the end\n\
         \x20 --circuit-breaker-snapshot <file>\n\
         \x20                       Append one JSON line per trip or nudge to <file>\n\
         \x20 --prefix-park-gb <GiB|id=GiB>\n\
         \x20                       Prefix parking, opt-in (default: off). An engine with one lane,\n\
         \x20                       and several lanes of a Direct engine, keep up to <GiB> of\n\
         \x20                       device memory for prompts another\n\
         \x20                       conversation pushed off a lane: before a request overwrites\n\
         \x20                       the rows of the prompt the card holds, they are copied into a\n\
         \x20                       parking slot on the card, with the recurrent state and the\n\
         \x20                       drafter's context, and a later request of that conversation gets\n\
         \x20                       them copied back, not restored from host memory (--cache-ram) or\n\
         \x20                       prefilled again. The answer is the one a full prefill gives.\n\
         \x20                       id=GiB sets it for one model (given again for another); a plain\n\
         \x20                       value is for every model without its own. The value is a\n\
         \x20                       ceiling: parking is planned after the context and everything\n\
         \x20                       else and takes what is left (the start log says how many slots\n\
         \x20                       a load got). When not even one slot fits, nothing is parked and\n\
         \x20                       the log says why with the numbers: a context is never refused\n\
         \x20                       for parking. More than 0, at most 64. Needs prefix reuse\n\
         \x20                       (--prefix-cache); off for an engine with several lanes. Parks on\n\
         \x20                       the Qwen3 / Qwen3.5 / Qwen3.8 graph engine, Muse Glimmer Direct,\n\
         \x20                       Gemma 4 Direct and Qwen4 Direct (whole 4,096-row chunks) and\n\
         \x20                       Qwen3 / Qwen3.8 Direct above 4,096 positions (16,384-row\n\
         \x20                       chunks); the Direct engines copy by eDMA programs prepared\n\
         \x20                       at load (see docs/prefix-park.md). Direct NemoChonk does not\n\
         \x20                       park yet and refuses the option when served alone\n\
         \x20 --prefix-park-rows <N|id=N>\n\
         \x20                       Rows of a prompt one parking slot holds (default: 4096; from 1\n\
         \x20                       to 1048576); id=N for one model, as --prefix-park-gb. A longer\n\
         \x20                       prompt is parked up to its last kept position inside that; needs\n\
         \x20 --prefix-park-gb for the same model\n\
         \x20 --prefix-park-copy <d2d|edma>\n\
         \x20                       How parked rows are copied on the card (default: d2d, the\n\
         \x20                       runtime's device-to-device copies). edma: the card's idle\n\
         \x20                       network DMA engines, several times faster; experimental, used\n\
         \x20                       only with --no-comm-layer and after trial copies at load were\n\
         \x20                       read back right, else the load says why and copies by d2d;\n\
         \x20                       the Direct engines always copy by their own eDMA programs;\n\
         \x20                       needs --prefix-park-gb\n\
         \x20 --prompt-store <dir>  For tests of long contexts, opt-in (default: off): a request\n\
         \x20                       whose prompt starts like one saved in <dir> (absolute; made\n\
         \x20                       for its user only) copies that part from disk and reads only\n\
         \x20                       the rest, in any later process. Direct Qwen3/3.6/3.8 with a\n\
         \x20                       context above 4,096, Direct Muse Glimmer, Direct Gemma 4,\n\
         \x20                       Direct Inkling 2, block-verifier Direct Qwen4 and Direct\n\
         \x20                       NemoChonk support one or several lanes. NemoChonk saves\n\
         \x20                       whole text tiles and stages the full snapshot in host\n\
         \x20                       memory. It requires the same context, stage partition,\n\
         \x20                       layout and indexer format. With --cache-ram off the\n\
         \x20                       staging memory is released after each copy.\n\
         \x20                       A file requires the same build, checkpoint, drafter,\n\
         \x20                       kernels, weight and K/V formats, positions and prompt\n\
         \x20                       tiles. If any checksum fails, the file is skipped and the\n\
         \x20                       prompt is read. A restored prompt skips the code that reads\n\
         \x20                       prompts: never use one to qualify a change of that code (see\n\
         \x20                       docs/prompt-store.md)\n\
         \x20 --prompt-save <last|N>\n\
         \x20                       Also save prompts there: at the last position before the end\n\
         \x20                       the engine can resume from, or at the last one up to row N.\n\
         \x20                       Direct Qwen3.8: 32 KiB a row with FP8 K/V, 64 with BF16\n\
         \x20                       (Qwen3-8B: 144).\n\
         \x20                       Muse Glimmer: 13 KiB. Direct Qwen4: 23 KiB. Direct Gemma 4\n\
         \x20                       12B, BF16 K/V: 16 KiB, and 640 MiB for its sliding windows.\n\
         \x20                       Direct Inkling 2: 32 KiB, and 1.5 GiB for the same.\n\
         \x20                       A prompt is written after its reply, from host memory\n\
         \x20                       (--cache-ram) or while the card is idle; without room, or\n\
         \x20                       when the next request comes first, it is not saved and\n\
         \x20                       /props counts it as skipped. The files hold the prompt and\n\
         \x20                       are readable by their user only; needs --prompt-store\n\
         \x20 --prompt-store-gb <N>  Size limit of that directory (default: 64): the oldest files\n\
         \x20                       make room for a new one. A save also leaves 5 GiB of the disk\n\
         \x20                       free; needs --prompt-store\n\
         \x20 --prompt-store-any-build\n\
         \x20                       Also take files another build of this program wrote, for tests\n\
         \x20                       of what comes after the prompt (default: they are skipped). A\n\
         \x20                       fault in how that build read prompts stays in them; needs\n\
         \x20                       --prompt-store\n\
         \n\
         Serve options:\n\
         \x20 --host <addr>         Bind address (or GAUDIUM_SERVE_HOST; default: 0.0.0.0)\n\
         \x20 --port <N>            Bind port (or GAUDIUM_SERVE_PORT; default: 8090)\n\
         \x20 --model <dir|id=dir>  Model directory (repeatable for multi-model hot-swap); a GGUF\n\
         \x20                       file (or a directory of one GGUF model) serves its own tokenizer,\n\
         \x20                       chat template, context limit and sampling defaults from its metadata\n\
         \x20 --kernels <dir>       Built TPC-C kernels & glue dir (or GAUDIUM_KERNELS)\n\
         \x20 --ui-dir <dir>        Gaudium Web UI bundle directory (or GAUDIUM_UI_DIR)\n\
         \x20 --max-ctx <N>         Context capacity, multiple of 4096 (default: 4096): the total\n\
         \x20                       of a model's --parallel slots, each of which gets an equal\n\
         \x20                       share in whole chunks of 4096 (--max-ctx 1048576 --parallel 4:\n\
         \x20                       262144 per slot); an embedding model's input limit is not split\n\
         \x20 --cache-dir <dir>     Recipe cache directory (or GAUDIUM_RECIPE_CACHE)\n\
         \x20 --no-cache            Disable on-disk compiled recipe cache\n\
         \x20 --cache-max-gb <N>    Trim the recipe cache to N GiB (decimals allowed) in the\n\
         \x20                       background: once the first model load is done (at start with\n\
         \x20                       --lazy), then every --cache-trim-every minutes, least recently\n\
         \x20                       used recipes first (see --trim-cache; default: never trimmed).\n\
         \x20                       Recipes this server has loaded or compiled are never removed\n\
         \x20 --cache-keep-days <D> With --cache-max-gb: recipes used within D days are kept even\n\
         \x20                       over the budget (default: 1; decimals allowed)\n\
         \x20 --cache-trim-every <M> With --cache-max-gb: minutes between trims (default: 60)\n\
         \x20 --profile-steps <A-B[:file]>  Device trace of the batched launches A..B (0-based,\n\
         \x20                       counted from the load) of a model served with --parallel\n\
         \x20                       lanes: prints each launch's split by node family (a slot's\n\
         \x20                       nodes fold together as s#_) and engine; :file also writes the\n\
         \x20                       raw events. Repeatable. The batched recipes compile fresh\n\
         \x20                       (the others load from the recipe cache); a profiled run is\n\
         \x20                       not a timing result\n\
         \x20 --lazy                Start without holding Gaudi 2; load on first chat/start\n\
         \x20 --mock-engine         Test tool, never for serving: every model is served by a\n\
         \x20                       card-free stand-in engine (the card is never opened, nothing\n\
         \x20                       is compiled, no card-lock record is written; no --kernels).\n\
         \x20                       A model needs only its config.json and tokenizer.json (and\n\
         \x20                       its image settings for image input); every request gets a fixed\n\
         \x20                       Markdown reply, after a closing reasoning block when the\n\
         \x20                       prompt opened one, streamed through the real server. A request\n\
         \x20                       that offers tools (Qwen form) gets a call of the first tool, and\n\
         \x20                       the turn after a tool result an answer quoting it.\n\
         \x20                       Sampling settings are accepted, not applied\n\
         \x20 --mock-speed <tok/s>  Tokens a second of --mock-engine replies (default: 60; 1 to\n\
         \x20                       100000); the prefill takes 20 ms + 4000 prompt tokens a second\n\
         \x20 --build-cache         With --serve: prepare recipes for the configured models and\n\
         \x20                       exit, without opening the card or listening. Use the same\n\
         \x20                       model, kernels, context and drafter options as the server.\n\
         \x20 --build-cache-only <id>  The same for one served model id (repeatable)\n\
         \x20 --prepare-recipes <on-demand|eager|idle>\n\
         \x20                       Deferred decode recipes: compile on first use (default),\n\
         \x20                       before the model is marked ready (eager), or one recipe\n\
         \x20                       at a time after three quiet seconds (idle). Eager and idle\n\
         \x20                       require a recipe cache. Work yields at recipe boundaries.\n\
         \x20                       If eager preparation stops early, missing recipes remain\n\
         \x20                       on demand. See docs/reference.md.\n\
         \x20 --idle-park <secs>    Auto-release Gaudi 2 after N seconds idle (0=off, default: 300)\n\
         \x20 --exit-on-card-fault <dir>\n\
         \x20                       When a fault closes the card for good, answer the waiting\n\
         \x20                       requests with the reason, shut down (at most 60 s) and exit\n\
         \x20                       with code 75, so that a service manager starts the server\n\
         \x20                       again. It leaves only once the model's worker has left\n\
         \x20                       the card. <dir> (existing, absolute) keeps the times of these\n\
         \x20                       exits, and of each time a Direct model is loaded again\n\
         \x20                       behind a request that failed on the card. Both count\n\
         \x20                       together: behind two within 30 minutes there is no other,\n\
         \x20                       the server then stays, closed, with its message. An ordinary\n\
         \x20                       stop is unchanged. Off by default: the card stays closed\n\
         \x20                       until the server is restarted, and two loads within 30\n\
         \x20                       minutes count for this process only\n\
         \x20 --stop-limit <secs>   How long the server, asked to stop, waits at most for its\n\
         \x20                       model's worker process to close the card (default: 320; 5 to\n\
         \x20                       86400). GET /health says meanwhile what it waits for. The\n\
         \x20                       stop limit of your service manager must be at least 30 s\n\
         \x20                       longer: many kill the worker once the server has ended, and\n\
         \x20                       a kill with work under way can reset the card. A second stop\n\
         \x20                       signal does not shorten the wait\n\
         \x20 --switch-hold <secs|id=secs>\n\
         \x20                       Minimum seconds a loaded model stays resident before a request for\n\
         \x20                       another model may swap it out (default: 0, off; up to 86400; or\n\
         \x20                       <id>=<secs> for one model). Incoming requests for the resident model\n\
         \x20                       keep running during the hold, waiting streamed requests receive\n\
         \x20                       keep-alives and honor cancellation, and explicit /models/load or\n\
         \x20                       /gaudium/engine actions bypass the hold\n\
         \x20 --prefix-cache <N>    Prefix reuse across requests: a request whose prompt starts like\n\
         \x20                       the one before it prefills only the rest, with the same output\n\
         \x20                       as a whole prefill. N = positions of the previous prompt whose\n\
         \x20                       recurrent state is kept on the card to resume from (default: 8;\n\
         \x20                       0 = off; at most 4096; 0.15 GiB each for a 48-layer DeltaNet\n\
         \x20                       model). The\n\
         \x20                       context is planned first: a load keeps as many as fit beside\n\
         \x20                       it and says so. A request with cache_prompt: false prefills\n\
         \x20                       its whole prompt. Qwen3.5 / Qwen3.8 models (a mixture of\n\
         \x20                       experts with --moe-cache-mb too) without a drafter,\n\
         \x20                       with DSpine, with DFlash2 or with an MTP chain (N positions;\n\
         \x20                       with MTP they stay on the card: no --cache-ram, no\n\
         \x20                       --prefix-park-gb), and Inkling 2 (any N > 0: the rows on the\n\
         \x20                       card\n\
         \x20                       are resumed while the bounded rings still hold what the rest\n\
         \x20                       of the prompt reads, and a copy of the rings taken when each\n\
         \x20                       prompt is in, 0.6 GiB, covers a long generation after it).\n\
         \x20                       Qwen4 Direct aliases keep at most 16: 881 MiB each, or\n\
         \x20                       913 MiB with DFlash2, at 4,096 positions (the recurrent\n\
         \x20                       state with its replay copies and the drafter's context; the\n\
         \x20                       attention rows stay in place). On Qwen4,\n\
         \x20                       Qwen3.8 and Muse Glimmer Direct the context comes first: the\n\
         \x20                       count, given or default, shrinks to what fits beside the\n\
         \x20                       context, down to 0 (logged with the numbers). Direct NemoChonk\n\
         \x20                       (any N > 0) keeps two positions per lane in host memory: the\n\
         \x20                       ends of the first and of the latest prompt it read\n\
         \x20 --cards <PCI,..|id=PCI,..>  The cards of a Direct model by PCI address, 1 to 8. Each\n\
         \x20                       holds the whole model and serves --parallel requests of its\n\
         \x20                       own at the context of one card: more cards take more users,\n\
         \x20                       not a longer context. A request goes to the card with the\n\
         \x20                       fewest, or to the one that holds its chat. On Qwen4, Muse\n\
         \x20                       Glimmer and the Qwen3 family Direct (there in prompt tiles\n\
         \x20                       of 512 rows) with --parallel 1 all cards read a\n\
         \x20                       prompt of 8,192 tokens or more together while no other\n\
         \x20                       request runs, and one of them reads on alone when another\n\
         \x20                       comes. Not yet with more requests a card, images, audio,\n\
         \x20                       steering or readouts, which one card reads as before.\n\
         \x20                       NemoChonk is split over its cards instead. A table in\n\
         \x20                       host memory (--ple-tier) is there once for all cards.\n\
         \x20                       Needs GAUDIUM_CARD_LAUNCH, and does not go with the card\n\
         \x20                       queue, embeddings or DFusion\n\
         \x20 --parallel <N|id=N>   Requests a model runs at once (default: 1; at most 16 for\n\
         \x20                       generation, up to 64 for embedding models and on the Direct\n\
         \x20                       engine; pass <id>=<N> for a\n\
         \x20                       single model on mixed servers): each in a\n\
         \x20                       lane of its own (its own K/V rows, recurrent state and prefix\n\
         \x20                       reuse), the decoding lanes in each compatible group\n\
         \x20                       (speculative verify or K = 0) stepped together in one launch\n\
         \x20                       that reads the weights once. Every stream is token-identical\n\
         \x20                       to the same request run alone. Further requests wait in\n\
         \x20                       arrival order; a request with images runs alone; one with\n\
         \x20                       sampling penalties, logit_bias, structured output or logprobs\n\
         \x20                       decodes in its lane at K = 0 alongside other K = 0 lanes.\n\
         \x20                       The lanes share the\n\
         \x20                       context (--max-ctx / --model-ctx is their total; each lane gets\n\
         \x20                       an equal share in whole chunks of 4096, and a total below 4096\n\
         \x20                       per lane is refused): a load that cannot plan N lanes of their\n\
         \x20                       share is refused with the numbers. A request goes to the\n\
         \x20                       free lane where it takes over the most of its prompt for the\n\
         \x20                       least of another conversation's rows. Dense Qwen3 /\n\
         \x20                       Qwen3.5 / Qwen3.8 models and Qwen3.5-MoE (dense or routed,\n\
         \x20                       uncached or on-card Packed/Hot cache; text or vision) without\n\
         \x20                       a drafter (K = 0), with a DFlash2 drafter or their own MTP\n\
         \x20                       head (plus DSpine on dense models), with verify rows that are\n\
         \x20                       replayed or checkpointed:\n\
         \x20                       lanes take the replay form (no per-row state copies, about\n\
         \x20                       2 GiB less per lane on the 27B) unless GAUDIUM_GDN_VERIFY\n\
         \x20                       names a form. With replay each lane verifies at a width of\n\
         \x20                       its own, the narrowest or the widest --draft-k, chosen every\n\
         \x20                       step from its own acceptance and the measured step times;\n\
         \x20                       with checkpoint every lane steps at the narrowest. Inkling 2\n\
         \x20                       models (dense or routed, text or vision) run parallel lanes at\n\
         \x20                       K = 0 or with batched MTP (--draft-model <id>=mtp). Direct\n\
         \x20                       NemoChonk admits 1 to 16 lanes when memory fits. Other models\n\
         \x20                       are served with one lane (the log says why). /props total_slots\n\
         \x20                       and /slots show the lanes. With --cache-ram, models with a\n\
         \x20                       host-RAM tier (Qwen3/3.5/3.8, and Direct Muse Glimmer,\n\
         \x20                       Gemma 4 and Qwen4) share one host-RAM store across lanes,\n\
         \x20                       while Inkling 2 reuses its on-card prefix rings and\n\
         \x20                       NemoChonk its own two kept positions per lane\n\
         \x20 --max-choices <N>     Choices a chat completion may ask for with n (default: 8; at\n\
         \x20                       most 64); a larger n is refused with a 400. A greedy request\n\
         \x20                       runs once and returns that stream as every choice; sampled\n\
         \x20                       choice i runs with seed + i (mod 2^64) and is token-identical\n\
         \x20                       to the request sent alone with that seed and n = 1. With\n\
         \x20                       --parallel the choices run in lanes beside each other, each\n\
         \x20                       later one copying the prompt's rows up to the last whole\n\
         \x20                       prefill tile from the lane that prefilled it; with one lane\n\
         \x20                       they run one after another, each later one resuming from\n\
         \x20                       the position the lane kept. usage counts the prompt once.\n\
         \x20                       n > 1 with thinking_budget_tokens is refused (400), and the\n\
         \x20                       completion endpoints take n = 1 only\n\
         \x20 --turn-prefill        After a reply, read the opening of the conversation's next\n\
         \x20                       turn ahead (the conversation with the reply, up to where the\n\
         \x20                       next message starts), so the next request resumes after the\n\
         \x20                       previous reply instead of prefilling it again. It starts once\n\
         \x20                       no request has come for half a second, in the lane that holds\n\
         \x20                       the conversation, and a request that arrives stops it behind\n\
         \x20                       the prompt block at work (512 tokens at most on Direct\n\
         \x20                       engines, 1,024 on Gemma 4 and Muse Glimmer). It takes no\n\
         \x20                       memory and no other conversation's rows, and the next\n\
         \x20                       request's output is that of a whole prefill, also in a\n\
         \x20                       conversation with images, videos or audio, which are not\n\
         \x20                       encoded again. It expects a reply back with its\n\
         \x20                       reasoning unless the client sent the earlier ones\n\
         \x20                       without. Not read ahead:\n\
         \x20                       requests with \"cache_prompt\": false, chats whose last\n\
         \x20                       request was steered. A change of the steering throws away\n\
         \x20                       what was read. The turn_prefill object of /props counts the tokens\n\
         \x20                       read, used and thrown away. Engines with prefix reuse;\n\
         \x20                       default: off\n\
         \x20 --cache-ram <GB>      Host memory for prefix reuse when the card no longer holds a\n\
         \x20                       conversation: after another conversation, another model, or\n\
         \x20                       the idle release (--idle-park). What a request could resume\n\
         \x20                       from (K/V rows of the prompt, the state at its kept positions)\n\
         \x20                       is copied to host memory after the response, and copied back\n\
         \x20                       instead of prefilled when that is faster by the engine's own\n\
         \x20                       measured rates; the output is that of a whole prefill. GB may\n\
         \x20                       be a decimal; 0 = off. Default: a quarter of the host memory\n\
         \x20                       available at start (the smallest of what the host and the\n\
         \x20                       control groups above the process have left; version 1 and 2\n\
         \x20                       memory controllers are read). No default is taken, and the\n\
         \x20                       cache is off, when a memory limit of the process cannot be\n\
         \x20                       read: name a budget to turn it on there. Memory is taken as\n\
         \x20                       prefixes are saved and given back when they leave. A full\n\
         \x20                       cache first gives up kept positions, of the conversation\n\
         \x20                       used least recently first, but never its newest one and the\n\
         \x20                       one behind the turn before; then that whole conversation.\n\
         \x20                       /props counts both. A budget that does\n\
         \x20                       not fit in what is available is refused at start with the\n\
         \x20                       numbers. While a model is loaded, 256 MiB of pinned transfer\n\
         \x20                       buffers come on top, and 128 MiB for a moment at each load;\n\
         \x20                       all of it is asked for against what the host has left at that\n\
         \x20                       moment, and an engine that cannot have it serves without the\n\
         \x20                       cache. Direct NemoChonk uses the server store across\n\
         \x20                       loads and streams one stage at a time through existing\n\
         \x20                       transfer buffers. Other Direct models keep their cache\n\
         \x20                       in their worker until unload. Needs\n\
         \x20                       --prefix-cache > 0; about 64 KiB per token and 0.15 GiB per\n\
         \x20                       kept position for a 16-attention-layer, 48-DeltaNet-layer model\n\
         \x20 --response-store <N>  Responses POST /v1/responses keeps in host memory for GET\n\
         \x20                       /v1/responses/{{id}}, its input_items and previous_response_id\n\
         \x20                       (default {store_n}; 0 = off: a request with\n\
         \x20                       previous_response_id is refused). A request with store: false\n\
         \x20                       is never kept, nor one deleted while it is generated (the\n\
         \x20                       DELETE cancels it). When the store is full the oldest responses\n\
         \x20                       leave first; a response larger than the whole store is not kept.\n\
         \x20                       Response ids carry 128 random bits\n\
         \x20 --response-store-mb <MiB>\n\
         \x20                       Bytes the response store may hold, in MiB (default\n\
         \x20                       {store_mb}). Each response is held as serialised JSON (its\n\
         \x20                       response object and its conversation's input items) and\n\
         \x20                       counts those bytes, its id three times and 256 bytes of\n\
         \x20                       overhead. The request contexts of the responses being\n\
         \x20                       generated are counted apart and bounded to this size plus the\n\
         \x20                       256 MiB request limit; a request past that bound gets a 503\n\
         \x20 --queue-config <file> Card-queue settings, re-read on every turn (or GAUDIUM_QUEUE_CONFIG;\n\
         \x20                       default: queue.conf in the parent of GAUDI_LIVE_DIR, the card-lock\n\
         \x20                       state dir). Keys: group_max_wait_min (default 45), group_max_skips\n\
         \x20                       (default 3): a request for the loaded model may run ahead of older\n\
         \x20                       requests until one of them has waited that long or been passed over\n\
         \x20                       that many times (a request a --parallel lane session admits\n\
         \x20                       counts too: the session then lets its lanes drain and hands\n\
         \x20                       the card on)\n\
         \x20 --card-queue <tool>   Join the card queue like any job (docs/card-sharing.md): the\n\
         \x20                       server opens the card only after the queue's tool <tool>\n\
         \x20                       ('<tool> lock' exits 0) granted it, never writes the queue's\n\
         \x20                       holder record itself, gives the card back by the verified\n\
         \x20                       idle rules below, and gives the lock back only once the\n\
         \x20                       card's control node shows no compute context. A request while\n\
         \x20                       the card is elsewhere waits in the queue; /gaudium/engine and\n\
         \x20                       the Web UI show 'waiting for the card, position N, about T s'.\n\
         \x20                       Replaces --idle-park (refused together). Off by default\n\
         \x20 --card-queue-dir <dir> The queue's state directory (default: GAUDI_CARDLOCK_DIR, else\n\
         \x20                       the parent of the directory <tool> lives in)\n\
         \x20 --card-owner <name>   The server's owner name in the queue (default: GAUDI_CARD_OWNER,\n\
         \x20                       else server/gaudium)\n\
         \x20 --card-lease <min>    Minutes each renewal asks for (default 10, at most 10 in the user\n\
         \x20                       and express lanes); renewals, each also a\n\
         \x20                       heartbeat, run every 30 s while the server holds the card\n\
         \x20 --card-lane <lane>    user (default; the queue's priority lane: first in line, never\n\
         \x20                       interrupting the holder), express or normal. user needs a queue\n\
         \x20                       tool whose 'version' is 2 or later; with an older one chats go\n\
         \x20                       in the normal lane\n\
         \x20 --idle-yield <secs>   With --card-queue: give the card to a waiting job after this\n\
         \x20                       many seconds without a request (default 60)\n\
         \x20 --card-fair-wait <secs> Once the oldest waiting job has waited this long, a pause of\n\
         \x20                       --card-fair-pause seconds is enough to yield (default 600; 0 =\n\
         \x20                       off)\n\
         \x20 --card-fair-pause <secs> See --card-fair-wait (default 10)\n\
         \x20 --card-fair-max-wait <secs> Once the oldest waiting job has waited this long, no\n\
         \x20                       request starts until the card has gone back: it goes as soon\n\
         \x20                       as the running ones end, whatever the pause, and the chats\n\
         \x20                       that wait queue again behind that job (default 0 = off)\n\
         \x20 --card-telemetry <src> Card power, temperature and utilization in the readout,\n\
         \x20                       sampled every 2 s off the request path (default off). src:\n\
         \x20                       hlml or hlml:<library> (the vendor management library,\n\
         \x20                       loaded at run time; its utilization is derived from power\n\
         \x20                       and can exceed 100%), or mW:<path> / uW:<path> (a power\n\
         \x20                       sensor file, power only). A failing source shows why in\n\
         \x20                       the readout and is tried again\n\
         \x20 --card-telemetry-device <n> The management library's device index (default 0)\n\
         \x20 --idle-release <secs> With --card-queue: give the card back after this many idle\n\
         \x20                       seconds when nobody waits (default 1800; 0 = keep it). hold\n\
         \x20                       (POST /gaudium/engine) beats every idle rule\n\
         \x20 --draft-model <id=dir> Drafter checkpoint for model <id>: speculative decoding, output\n\
         \x20                       token-identical to K=0 (repeatable, one per model). The kind\n\
         \x20                       follows the directory name: a block drafter when it contains\n\
         \x20                       dflash or is a DFlash2 drafter's GGUF file (7 drafts per\n\
         \x20                       launch; Gemma 4: its whole block or half of it), a model's\n\
         \x20                       own drafter when it ends in -assistant\n\
         \x20                       (4 drafts; alone on one lane of Direct Gemma 4 it\n\
         \x20                       makes 6 or 3), otherwise DSpine. <id>=mtp\n\
         \x20                       drafts with the model's own MTP head (no checkpoint; 4 drafts,\n\
         \x20                       3 in the routed mixture-of-experts form; an Inkling 2 model:\n\
         \x20                       its block drafter, 1 draft in its routed form, 7 dense, as\n\
         \x20                       --spec mtp finds it). Direct NemoChonk uses MTP-3 when the\n\
         \x20                       checkpoint includes it. <id>=off disables drafting for that\n\
         \x20                       alias. Requests may select K=0 with gaudium_method \"0\".\n\
         \x20                       A request with presence / frequency / repetition penalties\n\
         \x20                       or logit_bias, or with structured output, has its tokens\n\
         \x20                       picked on the host from the logits, over every generated\n\
         \x20                       token, reasoning included. It keeps the drafter with\n\
         \x20                       DSpine and DFlash2 chain drafters on Qwen3 / Qwen3.5 /\n\
         \x20                       Qwen3.8 and with Muse Glimmer Direct on its lanes, and\n\
         \x20                       decodes at K=0 elsewhere; the tokens are the same\n\
         \x20                       (docs/server.md). Structured output is chat\n\
         \x20                       response_format json_object / json_schema, function tools\n\
         \x20                       with \"strict\": true, Messages output_config.format and strict\n\
         \x20                       tools, and Responses text.format and strict function tools:\n\
         \x20                       each answer token is masked to what the schema admits; the\n\
         \x20                       reasoning stays free\n\
         \x20 --moe-form <id=f>     Mixture-of-experts model <id>: auto (default: routed for\n\
         \x20                       Inkling 2 and Qwen4-MoE when supported, dense otherwise),\n\
         \x20                       dense or routed (faster decode, its own token stream)\n\
         \x20 --moe-cache-mb <id=MB>  Routed experts of model <id> (with --moe-form <id>=routed): at\n\
         \x20                       most MB MiB of HBM, the prefill's staging included (0 = off);\n\
         \x20                       --moe-cache-tier says where the rest is kept\n\
         \x20 --moe-cache-host-mb <id=MB>  Host memory model <id>'s spilled experts may take\n\
         \x20                       (default: no cap; fewer layers spill when it is lower)\n\
         \x20 --moe-cache-tier <id=t>  Where model <id>'s experts past --moe-cache-mb are kept: auto\n\
         \x20                       (default), hot, packed, packed-slots or slots (see\n\
         \x20                       run --moe-cache-tier)\n\
         \x20 --moe-lanes <id=off|on> Serve mixture-of-experts model <id> with --parallel lanes\n\
         \x20                       (default: on for Qwen3.5-MoE with K=0, its MTP head, or a\n\
         \x20                       DFlash2 drafter, dense or routed, text or vision, and\n\
         \x20                       uncached or on-card Packed/Hot --moe-cache-mb; pass <id>=off\n\
         \x20                       to force one lane).\n\
         \x20                       Host-spilled expert slots stay at one lane. Its batched\n\
         \x20                       steps take minutes each to compile and a load or a\n\
         \x20                       request waits for them: run --serve --build-cache\n\
         \x20                       with the same options first. Several streams gain with K=0\n\
         \x20                       or MTP; with a DFlash2 drafter one lane serves as many tokens\n\
         \x20 --model-ctx <id=N>    Context size for model <id> instead of --max-ctx: the total of\n\
         \x20                       its --parallel slots, as for --max-ctx. A model\n\
         \x20                       whose context no load can run is refused at the start, with\n\
         \x20                       the numbers: the server serves its other models and answers\n\
         \x20                       requests for this one with the reason, and does not start if\n\
         \x20                       no model is left (a Qwen4-MoE model: one past what its block selection\n\
         \x20                       ranks, or whose memory plan for the served lanes, counted with\n\
         \x20                       the workspace of its recipes already in the recipe cache, is\n\
         \x20                       larger than the card's HBM); the exact plan is checked at load\n\
         \x20 --embeddings          Force embedding mode for checkpoints without auto-detected\n\
         \x20                       embedding metadata (POST /v1/embeddings and /embeddings).\n\
         \x20                       A model with a vision tower on a Direct engine also takes\n\
         \x20                       objects in \"input\" ({{\"text\", \"image\", \"video\",\n\
         \x20                       \"instruction\"}}), or one chat conversation in \"messages\"\n\
         \x20                       instead of \"input\"\n\
         \x20 --embed-batch <N|id=N> Packed token batch budget for embedding models (default: 512;\n\
         \x20                       64 to 4096, aligned up to 64; zero persistent KV cache when\n\
         \x20                       --max-ctx <= --embed-batch; supports <id>=<N>)\n\
         \x20 --pooling <p|id=p>    Pooling strategy override for embedding models: last, mean, or\n\
         \x20                       cls (default: checkpoint metadata; supports <id>=<p>)\n\
         \x20 --effort-levels <id=l,..>  Reasoning-effort levels of model <id> instead of the ones\n\
         \x20                       read from its chat template (each one the template renders\n\
         \x20                       without raising): levels of minimal, low, medium, high,\n\
         \x20                       xhigh, max, or none for no effort setting. /props advertises\n\
         \x20                       them; a request's reasoning_effort goes to the nearest one\n\
         \x20 --precision <id=p>    Weight precision of model <id>: auto (default), bf16, fp8 (a\n\
         \x20                       BF16 checkpoint is quantised at load per output channel; give\n\
         \x20                       its activation-scale table with --fp8-act). fp8 covers every\n\
         \x20                       matrix of the layers; of Qwen4 it covers the routed experts\n\
         \x20                       only, the rest stays BF16 and no table is needed (also\n\
         \x20                       called hybrid-moe-fp8 or moe-fp8, which Inkling 2 takes\n\
         \x20                       too), and fp8-all covers every matrix of its layers. Of\n\
         \x20                       Direct NemoChonk, hybrid-moe-fp8 covers the routed experts\n\
         \x20                       and the drafter's head, and fp8 also the dense blocks, the\n\
         \x20                       shared experts and the recurrent mixers' two wide products;\n\
         \x20                       its attention stays BF16 (see --nemochonk-direct). The\n\
         \x20                       embedding, the output layer and the norms stay BF16. Or\n\
         \x20                       lbf16 (opt-in lossless BF16 compression, 1-lane Direct\n\
         \x20                       Muse Glimmer only: ~10.9 GiB less card memory, bit-exact\n\
         \x20                       tokens, 0.73-0.77x decode and 0.71-0.83x prefill speed of\n\
         \x20                       raw BF16; refused on other routes)\n\
         \x20 --lm-head <id=p>      Readout-matrix (lm_head) precision of model <id>: bf16 (default),\n\
         \x20                       fp8 or fp8-amax (opt-in FP8 codes for an untied Qwen3-family or\n\
         \x20                       Qwen4-MoE model with FP8 weights or hybrid-moe-fp8: half the\n\
         \x20                       matrix's bytes; its K=0 stream is its own and the reference of\n\
         \x20                       its drafter; see --lm-head under generate)\n\
         \x20 --draft-k <N[,N..]>   DSpine drafts verified per launch (default: 7,15 adaptive)\n\
         \x20                       Requires a served DSpine model. MTP, DFlash2 and assistant\n\
         \x20                       models keep their engine defaults on mixed servers.\n\
         \x20                       A request turns drafting off for itself with\n\
         \x20                       \"gaudium_method\":\"0\".\n\
         \x20 --draft-gate <p> / --draft-gate-cut <p> / --draft-block <N> / --draft-lookup <L> /\n\
         \x20 --draft-lookup-match <N> / --draft-lookup-branch <off|cut|root> /\n\
         \x20 --draft-lookup-branch-min <N> / --draft-lookup-branch-low <N> /\n\
         \x20 --draft-full-rows <R> / --draft-share-scratch <0|1>\n\
         \x20                       Experiments, as under --generate, for every model with a\n\
         \x20                       DSpine drafter. A model takes the options it can: the gate\n\
         \x20                       and the lookup branch need a hybrid model, the row limit and\n\
         \x20                       the shared scratch one stream (no --parallel); the others are\n\
         \x20                       dropped for that model. --draft-lookup and\n\
         \x20                       --draft-lookup-match also apply to DFlash2 drafters and\n\
         \x20                       Qwen MTP heads (one stream, when a step of 32 rows has room\n\
         \x20                       for the block and the rows): they get one more step width\n\
         \x20                       that verifies the lookup rows. The output is unchanged.\n\
         \x20                       --draft-lookup <id=L> sets it for one model (0: none, so\n\
         \x20                       that model plans no memory for the wider step)\n\
         \x20 --no-vision           Load no vision tower: every model is served text only. By default\n\
         \x20                       a model whose checkpoint has a vision tower takes images (JPEG,\n\
         \x20                       PNG, GIF, WebP, BMP as data: URLs) and videos (an animated GIF /\n\
         \x20                       WebP, or a list of frames with their rate) in chat requests.\n\
         \x20                       A GGUF model's tower is a projector file (mmproj*.gguf) beside\n\
         \x20                       it (it takes images, no video); with none there it is served\n\
         \x20                       text only.\n\
         \x20                       Drafters that run with image input: DSpine, a Qwen model's\n\
         \x20                       DFlash2 drafter and MTP head (dense or mixture-of-experts),\n\
         \x20                       Inkling 2's own drafter and Gemma 4's -assistant drafter; a\n\
         \x20                       model with another drafter is served text only (Gemma 4 takes\n\
         \x20                       video on Direct-SCAL only)\n\
         \x20 --vision-max-patches <N>  Largest image the vision tower is planned for, in the\n\
         \x20                       model's patches (default: 4096; 16x16 pixels for Qwen3.5 / 3.8:\n\
         \x20                       1024x1024 pixels, larger images are resized down to it; 20x20\n\
         \x20                       for Inkling 2: an image of more than N/4 tiles of 40x40\n\
         \x20                       pixels is scaled down to fit them; Gemma 4: an image is resized\n\
         \x20                       to whole 48x48-pixel soft tokens of 9 patches, at most N/9 and\n\
         \x20                       at most the checkpoint's own budget). The tower's device memory\n\
         \x20                       grows with N^2 (about 160 bytes x N^2: 2.5 GiB at 4096).\n\
         \x20                       It bounds the images of every model and asks for none: only\n\
         \x20                       --model-vision keeps them where they do not fit\n\
         \x20 --vision-max-tokens <N>  Image tokens one request may hold, all images and video\n\
         \x20                       frames together (default: 16384; 10 KiB of device memory each).\n\
         \x20                       The oldest images beyond it are left out with a note in the\n\
         \x20                       prompt\n\
         \x20 --audio-max-tokens <N>  Audio soft tokens one request may hold on a model with audio\n\
         \x20                       input (Gemma 4 E2B / E4B / 12B; default 750: one 30 s clip,\n\
         \x20                       the longest the E sizes take; 0: no audio input). The E\n\
         \x20                       sizes' encoder (about 0.6 GB of weights) and its buffers are\n\
         \x20                       planned for the longest clip this allows; it needs the model's\n\
         \x20                       image path\n\
         \x20 --ple-tier <SPEC>       Qwen4 PLE storage across HBM, RAM and NVMe (default auto).\n\
         \x20                       On Direct Qwen4 (one lane or batched), loads into host RAM in\n\
         \x20                       the background after ready (respecting cgroup/host memory and\n\
         \x20                       --cache-ram), with parallel disk reads for uncached rows; HBM\n\
         \x20                       tiers are refused before opening the card.\n\
         \x20 --model-ple-tier <id=SPEC>  PLE storage override for one served model (Wave or Direct Qwen4).\n\
         \x20 --model-vision <id=N|off|host[:N]>  The vision tower of model <id> instead of the\n\
         \x20                       options above: its largest image in patches on the card, off for\n\
         \x20                       text only, or host (optional :N patch cap) to run the image path\n\
         \x20                       on the host CPU from system RAM with zero HBM planned for vision\n\
         \x20                       (Qwen4-MoE, Qwen3.5 / 3.8 and Muse Glimmer; dynamic host working memory per\n\
         \x20                       image, bounded by --vision-host-mb and available host RAM).\n\
         \x20                       A Direct model whose images are only the default is served\n\
         \x20                       without them (and without audio) where they do not fit, or where\n\
         \x20                       several lanes would give up their last kept prompt position or a\n\
         \x20                       wide prompt tile for them; a line at the start says so. With\n\
         \x20                       <N> or host here they stay, or the start is refused\n\
         \x20 --vision-host         Run supported vision towers (Qwen4-MoE, Qwen3.5 / 3.8, Muse Glimmer) on the\n\
         \x20                       host CPU by default with zero HBM reserved (overridden per model\n\
         \x20                       by --model-vision, which also asks for images: this says only\n\
         \x20                       where they run)\n\
         \x20 --vision-host-mb <N>  Host RAM budget in MiB for one host-vision image encode (default:\n\
         \x20                       0 = automatic against available host/cgroup memory minus reserve;\n\
         \x20                       images exceeding the budget are refused with HTTP 400)\n\
         \x20 --vdec <mode>         Who decodes media: cpu (default: the processor, which takes H.264 of\n\
         \x20                       the video files), auto (HEVC, VP9 and H.264 without CABAC on the\n\
         \x20                       card, other H.264 on the processor) or gaudi2 (as auto, and\n\
         \x20                       baseline JPEGs on the card). Neither auto nor\n\
         \x20                       gaudi2 is proven safe for damaged files: headers and references\n\
         \x20                       are checked first, but not the data inside a picture, and a\n\
         \x20                       damaged video can make the card reset. Use them only for files\n\
         \x20                       from people you trust. Direct models drive the decoder cores\n\
         \x20                       themselves, others need libhvldec.so (GAUDIUM_VDEC_LIB)\n\
         \x20 --vdec-cpu-hevc       Let the processor decode HEVC as well (off by default): in cpu mode\n\
         \x20                       all of it, otherwise what no card can take\n\
         \x20 --vdec-pool <SIZE>    Total split VDEC surface buffer pool across HBM and host RAM\n\
         \x20                       (e.g. 512M, 2G, 16G; default: 512M)\n\
         \x20 --vdec-split <h,r>    HBM vs host-RAM weight split for the VDEC pool (e.g. 0,1 for\n\
         \x20                       0% HBM / 100% HMMU host RAM, 0.5,0.5 for 50/50, 1,0 for 100%\n\
         \x20                       HBM within remaining margin; default: 0,1)\n\
         \x20 --draft-beside <id=dir>\n\
         \x20                       A second drafter for a Direct Gemma 4 model on one lane: a block\n\
         \x20                       drafter beside the -assistant checkpoint of --draft-model, or the\n\
         \x20                       other way round. Each step takes the one that brings more tokens a\n\
         \x20                       millisecond on the text at hand. It is ahead where a text is\n\
         \x20                       partly easy to guess. Against always having the better of the\n\
         \x20                       two, 14 other texts took 3% more time on average, at worst 11%\n\
         \x20                       (12B in FP8)\n\
         \x20 --draft-fp8 <id=0|1>  Model <id>'s drafter layers in FP8 (1) or BF16 (0): DSpine of a\n\
         \x20                       graph model, the Inkling 2 MTP head, Muse Glimmer Direct\n\
         \x20                       (default: its target's format), DFlash2 of a Direct Qwen3 model\n\
         \x20                       and the assistant of a Direct Gemma 4 one (default BF16). The\n\
         \x20                       output is unchanged. A Direct\n\
         \x20                       DSpine drafter takes its format from the model: the option is\n\
         \x20                       refused there. GAUDIUM_DRAFT_FP8 sets it for every model of the\n\
         \x20                       server but the Direct Qwen3 ones, which ignore the variable\n\
         \x20 --fp8-act <id=file>   FP8 activation-scale table for FP8 model <id> (repeatable)\n\
         \x20 --fp8-cache <id=dir>  Cache directory for model <id>'s quantised FP8 matrices\n\
         \x20                       Direct Muse Glimmer and Gemma 4 keep those of each\n\
         \x20                       checkpoint in a folder of its own there\n\
         \x20 --kv-cache <id=d>     K/V cache of model <id>: bf16 (default), fp8 (half the bytes per\n\
         \x20                       position), or k8v4 (opt-in calibration-free FP8-K + Walsh-Hadamard\n\
         \x20                       INT4-V, 392 B/pos/head vs 512 fp8 / 1024 bf16). Dense Qwen3.5 / 3.8\n\
         \x20                       hybrids, K=0, DSpine or DFlash2; its K=0 stream is the reference of its\n\
         \x20                       drafter. fp8 uses <model_dir>-gaudium-pc/kv_scales.txt when present\n\
         \x20                       or falls back to analytical Cauchy-Schwarz bounds. A Direct\n\
         \x20                       Qwen3 or Qwen3.8 owner takes fp8 from 8192 positions a lane,\n\
         \x20                       on one lane or several, and no table. With FP8 weights its\n\
         \x20                       default is bf16-fp8: BF16 keys and FP8 values, which take a\n\
         \x20                       quarter less memory and read long prompts faster than\n\
         \x20                       bf16, which is closer to the BF16 model. With\n\
         \x20                       --embeddings the default stays bf16, and on Qwen3.6 with\n\
         \x20                       experts: it takes bf16-fp8 (long prompts and chats are\n\
         \x20                       faster, the steps of short chats slower), but no fp8\n\
         \x20                       Qwen4 Direct takes bf16-fp8 on one lane or several with\n\
         \x20                       every weight format (default bf16), but no fp8\n\
         \x20                       Muse Glimmer Direct keeps BF16 keys and takes bf16 or, with\n\
         \x20                       FP8 weights, bf16-fp8, its default there\n\
         \x20                       Gemma 4 Direct takes fp8 for its global layers, and no table\n\
         \x20 --indexer-cache <id=d>\n\
         \x20                       Sparse-attention indexer key cache of model <id> (NemoChonk Direct):\n\
         \x20                       fp8 (default, group-128) or bf16\n\
         \x20 --kv-scales <id=file> K/V calibration of model <id>: path or 'auto' for calibration-free\n\
         \x20                       analytical bounds (default: <model_dir>-gaudium-pc/kv_scales.txt\n\
         \x20                       if present, else analytical)\n\
         \x20 --rope-scaling <id=s>  Positions of model <id> past the context it was trained on:\n\
         \x20                       auto (default), off, yarn or yarn:FACTOR, as for --generate\n\
         \x20 --api-key <key>       Optional Bearer / X-Api-Key auth token (or GAUDIUM_API_KEY)\n\
         \x20                       Only the Web UI's files, GET /health and OPTIONS go without it.\n\
         \x20                       GET /health answers 503 with \"reason\":\"card_closed\" once\n\
         \x20                       the card stays closed after a fault, otherwise 200\n\
         \x20 --a2ui                Offer A2UI 1.0 interfaces (or GAUDIUM_A2UI=1): a chat request that\n\
         \x20                       declares its renderer in the field gaudium_a2ui (true, or an\n\
         \x20                       object with supportedCatalogIds) gets the instructions that teach\n\
         \x20                       the model to write <a2ui-json> interface blocks in its reply;\n\
         \x20                       the Web UI then offers interactive interfaces in its settings.\n\
         \x20                       GET /gaudium/a2ui shows what is offered and the instructions.\n\
         \x20                       Requests that declare nothing are unchanged\n\
         \x20 --a2ui-prompt <file>  Read the A2UI instructions from <file> instead of the built-in\n\
         \x20                       text (or GAUDIUM_A2UI_PROMPT), and re-read it whenever it\n\
         \x20                       changes: edits apply to the next request, no restart. A file\n\
         \x20                       that is missing, empty, over 256 KiB, not UTF-8 text, or that\n\
         \x20                       never names the <a2ui-json> tags is not used: the last good\n\
         \x20                       version (or the built-in text) stays, the reason is logged and\n\
         \x20                       shown under instructions_source in GET /gaudium/a2ui\n\
         \x20 --ghost-drafts        Offer ghost drafts: a streamed chat request of one choice that\n\
         \x20                       asks with the field gaudium_ghost: true is shown the drafts each\n\
         \x20                       speculative step verifies while the step runs (a gaudium_ghost\n\
         \x20                       member on its chunks: the step's drafts as text, then how many\n\
         \x20                       became text and how many faded). Read-only: the tokens are the\n\
         \x20                       same with it on or off. /props says ghost_drafts when it is on;\n\
         \x20                       the Web UI then offers it in its settings. Requests that do not\n\
         \x20                       ask are unchanged. On Direct every model that drafts shows them,\n\
         \x20                       also with --parallel, except NemoChonk, which refuses the option\n\
         \x20                       when served alone. Of the graph engines only the Qwen one\n\
         \x20                       does, for chain DSpine / MTP steps without --parallel\n\
         \x20 --xray                Offer the Web UI's X-ray mode (default: off): the page then shows\n\
         \x20                       a toggle that asks for logprobs with each reply and shades every\n\
         \x20                       token by the model's confidence, with the alternatives on hover\n\
         \x20                       and a fork from any of them. Without it the page shows no toggle\n\
         \x20                       and never asks for logprobs; API requests are not affected\n\
         \x20 --tls-cert <file>     Serve HTTPS as well: the PEM certificate (with its chain) for\n\
         \x20 --tls-key <file>      the server, and its unencrypted PEM private key. HTTP and HTTPS\n\
         \x20                       then share the port, and a plain-HTTP request is answered with a\n\
         \x20                       redirect to https on the same host and port (see --tls-http).\n\
         \x20                       Opened over https the Web UI may use the microphone and the\n\
         \x20                       clipboard from other machines. TLS comes from the system's\n\
         \x20                       OpenSSL 3 (libssl.so.3), loaded when asked for: without it the\n\
         \x20                       server starts, says that HTTPS is not offered, and serves plain\n\
         \x20                       HTTP. Behind a front end that ends TLS itself give neither option\n\
         \x20 --tls-http <mode>     What plain-HTTP requests get while HTTPS is served: redirect\n\
         \x20                       (default) sends clients on other machines to https with a 308\n\
         \x20                       (method and body kept; a missing or malformed Host header is a\n\
         \x20                       400) and answers clients on this machine's loopback interface\n\
         \x20                       (local tools; their traffic never leaves the machine); strict\n\
         \x20                       redirects every client, loopback included; allow answers plain\n\
         \x20                       HTTP from every client as well (tools elsewhere that cannot\n\
         \x20                       speak HTTPS)\n\
         \x20 --hsts-max-age <secs>  max-age of the Strict-Transport-Security header every response\n\
         \x20                       over HTTPS carries (default: 86400, one day; at most 63072000).\n\
         \x20                       A browser that saw it uses https for this host name, on every\n\
         \x20                       port, until it expires; 0 tells browsers to forget it. No\n\
         \x20                       includeSubDomains, no preload. On --port 80 the default is 0\n\
         \x20                       and a nonzero value is refused (browsers would send http://\n\
         \x20                       links to port 443)\n\
         \x20 --http-max-header-kb <KiB>  Bytes the request line and headers of one request may\n\
         \x20                       take (default: 64). A request past it is answered 431\n\
         \x20                       before the API key is checked; also bounds a chunk-size line\n\
         \x20 --http-max-headers <N>  Header lines one request may carry (default: 100); past\n\
         \x20                       it the answer is 431. A folded header line (one starting\n\
         \x20                       with a space or tab) is always a 400\n\
         \x20 --mcp-proxy           Offer the MCP proxy (/cors-proxy) to the Web UI: the server\n\
         \x20                       makes the requests to an MCP server instead of the browser (for\n\
         \x20                       servers without CORS headers, servers only this machine\n\
         \x20                       reaches, and plain-http servers used from an https page). Off\n\
         \x20                       by default. It needs the targets it may reach (the two options\n\
         \x20                       below); requests need the API key when one is set; a page of\n\
         \x20                       another site cannot drive it, and a request must name this\n\
         \x20                       server (see --server-name). GET /gaudium/proxy shows its\n\
         \x20                       settings and last decisions. The Messages API's mcp_servers\n\
         \x20                       (the MCP connector: the server runs those tools itself) go\n\
         \x20                       through it too, under the same site rule, lists and limits;\n\
         \x20                       without --mcp-proxy a request with mcp_servers is refused\n\
         \x20 --mcp-proxy-allow <list>  Targets the proxy may reach, comma separated (repeatable):\n\
         \x20                       host, host:port, *.domain, an address, an address range\n\
         \x20                       (192.0.2.0/24), or * for any target (* needs --api-key). Each\n\
         \x20                       address a target resolves to must be public, and the\n\
         \x20                       connection goes to the address that was checked\n\
         \x20 --mcp-proxy-allow-private <list>  Targets that may be reached although their address\n\
         \x20                       is loopback, private or link-local: the same forms without *\n\
         \x20                       (localhost:8931, 127.0.0.1, 192.168.0.0/16). An entry here\n\
         \x20                       also allows the target, so an MCP server on this machine\n\
         \x20                       needs this option only\n\
         \x20 --server-name <list>  Names this server is opened by, comma separated (repeatable),\n\
         \x20                       for the MCP proxy: its requests must name the server (Host and\n\
         \x20                       any X-Forwarded-Host or Forwarded host) by an address,\n\
         \x20                       localhost, a name given here, or a DNS name of the HTTPS\n\
         \x20                       certificate; any other name is refused, so a page of another\n\
         \x20                       site cannot point its own name at this server (DNS rebinding).\n\
         \x20                       Give the name the Web UI is opened by, and a front end's\n\
         \x20                       public name\n\
         \x20 --mcp-proxy-max-mb <N>  Largest response the proxy passes on, in MiB (default: 64)\n\
         \x20 --mcp-proxy-timeout <secs>  Longest silence of a target, or wait on a page that\n\
         \x20                       stopped reading, before the proxy gives up (default: 600).\n\
         \x20                       An idle event stream gets a comment line every 20 s so\n\
         \x20                       that a front end does not cut it\n\
         \x20 --mcp-proxy-ca <file>  PEM certificate authorities the proxy trusts for https targets\n\
         \x20                       besides the system's (an MCP server with a private certificate)\n\
         \x20 --pdf-max-mb <N>      Largest PDF read from a request, in MiB (default: 32). PDFs\n\
         \x20                       arrive as Messages document blocks (base64, or a url fetched\n\
         \x20                       through the MCP proxy's rules when --mcp-proxy is on), as\n\
         \x20                       chat file parts (file_data) and as Responses input_file parts\n\
         \x20                       (file_data, or a file_url fetched as a document url is), each\n\
         \x20                       also as an uploaded file (file_id); the model reads their text\n\
         \x20                       layer, page by page. On a model that takes images, a page\n\
         \x20                       without text (a scan) is read as the images it draws, within\n\
         \x20                       the model's media limits. A PDF that gives neither text nor\n\
         \x20                       an image, an encrypted one, or one over a limit is refused\n\
         \x20                       with a 400 that says why\n\
         \x20 --pdf-max-pages <N>   Most pages read from one PDF (default: 500)\n\
         \x20 --pdf-max-inflate-mb <N>  Most bytes one PDF's streams may decode to, in MiB, every\n\
         \x20                       read of a stream counted, filtered or not (default: 256).\n\
         \x20                       Also, each on its own: the most bytes its object parses may\n\
         \x20                       read and their objects take, and the most text it may yield;\n\
         \x20                       the text all the documents of one request keep together is\n\
         \x20                       capped at the same number\n\
         \x20 --pdf-max-forms <N>   Most form XObjects one PDF may draw, all pages together, a\n\
         \x20                       form drawn again counted again (default: 100000)\n\
         \x20 --pdf-max-work <N>    Most steps of work the reader may take over one PDF's\n\
         \x20                       structure, whatever the kind (default: 20000000): each\n\
         \x20                       page-tree node visited, object resolved, stream read, filter\n\
         \x20                       stage, array element, width or CMap entry and content-stream\n\
         \x20                       operator is a step, counted again each time it is reached\n\
         \x20 --pdf-max-heap-mb <N>  Most heap the reader may hold while it reads one PDF, in\n\
         \x20                       MiB, as the allocator counts it on the reading thread\n\
         \x20                       (default: 1024): checked at every charge of the budgets above,\n\
         \x20                       so memory no budget covers is still refused. The documents of\n\
         \x20                       one request hold at most this much together, each read\n\
         \x20                       counted with what the request held before it\n\
         \x20 --pdf-max-docs <N>    Most documents (PDFs and text files, Messages document blocks,\n\
         \x20                       chat file parts and Responses input_file parts) one request may\n\
         \x20                       carry (default: 100)\n\
         \x20 --loop-guard <off|R,T>  The repetition guard (default: 4,2048). A reply that repeats a\n\
         \x20                       passage over and over is cut: once its last tokens have\n\
         \x20                       repeated the same passage (up to 2048 tokens long) R whole\n\
         \x20                       times and for at least T tokens. The cut reply ends as one\n\
         \x20                       that ran out of tokens (finish_reason \"length\"; with tool\n\
         \x20                       calls already in it, \"tool_calls\"), and its\n\
         \x20                       details say so (gaudium.loop_guard). A reply that is not cut\n\
         \x20                       is not changed, and every decode method and lane is cut at\n\
         \x20                       the same token. off: no reply is watched. A request sets its\n\
         \x20                       own with gaudium_loop_guard (false, true, or\n\
         \x20                       {{\"repeats\": R, \"tokens\": T}}); docs/server.md 7.9\n\
         \x20 --verbose             Print server, HBM, and recipe diagnostics\n\
         \x20 --debug-endpoints     Serve the debug endpoints: GET /gaudium/requests lists the\n\
         \x20                       last 64 chat requests (job, reply id, endpoint, model,\n\
         \x20                       streamed or not, still running or not, and the newest request\n\
         \x20                       event: phase, timings, token counts; never prompt or reply\n\
         \x20                       text). Off by default: the path answers 404. Needs the API key\n\
         \x20                       when one is set\n\
         \x20 --files-dir <dir>     Serve the Files API (/v1/files: upload, list, get, content,\n\
         \x20                       delete) with its files kept in <dir>, also across restarts, and\n\
         \x20                       take file_id sources in chat, Messages and Responses\n\
         \x20                       (input_file, input_image) requests. A request with an\n\
         \x20                       anthropic-version or anthropic-beta header gets the Messages-API\n\
         \x20                       shape, any other the OpenAI shape. With --api-key a file belongs\n\
         \x20                       to the key that uploaded it. Off by default: the paths answer 404\n\
         \x20 --files-quota-gb <N>  With --files-dir: GiB all files may hold together (decimals\n\
         \x20                       allowed; default: 16), uploads in progress included. An upload\n\
         \x20                       that does not fit is refused; a start whose files already hold\n\
         \x20                       more is refused (docs/files-api.md)\n\
         \x20 --files-max-mb <N>    With --files-dir: largest single file in MiB (default: 512)\n\
         \x20 --files-max-count <N> With --files-dir: most files the store holds, whatever their\n\
         \x20                       size (default: 10000), uploads in progress included. An upload\n\
         \x20                       past it is refused; a start with more files is refused\n\
         \x20 --files-max-uploads <N>  With --files-dir: most uploads in progress at once\n\
         \x20                       (default: 16); one past it is answered 429\n\
         \x20 --files-min-rate-kb <KiB/s>  With --files-dir: slowest an upload may arrive, averaged\n\
         \x20                       from 30 s after it began (default: 32; 0 = no minimum). A\n\
         \x20                       slower upload is cut off, so slow clients cannot hold the\n\
         \x20                       quota or the file count. An upload of unknown size (chunked)\n\
         \x20                       reserves 4 MiB and grows its reservation as its bytes arrive\n\
         \x20 --batch-dir <dir>     Serve request batches (/v1/messages/batches and /v1/batches, the\n\
         \x20                       latter reading its input from and writing its results to the\n\
         \x20                       Files API) with every batch kept in <dir>, also across restarts.\n\
         \x20                       A batch's requests run one at a time behind interactive ones, only\n\
         \x20                       on a resident model, and never keep the card from the idle rules\n\
         \x20                       (docs/batches.md). Off by default: the paths answer 400\n\
         \x20 --batch-quota-gb <N>  With --batch-dir: GiB all batches may hold together, requests\n\
         \x20                       and results (decimals allowed; default: 8)\n\
         \x20 --batch-max-requests <N>  With --batch-dir: most requests in one batch (default: 10000)\n\
         \x20 --batch-max-mb <N>    With --batch-dir: most MiB of requests in one batch (default: 256)\n\
         \x20 --batch-keep-days <N> With --batch-dir: days an ended batch is kept (default: 29)\n\
         \n\
         \x20 GAUDIUM_MODEL_REGISTRY Private model management directory for supervised servers.\n"
    );
    super::usage_generate::print_tail();
}
