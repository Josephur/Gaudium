//! Gaudium CLI entry point (Verified Core + Host Subsystems + Intel Gaudi 2 SynapseAI Shell).

use std::collections::BTreeMap;
use std::env;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process;
use std::sync::Arc;

use gaudium::core::budget::{advertised_served_ctx, SequenceBudget};
use gaudium::core::hbm::{check_hbm_fit, usable_hbm_bytes, HbmLedgerGuard};
use gaudium::core::kv_pool::{BlockPoolTracker, BLOCKS_PER_SLAB, BLOCK_BYTES};
use gaudium::core::lifecycle::{DeviceGuard, ExpertSlotGuard, RecipeGuard, RequestGuard};
use gaudium::core::shapes::{validate_gdn, validate_gqa, validate_hidden};
use gaudium::engine::fp8_graph::{MeasuresScales, WeightPrecision};
use gaudium::engine::fp8_pack::{default_fp8_dir, ACT_TABLE_FILE};
use gaudium::engine::qwen3::spec::{OracleRequest, SpecConfig, SpecMethod};
use gaudium::engine::qwen3::{Qwen3Config, Qwen3GenParams, KV_CHUNK};
use gaudium::engine::{load_engine, GenEngine};
use gaudium::fp8::{bf16_to_f32, f32_to_bf16_rne, load_act_sites, store_act_scales};
use gaudium::model_spec::ModelSpec;
use gaudium::safetensors::SafetensorsStore;
use gaudium::server::{
    parse_model_arg, run_server, ModelRunOptions, ProxyOptions, ServerConfig,
};
use gaudium::synapse::device::HpuDevice;
use gaudium::synapse::ffi::{SynDataType, SynapseApi};
use gaudium::synapse::graph::GraphBuilder;
use gaudium::synapse::recipe_cache::RecipeCache;
use gaudium::synapse::recipe_trim;
use gaudium::tokenizer::{
    format_gemma4_chat, format_qwen3_chat, gemma4_template_closes_thought, StreamDecoder,
};
use gaudium::verified::{DevEvent, HbmCat, ReqEvent};

/// Most kept prefix positions `--prefix-cache` accepts (a lane plan multiplies them by the lanes
/// and the slot size in checked arithmetic; far more than any card holds).
const MAX_PREFIX_SLOTS: u64 = 4096;

fn print_usage() {
    let store_n = gaudium::server::DEFAULT_RESPONSE_STORE_ENTRIES;
    let store_mb = gaudium::server::DEFAULT_RESPONSE_STORE_MIB;
    println!(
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
         \x20 gaudium --kv-calibrate [options]          Measure the K/V maxima a model's FP8 K/V scale tables\n\
         \x20                                           are made from (BF16 caches, read back per prompt)\n\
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
         \x20 gaudium --help | -h                       Print this text\n\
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
         \x20                       host memory. Sets GAUDIUM_LOAD_THREADS\n\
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
         \x20                       at load (see docs/prefix-park.md)\n\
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
         \x20                       Direct Inkling 2 and block-verifier Direct Qwen4, with one\n\
         \x20                       or several lanes.\n\
         \x20                       Several lanes save and restore through host memory\n\
         \x20                       (--cache-ram) while the others reply. A file is taken only\n\
         \x20                       by a load of the same build, checkpoint, drafter, kernels,\n\
         \x20                       weight and K/V formats, positions and prompt tiles (not:\n\
         \x20                       the same context or number of lanes), and only\n\
         \x20                       when every checksum holds; otherwise the log says why and the\n\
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
         \x20                       context, down to 0 (logged with the numbers)\n\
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
         \x20                       K = 0 or with batched MTP (--draft-model <id>=mtp). Other models\n\
         \x20                       are served with one lane (the log says why). /props total_slots\n\
         \x20                       and /slots show the lanes. With --cache-ram, models with a\n\
         \x20                       host-RAM tier (Qwen3/3.5/3.8, and Direct Muse Glimmer,\n\
         \x20                       Gemma 4 and Qwen4) share one host-RAM store across lanes,\n\
         \x20                       while Inkling 2 reuses its on-card prefix rings\n\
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
         \x20                       cache. Direct models keep theirs in\n\
         \x20                       their worker, until the model is unloaded. Needs\n\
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
         \x20                       --spec mtp finds it).\n\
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
         \x20                       too), and fp8-all covers every matrix of its layers. The\n\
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
         \x20                       also with --parallel. Of the graph engines only the Qwen one\n\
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
         \x20 GAUDIUM_MODEL_REGISTRY Private model management directory for supervised servers.\n\
         Live status environment variables:\n\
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
         \x20 GAUDIUM_DIRECT_STEP_PROF  first,count = print the device and host time of Muse\n\
         \x20                       Glimmer Direct decode submissions first..first+count (one-row\n\
         \x20                       steps, block passes and drafter programs, counted together)\n\
         \x20                       and the host time of a draft cycle's parts between them. On\n\
         \x20                       a one-lane --q3-direct model: the matrix-engine, kernel, joint\n\
         \x20                       and idle time of those steps by kind of program (a prompt tile\n\
         \x20                       that runs alone, its readout or a decode step; pairs of tiles\n\
         \x20                       are not counted). On a --q4-direct-model: the same of the\n\
         \x20                       steps that write, with the time of each kind of operation.\n\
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
         \x20 --q4-save-prefill <new-dir>  Save private BF16 Qwen4-35B-A3B prompt state from Wave\n\
         \x20                       or Direct-SCAL. Greedy K=0, context 4096. One file per prompt.\n\
         \x20                       Use distinct prompts and exclude captures from timing runs.\n\
         \x20 --q4-step-prefill     Compare Wave to Direct by running each text prompt token through\n\
         \x20                       the full Wave decode graph. BF16 Qwen4-35B-A3B, K=0, context 4096.\n\
         \x20                       --generate can also save the state with --q4-save-prefill.\n\
         \x20                       --serve accepts one text lane without prefix reuse. Both use\n\
         \x20                       --mme-buckets-v2 and are slower than ordinary tiled prefill.\n\
         \x20 --q4-resume-prefill <dir>  Restore matching BF16 text state on Wave MME or Direct-SCAL,\n\
         \x20                       K=0, context 4096. Each engine restores what it saved: they keep\n\
         \x20                       the recurrence in different forms. Use only trusted local files.\n\
         \x20                       Both paths rerun the prediction head. Exclude restores from prefill rates.\n\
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

/// `gaudium --vision-suite <suite.json> [options] [-- <generate options>]`.
fn run_vision_suite(args: &[String]) -> Result<bool, String> {
    use gaudium::vision::suite::{run, SuiteOptions};
    let mut o = SuiteOptions::default();
    let mut out: Option<PathBuf> = None;
    let mut i = 0usize;
    while i < args.len() {
        let next = |i: &mut usize, name: &str| -> Result<String, String> {
            *i += 1;
            args.get(*i)
                .cloned()
                .ok_or_else(|| format!("missing value for {name}"))
        };
        match args[i].as_str() {
            "--vision-suite" => o.suite = PathBuf::from(next(&mut i, "--vision-suite")?),
            "--models" => o.models_dir = Some(PathBuf::from(next(&mut i, "--models")?)),
            "--kernels" => o.kernels = Some(PathBuf::from(next(&mut i, "--kernels")?)),
            "--cache-dir" => o.cache_dir = Some(PathBuf::from(next(&mut i, "--cache-dir")?)),
            "--out" => out = Some(PathBuf::from(next(&mut i, "--out")?)),
            "--only" => o.only.push(next(&mut i, "--only")?),
            "--build-cache" => o.build_cache = true,
            "--" => {
                o.extra = args[i + 1..].to_vec();
                break;
            }
            other => return Err(format!("unknown --vision-suite option '{other}'")),
        }
        i += 1;
    }
    if o.suite.as_os_str().is_empty() {
        return Err("--vision-suite <suite.json>".into());
    }
    o.out_dir = out.unwrap_or_else(|| {
        std::env::temp_dir().join(format!("gaudium-vision-suite-{}", process::id()))
    });
    run(&o)
}

/// `--compare-weights`: prints the report; `Ok(true)` when the two sources are identical.
fn compare_weights(a: &Path, b: &Path, parts: &[String]) -> Result<bool, String> {
    use gaudium::weight_compare as wc;
    let t0 = std::time::Instant::now();
    let sa = wc::open_source(a)?;
    let sb = wc::open_source(b)?;
    let threads = std::thread::available_parallelism().map_or(8, |n| n.get()).min(16);
    let r = wc::compare(&sa, &sb, parts, threads)?;
    println!(
        "{}",
        r.render(&a.display().to_string(), &b.display().to_string(), 40)
    );
    eprintln!(
        "[gaudium] compare-weights: {:.1} s on {threads} threads",
        t0.elapsed().as_secs_f64()
    );
    Ok(r.identical())
}

fn inspect_model(dir: &Path) -> Result<(), String> {
    if gaudium::gguf::looks_like_gguf(dir) {
        println!("{}", gaudium::gguf::inspect::inspect(dir).map_err(|e| e.to_string())?);
        return Ok(());
    }
    let cfg_path = dir.join("config.json");
    let spec = ModelSpec::from_config_file(&cfg_path).map_err(|e| e.to_string())?;
    spec.validate().map_err(|e| e.to_string())?;
    let store = SafetensorsStore::open(dir).map_err(|e| e.to_string())?;
    println!(
        "OK: {:?} ({}) — hidden={}, vocab={}, layers={} (full_attn={}), heads={}/{}, dh={}, fp8={}, vision={}, tensors={}",
        spec.family,
        spec.architecture,
        spec.hidden,
        spec.vocab,
        spec.n_layers,
        spec.n_full_attention_layers(),
        spec.n_heads,
        spec.n_kv_heads,
        spec.head_dim,
        spec.fp8_quantized,
        spec.has_vision,
        store.len()
    );
    Ok(())
}

/// The families whose `--generate --chat` prompt has a built-in form (the others render the
/// model's own chat template).
fn has_builtin_chat_form(family: gaudium::model_spec::ModelFamily) -> bool {
    use gaudium::model_spec::ModelFamily as F;
    match family {
        F::Qwen3 | F::Qwen3Moe | F::Qwen35Dense | F::Qwen35Moe | F::Gemma4 | F::Gemma4Assistant => {
            true
        }
        F::Qwen4Moe | F::Inkling2 | F::MuseGlimmer => false,
    }
}

fn run_tokenize(dir: &Path, text: &str) -> Result<(), String> {
    let tok = gaudium::model_text::ModelText::open(dir)?.tokenizer()?;
    let ids = tok.encode(text, true);
    let decoded = tok.decode(&ids, false);
    println!("vocab={} tokens={}", tok.vocab_size(), ids.len());
    println!("ids={ids:?}");
    println!("decoded={decoded:?}");
    Ok(())
}

/// The request of the command line an `--image` belongs to: the first one, or the further
/// token-ID / text request (`--also-prompt-ids-file`, a repeated `--prompt-ids-file`,
/// `--also-prompt-file`) it follows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CliRequest {
    First,
    Ids(usize),
    Text(usize),
}

impl CliRequest {
    /// Index in the run's request list: request 0, the token-ID requests, then the text ones.
    fn index(self, n_ids: usize) -> usize {
        match self {
            CliRequest::First => 0,
            CliRequest::Ids(k) => 1 + k,
            CliRequest::Text(k) => 1 + n_ids + k,
        }
    }
}

/// Step taps in generate mode: the request's parameters with a readout tap when a feature on the
/// NIC cores is on, and with a log-probability tap when a capture wants each token's own
/// log-probability as a label (greedy requests: the top-1 probability). A greedy teacher-forced
/// run (`--force-tokens-file`) with no penalty, bias or grammar always has a log-probability tap
/// (returned third, the capture's when there is one): the log-probability of each forced token
/// under the softmax of the whole row, from which its NLL is reported, with the `top` likeliest.
fn tapped_params(
    params: &Qwen3GenParams,
    rows: Option<&gaudium::logprobs::RowFile>,
    top: u64,
) -> (
    Qwen3GenParams,
    Option<gaudium::nic::insight::InsightTap>,
    Option<gaudium::logprobs::LogprobTap>,
) {
    let o = gaudium::nic::options::get();
    let mut p = params.clone();
    let tap = (o.radar || o.asks_probes() || o.asks_steer()).then(gaudium::nic::insight::InsightTap::new);
    p.insight = tap.clone();
    if o.capture_dir.is_some() && p.logprobs.is_none() {
        p.logprobs = Some(gaudium::logprobs::LogprobTap::new(1));
    }
    // a teacher-forced run scores its forced tokens from the request's tap (the capture's, if it
    // asked for one: generate mode only fills it, nothing else takes its entries), and only when
    // that readout is the model's own distribution: a greedy row with no penalty, bias or grammar
    // (a sampled row's readout is the sampler's tempered, truncated one)
    let mut nll_tap = None;
    if p.force_tokens.is_some() && p.temperature <= 0.0 && !p.host_picked() {
        nll_tap = Some(
            p.logprobs
                .get_or_insert_with(|| gaudium::logprobs::LogprobTap { rows: rows.cloned(), ..gaudium::logprobs::LogprobTap::new(top) })
                .clone(),
        );
    }
    (p, tap, nll_tap)
}

/// One forced token of `--dump-logprobs`: its place, itself and its row's likeliest tokens, each
/// with its log-probability.
fn logprob_line(i: usize, row: &gaudium::logprobs::TokenLogprob) -> String {
    let top: String = row.top.iter().map(|(t, lp)| format!(" {t}:{lp:.6}")).collect();
    format!("LOGPROBS @{i}: {}:{:.6} |{top}", row.token, row.logprob)
}

/// EOS or cancellation can shorten a replay. A free-running suffix can extend it.
fn teacher_prefix<'a>(forced: &'a [i32], emitted: &[i32]) -> Result<&'a [i32], String> {
    if let Some(i) = forced.iter().zip(emitted).position(|(f, t)| f != t) {
        return Err(format!(
            "teacher forcing diverged at position {i}: expected {}, emitted {}",
            forced[i], emitted[i]
        ));
    }
    Ok(&forced[..emitted.len().min(forced.len())])
}

/// TODO(rusty-bends-overhaul): every scored position has the requested ID in both
/// the emitted sequence and the probability readout, in order and without gaps.
fn teacher_nll_from_logprobs(
    tap: &gaudium::logprobs::LogprobTap,
    prefix: &[i32],
) -> Result<(f64, u64), String> {
    let mut sum = 0.0;
    for (i, &id) in prefix.iter().enumerate() {
        let row = tap
            .pop()
            .ok_or_else(|| format!("teacher forcing missing logprob at position {i}"))?;
        if row.token != id {
            return Err(format!(
                "teacher forcing expected {id} at position {i}, got a logprob for {}",
                row.token
            ));
        }
        sum -= row.logprob;
    }
    // A free-running suffix is outside the score. Empty the per-run tap before reuse.
    while tap.pop().is_some() {}
    Ok((sum, prefix.len() as u64))
}

/// Prints what the features on the NIC cores returned for a request (generate mode).
fn print_insight(tap: &gaudium::nic::insight::InsightTap) {
    let idle = tap.wait_idle(std::time::Duration::from_millis(1500));
    let items = tap.drain();
    let (superseded, _) = tap.unused();
    let frames: Vec<&gaudium::nic::insight::RadarFrame> = items
        .iter()
        .filter_map(|i| match i {
            gaudium::nic::insight::Item::Radar(f) => Some(f),
            gaudium::nic::insight::Item::Probes(_) | gaudium::nic::insight::Item::Steer(_) => None,
        })
        .collect();
    let pframes: Vec<&gaudium::nic::insight::ProbeFrame> = items
        .iter()
        .filter_map(|i| match i {
            gaudium::nic::insight::Item::Probes(f) => Some(f),
            gaudium::nic::insight::Item::Radar(_) | gaudium::nic::insight::Item::Steer(_) => None,
        })
        .collect();
    let busy = if idle { "" } else { "; a core was still busy at the end" };
    if let Some(why) = tap.no_readout_reason() {
        eprintln!("[gaudium] NIC-core readouts: some steps gave none: {why}");
    }
    if let Some(set) = gaudium::nic::probes::of_model(None) {
        let rows: usize = pframes.iter().map(|f| f.values.len()).sum();
        let us: f64 = pframes.iter().map(|f| f64::from(f.core_us)).sum();
        eprintln!(
            "[gaudium] mind reader: readouts for {rows} tokens in {} steps ({} steps dropped as stale{busy}); {:.0} us on the core per token ({:.1} us per token and probe)",
            pframes.len(),
            tap.stale_of(gaudium::nic::insight::Feature::Probes),
            us / rows.max(1) as f64,
            us / (rows.max(1) * set.probes.len()) as f64
        );
        // the share of tokens each probe says yes to, and the first tokens' values
        let yes: Vec<String> = set
            .probes
            .iter()
            .enumerate()
            .map(|(p, pr)| {
                let n = pframes.iter().flat_map(|f| f.values.iter()).filter(|v| v[p] > 0.0).count();
                format!("{} {:.0}%", pr.name, 100.0 * n as f64 / rows.max(1) as f64)
            })
            .collect();
        eprintln!("PROBES yes: {}", yes.join(", "));
        if std::env::var("GAUDIUM_RADAR_DUMP").is_ok_and(|v| v == "1") {
            for f in &pframes {
                for (i, row) in f.values.iter().enumerate() {
                    let s: Vec<String> = row.iter().map(|x| format!("{x:.3}")).collect();
                    eprintln!("PROBE-ROW {} {} {}", f.step, f.gen_from + i as u64, s.join(","));
                }
            }
        }
    }
    if let Some(st) = gaudium::nic::options::get().steer_for(None).and_then(|p| gaudium::steer::loaded(&p)) {
        let sframes: Vec<&gaudium::nic::insight::SteerFrame> = items
            .iter()
            .filter_map(|i| match i {
                gaudium::nic::insight::Item::Steer(f) => Some(f),
                gaudium::nic::insight::Item::Radar(_) | gaudium::nic::insight::Item::Probes(_) => None,
            })
            .collect();
        let p = &st.patch;
        let trig = &p.layers[p.trigger];
        // the prompt boundary's frame is of no reply token: it is reported on its own
        let (pframe, sframes): (Vec<_>, Vec<_>) = sframes.into_iter().partition(|f| f.prompt);
        if let Some(f) = pframe.first() {
            let by = f.reading.map(|(i, _)| i);
            let x = f.reading.map_or_else(|| f.dot.first().and_then(|r| r.get(p.trigger)).copied().unwrap_or(0.0), |(_, x)| x);
            eprintln!(
                "[gaudium] steering: the prompt's {} reads {x:.3} at layer {} (threshold {:.3}; mode {}{}); the reply begins with dose {:.3}",
                by.and_then(|i| p.prompt.get(i)).map_or("last token".to_string(), |r| format!("token {} before the last ('{}')", r.back, r.name)),
                trig.layer,
                p.prompt_dir(by).threshold,
                f.mode,
                if f.mode == "auto" { if f.armed { ", armed" } else { ", not armed" } } else { "" },
                f.applied.unwrap_or(0.0)
            );
        }
        let rows: usize = sframes.iter().map(|f| f.dot.len()).sum();
        let us: f64 = sframes.iter().map(|f| f64::from(f.core_us)).sum();
        let over = sframes.iter().flat_map(|f| f.dot.iter()).filter(|r| f64::from(r[p.trigger]) > trig.dir.threshold).count();
        let top = sframes.iter().flat_map(|f| f.dot.iter()).map(|r| r[p.trigger]).fold(f32::NEG_INFINITY, f32::max);
        let sat: u64 = sframes.iter().map(|f| u64::from(f.saturated)).sum();
        let stale = tap.stale_of(gaudium::nic::insight::Feature::Steer);
        eprintln!(
            "[gaudium] steering: readings for {rows} tokens in {} steps ({stale} steps dropped as stale{busy}); {:.0} us on the core per token ({} layers); {over} tokens above the threshold {:.3} of layer {} (highest reading {:.3}); {sat} hidden values at the fixed-point limit",
            sframes.len(),
            us / rows.max(1) as f64,
            p.layers.len(),
            trig.dir.threshold,
            trig.layer,
            if rows > 0 { top } else { 0.0 }
        );
        if std::env::var("GAUDIUM_RADAR_DUMP").is_ok_and(|v| v == "1") {
            for f in &sframes {
                for (i, row) in f.dot.iter().enumerate() {
                    let s: Vec<String> = row.iter().zip(&f.norm[i]).map(|(d, n)| format!("{d:.3}/{n:.3}")).collect();
                    let applied = f.applied.map_or(String::new(), |a| format!(" applied {a:.3}"));
                    eprintln!("STEER-ROW {} {} {} dose {:.3}{applied} {}", f.step, f.gen_from + i as u64, f.mode, f.alpha[i], s.join(","));
                }
            }
        }
    }
    if !gaudium::nic::options::get().radar {
        return;
    }
    let mean_us = frames.iter().map(|f| f64::from(f.core_us)).sum::<f64>() / frames.len().max(1) as f64;
    let stale = tap.stale_of(gaudium::nic::insight::Feature::Radar);
    eprintln!(
        "[gaudium] context radar: {} score sets for this request ({superseded} steps superseded by a later one, {stale} dropped as stale{busy}); {:.0} us on the core per set on average",
        frames.len(),
        mean_us
    );
    for f in frames.iter().rev().take(1).chain(frames.iter().take(1)) {
        let mut top: Vec<(usize, i32)> = f.scores.iter().copied().enumerate().filter(|&(_, s)| s != i32::MIN).collect();
        top.sort_by_key(|&(c, s)| (std::cmp::Reverse(s), c));
        let show: Vec<String> = top.iter().take(6).map(|(c, s)| format!("{c}:{s}")).collect();
        eprintln!(
            "RADAR step {} tokens {}..{} chunks {} of {} positions exp {} core {:.0} us top [{}]",
            f.step,
            f.gen_from,
            f.gen_to,
            f.scores.len(),
            f.chunk_tokens,
            f.exp,
            f.core_us,
            show.join(" ")
        );
    }
    if std::env::var("GAUDIUM_RADAR_DUMP").is_ok_and(|v| v == "1") {
        for f in &frames {
            let s: Vec<String> = f.scores.iter().map(|x| x.to_string()).collect();
            eprintln!("RADAR-FRAME {} {} {} {} {}", f.step, f.gen_from, f.gen_to, f.exp, s.join(","));
        }
    }
}

fn check_direct_options(
    flags: &[&str],
    temperature: f32,
    precision: WeightPrecision,
    ctx: u64,
) -> Result<(), String> {
    let direct = flags.contains(&"--q4-direct");
    let fusion = direct && flags.contains(&"--dfusion-file");
    let verify = direct && (fusion || flags.contains(&"--spec"));
    // Without a drafter these keep the engine that reads one row a step (`Options::diagnostic`).
    let diagnostic = flags.iter().find(|f| {
        direct && !verify && matches!(**f, "--q4-direct-nic" | "--q4-save-prefill" | "--q4-resume-prefill"
            | "--q4-save-readout" | "--profile-steps")
    });
    let images = ["--image", "--image-raw", "--vision-max-patches"];
    let fp8 = precision.converts();
    if let Some(name) = diagnostic.filter(|_| fp8 || ctx != KV_CHUNK || flags.iter().any(|f| images.contains(f))) {
        return Err(format!("{name} runs the diagnostic engine that reads one row a step: BF16 text at context {KV_CHUNK} only. Leave it out for FP8, a longer context or images"));
    }
    let blocks = direct && diagnostic.is_none();
    if verify {
        if !fusion && !flags.contains(&"--draft-model") {
            return Err("Direct Qwen4 speculation needs --spec dflash2 --draft-model DIR".into());
        }
        let incompatible = flags.iter().any(|f| {
            matches!(
                *f,
                "--q4-direct-nic" | "--prefix-cache" | "--q4-save-prefill"
                    | "--q4-resume-prefill" | "--q4-save-readout" | "--profile-steps"
                    | "--sample-check"
            )
        });
        if incompatible {
            return Err("Standalone Direct block verification requires generation without captures, taps or a prefix cache".into());
        }
    }
    let save = flags.contains(&"--q4-save-prefill");
    let resume = flags.contains(&"--q4-resume-prefill");
    let steps = flags.contains(&"--q4-step-prefill");
    if steps && (direct || resume || flags.contains(&"--prefill")) {
        return Err("--q4-step-prefill needs a fresh Wave prompt without --prefill".into());
    }
    if resume && (save || flags.contains(&"--q4-save-readout")) {
        return Err("restore prefill in a separate run from saving or capturing readout".into());
    }
    if save && (temperature != 0.0 || flags.contains(&"--q4-save-readout")) {
        return Err("saving prefill requires a separate greedy request without a readout capture".into());
    }
    for &name in flags {
        match name {
            "--spec" | "--draft-model" | "--draft-k" | "--compare-k0" if verify => {}
            "--dfusion-file" if fusion => {}
            "--image" | "--image-raw" | "--vision-host" | "--vision-host-mb"
            | "--vision-max-patches" if blocks => {}
            "--q4-direct-g2r1" | "--q4-direct-plan" | "--q4-direct-nic" | "--q4-save-readout" if direct => {}
            "--fp8-act" | "--fp8-cache" if blocks => {}
            "--prefix-cache" if direct && !save && !resume && !flags.contains(&"--q4-save-readout") => {}
            "--seed" if direct || save || resume || steps => {}
            "--top-p" | "--top-k" | "--min-p" | "--sampling" if (direct || resume || steps) && !save => {}
            "--cache-dir" | "--no-cache" if (save || resume || steps) && !direct => {}
            "--ple-tier" if direct || save || resume || steps => {}
            "--prefill" if save && !direct => {}
            "--q4-save-prefill"
            | "--q4-resume-prefill"
            | "--q4-step-prefill"
            | "--generate"
            | "--q4-direct"
            | "--model"
            | "--kernels"
            | "--precision"
            | "--chat"
            | "--no-think"
            | "--system"
            | "--prompt"
            | "--prompt-file"
            | "--prompt-ids"
            | "--prompt-ids-file"
            | "--also-prompt-file"
            | "--also-prompt-ids-file"
            | "--max-ctx"
            | "--max-new"
            | "--no-eos"
            | "--temperature"
            | "--force-tokens-file"
            | "--score-rows"
            | "--sample-check"
            | "--dump-prompt-ids"
            | "--dump-tokens"
            | "--dump-logprobs"
            | "--profile-steps"
            | "--verbose"
            | "-v" => {}
            _ => return Err(format!("Qwen4 direct comparison does not support {name}")),
        }
    }
    if !temperature.is_finite()
        || temperature < 0.0
        || (!direct && !resume && !steps && temperature != 0.0)
        || !(matches!(precision, WeightPrecision::Bf16 | WeightPrecision::Auto)
            || (blocks && fp8))
        || (ctx != KV_CHUNK && !(blocks && ctx.is_multiple_of(KV_CHUNK) && (KV_CHUNK..=1_048_576).contains(&ctx)))
    {
        return Err(
            "Qwen4 Direct requires BF16 (or converted FP8 without a diagnostic option), a context that is a multiple of 4096 up to 1048576 (4096 for a Wave comparison), a finite nonnegative temperature and greedy saves".into(),
        );
    }
    Ok(())
}

fn write_prompt_ids(
    mut out: impl Write,
    prompts: &[Vec<i32>],
    after: Option<&[i32]>,
) -> io::Result<()> {
    for ids in prompts {
        writeln!(out, "PROMPT_IDS: {ids:?}")?;
    }
    if let Some(ids) = after {
        writeln!(out, "AFTER_PROMPT_IDS: {ids:?}")?;
    }
    Ok(())
}

/// Which standalone Direct engine `--generate` is loading, if any.
fn direct_cli_engine(
    ik2: bool,
    g4: bool,
    g4_check: bool,
    mg: bool,
    q3: bool,
    embed_mode: bool,
    q4: bool,
) -> Option<gaudium::engine::option_support::DirectEngine> {
    use gaudium::engine::option_support::DirectEngine;
    if ik2 {
        Some(DirectEngine::Inkling2)
    } else if g4 {
        Some(if g4_check { DirectEngine::Gemma4Check } else { DirectEngine::Gemma4 })
    } else if mg {
        Some(DirectEngine::MuseGlimmer)
    } else if q3 {
        Some(if embed_mode { DirectEngine::Qwen3Embed } else { DirectEngine::Qwen3 })
    } else if q4 {
        Some(DirectEngine::Qwen4)
    } else {
        None
    }
}

fn run_generate(args: &[String], direct_front: bool) -> Result<(), String> {
    let mut model_dir: Option<PathBuf> = env::var_os("GAUDIUM_MODEL").map(PathBuf::from);
    let mut kernels_dir: Option<PathBuf> = env::var_os("GAUDIUM_KERNELS").map(PathBuf::from);
    let mut prompt: Option<String> = None;
    let mut prompt_ids_raw: Option<String> = None;
    let mut extra_prompt_ids_raw: Vec<String> = Vec::new();
    let mut extra_prompt_texts: Vec<String> = Vec::new();
    let mut chat = false;
    let mut no_think = false;
    let mut system_prompt: Option<String> = None;
    let mut max_ctx = KV_CHUNK;
    let mut cache_dir: Option<PathBuf> = None;
    let mut no_cache = false;
    let mut dump_tokens = false;
    let mut dump_logprobs = None;
    let mut verbose = false;
    let mut precision = WeightPrecision::Auto;
    let mut ple_tier = None;
    let mut lm_head = gaudium::engine::lm_head::LmHeadPrecision::Bf16;
    let mut fp8_act: Option<PathBuf> = None;
    let mut fp8_cache: Option<PathBuf> = None;
    let mut kv_dtype = gaudium::verified::KvDtype::KvBf16;
    let mut kv_fp8_values = None;
    let mut kv_scales: Option<PathBuf> = None;
    let mut rope_scaling = gaudium::engine::rope::RopeScaling::default();
    let mut moe_form = gaudium::verified::IkMoeForm::IkMoeAuto;
    let mut moe_cache_mb = 0u64;
    let mut moe_cache_host_mb = 0u64;
    let mut moe_cache_tier = gaudium::engine::qwen3::MoeCacheTier::Auto;
    let mut prefill_opts: Option<String> = None;
    let mut params = Qwen3GenParams::default();
    // (request, raw RGB8?, path / WxH:path): an image belongs to request 0 unless it follows a
    // flag that adds a further request
    let mut image_args: Vec<(CliRequest, bool, String)> = Vec::new();
    let mut image_req = CliRequest::First;
    let mut vision_max_patches = 0u64;
    let mut dump_prompt_ids = false;
    let mut vision_gelu_bf16 = false;
    let mut vision_host = false;
    let mut vision_host_mb = 0u64;
    let mut dump_vision_emb: Option<String> = None;
    // audio clips of request 0 (WAV files, in prompt order) and what the encoder is planned for
    let mut audio_args: Vec<String> = Vec::new();
    let mut audio_max_tokens: Option<u64> = None;
    let mut dump_audio_emb: Option<String> = None;
    let mut repeat = 1usize;
    let mut after_ids_file: Option<String> = None;
    let mut after_prompt: Option<String> = None;
    let mut spec_method: Option<String> = None;
    let mut draft_model: Option<PathBuf> = None;
    let mut draft_k: Vec<u64> = Vec::new();
    let mut oracle_streams: Vec<(String, Vec<usize>)> = Vec::new();
    let mut oracle_corrupt: Vec<usize> = Vec::new();
    let mut tree_spec: Option<String> = None;
    let mut draft_vocab: u64 = 0;
    let mut samplings: Vec<String> = Vec::new();
    let mut compare_k0 = false;
    let mut sweep_draft_k = false;
    let mut build_cache = false;
    let mut build_cache_chunks: Vec<u64> = Vec::new();
    let mut prefill_warm = 0u64;
    let mut request_reset: Option<String> = None;
    let mut prefix_slots = 0u64;
    let mut embed_mode = false;
    let mut embed_batch = gaudium::engine::embed::DEFAULT_EMBED_BATCH;
    let mut embed_pooling: Option<gaudium::model_spec::PoolingType> = None;
    let mut profile_windows: Vec<gaudium::synapse::profiler::ProfileWindow> = Vec::new();
    let mut draft_vocab_set = false;
    let mut draft_fp8: Option<bool> = None;
    let mut draft_head_fp8: Option<bool> = None;
    let mut draft_fp8_act: Option<PathBuf> = None;
    let mut draft_fp8_calibrate: Option<PathBuf> = None;
    let mut gdn_verify: Option<gaudium::engine::step_opts::GdnVerify> = None;
    let mut k0_pipeline: Option<bool> = None;
    let mut k0_hold: Option<u64> = None;
    let mut gdn_fast_rows: Option<bool> = None;
    let mut mtp_gate = false;
    let mut draft_ring: Option<bool> = None;
    let mut draft_gate: Option<f32> = None;
    let mut draft_gate_min: Option<u64> = None;
    let mut draft_gate_cut: Option<f32> = None;
    let mut draft_full_rows: Option<u64> = None;
    let mut draft_share_scratch: Option<bool> = None;
    let mut draft_gate_width: Option<bool> = None;
    let mut draft_block: Option<u64> = None;
    let mut draft_lookup: Option<u64> = None;
    let mut draft_lookup_match: Option<u64> = None;
    let mut draft_lookup_branch: Option<gaudium::verified::LookupMode> = None;
    let mut draft_lookup_branch_min: Option<u64> = None;
    let mut draft_lookup_branch_rows: Option<u64> = None;
    let mut draft_lookup_branch_low: Option<u64> = None;
    let mut draft_gate_fresh: Option<bool> = None;
    let mut draft_lookup_check = false;
    let mut width_sweep = false;
    let mut layer_skip_sched: Option<String> = None;
    let mut direct_h6: Option<PathBuf> = None;
    let mut mg_h6: Option<PathBuf> = None;
    let mut mg_dflash2: Option<PathBuf> = None;
    let mut g4_h6: Option<PathBuf> = None;
    let mut ik2_h6: Option<PathBuf> = None;
    let mut g4_check = false;
    let mut direct_nic = None;
    let mut q3_h6: Option<PathBuf> = None;
    let mut q3_nic: Option<PathBuf> = None;
    // One staged profile for every Direct backend on the stock compute firmware.
    let mut stock_nic: Option<PathBuf> = None;
    let mut direct_g2r1 = None;
    let mut direct_plan = None;
    let mut save_readout = None;
    let mut save_prefill = None;
    let mut resume_prefill = None;
    let mut step_prefill = false;
    let mut df_args = gaudium::dfusion::Arguments::default();
    let mut generation_flags = Vec::new();
    let mut force_list: Vec<Forced> = Vec::new();
    let mut score_rows: Option<gaudium::logprobs::RowFile> = None;
    let mut scored_rows = 0u64;

    let mut i = 0usize;
    while i < args.len() {
        let flag = args[i].as_str();
        let next_val = |idx: &mut usize, name: &str| -> Result<String, String> {
            *idx += 1;
            args.get(*idx)
                .cloned()
                .ok_or_else(|| format!("missing value for {name}"))
        };
        if flag.starts_with("--dfusion-") {
            df_args.set(flag, next_val(&mut i, flag)?)?;
            i += 1;
            continue;
        }
        generation_flags.push(flag);
        match flag {
            "--generate" => {}
            "--q3-direct" | "--q3-direct-nic" | "--direct-nic" => {
                let slot = match flag {
                    "--q3-direct" => &mut q3_h6,
                    "--q3-direct-nic" => &mut q3_nic,
                    _ => &mut stock_nic,
                };
                let path = PathBuf::from(next_val(&mut i, flag)?);
                if path.as_os_str().is_empty() || (flag != "--q3-direct" && !path.is_absolute()) || slot.replace(path).is_some() {
                    return Err(format!("{flag} requires one path and the NIC directory must be absolute"));
                }
            }
            "--q4-step-prefill" => {
                if std::mem::replace(&mut step_prefill, true) {
                    return Err("duplicate --q4-step-prefill".into());
                }
            }
            "--q4-save-prefill" | "--q4-resume-prefill" => {
                let path = next_val(&mut i, flag)?;
                let slot = if flag == "--q4-save-prefill" {
                    &mut save_prefill
                } else {
                    &mut resume_prefill
                };
                if path.is_empty() || slot.replace(PathBuf::from(path)).is_some() {
                    return Err(format!("supply one directory for {flag}"));
                }
            }
            "--q4-direct-g2r1" | "--q4-direct-plan" => {
                let slot = if flag == "--q4-direct-g2r1" {
                    &mut direct_g2r1
                } else {
                    &mut direct_plan
                };
                if slot.replace(next_val(&mut i, flag)?).is_some() {
                    return Err(format!("duplicate {flag}"));
                }
            }
            "--q4-direct-nic" => {
                let path = PathBuf::from(next_val(&mut i, flag)?);
                if !path.is_absolute() || direct_nic.replace(path).is_some() {
                    return Err("--q4-direct-nic requires one absolute deployment directory".into());
                }
            }
            "--q4-save-readout" => {
                let path = next_val(&mut i, flag)?;
                if path.is_empty() || save_readout.replace(PathBuf::from(path)).is_some() {
                    return Err("--q4-save-readout requires one new file".into());
                }
            }
            "--q4-direct" => {
                if direct_h6.is_some() {
                    return Err("duplicate --q4-direct".into());
                }
                direct_h6 = Some(PathBuf::from(next_val(&mut i, "--q4-direct")?));
            }
            "--mg-direct" => {
                if mg_h6.is_some() {
                    return Err("duplicate --mg-direct".into());
                }
                mg_h6 = Some(PathBuf::from(next_val(&mut i, "--mg-direct")?));
            }
            "--mg-dflash2" => {
                if mg_dflash2.is_some() {
                    return Err("duplicate --mg-dflash2".into());
                }
                mg_dflash2 = Some(PathBuf::from(next_val(&mut i, "--mg-dflash2")?));
            }
            "--g4-direct" => {
                if g4_h6.is_some() {
                    return Err("duplicate --g4-direct".into());
                }
                g4_h6 = Some(PathBuf::from(next_val(&mut i, "--g4-direct")?));
            }
            "--g4-direct-check" => g4_check = true,
            "--ik2-direct" => {
                if ik2_h6.is_some() {
                    return Err("duplicate --ik2-direct".into());
                }
                ik2_h6 = Some(PathBuf::from(next_val(&mut i, "--ik2-direct")?));
            }
            "--build-cache" => build_cache = true,
            "--model" => model_dir = Some(PathBuf::from(next_val(&mut i, "--model")?)),
            "--kernels" => kernels_dir = Some(PathBuf::from(next_val(&mut i, "--kernels")?)),
            "--prompt" => prompt = Some(next_val(&mut i, "--prompt")?),
            "--prompt-ids" => prompt_ids_raw = Some(next_val(&mut i, "--prompt-ids")?),
            "--prompt-file" => {
                let path = next_val(&mut i, "--prompt-file")?;
                prompt = Some(
                    std::fs::read_to_string(&path)
                        .map_err(|e| format!("read --prompt-file {path}: {e}"))?,
                );
            }
            "--prompt-ids-file" => {
                let path = next_val(&mut i, "--prompt-ids-file")?;
                let text = std::fs::read_to_string(&path)
                    .map_err(|e| format!("read --prompt-ids-file {path}: {e}"))?;
                if prompt_ids_raw.is_some() {
                    extra_prompt_ids_raw.push(text);
                    image_req = CliRequest::Ids(extra_prompt_ids_raw.len() - 1);
                } else {
                    prompt_ids_raw = Some(text);
                }
            }
            "--also-prompt-file" => {
                let path = next_val(&mut i, "--also-prompt-file")?;
                extra_prompt_texts.push(
                    std::fs::read_to_string(&path)
                        .map_err(|e| format!("read --also-prompt-file {path}: {e}"))?,
                );
                image_req = CliRequest::Text(extra_prompt_texts.len() - 1);
            }
            "--also-prompt-ids-file" => {
                let path = next_val(&mut i, "--also-prompt-ids-file")?;
                extra_prompt_ids_raw.push(
                    std::fs::read_to_string(&path)
                        .map_err(|e| format!("read --also-prompt-ids-file {path}: {e}"))?,
                );
                image_req = CliRequest::Ids(extra_prompt_ids_raw.len() - 1);
            }
            "--chat" => chat = true,
            "--no-think" => no_think = true,
            "--system" => system_prompt = Some(next_val(&mut i, "--system")?),
            "--max-new" => {
                params.max_new = next_val(&mut i, "--max-new")?
                    .parse()
                    .map_err(|_| "invalid --max-new".to_string())?;
            }
            "--max-ctx" => {
                max_ctx = next_val(&mut i, "--max-ctx")?
                    .parse()
                    .map_err(|_| "invalid --max-ctx".to_string())?;
            }
            "--temperature" => {
                params.temperature = next_val(&mut i, "--temperature")?
                    .parse()
                    .map_err(|_| "invalid --temperature".to_string())?;
            }
            "--top-p" => {
                params.top_p = next_val(&mut i, "--top-p")?
                    .parse()
                    .map_err(|_| "invalid --top-p".to_string())?;
            }
            "--top-k" => {
                params.top_k = next_val(&mut i, "--top-k")?
                    .parse()
                    .map_err(|_| "invalid --top-k".to_string())?;
            }
            "--min-p" => {
                params.min_p = next_val(&mut i, "--min-p")?
                    .parse()
                    .map_err(|_| "invalid --min-p".to_string())?;
            }
            "--seed" => {
                params.seed = next_val(&mut i, "--seed")?
                    .parse()
                    .map_err(|_| "invalid --seed".to_string())?;
            }
            "--sampling" => samplings.push(next_val(&mut i, "--sampling")?),
            "--coupled" => {
                params.coupled = parse_switch(&next_val(&mut i, "--coupled")?, "--coupled")?
            }
            "--draft-trunc" => {
                params.draft_trunc =
                    parse_switch(&next_val(&mut i, "--draft-trunc")?, "--draft-trunc")?
            }
            "--sample-check" => params.sample_check = true,
            "--compare-k0" => compare_k0 = true,
            "--sweep-draft-k" => sweep_draft_k = true,
            "--build-cache-chunks" => {
                build_cache_chunks = next_val(&mut i, "--build-cache-chunks")?
                    .split(',')
                    .map(|s| s.trim().parse::<u64>())
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|_| "invalid --build-cache-chunks".to_string())?;
            }
            "--profile-steps" => {
                profile_windows.push(gaudium::synapse::profiler::ProfileWindow::parse(
                    &next_val(&mut i, "--profile-steps")?,
                )?)
            }
            "--prefill-warm" => {
                prefill_warm = next_val(&mut i, "--prefill-warm")?
                    .parse()
                    .map_err(|_| "invalid --prefill-warm".to_string())?;
            }
            "--no-eos" => params.stop_on_eos = false,
            "--image" => image_args.push((image_req, false, next_val(&mut i, "--image")?)),
            "--image-raw" => image_args.push((image_req, true, next_val(&mut i, "--image-raw")?)),
            "--vision-max-patches" => {
                vision_max_patches = next_val(&mut i, "--vision-max-patches")?
                    .parse()
                    .map_err(|_| "invalid --vision-max-patches".to_string())?;
            }
            "--dump-prompt-ids" => dump_prompt_ids = true,
            "--vision-gelu-bf16" => vision_gelu_bf16 = true,
            "--vision-host" => vision_host = true,
            "--vision-host-mb" => {
                vision_host_mb = next_val(&mut i, "--vision-host-mb")?
                    .parse()
                    .map_err(|_| "invalid --vision-host-mb".to_string())?;
            }
            "--dump-vision-emb" => dump_vision_emb = Some(next_val(&mut i, "--dump-vision-emb")?),
            "--audio" => audio_args.push(next_val(&mut i, "--audio")?),
            "--audio-max-tokens" => {
                audio_max_tokens = Some(
                    next_val(&mut i, "--audio-max-tokens")?
                        .parse::<u64>()
                        .ok()
                        .filter(|&n| n <= gaudium::engine::gemma4::audio::MAX_REQUEST_TOKENS)
                        .ok_or("invalid --audio-max-tokens (0 to 16777216)")?,
                );
            }
            "--dump-audio-emb" => dump_audio_emb = Some(next_val(&mut i, "--dump-audio-emb")?),
            "--repeat" => {
                repeat = next_val(&mut i, "--repeat")?
                    .parse()
                    .map_err(|_| "invalid --repeat".to_string())?;
            }
            "--after-ids-file" => after_ids_file = Some(next_val(&mut i, "--after-ids-file")?),
            "--after-prompt-file" => {
                let path = next_val(&mut i, "--after-prompt-file")?;
                after_prompt = Some(
                    std::fs::read_to_string(&path)
                        .map_err(|e| format!("read --after-prompt-file {path}: {e}"))?,
                );
            }
            "--spec" => spec_method = Some(next_val(&mut i, "--spec")?),
            "--layer-skip" => layer_skip_sched = Some(next_val(&mut i, "--layer-skip")?),
            "--k0-first" => compare_k0 = true,
            "--tree" => tree_spec = Some(next_val(&mut i, "--tree")?),
            "--draft-fp8" => {
                draft_fp8 = Some(parse_switch(
                    &next_val(&mut i, "--draft-fp8")?,
                    "--draft-fp8",
                )?)
            }
            "--draft-head" => {
                let s = next_val(&mut i, "--draft-head")?;
                draft_head_fp8 = Some(match s.trim().to_ascii_lowercase().as_str() {
                    "bf16" | "0" | "false" | "off" => false,
                    "fp8" | "1" | "true" | "on" => true,
                    other => {
                        return Err(format!(
                            "invalid --draft-head '{other}' (expected bf16 or fp8)"
                        ));
                    }
                });
            }
            "--draft-fp8-act" => {
                draft_fp8_act = Some(PathBuf::from(next_val(&mut i, "--draft-fp8-act")?))
            }
            "--draft-fp8-calibrate" => {
                draft_fp8_calibrate =
                    Some(PathBuf::from(next_val(&mut i, "--draft-fp8-calibrate")?))
            }
            "--width-sweep" => width_sweep = true,
            "--gdn-fast-rows" => {
                gdn_fast_rows = Some(parse_switch(
                    &next_val(&mut i, "--gdn-fast-rows")?,
                    "--gdn-fast-rows",
                )?)
            }
            "--mtp-gate" => mtp_gate = true,
            "--draft-ring" => {
                draft_ring = Some(parse_switch(
                    &next_val(&mut i, "--draft-ring")?,
                    "--draft-ring",
                )?)
            }
            "--draft-lookup" => {
                let n: u64 = next_val(&mut i, "--draft-lookup")?
                    .parse()
                    .map_err(|_| "invalid --draft-lookup".to_string())?;
                if n > 30 {
                    return Err("--draft-lookup: at most 30 rows".into());
                }
                draft_lookup = Some(n);
            }
            "--draft-lookup-match" => {
                let n: u64 = next_val(&mut i, "--draft-lookup-match")?
                    .parse()
                    .map_err(|_| "invalid --draft-lookup-match".to_string())?;
                if !(2..=16).contains(&n) {
                    return Err("--draft-lookup-match: 2..=16 tokens".into());
                }
                draft_lookup_match = Some(n);
            }
            "--draft-lookup-branch" => {
                use gaudium::verified::LookupMode as M;
                draft_lookup_branch = Some(
                    match next_val(&mut i, "--draft-lookup-branch")?.as_str() {
                        "off" => M::LookTail,
                        "cut" => M::LookCut,
                        "root" => M::LookRoot,
                        _ => return Err("--draft-lookup-branch: off, cut or root".into()),
                    },
                );
            }
            "--draft-lookup-branch-min" => {
                let n: u64 = next_val(&mut i, "--draft-lookup-branch-min")?
                    .parse()
                    .map_err(|_| "invalid --draft-lookup-branch-min".to_string())?;
                if !(1..=16).contains(&n) {
                    return Err("--draft-lookup-branch-min: 1..=16 tokens".into());
                }
                draft_lookup_branch_min = Some(n);
            }
            "--draft-lookup-branch-low" => {
                let n: u64 = next_val(&mut i, "--draft-lookup-branch-low")?
                    .parse()
                    .map_err(|_| "invalid --draft-lookup-branch-low".to_string())?;
                if !(1..=16).contains(&n) {
                    return Err("--draft-lookup-branch-low: 1..=16 tokens".into());
                }
                draft_lookup_branch_low = Some(n);
            }
            "--draft-lookup-branch-rows" => {
                let n: u64 = next_val(&mut i, "--draft-lookup-branch-rows")?
                    .parse()
                    .map_err(|_| "invalid --draft-lookup-branch-rows".to_string())?;
                if n > 31 {
                    return Err("--draft-lookup-branch-rows: at most 31 rows".into());
                }
                draft_lookup_branch_rows = Some(n);
            }
            "--draft-gate-fresh" => {
                draft_gate_fresh = Some(parse_switch(
                    &next_val(&mut i, "--draft-gate-fresh")?,
                    "--draft-gate-fresh",
                )?)
            }
            "--draft-lookup-check" => draft_lookup_check = true,
            "--draft-block" => {
                let n: u64 = next_val(&mut i, "--draft-block")?
                    .parse()
                    .map_err(|_| "invalid --draft-block".to_string())?;
                if !(2..=32).contains(&n) {
                    return Err("--draft-block: a block has 2..=32 rows".into());
                }
                draft_block = Some(n);
            }
            "--draft-gate" => {
                let p: f32 = next_val(&mut i, "--draft-gate")?
                    .parse()
                    .map_err(|_| "invalid --draft-gate".to_string())?;
                if !(p > 0.0 && p < 1.0) {
                    return Err("--draft-gate: a probability above 0 and below 1".into());
                }
                draft_gate = Some(p);
            }
            "--draft-gate-width" => {
                draft_gate_width = Some(parse_switch(
                    &next_val(&mut i, "--draft-gate-width")?,
                    "--draft-gate-width",
                )?)
            }
            "--draft-gate-cut" => {
                let p: f32 = next_val(&mut i, "--draft-gate-cut")?
                    .parse()
                    .map_err(|_| "invalid --draft-gate-cut".to_string())?;
                if !(p > 0.0 && p < 1.0) {
                    return Err("--draft-gate-cut: a probability above 0 and below 1".into());
                }
                draft_gate_cut = Some(p);
            }
            "--draft-share-scratch" => {
                draft_share_scratch = Some(parse_switch(
                    &next_val(&mut i, "--draft-share-scratch")?,
                    "--draft-share-scratch",
                )?)
            }
            "--draft-full-rows" => {
                let n: u64 = next_val(&mut i, "--draft-full-rows")?
                    .parse()
                    .map_err(|_| "invalid --draft-full-rows".to_string())?;
                if n == 0 || n > 32 {
                    return Err("--draft-full-rows: 1..=32 rows".into());
                }
                draft_full_rows = Some(n);
            }
            "--draft-gate-min" => {
                let n: u64 = next_val(&mut i, "--draft-gate-min")?
                    .parse()
                    .map_err(|_| "invalid --draft-gate-min".to_string())?;
                if n > 31 {
                    return Err("--draft-gate-min: at most 31 drafts".into());
                }
                draft_gate_min = Some(n);
            }
            "--k0-pipeline" => {
                k0_pipeline = Some(parse_switch(
                    &next_val(&mut i, "--k0-pipeline")?,
                    "--k0-pipeline",
                )?)
            }
            "--k0-hold" => {
                k0_hold = Some(
                    next_val(&mut i, "--k0-hold")?
                        .parse()
                        .map_err(|_| "invalid --k0-hold (a number of tokens)".to_string())?,
                )
            }
            "--gdn-verify" => {
                let v = next_val(&mut i, "--gdn-verify")?;
                gdn_verify = Some(
                    gaudium::engine::step_opts::GdnVerify::parse(&v)
                        .ok_or_else(|| format!("--gdn-verify '{v}': checkpoint, replay or mme"))?,
                )
            }
            "--draft-vocab" => {
                draft_vocab_set = true;
                draft_vocab = next_val(&mut i, "--draft-vocab")?
                    .parse()
                    .map_err(|_| "invalid --draft-vocab".to_string())?
            }
            "--draft-model" => {
                draft_model = Some(PathBuf::from(next_val(&mut i, "--draft-model")?))
            }
            "--draft-k" => {
                draft_k = next_val(&mut i, "--draft-k")?
                    .split(',')
                    .map(|s| s.trim().parse::<u64>())
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|_| "invalid --draft-k".to_string())?;
            }
            "--oracle-file" => {
                let path = next_val(&mut i, "--oracle-file")?;
                oracle_streams.push((
                    std::fs::read_to_string(&path)
                        .map_err(|e| format!("read --oracle-file {path}: {e}"))?,
                    oracle_corrupt.clone(),
                ));
            }
            "--oracle-corrupt" => {
                oracle_corrupt = next_val(&mut i, "--oracle-corrupt")?
                    .split(',')
                    .map(|s| s.trim().parse::<usize>())
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|_| "invalid --oracle-corrupt".to_string())?;
            }
            "--cache-dir" => cache_dir = Some(PathBuf::from(next_val(&mut i, "--cache-dir")?)),
            "--no-cache" => no_cache = true,
            "--precision" => {
                let s = next_val(&mut i, "--precision")?;
                precision = WeightPrecision::parse(&s).ok_or_else(|| {
                    format!("invalid --precision '{s}' (auto, bf16, fp8, fp8-all, hybrid-moe-fp8, lbf16)")
                })?;
            }
            "--ple-tier" => ple_tier = Some(next_val(&mut i, "--ple-tier")?.parse()?),
            "--lm-head" => {
                let s = next_val(&mut i, "--lm-head")?;
                lm_head = gaudium::engine::lm_head::LmHeadPrecision::parse(&s)
                    .ok_or_else(|| format!("invalid --lm-head '{s}' (bf16, fp8, fp8-amax)"))?;
            }
            "--fp8-act" => fp8_act = Some(PathBuf::from(next_val(&mut i, "--fp8-act")?)),
            "--fp8-cache" => fp8_cache = Some(PathBuf::from(next_val(&mut i, "--fp8-cache")?)),
            "--kv-cache" => {
                let s = next_val(&mut i, "--kv-cache")?;
                (kv_dtype, kv_fp8_values) = gaudium::core::kv_cache::parse_kv_cache(&s)
                    .ok_or_else(|| format!("invalid --kv-cache '{s}' (bf16, bf16-fp8, fp8, k8v4)"))?;
            }
            "--kv-scales" => kv_scales = Some(PathBuf::from(next_val(&mut i, "--kv-scales")?)),
            "--rope-scaling" => {
                rope_scaling = gaudium::engine::rope::RopeScaling::parse(&next_val(&mut i, "--rope-scaling")?)?;
            }
            "--moe-form" => {
                moe_form = match next_val(&mut i, "--moe-form")?.as_str() {
                    "auto" => gaudium::verified::IkMoeForm::IkMoeAuto,
                    "dense" => gaudium::verified::IkMoeForm::IkMoeDense,
                    "routed" => gaudium::verified::IkMoeForm::IkMoeRouted,
                    other => {
                        return Err(format!("invalid --moe-form '{other}' (auto, dense, routed)"))
                    }
                };
            }
            "--moe-cache-mb" => {
                let s = next_val(&mut i, "--moe-cache-mb")?;
                moe_cache_mb = s
                    .parse()
                    .map_err(|_| format!("invalid --moe-cache-mb '{s}' (MiB, 0 = off)"))?;
            }
            "--moe-cache-host-mb" => {
                let s = next_val(&mut i, "--moe-cache-host-mb")?;
                moe_cache_host_mb = s
                    .parse()
                    .map_err(|_| format!("invalid --moe-cache-host-mb '{s}' (MiB, 0 = no cap)"))?;
            }
            "--moe-cache-tier" => moe_cache_tier = next_val(&mut i, "--moe-cache-tier")?.parse()?,
            "--request-reset" => request_reset = Some(next_val(&mut i, "--request-reset")?),
            "--prefix-cache" => {
                let s = next_val(&mut i, "--prefix-cache")?;
                prefix_slots = s
                    .parse()
                    .ok()
                    .filter(|&n| gaudium::verified::ln_prefix_arg_ok(n, MAX_PREFIX_SLOTS))
                    .ok_or_else(|| {
                        format!("invalid --prefix-cache '{s}' (0..={MAX_PREFIX_SLOTS} positions)")
                    })?;
            }
            "--prefill" => {
                let s = next_val(&mut i, "--prefill")?;
                gaudium::engine::qwen3::prefill::PrefillOpts::parse(&s)
                    .map_err(|e| format!("--prefill: {e}"))?;
                prefill_opts = Some(s);
            }
            "--embeddings" => embed_mode = true,
            "--embed-batch" => {
                let s = next_val(&mut i, "--embed-batch")?;
                let raw = s
                    .parse::<u64>()
                    .ok()
                    .filter(|&n| n > 0)
                    .ok_or_else(|| format!("invalid --embed-batch '{s}'"))?;
                embed_batch = gaudium::engine::embed::normalize_embed_batch(raw)?;
            }
            "--pooling" => {
                let s = next_val(&mut i, "--pooling")?;
                embed_pooling = Some(
                    gaudium::model_spec::PoolingType::parse(&s).ok_or_else(|| {
                        format!("invalid --pooling '{s}' (last, mean, cls)")
                    })?,
                );
            }
            "--dump-tokens" => dump_tokens = true,
            "--dump-logprobs" => {
                let v = next_val(&mut i, "--dump-logprobs")?;
                let top = v.parse().ok().filter(|&n| gaudium::logprobs::top_ok(n));
                dump_logprobs = Some(top.ok_or_else(|| format!("--dump-logprobs {v}: 0 to {}", gaudium::logprobs::max_top()))?);
            }
            "--force-tokens-file" => {
                let forced = Forced::parse(&next_val(&mut i, "--force-tokens-file")?)?;
                force_list.push(forced);
            }
            "--score-rows" => {
                let v = next_val(&mut i, "--score-rows")?;
                score_rows = Some(gaudium::logprobs::RowFile::create(Path::new(&v)).map_err(|e| format!("--score-rows {v}: {e}"))?);
            }
            "--verbose" | "-v" => verbose = true,
            other => return Err(format!("unknown argument '{other}'")),
        }
        i += 1;
    }

    if score_rows.is_some() && force_list.is_empty() {
        return Err("--score-rows needs --force-tokens-file".into());
    }
    if let [Forced::Ids(ids)] = &force_list[..] {
        params.force_tokens = Some(ids.clone());
        force_list.clear();
    }
    let df_options = df_args.finish()?;
    if let Some(o) = &df_options {
        if o.model.is_some() || build_cache || embed_mode {
            return Err("DFusion needs generation. Use --dfusion-model only with --serve".into());
        }
        if let Some(dir) = &mg_dflash2 {
            if draft_model.replace(dir.clone()).is_some() {
                return Err("choose one of --mg-dflash2 and --draft-model".into());
            }
        }
        if spec_method.is_none() {
            let method = if draft_model.is_none() {
                "dfusion"
            } else if q3_h6.is_some()
                && !draft_model.as_deref().is_some_and(gaudium::engine::qwen3::spec::dflash2::DFlash2Cfg::names_itself)
            {
                "dspine"
            } else {
                "dflash2"
            };
            spec_method = Some(method.to_owned());
        }
        if direct_h6.is_some() {
            generation_flags.push("--dfusion-file");
            direct_plan.get_or_insert_with(|| "token".to_owned());
            direct_g2r1.get_or_insert_with(|| "reports".to_owned());
        }
        if mg_h6.is_some() {
            mg_dflash2 = draft_model.clone();
        }
    }
    let model_dir =
        model_dir.ok_or_else(|| "missing --model <dir> (or GAUDIUM_MODEL env var)".to_string())?;
    let kernels_dir = kernels_dir
        .ok_or_else(|| "missing --kernels <dir> (or GAUDIUM_KERNELS env var)".to_string())?;

    if save_readout.is_some()
        && (direct_h6.is_none() || direct_plan.as_deref() != Some("token")
            || params.temperature != 0.0 || !matches!(params.max_new, 1..=128)
            || !samplings.is_empty() || generation_flags.iter().any(|&s| matches!(s,
                "--force-tokens-file" | "--also-prompt-file" | "--also-prompt-ids-file")))
    {
        return Err("--q4-save-readout needs --q4-direct-plan token and one unforced greedy request of 1..128 tokens".into());
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    if gaudium::engine::qwen4::direct::prefill_commit_asked()?
        && direct_h6.is_none()
    {
        return Err("GAUDIUM_Q4_DIRECT_PREFILL_COMMIT=1 requires --q4-direct".into());
    }
    // Check the parsed selector too. A prompt or system message can itself
    // be spelled like a flag, so the pre-staging scan is insufficient here.
    if direct_h6.is_some() && (!direct_front || !args.first().is_some_and(|s| s == "--generate")) {
        return Err("--q4-direct requires --generate first without global runtime options except Direct NIC taps".into());
    }
    if direct_h6.is_none() && direct_nic.is_some() {
        return Err("--q4-direct-nic requires --q4-direct".into());
    }
    if direct_h6.is_none() && (direct_g2r1.is_some() || direct_plan.is_some()) {
        return Err("--q4-direct-g2r1 and --q4-direct-plan require --q4-direct".into());
    }
    let direct_comparison = direct_h6.is_some()
        || save_prefill.is_some()
        || resume_prefill.is_some()
        || step_prefill;
    let (q3_nic, [mg_nic, g4_nic, ik2_nic]) = gaudium::observatory::stock_profiles(stock_nic, q3_nic, q3_h6.is_some(), [mg_h6.is_some(), g4_h6.is_some(), ik2_h6.is_some()])?;
    gaudium::observatory::validate_targets(&[
        (direct_h6.is_some(), direct_nic.is_some()),
        (q3_h6.is_some(), q3_nic.is_some()),
        (mg_h6.is_some(), mg_nic.is_some()),
        (g4_h6.is_some(), g4_nic.is_some()),
        (ik2_h6.is_some(), ik2_nic.is_some()),
    ])?;
    if mg_dflash2.is_some() && mg_h6.is_none() {
        return Err("--mg-dflash2 requires --mg-direct".into());
    }
    if g4_check && g4_h6.is_none() {
        return Err("--g4-direct-check requires --g4-direct".into());
    }
    if ik2_h6.is_some() {
        if direct_h6.is_some() || q3_h6.is_some() || mg_h6.is_some() || g4_h6.is_some() || save_prefill.is_some() || resume_prefill.is_some() || step_prefill {
            return Err("--ik2-direct cannot be combined with another Direct backend".into());
        }
        if !direct_front || !args.first().is_some_and(|a| a == "--generate") {
            return Err("--ik2-direct requires --generate first without global runtime options".into());
        }
        if build_cache {
            return Err("Direct Inkling 2 builds no recipes".into());
        }
    }
    if g4_h6.is_some() {
        if direct_h6.is_some() || q3_h6.is_some() || mg_h6.is_some() || save_prefill.is_some() || resume_prefill.is_some() || step_prefill {
            return Err("--g4-direct cannot be combined with another Direct backend".into());
        }
        if !direct_front || !args.first().is_some_and(|a| a == "--generate") {
            return Err("--g4-direct requires --generate first without global runtime options".into());
        }
        if build_cache {
            return Err("Direct Gemma 4 builds no recipes".into());
        }
    }
    if mg_h6.is_some() {
        if direct_h6.is_some() || q3_h6.is_some() || save_prefill.is_some() || resume_prefill.is_some() || step_prefill {
            return Err("--mg-direct cannot be combined with another Direct backend".into());
        }
        if !direct_front || !args.first().is_some_and(|a| a == "--generate") {
            return Err("--mg-direct requires --generate first without global runtime options".into());
        }
        if spec_method.as_deref().is_some_and(|method|
            df_options.is_none() || !matches!(method, "dfusion" | "dflash2"))
        {
            return Err("Direct Muse Glimmer accepts --mg-dflash2 for the assistant or --dfusion-file for a seed".into());
        }
        if max_ctx > 1_048_576 {
            return Err("Direct Muse Glimmer supports --max-ctx up to 1048576".into());
        }
    }
    if q3_h6.is_some() {
        if direct_comparison || !direct_front || !args.first().is_some_and(|a| a == "--generate") {
            return Err("--q3-direct requires --generate first, with only optional NIC taps and no other backend".into());
        }
        if build_cache || !profile_windows.is_empty() || audio_max_tokens.is_some_and(|n| n != 0) {
            return Err("Direct Qwen3 does not build recipes, profile Synapse steps or accept audio".into());
        }
    }
    if direct_comparison {
        if !cfg!(all(target_os = "linux", target_arch = "x86_64")) {
            return Err("Qwen4 direct comparisons require Linux x86-64".into());
        }
        if resume_prefill.is_some() && profile_windows.iter().any(|w| w.prefill) {
            return Err("restored prefixes have no prefill steps to profile".into());
        }
        if direct_h6.is_some() && spec_method.as_deref().is_some_and(|m| !matches!(m, "dflash2" | "dfusion")) {
            return Err("Direct Qwen4 supports DFlash2 or a DFusion seed".into());
        }
        if direct_h6.is_some() && (!image_args.is_empty() || vision_max_patches > 0) {
            vision_host = true;
        }
        check_direct_options(&generation_flags, params.temperature, precision, max_ctx)?;
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        if direct_h6.is_some() || resume_prefill.is_some() || step_prefill {
            use gaudium::engine::qwen4::direct::validate_sampler;
            validate_sampler(&params)?;
            for raw in &samplings {
                validate_sampler(&parse_sampling(raw, &params)?)?;
            }
        }
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    let direct_options = gaudium::engine::qwen4::direct::Options::choose(
        direct_g2r1.as_deref(),
        direct_plan.as_deref(),
        save_readout.is_some() || save_prefill.is_some() || resume_prefill.is_some()
            || !profile_windows.is_empty() || direct_nic.is_some(),
    )?;

    // the model's text resources: a checkpoint directory or a GGUF file
    let text = gaudium::model_text::ModelText::open(&model_dir)?;
    // with the model's description, a tokenizer naming ids past its embedding rows is refused
    let tok = std::sync::Arc::new(match text.spec() {
        Ok(spec) => text.tokenizer_for(&spec)?,
        Err(_) => text.tokenizer()?,
    });
    // tokens the checkpoint must never emit, where the Direct engine does not mask them itself
    let direct_generation = q3_h6.is_some() || direct_h6.is_some() || mg_h6.is_some() || g4_h6.is_some() || ik2_h6.is_some();
    if let Some(spec) = text.spec().ok().filter(|s| direct_generation && !gaudium::engine::direct_masks_suppressed(s.family)) {
        let ids = text.suppressed_ids()?;
        if !ids.is_empty() {
            params.penalties.vocab = gaudium::verified::pen_emit_vocab(spec.vocab, tok.vocab_size() as u64);
            params.penalties.ban(&ids)?;
        }
    }
    let is_inkling2 = text
        .spec()
        .is_ok_and(|s| s.family == gaudium::model_spec::ModelFamily::Inkling2);
    let is_qwen4 = text
        .spec()
        .is_ok_and(|s| s.family == gaudium::model_spec::ModelFamily::Qwen4Moe);
    if direct_comparison && !is_qwen4 {
        return Err("Qwen4 Direct-SCAL and prefill comparisons require Qwen4-35B-A3B".into());
    }
    // `--chat`: the family's built-in chat form, or the model's own template (`mt_cli_chat`)
    let builtin_chat = text.spec().map_or(true, |s| has_builtin_chat_form(s.family));
    let one_turn = if gaudium::verified::mt_cli_wants_template(chat, builtin_chat) {
        gaudium::server::OneTurnTemplate::load(&text)?
    } else {
        None
    };
    let chat_form = gaudium::verified::mt_cli_chat(
        tok.token_id("<|turn>").is_some(),
        builtin_chat,
        one_turn.is_some(),
    );
    let gemma_closes = text
        .chat_template_source()
        .is_some_and(|t| gemma4_template_closes_thought(&t));
    // a Qwen4 checkpoint encodes chats with its segment protocol, as the server does
    let qwen4_protocol = text.uses_qwen4_protocol();
    let generation_eos = text.generation_eos_ids();
    drop(text);
    for id in tok.token_id("<|im_end|>").into_iter().chain(generation_eos) {
        if !params.extra_eos_ids.contains(&id) {
            params.extra_eos_ids.push(id);
        }
    }
    // Image input: prepare on the host first, so the tower is planned for these image sizes.
    // `request_images[r]`: the images of request r (request 0, the further token-ID requests in
    // order, then the further text requests in order: the order of `all_prompts` below).
    if after_ids_file.is_some() && after_prompt.is_some() {
        return Err("give --after-ids-file or --after-prompt-file, not both".into());
    }
    let n_ids = extra_prompt_ids_raw.len();
    let n_requests = 1 + n_ids + extra_prompt_texts.len();
    let mut request_images: Vec<Option<gaudium::vision::cli::CliImages>> = Vec::new();
    for r in 0..n_requests {
        let args: Vec<(bool, String)> = image_args
            .iter()
            .filter(|(q, _, _)| q.index(n_ids) == r)
            .map(|(_, raw, a)| (*raw, a.clone()))
            .collect();
        request_images.push(gaudium::vision::cli::prepare_cli_images(
            &model_dir,
            &args,
            vision_max_patches,
        )?);
    }
    let vision_in = request_images[0].as_ref();
    let prompt = match (vision_in, prompt) {
        (Some(v), p) if prompt_ids_raw.is_none() => {
            let text = p.unwrap_or_else(|| "Describe this image.".to_string());
            // Qwen4 `--chat` emits image blocks as control segments inside `encode_text` so
            // special tokens are recognized without exposing user prose to special-token parsing.
            Some(if chat && qwen4_protocol {
                text
            } else {
                v.with_placeholders(&text)
            })
        }
        (_, p) => p,
    };
    // Audio input (request 0): the frontend's features of every clip, and their placeholder runs
    // in a text prompt (token-ID prompts carry them already).
    let mut audio_clips: Vec<gaudium::audio::ClipFeatures> = Vec::new();
    if !audio_args.is_empty() {
        let tokens = audio_max_tokens.unwrap_or(gaudium::engine::gemma4::audio::DEFAULT_CLIP_TOKENS);
        let (dims, budget) = gaudium::engine::gemma4::audio::audio_model(&model_dir, tokens)?
            .ok_or("--audio: this model has no audio input")?;
        for path in &audio_args {
            let bytes = std::fs::read(path).map_err(|e| format!("read {path}: {e}"))?;
            audio_clips.push(
                gaudium::engine::gemma4::audio::clip_from_wav(&dims, &budget, &bytes)
                    .map_err(|e| format!("{path}: {}", e.reason()))?,
            );
        }
    }
    let prompt = match prompt {
        // a clip without a prompt is asked for its transcription (as an image is described)
        p if !audio_clips.is_empty() && prompt_ids_raw.is_none() => {
            let tokens: Vec<usize> = audio_clips.iter().map(|c| c.tokens).collect();
            Some(gaudium::audio::with_placeholders(
                p.as_deref().unwrap_or("Transcribe this audio clip."),
                &tokens,
            ))
        }
        p => p,
    };
    let parse_ids_csv = |csv: &str| -> Result<Vec<i32>, String> {
        csv.split(|c: char| c == ',' || c.is_whitespace())
            .filter(|s| !s.trim().is_empty())
            .map(|s| {
                s.trim()
                    .parse::<i32>()
                    .map_err(|_| format!("invalid token id '{s}'"))
            })
            .collect::<Result<Vec<_>, _>>()
    };
    // a text prompt as token ids, through the chat form when `--chat` is given
    let encode_text =
        |raw_prompt: String, imgs: Option<&gaudium::vision::cli::CliImages>| -> Result<Vec<i32>, String> {
            use gaudium::verified::MtChatForm;
            let sys = system_prompt.as_deref();
            // Qwen4: the prompt and system text are data, so control-token strings in them stay
            // text; image placeholders are emitted as control segments.
            if chat && qwen4_protocol {
                let (n_images, block) = match imgs {
                    Some(v) => (v.images.len(), v.spec.image_block.as_str()),
                    None => (0, ""),
                };
                return gaudium::model_text::encode_qwen4_one_turn_with_images(
                    &tok,
                    &raw_prompt,
                    sys,
                    !no_think,
                    n_images,
                    block,
                );
            }
            let formatted = match (chat, chat_form) {
                (false, _) => raw_prompt,
                (true, MtChatForm::MtChatGemma) => {
                    format_gemma4_chat(&raw_prompt, sys, !no_think, gemma_closes)
                }
                (true, MtChatForm::MtChatChatml) => format_qwen3_chat(&raw_prompt, sys, !no_think),
                (true, MtChatForm::MtChatTemplate) => one_turn
                    .as_ref()
                    .ok_or("--chat: the model's chat template was not loaded")?
                    .render(&raw_prompt, sys, !no_think)?,
                (true, MtChatForm::MtChatNone) => {
                    return Err("--chat: the model has no chat template".into())
                }
            };
            Ok(tok.encode(&formatted, true))
        };
    let prompt_ids: Vec<i32> = if let Some(csv) = prompt_ids_raw {
        parse_ids_csv(&csv)?
    } else {
        encode_text(
            prompt.unwrap_or_else(|| "The capital of France is".to_string()),
            vision_in,
        )?
    };
    // `--also-prompt-file`: more text requests for the same loaded engine
    let extra_text_ids: Vec<Vec<i32>> = extra_prompt_texts
        .into_iter()
        .enumerate()
        .map(|(k, text)| match &request_images[1 + n_ids + k] {
            Some(v) if chat && qwen4_protocol => encode_text(text, Some(v)),
            Some(v) => encode_text(v.with_placeholders(&text), None),
            None => encode_text(text, None),
        })
        .collect::<Result<_, _>>()?;
    // `--after-prompt-file`: a text request after all others, formatted like --prompt
    let after_ids: Option<Vec<i32>> = match (&after_prompt, &after_ids_file) {
        (Some(text), _) => Some(encode_text(text.clone(), None)?),
        (None, Some(path)) => Some(gaudium::vision::cli::parse_ids(
            &std::fs::read_to_string(path)
                .map_err(|e| format!("read --after-ids-file {path}: {e}"))?,
        )?),
        (None, None) => None,
    };
    let prompt_ids = match vision_in {
        Some(v) => v.expand_prompt(&prompt_ids)?,
        None => prompt_ids,
    };
    if verbose {
        eprintln!(
            "[gaudium] prompt_tokens={} ids={:?}",
            prompt_ids.len(),
            &prompt_ids[..prompt_ids.len().min(32)]
        );
    }

    let mut cfg = Qwen3Config::new(model_dir, kernels_dir);
    cfg.max_ctx = max_ctx;
    cfg.q4_save_prefill = save_prefill;
    cfg.q4_resume_prefill = resume_prefill;
    cfg.q4_step_prefill = step_prefill;
    // the encoder is planned when a clip is given (a request's clips up to the processor's cut)
    cfg.audio_max_tokens = audio_max_tokens.unwrap_or(if audio_clips.is_empty() {
        0
    } else {
        gaudium::engine::gemma4::audio::DEFAULT_CLIP_TOKENS
    });
    cfg.cache_dir = cache_dir;
    cfg.no_cache = no_cache;
    cfg.verbose = verbose;
    cfg.precision = precision;
    cfg.ple_tier = ple_tier;
    cfg.lm_head = lm_head;
    cfg.fp8_act = fp8_act;
    cfg.fp8_cache = fp8_cache;
    cfg.kv_dtype = kv_dtype;
    cfg.kv_fp8_values = kv_fp8_values;
    cfg.kv_scales = kv_scales;
    cfg.rope_scaling = rope_scaling;
    cfg.moe_form = moe_form;
    cfg.moe_routed = matches!(moe_form, gaudium::verified::IkMoeForm::IkMoeRouted);
    cfg.moe_cache_mb = moe_cache_mb;
    cfg.moe_cache_host_mb = moe_cache_host_mb;
    cfg.moe_cache_tier = moe_cache_tier;
    cfg.prefill_warm_rows = prefill_warm;
    cfg.request_reset = request_reset;
    cfg.prefix_slots = prefix_slots;
    cfg.prefix_cache_asked = prefix_slots > 0;
    cfg.embed_mode = embed_mode;
    cfg.embed_batch = embed_batch;
    cfg.embed_pooling = embed_pooling;
    if let Some(v) = draft_fp8 {
        cfg.step.draft_fp8 = Some(v);
    }
    if let Some(v) = draft_head_fp8 {
        cfg.step.draft_head_fp8 = Some(v);
    }
    if draft_fp8_act.is_some() {
        cfg.step.draft_fp8_act = draft_fp8_act;
    }
    cfg.step.draft_fp8_calibrate = draft_fp8_calibrate;
    if let Some(v) = gdn_verify {
        cfg.step.gdn_verify = v;
        cfg.step.gdn_verify_asked = true;
    }
    if let Some(v) = k0_pipeline {
        cfg.step.k0_pipeline = v;
    }
    if let Some(v) = k0_hold {
        cfg.step.k0_hold = v;
    }
    if gdn_fast_rows.is_some() {
        cfg.step.gdn_fast_rows = gdn_fast_rows;
    }
    if draft_ring.is_some() {
        cfg.step.draft_ring = draft_ring;
    }
    if draft_gate.is_some() {
        cfg.step.draft_gate = draft_gate;
    }
    if draft_gate_min.is_some() {
        cfg.step.draft_gate_min = draft_gate_min;
    }
    if draft_gate_cut.is_some() {
        cfg.step.draft_gate_cut = draft_gate_cut;
    }
    if draft_full_rows.is_some() {
        cfg.step.draft_full_rows = draft_full_rows;
    }
    if draft_share_scratch.is_some() {
        cfg.step.draft_share_scratch = draft_share_scratch;
    }
    if draft_gate_width.is_some() {
        cfg.step.draft_gate_width = draft_gate_width;
    }
    if draft_block.is_some() {
        cfg.step.draft_block = draft_block;
    }
    if draft_lookup.is_some() {
        cfg.step.draft_lookup = draft_lookup;
    }
    if draft_lookup_match.is_some() {
        cfg.step.draft_lookup_match = draft_lookup_match;
    }
    if draft_lookup_branch.is_some() {
        cfg.step.draft_lookup_branch = draft_lookup_branch;
    }
    if draft_lookup_branch_min.is_some() {
        cfg.step.draft_lookup_branch_min = draft_lookup_branch_min;
    }
    if draft_lookup_branch_rows.is_some() {
        cfg.step.draft_lookup_branch_rows = draft_lookup_branch_rows;
    }
    if draft_lookup_branch_low.is_some() {
        cfg.step.draft_lookup_branch_low = draft_lookup_branch_low;
    }
    if draft_gate_fresh.is_some() {
        cfg.step.draft_gate_fresh = draft_gate_fresh;
    }
    if draft_lookup_check {
        cfg.step.draft_lookup_check = true;
    }
    if mtp_gate {
        cfg.step.mtp_gate = true;
    }
    if draft_vocab_set
        && (direct_generation
            || matches!(spec_method.as_deref(), Some("dspine" | "dflash2"))
            || (spec_method.as_deref() == Some("mtp") && is_qwen4))
    {
        // the block drafters' and Qwen4 MTP's readout rows (other MTP heads take their own below)
        cfg.step.draft_vocab = Some(draft_vocab);
        draft_vocab = 0;
    }
    if !profile_windows.is_empty() {
        // The profiler template must be in the environment before the device opens, and node
        // names reach the trace only from recipes compiled in this process.
        if !direct_generation {
            gaudium::synapse::profiler::setup_env();
            cfg.no_cache = true;
        }
        cfg.step.profile = profile_windows;
    }
    cfg.prefill = prefill_opts;
    let with_images: Vec<&gaudium::vision::cli::CliImages> = request_images.iter().flatten().collect();
    if df_options.is_some() && ((!direct_generation && !with_images.is_empty()) || !audio_clips.is_empty()) {
        return Err("DFusion supports text generation and Direct host images".into());
    }
    cfg.vision_gelu_bf16 = vision_gelu_bf16;
    if !with_images.is_empty() {
        gaudium::vision::cli::configure_requests(&with_images, &mut cfg, vision_max_patches);
    } else if vision_max_patches > 0 {
        cfg.vision_max_patches = vision_max_patches;
    }
    if vision_host {
        cfg.vision_device = gaudium::verified::VisDevice::VisHost;
        cfg.vision_precompile.clear();
    }
    cfg.vision_host_budget_bytes = vision_host_mb.saturating_mul(1 << 20);
    // audio soft tokens land in the image path's feature buffer: an audio run plans the image
    // path too (the largest image of --vision-max-patches, else the server's default)
    if cfg.audio_max_tokens > 0 && cfg.vision_max_patches == 0 {
        cfg.vision_max_patches = if vision_max_patches > 0 {
            vision_max_patches
        } else {
            gaudium::server::DEFAULT_VISION_MAX_PATCHES
        };
    }
    let sweep_widths: Vec<u64> = draft_k.clone();
    if let Some(method) = spec_method {
        // (Inkling 2's MTP head and Qwen4-MoE drafters take their engine's own widths)
        let engine_widths = (method == "mtp" && (is_inkling2 || is_qwen4))
            || (method == "dflash2" && is_qwen4);
        if draft_k.is_empty() && !engine_widths {
            draft_k.push(match method.as_str() {
                "dflash2" | "dfusion" if mg_h6.is_some() => 15,
                "dflash2" | "dfusion" => 7,
                "mtp" | "assistant" => 4,
                "layerskip" => {
                    let is_moe = gaudium::model_spec::ModelSpec::from_config_file(
                        cfg.model_dir.join("config.json"),
                    )
                    .ok()
                    .is_some_and(|s| s.is_moe());
                    if is_moe { 2 } else { 1 }
                }
                _ => 15,
            });
        }
        // a draft tree: one step verifies all its nodes (rows = nodes, so `nodes - 1` drafts)
        let tree = match &tree_spec {
            Some(t) if method == "mtp" || method == "oracle" => {
                let shape = gaudium::tree::parse_tree_spec(t).map_err(|e| e.to_string())?;
                draft_k = vec![(shape.n_nodes() as u64).saturating_sub(1)];
                Some(shape)
            }
            Some(_) => return Err("--tree needs --spec mtp or --spec oracle".into()),
            None => None,
        };
        let known_streams = || -> Result<Vec<OracleRequest>, String> {
            let mut requests = Vec::new();
            for (csv, corrupt) in &oracle_streams {
                requests.push(OracleRequest {
                    stream: parse_ids_csv(csv)?,
                    corrupt: corrupt.clone(),
                });
            }
            Ok(requests)
        };
        if draft_vocab > 0 && method != "mtp" {
            return Err("--draft-vocab needs --spec mtp, dspine or dflash2".into());
        }
        let method = match method.as_str() {
            "dfusion" if (df_options.is_some() || build_cache) && draft_model.is_none() => SpecMethod::DFusion,
            "dfusion" => return Err("--spec dfusion requires --dfusion-file and no --draft-model".into()),
            "mtp" => SpecMethod::Mtp {
                reference: if tree.is_some() {
                    known_streams()?.into_iter().map(|r| r.stream).collect()
                } else {
                    Vec::new()
                },
                tree,
                draft_vocab,
            },
            "oracle" if tree.is_some() => SpecMethod::OracleTree {
                requests: known_streams()?,
                shape: tree.expect("checked"),
            },
            "dspine" => SpecMethod::DSpine {
                draft_model: draft_model
                    .ok_or_else(|| "--spec dspine needs --draft-model <dir>".to_string())?,
            },
            "dflash2" => SpecMethod::DFlash2 {
                draft_model: draft_model
                    .ok_or_else(|| "--spec dflash2 needs --draft-model <dir>".to_string())?,
            },
            "assistant" => SpecMethod::Assistant {
                // a size's drafter is published beside it as `<model>-assistant`
                draft_model: draft_model.unwrap_or_else(|| {
                    let mut name = cfg
                        .model_dir
                        .as_os_str()
                        .to_string_lossy()
                        .trim_end_matches('/')
                        .to_owned();
                    name.push_str("-assistant");
                    PathBuf::from(name)
                }),
            },
            "layerskip" => SpecMethod::LayerSkip {
                schedule: layer_skip_sched.clone().unwrap_or_default(),
            },
            "oracle" => {
                let mut requests = Vec::new();
                for (csv, corrupt) in &oracle_streams {
                    requests.push(OracleRequest {
                        stream: parse_ids_csv(csv)?,
                        corrupt: corrupt.clone(),
                    });
                }
                SpecMethod::Oracle { requests }
            }
            other => {
                return Err(format!(
                    "unknown --spec method '{other}' (dspine, dfusion, dflash2, mtp, assistant, layerskip, oracle)"
                ))
            }
        };
        if layer_skip_sched.is_some() && !matches!(method, SpecMethod::LayerSkip { .. }) {
            return Err("--layer-skip needs --spec layerskip".into());
        }
        cfg.spec = Some(SpecConfig { method, draft_k });
    } else if draft_model.is_some()
        || !draft_k.is_empty()
        || !oracle_streams.is_empty()
        || tree_spec.is_some()
        || draft_vocab > 0
        || layer_skip_sched.is_some()
    {
        return Err(
            "--draft-model / --draft-k / --oracle-file / --tree / --draft-vocab / --layer-skip need --spec <method>"
                .into(),
        );
    }

    // The requests, built on the host before anything is loaded (a malformed one fails here,
    // also under --build-cache). Every `--prompt-ids-file` after the first is one more request served by the same loaded engine.
    let mut all_prompts: Vec<Vec<i32>> = vec![prompt_ids];
    for csv in &extra_prompt_ids_raw {
        all_prompts.push(parse_ids_csv(csv)?);
    }
    all_prompts.extend(extra_text_ids);
    // a further request's image-pad placeholders become its images' token runs
    gaudium::vision::cli::expand_requests(&mut all_prompts[1..], &request_images[1..])?;
    if !force_list.is_empty() {
        let runs = if width_sweep || sweep_draft_k { 2 } else { samplings.len().max(1) };
        check_forced(&force_list, all_prompts.len(), runs)?;
    }
    if dump_prompt_ids {
        write_prompt_ids(io::stderr().lock(), &all_prompts, after_ids.as_deref())
            .map_err(|e| format!("write prompt IDs: {e}"))?;
    }
    if let Some(path) = env::var_os("GAUDIUM_Q4_CAPTURE_W12").or_else(|| env::var_os("GAUDIUM_Q4_CAPTURE_HOT")) {
        if build_cache || params.max_new < 2 || all_prompts.len() != 1 || Path::new(&path).exists() {
            return Err("Qwen4 capture requires a new path, one prompt and at least two generated tokens".into());
        }
    }

    // `--build-cache`: compile this configuration's recipes without the card (SynapseAI is
    // initialized, the device is never acquired), then exit. With `--build-cache-chunks` the
    // speculative step recipes of exactly those KV chunk counts are compiled (the routed
    // mixture-of-experts steps take tens of seconds each); without it, every recipe a load of
    // this configuration uses.
    if build_cache {
        if cfg.spec.as_ref().is_some_and(|s| matches!(s.method, SpecMethod::DFusion)) {
            gaudium::dfusion::check_seed(&cfg)?;
        }
        if cfg.weight_patch.is_some() { return Err("--weight-patch requires a weight load".into()); }
        if !build_cache_chunks.is_empty() {
            return gaudium::engine::qwen3::build_cache(&cfg, &build_cache_chunks);
        }
        // the requests (in `all_prompts` order, then the --after request), for an engine whose
        // recipes depend on them
        let none: &[gaudium::vision::PreparedImage] = &[];
        let requests: Vec<gaudium::engine::BuildRequest> = all_prompts
            .iter()
            .enumerate()
            .map(|(r, p)| gaudium::engine::BuildRequest {
                prompt: p,
                images: request_images[r].as_ref().map_or(none, |v| &v.images),
            })
            .chain(after_ids.iter().map(|p| gaudium::engine::BuildRequest {
                prompt: p,
                images: none,
            }))
            .collect();
        return gaudium::engine::build_cache(&cfg, &requests);
    }
    if !build_cache_chunks.is_empty() {
        return Err("--build-cache-chunks needs --build-cache".into());
    }

    // `--mind-reader auto`: a one-shot run reads the probes the server made for this checkpoint
    // and precision; it makes none itself
    cfg.probes_file = gaudium::engine::insight::calibrate::cached(
        None,
        &cfg,
        "they are calibrated by `gaudium --serve` when it loads the model",
    )
    .probes_file;
    if let Some(direct) = direct_cli_engine(
        ik2_h6.is_some(),
        g4_h6.is_some(),
        g4_check,
        mg_h6.is_some(),
        q3_h6.is_some(),
        cfg.embed_mode,
        direct_h6.is_some(),
    ) {
        gaudium::engine::option_support::check_direct_load(&cfg, direct)?;
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    if let Some(h6) = [&g4_h6, &mg_h6, &q3_h6].into_iter().find_map(|h| h.as_deref()).or(direct_h6.as_deref()) {
        gaudium::engine::first_scales::ensure(&cfg, h6, false)?;
    }
    // (a Direct engine reads edited weights from a folder of their own, which is there until the end)
    let (cfg, _edited) = if ik2_h6.is_some() || g4_h6.is_some() || mg_h6.is_some() || q3_h6.is_some() || direct_h6.is_some() {
        gaudium::weight_patch::view::direct(&cfg, &Default::default(), None)?
    } else {
        (cfg, None)
    };
    let dfusion = df_options.map(|opts| {
        gaudium::dfusion::Runtime::open(opts, &cfg, direct_generation, tok.clone())
    }).transpose()?;
    // Stop requests (SIGINT/SIGTERM) end generation between synced launches, never mid-launch.
    gaudium::signals::install();
    if let (Some(h6), true) = (g4_h6.as_deref(), g4_check) {
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            if all_prompts.len() != 1 {
                return Err("--g4-direct-check runs one prompt".into());
            }
            return gaudium::engine::gemma4::direct::check(&cfg, h6, &all_prompts[0], params.max_new);
        }
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        { let _ = h6; return Err("--g4-direct requires Linux x86-64".into()); }
    }
    let mut engine: Box<dyn GenEngine> = if let Some(h6) = ik2_h6.as_deref() {
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        { gaudium::engine::inkling2::direct::worker::load(&cfg, h6, ik2_nic.as_deref())? }
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        { let _ = h6; return Err("--ik2-direct requires Linux x86-64".into()); }
    } else if let Some(h6) = g4_h6.as_deref() {
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        { gaudium::engine::gemma4::direct::load(&cfg, h6, g4_nic.as_deref())? }
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        { let _ = h6; return Err("--g4-direct requires Linux x86-64".into()); }
    } else if let Some(h6) = mg_h6.as_deref() {
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            match mg_dflash2.as_deref() {
                Some(dir) => gaudium::engine::muse_glimmer::direct::load_spec(&cfg, h6, dir, mg_nic.as_deref())?,
                None => gaudium::engine::muse_glimmer::direct::load(&cfg, h6, mg_nic.as_deref())?,
            }
        }
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        { let _ = h6; return Err("--mg-direct requires Linux x86-64".into()); }
    } else if let Some(h6) = q3_h6.as_deref() {
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        { gaudium::engine::qwen3::direct::load(&cfg, h6, q3_nic.as_deref(), cfg.vision_max_patches > 0)? }
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        { let _ = h6; return Err("--q3-direct requires Linux x86-64".into()); }
    } else if let Some(h6) = direct_h6.as_deref() {
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            gaudium::engine::qwen4::direct::load_with_profile(
                &cfg,
                h6,
                None,
                direct_options,
                save_readout.as_deref(),
                direct_nic.as_deref(),
            )?
        }
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        {
            let _ = h6;
            return Err("--q4-direct requires Linux x86-64".into());
        }
    } else {
        load_engine(&cfg)?
    };
    if let Some(v) = vision_in {
        engine.set_request_images(v.images.clone())?;
    }
    engine.set_request_audio(audio_clips.clone())?;

    // Sampler settings every request runs under (`--sampling`, else the single base setting).
    let mut settings: Vec<Qwen3GenParams> = Vec::new();
    for raw in &samplings {
        settings.push(parse_sampling(raw, &params)?);
    }
    if settings.is_empty() {
        settings.push(params.clone());
    }
    // `--sweep-draft-k`: every setting once per listed width (fixed), then with the width policy
    if sweep_draft_k {
        let widths: Vec<u64> = cfg.spec.as_ref().map_or(Vec::new(), |s| s.draft_k.clone());
        if widths.len() < 2 {
            return Err("--sweep-draft-k needs --spec with several --draft-k widths".into());
        }
        let base = std::mem::take(&mut settings);
        for p in base {
            for &k in &widths {
                let mut fixed = p.clone();
                fixed.spec_k = Some(k);
                settings.push(fixed);
            }
            settings.push(p);
        }
    }
    let multi = all_prompts.len() * settings.len() > 1 || width_sweep;
    let mut replies: Vec<Vec<i32>> = Vec::new();
    // `--compare-k0`: the K=0 stream of a (request, sampler setting); settings that differ only
    // in how drafts are drawn share it.
    type K0Key = (usize, u32, u64, u32, u32, u64, bool);
    let mut k0_streams: Vec<(K0Key, Vec<i32>)> = Vec::new();
    // one run per (request, sampler setting); `--width-sweep`: once per fixed verify width of
    // `--draft-k`, then once with the width policy
    let mut forced: Vec<Option<u64>> = Vec::new();
    if width_sweep {
        forced.extend(sweep_widths.iter().map(|&k| Some(k)));
    }
    forced.push(None);
    let runs: Vec<(usize, usize, Option<u64>)> = (0..all_prompts.len())
        .flat_map(|p| (0..settings.len()).map(move |s| (p, s)))
        .flat_map(|(p, s)| forced.iter().map(move |&f| (p, s, f)))
        .collect();
    for (prompt_idx, set_idx, force_k) in runs {
        let mut run_params = prompt_params(&settings[set_idx], prompt_idx);
        run_params.force_draft_k = force_k;
        if let Some(ids) = force_list.get(prompt_idx).and_then(|f| f.ids(&replies)) {
            run_params.max_new = ids.len() as u64;
            run_params.stop_on_eos = false;
            run_params.force_tokens = Some(ids.to_vec());
        }
        let (prompt_ids, params) = (&all_prompts[prompt_idx], &run_params);
        if width_sweep {
            match force_k {
                Some(k) => eprintln!("[gaudium] width sweep: fixed verify width K={k}"),
                None => eprintln!("[gaudium] width sweep: width policy"),
            }
        }
        if gaudium::signals::term_requested() {
            break;
        }
        if multi {
            eprintln!(
                "[gaudium] request {prompt_idx}: prompt_tokens={} sampling: {}{}",
                prompt_ids.len(),
                sampling_label(params),
                match params.spec_k {
                    Some(k) => format!(" | fixed draft width K={k}"),
                    None if sweep_draft_k => " | width policy".to_string(),
                    None => String::new(),
                }
            );
        }
        // `--compare-k0`: the reference stream first, on the same engine's non-speculative path
        let k0_key: K0Key = (
            prompt_idx,
            params.temperature.max(0.0).to_bits(),
            params.top_k,
            params.top_p.to_bits(),
            params.min_p.to_bits(),
            if params.temperature > 0.0 {
                params.seed
            } else {
                0
            },
            params.sample_check,
        );
        let k0_known = k0_streams
            .iter()
            .find(|(k, _)| *k == k0_key)
            .map(|(_, v)| v.clone());
        // (a forced run is a K=0 run itself)
        let wants_k0 = compare_k0 && params.force_tokens.is_none();
        let k0_ref: Option<Vec<i32>> = if let Some(known) = k0_known.filter(|_| wants_k0) {
            Some(known)
        } else if wants_k0 {
            let mut p0 = params.clone();
            p0.non_speculative = true;
            // the reference is the plain K=0 loop, also for a non-speculative engine (whose
            // greedy requests otherwise decode enqueue-ahead)
            p0.k0_plain = true;
            if let Some(v) = &request_images[prompt_idx] {
                engine.set_request_images(v.images.clone())?;
            }
            if prompt_idx == 0 {
                engine.set_request_audio(audio_clips.clone())?;
            }
            // An engine that switches speculation per engine rather than per request (Gemma 4)
            // is switched around the reference run; the others honour `non_speculative`.
            let switched = engine.set_speculative(false).is_ok();
            let r0 = engine.generate_cancellable(
                prompt_ids,
                &p0,
                Some(gaudium::signals::term_flag()),
                &mut |_| {},
            );
            if switched {
                engine.set_speculative(true)?;
            }
            let r0 = r0?;
            eprintln!(
                "[gaudium] K=0 reference: {} | prefill {:.1} ms | decode: {} tok in {:.1} ms ({:.2} tok/s, {:.2} ms/step){}",
                r0.method,
                r0.ttft_ms,
                r0.generated_tokens.len().saturating_sub(1),
                r0.decode_ms,
                r0.decode_tok_s,
                r0.ms_per_step,
                check_note(&r0),
            );
            if gaudium::signals::term_requested() {
                break;
            }
            k0_streams.push((k0_key, r0.generated_tokens.clone()));
            Some(r0.generated_tokens)
        } else {
            None
        };
        // a request's images and clips: every run of it gets them again
        if let Some(v) = &request_images[prompt_idx] {
            engine.set_request_images(v.images.clone())?;
        }
        if prompt_idx == 0 {
            engine.set_request_audio(audio_clips.clone())?;
        }
        let mut decoder = StreamDecoder::new(&tok);
        let stdout = io::stdout();
        // step taps (`--context-radar`, `--tap-capture`): this run's readout tap
        let (mut tapped, mut insight_tap, nll_tap) = tapped_params(params, score_rows.as_ref(), dump_logprobs.unwrap_or(0));
        // Direct manual steering runs on TPC without a NIC readout tap unless radar/probes/NIC were requested.
        let o = gaudium::nic::options::get();
        if o.asks_steer() && !o.radar && !o.asks_probes()
            && ((g4_h6.is_some() && g4_nic.is_none())
                || (mg_h6.is_some() && mg_nic.is_none())
                || (q3_h6.is_some() && q3_nic.is_none()))
        {
            tapped.insight = None;
            insight_tap = None;
        }
        let params = &tapped;
        let mut report = gaudium::dfusion::generate_request(
            dfusion.as_ref(),
            engine.as_mut(),
            prompt_ids,
            params,
            gaudium::dfusion::Request::new(
                None,
                request_images[prompt_idx].is_some() || (prompt_idx == 0 && !audio_clips.is_empty()),
            ),
            Some(gaudium::signals::term_flag()),
            &mut |id| {
                if !tok.is_special(id) {
                    let chunk = decoder.push(id);
                    if !chunk.is_empty() {
                        let mut lock = stdout.lock();
                        let _ = lock.write_all(chunk.as_bytes());
                        let _ = lock.flush();
                    }
                }
            },
        )?;

        let tail = decoder.flush();
        if !tail.is_empty() {
            print!("{tail}");
        }
        println!();

        if dump_tokens {
            eprintln!("TOKENS: {:?}", report.generated_tokens);
        }
        if !force_list.is_empty() {
            replies.push(report.generated_tokens.clone());
        }
        if let Some(t) = &insight_tap {
            print_insight(t);
        }
        if let Some(forced) = &params.force_tokens {
            let prefix = teacher_prefix(forced, &report.generated_tokens)?;
            if let (Some(tap), Some(_)) = (&nll_tap, dump_logprobs) {
                let rows = tap.queue.lock().unwrap();
                rows.iter().take(prefix.len()).enumerate().for_each(|(i, row)| eprintln!("{}", logprob_line(i, row)));
            }
            if report.teacher_nll_count == 0 {
                if let Some(tap) = &nll_tap {
                    (report.teacher_nll_sum, report.teacher_nll_count) =
                        teacher_nll_from_logprobs(tap, prefix)?;
                }
            } else if report.teacher_nll_count != prefix.len() as u64 {
                return Err(format!(
                    "teacher forcing scored {} of {} reference tokens",
                    report.teacher_nll_count,
                    prefix.len()
                ));
            }
            eprintln!(
                "[gaudium] teacher-forced {} positions: {} disagree with greedy K=0",
                prefix.len(),
                report.forks.len()
            );
            if report.teacher_nll_count == 0 && nll_tap.is_none() {
                eprintln!(
                    "[gaudium] teacher-forced NLL: not reported (only a greedy run with no penalty, \
                     bias or grammar reads the model's own distribution)"
                );
            }
            if let Some(f) = &score_rows {
                // TODO(rusty-bends-overhaul): the file holds one row a scored position, in order.
                scored_rows += report.teacher_nll_count;
                let rows = f.flush().map_err(|e| format!("write --score-rows: {e}"))?;
                if rows != scored_rows {
                    return Err(format!("--score-rows: this engine wrote {rows} rows for {scored_rows} scored positions"));
                }
                eprintln!("[gaudium] --score-rows: {rows} rows");
            }
            if report.teacher_nll_count > 0 {
                let mean_nll = report.teacher_nll_sum / report.teacher_nll_count as f64;
                eprintln!(
                    "[gaudium] teacher-forced NLL: {:.6} | PPL: {:.6} ({} tokens, top-1 agree: {:.2}%)",
                    mean_nll,
                    mean_nll.exp(),
                    report.teacher_nll_count,
                    100.0 * (report.teacher_nll_count.saturating_sub(report.forks.len() as u64)) as f64
                        / report.teacher_nll_count as f64,
                );
            }
            for f in &report.forks {
                eprintln!(
                    "FORK @{}: engine {} (logit {:.4}) vs forced {} (logit {:.4}) gap {:.4}",
                    f.pos,
                    f.engine_token,
                    f.engine_logit,
                    f.forced_token,
                    f.forced_logit,
                    f.engine_logit - f.forced_logit
                );
            }
        }
        eprintln!(
        "[gaudium] prefill: {} tok in {:.1} ms ({:.1} tok/s) | decode: {} tok in {:.1} ms ({:.2} tok/s, {:.2} ms/step) | eos={}",
        report.prompt_tokens,
        report.ttft_ms,
        report.prefill_tok_s,
        report.generated_tokens.len().saturating_sub(1),
        report.decode_ms,
        report.decode_tok_s,
        report.ms_per_step,
        report.stopped_by_eos
    );
        if report.ttft_recipe_ms >= 0.05 {
            eprintln!(
                "[gaudium] prefill includes {:.1} ms loading / compiling recipes used for the first time in this process",
                report.ttft_recipe_ms
            );
        }
        if !report.method.is_empty() {
            eprintln!(
                "[gaudium] method: {} | launches: {} | tokens/launch: {:.3} | ms/launch: {:.2}{}{}",
                report.method,
                report.launches,
                report.tokens_per_launch,
                report.ms_per_step,
                if report.drafted > 0 {
                    format!(
                        " | drafts accepted: {}/{} ({:.1}%)",
                        report.draft_accepted,
                        report.drafted,
                        100.0 * report.draft_accepted as f64 / report.drafted as f64
                    )
                } else {
                    String::new()
                },
                if report.accept_per_pos.is_empty() {
                    String::new()
                } else {
                    format!(
                        " | accept/pos: {}",
                        report
                            .accept_per_pos
                            .iter()
                            .map(|p| format!("{p:.2}"))
                            .collect::<Vec<_>>()
                            .join(" ")
                    )
                }
            );
        }
        if report.sample_check_rows > 0 {
            eprintln!("[gaudium] sample-check:{}", check_note(&report));
        }
        if let Some(k0) = &k0_ref {
            let got = &report.generated_tokens;
            match k0.iter().zip(got.iter()).position(|(a, b)| a != b) {
                None if k0.len() == got.len() => eprintln!(
                    "[gaudium] IDENTITY vs K=0 ({}): identical, {} tokens",
                    sampling_label(params),
                    got.len()
                ),
                None => eprintln!(
                    "[gaudium] IDENTITY vs K=0 ({}): LENGTH DIFFERS (K=0 {} tokens, speculative {}), common prefix identical",
                    sampling_label(params),
                    k0.len(),
                    got.len()
                ),
                Some(i) => {
                    eprintln!(
                        "[gaudium] IDENTITY vs K=0 ({}): FIRST DIVERGENCE at generated index {i}: K=0 {} vs speculative {} (of {} / {} tokens)",
                        sampling_label(params),
                        k0[i],
                        got[i],
                        k0.len(),
                        got.len()
                    );
                    // Margin trace of a greedy fork: the plain K=0 loop teacher-forced along the
                    // run's whole stream, which records both tokens' logits at every position
                    // where K=0 would have chosen otherwise (the first fork and any later one).
                    if params.temperature <= 0.0 && i > 0 {
                        let mut pt = params.clone();
                        pt.non_speculative = true;
                        pt.k0_plain = true;
                        pt.force_draft_k = None;
                        pt.max_new = got.len() as u64;
                        pt.stop_on_eos = false;
                        pt.force_tokens = Some(got.clone());
                        if let Some(v) = &request_images[prompt_idx] {
                            engine.set_request_images(v.images.clone())?;
                        }
                        if prompt_idx == 0 {
                            engine.set_request_audio(audio_clips.clone())?;
                        }
                        let rt = engine.generate_cancellable(
                            prompt_ids,
                            &pt,
                            Some(gaudium::signals::term_flag()),
                            &mut |_| {},
                        )?;
                        for f in &rt.forks {
                            eprintln!(
                                "[gaudium] FORK TRACE at generated index {}: K=0 token {} logit {:.4} vs the run's token {} logit {:.4} (margin {:.4} BF16 logits)",
                                f.pos,
                                f.engine_token,
                                f.engine_logit,
                                f.forced_token,
                                f.forced_logit,
                                f.engine_logit - f.forced_logit,
                            );
                        }
                        if !rt.forks.iter().any(|f| f.pos == i) {
                            eprintln!(
                                "[gaudium] FORK TRACE at generated index {i}: the teacher-forced K=0 pass agreed with the run's token"
                            );
                        }
                        if !gaudium::signals::term_requested() {
                            eprintln!(
                                "[gaudium] FORK TRACE done: the run's {} tokens replayed on the K=0 loop, {} disagreement(s)",
                                rt.generated_tokens.len(),
                                rt.forks.len()
                            );
                        }
                    }
                }
            }
        }
        if set_idx == 0 && prompt_idx == 0 && !audio_clips.is_empty() {
            if let Some(path) = dump_audio_emb.as_ref() {
                let emb = engine.read_audio_embeddings()?;
                std::fs::write(path, &emb)
                    .map_err(|e| format!("write --dump-audio-emb {path}: {e}"))?;
                eprintln!("[gaudium] wrote {} bytes of audio embeddings to {path}", emb.len());
            }
        }
        // The vision report of each request with images (once, under its first sampler setting).
        if set_idx == 0 && request_images[prompt_idx].is_some() {
            if let Some(v) = engine.last_vision_report() {
                eprintln!(
                    "{}",
                    gaudium::vision::cli::format_vision_report(&v, &report)
                );
            }
            if let Some(path) = dump_vision_emb.as_ref().filter(|_| prompt_idx == 0) {
                let emb = engine.read_vision_embeddings()?;
                std::fs::write(path, &emb)
                    .map_err(|e| format!("write --dump-vision-emb {path}: {e}"))?;
                eprintln!(
                    "[gaudium] wrote {} bytes of image embeddings to {path}",
                    emb.len()
                );
            }
            engine.release_vision_embeddings();
        }
    }
    gaudium::vision::cli::run_extra_requests(
        engine.as_mut(),
        dfusion.as_ref(),
        vision_in.map(|v| v.images.as_slice()),
        &audio_clips,
        &all_prompts[0],
        &settings,
        repeat,
        after_ids.as_deref(),
        gaudium::signals::term_flag(),
    )?;
    if let Some(runtime) = &dfusion {
        runtime.finish_cli(engine.as_mut())?;
        eprintln!("[DFusion] {}", runtime.status());
    }
    if direct_h6.is_some() || q3_h6.is_some() || mg_h6.is_some() {
        let status = engine
            .teardown_status()
            .ok_or("missing Direct-SCAL teardown status")?;
        drop(engine);
        if let Some(err) = status
            .lock()
            .map_err(|_| "Direct-SCAL teardown status poisoned")?
            .take()
        {
            return Err(err);
        };
    }
    Ok(())
}

/// What one `--force-tokens-file` names: the tokens a request is forced along. With several, the
/// n-th belongs to the n-th request.
#[derive(Clone, Debug, PartialEq)]
enum Forced {
    /// `-`: the request runs free.
    Free,
    /// `@<n>`: the reply request `n` got earlier in this run.
    Reply(usize),
    Ids(Vec<i32>),
}

impl Forced {
    fn parse(v: &str) -> Result<Self, String> {
        if v == "-" {
            return Ok(Self::Free);
        }
        if let Some(n) = v.strip_prefix('@') {
            return n.parse().map(Self::Reply).map_err(|_| format!("--force-tokens-file {v}: '@' takes a request number"));
        }
        let text = std::fs::read_to_string(v).map_err(|e| format!("read --force-tokens-file {v}: {e}"))?;
        parse_force_tokens(&text).map(Self::Ids).map_err(|e| format!("--force-tokens-file {v}: {e}"))
    }

    /// The forced tokens, given the replies of the requests before.
    fn ids<'a>(&'a self, replies: &'a [Vec<i32>]) -> Option<&'a [i32]> {
        match self {
            Self::Free => None,
            Self::Reply(n) => replies.get(*n).map(Vec::as_slice),
            Self::Ids(ids) => Some(ids),
        }
    }
}

// TODO(rusty-bends-overhaul): an accepted list has one entry per request, and `@n` only names a
// request that has run.
fn check_forced(list: &[Forced], requests: usize, runs: usize) -> Result<(), String> {
    if list.len() != requests || runs != 1 {
        return Err(format!(
            "{} --force-tokens-file for {requests} requests under {runs} settings: give one for all, or one per request ('-' for a free one) with one setting",
            list.len()
        ));
    }
    match list.iter().enumerate().find(|(i, f)| matches!(f, Forced::Reply(n) if n >= i)) {
        Some((i, _)) => Err(format!("--force-tokens-file of request {i} names a reply that comes later")),
        None => Ok(()),
    }
}

/// The parameters prompt `idx` of a command runs under. A `--force-tokens-file` is the reference
/// stream of the first prompt, read to its end; the prompts after it generate freely.
fn prompt_params(base: &Qwen3GenParams, idx: usize) -> Qwen3GenParams {
    let mut p = base.clone();
    if idx > 0 {
        p.force_tokens = None;
    } else if p.force_tokens.is_some() {
        p.stop_on_eos = false;
    }
    p
}

/// Token ids of a `--force-tokens-file` (comma or whitespace separated). A negative id, or one
/// too large for a token id, refuses the file; the engine refuses an id past the model's
/// vocabulary before it generates anything.
fn parse_force_tokens(text: &str) -> Result<Vec<i32>, String> {
    text.split(|c: char| c == ',' || c.is_whitespace())
        .filter(|s| !s.is_empty())
        .map(|s| {
            s.parse::<u32>()
                .ok()
                .and_then(|v| i32::try_from(v).ok())
                .ok_or_else(|| {
                    format!("invalid forced token id '{s}' (expected 0..={})", i32::MAX)
                })
        })
        .collect()
}

fn parse_switch(v: &str, flag: &str) -> Result<bool, String> {
    match v {
        "0" | "off" | "false" => Ok(false),
        "1" | "on" | "true" => Ok(true),
        other => Err(format!("invalid {flag} '{other}' (0 or 1)")),
    }
}

/// One `--sampling` value `T[:top_k[:top_p[:min_p[:seed[:coupled[:check]]]]]]` on top of the
/// base parameters (omitted fields: top_k 0, top_p 1, min_p 0, the base seed, coupling and
/// sample check).
fn parse_sampling(raw: &str, base: &Qwen3GenParams) -> Result<Qwen3GenParams, String> {
    let bad = || {
        format!("invalid --sampling '{raw}' (T[:top_k[:top_p[:min_p[:seed[:coupled[:check]]]]]])")
    };
    let f: Vec<&str> = raw.split(':').collect();
    if f.is_empty() || f.len() > 7 {
        return Err(bad());
    }
    let mut p = base.clone();
    p.temperature = f[0].trim().parse().map_err(|_| bad())?;
    p.top_k = match f.get(1) {
        Some(v) => v.trim().parse().map_err(|_| bad())?,
        None => 0,
    };
    p.top_p = match f.get(2) {
        Some(v) => v.trim().parse().map_err(|_| bad())?,
        None => 1.0,
    };
    p.min_p = match f.get(3) {
        Some(v) => v.trim().parse().map_err(|_| bad())?,
        None => 0.0,
    };
    if let Some(v) = f.get(4) {
        p.seed = v.trim().parse().map_err(|_| bad())?;
    }
    if let Some(v) = f.get(5) {
        p.coupled = parse_switch(v.trim(), "--sampling coupled")?;
    }
    if let Some(v) = f.get(6) {
        p.sample_check = parse_switch(v.trim(), "--sampling check")?;
    }
    Ok(p)
}

fn sampling_label(p: &Qwen3GenParams) -> String {
    if p.temperature > 0.0 {
        format!(
            "T={} top_k={} top_p={} min_p={} seed={} coupled={}{}",
            p.temperature,
            p.top_k,
            p.top_p,
            p.min_p,
            p.seed,
            p.coupled as u8,
            if p.sample_check { " sample-check" } else { "" }
        )
    } else {
        "greedy".to_string()
    }
}

fn check_note(r: &gaudium::engine::GenReport) -> String {
    if r.sample_check_rows == 0 {
        return String::new();
    }
    format!(
        " {} rows sampled again on the host, {} mismatches",
        r.sample_check_rows, r.sample_check_mismatches
    )
}

/// FP8 calibration pass: prefill of every given prompt on the BF16 graphs, recording the amax of
/// each GEMM input site, then one table of static power-of-two activation scales.
fn run_fp8_calibrate(args: &[String]) -> Result<(), String> {
    let mut model_dir: Option<PathBuf> = env::var_os("GAUDIUM_MODEL").map(PathBuf::from);
    let mut kernels_dir: Option<PathBuf> = env::var_os("GAUDIUM_KERNELS").map(PathBuf::from);
    let mut id_files: Vec<String> = Vec::new();
    let mut text_files: Vec<String> = Vec::new();
    let mut out: Option<PathBuf> = None;
    let mut max_ctx = KV_CHUNK;
    let mut cache_dir: Option<PathBuf> = None;
    let mut no_cache = false;
    let mut verbose = false;
    // the Direct engine that measures, and its coefficients
    let mut direct: Option<(String, PathBuf)> = None;
    let mut check: Option<PathBuf> = None;

    let mut i = 0usize;
    while i < args.len() {
        let flag = args[i].as_str();
        let next_val = |idx: &mut usize, name: &str| -> Result<String, String> {
            *idx += 1;
            args.get(*idx)
                .cloned()
                .ok_or_else(|| format!("missing value for {name}"))
        };
        match flag {
            "--fp8-calibrate" => {}
            "--mg-direct" | "--q3-direct" | "--g4-direct" | "--q4-direct" => {
                if direct.replace((flag.to_string(), next_val(&mut i, flag)?.into())).is_some() {
                    return Err("name one Direct engine, once".into());
                }
            }
            "--check" => check = Some(next_val(&mut i, "--check")?.into()),
            "--model" => model_dir = Some(PathBuf::from(next_val(&mut i, "--model")?)),
            "--kernels" => kernels_dir = Some(PathBuf::from(next_val(&mut i, "--kernels")?)),
            "--prompt-ids-file" => id_files.push(next_val(&mut i, "--prompt-ids-file")?),
            "--prompt-file" => text_files.push(next_val(&mut i, "--prompt-file")?),
            "--out" => out = Some(PathBuf::from(next_val(&mut i, "--out")?)),
            "--max-ctx" => {
                max_ctx = next_val(&mut i, "--max-ctx")?
                    .parse()
                    .map_err(|_| "invalid --max-ctx".to_string())?;
            }
            "--cache-dir" => cache_dir = Some(PathBuf::from(next_val(&mut i, "--cache-dir")?)),
            "--no-cache" => no_cache = true,
            "--verbose" | "-v" => verbose = true,
            other => return Err(format!("unknown --fp8-calibrate argument '{other}'")),
        }
        i += 1;
    }
    let model_dir =
        model_dir.ok_or_else(|| "missing --model <dir> (or GAUDIUM_MODEL env var)".to_string())?;
    // Direct Muse Glimmer has a place of its own to look when no directory is named.
    let kernels_dir = match (kernels_dir, &direct) {
        (Some(d), _) => d,
        (None, Some((f, _))) if f == "--mg-direct" => PathBuf::new(),
        (None, _) => {
            return Err("missing --kernels <dir> (or GAUDIUM_KERNELS env var)".to_string())
        }
    };
    if check.is_some() && out.is_some() {
        return Err("--check measures a table and writes none: leave --out away".into());
    }
    let out = out.unwrap_or_else(|| default_fp8_dir(&model_dir).join(ACT_TABLE_FILE));
    // the table the new measurement is held against: read before any card time
    let known = match &check {
        Some(path) => Some((path.clone(), load_act_sites(path).map_err(|e| format!("read --check {}: {e}", path.display()))?)),
        None => load_act_sites(&out).ok().map(|t| (out.clone(), t)),
    };
    if check.is_some() && known.as_ref().is_some_and(|(_, t)| t.0.is_empty()) {
        return Err("the --check table has no scales".into());
    }

    // (without texts of the caller: our own)
    let own = if id_files.is_empty() && text_files.is_empty() { gaudium::engine::first_scales::texts() } else { vec![] };
    let (prompts, framing) = calibration_prompts(&model_dir, &id_files, &text_files, own)?;

    let mut cfg = Qwen3Config::new(model_dir, kernels_dir);
    cfg.max_ctx = calibration_ctx(max_ctx, &prompts);
    cfg.cache_dir = cache_dir;
    cfg.no_cache = no_cache;
    cfg.verbose = verbose;
    cfg.precision = WeightPrecision::Bf16;
    cfg.fp8_calibrate = true;

    gaudium::signals::install();
    let mut engine: Box<dyn MeasuresScales> = match &direct {
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        Some((flag, h6)) => match flag.as_str() {
            "--mg-direct" => Box::new(gaudium::engine::muse_glimmer::direct::load(&cfg, h6, None)?),
            "--g4-direct" => gaudium::engine::gemma4::direct::calibrate(&cfg, h6)?,
            "--q4-direct" => {
                use gaudium::engine::qwen4::direct::{load_with_options, Options};
                Box::new(load_with_options(&cfg, h6, None, Options::TOKEN)?)
            }
            _ => Box::new(gaudium::engine::qwen3::direct::load(&cfg, h6, None, false)?),
        },
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        Some(_) => return Err("the Direct engines require Linux x86-64".into()),
        None => Box::new(load_engine(&cfg)?),
    };
    let mut rows = 0usize;
    for (name, ids) in &prompts {
        if gaudium::signals::term_requested() {
            return Err("cancelled before every prompt was measured: no table written".into());
        }
        let report = engine.measure(ids, gaudium::signals::term_flag())?;
        if report.stopped_by_cancel {
            return Err("cancelled before every prompt was measured: no table written".into());
        }
        rows += ids.len();
        eprintln!(
            "[calibrate] {name}: {} prompt tokens, prefill {:.1} ms",
            ids.len(),
            report.ttft_ms
        );
    }
    let measured = engine
        .measured()
        .ok_or_else(|| "this model's engine has no FP8 calibration pass".to_string())?;
    let table = measured.table();
    if table.is_empty() {
        return Err("calibration measured no site (prompts of one token run no prefill)".into());
    }
    if let Some((path, (known, in_bf16))) = &known {
        let (mut clips, missing) = measured.against(known);
        // a site that stays in BF16 has no scale to clip at
        clips.retain(|c| !in_bf16.contains(&c.site));
        let lost = clips.iter().filter(|c| c.any()).count();
        for c in clips.iter().filter(|c| verbose || c.any()) {
            println!("[calibrate] {}: {} of {} values clip at k={} (largest {}, table {})", c.site, c.clipped, c.values, c.scale.k, c.amax, c.scale.amax);
        }
        println!("[calibrate] {}: {lost} of {} sites clip on these texts, {} measured sites have no scale", path.display(), clips.len(), missing.len());
        if check.is_some() {
            return if lost == 0 && missing.is_empty() { Ok(()) } else { Err("the table does not fit these texts: calibrate again with texts like them".into()) };
        }
    }
    if let Some(parent) = out.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(|e| format!("create {}: {e}", parent.display()))?;
    }
    let kept = measured.kept();
    store_act_scales(&out, &table, &kept, &framing).map_err(|e| format!("write {}: {e}", out.display()))?;
    if verbose {
        for (site, a) in &table {
            eprintln!("[calibrate] {site} k={} amax={} rms={} lost={:.4}", a.k, a.amax, a.rms, measured.lost(site));
        }
    }
    for site in &kept {
        println!("[calibrate] {site}: the scale for its largest value ({}) turns {:.0} % of the others into zero: the layer's feed-forward block stays in BF16", table[site].amax, 100.0 * measured.lost(site));
    }
    let (kmin, kmax) = table.values().fold((i32::MAX, i32::MIN), |(lo, hi), a| {
        (lo.min(a.k), hi.max(a.k))
    });
    println!(
        "FP8 CALIBRATION OK: {} sites from {} prompts ({} rows), k in [{kmin}, {kmax}] -> {}",
        table.len(),
        prompts.len(),
        rows,
        out.display()
    );
    Ok(())
}

/// K/V calibration pass: a cold prefill of every given prompt on BF16 caches, after each of which
/// the trunk's caches are read back for their per-head maxima (`core/kv_cache.rs`); writes the
/// table an `--kv-cache fp8` load builds its scale tables from.
fn run_kv_calibrate(args: &[String]) -> Result<(), String> {
    let mut model_dir: Option<PathBuf> = env::var_os("GAUDIUM_MODEL").map(PathBuf::from);
    let mut kernels_dir: Option<PathBuf> = env::var_os("GAUDIUM_KERNELS").map(PathBuf::from);
    let mut id_files: Vec<String> = Vec::new();
    let mut text_files: Vec<String> = Vec::new();
    let mut out: Option<PathBuf> = None;
    let mut max_ctx: Option<u64> = None;
    let mut precision = WeightPrecision::Auto;
    let mut fp8_act: Option<PathBuf> = None;
    let mut fp8_cache: Option<PathBuf> = None;
    let mut cache_dir: Option<PathBuf> = None;
    let mut no_cache = false;
    let mut verbose = false;

    let mut i = 0usize;
    while i < args.len() {
        let flag = args[i].as_str();
        let next_val = |idx: &mut usize, name: &str| -> Result<String, String> {
            *idx += 1;
            args.get(*idx)
                .cloned()
                .ok_or_else(|| format!("missing value for {name}"))
        };
        match flag {
            "--kv-calibrate" => {}
            "--model" => model_dir = Some(PathBuf::from(next_val(&mut i, "--model")?)),
            "--kernels" => kernels_dir = Some(PathBuf::from(next_val(&mut i, "--kernels")?)),
            "--prompt-ids-file" => id_files.push(next_val(&mut i, "--prompt-ids-file")?),
            "--prompt-file" => text_files.push(next_val(&mut i, "--prompt-file")?),
            "--out" => out = Some(PathBuf::from(next_val(&mut i, "--out")?)),
            "--max-ctx" => {
                max_ctx = Some(
                    next_val(&mut i, "--max-ctx")?
                        .parse()
                        .map_err(|_| "invalid --max-ctx".to_string())?,
                );
            }
            "--precision" => {
                let s = next_val(&mut i, "--precision")?;
                precision = WeightPrecision::parse(&s).ok_or_else(|| {
                    format!("invalid --precision '{s}' (auto, bf16, fp8, fp8-all, hybrid-moe-fp8, lbf16)")
                })?;
            }
            "--fp8-act" => fp8_act = Some(PathBuf::from(next_val(&mut i, "--fp8-act")?)),
            "--fp8-cache" => fp8_cache = Some(PathBuf::from(next_val(&mut i, "--fp8-cache")?)),
            "--cache-dir" => cache_dir = Some(PathBuf::from(next_val(&mut i, "--cache-dir")?)),
            "--no-cache" => no_cache = true,
            "--verbose" | "-v" => verbose = true,
            other => return Err(format!("unknown --kv-calibrate argument '{other}'")),
        }
        i += 1;
    }
    let model_dir =
        model_dir.ok_or_else(|| "missing --model <dir> (or GAUDIUM_MODEL env var)".to_string())?;
    let kernels_dir = kernels_dir
        .ok_or_else(|| "missing --kernels <dir> (or GAUDIUM_KERNELS env var)".to_string())?;
    let out = out.unwrap_or_else(|| gaudium::core::kv_cache::default_table_path(&model_dir));
    let (prompts, framing) = calibration_prompts(&model_dir, &id_files, &text_files, vec![])?;
    if prompts.is_empty() {
        return Err("--kv-calibrate needs at least one --prompt-ids-file or --prompt-file".into());
    }

    let mut cfg = Qwen3Config::new(model_dir.clone(), kernels_dir);
    cfg.max_ctx = calibration_ctx(max_ctx.unwrap_or(0), &prompts);
    cfg.cache_dir = cache_dir;
    cfg.no_cache = no_cache;
    cfg.verbose = verbose;
    cfg.precision = precision;
    cfg.fp8_act = fp8_act;
    cfg.fp8_cache = fp8_cache;
    cfg.kv_calibrate = true;

    gaudium::signals::install();
    let mut engine: Box<dyn GenEngine> = load_engine(&cfg)?;
    let params = Qwen3GenParams {
        max_new: 1,
        stop_on_eos: false,
        cache_prompt: false,
        ..Qwen3GenParams::default()
    };
    let mut rows = 0usize;
    for (name, ids) in &prompts {
        if gaudium::signals::term_requested() {
            return Err("cancelled before every prompt was measured: no table written".into());
        }
        let report = engine.generate_cancellable(
            ids,
            &params,
            Some(gaudium::signals::term_flag()),
            &mut |_| {},
        )?;
        if report.stopped_by_cancel {
            return Err("cancelled before every prompt was measured: no table written".into());
        }
        engine.kv_measure(ids.len() as u64)?;
        rows += ids.len();
        eprintln!(
            "[kv-calibrate] {name}: {} prompt tokens, prefill {:.1} ms",
            ids.len(),
            report.ttft_ms
        );
    }
    let mut table = engine
        .kv_calibration()
        .ok_or_else(|| "this model's engine has no K/V calibration pass".to_string())?;
    let model_name = model_dir
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    table.notes.push(format!(
        "model {model_name}, {} prompts, {rows} rows, weights {:?}",
        prompts.len(),
        precision
    ));
    table.note_texts(&framing);
    table.store(&out)?;
    if verbose {
        for (l, a) in &table.layers {
            eprintln!("[kv-calibrate] layer {l}: K {:?} V {:?}", a.k, a.v);
        }
    }
    println!(
        "KV CALIBRATION OK: {} layers from {} prompts ({} rows) -> {}",
        table.layers.len(),
        prompts.len(),
        rows,
        out.display()
    );
    Ok(())
}

/// The context of a calibration run: `asked` positions, or as many as its longest prompt needs, with
/// one generated token and the engine's reserve, in whole chunks.
// TODO(rusty-bends-overhaul): every prompt of a calibration is admitted by its context.
fn calibration_ctx(asked: u64, prompts: &[(String, Vec<i32>)]) -> u64 {
    let longest = prompts.iter().map(|(_, ids)| ids.len() as u64).max().unwrap_or(1);
    asked.max(gaudium::core::budget::ctx_for_prompt(longest)).next_multiple_of(KV_CHUNK)
}

/// The prompts of a calibration run: token-id files as they are and text files as requests
/// (`ModelText::request_ids`), each with the path it came from, and how they were framed.
fn calibration_prompts(
    model_dir: &Path,
    id_files: &[String],
    text_files: &[String],
    mut texts: Vec<(String, String)>,
) -> Result<(Vec<(String, Vec<i32>)>, String), String> {
    let mut prompts: Vec<(String, Vec<i32>)> = Vec::new();
    let mut framing = std::collections::BTreeSet::new();
    for path in id_files {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| format!("read --prompt-ids-file {path}: {e}"))?;
        let ids = raw
            .split(|c: char| c == ',' || c.is_whitespace())
            .filter(|s| !s.trim().is_empty())
            .map(|s| {
                s.trim()
                    .parse::<i32>()
                    .map_err(|_| format!("invalid token id '{s}' in {path}"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        prompts.push((path.clone(), ids));
        framing.insert("token ids");
    }
    for path in text_files {
        texts.push((path.clone(), std::fs::read_to_string(path).map_err(|e| format!("read --prompt-file {path}: {e}"))?));
    }
    if !texts.is_empty() {
        let model = gaudium::model_text::ModelText::open(model_dir)?;
        let tok = model.tokenizer()?;
        let embeds = gaudium::engine::model_spec(model_dir)?.is_embedding;
        for (path, text) in texts {
            let rows = if embeds { model.embedding_ids(&tok, &text)? } else { vec![model.request_ids(&tok, &text)?] };
            for (ids, framed) in rows {
                prompts.push((path.clone(), ids));
                framing.insert(framed);
            }
        }
    }
    Ok((prompts, framing.into_iter().collect::<Vec<_>>().join(" + ")))
}

/// Host-only FP8 pre-pack: quantises a Gemma 4 or Qwen4-MoE checkpoint's matrices into `--fp8-cache <dir>`.
fn run_fp8_pack(args: &[String]) -> Result<(), String> {
    let mut model_dir: Option<PathBuf> = env::var_os("GAUDIUM_MODEL").map(PathBuf::from);
    let mut cache: Option<PathBuf> = env::var_os("GAUDIUM_FP8_CACHE").map(PathBuf::from);
    let mut i = 0usize;
    while i < args.len() {
        let val = |i: usize| {
            args.get(i + 1)
                .cloned()
                .ok_or_else(|| format!("missing value for {}", args[i]))
        };
        match args[i].as_str() {
            "--fp8-pack" => {}
            "--model" => {
                model_dir = Some(PathBuf::from(val(i)?));
                i += 1;
            }
            "--fp8-cache" => {
                cache = Some(PathBuf::from(val(i)?));
                i += 1;
            }
            other => return Err(format!("unknown --fp8-pack argument '{other}'")),
        }
        i += 1;
    }
    let model_dir =
        model_dir.ok_or_else(|| "missing --model <dir> (or GAUDIUM_MODEL env var)".to_string())?;
    let cache = cache
        .ok_or_else(|| "missing --fp8-cache <dir> (or GAUDIUM_FP8_CACHE env var)".to_string())?;
    let spec = gaudium::engine::model_spec(&model_dir)?;
    let st = match spec.family {
        gaudium::model_spec::ModelFamily::Qwen4Moe => {
            gaudium::engine::fp8_pack::prepack_qwen4_fp8_cache(&model_dir, &cache)?
        }
        _ => gaudium::engine::gemma4_fp8::prepack_fp8_cache(&model_dir, &cache)?,
    };
    println!(
        "FP8 PACK OK: {} matrices ({:.2} G codes), {} already cached, {:.1} s -> {}",
        st.matrices,
        st.codes as f64 / 1e9,
        st.from_cache,
        st.seconds,
        cache.display()
    );
    Ok(())
}

/// Live hardware end-to-end smoke test on Intel Gaudi 2 (HL-225).
fn hpu_smoke() -> Result<(), String> {
    let api = Arc::new(SynapseApi::load_default().map_err(|e| e.to_string())?);
    let drv_ver = api.driver_version().map_err(|e| e.to_string())?;
    let mut dev = HpuDevice::open_gaudi2(Arc::clone(&api)).map_err(|e| e.to_string())?;
    let (free_b, total_b) = dev.memory_info().map_err(|e| e.to_string())?;

    let n = 128usize;
    let buf_bytes = (n * 2) as u64; // BF16
    let mut gb = GraphBuilder::new("gaudium_smoke_add_bf16");
    let ta = gb.add_persistent_tensor("a", SynDataType::Bf16, &[n as u64]);
    let tb = gb.add_persistent_tensor("b", SynDataType::Bf16, &[n as u64]);
    let tc = gb.add_persistent_tensor("out", SynDataType::Bf16, &[n as u64]);
    gb.add_node("add_fwd_bf16", "add0", &[ta, tb], &[tc], &[]);

    let cache = RecipeCache::from_env();
    let mut recipe = gb
        .compile(Arc::clone(&api), &cache, &drv_ver)
        .map_err(|e| e.to_string())?;

    let ws_plan = recipe.ws_size.max(4096);
    let planned_total = 3 * buf_bytes + ws_plan;
    dev.check_plan_fits(planned_total, 64 << 20)
        .map_err(|e| e.to_string())?;

    let addr_a = dev
        .dmalloc(buf_bytes, HbmCat::CatOther, "smoke_a")
        .map_err(|e| e.to_string())?;
    let addr_b = dev
        .dmalloc(buf_bytes, HbmCat::CatOther, "smoke_b")
        .map_err(|e| e.to_string())?;
    let addr_out = dev
        .dmalloc(buf_bytes, HbmCat::CatOther, "smoke_out")
        .map_err(|e| e.to_string())?;
    dev.seal_with_shared_workspace(ws_plan)
        .map_err(|e| e.to_string())?;

    // Verify AllocGuard actively blocks post-seal allocations
    if dev
        .dmalloc(128, HbmCat::CatOther, "illegal_post_seal")
        .is_ok()
    {
        return Err("AllocGuard failed to refuse post-seal dmalloc!".into());
    }

    recipe
        .bind_shared_workspace(&dev)
        .map_err(|e| e.to_string())?;

    let host_a: Vec<u16> = (0..n).map(|i| f32_to_bf16_rne(i as f32)).collect();
    let host_b: Vec<u16> = (0..n)
        .map(|i| f32_to_bf16_rne(10.0 + (i as f32) * 0.5))
        .collect();
    let bytes_a: Vec<u8> = host_a.iter().flat_map(|x| x.to_le_bytes()).collect();
    let bytes_b: Vec<u8> = host_b.iter().flat_map(|x| x.to_le_bytes()).collect();

    dev.copy_h2d_sync(&bytes_a, addr_a)
        .map_err(|e| e.to_string())?;
    dev.copy_h2d_sync(&bytes_b, addr_b)
        .map_err(|e| e.to_string())?;

    let mut bindings = BTreeMap::new();
    bindings.insert("a".to_owned(), addr_a);
    bindings.insert("b".to_owned(), addr_b);
    bindings.insert("out".to_owned(), addr_out);

    let ev0 = dev.create_event(true).map_err(|e| e.to_string())?;
    let ev1 = dev.create_event(true).map_err(|e| e.to_string())?;
    ev0.record_compute(&dev).map_err(|e| e.to_string())?;
    recipe
        .launch_checked(&dev, &bindings)
        .map_err(|e| e.to_string())?;
    ev1.record_compute(&dev).map_err(|e| e.to_string())?;
    ev1.synchronize().map_err(|e| e.to_string())?;
    let ns = gaudium::synapse::device::DeviceEvent::elapsed_ns(&ev0, &ev1).unwrap_or(0);

    let mut out_bytes = vec![0u8; bytes_a.len()];
    dev.copy_d2h_sync(addr_out, &mut out_bytes)
        .map_err(|e| e.to_string())?;

    for i in 0..n {
        let got_bits = u16::from_le_bytes([out_bytes[2 * i], out_bytes[2 * i + 1]]);
        let got = bf16_to_f32(got_bits);
        let expected = bf16_to_f32(f32_to_bf16_rne(
            bf16_to_f32(host_a[i]) + bf16_to_f32(host_b[i]),
        ));
        if got != expected {
            return Err(format!(
                "mismatch at lane {i}: got {got}, expected {expected}"
            ));
        }
    }

    println!(
        "GAUDI 2 HPU SMOKE PASS: driver={}, HBM={:.2}/{:.2} GiB free, recipe_ws={} B, cache_hit={}, device_time={:.1} us, 128/128 BF16 lanes bit-exact!",
        drv_ver,
        (free_b as f64) / (1u64 << 30) as f64,
        (total_b as f64) / (1u64 << 30) as f64,
        recipe.ws_size,
        recipe.from_cache,
        (ns as f64) / 1e3
    );
    Ok(())
}

/// A non-negative number, decimals allowed (GiB, days).
fn parse_amount(s: &str, flag: &str) -> Result<f64, String> {
    s.parse()
        .ok()
        .filter(|v: &f64| v.is_finite() && *v >= 0.0)
        .ok_or_else(|| format!("invalid {flag} '{s}' (a number >= 0)"))
}

/// `gaudium --trim-cache --cache-max-gb <N> [--cache-dir <dir>] [--cache-keep-days <D>] [--dry-run]`:
/// `Ok(false)` when a removal failed.
fn run_trim_cache(args: &[String]) -> Result<bool, String> {
    let mut dir: Option<PathBuf> = None;
    let mut max_gb: Option<f64> = None;
    let mut keep_days = recipe_trim::DEFAULT_KEEP_DAYS;
    let mut dry_run = false;
    let mut i = 0usize;
    while i < args.len() {
        let next_val = |idx: &mut usize, name: &str| -> Result<String, String> {
            *idx += 1;
            args.get(*idx)
                .cloned()
                .ok_or_else(|| format!("missing value for {name}"))
        };
        match args[i].as_str() {
            "--trim-cache" => {}
            "--cache-dir" => dir = Some(PathBuf::from(next_val(&mut i, "--cache-dir")?)),
            "--cache-max-gb" => {
                max_gb = Some(parse_amount(&next_val(&mut i, "--cache-max-gb")?, "--cache-max-gb")?)
            }
            "--cache-keep-days" => {
                keep_days = parse_amount(&next_val(&mut i, "--cache-keep-days")?, "--cache-keep-days")?
            }
            "--dry-run" => dry_run = true,
            other => return Err(format!("unknown --trim-cache flag '{other}'")),
        }
        i += 1;
    }
    let dir = dir
        .or_else(|| RecipeCache::from_env().root().map(Path::to_path_buf))
        .ok_or("missing --cache-dir <dir> (or GAUDIUM_RECIPE_CACHE)")?;
    let max_gb = max_gb.ok_or("missing --cache-max-gb <N>")?;
    let opts = recipe_trim::TrimOptions::from_gib_days(max_gb, keep_days, dry_run)?;
    let rep = recipe_trim::trim(&dir, &opts).map_err(|e| format!("{}: {e}", dir.display()))?;
    for e in &rep.errors {
        eprintln!("{e}");
    }
    println!("{}", rep.summary(&dir, &opts));
    Ok(rep.errors.is_empty())
}

/// `gaudium --make-cert <dir> [--cert-names <list>] [--cert-days <N>] [--cert-overwrite]`.
fn run_make_cert(args: &[String]) -> Result<(), String> {
    use gaudium::tls_cert::{
        detect_names, make_cert, parse_names, trust_steps, MakeCertOptions, CA_CERT, CA_DAYS,
        CA_KEY, DEFAULT_SERVER_DAYS, MAX_SERVER_DAYS, SERVER_CERT, SERVER_KEY,
    };
    let mut dir: Option<PathBuf> = None;
    let mut names = Vec::new();
    let mut names_given = false;
    let mut days = DEFAULT_SERVER_DAYS;
    let mut overwrite = false;
    let mut i = 0usize;
    while i < args.len() {
        let next_val = |idx: &mut usize, name: &str| -> Result<String, String> {
            *idx += 1;
            args.get(*idx)
                .cloned()
                .ok_or_else(|| format!("missing value for {name}"))
        };
        match args[i].as_str() {
            "--make-cert" => dir = Some(PathBuf::from(next_val(&mut i, "--make-cert")?)),
            "--cert-names" => {
                names.extend(parse_names(&next_val(&mut i, "--cert-names")?)?);
                names_given = true;
            }
            "--cert-days" => {
                let v = next_val(&mut i, "--cert-days")?;
                days = match v.parse::<u64>() {
                    Ok(d) if (1..=MAX_SERVER_DAYS).contains(&d) => d,
                    _ => {
                        return Err(format!(
                            "--cert-days must be a whole number from 1 to {MAX_SERVER_DAYS} (got '{v}')"
                        ))
                    }
                };
            }
            "--cert-overwrite" => overwrite = true,
            other => return Err(format!("unknown --make-cert option '{other}'")),
        }
        i += 1;
    }
    let dir = dir.ok_or("--make-cert <dir>: the directory for the certificate files")?;
    let dir = std::path::absolute(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    if !names_given {
        names = detect_names();
        let shown: Vec<String> = names.iter().map(ToString::to_string).collect();
        println!(
            "No --cert-names given: using this machine's name and address ({}). Give --cert-names to name others.\n",
            if shown.is_empty() { "none found".into() } else { shown.join(", ") }
        );
    }
    let r = make_cert(&MakeCertOptions {
        dir: dir.clone(),
        names: names.clone(),
        days,
        overwrite,
        ca_days: CA_DAYS,
    })?;
    let shown: Vec<String> = r.names.iter().map(ToString::to_string).collect();
    if r.made_ca {
        println!("Made a new certificate authority and a server certificate in {}:", dir.display());
    } else {
        println!(
            "Made a new server certificate in {}, signed by the authority already there{}:",
            dir.display(),
            if r.replaced_server { " (the old server files are replaced)" } else { "" }
        );
    }
    println!(
        "  {CA_CERT}      the authority: trust it once on each device that opens the Web UI (below)\n\
         \x20 {CA_KEY}      its key (mode 0600): it stays on this machine, never copy it\n\
         \x20 {SERVER_CERT}  the server's certificate, then the authority's (for --tls-cert)\n\
         \x20 {SERVER_KEY}  the server's key (mode 0600, for --tls-key)\n\
         \n\
         Server certificate\n\
         \x20 names        {}\n\
         \x20 valid until  {} ({} days)\n\
         \x20 SHA-256      {}\n\
         Certificate authority (a device shows this fingerprint when the certificate is installed)\n\
         \x20 name         {}\n\
         \x20 valid until  {}\n\
         \x20 SHA-256      {}\n",
        shown.join(", "),
        r.server.not_after,
        r.server_days,
        r.server.sha256,
        r.ca.subject,
        r.ca.not_after,
        r.ca.sha256,
    );
    for n in names.iter().filter(|n| n.looks_public()) {
        println!(
            "Note: {n} looks like a public name or address. A server that is reached from the internet under it\n\
             is better served by a certificate from a public authority (or a TLS front end): this authority is\n\
             trusted only by the devices it is installed on.\n"
        );
    }
    let host = names.first().map(ToString::to_string).unwrap_or_else(|| "localhost".into());
    let host = if host.contains(':') { format!("[{host}]") } else { host };
    println!(
        "Start the server with\n\
         \x20 gaudium --serve ... --tls-cert {} --tls-key {}\n\
         and open https://{host}:<port>/ (plain HTTP on the same port is sent there; see --tls-http).\n\
         \n\
         Trust the authority once on each device; every server certificate it signs is then trusted:\n\
         {}\n\
         \n\
         A new name or address, or the renewal before the date above: run the same command with\n\
         --cert-overwrite. The authority stays, so the devices need nothing new.",
        r.server.path.display(),
        r.server_key.display(),
        trust_steps(&r.ca.path),
    );
    Ok(())
}

fn run_serve(args: &[String], direct_front: bool) -> Result<(), String> {
    let mut step_prefill = false;
    let mut direct_h6 = None;
    let mut direct_nic = None;
    let mut q3_h6: Option<PathBuf> = None;
    let mut q3_nic: Option<PathBuf> = None;
    // One staged profile for every Direct backend on the stock compute firmware.
    let mut stock_nic: Option<PathBuf> = None;
    let mut direct_reader = None;
    let mut direct_plan = None;
    let mut mg_h6: Option<PathBuf> = None;
    let mut g4_h6: Option<PathBuf> = None;
    let mut ik2_h6: Option<PathBuf> = None;
    let mut q3_models = Vec::new();
    let mut direct_models = Vec::new();
    let mut mg_models = Vec::new();
    let mut g4_models = Vec::new();
    let mut ik2_models = Vec::new();
    let mut df_args = gaudium::dfusion::Arguments::default();
    let mut serve_flags = Vec::new();
    let mut host = env::var("GAUDIUM_SERVE_HOST").unwrap_or_else(|_| "0.0.0.0".to_string());
    let mut port: u16 = env::var("GAUDIUM_SERVE_PORT")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(8090);
    let mut models = Vec::new();
    let mut kernels_dir: Option<PathBuf> = env::var_os("GAUDIUM_KERNELS").map(PathBuf::from);
    let mut ui_dir: Option<PathBuf> = env::var_os("GAUDIUM_UI_DIR").map(PathBuf::from);
    let mut max_ctx = KV_CHUNK;
    let mut cache_dir: Option<PathBuf> = None;
    let mut no_cache = false;
    let mut lazy = false;
    let mut turn_prefill = false;
    let mut mock_engine = false;
    let mut mock_speed: Option<f64> = None;
    let mut idle_park_secs = 300u64;
    let mut idle_park_given = false;
    let mut card_queue_tool: Option<PathBuf> = None;
    let mut card_queue_dir: Option<PathBuf> = None;
    let mut card_owner: Option<String> = None;
    let mut card_lease = gaudium::server::CardQueueConfig::DEFAULT_LEASE_MIN;
    let mut card_lane = gaudium::server::CardLane::User;
    let mut idle_yield = gaudium::server::CardQueueConfig::DEFAULT_YIELD_S;
    let mut idle_release = gaudium::server::CardQueueConfig::DEFAULT_RELEASE_S;
    let mut card_fair_wait = gaudium::server::CardQueueConfig::DEFAULT_FAIR_WAIT_S;
    let mut card_fair_pause = gaudium::server::CardQueueConfig::DEFAULT_FAIR_PAUSE_S;
    let mut card_fair_max_wait = gaudium::server::CardQueueConfig::DEFAULT_MAX_WAIT_S;
    let mut card_telemetry: Option<String> = None;
    let mut card_telemetry_device: Option<u32> = None;
    // the card-queue settings file: flag, then env, then `queue.conf` in the card-lock state directory
    let mut queue_config: Option<PathBuf> = env::var_os("GAUDIUM_QUEUE_CONFIG")
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            env::var_os("GAUDI_LIVE_DIR")
                .map(PathBuf::from)
                .and_then(|d| d.parent().map(|p| p.join("queue.conf")))
        });
    let mut api_key: Option<String> = env::var("GAUDIUM_API_KEY").ok().filter(|s| !s.is_empty());
    let mut a2ui =
        env::var("GAUDIUM_A2UI").is_ok_and(|v| matches!(v.as_str(), "1" | "true" | "on"));
    let mut a2ui_prompt: Option<PathBuf> = env::var_os("GAUDIUM_A2UI_PROMPT")
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    let mut ghost_drafts = false;
    let mut verbose = false;
    let mut debug_endpoints = false;
    let mut xray = false;
    let mut files_dir: Option<PathBuf> = None;
    let mut batch_dir: Option<PathBuf> = None;
    let mut batch_quota_gb: Option<f64> = None;
    let mut batch_max_requests: Option<u64> = None;
    let mut batch_max_mb: Option<f64> = None;
    let mut batch_keep_days: Option<u64> = None;
    let mut files_quota_gb: Option<f64> = None;
    let mut files_max_mb: Option<f64> = None;
    let mut files_max_count: Option<u64> = None;
    let mut files_max_uploads: Option<u64> = None;
    let mut files_min_rate_kb: Option<u64> = None;
    let mut mcp_proxy = ProxyOptions::default();
    let mut pdf = gaudium::pdf::Limits::default();
    let mut tls_cert: Option<PathBuf> = None;
    let mut tls_key: Option<PathBuf> = None;
    let mut tls_http = gaudium::core::listener::PlainHttpMode::LsHttpRedirect;
    let mut hsts_max_age: Option<u64> = None;
    let mut http_head = gaudium::server::HeadLimits::default();
    let mut per_model: Vec<(String, ModelRunOptions)> = Vec::new();
    let mut draft_k: Vec<u64> = Vec::new();
    let mut build_cache = false;
    let mut recipe_preparation = gaudium::server::RecipePreparation::default();
    let mut build_cache_only: Vec<String> = Vec::new();
    let mut vision = true;
    let mut vision_max_patches = gaudium::server::DEFAULT_VISION_MAX_PATCHES;
    let mut vision_max_tokens = gaudium::server::DEFAULT_VISION_MAX_TOKENS;
    let mut vision_host = false;
    let mut vision_host_mb = 0u64;
    let mut audio_max_tokens = gaudium::server::DEFAULT_AUDIO_MAX_TOKENS;
    let mut vdec = gaudium::media::VdecConfig::default();
    let mut loop_guard = gaudium::server::loop_guard::Config::default();
    let mut prefix_slots = gaudium::engine::qwen3::prefix_cache::DEFAULT_SLOTS;
    let mut prefix_cache_asked = false;
    let mut draft_step = gaudium::engine::step_opts::StepOpts::from_env();
    let mut ple_tier = None;
    let mut cache_ram_bytes: Option<u64> = None;
    let mut response_store = gaudium::server::ResponseStoreLimits::default();
    let mut parallel = 1u64;
    let mut embed_batch = gaudium::engine::embed::DEFAULT_EMBED_BATCH;
    let mut pooling: Option<gaudium::model_spec::PoolingType> = None;
    let mut embeddings = false;
    let mut switch_hold_secs = 0u64;
    let mut exit_on_card_fault = None;
    let mut max_choices = gaudium::server::DEFAULT_MAX_CHOICES;
    let mut cache_max_gb: Option<f64> = None;
    let mut cache_keep_days: Option<f64> = None;
    let mut cache_trim_every: Option<u64> = None;
    let mut profile: Vec<gaudium::synapse::profiler::ProfileWindow> = Vec::new();
    // `<id>=<path>` options are collected per served model id.
    fn model_opt<'a>(
        per_model: &'a mut Vec<(String, ModelRunOptions)>,
        raw: &str,
        flag: &str,
    ) -> Result<(&'a mut ModelRunOptions, PathBuf), String> {
        let (id, path) = raw
            .split_once('=')
            .filter(|(id, path)| !id.is_empty() && !path.is_empty())
            .ok_or_else(|| format!("{flag} expects <model id>=<path>, got '{raw}'"))?;
        let idx = match per_model.iter().position(|(k, _)| k == id) {
            Some(i) => i,
            None => {
                per_model.push((id.to_string(), ModelRunOptions::default()));
                per_model.len() - 1
            }
        };
        Ok((&mut per_model[idx].1, PathBuf::from(path)))
    }

    let mut i = 0usize;
    while i < args.len() {
        let flag = args[i].as_str();
        let next_val = |idx: &mut usize, name: &str| -> Result<String, String> {
            *idx += 1;
            args.get(*idx)
                .cloned()
                .ok_or_else(|| format!("missing value for {name}"))
        };
        if flag.starts_with("--dfusion-") {
            df_args.set(flag, next_val(&mut i, flag)?)?;
            i += 1;
            continue;
        }
        serve_flags.push(flag);
        match flag {
            "--serve" => {}
            "--q3-direct" | "--q3-direct-nic" | "--direct-nic" => {
                let slot = match flag {
                    "--q3-direct" => &mut q3_h6,
                    "--q3-direct-nic" => &mut q3_nic,
                    _ => &mut stock_nic,
                };
                let path = PathBuf::from(next_val(&mut i, flag)?);
                if path.as_os_str().is_empty() || (flag != "--q3-direct" && !path.is_absolute()) || slot.replace(path).is_some() {
                    return Err(format!("{flag} requires one path and the NIC directory must be absolute"));
                }
            }
            "--q4-step-prefill" => {
                if std::mem::replace(&mut step_prefill, true) {
                    return Err("duplicate --q4-step-prefill".into());
                }
            }
            "--q3-direct-model" => q3_models.push(next_val(&mut i, flag)?),
            "--q4-direct-model" => direct_models.push(next_val(&mut i, flag)?),
            "--mg-direct-model" => mg_models.push(next_val(&mut i, flag)?),
            "--mg-direct" => {
                let path = PathBuf::from(next_val(&mut i, flag)?);
                if path.as_os_str().is_empty() || mg_h6.replace(path).is_some() {
                    return Err("--mg-direct requires one H6 path".into());
                }
            }
            "--g4-direct-model" => g4_models.push(next_val(&mut i, flag)?),
            "--g4-direct" => {
                let path = PathBuf::from(next_val(&mut i, flag)?);
                if path.as_os_str().is_empty() || g4_h6.replace(path).is_some() {
                    return Err("--g4-direct requires one H6 path".into());
                }
            }
            "--ik2-direct-model" => ik2_models.push(next_val(&mut i, flag)?),
            "--ik2-direct" => {
                let path = PathBuf::from(next_val(&mut i, flag)?);
                if path.as_os_str().is_empty() || ik2_h6.replace(path).is_some() {
                    return Err("--ik2-direct requires one H6 path".into());
                }
            }
            "--q4-direct" | "--q4-direct-nic" | "--q4-direct-plan" | "--q4-direct-g2r1" => {
                let slot = match flag {
                    "--q4-direct" => &mut direct_h6,
                    "--q4-direct-nic" => &mut direct_nic,
                    "--q4-direct-plan" => &mut direct_plan,
                    _ => &mut direct_reader,
                };
                if slot.replace(next_val(&mut i, flag)?).is_some() {
                    return Err(format!("duplicate {flag}"));
                }
            }
            "--draft-model" => {
                let raw = next_val(&mut i, "--draft-model")?;
                let (opts, path) = model_opt(&mut per_model, &raw, "--draft-model")?;
                if path.as_os_str() == "mtp" {
                    opts.own_mtp = true;
                } else {
                    opts.draft_model = Some(path);
                }
            }
            "--draft-beside" => {
                let raw = next_val(&mut i, "--draft-beside")?;
                let (opts, path) = model_opt(&mut per_model, &raw, "--draft-beside")?;
                opts.draft_beside = Some(path);
            }
            "--moe-form" => {
                let raw = next_val(&mut i, "--moe-form")?;
                let (opts, form) = model_opt(&mut per_model, &raw, "--moe-form")?;
                opts.moe_form = Some(match form.to_str() {
                    Some("auto") => gaudium::verified::IkMoeForm::IkMoeAuto,
                    Some("routed") => gaudium::verified::IkMoeForm::IkMoeRouted,
                    Some("dense") => gaudium::verified::IkMoeForm::IkMoeDense,
                    _ => {
                        return Err(format!(
                            "--moe-form expects <model id>=auto|dense|routed, got '{raw}'"
                        ))
                    }
                });
            }
            "--draft-fp8" => {
                let raw = next_val(&mut i, "--draft-fp8")?;
                let (opts, v) = model_opt(&mut per_model, &raw, "--draft-fp8")?;
                opts.draft_fp8 = Some(parse_switch(&v.to_string_lossy(), "--draft-fp8 <model id>=")?);
            }
            "--moe-lanes" => {
                let raw = next_val(&mut i, "--moe-lanes")?;
                let (opts, v) = model_opt(&mut per_model, &raw, "--moe-lanes")?;
                opts.moe_lanes = match v.to_str() {
                    Some("on") => true,
                    Some("off") => false,
                    _ => return Err(format!("--moe-lanes expects <model id>=on|off, got '{raw}'")),
                };
            }
            "--moe-cache-mb" | "--moe-cache-host-mb" => {
                let flag = args[i].clone();
                let raw = next_val(&mut i, &flag)?;
                let (opts, mb) = model_opt(&mut per_model, &raw, &flag)?;
                let mb: u64 = mb
                    .to_str()
                    .and_then(|v| v.parse().ok())
                    .ok_or_else(|| format!("{flag} expects <model id>=<MiB>, got '{raw}'"))?;
                if flag == "--moe-cache-mb" {
                    opts.moe_cache_mb = mb;
                } else {
                    opts.moe_cache_host_mb = mb;
                }
            }
            "--moe-cache-tier" => {
                let raw = next_val(&mut i, "--moe-cache-tier")?;
                let (opts, t) = model_opt(&mut per_model, &raw, "--moe-cache-tier")?;
                opts.moe_cache_tier = t.to_str().unwrap_or_default().parse()?;
            }
            "--precision" => {
                let raw = next_val(&mut i, "--precision")?;
                let (opts, p) = model_opt(&mut per_model, &raw, "--precision")?;
                opts.precision =
                    Some(p.to_str().and_then(WeightPrecision::parse).ok_or_else(|| {
                        format!(
                            "--precision expects <model id>=auto|bf16|fp8|fp8-all|hybrid-moe-fp8|lbf16, got '{raw}'"
                        )
                    })?);
            }
            "--lm-head" => {
                let raw = next_val(&mut i, "--lm-head")?;
                let (opts, p) = model_opt(&mut per_model, &raw, "--lm-head")?;
                opts.lm_head = Some(
                    p.to_str()
                        .and_then(gaudium::engine::lm_head::LmHeadPrecision::parse)
                        .ok_or_else(|| {
                            format!("--lm-head expects <model id>=bf16|fp8|fp8-amax, got '{raw}'")
                        })?,
                );
            }
            "--model-ctx" => {
                let raw = next_val(&mut i, "--model-ctx")?;
                let (opts, n) = model_opt(&mut per_model, &raw, "--model-ctx")?;
                opts.max_ctx = Some(
                    n.to_str()
                        .and_then(|s| s.parse::<u64>().ok())
                        .filter(|&n| n > 0)
                        .ok_or_else(|| {
                            format!("--model-ctx expects <model id>=<tokens>, got '{raw}'")
                        })?,
                );
            }
            "--embeddings" => embeddings = true,
            "--embed-batch" => {
                let raw = next_val(&mut i, "--embed-batch")?;
                if raw.contains('=') {
                    let (opts, v) = model_opt(&mut per_model, &raw, "--embed-batch")?;
                    let n = v
                        .to_str()
                        .and_then(|s| s.parse::<u64>().ok())
                        .filter(|&n| n > 0)
                        .ok_or_else(|| {
                            format!("--embed-batch expects <N> or <id>=<N>, got '{raw}'")
                        })?;
                    opts.embed_batch = Some(gaudium::engine::embed::normalize_embed_batch(n)?);
                } else {
                    let n = raw
                        .parse::<u64>()
                        .ok()
                        .filter(|&n| n > 0)
                        .ok_or_else(|| format!("invalid --embed-batch '{raw}'"))?;
                    embed_batch = gaudium::engine::embed::normalize_embed_batch(n)?;
                }
            }
            "--pooling" => {
                let raw = next_val(&mut i, "--pooling")?;
                if raw.contains('=') {
                    let (opts, v) = model_opt(&mut per_model, &raw, "--pooling")?;
                    let p = v.to_str().unwrap_or("");
                    opts.pooling = Some(
                        gaudium::model_spec::PoolingType::parse(p).ok_or_else(|| {
                            format!("--pooling expects last|mean|cls or <id>=last|mean|cls, got '{raw}'")
                        })?,
                    );
                } else {
                    pooling = Some(
                        gaudium::model_spec::PoolingType::parse(&raw).ok_or_else(|| {
                            format!("invalid --pooling '{raw}' (last, mean, cls)")
                        })?,
                    );
                }
            }
            "--effort-levels" => {
                let raw = next_val(&mut i, "--effort-levels")?;
                let (opts, list) = model_opt(&mut per_model, &raw, "--effort-levels")?;
                opts.effort_levels = Some(
                    gaudium::core::effort::EffortLevels::parse(list.to_str().unwrap_or(""))
                        .map_err(|e| format!("--effort-levels: {e}"))?,
                );
            }
            "--no-vision" => vision = false,
            "--vision-max-patches" => {
                let s = next_val(&mut i, "--vision-max-patches")?;
                vision_max_patches = s
                    .parse::<u64>()
                    .ok()
                    .filter(|&n| n > 0)
                    .ok_or_else(|| format!("invalid --vision-max-patches '{s}'"))?;
            }
            "--vision-max-tokens" => {
                let s = next_val(&mut i, "--vision-max-tokens")?;
                vision_max_tokens = s
                    .parse::<u64>()
                    .ok()
                    .filter(|&n| n > 0)
                    .ok_or_else(|| format!("invalid --vision-max-tokens '{s}'"))?;
            }
            "--audio-max-tokens" => {
                let s = next_val(&mut i, "--audio-max-tokens")?;
                audio_max_tokens = s
                    .parse::<u64>()
                    .ok()
                    .filter(|&n| n <= gaudium::engine::gemma4::audio::MAX_REQUEST_TOKENS)
                    .ok_or_else(|| format!("invalid --audio-max-tokens '{s}' (0 to 16777216)"))?;
            }
            "--vision-host" => vision_host = true,
            "--vision-host-mb" => {
                let s = next_val(&mut i, "--vision-host-mb")?;
                vision_host_mb = s
                    .parse::<u64>()
                    .map_err(|_| format!("invalid --vision-host-mb '{s}'"))?;
            }
            "--ple-tier" => ple_tier = Some(next_val(&mut i, "--ple-tier")?.parse()?),
            "--model-ple-tier" => {
                let raw = next_val(&mut i, "--model-ple-tier")?;
                let (opts, spec) = model_opt(&mut per_model, &raw, "--model-ple-tier")?;
                opts.ple_tier = Some(spec.to_str().ok_or("invalid PLE storage spec")?.parse()?);
            }
            "--model-vision" => {
                let raw = next_val(&mut i, "--model-vision")?;
                let (opts, v) = model_opt(&mut per_model, &raw, "--model-vision")?;
                match v.to_str() {
                    Some("off") => {
                        opts.vision_patches = Some(0);
                        opts.vision_device = None;
                    }
                    Some("host") => {
                        opts.vision_device = Some(gaudium::verified::VisDevice::VisHost);
                        opts.vision_patches = None;
                    }
                    Some(s) if s.starts_with("host:") => {
                        let n = s[5..]
                            .parse::<u64>()
                            .ok()
                            .filter(|&n| n > 0)
                            .ok_or_else(|| {
                                format!(
                                    "--model-vision expects <model id>=<patches>|off|host[:<patches>], got '{raw}'"
                                )
                            })?;
                        opts.vision_device = Some(gaudium::verified::VisDevice::VisHost);
                        opts.vision_patches = Some(n);
                    }
                    other => {
                        let n = other
                            .and_then(|s| s.parse::<u64>().ok())
                            .filter(|&n| n > 0)
                            .ok_or_else(|| {
                                format!(
                                    "--model-vision expects <model id>=<patches>|off|host[:<patches>], got '{raw}'"
                                )
                            })?;
                        opts.vision_device = Some(gaudium::verified::VisDevice::VisCard);
                        opts.vision_patches = Some(n);
                    }
                }
            }
            "--vdec" => {
                let s = next_val(&mut i, "--vdec")?;
                vdec.mode = gaudium::media::parse_vdec_mode(&s)?;
            }
            "--vdec-cpu-hevc" => vdec.cpu_hevc = true,
            "--vdec-pool" => {
                let s = next_val(&mut i, "--vdec-pool")?;
                vdec.pool_bytes = gaudium::media::parse_vdec_pool_size(&s)?;
            }
            "--vdec-split" => {
                let s = next_val(&mut i, "--vdec-split")?;
                vdec.hbm_bps = gaudium::media::parse_vdec_split(&s)?;
            }
            "--fp8-act" => {
                let raw = next_val(&mut i, "--fp8-act")?;
                let (opts, path) = model_opt(&mut per_model, &raw, "--fp8-act")?;
                opts.fp8_act = Some(path);
            }
            "--fp8-cache" => {
                let raw = next_val(&mut i, "--fp8-cache")?;
                let (opts, path) = model_opt(&mut per_model, &raw, "--fp8-cache")?;
                opts.fp8_cache = Some(path);
            }
            "--kv-cache" => {
                let raw = next_val(&mut i, "--kv-cache")?;
                let (opts, d) = model_opt(&mut per_model, &raw, "--kv-cache")?;
                let (kv_dtype, values) = d
                    .to_str()
                    .and_then(gaudium::core::kv_cache::parse_kv_cache)
                    .ok_or_else(|| format!("--kv-cache expects <model id>=bf16|bf16-fp8|fp8|k8v4, got '{raw}'"))?;
                (opts.kv_dtype, opts.kv_fp8_values) = (Some(kv_dtype), values);
            }
            "--kv-scales" => {
                let raw = next_val(&mut i, "--kv-scales")?;
                let (opts, path) = model_opt(&mut per_model, &raw, "--kv-scales")?;
                opts.kv_scales = Some(path);
            }
            "--rope-scaling" => {
                let raw = next_val(&mut i, "--rope-scaling")?;
                let (opts, s) = model_opt(&mut per_model, &raw, "--rope-scaling")?;
                opts.rope_scaling = gaudium::engine::rope::RopeScaling::parse(&s.to_string_lossy())?;
            }
            "--draft-k" => {
                draft_k = next_val(&mut i, "--draft-k")?
                    .split(',')
                    .map(|s| s.trim().parse::<u64>())
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|_| "invalid --draft-k".to_string())?;
            }
            // one model's own lookup rows
            "--draft-lookup" if args.get(i + 1).is_some_and(|v| v.contains('=')) => {
                let raw = next_val(&mut i, "--draft-lookup")?;
                let (opts, rows) = model_opt(&mut per_model, &raw, "--draft-lookup")?;
                let mut own = gaudium::engine::step_opts::StepOpts::default();
                own.set_draft_option("--draft-lookup", &rows.to_string_lossy())?;
                opts.draft_lookup = own.draft_lookup;
            }
            // the DSpine draft options (experiments): every DSpine model takes those it can
            f @ ("--draft-gate"
            | "--draft-gate-cut"
            | "--draft-block"
            | "--draft-lookup"
            | "--draft-lookup-match"
            | "--draft-lookup-branch"
            | "--draft-lookup-branch-min"
            | "--draft-lookup-branch-low"
            | "--draft-full-rows"
            | "--draft-share-scratch") => {
                let v = next_val(&mut i, f)?;
                draft_step.set_draft_option(f, &v)?;
            }
            "--host" => host = next_val(&mut i, "--host")?,
            "--port" => {
                let s = next_val(&mut i, "--port")?;
                port = s.parse().map_err(|_| format!("invalid --port '{s}'"))?;
            }
            "--model" => {
                let s = next_val(&mut i, "--model")?;
                models.push(parse_model_arg(&s));
            }
            "--kernels" => kernels_dir = Some(PathBuf::from(next_val(&mut i, "--kernels")?)),
            "--ui-dir" => ui_dir = Some(PathBuf::from(next_val(&mut i, "--ui-dir")?)),
            "--max-ctx" => {
                let s = next_val(&mut i, "--max-ctx")?;
                max_ctx = s.parse().map_err(|_| format!("invalid --max-ctx '{s}'"))?;
            }
            "--cache-dir" => cache_dir = Some(PathBuf::from(next_val(&mut i, "--cache-dir")?)),
            "--no-cache" => no_cache = true,
            "--cache-max-gb" => {
                cache_max_gb = Some(parse_amount(&next_val(&mut i, "--cache-max-gb")?, "--cache-max-gb")?)
            }
            "--cache-keep-days" => {
                cache_keep_days =
                    Some(parse_amount(&next_val(&mut i, "--cache-keep-days")?, "--cache-keep-days")?)
            }
            "--cache-trim-every" => {
                let s = next_val(&mut i, "--cache-trim-every")?;
                cache_trim_every = Some(
                    s.parse()
                        .ok()
                        .filter(|&m: &u64| m > 0)
                        .ok_or_else(|| format!("invalid --cache-trim-every '{s}' (minutes, > 0)"))?,
                );
            }
            "--profile-steps" => {
                profile.push(gaudium::synapse::profiler::ProfileWindow::parse(&next_val(
                    &mut i,
                    "--profile-steps",
                )?)?)
            }
            "--lazy" => lazy = true,
            "--turn-prefill" => turn_prefill = true,
            "--loop-guard" => {
                let s = next_val(&mut i, "--loop-guard")?;
                loop_guard = gaudium::server::loop_guard::Config::parse_flag(&s)?;
            }
            "--mock-engine" => mock_engine = true,
            "--mock-speed" => {
                let s = next_val(&mut i, "--mock-speed")?;
                mock_speed = Some(gaudium::engine::mock::parse_speed(&s)?);
            }
            "--build-cache" => build_cache = true,
            "--prepare-recipes" => recipe_preparation = next_val(&mut i, "--prepare-recipes")?.parse()?,
            "--build-cache-only" => {
                build_cache = true;
                build_cache_only.push(next_val(&mut i, "--build-cache-only")?);
            }
            "--idle-park" => {
                let s = next_val(&mut i, "--idle-park")?;
                idle_park_secs = s
                    .parse()
                    .map_err(|_| format!("invalid --idle-park '{s}'"))?;
                idle_park_given = true;
            }
            "--exit-on-card-fault" => exit_on_card_fault = Some(PathBuf::from(next_val(&mut i, "--exit-on-card-fault")?)),
            "--stop-limit" => {
                use gaudium::engine::direct_left::{set_stop_limit, STOP_RANGE};
                let raw = next_val(&mut i, "--stop-limit")?;
                let secs = raw.parse().ok().filter(|s| STOP_RANGE.contains(s));
                let secs = secs.ok_or_else(|| format!("--stop-limit expects {} to {} seconds, got '{raw}'", STOP_RANGE.start(), STOP_RANGE.end()))?;
                set_stop_limit(std::time::Duration::from_secs(secs));
            }
            "--switch-hold" => {
                let raw = next_val(&mut i, "--switch-hold")?;
                let max = gaudium::server::MAX_SWITCH_HOLD_SECS;
                if raw.contains('=') {
                    let (opts, v) = model_opt(&mut per_model, &raw, "--switch-hold")?;
                    let secs = v
                        .to_str()
                        .and_then(|s| s.parse::<u64>().ok())
                        .filter(|&n| n <= max)
                        .ok_or_else(|| {
                            format!("--switch-hold expects <secs> or <id>=<secs> (0..={max}), got '{raw}'")
                        })?;
                    opts.switch_hold_secs = Some(secs);
                } else {
                    switch_hold_secs = raw
                        .parse::<u64>()
                        .ok()
                        .filter(|&n| n <= max)
                        .ok_or_else(|| {
                            format!("--switch-hold expects <secs> or <id>=<secs> (0..={max}), got '{raw}'")
                        })?;
                }
            }
            "--card-queue" => {
                card_queue_tool = Some(PathBuf::from(next_val(&mut i, "--card-queue")?))
            }
            "--card-queue-dir" => {
                card_queue_dir = Some(PathBuf::from(next_val(&mut i, "--card-queue-dir")?))
            }
            "--card-owner" => card_owner = Some(next_val(&mut i, "--card-owner")?),
            "--card-lane" => {
                card_lane = gaudium::server::CardLane::parse(&next_val(&mut i, "--card-lane")?)?
            }
            f @ ("--card-lease" | "--idle-yield" | "--idle-release" | "--card-fair-wait"
            | "--card-fair-pause" | "--card-fair-max-wait") => {
                let s = next_val(&mut i, f)?;
                let v: u64 = s.parse().map_err(|_| format!("invalid {f} '{s}'"))?;
                match f {
                    "--card-lease" if v == 0 => {
                        return Err("--card-lease must be at least 1 minute".into())
                    }
                    "--card-lease" => card_lease = v,
                    "--idle-yield" => idle_yield = v,
                    "--idle-release" => idle_release = v,
                    "--card-fair-wait" => card_fair_wait = v,
                    "--card-fair-max-wait" => card_fair_max_wait = v,
                    _ => card_fair_pause = v,
                }
            }
            "--card-telemetry" => card_telemetry = Some(next_val(&mut i, "--card-telemetry")?),
            "--card-telemetry-device" => {
                let s = next_val(&mut i, "--card-telemetry-device")?;
                card_telemetry_device = Some(
                    s.parse().map_err(|_| format!("invalid --card-telemetry-device '{s}'"))?,
                );
            }
            "--prefix-cache" => {
                let s = next_val(&mut i, "--prefix-cache")?;
                prefix_slots = s
                    .parse()
                    .ok()
                    .filter(|&n| gaudium::verified::ln_prefix_arg_ok(n, MAX_PREFIX_SLOTS))
                    .ok_or_else(|| {
                        format!("invalid --prefix-cache '{s}' (0..={MAX_PREFIX_SLOTS} positions)")
                    })?;
                prefix_cache_asked = true;
            }
            "--parallel" => {
                let s = next_val(&mut i, "--parallel")?;
                if s.contains('=') {
                    let (opts, n) = model_opt(&mut per_model, &s, "--parallel")?;
                    opts.parallel = Some(
                        n.to_str()
                            .and_then(|v| v.parse::<u64>().ok())
                            .filter(|&n| {
                                gaudium::verified::ln_lanes_arg_ok(n, gaudium::engine::MAX_EMBED_LANES)
                            })
                            .ok_or_else(|| {
                                format!(
                                    "--parallel expects <model id>=<1..={}>, got '{s}'",
                                    gaudium::engine::MAX_EMBED_LANES
                                )
                            })?,
                    );
                } else {
                    parallel = s
                        .parse()
                        .ok()
                        .filter(|&n| {
                            gaudium::verified::ln_lanes_arg_ok(n, gaudium::engine::MAX_EMBED_LANES)
                        })
                        .ok_or_else(|| {
                            format!(
                                "invalid --parallel '{s}' (1 to {} lanes, or <id>=<N>)",
                                gaudium::engine::MAX_EMBED_LANES
                            )
                        })?;
                }
            }
            "--max-choices" => {
                let s = next_val(&mut i, "--max-choices")?;
                max_choices = s
                    .parse()
                    .ok()
                    .filter(|&n| gaudium::verified::ch_n_ok(n, gaudium::server::MAX_CHOICES))
                    .ok_or_else(|| {
                        format!(
                            "invalid --max-choices '{s}' (1 to {} choices)",
                            gaudium::server::MAX_CHOICES
                        )
                    })?;
            }
            "--cache-ram" => {
                // GiB, whole or decimal ("8", "0.5"); 0 turns the host tier off
                let s = next_val(&mut i, "--cache-ram")?;
                let gib: f64 = s
                    .parse()
                    .ok()
                    .filter(|g: &f64| g.is_finite() && *g >= 0.0)
                    .ok_or_else(|| format!("invalid --cache-ram '{s}' (GiB, 0 = off)"))?;
                cache_ram_bytes = Some((gib * (1u64 << 30) as f64) as u64);
            }
            "--response-store" => {
                let s = next_val(&mut i, "--response-store")?;
                response_store.entries = s
                    .parse()
                    .map_err(|_| format!("invalid --response-store '{s}' (responses, 0 = off)"))?;
            }
            "--response-store-mb" => {
                let s = next_val(&mut i, "--response-store-mb")?;
                response_store.bytes = s
                    .parse::<u64>()
                    .ok()
                    .and_then(|mb| mb.checked_mul(1 << 20))
                    .ok_or_else(|| format!("invalid --response-store-mb '{s}' (MiB)"))?;
            }
            "--queue-config" => {
                queue_config = Some(PathBuf::from(next_val(&mut i, "--queue-config")?))
            }
            "--api-key" => api_key = Some(next_val(&mut i, "--api-key")?),
            "--a2ui" => a2ui = true,
            "--ghost-drafts" => ghost_drafts = true,
            "--a2ui-prompt" => {
                a2ui_prompt = Some(PathBuf::from(next_val(&mut i, "--a2ui-prompt")?))
            }
            "--tls-cert" => tls_cert = Some(PathBuf::from(next_val(&mut i, "--tls-cert")?)),
            "--tls-key" => tls_key = Some(PathBuf::from(next_val(&mut i, "--tls-key")?)),
            "--tls-http" => {
                use gaudium::core::listener::PlainHttpMode as M;
                let s = next_val(&mut i, "--tls-http")?;
                tls_http = match s.as_str() {
                    "redirect" => M::LsHttpRedirect,
                    "allow" => M::LsHttpAllow,
                    "strict" => M::LsHttpStrict,
                    _ => {
                        return Err(format!(
                            "invalid --tls-http '{s}' (expected redirect, allow or strict)"
                        ))
                    }
                };
            }
            "--hsts-max-age" => {
                let s = next_val(&mut i, "--hsts-max-age")?;
                hsts_max_age = Some(
                    s.parse()
                        .ok()
                        .filter(|&n: &u64| n <= 63_072_000)
                        .ok_or_else(|| {
                            format!("invalid --hsts-max-age '{s}' (seconds, 0 to 63072000)")
                        })?,
                );
            }
            "--http-max-header-kb" => {
                let s = next_val(&mut i, "--http-max-header-kb")?;
                http_head.bytes = s
                    .parse::<usize>()
                    .ok()
                    .filter(|n| (1..=1024).contains(n))
                    .ok_or_else(|| format!("invalid --http-max-header-kb '{s}' (1 to 1024 KiB)"))?
                    * 1024;
            }
            "--http-max-headers" => {
                let s = next_val(&mut i, "--http-max-headers")?;
                http_head.lines = s
                    .parse()
                    .ok()
                    .filter(|n| (1..=10_000).contains(n))
                    .ok_or_else(|| format!("invalid --http-max-headers '{s}' (1 to 10000)"))?;
            }
            "--mcp-proxy" => mcp_proxy.enabled = true,
            "--mcp-proxy-allow" => mcp_proxy
                .allow
                .push(next_val(&mut i, "--mcp-proxy-allow")?),
            "--mcp-proxy-allow-private" => mcp_proxy
                .allow_private
                .push(next_val(&mut i, "--mcp-proxy-allow-private")?),
            "--server-name" => mcp_proxy
                .server_names
                .push(next_val(&mut i, "--server-name")?),
            "--mcp-proxy-max-mb" => {
                let s = next_val(&mut i, "--mcp-proxy-max-mb")?;
                mcp_proxy.max_response_mb = s
                    .parse()
                    .map_err(|_| format!("invalid --mcp-proxy-max-mb '{s}'"))?;
            }
            "--mcp-proxy-timeout" => {
                let s = next_val(&mut i, "--mcp-proxy-timeout")?;
                mcp_proxy.idle_timeout_s = s
                    .parse()
                    .map_err(|_| format!("invalid --mcp-proxy-timeout '{s}'"))?;
            }
            "--mcp-proxy-ca" => {
                mcp_proxy.ca_file = Some(PathBuf::from(next_val(&mut i, "--mcp-proxy-ca")?))
            }
            "--pdf-max-mb" => {
                let s = next_val(&mut i, "--pdf-max-mb")?;
                pdf.max_bytes = s
                    .parse::<u64>()
                    .ok()
                    .filter(|&n| (1..=4096).contains(&n))
                    .ok_or_else(|| format!("invalid --pdf-max-mb '{s}' (MiB, 1 to 4096)"))?
                    << 20;
            }
            "--pdf-max-pages" => {
                let s = next_val(&mut i, "--pdf-max-pages")?;
                pdf.max_pages = s
                    .parse::<u64>()
                    .ok()
                    .filter(|&n| (1..=1_000_000).contains(&n))
                    .ok_or_else(|| format!("invalid --pdf-max-pages '{s}' (1 to 1000000)"))?;
            }
            "--pdf-max-inflate-mb" => {
                let s = next_val(&mut i, "--pdf-max-inflate-mb")?;
                pdf.max_decoded = s
                    .parse::<u64>()
                    .ok()
                    .filter(|&n| (1..=65_536).contains(&n))
                    .ok_or_else(|| {
                        format!("invalid --pdf-max-inflate-mb '{s}' (MiB, 1 to 65536)")
                    })?
                    << 20;
            }
            "--pdf-max-heap-mb" => {
                let s = next_val(&mut i, "--pdf-max-heap-mb")?;
                pdf.max_heap = s
                    .parse::<u64>()
                    .ok()
                    .filter(|&n| (1..=1_048_576).contains(&n))
                    .ok_or_else(|| {
                        format!("invalid --pdf-max-heap-mb '{s}' (MiB, 1 to 1048576)")
                    })?
                    << 20;
            }
            "--pdf-max-docs" => {
                let s = next_val(&mut i, "--pdf-max-docs")?;
                pdf.max_docs = s
                    .parse::<u64>()
                    .ok()
                    .filter(|&n| (1..=100_000).contains(&n))
                    .ok_or_else(|| format!("invalid --pdf-max-docs '{s}' (1 to 100000)"))?;
            }
            "--pdf-max-forms" => {
                let s = next_val(&mut i, "--pdf-max-forms")?;
                pdf.max_forms = s
                    .parse::<u64>()
                    .ok()
                    .filter(|&n| (1..=100_000_000).contains(&n))
                    .ok_or_else(|| format!("invalid --pdf-max-forms '{s}' (1 to 100000000)"))?;
            }
            "--pdf-max-work" => {
                let s = next_val(&mut i, "--pdf-max-work")?;
                pdf.max_work = s
                    .parse::<u64>()
                    .ok()
                    .filter(|&n| (1..=10_000_000_000).contains(&n))
                    .ok_or_else(|| format!("invalid --pdf-max-work '{s}' (1 to 10000000000)"))?;
            }
            "--verbose" => verbose = true,
            "--debug-endpoints" => debug_endpoints = true,
            "--xray" => xray = true,
            "--files-dir" => files_dir = Some(PathBuf::from(next_val(&mut i, "--files-dir")?)),
            "--files-quota-gb" => {
                files_quota_gb = Some(parse_amount(
                    &next_val(&mut i, "--files-quota-gb")?,
                    "--files-quota-gb",
                )?)
            }
            "--files-max-mb" => {
                files_max_mb = Some(parse_amount(
                    &next_val(&mut i, "--files-max-mb")?,
                    "--files-max-mb",
                )?)
            }
            "--files-max-count" => {
                let s = next_val(&mut i, "--files-max-count")?;
                files_max_count = Some(
                    s.parse()
                        .ok()
                        .filter(|&n| n > 0)
                        .ok_or_else(|| format!("invalid --files-max-count '{s}' (at least 1)"))?,
                );
            }
            "--files-max-uploads" => {
                let s = next_val(&mut i, "--files-max-uploads")?;
                files_max_uploads = Some(
                    s.parse()
                        .ok()
                        .filter(|n| (1..=4096).contains(n))
                        .ok_or_else(|| format!("invalid --files-max-uploads '{s}' (1 to 4096)"))?,
                );
            }
            "--files-min-rate-kb" => {
                let s = next_val(&mut i, "--files-min-rate-kb")?;
                files_min_rate_kb = Some(
                    s.parse()
                        .ok()
                        .filter(|&n| n <= 1 << 20)
                        .ok_or_else(|| {
                            format!("invalid --files-min-rate-kb '{s}' (0 to 1048576 KiB/s)")
                        })?,
                );
            }
            "--batch-dir" => batch_dir = Some(PathBuf::from(next_val(&mut i, "--batch-dir")?)),
            "--batch-quota-gb" => {
                batch_quota_gb = Some(parse_amount(&next_val(&mut i, "--batch-quota-gb")?, "--batch-quota-gb")?)
            }
            "--batch-max-mb" => {
                batch_max_mb = Some(parse_amount(&next_val(&mut i, "--batch-max-mb")?, "--batch-max-mb")?)
            }
            "--batch-max-requests" => {
                let s = next_val(&mut i, "--batch-max-requests")?;
                batch_max_requests = Some(
                    s.parse()
                        .ok()
                        .filter(|n| (1..=1_000_000).contains(n))
                        .ok_or_else(|| format!("invalid --batch-max-requests '{s}' (1 to 1000000)"))?,
                );
            }
            "--batch-keep-days" => {
                let s = next_val(&mut i, "--batch-keep-days")?;
                batch_keep_days = Some(
                    s.parse()
                        .ok()
                        .filter(|n| (1..=3650).contains(n))
                        .ok_or_else(|| format!("invalid --batch-keep-days '{s}' (1 to 3650)"))?,
                );
            }
            other => return Err(format!("unknown --serve flag '{other}'")),
        }
        i += 1;
    }

    if models.is_empty() {
        if let Ok(m) = env::var("GAUDIUM_MODEL") {
            if !m.is_empty() {
                models.push(parse_model_arg(&m));
            }
        }
    }
    // A routed server checks each selected Qwen4 alias itself.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    if gaudium::engine::qwen4::direct::prefill_commit_asked()?
        && direct_h6.is_none()
    {
        return Err("GAUDIUM_Q4_DIRECT_PREFILL_COMMIT=1 requires --q4-direct".into());
    }
    if direct_h6.is_none() && (!direct_models.is_empty() || direct_nic.is_some() || direct_plan.is_some() || direct_reader.is_some()) {
        return Err("Direct-SCAL server options require --q4-direct".into());
    }
    if mg_h6.is_none() && !mg_models.is_empty() {
        return Err("--mg-direct-model requires --mg-direct".into());
    }
    // the mock engine (`--mock-engine`) runs no kernel
    let kernels_dir = match kernels_dir {
        Some(d) => d,
        None if mock_engine => PathBuf::new(),
        None => return Err("missing --kernels <dir> (or GAUDIUM_KERNELS)".into()),
    };
    if ui_dir.is_none() {
        let default_ui = PathBuf::from("ui");
        if default_ui.is_dir() {
            ui_dir = Some(default_ui);
        }
    }

    let cache_trim = match cache_max_gb {
        None => {
            if cache_keep_days.is_some() || cache_trim_every.is_some() {
                return Err("--cache-keep-days and --cache-trim-every need --cache-max-gb".into());
            }
            None
        }
        Some(gb) => {
            let dir = if no_cache {
                None
            } else {
                cache_dir
                    .clone()
                    .or_else(|| RecipeCache::from_env().root().map(Path::to_path_buf))
            };
            let dir = dir.ok_or(
                "--cache-max-gb needs the recipe cache on (--cache-dir or GAUDIUM_RECIPE_CACHE, \
                 without --no-cache)",
            )?;
            let keep = cache_keep_days.unwrap_or(recipe_trim::DEFAULT_KEEP_DAYS);
            let every = cache_trim_every.unwrap_or(recipe_trim::DEFAULT_TRIM_EVERY_MIN);
            Some(recipe_trim::ServerTrim {
                dir,
                opts: recipe_trim::TrimOptions::from_gib_days(gb, keep, false)?,
                every: std::time::Duration::from_secs(every.saturating_mul(60)),
            })
        }
    };

    let hsts_max_age =
        gaudium::server::hsts_max_age_for(tls_cert.is_some(), port, hsts_max_age)?;

    if mock_speed.is_some() && !mock_engine {
        return Err("--mock-speed needs --mock-engine".into());
    }
    if mock_engine && build_cache {
        return Err("--mock-engine compiles nothing: it cannot be combined with --build-cache".into());
    }
    let mock_engine = mock_engine
        .then(|| mock_speed.unwrap_or(gaudium::engine::mock::DEFAULT_TOK_S));

    if files_dir.is_none()
        && (files_quota_gb.is_some()
            || files_max_mb.is_some()
            || files_max_count.is_some()
            || files_max_uploads.is_some()
            || files_min_rate_kb.is_some())
    {
        return Err("--files-quota-gb, --files-max-mb, --files-max-count, --files-max-uploads and \
                    --files-min-rate-kb need --files-dir"
            .into());
    }
    if batch_dir.is_none()
        && (batch_quota_gb.is_some() || batch_max_mb.is_some() || batch_max_requests.is_some() || batch_keep_days.is_some())
    {
        return Err("--batch-quota-gb, --batch-max-mb, --batch-max-requests and --batch-keep-days need --batch-dir".into());
    }
    let batches = {
        use gaudium::server::batches as b;
        b::BatchOptions {
            dir: batch_dir,
            quota_bytes: batch_quota_gb.map_or(b::DEFAULT_QUOTA_BYTES, |g| (g * (1u64 << 30) as f64) as u64),
            max_requests: batch_max_requests.unwrap_or(b::DEFAULT_MAX_REQUESTS),
            max_input_bytes: batch_max_mb.map_or(b::DEFAULT_MAX_INPUT_BYTES, |m| (m * (1u64 << 20) as f64) as u64),
            keep_secs: batch_keep_days.unwrap_or(b::DEFAULT_KEEP_DAYS) * 86_400,
        }
    };
    let files = gaudium::server::file_store::FileStoreOptions {
        dir: files_dir,
        quota_bytes: files_quota_gb.map_or(
            gaudium::server::file_store::DEFAULT_QUOTA_BYTES,
            |g| (g * (1u64 << 30) as f64) as u64,
        ),
        max_file_bytes: files_max_mb.map_or(
            gaudium::server::file_store::DEFAULT_MAX_FILE_BYTES,
            |m| (m * (1u64 << 20) as f64) as u64,
        ),
        max_files: files_max_count.unwrap_or(gaudium::server::file_store::DEFAULT_MAX_FILES),
        max_uploads: files_max_uploads
            .unwrap_or(gaudium::server::file_store::DEFAULT_MAX_UPLOADS),
        min_rate_bytes: files_min_rate_kb
            .map_or(gaudium::server::file_store::DEFAULT_MIN_RATE_BYTES, |k| k << 10),
    };

    if !profile.is_empty() {
        // as for --generate: the template before the device opens (the batched lane recipes
        // compile in the process, the others load from the recipe cache)
        gaudium::synapse::profiler::setup_env();
    }
    if card_queue_tool.is_some() && idle_park_given {
        return Err("--idle-park and --card-queue do not go together: with --card-queue the card is given back by --idle-yield and --idle-release".into());
    }
    if card_queue_tool.is_some()
        && card_lane != gaudium::server::CardLane::Normal
        && card_lease > gaudium::server::CardQueueConfig::SHORT_LANE_LEASE_MIN
    {
        return Err(format!(
            "--card-lease {card_lease}: the {} lane takes at most {} minutes per renewal (renewals run every 30 s); use --card-lane normal for a longer lease",
            card_lane.name(),
            gaudium::server::CardQueueConfig::SHORT_LANE_LEASE_MIN
        ));
    }
    let card_queue_dir = match (&card_queue_tool, card_queue_dir) {
        (Some(tool), None) => Some(gaudium::server::CardQueueConfig::default_dir(tool)?),
        (_, dir) => dir,
    };
    let card_queue = card_queue_tool.map(|tool| gaudium::server::CardQueueConfig {
        dir: card_queue_dir.clone().unwrap_or_default(),
        owner: card_owner
            .clone()
            .or_else(|| env::var("GAUDI_CARD_OWNER").ok().filter(|o| !o.is_empty()))
            .unwrap_or_else(|| "server/gaudium".into()),
        lease_min: card_lease,
        lane: card_lane,
        limits: gaudium::core::card_share::IdleLimits {
            yield_s: idle_yield,
            pause_s: card_fair_pause,
            fair_s: card_fair_wait,
            release_s: idle_release,
            max_wait_s: card_fair_max_wait,
        },
        control: gaudium::server::CardControl::from_env(),
        beat_s: 30,
        release_wait_s: 60,
        recheck_s: 15,
        tool,
    });
    let dfusion = df_args.finish()?;
    if dfusion.is_some() && (build_cache || mock_engine.is_some()) {
        return Err("DFusion needs a live generation engine".into());
    }
    let cfg = ServerConfig {
        dfusion,
        host,
        port,
        models,
        kernels_dir,
        ui_dir,
        max_ctx,
        cache_dir,
        no_cache,
        recipe_preparation,
        lazy,
        mock_engine,
        idle_park_secs: if card_queue.is_some() { 0 } else { idle_park_secs },
        queue_config,
        card_queue,
        api_key,
        a2ui,
        a2ui_prompt,
        ghost_drafts,
        verbose,
        debug_endpoints,
        xray,
        per_model,
        draft_k,
        draft_step,
        vision,
        vision_max_patches,
        vision_max_tokens,
        vision_host,
        vision_host_mb,
        audio_max_tokens,
        prefix_slots,
        prefix_cache_asked,
        mcp_proxy,
        pdf,
        tls_cert,
        tls_key,
        tls_http,
        hsts_max_age,
        http_head,
        ple_tier,
        cache_ram_bytes,
        parallel,
        max_choices,
        cache_trim,
        profile,
        response_store,
        files,
        batches,
        turn_prefill,
        vdec,
        loop_guard,
        embed_batch,
        pooling,
        embeddings,
        switch_hold_secs,
        exit_on_card_fault,
    };
    let (q3_nic, [mg_nic, g4_nic, ik2_nic]) = gaudium::observatory::stock_profiles(stock_nic, q3_nic, q3_h6.is_some(), [mg_h6.is_some(), g4_h6.is_some(), ik2_h6.is_some()])?;
    gaudium::observatory::validate_targets(&[
        (direct_h6.is_some(), direct_nic.is_some()),
        (q3_h6.is_some(), q3_nic.is_some()),
        (mg_h6.is_some(), mg_nic.is_some()),
        (g4_h6.is_some(), g4_nic.is_some()),
        (ik2_h6.is_some(), ik2_nic.is_some()),
    ])?;
    match (card_telemetry, card_telemetry_device) {
        (Some(v), dev) => gaudium::server::telemetry::configure(
            gaudium::server::telemetry::SourceSpec::parse(&v, dev.unwrap_or(0))?,
        ),
        (None, Some(_)) => return Err("--card-telemetry-device needs --card-telemetry".into()),
        (None, None) => {}
    }
    // The standalone DFusion spelling selects the same isolated owner and
    // request protocol as an explicitly routed alias, even without NIC taps. So does standalone
    // Qwen4, except with a schedule or reader of the diagnostic one-row engine.
    let q4_alias = direct_h6.is_some() && !step_prefill && !build_cache && matches!(
        (direct_reader.as_deref(), direct_plan.as_deref()), (None, None) | (Some("reports"), Some("token")));
    if (cfg.dfusion.is_some() || q4_alias) && cfg.models.len() == 1
        && q3_models.is_empty() && direct_models.is_empty() && mg_models.is_empty()
    {
        let id = &cfg.models[0].id;
        match (q3_h6.is_some(), direct_h6.is_some(), mg_h6.is_some()) {
            (true, false, false) => q3_models.push(id.clone()),
            (false, true, false) => direct_models.push(id.clone()),
            (false, false, true) => mg_models.push(id.clone()),
            (false, false, false) => {}
            _ => return Err("select one Direct backend per model".into()),
        }
    }
    let direct_ids = [&q3_models, &direct_models, &mg_models, &g4_models, &ik2_models].map(|ids| ids.as_slice()).concat();
    gaudium::weight_patch::options().validate_server(&cfg.models, &direct_ids, cfg.mock_engine.is_some(), build_cache)?;
    if mg_h6.is_some() && mg_models.is_empty() {
        return Err("select the Muse Glimmer alias with --mg-direct-model".into());
    }
    if g4_h6.is_some() == g4_models.is_empty() && (g4_h6.is_some() || !g4_models.is_empty()) {
        return Err("Use --g4-direct and --g4-direct-model together for routed service".into());
    }
    if ik2_h6.is_some() == ik2_models.is_empty() {
        return Err("Use --ik2-direct and --ik2-direct-model together for routed service".into());
    }
    if !q3_models.is_empty() || !direct_models.is_empty() || !mg_models.is_empty() || !g4_models.is_empty() || !ik2_models.is_empty() {
        if !serve_flags.contains(&"--serve") || build_cache || step_prefill {
            return Err("Direct aliases require --serve without recipe builds or step comparisons".into());
        }
        if q3_h6.is_some() == q3_models.is_empty() {
            return Err("Use --q3-direct and --q3-direct-model together for routed service".into());
        }
        if direct_h6.is_some() == direct_models.is_empty() {
            return Err("Use --q4-direct and --q4-direct-model together for routed service".into());
        }
        if mg_h6.is_some() == mg_models.is_empty() {
            return Err("Use --mg-direct and --mg-direct-model together for routed service".into());
        }
        return gaudium::server::run_routed_server(
            cfg,
            [
                q3_h6.map(|h6| gaudium::server::DirectAliases { ids: &q3_models, h6, profile: q3_nic }),
                direct_h6.map(|h6| gaudium::server::DirectAliases {
                    ids: &direct_models,
                    h6: PathBuf::from(h6),
                    profile: direct_nic.map(PathBuf::from),
                }),
                mg_h6.map(|h6| gaudium::server::DirectAliases { ids: &mg_models, h6, profile: mg_nic }),
                g4_h6.map(|h6| gaudium::server::DirectAliases { ids: &g4_models, h6, profile: g4_nic }),
                ik2_h6.map(|h6| gaudium::server::DirectAliases { ids: &ik2_models, h6, profile: ik2_nic }),
            ],
            direct_reader.as_deref(),
            direct_plan.as_deref(),
        );
    }
    if let Some(h6) = q3_h6 {
        if build_cache || step_prefill || direct_h6.is_some() || !direct_front || !args.first().is_some_and(|a| a == "--serve") {
            return Err("--q3-direct requires --serve first, with only optional NIC taps and no other backend".into());
        }
        return gaudium::server::run_dspine_server(cfg, &serve_flags, h6, q3_nic);
    }
    if let Some(h6) = direct_h6 {
        if !args.first().is_some_and(|s| s == "--serve") {
            return Err("--q4-direct requires --serve first after any tap flags".into());
        }
        if !direct_front {
            return Err("--q4-direct requires --serve without global runtime options except Direct NIC taps".into());
        }
        return gaudium::server::run_direct_server(
            cfg, &serve_flags, PathBuf::from(h6), direct_nic.map(PathBuf::from),
            direct_reader.as_deref(), direct_plan.as_deref(),
        );
    }
    if step_prefill {
        return gaudium::server::run_step_server(cfg, &serve_flags);
    }
    // `--serve ... --build-cache`: compile the served models' recipes without the card, then exit
    if build_cache {
        return gaudium::server::build_cache(&cfg, &build_cache_only);
    }
    run_server(cfg)
}

fn run_embed(args: &[String]) -> Result<(), String> {
    let mut model_dir: Option<PathBuf> = env::var("GAUDIUM_MODEL")
        .ok()
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    let mut kernels_dir: Option<PathBuf> = env::var("GAUDIUM_KERNELS")
        .ok()
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    let mut max_ctx = KV_CHUNK;
    let mut embed_batch = gaudium::engine::embed::DEFAULT_EMBED_BATCH;
    let mut pooling: Option<gaudium::model_spec::PoolingType> = None;
    let mut cache_dir: Option<PathBuf> = None;
    let mut no_cache = false;
    let mut build_cache = false;
    let mut mock_engine = false;
    let mut verbose = false;
    let mut texts: Vec<String> = Vec::new();
    let mut q3_h6: Option<PathBuf> = None;
    let mut precision = WeightPrecision::Auto;
    let (mut fp8_act, mut fp8_cache) = (None, None);

    let mut i = 0usize;
    while i < args.len() {
        let flag = args[i].as_str();
        let next_val = |idx: &mut usize, name: &str| -> Result<String, String> {
            *idx += 1;
            args.get(*idx)
                .cloned()
                .ok_or_else(|| format!("missing value for {name}"))
        };
        match flag {
            "--embed" => {
                if let Some(next) = args.get(i + 1) {
                    if !next.starts_with('-') {
                        texts.push(next.clone());
                        i += 1;
                    }
                }
            }
            "--prompt" => texts.push(next_val(&mut i, "--prompt")?),
            "--model" => model_dir = Some(PathBuf::from(next_val(&mut i, "--model")?)),
            "--kernels" => kernels_dir = Some(PathBuf::from(next_val(&mut i, "--kernels")?)),
            "--max-ctx" => {
                let s = next_val(&mut i, "--max-ctx")?;
                max_ctx = s
                    .parse::<u64>()
                    .ok()
                    .filter(|&n| n > 0)
                    .ok_or_else(|| format!("invalid --max-ctx '{s}'"))?;
            }
            "--embed-batch" => {
                let s = next_val(&mut i, "--embed-batch")?;
                let raw = s
                    .parse::<u64>()
                    .ok()
                    .filter(|&n| n > 0)
                    .ok_or_else(|| format!("invalid --embed-batch '{s}'"))?;
                embed_batch = gaudium::engine::embed::normalize_embed_batch(raw)?;
            }
            "--pooling" => {
                let s = next_val(&mut i, "--pooling")?;
                pooling = Some(gaudium::model_spec::PoolingType::parse(&s).ok_or_else(|| {
                    format!("invalid --pooling '{s}' (last, mean, cls)")
                })?);
            }
            "--q3-direct" => {
                if q3_h6.replace(PathBuf::from(next_val(&mut i, "--q3-direct")?)).is_some() {
                    return Err("duplicate --q3-direct".into());
                }
            }
            "--precision" => {
                let s = next_val(&mut i, "--precision")?;
                precision = WeightPrecision::parse(&s).ok_or_else(|| format!("invalid --precision '{s}' (auto, bf16, fp8)"))?;
            }
            "--fp8-act" => fp8_act = Some(PathBuf::from(next_val(&mut i, "--fp8-act")?)),
            "--fp8-cache" => fp8_cache = Some(PathBuf::from(next_val(&mut i, "--fp8-cache")?)),
            "--cache-dir" => cache_dir = Some(PathBuf::from(next_val(&mut i, "--cache-dir")?)),
            "--no-cache" => no_cache = true,
            "--build-cache" => build_cache = true,
            "--mock-engine" => mock_engine = true,
            "--verbose" | "-v" => verbose = true,
            other => return Err(format!("unknown --embed flag '{other}'")),
        }
        i += 1;
    }

    let model_dir =
        model_dir.ok_or_else(|| "missing --model <dir> (or GAUDIUM_MODEL env var)".to_string())?;
    let kernels_dir = match kernels_dir {
        Some(d) => d,
        None if mock_engine => PathBuf::new(),
        None => return Err("missing --kernels <dir> (or GAUDIUM_KERNELS env var)".into()),
    };

    let text = gaudium::model_text::ModelText::open(&model_dir)?;
    let spec = text.spec()?;
    let tok = text.tokenizer_for(&spec)?;
    let mut cfg = Qwen3Config::new(model_dir.clone(), kernels_dir);
    cfg.max_ctx = max_ctx;
    cfg.cache_dir = cache_dir;
    cfg.no_cache = no_cache;
    cfg.verbose = verbose;
    cfg.embed_mode = true;
    cfg.embed_batch = embed_batch;
    cfg.embed_pooling = pooling;

    if q3_h6.is_some() && (build_cache || mock_engine) {
        return Err("--q3-direct has no recipes to build and no mock engine".into());
    }
    if q3_h6.is_some() {
        gaudium::engine::option_support::check_direct_load(
            &cfg,
            gaudium::engine::option_support::DirectEngine::Qwen3Embed,
        )?;
    }
    if q3_h6.is_none() && (precision.converts() || fp8_act.is_some() || fp8_cache.is_some()) {
        return Err("FP8 weights of an embedding model need --q3-direct".into());
    }
    if precision == WeightPrecision::Lbf16 {
        return Err("--precision lbf16 is currently only wired for Direct Muse Glimmer (not embeddings)".into());
    }
    (cfg.precision, cfg.fp8_act, cfg.fp8_cache) = (precision, fp8_act, fp8_cache);
    if build_cache {
        return gaudium::engine::build_cache(&cfg, &[]);
    }
    if texts.is_empty() {
        return Err("provide at least one --embed <text> input (or --build-cache)".into());
    }

    let items: Vec<Vec<i32>> = texts
        .iter()
        .map(|t| text.encode_embedding_text(&tok, t))
        .collect();
    if verbose {
        eprintln!(
            "[gaudium] embed standalone inputs={} tokens={:?} pooling={:?}",
            items.len(),
            items.iter().map(Vec::len).collect::<Vec<_>>(),
            pooling.unwrap_or(spec.pooling),
        );
    }

    gaudium::signals::install();
    let mut engine: Box<dyn GenEngine> = if mock_engine {
        Box::new(gaudium::engine::mock::MockEngine::load(&cfg, 60.0)?)
    } else if let Some(h6) = q3_h6.as_deref() {
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        { gaudium::engine::qwen3::direct::load(&cfg, h6, None, false)? }
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        { let _ = h6; return Err("--q3-direct requires Linux x86-64".into()); }
    } else {
        load_engine(&cfg)?
    };
    let report = engine.embed_batch(
        &items,
        &gaudium::engine::EmbedOpts {
            pooling,
            dimensions: None,
            normalize: true,
        },
        None,
    )?;
    let model_id = model_dir
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("embedding")
        .to_string();
    let json = gaudium::engine::embed::format_embeddings_json(
        &model_id,
        &report.embeddings,
        report.prompt_tokens,
        false,
    );
    println!("{json}");
    Ok(())
}

fn main() {
    // A decoder process has nothing of the server's: not its signals, its clock or its options.
    if env::args().nth(1).as_deref() == Some(gaudium::media::soft::process::ARGUMENT) {
        gaudium::media::soft::process::serve();
    }
    // ahead of the first thread, so that every thread and worker has it
    gaudium::host_clock::ask();
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    if let Err(error) = gaudium::signals::register_direct() {
        eprintln!("Cannot register Direct-SCAL signal handling: {error}");
        process::exit(2);
    }

    let mut args: Vec<String> = env::args().collect();
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    if args.len() == 2 && matches!(args[1].as_str(),"--q4-direct-worker"|"--q4-direct-batch-worker"|"--q3-direct-worker"|"--q3-direct-batch-worker"|"--mg-direct-worker"|"--g4-direct-worker"|"--ik2-direct-worker") {
        gaudium::signals::install();
        let entry=if args[1]=="--q3-direct-worker"{gaudium::engine::qwen4::direct::serve_dspine_worker}
            else if args[1]=="--q3-direct-batch-worker"{gaudium::engine::qwen3::direct::batch_worker::serve_worker}
            else if args[1]=="--q4-direct-batch-worker"{gaudium::engine::qwen4::direct::batch_worker::serve_worker}
            else if args[1]=="--mg-direct-worker"{gaudium::engine::muse_glimmer::direct::worker::serve_worker}
            else if args[1]=="--g4-direct-worker"{gaudium::engine::gemma4::direct::serve_worker}
            else if args[1]=="--ik2-direct-worker"{gaudium::engine::inkling2::direct::worker::serve_worker}
            else {gaudium::engine::qwen4::direct::serve_worker};
        if let Err(e) = entry() {
            gaudium::engine::direct_left::tell_fault();
            eprintln!("Direct worker: {e}");
            process::exit(2);
        }
        return;
    }
    if args.get(1).is_some_and(|a| matches!(a.as_str(), "--dfusion-inspect" | "--dfusion-export")) {
        let result = match (&*args[1], &args[2..]) {
            ("--dfusion-inspect", [src]) => gaudium::dfusion::inspect(Path::new(src)).map(|s| println!("{s}")),
            ("--dfusion-export", [src, dst]) => gaudium::dfusion::export(Path::new(src), Path::new(dst)),
            _ => Err("usage: --dfusion-inspect PATH or --dfusion-export PATH OUTPUT".into()),
        };
        if let Err(e) = result {
            eprintln!("DFusion: {e}");
            process::exit(2);
        }
        return;
    }
    if args.get(1).is_some_and(|a| a == "--observatory-report") {
        match gaudium::observatory::report_file(&args[2..]) {
            Ok(report) => println!("{report}"),
            Err(e) => {
                eprintln!("FAIL: {e}");
                process::exit(2);
            }
        }
        return;
    }
    if args.get(1).is_some_and(|a| matches!(a.as_str(), "--direct-nic-profile" | "--q3-nic-profile")) {
        #[cfg(all(target_os = "linux",target_arch = "x86_64"))]
        let result=gaudium::engine::qwen3::direct::nic_profile(&args[2..]);
        #[cfg(not(all(target_os = "linux",target_arch = "x86_64")))]
        let result:Result<(),String>=Err("Direct NIC profiles require Linux x86-64".into());
        if let Err(e)=result{eprintln!("FAIL: {e}");process::exit(2)}
        return
    }
    if args.get(1).is_some_and(|a| a == "--q4-nic-profile") {
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        let result = gaudium::signals::run_direct_command(|| {
            gaudium::engine::qwen4::direct::nic_profile(&args[2..])
        });
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        let result: Result<(), String> = Err("--q4-nic-profile requires Linux x86-64".into());
        if let Err(e) = result {
            eprintln!("NIC PROFILE FAIL: {e}");
            process::exit(2);
        }
        return;
    }
    if let Some(command @ ("--q3-direct-batch" | "--q4-direct-batch" | "--g4-direct-batch" | "--ik2-direct-batch" | "--mg-direct-batch")) = args.get(1).map(String::as_str) {
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        let result = {
            use gaudium::engine::{gemma4, inkling2, muse_glimmer, qwen3, qwen4};
            let options = &args[2..];
            match command {
                "--q3-direct-batch" => qwen3::direct::batch::run_cli(options),
                "--q4-direct-batch" => qwen4::direct::multi::batch::run_cli(options),
                "--g4-direct-batch" => gemma4::direct::run_cli(options),
                "--ik2-direct-batch" => inkling2::direct::cli::run_cli(options),
                _ => gaudium::signals::run_direct_command(|| {
                    muse_glimmer::direct::batch::run_cli(options).map_err(|e| e.to_string())
                }),
            }
        };
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        let result: Result<(), String> = Err(format!("{command} requires Linux x86-64"));
        if let Err(e) = result {
            eprintln!("{command} failed: {e}");
            process::exit(1);
        }
        return;
    }
    // The direct process must never stage an image override or load Synapse.
    if args
        .get(1)
        .is_some_and(|a| matches!(a.as_str(), "--q4-direct-w12" | "--q4-direct-experts" | "--q4-direct-dag" | "--q4-direct-hot" | "--q4-direct-hc" | "--q4-v5-experts" | "--q4-v5-readout" | "--mg-direct-verify"))
    {
        let mode = args[1].as_str();
        let count = match mode {
            "--q4-direct-hc" | "--mg-direct-verify" => 6,
            "--q4-v5-experts" | "--q4-v5-readout" => 5,
            "--q4-direct-w12" => 3,
            _ => 4,
        };
        if args.len() != count
            || env::var_os("GAUDIUM_Q4_CAPTURE_W12").is_some()
            || env::var_os("GAUDIUM_Q4_CAPTURE_HOT").is_some()
        {
            eprintln!("FAIL: direct replay requires the capture and arguments shown in --help, with capture variables unset");
            process::exit(2);
        }
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        let result = gaudium::signals::run_direct_command(|| {
            use gaudium::engine::qwen4::direct;
            let path = |i: usize| Path::new(&args[i]);
            match mode {
                "--q4-v5-readout" => direct::replay_v5_readout(path(2), path(3), path(4)),
                "--q4-v5-experts" => direct::replay_v5_experts(&args[2], path(3), path(4)),
                "--q4-direct-hc" => direct::replay_hc(path(2), path(3), path(4), path(5)),
                "--q4-direct-hot" => direct::replay_hot(path(2), path(3)),
                "--q4-direct-dag" => direct::replay_dag(path(2), path(3)),
                "--q4-direct-experts" => direct::replay_experts(path(2), path(3)),
                "--q4-direct-w12" => direct::replay(path(2)),
                "--mg-direct-verify" => {
                    gaudium::engine::muse_glimmer::direct::verify_stage3_and_4(path(2), path(3), path(4), path(5))
                        .map_err(|e| e.to_string())
                }
                _ => Err("unknown Direct-SCAL replay".into()),
            }
        });
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        let result: Result<(), String> = Err("Direct expert execution requires Linux x86-64".into());
        if let Err(e) = result {
            eprintln!("FAIL: {e}");
            process::exit(1);
        }
        return;
    }
    // taken from the front (before the mode) so every mode works with it and no later
    // argument, such as a prompt that reads like the flag, is ever taken for it
    // `--no-comm-layer` and the `--flight-recorder` options, in any order
    let original_count = args.len();
    let mut direct_tap_args = 0;
    let mut direct_store_args = 0;
    let mut direct_steer_args = 0;
    let mut comm_layer_off = false;
    let mut placement_dir = None;
    let mut busy_wait = None;
    let mut flight = gaudium::synapse::flight_recorder::FrontOptions::default();
    let mut nic_firmware = None;
    let mut mme_buckets_v2 = false;
    let mut mme_firmware = None;
    let mut patches = gaudium::weight_patch::Options::default();
    let mut nic_options = gaudium::nic::options::FrontOptions::default();
    let mut breaker = gaudium::circuit_breaker::FrontOptions::default();
    let mut park = gaudium::prefix_park::FrontOptions::default();
    let mut prompts = gaudium::prompt_store::FrontOptions::default();
    loop {
        if gaudium::synapse::comm_layer::take_flag(&mut args) {
            comm_layer_off = true;
            continue;
        }
        let before = args.len();
        let direct_tap = matches!(args.get(1).map(String::as_str),
            Some("--context-radar" | "--context-radar-layer" | "--mind-reader" | "--observatory" | "--observatory-trace"));
        let direct_steer = matches!(args.get(1).map(String::as_str), Some("--steer"));
        match patches.take_one(&mut args).and_then(|taken| if taken { Ok(true) } else { nic_options.take_one(&mut args) }) {
            Ok(true) => {
                if direct_tap {
                    direct_tap_args += before - args.len();
                } else if direct_steer {
                    direct_steer_args += before - args.len();
                }
                continue;
            }
            Ok(false) => {}
            Err(e) => {
                eprintln!("FAIL: {e}");
                process::exit(2);
            }
        }
        match breaker.take_one(&mut args) {
            Ok(true) => continue,
            Ok(false) => {}
            Err(e) => {
                eprintln!("FAIL: {e}");
                process::exit(2);
            }
        }
        match gaudium::synapse::wait_poll::take_flag(&mut args) {
            Ok(Some(us)) => {
                busy_wait = Some(us);
                continue;
            }
            Ok(None) => {}
            Err(e) => {
                eprintln!("FAIL: {e}");
                process::exit(2);
            }
        }
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        match gaudium::engine::direct_load::packing::take_flag(&mut args) {
            Ok(true) => continue,
            Ok(false) => {}
            Err(e) => {
                eprintln!("FAIL: {e}");
                process::exit(2);
            }
        }
        match gaudium::nic::start::take_flag(&mut args) {
            Ok(Some(image)) => {
                nic_firmware = Some(image);
                continue;
            }
            Ok(None) => {}
            Err(e) => {
                eprintln!("FAIL: {e}");
                process::exit(2);
            }
        }
        if args.get(1).is_some_and(|arg| arg == "--mme-buckets-v2") {
            mme_buckets_v2 = true;
            args.remove(1);
            continue;
        }
        match gaudium::mme::start::take_flag(&mut args) {
            Ok(Some(image)) => {
                mme_firmware = Some(image);
                continue;
            }
            Ok(None) => {}
            Err(e) => {
                eprintln!("FAIL: {e}");
                process::exit(2);
            }
        }
        match gaudium::synapse::placement::take_flag(&mut args) {
            Ok(Some(d)) => {
                placement_dir = Some(d);
                continue;
            }
            Ok(None) => {}
            Err(e) => {
                eprintln!("FAIL: {e}");
                process::exit(2);
            }
        }
        match flight.take_one(&mut args).and_then(|took| {
            if took {
                Ok(true)
            } else {
                park.take_one(&mut args)
            }
        }) {
            Ok(true) => continue,
            Ok(false) => {}
            Err(e) => {
                eprintln!("FAIL: {e}");
                process::exit(2);
            }
        }
        match prompts.take_one(&mut args) {
            Ok(true) => {
                // (a standalone Direct owner takes these too)
                direct_store_args += before - args.len();
                continue;
            }
            Ok(false) => break,
            Err(e) => {
                eprintln!("FAIL: {e}");
                process::exit(2);
            }
        }
    }
    // Direct taps use only the independently authenticated deployment.
    // Reject any other front option before staging a Wave image or controls.
    // Direct steering supports standalone `--g4-direct`, `--mg-direct` and `--q3-direct`.
    let direct_steer_ok = args.iter().any(|a| matches!(a.as_str(), "--g4-direct" | "--mg-direct" | "--q3-direct"));
    let direct_front = args.len()
        + direct_tap_args
        + direct_store_args
        + if direct_steer_ok { direct_steer_args } else { 0 }
        == original_count;
    let mode = args.get(1).map(String::as_str);
    // Only an explicitly routed service owns Wave controls as well. Its
    // Direct workers have an independent environment and fresh loader.
    let routed = mode == Some("--serve")
        && args.iter().any(|a| matches!(a.as_str(), "--q4-direct-model" | "--q3-direct-model" | "--mg-direct-model" | "--g4-direct-model" | "--ik2-direct-model"));
    if !routed && matches!(mode, Some("--serve" | "--generate" | "--embed"))
        && args.windows(2).any(|pair| {
            matches!(pair[1].as_str(), "--q4-direct" | "--q3-direct" | "--mg-direct")
                && !(mode != Some("--serve") && matches!(pair[0].as_str(), "--prompt" | "--system"))
        })
    {
        if !direct_front {
            eprintln!("FAIL: Direct-SCAL requires --generate, --embed or --serve without global runtime options except Direct NIC taps and --prompt-store");
            process::exit(2);
        }
        if direct_tap_args > 0 && !args.iter().any(|a| matches!(a.as_str(), "--q4-direct-nic" | "--q3-direct-nic" | "--direct-nic")) {
            if args.iter().any(|a| a == "--q4-direct") {
                eprintln!("FAIL: Direct NIC taps require --q4-direct-nic <dir> and --q4-direct-plan token; or leave out --context-radar, --mind-reader and --observatory");
            } else {
                eprintln!("FAIL: Direct NIC taps require --direct-nic <dir>; or leave out --context-radar, --mind-reader and --observatory");
            }
            process::exit(2);
        }
    }
    if (env::var_os("GAUDIUM_Q4_CAPTURE_W12").is_some() || env::var_os("GAUDIUM_Q4_CAPTURE_HOT").is_some())
        && (!cfg!(all(target_os = "linux", target_arch = "x86_64"))
            || !args.get(1).is_some_and(|a| a == "--generate"))
    {
        eprintln!("FAIL: Qwen4 capture requires --generate on Linux x86-64");
        process::exit(2);
    }
    let park = match park.finish() {
        Ok(p) => p,
        Err(e) => {
            eprintln!("FAIL: {e}");
            process::exit(2);
        }
    };
    let prompts = match prompts.finish() {
        Ok(p) => p,
        Err(e) => {
            eprintln!("FAIL: {e}");
            process::exit(2);
        }
    };
    let flight = match flight.finish() {
        Ok(f) => f,
        Err(e) => {
            eprintln!("FAIL: {e}");
            process::exit(2);
        }
    };
    if args.iter().any(|a| a == "--help" || a == "-h") {
        print_usage();
        return;
    }
    if args.len() == 2 && (args[1] == "--version" || args[1] == "-V") {
        println!("gaudium {}", gaudium::version());
        return;
    }
    if let Err(e) = patches.install(args.get(1).map(String::as_str)) {
        eprintln!("FAIL: {e}");
        process::exit(2);
    }
    if comm_layer_off {
        // before any mode loads the runtime library, while the process is single-threaded
        gaudium::synapse::comm_layer::switch_off();
    }
    if let Some(cfg) = flight {
        gaudium::synapse::flight_recorder::configure(cfg);
    }
    if let Some(asked) = busy_wait {
        let budget = gaudium::synapse::wait_poll::configure(asked);
        eprintln!("{}", gaudium::synapse::wait_poll::log_line(asked, budget));
    }
    if let Some(dir) = placement_dir {
        // before any mode loads the runtime library, while the process is single-threaded
        if let Err(e) = gaudium::synapse::placement::configure(dir) {
            eprintln!("FAIL: {e}");
            process::exit(2);
        }
    }
    let breaker = match breaker.finish() {
        Ok(b) => b,
        Err(e) => {
            eprintln!("FAIL: {e}");
            process::exit(2);
        }
    };
    if breaker.as_ref().is_some_and(|c| c.nic) && nic_firmware.is_none() {
        eprintln!(
            "FAIL: {} needs {} <image> (and --no-comm-layer)",
            gaudium::circuit_breaker::NIC_FLAG,
            gaudium::nic::start::FLAG
        );
        process::exit(2);
    }
    match nic_options.finish() {
        Ok(mut o) => {
            if o.observatory && !matches!((mode, o.trace.is_some()), (Some("--serve"), false) | (Some("--generate"), true)) {
                eprintln!("FAIL: use --observatory before --serve or --observatory-trace <file> before --generate");
                process::exit(2);
            }
            if o.recorder && nic_firmware.is_none() {
                eprintln!(
                    "FAIL: {} needs {} <image> (and --no-comm-layer)",
                    gaudium::nic::options::RECORDER_FLAG,
                    gaudium::nic::start::FLAG
                );
                process::exit(2);
            }
            o.watchdog = breaker.as_ref().is_some_and(|c| c.nic);
            gaudium::nic::options::configure(o)
        }
        Err(e) => {
            eprintln!("FAIL: {e}");
            process::exit(2);
        }
    }
    if let Some(cfg) = breaker {
        gaudium::circuit_breaker::configure(cfg);
    }
    {
        // every probes file is read at the start: a file the firmware cannot take ends the start,
        // not a model's load, and a server says which probes each model has before it is loaded
        let o = gaudium::nic::options::get();
        for file in o.probes_file.iter().chain(o.probes_by_model.iter().map(|(_, f)| f)) {
            // (probes a model calibrates itself are made and read at its load)
            if gaudium::nic::options::probes_auto(file) {
                continue;
            }
            if let Err(e) = gaudium::nic::probes::load(file) {
                eprintln!("FAIL: {}: {e}", gaudium::nic::options::PROBES_FLAG);
                process::exit(2);
            }
        }
        // and every steering patch, for the same reasons
        for file in o.steer_file.iter().chain(o.steer_by_model.iter().map(|(_, f)| f)) {
            if let Err(e) = gaudium::steer::load(&gaudium::steer::Source::new(file, None)) {
                eprintln!("FAIL: {}: {e}", gaudium::nic::options::STEER_FLAG);
                process::exit(2);
            }
        }
    }
    if let Some(image) = nic_firmware {
        // after `--no-comm-layer` took effect, before any mode loads the runtime library
        if let Err(e) = gaudium::nic::start::prepare(&image) {
            eprintln!("FAIL: {e}");
            process::exit(2);
        }
    }
    if mme_buckets_v2 && mme_firmware.is_none() {
        eprintln!("FAIL: --mme-buckets-v2 requires --mme-firmware <image>");
        process::exit(2);
    }
    if let Some(image) = mme_firmware {
        // SAFETY: called during single-threaded startup before any worker thread or
        // `libSynapse.so` loads, and after `nic::start::prepare` so both SCAL patches compose.
        if let Err(e) = unsafe { gaudium::mme::start::prepare_with_buckets(&image, mme_buckets_v2) } {
            eprintln!("FAIL: {e}");
            process::exit(2);
        }
    }
    if let Some(opts) = park {
        gaudium::prefix_park::configure(opts);
    }
    if let Some(mut cfg) = prompts {
        cfg.ends = !args.iter().any(|a| a == "--serve");
        gaudium::prompt_store::configure(cfg);
    }
    if args.len() == 3 && args[1] == "--inspect-model" {
        if let Err(e) = inspect_model(Path::new(&args[2])) {
            eprintln!("FAIL: {e}");
            process::exit(1);
        }
        return;
    }
    if args.len() >= 4 && args[1] == "--compare-weights" {
        match compare_weights(Path::new(&args[2]), Path::new(&args[3]), &args[4..]) {
            Ok(true) => return,
            Ok(false) => process::exit(2),
            Err(e) => {
                eprintln!("FAIL: {e}");
                process::exit(1);
            }
        }
    }
    if args.len() == 4 && args[1] == "--tokenize" {
        if let Err(e) = run_tokenize(Path::new(&args[2]), &args[3]) {
            eprintln!("TOKENIZE FAIL: {e}");
            process::exit(1);
        }
        return;
    }
    if args.len() == 4 && args[1] == "--detokenize" {
        // the text of comma or whitespace separated token ids, special tokens written out
        let run = || -> Result<String, String> {
            let ids = parse_force_tokens(&args[3])?;
            Ok(gaudium::model_text::ModelText::open(Path::new(&args[2]))?.tokenizer()?.decode(&ids, false))
        };
        match run() {
            Ok(text) => println!("{text}"),
            Err(e) => {
                eprintln!("DETOKENIZE FAIL: {e}");
                process::exit(1);
            }
        }
        return;
    }
    if args.len() == 5 && args[1] == "--fp8-keep" {
        // an activation table with some kinds of matrices kept in BF16 (host only)
        let run = || -> Result<usize, String> {
            let text = std::fs::read_to_string(&args[3]).map_err(|e| format!("read {}: {e}", args[3]))?;
            let (table, kept) = gaudium::fp8::keep_sites_in_bf16(&text, &args[2])?;
            let mut out = std::fs::File::create_new(&args[4]).map_err(|e| format!("create {}: {e}", args[4]))?;
            out.write_all(table.as_bytes()).map_err(|e| format!("write {}: {e}", args[4]))?;
            Ok(kept)
        };
        match run() {
            Ok(kept) => println!("FP8 TABLE OK: {kept} sites stay in BF16 -> {}", args[4]),
            Err(e) => {
                eprintln!("FP8 TABLE FAIL: {e}");
                process::exit(1);
            }
        }
        return;
    }
    if args.len() == 4 && args[1] == "--apply-template" {
        // the prompt a chat request renders to with the model's own template (host only)
        let run = || -> Result<String, String> {
            let body = if args[3] == "-" {
                let mut s = String::new();
                std::io::Read::read_to_string(&mut std::io::stdin(), &mut s)
                    .map_err(|e| format!("read stdin: {e}"))?;
                s
            } else {
                std::fs::read_to_string(&args[3]).map_err(|e| format!("read {}: {e}", args[3]))?
            };
            gaudium::server::apply_chat_template(Path::new(&args[2]), &body)
        };
        match run() {
            Ok(prompt) => print!("{prompt}"),
            Err(e) => {
                eprintln!("APPLY TEMPLATE FAIL: {e}");
                process::exit(1);
            }
        }
        return;
    }
    if args.len() == 2 && args[1] == "--doctor" {
        let (report, tuning) = gaudium::synapse::preflight::run_doctor();
        print!("{}", report.format_doctor(&tuning));
        if report.blocks_open() {
            process::exit(1);
        }
        if !report.is_clean() {
            process::exit(2);
        }
        return;
    }
    if args.len() == 2 && args[1] == "--hpu-smoke" {
        if let Err(e) = hpu_smoke() {
            eprintln!("HPU SMOKE FAIL: {e}");
            process::exit(1);
        }
        return;
    }
    if args.len() == 2 && args[1] == gaudium::nic::selftest::FLAG {
        if let Err(e) = gaudium::nic::selftest::run() {
            eprintln!("NIC SELFTEST FAIL: {e}");
            process::exit(1);
        }
        return;
    }
    if args.len() == 2 && args[1] == gaudium::mme::selftest::FLAG {
        if let Err(e) = gaudium::mme::selftest::run() {
            eprintln!("MME SELFTEST FAIL: {e}");
            process::exit(1);
        }
        return;
    }
    if (args.len() == 2 || args.len() == 3) && args[1] == "--probe-copy" {
        let gib = match args.get(2).map(|s| s.parse::<u64>()) {
            None => 2,
            Some(Ok(g)) if g > 0 => g,
            _ => {
                eprintln!("COPY PROBE FAIL: --probe-copy expects a whole number of GiB");
                process::exit(1);
            }
        };
        if let Err(e) = gaudium::synapse::xfer::probe(gib) {
            eprintln!("COPY PROBE FAIL: {e}");
            process::exit(1);
        }
        return;
    }
    if (args.len() == 2 || args.len() == 3) && args[1] == "--probe-park-copy" {
        let gib = match args.get(2).map(|s| s.parse::<u64>()) {
            None => 4,
            Some(Ok(g)) if g > 0 => g,
            _ => {
                eprintln!("PARK COPY PROBE FAIL: --probe-park-copy expects a whole number of GiB");
                process::exit(1);
            }
        };
        if let Err(e) = gaudium::synapse::net_edma::probe(gib) {
            eprintln!("PARK COPY PROBE FAIL: {e}");
            process::exit(1);
        }
        return;
    }
    if args.len() >= 3 && args[1] == "--vision-suite" {
        match run_vision_suite(&args[1..]) {
            Ok(true) => return,
            Ok(false) => process::exit(1),
            Err(e) => {
                eprintln!("VISION SUITE FAIL: {e}");
                process::exit(2);
            }
        }
    }
    if args.iter().any(|a| a == "--fp8-pack") {
        if let Err(e) = run_fp8_pack(&args[1..]) {
            eprintln!("FP8 PACK FAIL: {e}");
            process::exit(1);
        }
        return;
    }
    if args.iter().any(|a| a == "--fp8-calibrate") {
        if let Err(e) = run_fp8_calibrate(&args[1..]) {
            eprintln!("FP8 CALIBRATE FAIL: {e}");
            process::exit(1);
        }
        return;
    }
    if args.iter().any(|a| a == "--kv-calibrate") {
        if let Err(e) = run_kv_calibrate(&args[1..]) {
            eprintln!("KV CALIBRATE FAIL: {e}");
            process::exit(1);
        }
        return;
    }
    if args.iter().any(|a| a == "--make-cert") {
        if let Err(e) = run_make_cert(&args[1..]) {
            eprintln!("MAKE CERT FAIL: {e}");
            process::exit(1);
        }
        return;
    }
    if args.iter().any(|a| a == "--trim-cache") {
        match run_trim_cache(&args[1..]) {
            Ok(true) => return,
            Ok(false) => process::exit(1),
            Err(e) => {
                eprintln!("TRIM CACHE FAIL: {e}");
                process::exit(2);
            }
        }
    }
    let serving = args.iter().any(|a| a == "--serve");
    let generating = args.iter().any(|a| a == "--generate");
    if !serving && !generating && args.iter().any(|a| a == "--embed") {
        if let Err(e) = run_embed(&args[1..]) {
            eprintln!("EMBED FAIL: {e}");
            process::exit(1);
        }
        return;
    }
    if !serving
        && args
            .iter()
            .any(|a| a == "--generate" || a == "--build-cache")
    {
        if let Err(e) = run_generate(&args[1..], direct_front) {
            eprintln!("GENERATE FAIL: {e}");
            process::exit(1);
        }
        return;
    }
    if args.iter().any(|a| a == "--serve") {
        let served = run_serve(&args[1..], direct_front);
        if let Err(e) = &served {
            gaudium::engine::direct_left::tell(format_args!("SERVE FAIL: {e}"));
        }
        match gaudium::server::fault_exit::end_code(served.is_err()) {
            0 => return,
            code => process::exit(code),
        }
    }

    // Smoke-check Slice 1 + Slice 2 verified core
    let mut dev = DeviceGuard::new();
    dev.transition(DevEvent::EvSynInit).expect("syn init");
    dev.transition(DevEvent::EvDevAcquire).expect("acquire");
    dev.transition(DevEvent::EvStreamsCreate).expect("streams");
    dev.transition(DevEvent::EvSealAlloc).expect("seal");

    let mut rec = RecipeGuard::new();
    rec.compile();
    rec.bind_workspace(256 << 20, 512 << 20, true)
        .expect("workspace fits");

    let mut slot = ExpertSlotGuard::new();
    slot.begin_fill().expect("fill");
    slot.mark_loaded().expect("loaded");
    slot.publish().expect("publish");

    let mut req = RequestGuard::new();
    req.apply(ReqEvent::EvReqStartPrefill).expect("prefill");
    req.apply(ReqEvent::EvReqPrefillDone).expect("decode");
    req.apply(ReqEvent::EvReqFinishStop).expect("stop");

    let mut pool = BlockPoolTracker::new(BLOCKS_PER_SLAB);
    pool.alloc(7).expect("alloc 7 blocks");

    let gib = 1u64 << 30;
    let usable = usable_hbm_bytes(96 * gib, 4 * gib, gib);
    let mut ledger = HbmLedgerGuard::new();
    ledger.record(HbmCat::CatWeights, 54 * gib);
    ledger.record(HbmCat::CatKv, 24 * gib);
    let margin = check_hbm_fit(ledger.total_bytes(), usable).expect("HBM fits");

    let budget = SequenceBudget::admit(1024, Some(4096), 262_144).expect("prompt admitted");
    validate_gqa(24, 4, 256).expect("Qwen3.8-27B GQA");
    validate_gdn(16, 48, 4).expect("Qwen3.8-27B GDN");
    validate_hidden(5120, 248_320).expect("Qwen3.8-27B hidden/vocab");

    println!(
        "Gaudium RustyBends v1 core OK:\n  \
         Slice 1: dev={:?}, recipe={:?}, slot={:?}, req={:?}\n  \
         Slice 2: pool={}/{}x{}MiB, hbm_margin={}GiB, served_ctx={}, seq_rem={}",
        dev.state(),
        rec.state(),
        slot.state(),
        req.state(),
        pool.allocated(),
        pool.capacity(),
        BLOCK_BYTES >> 20,
        margin >> 30,
        advertised_served_ctx(262_144),
        budget.remaining()
    );
}

#[cfg(test)]
mod tests {
    use super::{parse_force_tokens, tapped_params, teacher_nll_from_logprobs};

    #[test]
    fn prompt_dump_keeps_duplicate_inputs_and_labels_the_followup() {
        let mut out = Vec::new();
        let prompts = [vec![1], vec![2, 3], vec![1]];
        super::write_prompt_ids(&mut out, &prompts, Some(&[4, 5])).unwrap();
        assert_eq!(
            String::from_utf8(out).unwrap(),
            "PROMPT_IDS: [1]\nPROMPT_IDS: [2, 3]\nPROMPT_IDS: [1]\nAFTER_PROMPT_IDS: [4, 5]\n"
        );
    }

    #[test]
    fn a_calibration_makes_room_for_its_longest_prompt() {
        let prompts = |lens: &[usize]| lens.iter().map(|&n| (String::new(), vec![0; n])).collect::<Vec<_>>();
        for (asked, lens, want) in [(0, vec![1], 4096), (4096, vec![5, 3967, 9], 4096), (4096, vec![4154, 9], 8192), (32_768, vec![4154], 32_768), (5000, vec![1], 8192)] {
            let ctx = super::calibration_ctx(asked, &prompts(&lens));
            assert_eq!(ctx, want, "{asked} positions for {lens:?}");
            assert!(lens.iter().all(|&n| gaudium::core::budget::ctx_for_prompt(n as u64) <= ctx));
        }
    }

    #[test]
    fn q4_direct_requires_the_qualified_text_path() {
        use super::{
            check_direct_options as check,
            WeightPrecision::{self, Bf16, Fp8},
        };
        assert!(check(
            &[
                "--generate",
                "--q4-direct",
                "--prompt-file",
                "--sample-check",
                "--profile-steps"
            ],
            0.,
            Bf16,
            4096
        )
        .is_ok());
        for flag in [
            "--build-cache",
            "--spec",
            "--image",
            "--kv-dtype",
            "--draft-k",
        ] {
            assert!(check(&[flag], 0., Bf16, 4096).is_err());
        }
        assert!(check(&[], 0.5, Bf16, 4096).is_err());
        assert!(check(&[], 0., Fp8, 4096).is_err());
        let save = "--q4-save-prefill";
        let resume = "--q4-resume-prefill";
        let direct = "--q4-direct";
        let verify = [direct, "--spec", "--draft-model", "--draft-k", "--compare-k0"];
        assert!(check(&verify, 0., Bf16, 4096).is_ok());
        assert!(check(&verify, 0.25, Bf16, 4096).is_ok());
        // Converted FP8 runs on the block verifier, with or without a drafter.
        let mut fp8 = verify.to_vec();
        fp8.extend(["--fp8-act", "--fp8-cache"]);
        for p in [Fp8, WeightPrecision::HybridMoeFp8, WeightPrecision::Fp8All] {
            assert!(check(&fp8, 0., p, 8192).is_ok());
            assert!(check(&[direct, "--fp8-act", "--fp8-cache"], 0., p, 1048576).is_ok());
            assert!(check(&[direct, "--profile-steps"], 0., p, 4096).unwrap_err().starts_with("--profile-steps"));
        }
        for flag in ["--sampling", "--top-p", "--top-k", "--min-p"] {
            let mut sampled = verify.to_vec();
            sampled.push(flag);
            assert!(check(&sampled, 0.65, Bf16, 4096).is_ok());
        }
        assert!(check(&[direct, "--spec"], 0., Bf16, 4096).is_err());
        for flag in ["--draft-model", "--draft-k", "--compare-k0"] {
            assert!(check(&[direct, flag], 0., Bf16, 4096).is_err());
        }
        // A reference stream is scored on the verifier at K=0.
        let mut scored = fp8.clone();
        scored.extend(["--force-tokens-file", "--prompt-ids-file", "--no-eos"]);
        assert!(check(&scored, 0., Fp8, 4096).is_ok());
        for flag in ["--prefix-cache", "--q4-direct-nic", "--q4-save-readout",
            "--profile-steps", "--sample-check"]
        {
            let mut disallowed = verify.to_vec();
            disallowed.push(flag);
            assert!(check(&disallowed, 0., Bf16, 4096).is_err(), "{flag}");
        }

        for ctx in [4096, 8192, 262144, 1048576] {
            for extra in [&[][..], &["--spec", "--draft-model"], &["--image", "--vision-host"]] {
                let mut flags = vec![direct, "--dfusion-file", "--compare-k0"];
                flags.extend_from_slice(extra);
                assert!(check(&flags, 0., Bf16, ctx).is_ok());
            }
        }
        for ctx in [0, 4097, 1_052_672, u64::MAX] {
            assert!(check(&[direct, "--dfusion-file"], 0., Bf16, ctx).is_err());
            assert!(check(&[direct], 0., Bf16, ctx).is_err());
        }
        // no drafter: any context, images, kept prompts, forced tokens
        for ctx in [4096, 8192, 262144, 1048576] {
            for extra in [&[][..], &["--image", "--vision-host"], &["--vision-max-patches"], &["--prefix-cache"],
                &["--force-tokens-file"], &["--sample-check"], &["--q4-direct-g2r1", "--q4-direct-plan"]]
            {
                let mut flags = vec![direct];
                flags.extend_from_slice(extra);
                assert!(check(&flags, 0.7, Bf16, ctx).is_ok(), "{extra:?} {ctx}");
            }
        }
        // a diagnostic option keeps the one-row engine, and a refusal names it
        for name in ["--q4-direct-nic", save, resume, "--q4-save-readout", "--profile-steps"] {
            assert!(check(&[direct, name], 0., Bf16, 4096).is_ok(), "{name}");
            assert!(check(&[direct, name], 0., Bf16, 8192).unwrap_err().starts_with(name));
            assert!(check(&[direct, name, "--image"], 0., Bf16, 4096).unwrap_err().starts_with(name));
        }
        let steps = "--q4-step-prefill";
        assert!(check(&[steps, save, "--seed"], 0., Bf16, 4096).is_ok());
        assert!(check(&[steps, "--sampling", "--cache-dir"], 0.7, Bf16, 4096).is_ok());
        assert!(check(&[steps, save, "--sampling"], 0., Bf16, 4096).is_err());
        assert!(check(&[steps, save], 0.1, Bf16, 4096).is_err());
        assert!(check(&[steps], 0., Fp8, 4096).is_err());
        for incompatible in [direct, resume, "--prefill", "--spec", "--image", "--q4-save-readout"] {
            assert!(check(&[steps, incompatible], 0., Bf16, 4096).is_err());
        }
        assert!(check(&[direct, "--seed"], 0.65, Bf16, 4096).is_ok());
        assert!(check(&[save, "--seed"], 0., Bf16, 4096).is_ok());
        assert!(check(&[direct, save, "--seed"], 0., Bf16, 4096).is_ok());
        assert!(check(&[direct, save], 0.65, Bf16, 4096).is_err());
        assert!(check(&[direct, save, resume], 0., Bf16, 4096).is_err());
        assert!(check(&[direct, save, "--q4-save-readout"], 0., Bf16, 4096).is_err());
        assert!(check(&[direct, save, "--prefill"], 0., Bf16, 4096).is_err());
        for flag in ["--top-p", "--top-k", "--min-p", "--sampling"] {
            assert!(check(&[direct, flag], 0.65, Bf16, 4096).is_ok());
            assert!(check(&[save, flag], 0., Bf16, 4096).is_err());
            assert!(check(&[direct, save, flag], 0., Bf16, 4096).is_err());
        }
        assert!(check(&[direct], f32::NAN, Bf16, 4096).is_err());
        assert!(check(&[direct], -0.2, Bf16, 4096).is_err());
        assert!(check(
            &[save, "--prefill", "--ple-tier", "--cache-dir"],
            0.,
            Bf16,
            4096
        )
        .is_ok());
        assert!(check(&[direct, resume], 0., Bf16, 4096).is_ok());
        assert!(check(&[resume, "--prompt", "--cache-dir"], 0., Bf16, 4096).is_ok());
        assert!(check(&[resume, "--seed", "--sampling"], 0.65, Bf16, 4096).is_ok());
        assert!(check(&[resume, "--seed"], 0., Fp8, 4096).is_err());
        assert!(check(&[resume], 0., Bf16, 8192).is_err());
        assert!(check(&[direct, resume, "--q4-save-readout"], 0., Bf16, 4096).is_err());
        for selector in ["--q4-direct-g2r1", "--q4-direct-plan", "--q4-direct-nic"] {
            assert!(check(&[direct, selector], 0., Bf16, 4096).is_ok());
            assert!(check(&[selector], 0., Bf16, 4096).is_err());
            assert!(check(&[save, selector], 0., Bf16, 4096).is_err());
        }
        for incompatible in [
            [save, resume],
            [resume, "--prefill"],
            [resume, "--spec"],
            [resume, "--q4-direct-nic"],
            [direct, "--prefill"],
            [save, "--spec"],
        ] {
            assert!(check(&incompatible, 0., Bf16, 4096).is_err());
        }
        assert!(check(&[], 0., Bf16, 8192).is_err());
    }
    use gaudium::engine::qwen3::Qwen3GenParams;
    use gaudium::logprobs::{LogprobTap, TokenLogprob};

    fn entry(lp: f64) -> TokenLogprob {
        TokenLogprob { token: 1, logprob: lp, top: Vec::new() }
    }

    #[test]
    fn a_teacher_forced_run_always_scores_from_the_requests_own_tap() {
        // no tap asked for: the run gets one, and the engine's entries reach the NLL
        let mut p = Qwen3GenParams::default();
        assert!(tapped_params(&p, None, 3).2.is_none(), "an unforced run gets no NLL tap");
        p.force_tokens = Some(vec![1, 2]);
        let (q, _, nll) = tapped_params(&p, None, 3);
        assert_eq!(q.logprobs.as_ref().unwrap().top, 3);
        q.logprobs.as_ref().unwrap().push(entry(-0.5));
        assert_eq!(nll.unwrap().pop().map(|e| e.logprob), Some(-0.5));
        // a tap another feature asked for (a capture) is the one scored, not replaced
        let other = LogprobTap::new(1);
        p.logprobs = Some(other.clone());
        let (q, _, nll) = tapped_params(&p, None, 3);
        assert_eq!(q.logprobs.as_ref().unwrap().top, 1);
        other.push(entry(-2.0));
        assert_eq!(nll.unwrap().pop().map(|e| e.logprob), Some(-2.0));
        // a sampled or penalised row's readout is not the model's own distribution: no NLL
        let mut s = p.clone();
        s.temperature = 0.7;
        assert!(tapped_params(&s, None, 3).2.is_none(), "a sampled run is not scored");
        let mut r = p.clone();
        r.penalties.repetition = 1.1;
        assert!(tapped_params(&r, None, 3).2.is_none(), "a penalised run is not scored");
    }

    #[test]
    fn a_dumped_row_names_its_token_and_the_likeliest_ones() {
        let row = TokenLogprob { token: 7, logprob: -1.5, top: vec![(3, -0.25), (7, -1.5)] };
        assert_eq!(super::logprob_line(4, &row), "LOGPROBS @4: 7:-1.500000 | 3:-0.250000 7:-1.500000");
        assert_eq!(super::logprob_line(0, &entry(-0.5)), "LOGPROBS @0: 1:-0.500000 |");
    }

    #[test]
    fn teacher_nll_sums_the_forced_positions_only() {
        let tap = LogprobTap::new(0);
        for lp in [-0.5, -1.0, -2.0, -4.0] {
            tap.push(entry(lp));
        }
        let prefix = super::teacher_prefix(&[1, 1, 1], &[1, 1, 1, 2]).unwrap();
        assert_eq!(teacher_nll_from_logprobs(&tap, prefix), Ok((3.5, 3)));
        assert!(tap.pop().is_none());
        // A run shorter than its forced stream scores only what it emitted.
        let short = super::teacher_prefix(&[1, 2], &[1]).unwrap();
        tap.push(entry(f64::NEG_INFINITY));
        assert_eq!(teacher_nll_from_logprobs(&tap, short), Ok((f64::INFINITY, 1)));
        assert_eq!(teacher_nll_from_logprobs(&tap, &[]), Ok((0.0, 0)));
    }

    #[test]
    fn teacher_nll_rejects_free_running_tokens_and_missing_or_wrong_scores() {
        assert!(super::teacher_prefix(&[1, 2], &[1, 3]).unwrap_err().contains("position 1"));
        let tap = LogprobTap::new(0);
        tap.push(entry(-0.1));
        assert!(teacher_nll_from_logprobs(&tap, &[1, 2]).is_err());
        tap.push(entry(-0.1));
        tap.push(entry(-0.2));
        assert!(teacher_nll_from_logprobs(&tap, &[1, 2]).is_err());
    }

    #[test]
    fn a_forced_list_pairs_requests_and_names_earlier_replies_only() {
        use super::{check_forced, Forced};
        let list = [Forced::parse("-").unwrap(), Forced::parse("@0").unwrap(), Forced::Ids(vec![4])];
        assert_eq!(check_forced(&list, 3, 1), Ok(()));
        assert!(check_forced(&list, 2, 1).is_err() && check_forced(&list, 3, 2).is_err());
        assert!(check_forced(&[Forced::Reply(0)], 1, 1).is_err());
        assert!(check_forced(&[Forced::Free, Forced::Reply(2), Forced::Free], 3, 1).is_err());
        assert!(Forced::parse("@x").is_err() && Forced::parse("/nonexistent/ids").is_err());
        let replies = [vec![7, 8]];
        assert_eq!(list.iter().map(|f| f.ids(&replies)).collect::<Vec<_>>(), [None, Some(&[7, 8][..]), Some(&[4][..])]);
    }

    #[test]
    fn a_forced_stream_belongs_to_the_first_prompt() {
        let base = Qwen3GenParams { stop_on_eos: true, force_tokens: Some(vec![1, 2]), ..Default::default() };
        let (first, next) = (super::prompt_params(&base, 0), super::prompt_params(&base, 1));
        assert!(first.force_tokens.is_some() && !first.stop_on_eos);
        assert!(next.force_tokens.is_none() && next.stop_on_eos);
        let free = Qwen3GenParams { force_tokens: None, ..base };
        assert!(super::prompt_params(&free, 0).stop_on_eos);
    }

    #[test]
    fn force_tokens_file_refuses_negative_and_oversized_ids() {
        assert_eq!(parse_force_tokens("1, 2\n3\t4,,"), Ok(vec![1, 2, 3, 4]));
        assert_eq!(parse_force_tokens(""), Ok(vec![]));
        assert!(parse_force_tokens("1,-2,3").unwrap_err().contains("'-2'"));
        assert!(parse_force_tokens("2147483648").is_err());
        assert!(parse_force_tokens("1,x").unwrap_err().contains("'x'"));
    }

    #[test]
    fn direct_cli_engine_maps_every_standalone_flag() {
        use gaudium::engine::option_support::DirectEngine;
        assert_eq!(super::direct_cli_engine(false, false, false, false, false, false, false), None);
        assert_eq!(super::direct_cli_engine(true, false, false, false, false, false, false), Some(DirectEngine::Inkling2));
        assert_eq!(super::direct_cli_engine(false, true, false, false, false, false, false), Some(DirectEngine::Gemma4));
        assert_eq!(super::direct_cli_engine(false, true, true, false, false, false, false), Some(DirectEngine::Gemma4Check));
        assert_eq!(super::direct_cli_engine(false, false, false, true, false, false, false), Some(DirectEngine::MuseGlimmer));
        assert_eq!(super::direct_cli_engine(false, false, false, false, true, false, false), Some(DirectEngine::Qwen3));
        assert_eq!(super::direct_cli_engine(false, false, false, false, true, true, false), Some(DirectEngine::Qwen3Embed));
        assert_eq!(super::direct_cli_engine(false, false, false, false, false, false, true), Some(DirectEngine::Qwen4));
    }
}
