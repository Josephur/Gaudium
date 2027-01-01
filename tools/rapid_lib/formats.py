"""Per-part weight and cache format options for Rapid sessions (#1379)."""
import re

PRECISIONS = ("auto", "bf16", "hybrid-moe-fp8", "fp8", "fp8-all", "lbf16")
EXPERTS = ("file", "fp8", "fp8-v2")
DENSE = ("bf16", "fp8")
LBF16_HEAD = ("0", "1")
LBF16_TRUNK = ("0", "1", "speed")
BF16_JOIN = ("auto", "0", "1")
V2_HBM = ("off", "compact", "speed", "decode-speed")
STAGES = ("blocks", "reads", "decode", "decode-k0", "fullfp8")

FORMAT_ATTRS = (
    "precision", "experts", "dense", "mixers", "attention", "latent", "mixers_bf16", "full_fp8",
    "target_head", "index", "lbf16_head", "lbf16_trunk", "bf16_join",
    "v2_hbm", "stages",
    "draft_head", "drafter_layers", "drafter_experts", "lbf16_drafter",
)
DRAFTER_ATTRS = (
    ("draft_head", "--draft-head"),
    ("drafter_layers", "--drafter-layers"),
    ("drafter_experts", "--drafter-experts"),
    ("lbf16_drafter", "--lbf16-drafter"),
)
WEIGHT_ATTRS = (
    "precision", "experts", "dense", "mixers", "attention", "latent", "mixers_bf16", "full_fp8",
    "target_head", "lbf16_head", "v2_hbm",
)


def add_args(parser, *, live=False):
    """Attach per-part weight and cache format flags matching the engine's surface."""
    p_help = (
        "weight precision preset (live default: bf16, so experts load in checkpoint file/BF16 format; "
        "use hybrid-moe-fp8, fp8 or fp8-all for FP8 V2 experts)"
        if live else
        "weight precision preset (auto uses the checkpoint defaults)"
    )
    parser.add_argument("--precision", type=str.lower, choices=PRECISIONS, help=p_help)
    parser.add_argument(
        "--experts", type=str.lower, choices=EXPERTS,
        help="routed MoE expert format: file (checkpoint format) or fp8 (V2 FP8-143)",
    )
    parser.add_argument("--dense", type=str.lower, choices=DENSE, help="dense FFN and MoE shared-expert format")
    parser.add_argument("--recurrent", "--mixers", dest="mixers", type=str.lower, choices=DENSE, help="recurrent mixer wide-projection format")
    parser.add_argument("--attention", type=str.lower, choices=DENSE, help="attention projection format")
    parser.add_argument("--latent", type=str.lower, choices=DENSE, help="expert latent projection format")
    parser.add_argument("--mixers-bf16", metavar="BLOCKS", help="comma-separated block indices kept in BF16 when mixers are FP8")
    parser.add_argument("--full-fp8", dest="full_fp8", action="store_true", default=None,
                        help="run all target trunk blocks (experts, dense, recurrent, attention, latent) in FP8 unless overridden")
    parser.add_argument("--no-full-fp8", dest="full_fp8", action="store_false",
                        help="explicitly disable full-FP8 mode")
    parser.add_argument("--lm-head", "--target-head", dest="target_head", type=str.lower, choices=DENSE, help="target LM head (output.weight) format")
    parser.add_argument("--index", type=str.lower, choices=DENSE, help="DSA sparse indexer cache format (default: engine default fp8)")
    parser.add_argument("--lbf16-head", choices=LBF16_HEAD, help="lossless compressed BF16 target LM head (0 or 1)")
    parser.add_argument("--lbf16-trunk", type=str.lower, choices=LBF16_TRUNK,
                        help="lossless compressed BF16 trunk (refused in Rapid when 1/speed; measure directly under AGENTS.md §5)")
    parser.add_argument("--bf16-join", type=str.lower, choices=BF16_JOIN,
                        help="joined BF16 decode stage for file experts (auto, 0, or 1)")
    parser.add_argument("--v2-hbm", type=str.lower, choices=V2_HBM, help="V2 FP8 HBM packing mode")
    parser.add_argument("--stages", type=str.lower, choices=STAGES, help="multi-card stage balance rule")
    # Accept drafter part flags so Rapid gives an explicit K=0 refusal before acquiring a card.
    parser.add_argument("--draft-head", help="drafter head format (refused in Rapid: K=0 runs without a drafter)")
    parser.add_argument("--drafter-layers", help="drafter trunk format (refused in Rapid: K=0 runs without a drafter)")
    parser.add_argument("--drafter-experts", help="drafter expert format (refused in Rapid: K=0 runs without a drafter)")
    parser.add_argument("--lbf16-drafter", help="lossless BF16 drafter (refused in Rapid: K=0 runs without a drafter)")


def _nonempty(val):
    return val is not None and (not isinstance(val, str) or val.strip() != "")


def extract(args, model, *, direct_models=(), live=False):
    """Validate format options off-card and return a normalized dict (or None when batch defaults stay unset)."""
    for attr, flag in DRAFTER_ATTRS:
        if _nonempty(getattr(args, attr, None)):
            raise ValueError(
                f"Rapid runs without a drafter (K=0); {flag} is only for served loads with MTP under AGENTS.md §5"
            )
    precision = getattr(args, "precision", None)
    experts = getattr(args, "experts", None)
    dense = getattr(args, "dense", None)
    mixers = getattr(args, "mixers", None)
    attention = getattr(args, "attention", None)
    latent = getattr(args, "latent", None)
    mixers_bf16 = getattr(args, "mixers_bf16", None)
    full_fp8 = getattr(args, "full_fp8", None)
    target_head = getattr(args, "target_head", None)
    index = getattr(args, "index", None)
    lbf16_head = getattr(args, "lbf16_head", None)
    lbf16_trunk = getattr(args, "lbf16_trunk", None)
    bf16_join = getattr(args, "bf16_join", None)
    v2_hbm = getattr(args, "v2_hbm", None)
    stages = getattr(args, "stages", None)

    if precision == "lbf16":
        raise ValueError(
            "--precision lbf16 is not supported in Rapid: use --lbf16-head 1 for lossless target head, "
            "or measure lbf16-trunk directly under AGENTS.md §5"
        )
    if lbf16_trunk in ("1", "speed"):
        raise ValueError(
            "--lbf16-trunk is not supported in Rapid (packed trunk programs do not carry Rapid hooks); "
            "measure directly under AGENTS.md §5"
        )

    if model in direct_models:
        bad = []
        if precision not in (None, "bf16", "auto"):
            bad.append(f"--precision {precision}")
        for attr, flag in (
            ("experts", "--experts"), ("dense", "--dense"), ("mixers", "--recurrent"),
            ("attention", "--attention"), ("latent", "--latent"),
            ("mixers_bf16", "--mixers-bf16"), ("full_fp8", "--full-fp8"),
            ("target_head", "--target-head"), ("index", "--index"),
            ("lbf16_head", "--lbf16-head"), ("lbf16_trunk", "--lbf16-trunk"),
            ("bf16_join", "--bf16-join"), ("v2_hbm", "--v2-hbm"), ("stages", "--stages"),
        ):
            if _nonempty(getattr(args, attr, None)):
                bad.append(flag)
        if bad:
            raise ValueError(
                f"{model} Rapid supports single-card BF16 weights and BF16 KV only; unsupported option(s): {', '.join(bad)}"
            )
        return None

    if mixers_bf16 is not None:
        parts = [p.strip() for p in mixers_bf16.split(",") if p.strip()]
        if not parts or not all(re.fullmatch(r"[0-9]{1,3}", p) for p in parts):
            raise ValueError("--mixers-bf16 expects comma-separated block numbers, e.g. 0,1,2")
        mixers_bf16 = ",".join(parts)

    has_any_weight = any(_nonempty(getattr(args, a, None)) for a in WEIGHT_ATTRS)
    has_any = has_any_weight or any(
        _nonempty(getattr(args, a, None)) for a in ("index", "lbf16_trunk", "bf16_join", "stages")
    )

    if not live and not has_any:
        return None

    # Live sessions never silently switch to FP8 experts (#1379): without any weight flag, request pure BF16.
    if live and not has_any_weight:
        precision = "bf16"

    spec = {}
    if precision is not None:
        spec["precision"] = precision
    if experts is not None:
        spec["experts"] = "file" if experts == "file" else "fp8-v2"
    if dense is not None:
        spec["dense"] = dense
    if mixers is not None:
        spec["recurrent"] = mixers
    if attention is not None:
        spec["attention"] = attention
    if latent is not None:
        spec["latent"] = latent
    if mixers_bf16 is not None:
        spec["mixers-bf16"] = mixers_bf16
    if full_fp8 is not None:
        spec["full-fp8"] = "1" if full_fp8 else "0"
    if target_head is not None:
        spec["target-head"] = target_head
    if index is not None:
        spec["index"] = index
    if lbf16_head is not None:
        spec["lbf16-head"] = lbf16_head
    if lbf16_trunk == "0":
        spec["lbf16-trunk"] = "0"
    if bf16_join is not None and bf16_join != "auto":
        spec["bf16-join"] = bf16_join
    if v2_hbm is not None and v2_hbm != "off":
        spec["v2-hbm"] = v2_hbm
    if stages is not None:
        spec["stages"] = stages

    _validate_consistency(spec)
    return spec


def _validate_consistency(spec):
    """Catch obvious contradictory combinations before touching the remote host."""
    p = spec.get("precision")
    exp = spec.get("experts")
    full = spec.get("full-fp8") == "1"
    v2_hbm = spec.get("v2-hbm")
    stages = spec.get("stages")
    join = spec.get("bf16-join")

    if v2_hbm and exp == "file":
        raise ValueError(f"--v2-hbm {v2_hbm} requires V2 FP8 experts (--experts fp8-v2)")
    if v2_hbm and stages and stages != "blocks":
        raise ValueError(f"--v2-hbm {v2_hbm} and --stages {stages} both select the stage cut; set only one")
    if spec.get("mixers-bf16") and not (full or spec.get("recurrent") == "fp8" or p in ("fp8", "fp8-all")):
        raise ValueError("--mixers-bf16 requires --mixers fp8, --full-fp8, or --precision fp8")

    uses_v2 = (
        exp == "fp8-v2"
        or (exp != "file" and (full or bool(v2_hbm) or p in ("hybrid-moe-fp8", "fp8", "fp8-all")))
    )
    if join == "1" and uses_v2:
        raise ValueError("--bf16-join 1 requires file/BF16 experts (--experts file or --precision bf16)")
    if spec.get("lbf16-head") == "1" and (
        uses_v2 or full or spec.get("dense") == "fp8" or spec.get("recurrent") == "fp8" or spec.get("target-head") == "fp8"
        or spec.get("attention") == "fp8" or spec.get("latent") == "fp8"
    ):
        raise ValueError("--lbf16-head 1 requires pure BF16 execution (no FP8 parts)")


def allows_chain(spec):
    """False when requested formats explicitly exclude V2 FP8 experts (chaining requires V2 FP8)."""
    if not spec:
        return True
    expert = spec.get("experts")
    if expert is not None:
        return expert == "fp8-v2"
    return bool(spec.get("full-fp8") == "1" or spec.get("v2-hbm")
                or spec.get("precision") in ("hybrid-moe-fp8", "fp8", "fp8-all"))


def render(spec):
    """Serialize a normalized format dict to the pinned `bundle/formats` text format."""
    if not spec:
        return ""
    return "".join(f"{k}={spec[k]}\n" for k in sorted(spec))


def describe(spec, kv, model, *, direct_models=()):
    """Concise pre-preflight summary of requested formats."""
    if model in direct_models:
        return f"BF16 weights, {kv.upper()} KV"
    if not spec:
        return f"weight formats as the engine resolves them (run --prepare-only prints them), {kv.upper()} KV"
    parts = [f"{k}={spec[k]}" for k in sorted(spec)]
    return f"requested formats ({', '.join(parts)}), {kv.upper()} KV"
