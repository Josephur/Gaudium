"""Kernel sequences that the engine pins with one digest over all their texts, and who is in them (#1513)."""
import hashlib
import struct


def _qwen4_token_graph():
    """The TPC launches of the single-row Qwen4 token graph in order, each with its number of cores."""
    mix = "direct_silu:2 hc_mix:8 "
    experts = ("hc_comb_norm:4 " + mix + "moe_routesg:1 moe_act:1 direct_wave_plan:1 moe_mgather:1 "
               "moe_wave_swiglu:8 moe_mcomb:1 hc_comb_norm:4 ")
    recurrent = mix + "gdn_one_k16r2s:16 " + experts
    attention = (mix + "attn_prep_g2q8:18 qsa_prep:1 qsa_score:1 qsa_selectb:1 qsa_gather:24 qsa_sp_softmax:16 "
                 "qsa_sp_out:16 attn_post_f32_g2q8:16 " + experts)
    lookup = "hc_norm:4 ple_gate:4 hc_norm:4 ple_conv:16 hc_norm:4 "
    layers = [attention if (layer + 1) % 4 == 0 else recurrent for layer in range(40)]
    layers[1] = lookup + layers[1]
    launches = "direct_embed:16 hc_norm:4 " + "".join(layers) + mix + "ga_argmax:1"
    return [(name + "_gaudi2.o", int(cores)) for name, cores in (x.split(":") for x in launches.split())]


# Only a proposal of who is in a digest. `members` believes it when it reproduces the value the engine holds.
RECORDED = {("gaudium/src/engine/qwen4/direct/resident/token.rs", "VISITS"): _qwen4_token_graph()}


def unrecognized(digests):
    """Recorded digests that the scan did not find in the one form it knows, with the kernels on record.

    This starts from the record and not from what the scan saw. A value written in another way, such as bytes, or a file
    that moved leaves no trace in the scan.
    """
    seen = {(d["file"], d["const"]) for d in digests}
    return [{"file": file, "const": const, "objects": sorted({obj for obj, _ in launches})}
            for (file, const), launches in RECORDED.items() if (file, const) not in seen]


def members(file, const, digest, obj_to_pins):
    """Kernels in the sequence that this digest stands for, or None when the recorded order with these pins does not give it.

    That says nothing about the graph in the engine now. It may have changed while the digest was left as it is.
    """
    launches = RECORDED.get((file, const))
    if not launches or any(len(obj_to_pins.get(obj, ())) != 1 for obj, _ in launches):
        return None
    texts = b"".join(bytes.fromhex(obj_to_pins[obj][0]) + struct.pack("<I", cores) for obj, cores in launches)
    return sorted({obj for obj, _ in launches}) if hashlib.sha384(texts).hexdigest() == digest else None


def reviews(scan, moved, inside):
    """Sequence digests that somebody has to recheck by hand when the text of these kernels changes.

    `inside` comes from `promote.sequence_members`. A digest that it does not hold may cover every moved kernel, and so
    may one that is on record but was not recognized.
    """
    found = []
    for digest in [*scan["sequence_digests"], *scan["unrecognized_sequences"]]:
        proven = inside.get((digest["file"], digest["const"])) if "pin" in digest else None
        targets = sorted(t for t in set(moved) if proven is None or t in proven)
        if targets:
            found.append({"file": digest["file"], "const": digest["const"], "digest": digest.get("pin"),
                          "targets": targets, "members_proven": proven is not None})
    return found


def review_text(review):
    """What to do about one entry of `reviews`, in words."""
    targets = ", ".join(review["targets"])
    who = (f"It covers {targets}" if review["members_proven"] else
           f"Rapid cannot prove which kernels the sequence has here, so it may cover {targets}")
    return (f"{review['const']} in {review['file']} is one digest over the texts of a whole kernel sequence. {who}. "
            f"The engine refuses the sequence while the value is out of date. Recheck the placements as the comment at "
            f"{review['const']} asks, then update the value by hand. Rapid never writes it")
