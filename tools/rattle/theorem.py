"""Read the pinned OpenRattle compiler's library theorem evidence.

The compiler checks the proof. This inspection binds the successful Bazel
action to its crate and reports the extent of that evidence. The sealed link
theorem exists even for a library with no per-function link claims.
"""

import json
import re
from pathlib import Path


def parse_theorem(path: Path, expected_crate: str) -> dict:
    data = path.read_bytes()
    prefix = f"Rattle-{expected_crate}-crate-link"
    # Large libraries split link claims into numbered submodules.
    own = re.compile(re.escape(prefix) + r"-claims(?:-'\.piece'[0-9]+(?:_[0-9]+)*)?\..+")
    checked = set()
    for report in re.finditer(rb'\{"checked":\[.*?\]\s*,[^\n]*\n', data):
        checked.update(json.loads(report[0])["checked"])

    # There are binary regions between the JSON records. Bound decoding to
    # the individual record, including any nested objects in its telescope.
    decoder = json.JSONDecoder()
    claims, others, axioms = set(), set(), set()
    items = 0
    sealed = False
    for match in re.finditer(rb'\{"axiom":', data):
        start = match.start()
        width = 1024
        while True:
            chunk = data[start : start + width]
            try:
                item, _ = decoder.raw_decode(chunk.decode(errors="replace"))
                break
            except json.JSONDecodeError:
                if len(chunk) < width or width >= 1 << 23:
                    raise ValueError(f"unreadable theorem declaration at {start}") from None
                width *= 2
        items += 1
        if item["axiom"] is not False:
            axioms.add(str(item["kernel"]))
            continue
        if item["kind"] != "def":
            continue
        kernel = item["kernel"]
        if kernel == {"sealed": prefix + ".theorem"} and item["name"] == "theorem":
            sealed = True
        symbol = kernel.get("def", "")
        if own.fullmatch(symbol):
            claims.add(symbol)
        elif "-crate-link-claims" in symbol:
            others.add(symbol)

    listed = sorted({
        record.decode(errors="replace")
        for record in re.findall(rb"^--@ axioms (.*)$", data, re.M)
        if record != b"[]"
    })
    holes = [row for row in re.findall(rb"^--@ holes (.*)$", data, re.M) if row != b"[]"]
    return {
        "expected_crate": expected_crate,
        "total_items": items,
        "sealed_link_theorem": sealed and {prefix, prefix + "-claims"} <= checked,
        "proved_claims": len(claims),
        "other_crate_claims": len(others),
        "other_crate_claim_samples": sorted(others)[:5],
        "item_axioms": sorted(axioms),
        "listed_axioms": listed,
        "axioms_count": len(axioms) + len(listed),
        "hole_lists": len(holes),
    }
