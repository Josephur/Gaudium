"""Read and validate OpenRattle compiler library theorem and typing evidence.

Validates the full OpenRattle `write_with_tail` proof envelope (compiler stamp,
8-byte tail-length footer, and 16-byte head-to-tail checksum binding) so
truncated or corrupted artifacts fail closed, and binds a library's `.theorem`
to its corresponding `.typing` output via matching compiler stamp, identical
carried interface tail, checked `Rattle-<crate>-crate-typing` module, and
matching link-claim counts.
"""

from __future__ import annotations

import hashlib
import json
import re
import struct
from pathlib import Path
from typing import Any

HEADER_RE = re.compile(rb"^rattle ([0-9a-f]{16}) proof\n")
CHECKSUM_BYTES = 16
TAIL_LENGTH_BYTES = 8
# Head ends with: b"\x10" (16-byte length tag) + tail[:16] + 8-byte head encoding checksum.
HEAD_TRAILER_LEN = 1 + CHECKSUM_BYTES + 8


def validate_proof_envelope(data: bytes, path_label: str = "proof artifact") -> dict[str, Any]:
    """Validate OpenRattle's proof file header, tail length footer, and head/tail checksum."""
    m = HEADER_RE.match(data)
    if not m:
        raise ValueError(f"{path_label}: missing or invalid OpenRattle proof header")
    stamp = m.group(1).decode("ascii")
    if len(data) < len(m.group(0)) + HEAD_TRAILER_LEN + CHECKSUM_BYTES + TAIL_LENGTH_BYTES:
        raise ValueError(f"{path_label}: proof artifact is too short ({len(data)} bytes)")

    tail_len = struct.unpack("<Q", data[-TAIL_LENGTH_BYTES:])[0]
    if tail_len < CHECKSUM_BYTES:
        raise ValueError(f"{path_label}: invalid tail length {tail_len} (truncated or corrupt)")
    head_len = len(data) - TAIL_LENGTH_BYTES - tail_len
    if head_len <= len(m.group(0)) + HEAD_TRAILER_LEN:
        raise ValueError(
            f"{path_label}: tail length {tail_len} exceeds file bounds ({len(data)} bytes; "
            "truncated or corrupt)"
        )

    head = data[:head_len]
    tail = data[head_len:-TAIL_LENGTH_BYTES]

    expected_tag_and_checksum = bytes([CHECKSUM_BYTES]) + tail[:CHECKSUM_BYTES]
    actual_tag_and_checksum = head[-HEAD_TRAILER_LEN:-8]
    if actual_tag_and_checksum != expected_tag_and_checksum:
        raise ValueError(
            f"{path_label}: head-to-tail checksum mismatch (truncated or modified proof artifact)"
        )

    return {
        "stamp": stamp,
        "head": head,
        "tail": tail,
        "head_len": head_len,
        "tail_len": tail_len,
        "tail_sha256": hashlib.sha256(tail).hexdigest(),
    }


def parse_theorem(path: Path, expected_crate: str) -> dict[str, Any]:
    """Validate proof envelope completeness and inspect theorem claims, axioms, and holes."""
    data = path.read_bytes()
    env = validate_proof_envelope(data, path.name)
    head = env["head"]

    prefix = f"Rattle-{expected_crate}-crate-link"
    # Large libraries split link claims into numbered submodules.
    own = re.compile(re.escape(prefix) + r"-claims(?:-'\.piece'[0-9]+(?:_[0-9]+)*)?\..+")
    checked: set[str] = set()
    for report in re.finditer(rb'\{"checked":\[.*?\]\s*,[^\n]*\n', head):
        checked.update(json.loads(report[0])["checked"])

    # Scan the validated head + tail for declaration JSON records and module axiom/hole headers.
    # Bound decoding to each individual JSON object, including nested telescopes.
    decoder = json.JSONDecoder()
    claims: set[str] = set()
    others: set[str] = set()
    axioms: set[str] = set()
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
    typing_module = f"Rattle-{expected_crate}-crate-typing"
    return {
        "expected_crate": expected_crate,
        "header_stamp": env["stamp"],
        "envelope_complete": True,
        "head_bytes": env["head_len"],
        "tail_bytes": env["tail_len"],
        "interface_tail_sha256": env["tail_sha256"],
        "total_items": items,
        "sealed_link_theorem": sealed and {prefix, prefix + "-claims"} <= checked,
        "typing_module_checked": typing_module in checked,
        "proved_claims": len(claims),
        "other_crate_claims": len(others),
        "other_crate_claim_samples": sorted(others)[:5],
        "item_axioms": sorted(axioms),
        "listed_axioms": listed,
        "axioms_count": len(axioms) + len(listed),
        "hole_lists": len(holes),
    }


def parse_checked_library_proof(
    theorem_path: Path,
    typing_path: Path,
    expected_crate: str,
) -> dict[str, Any]:
    """Validate both `.theorem` and `.typing` artifacts and bind them together."""
    thm = parse_theorem(theorem_path, expected_crate)
    typ = parse_theorem(typing_path, expected_crate)

    if thm["header_stamp"] != typ["header_stamp"]:
        raise ValueError(
            f"compiler header stamp mismatch between {theorem_path.name} ({thm['header_stamp']}) "
            f"and {typing_path.name} ({typ['header_stamp']})"
        )
    if thm["interface_tail_sha256"] != typ["interface_tail_sha256"]:
        raise ValueError(
            f"interface tail mismatch between {theorem_path.name} and {typing_path.name}; "
            "typing artifact does not correspond to theorem artifact"
        )
    if not typ["typing_module_checked"]:
        raise ValueError(
            f"{typing_path.name} does not record checked typing module "
            f"Rattle-{expected_crate}-crate-typing"
        )
    if not typ["sealed_link_theorem"] or typ["hole_lists"]:
        raise ValueError(f"{typing_path.name} has missing or incomplete checked link theorem")
    if typ["proved_claims"] != thm["proved_claims"]:
        raise ValueError(
            f"proved claim count mismatch between {theorem_path.name} ({thm['proved_claims']}) "
            f"and {typing_path.name} ({typ['proved_claims']})"
        )
    if typ["axioms_count"] != thm["axioms_count"]:
        raise ValueError(
            f"axiom count mismatch between {theorem_path.name} ({thm['axioms_count']}) "
            f"and {typing_path.name} ({typ['axioms_count']})"
        )

    return {
        **thm,
        "typing_module_checked": True,
        "typing_bound_to_theorem": True,
        "typing_head_bytes": typ["head_bytes"],
        "typing_tail_bytes": typ["tail_bytes"],
    }
