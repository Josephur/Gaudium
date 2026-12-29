"""Validate a separately built G2CFirm SDK before compiling a native client."""

import json
from pathlib import Path
import shutil

import identity


CRATES = ("g2cf_proto", "g2cf_mme_desc", "g2cf_exec")
ADAPTER = "g2cf_exec_host.o"
INPUTS = tuple(Path(f"{crate}.{ext}") for crate in CRATES for ext in identity.STD_EXTENSIONS)
INPUTS += (Path(ADAPTER),)

# Only the engine-independent host libraries and adapter enter the link. Bind
# their bytes separately from the manifest supplied by the build directory.
SOURCE = "75160872fa83ccfe2460cdc699529e459fab9d4a69e91d52301bebb83b17ca8f"
ARTIFACTS = "9fa1be5b86c3434e23454e653b9243ba51fda95a6113aca49503b427abf23f4b"


def stage(directory, tool, work):
    """Return a checked private copy so replacement cannot affect a running link."""
    try:
        record = json.loads((directory / "sdk.json").read_text())
    except (OSError, ValueError) as error:
        raise identity.IdentityError(f"cannot read G2CFirm sdk.json: {error}") from error
    required = {
        "source_sha256": SOURCE,
        "revision": tool["RATTLE_SOURCE_COMMIT"],
        "compiler_sha256": tool["RATTLE_COMPILER_SHA256"],
        "standard_library_sha256": tool["RATTLE_STDLIB_SHA256"],
        "link": "unproved",
    }
    if not isinstance(record, dict) or not isinstance(record.get("artifacts"), dict):
        raise identity.IdentityError("expected a G2CFirm SDK artifact manifest")
    for key, value in required.items():
        if record.get(key) != value:
            raise identity.IdentityError(f"wrong G2CFirm SDK {key}")
    target = work / "sdk"
    target.mkdir()
    for path in INPUTS:
        source = directory / path
        if source.is_symlink() or not source.is_file():
            raise identity.IdentityError(f"expected regular G2CFirm SDK input {path}")
        shutil.copyfile(source, target / path)
        if identity.sha256_file(target / path) != record["artifacts"].get(path.name):
            raise identity.IdentityError(f"G2CFirm SDK manifest mismatch for {path}")
    if identity.sha256_tree(target, list(INPUTS)) != ARTIFACTS:
        raise identity.IdentityError("unrecognized G2CFirm SDK objects or build options")
    return target
