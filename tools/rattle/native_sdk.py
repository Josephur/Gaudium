"""Validate a separately built G2CFirm SDK before compiling a native client."""

import json
from pathlib import Path
import shutil

import identity


CRATES = ("g2cf_proto", "g2cf_mme_desc", "g2cf_exec")
ADAPTER = "g2cf_exec_host.o"
INPUTS = tuple(Path(f"{crate}.{ext}") for crate in CRATES for ext in identity.STD_EXTENSIONS)
INPUTS += (Path(ADAPTER),)

REPOSITORY = "https://github.com/Josephur/G2CFirm-SDK"
# The commit of gaudium/Cargo.toml. SOURCE is the digest that the SDK's
# scripts/openrattle_sdk.py computes for it. Change all three together.
COMMIT = "d12a6f04f8ef96d1d6a089a3a9692354bc4be8de"
# Only the engine-independent host libraries and adapter enter the link. Bind
# their bytes separately from the manifest supplied by the build directory.
SOURCE = "c5635951f130fe45a9817b4700ef3c0896623345846dc59b0267b64dfd42569b"
ARTIFACTS = "0df788bbd52b492676ad804bf536b7713bf2d140b858e7587b80e442972e0a5e"


def check_commit(manifest):
    """Cargo and the native build must take the SDK of the same commit."""
    dependencies = manifest.get("workspace", {}).get("dependencies", {})
    for crate in CRATES:
        name = crate.replace("_", "-")
        about = dependencies.get(name)
        if not isinstance(about, dict) or about.get("git") != REPOSITORY or about.get("rev") != COMMIT:
            raise identity.IdentityError(
                f"gaudium/Cargo.toml does not take {name} from the G2CFirm SDK commit {COMMIT} that "
                "tools/rattle/native_sdk.py pins. Build that SDK with OpenRattle and update "
                "COMMIT, SOURCE and ARTIFACTS there")


def stage(directory, tool, work):
    """Return a checked private copy so replacement cannot affect a running link."""
    manifest = directory / "sdk.json"
    if manifest.is_symlink() or not manifest.is_file():
        raise identity.IdentityError("expected a regular G2CFirm sdk.json")
    try:
        record = json.loads(manifest.read_text())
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
