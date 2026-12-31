"""Validate a separately built G2CFirm SDK before compiling a native client."""

import json
from pathlib import Path
import shutil

import identity


CRATES = ("g2cf_proto", "g2cf_mme_desc", "g2cf_exec")
ADAPTER = "g2cf_exec_host.o"
MODULES = tuple(Path(f"{crate}.{ext}") for crate in CRATES for ext in identity.STD_EXTENSIONS)
INPUTS = MODULES + (Path(ADAPTER),)

REPOSITORY = "https://github.com/Josephur/G2CFirm-SDK"
# The commit of gaudium/Cargo.toml. SOURCE is the digest that the SDK's
# scripts/openrattle_sdk.py computes for it. Change all of them together.
COMMIT = "c9cda10be63c45be81ee25d4e5af9fc6026cd6af"
# Only the engine-independent host libraries and adapter enter the link. Bind
# their bytes separately from the manifest supplied by the build directory.
SOURCE = "0bfc808e11be28937949041bc8230a67ea8737f061b0a210afa1bffe083979b4"
# ARTIFACTS covers what OpenRattle compiles, which is the same on every host.
ARTIFACTS = "75fad347aa665237c8171346cba59d602c88504abef8b72995f7699290953a34"
# The adapter is C and comes from the host's own compiler: each object that one
# of ours makes of the pinned source, with the options of the SDK's script.
ADAPTERS = {
    "9c868fa103141f450e90b25999f8bf13f932dacf539b44ba22b79de62e100888": "Debian 14.2.0-19",
    "c361c071a77666f93e767a64fc7cf65d89bbc7189500697ff4f07293f5b604d8": "Ubuntu 13.3.0-6ubuntu2~24.04.2",
}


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
                "COMMIT, SOURCE, ARTIFACTS and ADAPTERS there")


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
    if identity.sha256_tree(target, list(MODULES)) != ARTIFACTS:
        raise identity.IdentityError("unrecognized G2CFirm SDK objects or build options")
    adapter = identity.sha256_file(target / ADAPTER)
    if adapter not in ADAPTERS:
        raise identity.IdentityError(
            f"unrecognized G2CFirm SDK host adapter {adapter}. If this host's C compiler is a new one, build "
            f"the adapter of the SDK commit {COMMIT} with it again and add that digest to ADAPTERS in "
            "tools/rattle/native_sdk.py")
    return target
