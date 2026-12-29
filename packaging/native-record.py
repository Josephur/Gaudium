#!/usr/bin/env python3
"""Checks a native OpenRattle executable against its build record and packs that record.

  packaging/native-record.py <gaudium binary> <stage directory>

Called by packaging/package-release.sh --builder native. The record is the JSON file that
`tools/rattle/native gaudium` writes beside the executable. It must describe this executable, and a
build of this commit, these sources and the features of the ordinary release. Writes
BUILD-RECORD.json and the licence texts of the pinned OpenRattle checkout (RATTLE_HOME) into the
stage and prints the lines of BUILD-INFO.txt that describe the build.
"""

import importlib.machinery
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools/rattle"))
import identity  # noqa: E402
import native_features  # noqa: E402
import native_sdk  # noqa: E402

LICENCE = re.compile(r"(LICEN[CS]E|COPYING|COPYRIGHT|NOTICE|UNLICENSE|CREDITS)([-_.][A-Za-z0-9_.-]*)?", re.I)
SOURCE = re.compile(r"\.(rt|rs|py|bazel|antt)$")  # such as the proofs named Copying.antt


def load_driver():
    loader = importlib.machinery.SourceFileLoader("native", str(ROOT / "tools/rattle/native"))
    driver = importlib.util.module_from_spec(importlib.util.spec_from_loader(loader.name, loader))
    loader.exec_module(driver)
    return driver


def git(folder, *args):
    return subprocess.run(["git", "-C", str(folder), *args], check=True, capture_output=True).stdout


def check(record, binary, commit):
    """Refuse a record of another executable, source state, feature set or toolchain."""
    driver, pin = load_driver(), identity.load_pin()
    sources, _ = driver.source_snapshot(driver.PROGRAMS["gaudium"])
    toolchain = record.get("toolchain", {})
    source, compiler = toolchain.get("source", {}), toolchain.get("compiler", {})
    built = record.get("build_commit") or ""
    for what, right in (
        ("program", record.get("program") == "gaudium"),
        ("link", record.get("link") == identity.NATIVE_LINK),
        ("executable", record.get("binary_sha256") == identity.sha256_file(binary)),
        ("commit (GAUDIUM_BUILD_COMMIT)", len(built) >= 12 and commit.startswith(built)),
        ("sources", record.get("source_sha256") == identity.sha256_records(sources.items())),
        ("driver", record.get("recipe_sha256") == identity.sha256_records(driver.driver_snapshot().items())),
        ("features", record.get("features") == native_features.resolve(driver.ENGINE)),
        ("SDK", any(record.get("sdk") == {"commit": native_sdk.COMMIT, "source_sha256": native_sdk.SOURCE,
                                          "artifacts_sha256": native_sdk.ARTIFACTS, "adapter_sha256": adapter}
                    for adapter in native_sdk.ADAPTERS)),
        ("processor", record.get("processor") == pin["default_processor"]),
        ("OpenRattle commit", source.get("commit") == pin["source_commit"] and not source.get("git_dirty")),
        ("compiler", compiler.get("sha256") == pin["compiler_sha256"]),
        ("standard library", toolchain.get("stdlib", {}).get("stdlib_sha256") == pin["stdlib_sha256"]),
    ):
        if not right:
            raise identity.IdentityError(
                f"the build record does not fit this checkout and executable: {what}. "
                "Build again with tools/rattle/native gaudium and GAUDIUM_BUILD_COMMIT")


def pack_licences(home, commit, target):
    """The licence texts of the library that is linked in, from the pinned commit itself."""
    tree = f"{commit}:{git(home, 'rev-parse', '--show-prefix').decode().strip()}"
    names = git(home, "ls-tree", "-r", "-z", "--name-only", "--full-tree", tree).decode().split("\0")
    wanted = [name for name in names if "/" not in name or name.startswith(("library/", "third_party/"))]
    wanted = [name for name in wanted
              if LICENCE.fullmatch(name.rsplit("/", 1)[-1]) and not SOURCE.search(name)]
    if not {"LICENSE", "NOTICE"} <= set(wanted):
        raise identity.IdentityError("the pinned OpenRattle commit has no LICENSE and NOTICE")
    # In a subfolder `git archive` looks for the names below that folder, although `tree` starts there.
    top = git(home, "rev-parse", "--show-toplevel").decode().removesuffix("\n")
    with tarfile.open(fileobj=io.BytesIO(git(top, "archive", "--format=tar", tree, *wanted))) as archive:
        for name in wanted:
            path = target / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(archive.extractfile(name).read())
            path.chmod(0o644)
    # The notice of the whole repository names the copyright holders and says that this is a modified version.
    notice = target / "NOTICE.repository"
    notice.write_bytes(git(home, "show", f"{commit}:NOTICE"))
    notice.chmod(0o644)


def main():
    binary, stage = map(Path, sys.argv[1:])
    raw = binary.with_name(binary.name + ".json").read_bytes()
    record = json.loads(raw)
    if not os.environ.get("RATTLE_HOME"):
        raise identity.IdentityError("RATTLE_HOME is not set: the licence texts come from that checkout")
    check(record, binary, git(ROOT, "rev-parse", "HEAD").decode().strip())
    pack_licences(Path(os.environ["RATTLE_HOME"]), record["toolchain"]["source"]["commit"],
                  stage / "third_party/openrattle")
    (stage / "BUILD-RECORD.json").write_bytes(raw)
    (stage / "BUILD-RECORD.json").chmod(0o644)
    lines = [
        ("OpenRattle", record["toolchain"]["source"]["commit"]),
        ("  compiler", f"sha256 {record['toolchain']['compiler']['sha256']}"),
        ("  library", f"sha256 {record['toolchain']['stdlib']['stdlib_sha256']}"),
        ("G2CFirm SDK", record["sdk"]["commit"]),
        ("C compiler", record["c_toolchain"]["compiler"]["version"]),
        ("linker", record["c_toolchain"]["linker"]["version"]),
        ("engine features", " ".join(record["features"]["gaudium"])),
        ("link", "UNPROVED: no proof covers the linked executable, its assembly, the device or firmware"),
        ("build record", "BUILD-RECORD.json has every digest of this build"),
    ]
    for name, value in lines:
        print(f"{name:<17} {value}")


if __name__ == "__main__":
    try:
        main()
    except (identity.IdentityError, OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(f"native-record: {error}")
