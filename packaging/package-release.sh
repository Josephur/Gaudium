#!/usr/bin/env bash
# Builds the release archive of Gaudium from an already built tree.
#
#   packaging/package-release.sh --sdk-version <apt version of the Intel Gaudi SDK packages>
#                                [--builder cargo|native]   default: that of packaging/engine.py, which decides it
#                                [--bin <gaudium binary>]   default: where packaging/engine.py build puts it
#                                [--out <dir>]              default: dist, for the other builder dist/<builder>
#
# `--builder` says what made the binary. `native`, the release, is `tools/rattle/native gaudium` (OpenRattle, an
# unproved link): the archive also carries the build record, which is checked against the binary and this checkout, and
# the licence texts of OpenRattle. It needs RATTLE_HOME and Python 3.11. `cargo` is the same version built with Cargo,
# the way back: the layout is the same, and `-cargo` follows in the names of its files.
#
# Writes into the output directory:
#   gaudium-<version>-linux-x86_64[-cargo].tar.gz           the archive
#   gaudium-<version>-linux-x86_64[-cargo].tar.gz.sha256    its SHA-256 (`sha256sum -c`)
#   RELEASE_NOTES.md                                        the text of the GitHub release, the same for both builds
#
# The archive holds the engine binary, the Web UI, the documents, and the SOURCES of the
# kernels (`kernels/`). It holds no compiled kernel and no glue library: those are the output
# of the Intel Gaudi SDK's compiler, which puts code of its own into them, so every user
# builds them with their own SDK installation (INSTALL.md says how). `--sdk-version` only names
# the SDK release this build was tested with.
#
# BUILD-INFO.txt names the commit of this checkout, so the archive must be that commit: changes that are not
# committed are refused, in what is packed and in what the binary is built from, and so is a binary that names
# another commit or none (build it with GAUDIUM_BUILD_COMMIT).
#
# Only files tracked by git go in, and the staged tree is checked before it is packed: the
# engine is its one binary, and no object file, library, compiled recipe or SDK file is in it.
set -euo pipefail
umask 022

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
sdk_version=""
default_builder=$(python3 -B "$root/packaging/engine.py" builder)
builder=$default_builder
bin=""
out=""

die() { echo "package-release: $*" >&2; exit 1; }

while (($#)); do
  case "$1" in
    --sdk-version) sdk_version=${2:?--sdk-version needs a value}; shift 2 ;;
    --builder) builder=${2:?--builder needs a value}; shift 2 ;;
    --bin) bin=${2:?--bin needs a value}; shift 2 ;;
    --out) out=${2:?--out needs a value}; shift 2 ;;
    *) die "unknown argument '$1' (see the head of this script)" ;;
  esac
done

# What depends on the builder: the names, and what the documents say (no "|" or "&" in the texts).
level=$(sed -n 's/^default_processor=//p' "$root/tools/rattle/openrattle.pin")
case $builder in
  cargo)
    variant=-cargo
    built_with="Built with Cargo and Rust."
    processor="any x86-64 (faster paths are chosen at run time)"
    processor_need="Any x86-64 processor. The engine chooses its faster paths at run time." ;;
  native)
    variant=""
    built_with="Built with OpenRattle for $level processors. The link of the executable is unproved."
    processor="$level with OS support for AVX state (no other code path: the start is refused without it)"
    processor_need="An **$level** processor, and an operating system that supports its AVX state. The whole executable uses these instructions, so it refuses to start without them and names what is missing. Where \`ld.so --help\` lists hardware capabilities, look for \`$level (supported, searched)\`." ;;
  *) die "--builder is cargo or native (got '$builder')" ;;
esac
if [[ $builder == "$default_builder" ]]; then out=${out:-$root/dist}; else out=${out:-$root/dist/$builder}; fi
bin=${bin:-$(python3 -B "$root/packaging/engine.py" path --builder "$builder")}

[[ $sdk_version =~ ^[0-9]+\.[0-9]+\.[0-9]+(-[0-9]+)?$ ]] \
  || die "--sdk-version must look like 1.24.2-481 (got '$sdk_version')"
sdk_release=${sdk_version%%-*}
[[ $(uname -s) == Linux && $(uname -m) == x86_64 ]] || die "the archive is built on Linux x86_64 only"
[[ -x $bin ]] || die "no engine binary at $bin (packaging/engine.py build --builder $builder)"
git -C "$root" rev-parse --git-dir >/dev/null 2>&1 || die "$root is not a git checkout"

version=$("$root/packaging/crate-version.sh")
reported=$("$bin" --version)
[[ $reported == "gaudium $version" || $reported == "gaudium $version ("*")" ]] \
  || die "$bin reports '$reported', and gaudium/Cargo.toml says $version: rebuild the binary"
is=cargo; [[ $reported != *OpenRattle* ]] || is=native
[[ $is == "$builder" ]] || die "$bin reports '$reported', which is a $is build, not the $builder build asked for"
commit=$(git -C "$root" rev-parse HEAD)
built_from=$(sed -nE 's/^[^(]*\(([0-9a-f]{12,40})(, .*)?\)$/\1/p' <<< "$reported")
[[ -n $built_from && $commit == "$built_from"* ]] \
  || die "$bin reports '$reported', and the checkout is at $commit: build this commit with GAUDIUM_BUILD_COMMIT=${commit::12}"
changed=$(git -C "$root" status --porcelain --untracked-files=all -- \
  gaudium kernels ui docs third_party tools/rattle packaging LICENSE THIRD_PARTY_NOTICES.md README.md)
[[ -z $changed ]] || die "the archive names commit $commit, and these files are not as in it:"$'\n'"$changed"

release="gaudium-$version-linux-x86_64"
name="$release$variant"
mkdir -p "$out"
out=$(cd "$out" && pwd)
stage_root=$(mktemp -d "$out/stage.XXXXXX")
trap 'rm -rf "$stage_root"' EXIT
stage="$stage_root/$name"
mkdir -p "$stage/bin"

# --- engine ---
install -m 0755 "$bin" "$stage/bin/gaudium"

# --- tracked files only: the kernel sources, the Web UI without its tests, the documents ---
git -C "$root" ls-files -z -- kernels ui ':(exclude)ui/test' docs LICENSE THIRD_PARTY_NOTICES.md README.md \
  | tar -C "$root" --null -T - -cf - | tar -C "$stage" -xf -
# the licence files that THIRD_PARTY_NOTICES.md names outside those folders
git -C "$root" ls-files -z -- ':(glob)third_party/**/LICENSE*' \
  | tar -C "$root" --null -T - -cf - | tar -C "$stage" -xf -
[[ -f $stage/ui/index.html ]] || die "the Web UI bundle is missing from the checkout"
[[ -f $stage/kernels/Makefile && -d $stage/kernels/tpc && -d $stage/kernels/glue ]] \
  || die "the kernel sources are missing from the checkout"

# --- facts about this build ---
committed=$(git -C "$root" log -1 --format=%ct "$commit")
epoch=${SOURCE_DATE_EPOCH:-$committed} # the date of the packed files
first_line() { { "$@" 2>/dev/null || true; } | head -n 1; }
or_unknown() { local v; v=$(cat); echo "${v:-unknown}"; }
# The newest non-weak glibc version in the executable's VERNEED section (.gnu.version_r):
# a Flags: WEAK entry only warns on an older glibc, while a non-weak entry fails load.
glibc_min=$({ LC_ALL=C readelf -W --version-info "$stage/bin/gaudium" 2>/dev/null || true; } | awk '
  /^[[:space:]]*Version needs section / { in_needs = 1; next }
  in_needs && (/^$/ || /^[[:space:]]*Version /) { in_needs = 0; next }
  in_needs && /Name:[[:space:]]+GLIBC_[0-9]+(\.[0-9]+)+/ && /Flags:/ {
    flags = $0
    sub(/^.*Flags:[[:space:]]*/, "", flags)
    sub(/[[:space:]]+Version:.*$/, "", flags)
    if (flags !~ /(^|[^A-Za-z0-9_])WEAK([^A-Za-z0-9_]|$)/) {
      if (match($0, /GLIBC_[0-9]+(\.[0-9]+)+/)) print substr($0, RSTART + 6, RLENGTH - 6)
    }
  }
' | sort -Vu | tail -n 1 | or_unknown)
os_name=$( (. /etc/os-release 2>/dev/null && echo "${PRETTY_NAME:-}") | or_unknown)
if [[ $builder == native ]]; then
  tools=$(python3 -B "$root/packaging/native-record.py" "$bin" "$stage") || die "the native build is not packed (see above)"
else
  tools="rustc             $(first_line rustc --version | or_unknown)
bend              $(first_line bend version | or_unknown)
lean              $(first_line lean --version | or_unknown)"
fi
cat > "$stage/BUILD-INFO.txt" <<INFO
Gaudium $version
commit            $commit
commit date       $(date -u -d "@$committed" +%Y-%m-%dT%H:%M:%SZ)
target            linux x86_64 (needs glibc $glibc_min or later)
processor         $processor
built on          $os_name
builder           $builder: $built_with
$tools
Intel Gaudi SDK   $sdk_version: the release this build was tested with. Not included.
kernels           sources only (kernels/): build them with your own SDK installation, see INSTALL.md
                  (this build compiled them as a check with: $(first_line "${TPC_CC:-tpc-clang}" --version | or_unknown))
INFO

sed -e "s|@VERSION@|$version|g" -e "s|@SDK_VERSION@|$sdk_version|g" -e "s|@SDK_RELEASE@|$sdk_release|g" \
    -e "s|@PROCESSOR@|$processor_need|g" -e "s|@BUILT_WITH@|$built_with|g" \
    -e "s|@GLIBC_MIN@|$glibc_min|g" -e "s|@OS_NAME@|$os_name|g" -e "s|@NAME@|$name|g" \
    "$root/packaging/INSTALL.md.in" > "$stage/INSTALL.md"
if grep -n '@[A-Z_]*@' "$stage/INSTALL.md"; then die "INSTALL.md.in has a placeholder this script does not fill"; fi

# --- what must never ship ---
# compiled kernels, glue libraries or any other object code, compiled recipes, SDK files
bad=$(find "$stage" \( -iname '*.o' -o -iname '*.elf' -o -iname '*.so' -o -iname '*.so.*' -o -iname '*.a' \
  -o -iname '*.recipe' -o -iname '*.habana_recipe' -o -iname '*.bc' -o -iname 'libSynapse*' \
  -o -iname 'libtpc_kernels*' -o -iname 'tpc-clang*' -o -iname 'tpc-llvm*' -o -iname '*habana*' \
  -o -iname 'libhl[-_]*' \) -print)
[[ -z $bad ]] || die "refusing to pack compiled kernels, libraries, recipes or SDK files:"$'\n'"$bad"
# whatever its name: the engine is the only ELF file of the archive
while IFS= read -r -d '' f; do
  [[ $f == "$stage/bin/gaudium" ]] && continue
  if [[ $(head -c 4 "$f" | od -An -c | tr -d ' ') == '177ELF' ]]; then
    die "refusing to pack an ELF file other than the engine: ${f#"$stage/"}"
  fi
done < <(find "$stage" -type f -print0)

# --- checksums of everything in the archive, then the archive itself (same bytes for the same inputs) ---
(cd "$stage" && find . -type f ! -name SHA256SUMS -printf '%P\0' | LC_ALL=C sort -z | xargs -0 sha256sum > SHA256SUMS)
archive="$out/$name.tar.gz"
# The modes do not depend on the umask that the checkout was made with.
tar -C "$stage_root" --sort=name --owner=0 --group=0 --numeric-owner --mode=u=rwX,go=rX --mtime="@$epoch" -cf - "$name" \
  | gzip -n -9 > "$archive"
(cd "$out" && sha256sum "$name.tar.gz" > "$name.tar.gz.sha256")

# Both builds write the same text: CI makes the Cargo files of a release, and the native ones are added to it.
cat > "$out/RELEASE_NOTES.md" <<NOTES
Gaudium $version for the Intel Gaudi 2, Linux x86_64.

**\`$release.tar.gz\`** is the release. It holds the \`gaudium\` binary, the Web UI and the sources
of the TPC kernels. The binary is built with OpenRattle for **$level** processors and refuses to start
on older ones. **The link of the executable is unproved.**

**\`$release-cargo.tar.gz\`** is the same version built with Cargo and Rust, for any x86-64
processor. It is also the way back if the release misbehaves: both take the same kernels, models,
settings and caches. \`gaudium --version\` says \`OpenRattle, unproved link\` only for the release.

\`INSTALL.md\` in each archive has the steps and the oldest glibc it runs on. The \`.sha256\` file
beside each file is its SHA-256 (\`sha256sum -c <file>.sha256\`).

**No Intel Gaudi software is included, and no compiled kernel.** Install the Intel Gaudi driver,
firmware and SDK (SynapseAI, \`tpc-clang\`) yourself from Intel, then build the kernels from the
sources in the archive with \`make -C kernels -j"\$(nproc)"\`. This release was tested with SDK
release **$sdk_release** (packages \`$sdk_version\`). See the
[Intel Gaudi installation guide](https://docs.habana.ai/en/latest/Installation_Guide/index.html).

Both also come as Linux packages, laid out for the system with a service unit:
\`gaudium_${version}-1_amd64.deb\`, \`gaudium-${version}-1.x86_64.rpm\` and
\`gaudium-${version}-1-x86_64.pkg.tar.zst\` (Arch). Those of the Cargo build have \`1.cargo\` in place
of \`1\`. After installing one, build the kernels with \`sudo gaudium-build-kernels\`;
\`/usr/share/doc/gaudium/PACKAGES.md\` has the steps.

Gaudium is in the middle of a port to Rust: interfaces and flags still change, and this is not
a stable release.
NOTES

echo "package-release: wrote $archive"
echo "  $(cat "$out/$name.tar.gz.sha256")"
echo "  $(tar -tzf "$archive" | wc -l) entries, $(du -h "$archive" | cut -f1)"
