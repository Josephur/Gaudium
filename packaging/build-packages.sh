#!/usr/bin/env bash
# Builds the Linux packages of Gaudium (.deb, .rpm, Arch .pkg.tar.zst) from the release archive.
#
#   packaging/build-packages.sh --archive <gaudium-<version>-linux-x86_64[-cargo].tar.gz>
#                               [--out <dir>]                 default: the archive's directory
#                               [--formats deb,rpm,archlinux] default: all three
#                               [--nfpm <nfpm binary>]        default: nfpm on PATH (https://nfpm.goreleaser.com)
#
# The packages hold exactly what the archive holds (packaging/package-release.sh made and checked it), laid out for the
# system:
#   /usr/bin/gaudium                         the engine
#   /usr/bin/gaudium-build-kernels           builds the kernels with the host's Intel Gaudi SDK into /var/lib/gaudium/kernels
#   /usr/share/gaudium/ui/                   the Web UI
#   /usr/share/gaudium/kernels/              the kernel SOURCES (no compiled kernel: docs/releasing.md)
#   /usr/share/doc/gaudium/                  README, INSTALL, PACKAGES, BUILD-INFO, LICENSE, notices and licence texts, docs/
#   /usr/lib/systemd/system/gaudium.service  the server as a service, not enabled
#   /etc/gaudium/gaudium.env                 its settings (a configuration file: an upgrade keeps local changes)
#   /var/lib/gaudium/                        where gaudium-build-kernels puts the kernels
#
# Each package is checked after it is built: its file list must be the staged tree, and the engine must be its only ELF file.
set -euo pipefail
umask 022

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
archive=""; out=""; formats="deb,rpm,archlinux"; nfpm=nfpm

die() { echo "build-packages: $*" >&2; exit 1; }

while (($#)); do
  case "$1" in
    --archive) archive=${2:?--archive needs a value}; shift 2 ;;
    --out) out=${2:?--out needs a value}; shift 2 ;;
    --formats) formats=${2:?--formats needs a value}; shift 2 ;;
    --nfpm) nfpm=${2:?--nfpm needs a value}; shift 2 ;;
    *) die "unknown argument '$1' (see the head of this script)" ;;
  esac
done

[[ -f $archive ]] || die "no archive '$archive' (packaging/package-release.sh writes it)"
command -v "$nfpm" >/dev/null 2>&1 || die "nfpm not found ('$nfpm'): https://nfpm.goreleaser.com"
archive=$(cd "$(dirname "$archive")" && pwd)/$(basename "$archive")
base=$(basename "$archive" .tar.gz)
[[ $base =~ ^gaudium-(.+)-linux-x86_64(-cargo)?$ ]] || die "'$base.tar.gz' is not named gaudium-<version>-linux-x86_64[-cargo].tar.gz"
version=${BASH_REMATCH[1]}
# The package of the Cargo build has the same name, so one replaces the other, and a higher release number: it is an
# upgrade for apt and dnf, which keeps the settings and the enabled service. An Arch release is a plain number, so
# there only the file name says it.
release=1; [[ -z ${BASH_REMATCH[2]} ]] || release=1.cargo
out=${out:-$(dirname "$archive")}
mkdir -p "$out"
out=$(cd "$out" && pwd)
if [[ -f $archive.sha256 ]]; then (cd "$(dirname "$archive")" && sha256sum -c --quiet "$(basename "$archive").sha256") \
  || die "the archive does not match $archive.sha256"; fi

work=$(mktemp -d "$out/pkg.XXXXXX")
trap 'rm -rf "$work"' EXIT
tar -xzf "$archive" -C "$work"
src="$work/$base"
[[ -x $src/bin/gaudium && -f $src/SHA256SUMS ]] || die "the archive has no bin/gaudium or SHA256SUMS"
(cd "$src" && sha256sum -c --quiet SHA256SUMS) || die "the archive's SHA256SUMS does not match its files"
reported=$("$src/bin/gaudium" --version)
[[ $reported == "gaudium $version" || $reported == "gaudium $version ("*")" ]] \
  || die "bin/gaudium reports '$reported', the archive name says $version"
# the oldest glibc the binary runs on (package-release.sh measured it)
glibc_min=$(sed -n -E 's/^target .*needs glibc ([0-9.]+) or later.*/\1/p' "$src/BUILD-INFO.txt")
[[ $glibc_min =~ ^[0-9]+(\.[0-9]+)+$ ]] || die "BUILD-INFO.txt names no glibc version"
# the commit's date, so that the packages do not depend on when the archive was written
commit_date=$(sed -n -E 's/^commit date +([0-9TZ:-]+)$/\1/p' "$src/BUILD-INFO.txt")
[[ -n $commit_date ]] || die "BUILD-INFO.txt names no commit date"
export SOURCE_DATE_EPOCH=${SOURCE_DATE_EPOCH:-$(date -u -d "$commit_date" +%s)}
built_with=$(sed -n -E 's/^builder +(cargo|native): (.+)$/\2/p' "$src/BUILD-INFO.txt")
[[ -n $built_with && $built_with != *[\|\&]* ]] || die "BUILD-INFO.txt names no builder"
builder=$(sed -n -E 's/^builder +(cargo|native): .+$/\1/p' "$src/BUILD-INFO.txt")
[[ $builder == cargo ]] && named=1.cargo || named=1
[[ $named == "$release" ]] || die "the archive's name does not fit its builder, $builder"

# --- the system layout ---
st="$work/stage"
install -D -m 0755 "$src/bin/gaudium" "$st/usr/bin/gaudium"
install -D -m 0755 "$here/linux/gaudium-build-kernels" "$st/usr/bin/gaudium-build-kernels"
mkdir -p "$st/usr/share/gaudium" "$st/usr/share/doc/gaudium"
cp -a "$src/ui" "$src/kernels" "$st/usr/share/gaudium/"
cp -a "$src/docs" "$st/usr/share/doc/gaudium/docs"
for f in README.md INSTALL.md BUILD-INFO.txt LICENSE THIRD_PARTY_NOTICES.md; do cp -a "$src/$f" "$st/usr/share/doc/gaudium/"; done
cp -a "$src/third_party" "$st/usr/share/doc/gaudium/third_party"
if [[ -f $src/BUILD-RECORD.json ]]; then cp -a "$src/BUILD-RECORD.json" "$st/usr/share/doc/gaudium/"; fi
install -m 0644 "$here/linux/PACKAGES.md" "$st/usr/share/doc/gaudium/PACKAGES.md"
install -D -m 0644 "$here/linux/gaudium.service" "$st/usr/lib/systemd/system/gaudium.service"
install -D -m 0640 "$here/linux/gaudium.env" "$st/etc/gaudium/gaudium.env"
find "$st" -type d -exec chmod 0755 {} +
find "$st/usr/share" -type f -exec chmod 0644 {} +

# the engine stays the only ELF file, and nothing compiled reached the stage
while IFS= read -r -d '' f; do
  [[ $f == "$st/usr/bin/gaudium" ]] && continue
  [[ $(head -c 4 "$f" | od -An -c | tr -d ' ') == '177ELF' ]] && die "an ELF file other than the engine: ${f#"$st"}"
done < <(find "$st" -type f -print0)

sed -e "s|@VERSION@|$version|g" -e "s|@RELEASE@|$release|g" -e "s|@STAGE@|$st|g" -e "s|@SCRIPTS@|$here/linux|g" -e "s|@GLIBC_MIN@|$glibc_min|g" \
  -e "s|@BUILT_WITH@|$built_with|g" \
  "$here/linux/nfpm.yaml.in" > "$work/nfpm.yaml"
if grep -n '@[A-Z_]*@' "$work/nfpm.yaml"; then die "nfpm.yaml.in has a placeholder this script does not fill"; fi

# what each package must list: the staged files, and the state directory
expected="$work/expected.txt"
{ (cd "$st" && find . -type f -printf '/%P\n'); } | LC_ALL=C sort > "$expected"

find "$st" -exec touch -h -d "@$SOURCE_DATE_EPOCH" {} +
IFS=',' read -r -a fmts <<< "$formats"
for fmt in "${fmts[@]}"; do
  case $fmt in deb|rpm|archlinux) ;; *) die "unknown format '$fmt' (deb, rpm, archlinux)" ;; esac
  dir="$work/out-$fmt"; mkdir -p "$dir"
  "$nfpm" package --config "$work/nfpm.yaml" --packager "$fmt" --target "$dir/" >/dev/null
  pkg=$(find "$dir" -maxdepth 1 -type f | head -n 1)
  [[ -n $pkg ]] || die "nfpm wrote no $fmt package"
  # the package's own file list, against the stage
  case $fmt in
    deb) listed=$(dpkg-deb --fsys-tarfile "$pkg" | tar -t) ;;
    rpm) if command -v rpm >/dev/null 2>&1; then listed=$(rpm -qlp "$pkg") || die "rpm cannot read $(basename "$pkg")"; else listed=""; fi ;;
    archlinux) listed=$(tar --zstd -tf "$pkg" | grep -v -E '^\.(PKGINFO|MTREE|BUILDINFO|INSTALL)$') ;;
  esac
  if [[ -n $listed ]]; then
    got=$(sed -e 's|^\./|/|' -e 's|^\([^/]\)|/\1|' <<<"$listed" | grep -v '/$' | while IFS= read -r p; do
      case $p in /var/lib/gaudium) ;; *) echo "$p" ;; esac; done | LC_ALL=C sort)
    # directories listed without a trailing slash (rpm) are dropped by keeping only the paths of staged files
    missing=$(LC_ALL=C comm -23 "$expected" <(echo "$got"))
    extra=$(LC_ALL=C comm -13 "$expected" <(echo "$got") | while IFS= read -r p; do [[ -d $st$p ]] || echo "$p"; done)
    [[ -z $missing ]] || die "the $fmt package lacks files:"$'\n'"$missing"
    [[ -z $extra ]] || die "the $fmt package has files that were not staged:"$'\n'"$extra"
  else
    echo "build-packages: note: no rpm tool here, the rpm package's file list was not checked" >&2
  fi
  name=$(basename "$pkg")
  [[ $fmt != archlinux ]] || name=${name/-1-x86_64/-$release-x86_64}
  mv "$pkg" "$out/$name"
  (cd "$out" && sha256sum "$name" > "$name.sha256")
  echo "build-packages: wrote $out/$name ($(du -h "$out/$name" | cut -f1))"
done
