# Releasing Gaudium

A release is a git tag `vX.Y.Z` on a commit of `main`. It holds two builds of that commit:

| Build | Runs on | Files |
|---|---|---|
| **Native OpenRattle: the release** | x86-64-v3 processors | `gaudium-<version>-linux-x86_64.tar.gz` and the packages with release number `1` |
| Cargo: the way back, and for older processors | any x86-64 processor | the same names with `-cargo`, and packages with release number `1.cargo` |

**The link of the native executable is unproved:** proofs of selected decisions cover neither the linked
executable nor its assembly, the device or firmware. Issue #974 holds its card qualification.

## Cutting a release

1. **Bump the version in a pull request.** Set `version` in `gaudium/Cargo.toml`, run
   `cargo check` in `gaudium/` so that `Cargo.lock` follows, and merge the pull request like
   any other change. `gaudium --version` prints this version.
2. **Tag the merge commit and push the tag:**

   ```bash
   git fetch origin
   git tag -a v0.0.2 -m "Gaudium 0.0.2" origin/main
   git push origin v0.0.2
   ```

3. **The workflow builds the Cargo files and drafts the release.** It fails, and drafts nothing, when
   the tag is not `v` followed by the version in `gaudium/Cargo.toml`
   (`packaging/crate-version.sh --check-tag <tag>`), or when the tagged commit is not on
   `main`. Otherwise it runs the same checks as for a pull request, builds with
   `packaging/engine.py build --builder cargo`, and creates a GitHub Release that is not published yet, with:

   - `gaudium-<version>-linux-x86_64-cargo.tar.gz`: the archive;
   - `gaudium_<version>-1.cargo_amd64.deb`, `gaudium-<version>-1.cargo.x86_64.rpm` and
     `gaudium-<version>-1.cargo-x86_64.pkg.tar.zst`: the Linux packages (below);
   - a `.sha256` file with the SHA-256 of each.
4. **Build the native files** from the tagged commit, on a machine with the pinned compiler
   ([prerequisites](reference.md#native-openrattle-prerequisites), with `RATTLE_HOME` set). The hosted
   runners do not have it (issue #1153):

   ```bash
   git switch --detach v0.0.2
   GAUDIUM_BUILD_COMMIT=$(git rev-parse --short=12 HEAD) \
     packaging/engine.py build --sdk <G2CFirm SDK build> --no-cache
   packaging/package-release.sh --sdk-version 1.24.2-481   # writes dist/
   packaging/build-packages.sh --archive dist/gaudium-0.0.2-linux-x86_64.tar.gz
   ```

5. **Add them and publish.** The release must list both archives and all six packages, each with its
   `.sha256`, before the last command:

   ```bash
   gh release upload v0.0.2 dist/gaudium*0.0.2*
   gh release view v0.0.2
   gh release edit v0.0.2 --draft=false
   ```

If the run fails, fix the cause on `main` through a pull request, delete the tag
(`git push origin :refs/tags/v0.0.2`, `git tag -d v0.0.2`) and the drafted release, if there is
one, and tag the new commit.

## What the archive holds

`packaging/package-release.sh` builds it: `bin/gaudium`, `ui/` without its tests, the
**sources** of the kernels (`kernels/`: `Makefile`, `tpc/`, `glue/`), `docs/`, `README.md`,
`LICENSE`, `THIRD_PARTY_NOTICES.md`, `INSTALL.md` (from `packaging/INSTALL.md.in`),
`BUILD-INFO.txt` (commit, builder, processor and tool versions), the licence files that the notices
name under `third_party/`, and `SHA256SUMS`. Only files tracked by git go in, plus the binary.
The archive names the commit of the checkout, so the script refuses changes that are not committed (also new
files) in what it packs or what the binary is built from, and a binary whose `--version` names another commit or
none. Build with `GAUDIUM_BUILD_COMMIT=$(git rev-parse --short=12 HEAD)`.

### The two builds of an archive

`packaging/engine.py` and `packaging/package-release.sh` make the native build unless
`--builder cargo` is given. Native files go to `dist/`, Cargo files to `dist/cargo/`:

```bash
GAUDIUM_BUILD_COMMIT=$(git rev-parse --short=12 HEAD) packaging/engine.py build --builder cargo
packaging/package-release.sh --builder cargo --sdk-version 1.24.2-481
```

The layout is the same. A native archive adds `BUILD-RECORD.json` and the licence texts of
OpenRattle under `third_party/openrattle/`. `packaging/native-record.py` refuses a build whose
record does not fit the executable, this commit, its sources, the release features, the SDK or the
pinned toolchain. The script also refuses a native executable under `--builder cargo` and the reverse.

`BUILD-INFO.txt`, `INSTALL.md`, the release notes and the package description say which build it is and
which processor it needs. `gaudium --version` says `OpenRattle, unproved link` for the native build. **A
version without these words is the Cargo build.**

On an older machine neither build crashes:

- **Processor:** the native engine checks for x86-64-v3 before any of its OpenRattle code runs. It names
  what is missing and ends with status 2.
- **glibc:** the system's loader refuses either executable and names the version it needs.
  `BUILD-INFO.txt` has it too, and the packages depend on it. The two builds can need different versions:
  the one that a CI runner links with Cargo needs that runner's glibc.
- **Packages:** installing one prints a warning when the engine does not start on that machine.

## The choice of the release executable

`DEFAULT_BUILDER` in `packaging/engine.py` is the one place that says what a release is built with. It is
`native`. The packaging script asks that tool. CI names `--builder cargo` (see above). A `build` without
the OpenRattle compiler or the SDK is refused and names that option.

**The way back from an archive or a package** is the Cargo archive or package of the same version:
`INSTALL.md` and `PACKAGES.md` have the steps. The tool below is for a checkout.

A release folder can hold both executables of one commit. `DIR/gaudium` is the one that runs:

```bash
packaging/engine.py stage DIR --cargo <gaudium> --native <gaudium>   # chooses native
packaging/engine.py status DIR        # which one it is, checked against the files
packaging/engine.py use DIR cargo     # the way back
```

- Without `--native`, `stage` needs `--use cargo`. It does not choose Cargo by itself.
- A native executable is staged only together with the Cargo executable of the same commit. Both use
  the same kernels, models, settings, prompt store and caches, so the way back needs no migration.
- Before anything is replaced, the tool checks both files against their digests, starts each with
  `--version`, compares the native one with its build record and compares the processor with the
  level the record names. It names the glibc version that an executable misses. A refusal leaves the
  running choice as it was.
- `engine.json` is written before `DIR/gaudium` is, and `use DIR cargo` also works when that file is lost or
  damaged: it takes `DIR/engine/cargo/gaudium`, which it starts with `--version`, but cannot compare the digest.
  `status` compares the running and the staged Cargo executable with their digests.
- The tool never falls back by itself. A native executable that fails stays the choice until someone
  runs `use DIR cargo` and starts the server again.
- `use` replaces the file in one step. A running server keeps its own executable until it is
  restarted.
- The server's log, before anything is loaded, and the engine dialog of the web page name the version, the
  commit and, for a native build, `OpenRattle, unproved link`.

## Cargo features of a release

The feature `release` in `gaudium/Cargo.toml` is the only list of the features a release is built
with. CI builds with `--features release`, and `tools/rattle/native gaudium` reads the same list
and records the result by package under `features` in its JSON build record. A feature that the
native build cannot take, for example one that adds an optional package, stops that build with the
feature's name. `tools/tests/test_native.py` compares the native set with the one Cargo resolves.

## Cargo features of a release

The feature `release` in `gaudium/Cargo.toml` is the only list of the features a release is built
with. CI builds with `--features release`, and `tools/rattle/native gaudium` reads the same list
and records the result by package under `features` in its JSON build record. A feature that the
native build cannot take, for example one that adds an optional package, stops that build with the
feature's name. `tools/tests/test_native.py` compares the native set with the one Cargo resolves.

## The Linux packages

`packaging/build-packages.sh` builds a `.deb`, an `.rpm` and an Arch package from the archive
with [nfpm](https://nfpm.goreleaser.com): the same files, laid out for the system
(`/usr/bin/gaudium`, the Web UI and the kernel sources under `/usr/share/gaudium/`, the
documents under `/usr/share/doc/gaudium/`), plus:

- `gaudium-build-kernels`, which compiles the kernel sources with the host's SDK into
  `/var/lib/gaudium/kernels` (the packages hold no compiled kernel either);
- `gaudium.service`, the server as a system service, installed but not enabled, with its
  settings in `/etc/gaudium/gaudium.env` (a configuration file an upgrade keeps).

`packaging/linux/` holds these files, the nfpm configuration and `PACKAGES.md` (the user's
steps, installed as `/usr/share/doc/gaudium/PACKAGES.md`). The script checks each package's
file list against the staged tree and that the engine is its only ELF file. For trusted branches and tags, the workflow then
installs the `.deb` on the runner: the binary runs, `systemd-analyze verify` passes on the unit,
and `gaudium-build-kernels` builds a kernel subset from the installed sources. Nothing is
started: the runner has no card.

To build them by hand from an archive: `packaging/build-packages.sh --archive dist/<archive>.tar.gz`
(nfpm on `PATH`, or `--nfpm <binary>`; `--formats deb,rpm,archlinux`).

Every pull request and every push to `main` builds the Cargo archive and packages, and keeps them
for 3 days as a workflow artifact of the run, so a release can be inspected before its tag exists.
The same job then downloads that artifact into an empty directory outside the checkout and verifies
it. For a tag, a second job repeats the verification on a fresh runner, and the release waits for it.

## No compiled kernel and no Intel Gaudi SDK file is shipped

The kernels (`*.o`) and the glue libraries (`libgaudium_*.so`) are compiled by the Intel Gaudi
SDK: `tpc-clang` puts its own code for built-in functions into a kernel, and the glue is
compiled against an SDK header. The SDK's licence does not allow redistribution. So:

- a release has the kernel sources, and `INSTALL.md` tells users to install the driver, the
  firmware and the SDK from Intel and to run `make -C kernels` in the unpacked archive;
- on trusted branches and tags the workflow installs the SDK on the runner and compiles the
  kernels twice, from the checkout and from the unpacked archive, only to check that they build. Nothing under
  `build/kernels/` goes into the archive, an artifact, a cache or this repository, and the SDK
  is not cached between runs;
- the packaging script refuses a staged tree that holds an object file, a library, a compiled
  recipe, an SDK file, or any ELF file other than `bin/gaudium`.

## Private SDK mirror for CI

CI downloads the `habanalabs-tools` and `habanalabs-graph` packages from an authenticated
private mirror. Configure these repository Actions secrets:

| Secret | Purpose |
|---|---|
| `GAUDIUM_SDK_MIRROR_URL` | HTTPS base URL of the mirror, without a trailing slash. |
| `GAUDIUM_CF_ACCESS_CLIENT_ID` | Cloudflare Access service token client ID. |
| `GAUDIUM_CF_ACCESS_CLIENT_SECRET` | Cloudflare Access service token client secret. |
| `GAUDIUM_SDK_MIRROR_TOKEN` | Bearer token for the mirror origin. |

For each package, CI requests `<base>/<SDK_VERSION>/habanalabs-<package>_<SDK_VERSION>_amd64.deb`,
where `<package>` is `tools` or `graph`. Keep the mirror private and do not upload the SDK
or compiled kernels as artifacts. The Access service token expires and must be rotated along
with the corresponding GitHub secrets.

When updating `SDK_VERSION`, place both original packages at the new versioned paths and
update **both** SHA-256 checksums in the SDK step of `.github/workflows/ci.yml` from verified
package copies. Update the tested SDK references in the release documentation and run the
card validation described below. CI checks the hashes before installing or extracting either
package.

GitHub does not supply repository secrets to fork pull requests. Their workflow still builds,
tests, and packages, but emits a warning and skips kernel compilation, simulator, unpacked
kernel build, and installed-package checks. Run those checks on a trusted branch before merge.

## Pinned tool versions

They are the `env` block at the top of `.github/workflows/ci.yml`:

| Variable | What |
|---|---|
| `SDK_VERSION` | The Intel Gaudi SDK packages the workflow compiles the kernels with as a check; `INSTALL.md` and `BUILD-INFO.txt` name it as the release the build was tested with. Change it in a pull request of its own, and test that SDK release on a card before tagging. |
| `RUST_VERSION` | The Rust toolchain. |
| `LEAN_VERSION` | The Lean release that `bend --verdict` asks for. It belongs to the Bend release in `gaudium/bend.pin`. |
| `BEND_SHA256` | The SHA-256 of the Bend archive for the release in `gaudium/bend.pin`; update both together. |
| `NODE_VERSION` | Node.js for the Web UI tests. |
| `NFPM_VERSION`, `NFPM_SHA256` | nfpm, which builds the Linux packages, and the SHA-256 of its release tarball; update both together. |

The workflow builds on a GitHub-hosted Ubuntu 24.04 runner; `BUILD-INFO.txt` in the archive
states the oldest glibc the binary runs on. No job
opens a Gaudi card, and nothing runs on a schedule.
