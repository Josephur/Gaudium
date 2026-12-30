# Gaudium from a Linux package

The `.deb`, `.rpm` and Arch packages hold the same files as the release archive, laid out for
the system. Like the archive they contain **no Intel Gaudi software and no compiled kernel**:
install the Intel Gaudi driver, firmware and SDK from Intel, then build the kernels on the host.

Stock-firmware models run on the vendor's own firmware images; routed-expert models also need
Gaudium's own firmware from G2CFirm, which is not in the package. Because the vendor's package
compiles `libhl-thunk.so` on each machine, an unlisted build is refused at start with its SHA-256;
verify the file comes from your installed `habanalabs-thunk` package and set
`GAUDIUM_ACCEPT_THUNK_SHA256=<sha256>` in `/etc/gaudium/gaudium.env` (or pass
`--accept-thunk-sha256 <sha256>`). `docs/upgrading.md` lists every part, the options that changed
since older versions and the way back to one.

| Path | What |
|---|---|
| `/usr/bin/gaudium` | The engine and its HTTP server. |
| `/usr/bin/gaudium-build-kernels` | Builds the TPC kernels with this host's SDK. |
| `/usr/share/gaudium/kernels/` | The kernel sources. |
| `/usr/share/gaudium/ui/` | The Web UI. |
| `/usr/lib/systemd/system/gaudium.service` | The server as a system service (installed, not enabled). |
| `/etc/gaudium/gaudium.env` | The service's settings; an upgrade keeps your changes. |
| `/var/lib/gaudium/kernels/` | The built kernels (made by `gaudium-build-kernels`, not by the package). |
| `/var/cache/gaudium/` | Add `--cache-dir /var/cache/gaudium` to `GAUDIUM_SERVE_ARGS` to stage `--weight-patch` views and cache Qwen DSpine tables here. |
| `/var/log/gaudium/` | The SDK runtime's logs of the service (the server logs to the journal). |
| `/usr/share/doc/gaudium/` | This file, `INSTALL.md`, `BUILD-INFO.txt` (with the processor this build needs), the licences and `docs/` (`docs/reference.md` is the full `--help`). |

## Steps

1. Install the Intel Gaudi software (driver `habanalabs-dkms`, `habanalabs-firmware`,
   `habanalabs-graph`, `habanalabs-tools`): `BUILD-INFO.txt` names the SDK release this build
   was tested with. Then the package (`apt install ./gaudium_*.deb`, `dnf install ./gaudium-*.rpm`
   or `pacman -U gaudium-*.pkg.tar.zst`).
2. Build the kernels, once, and again after installing another SDK release:

   ```bash
   sudo gaudium-build-kernels
   ```

3. Configure Direct startup in `/etc/gaudium/gaudium.env`: name the model and server options
   (`GAUDIUM_SERVE_ARGS=--model /path/to/model --max-ctx 32768`), and set an API key when the port
   is reachable from other machines. `GAUDIUM_H6=auto` takes the coefficient table of the Direct
   engines from the installed `libSynapse.so`; a settings file from an older package needs that line.
   The service takes a lock of its own on the machine's one card (`--own-card-lock`). Where a card
   queue hands out the card, set `GAUDIUM_CARD_LOCK=` (empty) there. If the first start refuses a
   host-compiled `libhl-thunk.so` with its SHA-256, verify the file and set
   `GAUDIUM_ACCEPT_THUNK_SHA256=<sha256>` in `/etc/gaudium/gaudium.env`.
4. Start the service, and at boot if wanted: `sudo systemctl enable --now gaudium`.
   `journalctl -u gaudium -f` shows the server's log; the API and the Web UI answer on port 8090.

After an SDK upgrade, run `gaudium-build-kernels` again, and if `GAUDIUM_H6` names a file, check that it is
still the right one (Direct engines compile no Synapse recipe cache).

Only one process may open the card at a time: stop the service cleanly (`systemctl stop gaudium`)
before running anything else on it. Never `kill -9` (`SIGKILL`) or `docker rm -f` an active
card-holding process: interrupting `habanalabs` teardown can wedge a task in uninterruptible `D`
state holding `/dev/accel/accel*` until reboot (`gaudium.service` sets `TimeoutStopSec=360` for
clean drainage, and `gaudium --doctor` / startup preflight detects wedged `D`-state holders).

## Which build this is, and the way back

A release has two sets of packages. `gaudium --version` says which one is installed:

| Release number | `gaudium --version` | Runs on |
|---|---|---|
| `1`: the release | `gaudium <version> (<commit>, OpenRattle, unproved link)` | x86-64-v3 processors |
| `1.cargo`: the same version built with Cargo | `gaudium <version> (<commit>)` | any x86-64 processor |

In an Arch package only the file name has `1.cargo`, and `pacman -Q` shows `1` for both. The two builds can need
different glibc versions: the package manager checks it. "Unproved link" means that no proof covers the
finished executable. On an older processor the first one
refuses to start and names what is missing. If it misbehaves, install the other one in its place. Models,
settings, built kernels and caches stay as they are:

```bash
sudo systemctl stop gaudium
sudo apt install ./gaudium_<version>-1.cargo_amd64.deb       # or
sudo dnf install ./gaudium-<version>-1.cargo.x86_64.rpm      # or
sudo pacman -U gaudium-<version>-1.cargo-x86_64.pkg.tar.zst
gaudium --version
sudo systemctl start gaudium
```

To return to the release: `apt install --allow-downgrades`, `dnf downgrade` or `pacman -U` with its file. The
next version replaces either one.

## Host prerequisites & tuning

- **Linux kernel 6.8+:** boot with `iommu=pt` (alongside `intel_iommu=on` or `amd_iommu=on`) and
  verify `/sys/class/accel/accel0/device/iommu_group/type` reports `identity`. Without passthrough,
  Gaudi 2 host-resident PMMU page tables (`hl_mmu_hr_init`) can fail or corrupt memory under
  translated `DMA`/`DMA-FQ` domains.
- **Preflight and OS tuning:** run `gaudium --doctor` (or `gaudium --no-comm-layer --doctor`) to
  verify IOMMU passthrough, `/dev/accel/accel*` holders, `uverbs*` permissions, and NIC
  `pcs_link_toggles`. See `/usr/share/doc/gaudium/docs/host-tuning.md` for recommended production
  settings (`vm.swappiness=1`, `vm.max_map_count`, `vm.nr_hugepages` / `vm.nr_overcommit_hugepages`,
  THP `always` + `defer+madvise`, CPU governor `performance`, NVMe `none` scheduler / `read_ahead_kb`,
  and TCP `fq`/`bbr`).

Removing the package stops and disables the service; it leaves `/var/lib/gaudium` and
`/var/cache/gaudium`, which the host made; remove them by hand if wanted.

Without the service, run the engine by hand as the archive's `INSTALL.md` shows, with
`--kernels /var/lib/gaudium/kernels --ui-dir /usr/share/gaudium/ui`.
