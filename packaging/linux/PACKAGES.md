# Gaudium from a Linux package

The `.deb`, `.rpm` and Arch packages hold the same files as the release archive, laid out for
the system. Like the archive they contain **no Intel Gaudi software and no compiled kernel**:
install the Intel Gaudi driver, firmware and SDK from Intel, then build the kernels on the host.

| Path | What |
|---|---|
| `/usr/bin/gaudium` | The engine and its HTTP server. |
| `/usr/bin/gaudium-build-kernels` | Builds the TPC kernels and glue libraries with this host's SDK. |
| `/usr/share/gaudium/kernels/` | The kernel sources. |
| `/usr/share/gaudium/ui/` | The Web UI. |
| `/usr/lib/systemd/system/gaudium.service` | The server as a system service (installed, not enabled). |
| `/etc/gaudium/gaudium.env` | The service's settings; an upgrade keeps your changes. |
| `/var/lib/gaudium/kernels/` | The built kernels (made by `gaudium-build-kernels`, not by the package). |
| `/var/cache/gaudium/` | The compiled-recipe cache of the service. |
| `/var/log/gaudium/` | The SDK runtime's logs of the service (the server logs to the journal). |
| `/usr/share/doc/gaudium/` | This file, `INSTALL.md`, `BUILD-INFO.txt`, the licence and `docs/` (`docs/reference.md` is the full `--help`). |

## Steps

1. Install the Intel Gaudi software (driver `habanalabs-dkms`, `habanalabs-firmware`,
   `habanalabs-graph`, `habanalabs-tools`): `BUILD-INFO.txt` names the SDK release this build
   was tested with. Then the package (`apt install ./gaudium_*.deb`, `dnf install ./gaudium-*.rpm`
   or `pacman -U gaudium-*.pkg.tar.zst`).
2. Build the kernels, once, and again after installing another SDK release:

   ```bash
   sudo gaudium-build-kernels
   ```

3. Name the model and the other server options in `/etc/gaudium/gaudium.env`
   (`GAUDIUM_SERVE_ARGS=--model /path/to/model --max-ctx 32768`, and an API key when the port is
   reachable from other machines).
4. Start the service, and at boot if wanted: `sudo systemctl enable --now gaudium`.
   `journalctl -u gaudium -f` shows the server's log; the API and the Web UI answer on port 8090.

After an SDK upgrade, run `gaudium-build-kernels` again and clear the recipe cache
(`sudo rm -rf /var/cache/gaudium/*`) before the next start.

Only one process may open the card at a time: stop the service (`systemctl stop gaudium`)
before running anything else on it. Removing the package stops and disables the service; it leaves `/var/lib/gaudium` and
`/var/cache/gaudium`, which the host made; remove them by hand if wanted.

Without the service, run the engine by hand as the archive's `INSTALL.md` shows, with
`--kernels /var/lib/gaudium/kernels --ui-dir /usr/share/gaudium/ui`.
