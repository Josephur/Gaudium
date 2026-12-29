#!/bin/sh
# After install or upgrade: let systemd see the unit, and say what is left to do. Starts and enables nothing.
if [ -d /run/systemd/system ] && command -v systemctl >/dev/null 2>&1; then systemctl daemon-reload >/dev/null 2>&1 || true; fi
if [ ! -e /var/lib/gaudium/kernels/libgaudium_tpc.so ]; then
  cat <<'NOTE'
gaudium: the TPC kernels are not built yet. With the Intel Gaudi SDK installed, run:
  sudo gaudium-build-kernels
then set GAUDIUM_H6 and the model in /etc/gaudium/gaudium.env and start the server with
  sudo systemctl enable --now gaudium
(/usr/share/doc/gaudium/PACKAGES.md)
NOTE
fi
exit 0
