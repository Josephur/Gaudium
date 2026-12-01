#!/bin/sh
# After removal: let systemd forget the unit. The kernels built in /var/lib/gaudium and the recipe cache in /var/cache/gaudium
# were made on this host, not installed by the package; they stay (remove them by hand if wanted).
if [ -d /run/systemd/system ] && command -v systemctl >/dev/null 2>&1; then systemctl daemon-reload >/dev/null 2>&1 || true; fi
exit 0
