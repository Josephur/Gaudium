#!/bin/sh
# Before a removal (not an upgrade): stop and disable the service, so it does not keep the card open from a deleted
# binary and leave a dangling unit link. deb passes "remove" (or "upgrade" etc.), rpm the number of versions left
# (0 on erase), Arch's pre_remove the old version (only called on a real removal).
case "${1:-}" in
  remove|purge|0) ;;
  ''|*[!0-9]*) case "${1:-}" in upgrade|failed-upgrade|deconfigure) exit 0 ;; esac ;;
  *) exit 0 ;;
esac
if [ -d /run/systemd/system ] && command -v systemctl >/dev/null 2>&1; then
  systemctl disable --now gaudium.service >/dev/null 2>&1 || true
fi
exit 0
