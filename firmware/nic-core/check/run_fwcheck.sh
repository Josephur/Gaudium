#!/bin/bash
# run_fwcheck.sh <scenario file> [elf]: runs ArcFwCheck in headless Ghidra's p-code emulator on the firmware ELF.
#   GHIDRA_HOME=<ghidra dir> JAVA_HOME=<jdk dir> ./run_fwcheck.sh scenario_radar.txt
# Needs Ghidra with the community ARCv2 language module (ARCv2:LE:32:default); README "Emulator limits" lists
# the module fixes this check relies on.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
: "${GHIDRA_HOME:?set GHIDRA_HOME to the Ghidra installation}"
SC=$(readlink -f "$1"); ELF=$(readlink -f "${2:-${NIC_FW_OUT:-$HERE/../out}/eng_gaudium_nic.elf}")
O=${NIC_FW_OUT:-$HERE/../out}/fwcheck/$(basename "$SC" .txt); P=$(mktemp -d)
mkdir -p "$O"
# an earlier run's result must not stand for this one: the log starts empty, and a failed run fails the check
: > "$O/fwcheck.log"
timeout 1800 "$GHIDRA_HOME/support/analyzeHeadless" "$P" fw -import "$ELF" -processor ARCv2:LE:32:default -scriptPath "$HERE" -postScript ArcFwCheck.java "$O" "$SC" > "$O/headless.log" 2>&1
RC=$?
echo "headless rc $RC"; rm -rf "$P"
grep -cE "Emulation failure|Exception" "$O/headless.log" | sed 's/^/emulator failure or exception lines: /'
grep -E "^==|FAIL|UNEXPECTED|NO ANSWER|EMU-STOP|wrote|^instructions|FWCHECK" "$O/fwcheck.log"
[ "$RC" = 0 ] || { echo "FWCHECK FAIL: the headless run ended with status $RC"; exit 1; }
grep -q "FWCHECK PASS" "$O/fwcheck.log"
