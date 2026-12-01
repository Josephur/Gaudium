#!/bin/bash
# run_simcheck.sh <scenario file>: the scenario the Ghidra check runs, under QEMU's ARCv2 model driven by gdb.
#   QEMU_ARC=<qemu-system-arc> ARC_GNU_BIN=<toolchain>/bin ./run_simcheck.sh scenario_radar.txt
# ARC_GDB_LIBS (optional): a directory of libraries the toolchain's gdb needs; SIM_PORT: the gdb port.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
: "${QEMU_ARC:?set QEMU_ARC to qemu-system-arc}"
: "${ARC_GNU_BIN:?set ARC_GNU_BIN to the bin directory of the ARC GNU toolchain (arc-elf32-gdb)}"
OUT=${NIC_FW_OUT:-$HERE/../out}
ELF=$OUT/eng_gaudium_nic.elf; SC=$(readlink -f "$1"); PORT=${SIM_PORT:-23947}
O=$OUT/simcheck; mkdir -p "$O"; S=$O/$(basename "$SC" .txt).gdb; L=$O/$(basename "$SC" .txt).log
python3 -I "$HERE/gen_gdb.py" "$OUT/eng_gaudium_nic.plain.dis" "$SC" > "$S" || exit 2
: > "$L"   # an earlier run's result must not stand for this one
"$QEMU_ARC" -M arc-sim -cpu archs -m 2050M -display none -serial null -monitor none -kernel "$ELF" -S -gdb tcp:127.0.0.1:$PORT &
QPID=$!
for i in 1 2 3 4 5 6 7 8 9 10; do (exec 3<>/dev/tcp/127.0.0.1/$PORT) 2>/dev/null && break; read -t 0.3 _ </dev/zero 2>/dev/null || true; done
LD_LIBRARY_PATH=${ARC_GDB_LIBS:-} timeout 1800 "$ARC_GNU_BIN/arc-elf32-gdb" --batch -nx -ex "file $ELF" -ex "target remote 127.0.0.1:$PORT" -x "$S" > "$L" 2>&1
echo "GDB-RC $?"; kill $QPID 2>/dev/null; wait $QPID 2>/dev/null
grep -E "^==|FAIL|UNEXPECTED|^uncached|^words|SIMCHECK" "$L"
grep -q "SIMCHECK PASS" "$L"
