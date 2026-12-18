#!/bin/bash
# Build the Gaudium NIC-core firmware image with the public ARC GNU toolchain.
#   ARC_GNU_BIN=<toolchain>/bin NIC_STOCK_IMAGE=<runtime>/engines_fw/eng_nic_scale_up.bin ./build.sh
# Outputs in out/: eng_gaudium_nic.{elf,bin,map,dis,plain.dis,sections.txt} and the image's sha256.
# The stock image is only read: the packer compares container headers and sizes with it.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
: "${ARC_GNU_BIN:?set ARC_GNU_BIN to the bin directory of the ARC GNU toolchain (arc-elf32-gcc)}"
: "${NIC_STOCK_IMAGE:?set NIC_STOCK_IMAGE to the stock eng_nic_scale_up.bin of the runtime}"
OUT=${NIC_FW_OUT:-$HERE/out}
NAME=eng_gaudium_nic
mkdir -p "$OUT"
CC=$ARC_GNU_BIN/arc-elf32-gcc

# One flag per line of the core's configuration (the vendor's eng_arc.tcf); see README "Compiler flags".
CFLAGS=(
  -mcpu=hs4x            # ARCv2 HS, dual issue
  -mcode-density
  -mno-ll64             # the core has the 64-bit pair forms; left out because Ghidra's ARCv2 module lacks them
  -mdiv-rem
  -mswap
  -mnorm
  -mmpy-option=9
  -mbarrel-shifter
  -mno-unaligned-access
  -mno-sdata            # no gp-relative data
  -mno-cond-exec -fno-if-conversion -fno-if-conversion2   # no conditionally executed instructions (README "Emulator limits")
  -fno-delayed-branch   # no delay-slot filling
  -fno-branch-count-reg # no zero-overhead loops (LP_COUNT)
  -fno-auto-inc-dec     # no loads or stores that also step their address register (README "Emulator limits")
  -fno-tree-vectorize -fno-tree-slp-vectorize
  -fno-tree-loop-distribute-patterns   # loops stay loops: there is no library to call
  -O2 -fno-jump-tables -ffreestanding -fno-builtin -fno-pic -fno-common -fno-asynchronous-unwind-tables
  -nostdlib -nostartfiles -Wall -Wextra -Werror -g
)

cd "$HERE/fw"
$CC "${CFLAGS[@]}" -c crt0.S -o "$OUT/crt0.o"
$CC "${CFLAGS[@]}" -c main.c -o "$OUT/main.o"
$CC "${CFLAGS[@]}" -T link.ld -Wl,-Map="$OUT/$NAME.map" -Wl,--no-warn-rwx-segments \
    "$OUT/crt0.o" "$OUT/main.o" -o "$OUT/$NAME.elf"

# nothing initialised may sit in DCCM: the DCCM part of the image is all zero
if "$ARC_GNU_BIN/arc-elf32-readelf" -SW "$OUT/$NAME.elf" | awk '$0 ~ /PROGBITS/ && $0 ~ / 8000[0-9a-f]{4} /' | grep -q .; then
  echo "FAIL: initialised section in DCCM"; exit 1
fi
"$ARC_GNU_BIN/arc-elf32-readelf" -SW "$OUT/$NAME.elf" > "$OUT/$NAME.sections.txt"
"$ARC_GNU_BIN/arc-elf32-objcopy" -O binary -j .ivt -j .fwtag -j .text -j .rodata "$OUT/$NAME.elf" "$OUT/hbm.bin"
python3 -I "$HERE/fw/pack.py" "$OUT/hbm.bin" "$NIC_STOCK_IMAGE" "$OUT/$NAME.bin"
"$ARC_GNU_BIN/arc-elf32-objdump" -d -S -M cpu=hs4x "$OUT/$NAME.elf" > "$OUT/$NAME.dis"
"$ARC_GNU_BIN/arc-elf32-size" -A "$OUT/$NAME.elf"

# ---- audit of the listing: instruction classes the image may not contain, and every access it makes ----
DIS="$OUT/$NAME.plain.dis"
"$ARC_GNU_BIN/arc-elf32-objdump" -d -M cpu=hs4x "$OUT/$NAME.elf" > "$DIS"
# atomics, floating point, 64-bit pairs, vector forms, the multiply-accumulate family, zero-overhead loops,
# and the forms Ghidra's ARCv2 module emulates wrongly (README "Emulator limits")
if grep -E "\s(llock|scond|ex|fadd|fsub|fmul|fdiv|fsmadd|ldd\.di|std|ldd|vadd2|vsub2|dmpy[a-z]*|qmpy[a-z]*|mac[a-z]*|dmac[a-z]*|lp|lp[a-z]+|mpy_s|mpyw_s|mpyuw_s|sub3|sub3_s|btst_s|xbfu|xbfu\.f|ld[bh]_s\.x|lsr\.f|asr\.f|asl\.f|min|max|abs|abs_s|min\.f|max\.f)\s" "$DIS"; then echo "FAIL: forbidden instruction"; exit 1; fi
# Ghidra cannot write the discard operand of a flag-only addition.
if grep -P "\tadd\.f\s+0," "$DIS"; then echo "FAIL: flag-only add"; exit 1; fi
# a 16-bit shift by a register count (the checks run asr_s r,r,r as a logical shift)
if grep -P "\tasr_s\tr[0-9]+,r[0-9]+,r[0-9]+" "$DIS"; then echo "FAIL: 16-bit arithmetic shift by a register"; exit 1; fi
# no conditionally executed instruction in a delay slot, and no delay slots at all
if grep -P "\t(b|bl|j|jl|br)[a-z_0-9]*\.d\s" "$DIS"; then echo "FAIL: delay slot"; exit 1; fi
# exactly one uncached store (the start acknowledgement) and no uncached load
NST=$(grep -cE "\sst[bhw]?\.di\s" "$DIS" || true)
if [ "$NST" != 1 ]; then echo "FAIL: $NST uncached stores, expected 1"; exit 1; fi
# exactly one uncached load: the recorder's read of a sync-manager counter (sm3_count)
NLD=$(grep -cE "\sld[bhw]?\.di\s" "$DIS" || true)
if [ "$NLD" != 1 ]; then echo "FAIL: $NLD uncached loads, expected 1 (sm3_count)"; exit 1; fi
# aux registers written: core set-up, the timer, the cache flush / invalidate, and the six window registers only
ALLOWED_SR='^(sr \[control0\]|sr \[limit0\]|sr \[94\]|sr \[dc_ctrl\]|sr \[ic_ctrl\]|sr \[int_vector_base\]|sr \[0x4b\]|sr \[0x47\]|sr \[dc_flsh\]|sr \[dc_ivdc\]|sr \[0x8000016[048c]\]|sr \[0x8000017[8c]\]|kflag r5)$'
BAD=$(grep -E "\s(sr|kflag)\s" "$DIS" | sed -E 's/.*\t(sr|kflag)\t/\1 /; s/sr [^,]*,/sr /' | sort -u | grep -Ev "$ALLOWED_SR" || true)
if [ -n "$BAD" ]; then echo "FAIL: aux write outside the list:"; echo "$BAD"; exit 1; fi
echo "uncached stores (st.di):"; grep -E "\sst[bhw]?\.di\s" "$DIS" | sed -E 's/^ *//'
echo "uncached loads (ld.di):"; grep -E "\sld[bhw]?\.di\s" "$DIS" | sed -E 's/^ *//'
echo "aux writes (sr/kflag):"; grep -E "\s(sr|kflag)\s" "$DIS" | sed -E 's/.*\t(sr|kflag)\t/  \1 /' | sort | uniq -c
echo "aux reads (lr):";        grep -E "\slr\s" "$DIS" | sed -E 's/.*\tlr\t[^,]*,/  lr /' | sort | uniq -c
sha256sum "$OUT/$NAME.bin" | tee "$OUT/$NAME.bin.sha256"
echo "image built: run check/run_fwcheck.sh and check/run_simcheck.sh on every scenario before it goes on a card"
