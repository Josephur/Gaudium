#!/usr/bin/env bash
# Compile and pack only. Arguments are the directory containing arc-elf32-gcc,
# the validated hbmwin startup directory, the reference engine image and output directory.
set -euo pipefail
tc=$(realpath "${1:?ARC compiler bin directory}")
boot=$(realpath "${2:?hbmwin startup directory}")
stock=$(realpath "${3:?reference image}")
out=$(realpath -m "${4:?output directory}")
source_file=${5:-$(dirname "$0")/firmware.c}
src=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$out"
flags=(-mcpu=hs4x -mcode-density -mno-ll64 -mdiv-rem -mswap -mnorm -mmpy-option=2
       -mbarrel-shifter -mno-unaligned-access -mno-sdata -mno-cond-exec -fno-if-conversion
       -fno-if-conversion2 -fno-delayed-branch -fno-tree-vectorize -fno-tree-slp-vectorize
       -fno-tree-loop-distribute-patterns -O2 -fno-jump-tables -ffreestanding -fno-builtin
       -fno-pic -fno-common -fno-asynchronous-unwind-tables -nostdlib -nostartfiles
       -Wall -Wextra -Werror -g)
cc=$tc/arc-elf32-gcc
"$cc" "${flags[@]}" -c "$boot/crt0.S" -o "$out/crt0.o"
"$cc" "${flags[@]}" -I"$boot" -I"$src" -c "$source_file" -o "$out/index.o"
"$cc" "${flags[@]}" -T "$boot/link.ld" -Wl,--no-warn-rwx-segments \
    "$out/crt0.o" "$out/index.o" -o "$out/eng_arcprobe.elf"
"$tc/arc-elf32-objcopy" -O binary -j .ivt -j .fwtag -j .text -j .rodata \
    "$out/eng_arcprobe.elf" "$out/image.bin"
python3 -I "$boot/pack.py" "$out/image.bin" "$stock" "$out/eng_arcprobe.bin"
sha256sum "$out/eng_arcprobe.bin"
