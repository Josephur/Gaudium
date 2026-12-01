#!/usr/bin/env python3
"""Pack the firmware's HBM image into the engine-image container the runtime library loads.

Container (same as the stock eng_*.bin files): 11 little-endian dwords
  [0..3] engine magic, [4] 0x1a, [5] 2, [6] 0, [7] HBM size 0x40000, [8] HBM file offset 0x802c,
  [9] DCCM size 0x8000, [10] header size 0x2c
then 0x8000 bytes of DCCM image (all zero for us), then 0x40000 bytes of HBM image. The stock images also
carry a byte copy of the header at HBM offset 0x38000; we do the same.

usage: pack.py <hbm.bin from objcopy> <stock eng_nic_scale_up.bin> <out.bin>
Checks, and fails on any mismatch: our header equals the stock header byte for byte; the HBM part fits below
0x38000; DCCM word 0 (the canary) is zero; total size equals the stock file size.
"""
import struct
import sys

ENGINE_MAGIC = (0x8535BF20, 0x8E5640A3, 0xA4EAA098, 0x2C1B6DF2)
HDR_SIZE, DCCM_SIZE, HBM_SIZE, HDR_COPY_AT = 0x2C, 0x8000, 0x40000, 0x38000


def main(hbm_path, stock_path, out_path):
    hbm = open(hbm_path, "rb").read()
    stock = open(stock_path, "rb").read()
    if len(hbm) > HDR_COPY_AT:
        sys.exit(f"HBM part is {len(hbm):#x} bytes, more than {HDR_COPY_AT:#x}")
    hdr = struct.pack("<11I", *ENGINE_MAGIC, 0x1A, 2, 0, HBM_SIZE, HDR_SIZE + DCCM_SIZE, DCCM_SIZE, HDR_SIZE)
    if hdr != stock[:HDR_SIZE]:
        sys.exit("header differs from the stock engine header")
    dccm = bytes(DCCM_SIZE)
    hbm_img = bytearray(HBM_SIZE)
    hbm_img[: len(hbm)] = hbm
    hbm_img[HDR_COPY_AT : HDR_COPY_AT + HDR_SIZE] = hdr
    if struct.unpack_from("<I", dccm, 0)[0] != 0:
        sys.exit("canary word not zero")
    out = hdr + dccm + bytes(hbm_img)
    if len(out) != len(stock):
        sys.exit(f"size {len(out)} != stock size {len(stock)}")
    open(out_path, "wb").write(out)
    reset_vec, vec1 = struct.unpack_from("<2I", out, HDR_SIZE + DCCM_SIZE)
    print(f"packed {out_path}: {len(out)} bytes (= stock), HBM code+data {len(hbm):#x} bytes, "
          f"reset vector {reset_vec:#010x}, vector 1 {vec1:#010x}, canary word 0")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
