/* Gaudium NIC-core firmware linker script.
 * Core address map of a Gaudi 2 engine ARC: region 4 (0x4000_0000) = the image's HBM window,
 * region 8 (0x8000_0000) = the core's 32 KiB DCCM. The container holds 0x8000 bytes of DCCM image and
 * 0x40000 bytes of HBM image; our DCCM part is all zeros (only NOLOAD sections live there), so the
 * runtime's canary word (DCCM offset 0) is zero in the loaded image.
 */
OUTPUT_FORMAT("elf32-littlearc")
ENTRY(_start)

MEMORY {
    hbm  (rx)  : ORIGIN = 0x40000000, LENGTH = 0x38000   /* header copy at 0x38000, as in the stock image */
    dccm (rw)  : ORIGIN = 0x80000800, LENGTH = 0x800     /* 0x0000-0x07ff: runtime words + control block; 0x1000-: nicfw.h areas */
}

SECTIONS
{
    .ivt 0x40000000 : { KEEP(*(.ivt)) } > hbm
    .fwtag 0x40000100 : { KEEP(*(.fwtag)) } > hbm
    .text 0x40000200 : {
        *(.text.startup)
        *(.text .text.*)
    } > hbm
    .rodata : ALIGN(8) { *(.rodata .rodata.*) } > hbm

    /* nothing initialised may land in DCCM: the build checks that no PROGBITS section is linked there */
    .data : ALIGN(8) { __data_start = .; *(.data .data.* .sdata .sdata.*) __data_end = .; } > dccm
    .bss (NOLOAD) : ALIGN(8) { __bss_start = .; *(.bss .bss.* .sbss .sbss.* COMMON) . = ALIGN(4); __bss_end = .; } > dccm
    .stack (NOLOAD) : ALIGN(16) { __stack_bottom = .; . = . + 0x800; __stack_top = .; } > dccm

    /DISCARD/ : { *(.comment) *(.note*) *(.eh_frame*) }
}
ASSERT(__data_end == __data_start, "initialised data in DCCM: the DCCM image must stay all zero")
ASSERT(__bss_end == __bss_start, "static data in DCCM: the image keeps its state at the fixed nicfw.h offsets")
ASSERT(__stack_top <= 0x80001000, "DCCM overflow: the parameter area starts at 0x80001000")
