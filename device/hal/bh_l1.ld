OUTPUT_ARCH(riscv)
ENTRY(_start)

MEMORY {
    L1 (rwx) : ORIGIN = 0x1000, LENGTH = 1532K
}

SECTIONS {
    .text : {
        KEEP(*(.text.entry))
        *(.text .text.*)
    } > L1
    .rodata : { *(.rodata .rodata.* .srodata .srodata.*) } > L1
    .data : { *(.data .data.* .sdata .sdata.*) } > L1
    .bss (NOLOAD) : {
        . = ALIGN(4);
        __bss_start = .;
        *(.bss .bss.* .sbss .sbss.* COMMON)
        . = ALIGN(4);
        __bss_end = .;
    } > L1

    PROVIDE(__bh_risc = 0);
    PROVIDE(__bh_num_riscs = 5);
    __l1_end = ORIGIN(L1) + LENGTH(L1);
    __stack_bytes = 4K;
    _stack_top = __l1_end - __bh_risc * __stack_bytes;
    ASSERT(__bss_end <= __l1_end - __bh_num_riscs * __stack_bytes, "L1 image overlaps RISC stacks")
}
