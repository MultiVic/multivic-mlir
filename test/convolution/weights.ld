SECTIONS
{
    .weights ALIGN(16) : ALIGN(16)
    {
        __weights_start = .;
        KEEP(*(.weights))
        __weights_end = .;
    }
} INSERT AFTER .rodata;
