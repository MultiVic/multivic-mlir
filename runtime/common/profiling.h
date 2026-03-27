#pragma once
#include <stdint.h>

extern uint8_t _profiling_start[]; // Defined in linker script

typedef struct profiling_stamp
{
    uint16_t type;
    uint32_t info;
    uint64_t timestamp_ns;
} profiling_stamp_t;

void writeStamp(uint16_t type, uint32_t info);
