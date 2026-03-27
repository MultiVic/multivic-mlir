#include "profiling.h"
#include <gem5/m5ops.h>

void writeStamp(uint16_t type, uint32_t info)
{
    static profiling_stamp_t *stampPtr = (profiling_stamp_t *)_profiling_start;

    stampPtr->type = type;
    stampPtr->info = info;
    stampPtr->timestamp_ns = m5_rpns();

    // Move pointer to next stamp location
    stampPtr++;
}
