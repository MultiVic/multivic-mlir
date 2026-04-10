# InsertGem5ProfilingHooks Pass
Runs on llvm dialect. It inserts calls to the profiling function `writeStamp` in the runtime.
Currently writeStamp calls are inserted before and after each DMA transfer. The transferSize in bytes is passed as argument to the writeStamp function.

The writeStamp function is defined as follows in the runtime:
```c
void writeStamp(uint16_t type, uint32_t info)
{
    static profiling_stamp_t *stampPtr = (profiling_stamp_t *)_profiling_start;

    stampPtr->type = type;
    stampPtr->info = info;
    stampPtr->timestamp_ns = m5_rpns();

    // Move pointer to next stamp location
    stampPtr++;
}
```

It stores profiling information in a dedicated memory region. For each stamp a type ID is stored, which indicates the type of event being profiled, a timestamp in nanoseconds and depending on the event type additional information in the info field. 

| type ID | event type | info field |
| --- | --- | --- |
| 0 | kernel launch | worker core id |
| 1 | kernel execution finished (logged on worker core) | 0xFF (unused) |
| 2 | dma start | transfer size in bytes |
| 3 | dma end | transfer size in bytes |
| 4 | reached wait | worker core id (waiting for) |

