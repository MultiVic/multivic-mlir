#include "memcopy.h"
#include "dma.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define MAX_RANK 8 // Maximum supported rank for memrefs, should be sufficient for most ML use cases

// -- Helper Functions --
// Optimized memcpy using 32-bit word copies when aligned
void *memcpy(void *dest, const void *src, size_t n)
{
    dma_configure((uint32_t)src, (uint32_t)dest, (uint32_t)n);
    dma_start();
    dma_wait_for_status(dmaStatusDone);

    return dest;
}

// Optimized memset using 32-bit word writes when aligned
void *memset(void *dst, int c, size_t n)
{
    uint8_t *d = (uint8_t *)dst;
    uint8_t byte = (uint8_t)c;

    // Check if pointer is 4-byte aligned and size is sufficient
    if (n >= 4 && ((uintptr_t)d & 3) == 0)
    {
        // Create 32-bit pattern
        uint32_t word = (uint32_t)byte | ((uint32_t)byte << 8) | ((uint32_t)byte << 16) | ((uint32_t)byte << 24);
        uint32_t *d32 = (uint32_t *)d;
        size_t words = n / 4;

        while (words--)
        {
            *d32++ = word;
        }

        // Handle remaining bytes
        d = (uint8_t *)d32;
        n &= 3;
    }

    // Set remaining bytes
    while (n--)
    {
        *d++ = byte;
    }
    return dst;
}

// -- Memref Copy Implementation --
void memrefCopy(int32_t elemSize, UnrankedMemRefType *src, UnrankedMemRefType *dst)
{
    int32_t rank = src->rank;
    if (rank != dst->rank || rank < 0 || rank > MAX_RANK)
    {
        // Rank mismatch or unsupported rank
        return;
    }

    // Unpack the source descriptor
    uint8_t *srcDescBytes = (uint8_t *)src->descriptor;

    int offset_cursor = sizeof(void *); // Skip allocatedPtr
    char *srcBasePtr = *(char **)(srcDescBytes + offset_cursor);
    offset_cursor += sizeof(void *);
    int32_t srcOffset = *(int32_t *)(srcDescBytes + offset_cursor);
    offset_cursor += sizeof(int32_t);
    int32_t *srcSizes = (int32_t *)(srcDescBytes + offset_cursor);
    int32_t *srcStrides = srcSizes + rank;

    // Unpack the destination descriptor
    uint8_t *dstDescBytes = (uint8_t *)dst->descriptor;
    offset_cursor = sizeof(void *); // Skip allocatedPtr
    char *dstBasePtr = *(char **)(dstDescBytes + offset_cursor);
    offset_cursor += sizeof(void *);
    int32_t dstOffset = *(int32_t *)(dstDescBytes + offset_cursor);
    offset_cursor += sizeof(int32_t);
    int32_t *dstSizes = (int32_t *)(dstDescBytes + offset_cursor);
    int32_t *dstStrides = dstSizes + rank;

    // Handle empty shapes -> nothing to copy.
    for (int rankp = 0; rankp < rank; ++rankp)
        if (srcSizes[rankp] == 0)
            return;

    // Calculate starting pointers
    char *srcPtr = srcBasePtr + srcOffset * elemSize;
    char *dstPtr = dstBasePtr + dstOffset * elemSize;

    // Handle rank 0 case (scalar copy)
    if (rank == 0)
    {
        memcpy(dstPtr, srcPtr, elemSize);
        return;
    }

    // --- Optimization: Inner Dimension Contiguity ---
    // If the innermost dimension has stride 1 in both src and dst,
    // we can memcpy that entire row. Otherwise, we copy element by element.
    bool inner_contiguous = (srcStrides[rank - 1] == 1) && (dstStrides[rank - 1] == 1);
    int32_t copy_chunk_size_bytes;
    int32_t inner_dim_count;

    if (inner_contiguous)
    {
        // Fast path: Copy whole rows
        copy_chunk_size_bytes = srcSizes[rank - 1] * elemSize;
        inner_dim_count = 1; // The inner loop is handled by memcpy
    }
    else
    {
        // Slow path: Stride != 1 on inner dim, copy element by element
        copy_chunk_size_bytes = elemSize;
        inner_dim_count = srcSizes[rank - 1];
    }

    int32_t counters[MAX_RANK];
    for (int i = 0; i < rank; ++i)
        counters[i] = 0;

    while (true)
    {
        // 1. Perform Copy on Inner Dimension
        if (inner_contiguous)
        {
            memcpy(dstPtr, srcPtr, copy_chunk_size_bytes);
        }
        else
        {
            // Inner loop for non-contiguous inner dimension
            char *s = srcPtr;
            char *d = dstPtr;
            int32_t s_stride = srcStrides[rank - 1] * elemSize;
            int32_t d_stride = dstStrides[rank - 1] * elemSize;
            for (int32_t i = 0; i < inner_dim_count; ++i)
            {
                memcpy(d, s, elemSize);
                s += s_stride;
                d += d_stride;
            }
        }

        // 2. Increment "Odometer"
        // Look at dimensions from (rank - 2) down to 0
        // If rank is 1, this loop is skipped and break immediately.
        int d = rank - 2;

        while (d >= 0)
        {
            counters[d]++;

            // Apply strides for this dimension increment
            srcPtr += srcStrides[d] * elemSize;
            dstPtr += dstStrides[d] * elemSize;

            if (counters[d] < srcSizes[d])
            {
                // No carry over, continue outer loop
                break;
            }
            else
            {
                // Carry over: Reset this dimension and bubble up
                counters[d] = 0;

                // Backtrack pointer to start of this dimension
                // logic: ptr -= size * stride  (to undo the increments)
                srcPtr -= srcSizes[d] * srcStrides[d] * elemSize;
                dstPtr -= dstSizes[d] * dstStrides[d] * elemSize;

                d--;
            }
        }

        if (d < 0)
            break; // Finished all dimensions
    }
}
