#include "memcopy.h"
#include "dma.h"
#include "uart.h"
#include <gem5/m5ops.h>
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

    // Precompute stride increments in bytes for outer dimensions
    int32_t srcStrideBytes[MAX_RANK];
    int32_t dstStrideBytes[MAX_RANK];
    for (int i = 0; i < rank; ++i)
    {
        srcStrideBytes[i] = srcStrides[i] * elemSize;
        dstStrideBytes[i] = dstStrides[i] * elemSize;
    }

    // === 2D DMA Optimization ===
    // Check if we can use 2D DMA: contiguous inner dimension + uniform outer stride
    // This applies when all outer dimensions can be "flattened" into a 2D transfer
    if (rank >= 2 && inner_contiguous)
    {
        // Check if all outer dimensions have the same stride pattern
        // (i.e., they form a contiguous block when viewed as 2D)
        bool can_use_2d_dma = true;

        // For 2D DMA to work efficiently:
        // 1. Inner dimension must be contiguous (already checked)
        // 2. The next-to-inner dimension stride should be consistent

        // Calculate total number of rows (product of all outer dimensions)
        int32_t total_rows = 1;
        for (int i = 0; i < rank - 1; i++)
        {
            total_rows *= srcSizes[i];
        }

        // For rank 2: direct 2D DMA
        // For rank > 2: need to check if higher dimensions are "dense"
        // (i.e., stride[i] == size[i+1] * stride[i+1])
        // Note: dimensions with size 1 can have arbitrary strides (they don't matter)
        if (rank > 2)
        {
            for (int i = 0; i < rank - 2; i++)
            {
                // Skip dimensions with size 1 - their strides don't matter
                if (srcSizes[i] == 1 && dstSizes[i] == 1)
                    continue;

                // Check if dimension i is densely packed
                int32_t expected_stride = srcSizes[i + 1] * srcStrides[i + 1];
                if (srcStrides[i] != expected_stride || dstStrides[i] != dstSizes[i + 1] * dstStrides[i + 1])
                {
                    can_use_2d_dma = false;
                    break;
                }
            }
        }

        // if (can_use_2d_dma)
        // {
        //     // Use 2D DMA: one operation for all rows!
        //     dma_configure_2d((uint32_t)srcPtr, (uint32_t)dstPtr,
        //                      copy_chunk_size_bytes,     // row_length (bytes per row)
        //                      total_rows,                // num_rows
        //                      srcStrideBytes[rank - 2],  // src_stride (stride to next row)
        //                      dstStrideBytes[rank - 2]); // dst_stride
        //     dma_start();
        //     dma_wait_for_status(dmaStatusDone);
        //     return;
        // }
    }

    // === Fallback: General N-dimensional case ===
    // Optimized N-dimensional case
    if (rank >= 2)
    {
        // Common case: only the next-to-inner dimension increments (no carry)
        // Precompute backtrack amounts for faster carry-over
        int32_t srcBacktrack[MAX_RANK];
        int32_t dstBacktrack[MAX_RANK];
        for (int i = 0; i < rank - 1; ++i)
        {
            srcBacktrack[i] = srcSizes[i] * srcStrideBytes[i];
            dstBacktrack[i] = dstSizes[i] * dstStrideBytes[i];
        }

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
                int32_t s_stride = srcStrideBytes[rank - 1];
                int32_t d_stride = dstStrideBytes[rank - 1];
                for (int32_t i = 0; i < inner_dim_count; ++i)
                {
                    memcpy(d, s, elemSize);
                    s += s_stride;
                    d += d_stride;
                }
            }

            // 2. Optimized Odometer Increment
            // Start from next-to-inner dimension
            int d = rank - 2;

            // Fast path: increment without carry (common case)
            counters[d]++;
            srcPtr += srcStrideBytes[d];
            dstPtr += dstStrideBytes[d];

            if (counters[d] < srcSizes[d])
            {
                // No carry, continue to next iteration
                continue;
            }

            // Slow path: carry-over handling
            // Reset current dimension and propagate carry
            counters[d] = 0;
            srcPtr -= srcBacktrack[d];
            dstPtr -= dstBacktrack[d];
            d--;

            // Handle remaining carries
            while (d >= 0)
            {
                counters[d]++;
                srcPtr += srcStrideBytes[d];
                dstPtr += dstStrideBytes[d];

                if (counters[d] < srcSizes[d])
                {
                    break; // No more carries
                }

                // Carry to next dimension
                counters[d] = 0;
                srcPtr -= srcBacktrack[d];
                dstPtr -= dstBacktrack[d];
                d--;
            }

            if (d < 0)
                break; // Finished all dimensions
        }
    }
}
