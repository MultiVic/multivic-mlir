#include "memcopy.h"
#include <stddef.h>
#include <stdint.h>

#define MAX_RANK 8 // Maximum supported rank for memrefs, should be sufficient for most ML use cases

// -- Helper Functions --
// Simple byte-wise memcpy for the management core
void *memcpy(void *dest, const void *src, size_t n)
{
    uint8_t *d = (uint8_t *)dest;
    const uint8_t *s = (const uint8_t *)src;
    while (n--)
    {
        *d++ = *s++;
    }
    return dest;
}

// Simple byte-wise memset, management core sets bytes to a given value
void *memset(void *dst, int c, size_t n)
{
    uint8_t *d = (uint8_t *)dst;
    while (n--)
    {
        *d++ = (uint8_t)c;
    }
    return dst;
}

// -- Memref Copy Implementation --
void memrefCopy(int64_t elemSize, UnrankedMemRefType *src, UnrankedMemRefType *dst)
{
    int64_t rank = src->rank;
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
    int64_t srcOffset = *(int64_t *)(srcDescBytes + offset_cursor);
    offset_cursor += sizeof(int64_t);
    int64_t *srcSizes = (int64_t *)(srcDescBytes + offset_cursor);
    int64_t *srcRawStrides = srcSizes + rank;

    // Unpack the destination descriptor
    uint8_t *dstDescBytes = (uint8_t *)dst->descriptor;
    offset_cursor = sizeof(void *); // Skip allocatedPtr
    char *dstBasePtr = *(char **)(dstDescBytes + offset_cursor);
    offset_cursor += sizeof(void *);
    int64_t dstOffset = *(int64_t *)(dstDescBytes + offset_cursor);
    offset_cursor += sizeof(int64_t);
    int64_t *dstSizes = (int64_t *)(dstDescBytes + offset_cursor);
    int64_t *dstRawStrides = dstSizes + rank;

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

    // Strided copy for higher ranks
    int64_t indices[MAX_RANK] = {0};
    int64_t srcStrides[MAX_RANK];
    int64_t dstStrides[MAX_RANK];

    // Initialize strides
    for (int rankp = 0; rankp < rank; ++rankp)
    {
        srcStrides[rankp] = srcRawStrides[rankp] * elemSize;
        dstStrides[rankp] = dstRawStrides[rankp] * elemSize;
    }

    int64_t readIndex = 0, writeIndex = 0;
    for (;;)
    {
        // Copy over the element, byte by byte.
        memcpy(dstPtr + writeIndex, srcPtr + readIndex, elemSize);

        // Advance indices
        for (int64_t axis = rank - 1; axis >= 0; --axis)
        {
            indices[axis]++;

            readIndex += srcStrides[axis];
            writeIndex += dstStrides[axis];

            // End of dimension not reached, continue copying
            if (indices[axis] < srcSizes[axis])
            {
                break;
            }

            // Finished the last dimension (axis 0), we're done
            if (axis == 0)
            {
                return;
            }

            // Going to next dimension, reset current axis
            indices[axis] = 0;
            readIndex -= srcSizes[axis] * srcStrides[axis];
            writeIndex -= dstSizes[axis] * dstStrides[axis];
        }
    }
}
