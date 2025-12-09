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

    int64_t totalElements = 1;
    // TODO For now assume contiguous layout and do a single bulk copy
    // In the future, check if strided copy is necessary
    for (int rankp = 0; rankp < rank; ++rankp)
    {
        if (srcSizes[rankp] != dstSizes[rankp])
        {
            // Size mismatch
            return;
        }
        totalElements *= srcSizes[rankp];
    }

    memcpy(dstPtr, srcPtr, totalElements * elemSize);
}
