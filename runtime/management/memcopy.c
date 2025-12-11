#include "memcopy.h"
#include <stddef.h>
#include <stdint.h>

#define MAX_RANK 8 // Maximum supported rank for memrefs, should be sufficient for most ML use cases

// -- Helper Functions --
// Optimized memcpy using 32-bit word copies when aligned
void *memcpy(void *dest, const void *src, size_t n)
{
    uint8_t *d = (uint8_t *)dest;
    const uint8_t *s = (const uint8_t *)src;

    // Check if both pointers are 4-byte aligned and size is sufficient
    if (n >= 4 && ((uintptr_t)d & 3) == 0 && ((uintptr_t)s & 3) == 0)
    {
        // Copy 32-bit words
        uint32_t *d32 = (uint32_t *)d;
        const uint32_t *s32 = (const uint32_t *)s;
        size_t words = n / 4;

        while (words--)
        {
            *d32++ = *s32++;
        }

        // Handle remaining bytes
        d = (uint8_t *)d32;
        s = (const uint8_t *)s32;
        n &= 3;
    }

    // Copy remaining bytes
    while (n--)
    {
        *d++ = *s++;
    }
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
        uint32_t word = (uint32_t)byte | ((uint32_t)byte << 8) |
                        ((uint32_t)byte << 16) | ((uint32_t)byte << 24);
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
    // TODO: Further optimizations to consider:
    // 1. Use 64-bit word copies for better performance on 64-bit architectures
    // 2. Implement loop unrolling for very large copies
    // 3. Use SIMD instructions if available (vector loads/stores)
    // 4. For strided copies, optimize based on stride patterns
    // 5. Consider cache-aware copying for large buffers
    // 6. Use DMA if available on the target hardware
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
