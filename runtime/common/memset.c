#include "memset.h"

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
