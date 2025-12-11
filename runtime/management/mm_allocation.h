#pragma once
#include <stdbool.h>
#include <stddef.h>

#define ALIGN_UP(x, align) (((x) + ((align) - 1)) & ~((align) - 1))

typedef struct MMBlockHeader
{
    size_t size;                // Size of the memory block
    bool is_free;               // Flag indicating if the block is free
    struct MMBlockHeader *next; // Pointer to the next block in the list
} MMBlockHeader;

void mm_init();
void *malloc(size_t size);
void free(void *ptr);
