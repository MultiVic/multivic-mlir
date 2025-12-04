#include "mm_allocation.h"
#include <stdint.h>

#define MM_ALIGNMENT 8        // 8-byte alignment
extern uint8_t _heap_start[]; // Defined in linker script
extern uint8_t _heap_size[];  // Defined in linker script

static MMBlockHeader *mm_heap_head = NULL;

void mm_init()
{
    void *heap_start = (void *)_heap_start;
    mm_heap_head = (MMBlockHeader *)heap_start;
    size_t header_size = ALIGN_UP(sizeof(MMBlockHeader), MM_ALIGNMENT);

    mm_heap_head->size = (size_t)&_heap_size - header_size;
    mm_heap_head->is_free = true;
    mm_heap_head->next = NULL;
}

void *malloc(size_t size)
{
    if (mm_heap_head == NULL)
    {
        mm_init();
    }
    if (size == 0)
    {
        return NULL;
    }

    // Align the requested size
    size_t aligned_size = ALIGN_UP(size, MM_ALIGNMENT);
    size_t header_size = ALIGN_UP(sizeof(MMBlockHeader), MM_ALIGNMENT);

    MMBlockHeader *current = mm_heap_head;
    // Linear search for a free block (first-fit)
    while (current != NULL)
    {
        if (current->is_free && current->size >= aligned_size)
        {
            // Found a suitable block
            if (current->size >= aligned_size + header_size + MM_ALIGNMENT)
            {
                // Split the block
                MMBlockHeader *new_block = (MMBlockHeader *)((void *)current + header_size + aligned_size);
                new_block->size = current->size - aligned_size - header_size;
                new_block->is_free = true;
                new_block->next = current->next;

                current->size = aligned_size;
                current->next = new_block;
            }
            current->is_free = false;
            return (void *)current + header_size;
        }
        current = current->next;
    }

    return NULL; // No suitable block found, Out of memory
}

void free(void *ptr)
{
    if (ptr == NULL || mm_heap_head == NULL)
        return;

    size_t header_size = ALIGN_UP(sizeof(MMBlockHeader), MM_ALIGNMENT);
    MMBlockHeader *block_to_free = (MMBlockHeader *)((void *)ptr - header_size);

    block_to_free->is_free = true;

    // Coalesce adjacent free blocks
    MMBlockHeader *current = mm_heap_head;
    while (current != NULL && current->next != NULL)
    {
        if (current->is_free && current->next->is_free)
        {
            // Merge current and next
            MMBlockHeader *next_block = current->next;
            current->size += next_block->size + header_size;
            current->next = next_block->next;
            free(next_block);

            // Do not advance current, check for further coalescing
        }
        else
        {
            current = current->next;
        }
    }
}
