#include "spm_allocation.h"
#include "mm_allocation.h"
#include <stddef.h>

#ifndef WORKER_HEAP_ADDR
#error "WORKER_HEAP_ADDR not defined! Check Makefile."
#endif

#ifndef WORKER_HEAP_SIZE
#error "WORKER_HEAP_SIZE not defined! Check Makefile."
#endif

#ifndef WORKER_HEAP_OFFSET
#error "WORKER_HEAP_OFFSET not defined! Check Makefile."
#endif

#ifndef NUM_WORKER_CORES
#error "NUM_WORKER_CORES not defined! Check Makefile."
#endif

#define SPM_ALIGNMENT 16 // 16-byte alignment

static SPMManagementLLNode *spm_management_heads[NUM_WORKER_CORES] = {NULL};

// Define or declare the array of heap addresses per core
// This should be populated at compile time or runtime initialization
void *worker_heap_addrs[NUM_WORKER_CORES];

void init_spm(uint16_t core_id)
{
    if (core_id >= NUM_WORKER_CORES)
    {
        return; // Invalid core_id
    }

    spm_management_heads[core_id] = (SPMManagementLLNode *)malloc(sizeof(SPMManagementLLNode));

    spm_management_heads[core_id]->spm_addr =
        (void *)((uint32_t)WORKER_HEAP_ADDR + core_id * (uint32_t)WORKER_HEAP_OFFSET);
    spm_management_heads[core_id]->size = (size_t)WORKER_HEAP_SIZE;
    spm_management_heads[core_id]->is_free = true;
    spm_management_heads[core_id]->next = NULL;
}

void *alloc_spm(size_t size_bytes, uint16_t core_id)
{
    if (core_id >= NUM_WORKER_CORES)
    {
        return NULL; // Invalid core_id
    }

    if (spm_management_heads[core_id] == NULL)
    {
        init_spm(core_id);
    }
    if (size_bytes == 0)
    {
        return NULL;
    }

    // Align the requested size
    size_t aligned_size = ALIGN_UP(size_bytes, SPM_ALIGNMENT);

    // Linear search for a free block
    SPMManagementLLNode *current = spm_management_heads[core_id];
    while (current != NULL)
    {
        if (current->is_free && current->size >= aligned_size)
        {
            // Found a suitable block
            if (current->size >= aligned_size + SPM_ALIGNMENT)
            {
                // Split the block, remaining space is large enough for a new node
                SPMManagementLLNode *new_node = (SPMManagementLLNode *)malloc(sizeof(SPMManagementLLNode));
                new_node->spm_addr = current->spm_addr + aligned_size;
                new_node->size = current->size - aligned_size;
                new_node->is_free = true;
                new_node->next = current->next;

                current->size = aligned_size;
                current->next = new_node;
            }

            current->is_free = false;
            return current->spm_addr;
        }
        current = current->next;
    }
    return NULL; // No suitable block found
}

void free_spm(void *ptr, uint16_t core_id)
{
    if (ptr == NULL || core_id >= NUM_WORKER_CORES || spm_management_heads[core_id] == NULL)
        return;

    // Find the block corresponding to the pointer
    SPMManagementLLNode *current = spm_management_heads[core_id];
    while (current != NULL)
    {
        if (current->spm_addr == ptr)
        {
            current->is_free = true;
            break;
        }
        current = current->next;
    }

    // No pointer found
    if (current == NULL)
        return;

    // Coalesce adjacent free blocks
    current = spm_management_heads[core_id];
    while (current != NULL && current->next != NULL)
    {
        if (current->is_free && current->next->is_free)
        {
            // Merge current and next
            SPMManagementLLNode *next_node = current->next;
            current->size += next_node->size;
            current->next = next_node->next;
            free(next_node);

            // Do not advance current, check for further coalescing
        }
        else
        {
            current = current->next;
        }
    }
}
