#include "spm_allocation.h"
#include "mm_allocation.h"
#include <stddef.h>

#ifndef WORKER_HEAP_ADDR
#error "WORKER_HEAP_ADDR not defined! Check Makefile."
#endif

#ifndef WORKER_HEAP_SIZE
#error "WORKER_HEAP_SIZE not defined! Check Makefile."
#endif

#define SPM_ALIGNMENT 16 // 16-byte alignment

static SPMManagementLLNode *spm_management_head = NULL;

void init_spm()
{
    spm_management_head = (SPMManagementLLNode *)malloc(sizeof(SPMManagementLLNode));

    spm_management_head->spm_addr = (void *)WORKER_HEAP_ADDR;
    spm_management_head->size = WORKER_HEAP_SIZE;
    spm_management_head->is_free = true;
    spm_management_head->next = NULL;
}

void *alloc_spm(size_t size_bytes)
{
    if (spm_management_head == NULL)
    {
        init_spm();
    }
    if (size_bytes == 0)
    {
        return NULL;
    }

    // Align the requested size
    size_t aligned_size = ALIGN_UP(size_bytes, SPM_ALIGNMENT);

    // Linear search for a free block
    SPMManagementLLNode *current = spm_management_head;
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

void free_spm(void *ptr)
{
    if (ptr == NULL || spm_management_head == NULL)
        return;

    // Find the block corresponding to the pointer
    SPMManagementLLNode *current = spm_management_head;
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
    current = spm_management_head;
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
