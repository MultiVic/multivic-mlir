#include "mvm_management_runtime.h"
#include <stddef.h>

void allocate_buffer(float **buffer, size_t *shape, size_t num_dims)
{
    size_t total_size = 1;
    for (size_t i = 0; i < num_dims; i++)
    {
        total_size *= shape[i];
    }
    // TODO Assuming float data type for now
    // TODO malloc implementation for multivic needed
    *buffer = (float *)malloc(total_size * sizeof(float));
}

static SPMManagementLLNode *spm_management_head = NULL;

void init_spm()
{
    spm_management_head = (SPMManagementLLNode *)malloc(sizeof(SPMManagementLLNode));

    spm_management_head->spm_addr = (void *)DSPM_START_ADDR;
    spm_management_head->size = SPM_HEAP_SIZE;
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

static MMBlockHeader *mm_heap_head = NULL;

void mm_init()
{
    void *heap_start = (void *)MM_HEAP_START_ADDR;
    mm_heap_head = (MMBlockHeader *)heap_start;
    size_t header_size = ALIGN_UP(sizeof(MMBlockHeader), MM_ALIGNMENT);

    mm_heap_head->size = MM_HEAP_SIZE - header_size;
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
