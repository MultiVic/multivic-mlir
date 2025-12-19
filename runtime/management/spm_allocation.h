#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define ALIGN_UP(x, align) (((x) + ((align) - 1)) & ~((align) - 1))

typedef struct SPMManagementLLNode
{
    void *spm_addr;                   // Address of the memory block in SPM
    size_t size;                      // Size of the memory block
    bool is_free;                     // Flag indicating if the block is free
    struct SPMManagementLLNode *next; // Pointer to the next node in the linked list
} SPMManagementLLNode;

void init_spm(uint16_t core_id);
void *alloc_spm(size_t size_bytes, uint16_t core_id);
void free_spm(void *ptr, uint16_t core_id);
