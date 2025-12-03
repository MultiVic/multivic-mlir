#pragma once
#include <stdbool.h>
#include <stddef.h>

// TODO Start addresses and sizes should come from linker script
#define MM_HEAP_START_ADDR 0x80000000
#define MM_HEAP_SIZE 0x01000000 // 16 MiB
#define MM_ALIGNMENT 8          // 8-byte alignment

#define DSPM_START_ADDR 0x20010000
#define SPM_HEAP_SIZE 0x0000C000 // 48 KiB
#define SPM_ALIGNMENT 16         // 16-byte alignment

#define ALIGN_UP(x, align) (((x) + ((align) - 1)) & ~((align) - 1))

typedef struct
{
    void *allocatedPtr;
    void *alignedPtr;
    size_t offset;
    size_t sizes[4];
    size_t strides[4];
} MemRefDescriptor;

typedef struct SPMManagementLLNode
{
    void *spm_addr;                   // Address of the memory block in SPM
    size_t size;                      // Size of the memory block
    bool is_free;                     // Flag indicating if the block is free
    struct SPMManagementLLNode *next; // Pointer to the next node in the linked list
} SPMManagementLLNode;

typedef struct MMBlockHeader
{
    size_t size;                // Size of the memory block
    bool is_free;               // Flag indicating if the block is free
    struct MMBlockHeader *next; // Pointer to the next block in the list
} MMBlockHeader;

void allocate_buffer(float **buffer, size_t *shape, size_t num_dims);

void init_spm();
void *alloc_spm(size_t size_bytes);
void free_spm(void *ptr);

void mm_init();
void *malloc(size_t size);
void free(void *ptr);
