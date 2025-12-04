#pragma once
#include <stdbool.h>
#include <stddef.h>

typedef struct
{
    void *allocatedPtr;
    void *alignedPtr;
    size_t offset;
    size_t sizes[4];
    size_t strides[4];
} MemRefDescriptor;

void allocate_buffer(float **buffer, size_t *shape, size_t num_dims);

// Include other management core runtime components
#include "launch_kernel.h"
#include "memcopy.h"
#include "mm_allocation.h"
#include "spm_allocation.h"
