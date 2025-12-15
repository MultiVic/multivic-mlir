#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct
{
    void *allocatedPtr;
    void *alignedPtr;
    int32_t offset;
    int32_t sizes[4];
    int32_t strides[4];
} MemRefDescriptor;

void allocate_buffer(float **buffer, size_t *shape, size_t num_dims);

// Include other management core runtime components
#include "launch_kernel.h"
#include "memcopy.h"
#include "mm_allocation.h"
#include "spm_allocation.h"
