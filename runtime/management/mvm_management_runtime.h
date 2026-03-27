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

void allocate_buffer(void **buffer, size_t *shape, size_t num_dims, size_t element_size);

// Include other management core runtime components
#include "launch_kernel.h"
#include "memcopy.h"
#include "memset.h"
#include "mm_allocation.h"
#include "profiling.h"
#include "spm_allocation.h"
