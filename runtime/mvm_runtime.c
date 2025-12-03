#include "mvm_runtime.h"
#include <stddef.h>
#include <stdlib.h>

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

void *alloc_spm(size_t size_bytes)
{
    // TODO implement SPM allocation logic
    return NULL;
}

void free_spm(void *ptr)
{
    // TODO implement SPM deallocation logic
}
