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
