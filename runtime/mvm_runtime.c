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
    *buffer = (float *)malloc(total_size * sizeof(float));
}
