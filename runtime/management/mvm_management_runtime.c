#include "mvm_management_runtime.h"
#include "uart.h"
#include <stddef.h>

void allocate_buffer(void **buffer, size_t *shape, size_t num_dims, size_t element_size)
{
    size_t total_size = 1;
    for (size_t i = 0; i < num_dims; i++)
    {
        total_size *= shape[i];
    }
    *buffer = malloc(total_size * element_size);
}
