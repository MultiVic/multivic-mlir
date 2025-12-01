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

void load_memref_desc_weights(unsigned char *base_ptr, TensorInfo *tensor_info, size_t num_tensors,
                              MemRefDescriptor **memref_desc)
{
    *memref_desc = (MemRefDescriptor *)malloc(num_tensors * sizeof(MemRefDescriptor));
    for (size_t i = 0; i < num_tensors; i++)
    {
        (*memref_desc)[i].allocatedPtr = base_ptr + tensor_info[i].offset;
        (*memref_desc)[i].alignedPtr = (*memref_desc)[i].allocatedPtr; // Assuming no alignment offset
        (*memref_desc)[i].offset = 0;

        // TODO Assuming 4D tensors for now
        for (size_t d = 0; d < 4; d++)
        {
            (*memref_desc)[i].sizes[d] = tensor_info[i].shape[d];
        }

        // Compute strides, assume row-major order
        // TODO Assuming 4D tensors
        (*memref_desc)[i].strides[3] = 1;
        for (int d = 2; d >= 0; d--)
        {
            (*memref_desc)[i].strides[d] = (*memref_desc)[i].sizes[d + 1] * (*memref_desc)[i].strides[d + 1];
        }
    }
}
