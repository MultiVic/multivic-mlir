#pragma once
#include <stddef.h>

// A struct to describe a single weight tensor in the binary blob.
typedef struct
{
    const char *name;  // The name of the tensor (e.g., "conv.weight")
    const char *dtype; // C data type of the tensor (e.g., "float")
    size_t offset;     // Byte offset from the start of the binary blob
    size_t size_bytes; // Total size of the tensor in bytes
    int num_dims;      // The number of dimensions (rank of the tensor)
    size_t shape[4];   // The shape of the tensor
} TensorInfo;

typedef struct
{
    void *allocatedPtr;
    void *alignedPtr;
    size_t offset;
    size_t sizes[4];
    size_t strides[4];
} MemRefDescriptor;

void allocate_buffer(float **buffer, size_t *shape, size_t num_dims);
void load_memref_desc_weights(unsigned char *base_ptr, TensorInfo *tensor_info, size_t num_tensors,
                              MemRefDescriptor **memref_desc);
