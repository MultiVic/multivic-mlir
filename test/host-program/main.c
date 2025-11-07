#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

struct MemRefDescriptor4D
{
    void *allocatedPtr;
    void *alignedPtr;
    int64_t offset;
    int64_t sizes[4];
    int64_t strides[4];
};

// Declare the function signature from the compiled MLIR object file.
extern struct MemRefDescriptor4D add(
    // First MemRef
    void *input1_allocatedPtr, void *input1_alignedPtr, int64_t input1_offset, int64_t input1_size0,
    int64_t input1_size1, int64_t input1_size2, int64_t input1_size3, int64_t input1_stride0, int64_t input1_stride1,
    int64_t input1_stride2, int64_t input1_stride3,
    // Second MemRef
    void *input2_allocatedPtr, void *input2_alignedPtr, int64_t input2_offset, int64_t input2_size0,
    int64_t input2_size1, int64_t input2_size2, int64_t input2_size3, int64_t input2_stride0, int64_t input2_stride1,
    int64_t input2_stride2, int64_t input2_stride3);

int main()
{
    printf("Host program: Starting...\n");

    int64_t shape[] = {1, 3, 32, 32};
    int64_t num_elements = shape[0] * shape[1] * shape[2] * shape[3];

    float *input_data1 = (float *)malloc(num_elements * sizeof(float));
    float *input_data2 = (float *)malloc(num_elements * sizeof(float));

    // Initialize input data
    for (int64_t i = 0; i < num_elements; ++i)
    {
        input_data1[i] = (float)i;
        input_data2[i] = (float)(i * 2);
    }

    // Create MemRef descriptors
    struct MemRefDescriptor4D input1_desc = {
        .allocatedPtr = input_data1,
        .alignedPtr = input_data1,
        .offset = 0,
        .sizes = {shape[0], shape[1], shape[2], shape[3]},
        .strides = {shape[1] * shape[2] * shape[3], shape[2] * shape[3], shape[3], 1}};

    struct MemRefDescriptor4D input2_desc = {
        .allocatedPtr = input_data2,
        .alignedPtr = input_data2,
        .offset = 0,
        .sizes = {shape[0], shape[1], shape[2], shape[3]},
        .strides = {shape[1] * shape[2] * shape[3], shape[2] * shape[3], shape[3], 1}};

    printf("Host program: Calling compiled function 'add'...\n");
    struct MemRefDescriptor4D output_desc =
        add(input1_desc.allocatedPtr, input1_desc.alignedPtr, input1_desc.offset, input1_desc.sizes[0],
            input1_desc.sizes[1], input1_desc.sizes[2], input1_desc.sizes[3], input1_desc.strides[0],
            input1_desc.strides[1], input1_desc.strides[2], input1_desc.strides[3], input2_desc.allocatedPtr,
            input2_desc.alignedPtr, input2_desc.offset, input2_desc.sizes[0], input2_desc.sizes[1],
            input2_desc.sizes[2], input2_desc.sizes[3], input2_desc.strides[0], input2_desc.strides[1],
            input2_desc.strides[2], input2_desc.strides[3]);
    float *output_data = (float *)output_desc.alignedPtr;

    printf("Host program: Compiled function returned.\n");

    // Verify results
    printf("A[0,0,0,1] + B[0,0,0,1] = %f + %f = %f\n", input_data1[1], input_data2[1], output_data[1]);
    int errors = 0;
    for (int64_t i = 0; i < num_elements; ++i)
    {
        float expected = input_data1[i] + input_data2[i];
        if (output_data[i] != expected)
        {
            errors++;
        }
    }

    if (errors == 0)
    {
        printf("Host program: All results are correct!\n");
    }
    else
    {
        printf("Host program: Found %d incorrect results!\n", errors);
    }

    free(input_data1);
    free(input_data2);
    free(output_desc.allocatedPtr);

    return 0;
}
