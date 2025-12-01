#include "add_op_manifest.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

int main()
{
    printf("Host program: Starting...\n");

    int64_t shape[] = {1, 3, 32, 32};
    int64_t num_elements = shape[0] * shape[1] * shape[2] * shape[3];

    float *input_data1 = (float *)malloc(num_elements * sizeof(float));
    float *input_data2 = (float *)malloc(num_elements * sizeof(float));
    float *output_data = (float *)malloc(num_elements * sizeof(float));

    // Initialize input data
    for (int64_t i = 0; i < num_elements; ++i)
    {
        input_data1[i] = (float)i;
        input_data2[i] = (float)(i * 2);
    }

    // Create MemRef descriptors
    MemRefDescriptor input1_desc = {.allocatedPtr = input_data1,
                                    .alignedPtr = input_data1,
                                    .offset = 0,
                                    .sizes = {shape[0], shape[1], shape[2], shape[3]},
                                    .strides = {shape[1] * shape[2] * shape[3], shape[2] * shape[3], shape[3], 1}};

    MemRefDescriptor input2_desc = {.allocatedPtr = input_data2,
                                    .allocatedPtr = input_data2,
                                    .alignedPtr = input_data2,
                                    .offset = 0,
                                    .sizes = {shape[0], shape[1], shape[2], shape[3]},
                                    .strides = {shape[1] * shape[2] * shape[3], shape[2] * shape[3], shape[3], 1}};

    MemRefDescriptor output_desc = {.allocatedPtr = output_data,
                                    .alignedPtr = output_data,
                                    .offset = 0,
                                    .sizes = {shape[0], shape[1], shape[2], shape[3]},
                                    .strides = {shape[1] * shape[2] * shape[3], shape[2] * shape[3], shape[3], 1}};

    printf("Host program: Calling compiled function 'model'...\n");
    _mlir_ciface_model(&input1_desc, &input2_desc, &output_desc);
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
