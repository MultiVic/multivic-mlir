#include "add_op_manifest.h"
#include "mvm_runtime.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

int main()
{
    printf("Host program: Starting...\n");

    size_t *input_shape = input_shapes[0];
    size_t *output_shape = output_shapes[0];

    float *input_data1 = NULL;
    float *input_data2 = NULL;
    float *output_data = NULL;

    allocate_buffer(&input_data1, input_shape, 4);
    allocate_buffer(&input_data2, input_shape, 4);
    allocate_buffer(&output_data, output_shape, 4);

    size_t num_elements = input_shape[0] * input_shape[1] * input_shape[2] * input_shape[3];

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
                                    .sizes = {input_shape[0], input_shape[1], input_shape[2], input_shape[3]},
                                    .strides = {input_shape[1] * input_shape[2] * input_shape[3],
                                                input_shape[2] * input_shape[3], input_shape[3], 1}};

    MemRefDescriptor input2_desc = {.allocatedPtr = input_data2,
                                    .alignedPtr = input_data2,
                                    .offset = 0,
                                    .sizes = {input_shape[0], input_shape[1], input_shape[2], input_shape[3]},
                                    .strides = {input_shape[1] * input_shape[2] * input_shape[3],
                                                input_shape[2] * input_shape[3], input_shape[3], 1}};

    MemRefDescriptor output_desc = {.allocatedPtr = output_data,
                                    .alignedPtr = output_data,
                                    .offset = 0,
                                    .sizes = {output_shape[0], output_shape[1], output_shape[2], output_shape[3]},
                                    .strides = {output_shape[1] * output_shape[2] * output_shape[3],
                                                output_shape[2] * output_shape[3], output_shape[3], 1}};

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
