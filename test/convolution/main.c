#include "conv_op_manifest.h"
#include "mvm_runtime.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

int main()
{
    printf("Host program: Starting...\n");

    size_t *input_shape = input_shapes[0];
    size_t *output_shape = output_shapes[0];

    // Allocate input and output buffers
    // TODO Just assuming float for now; in practice, use the dtype from the manifest.
    float *input_data = NULL, *output_data = NULL;
    allocate_buffer(&input_data, input_shape, 4);
    allocate_buffer(&output_data, output_shape, 4);

    // Initialize input data (assumes input shape of {1,1,32,32})
    for (int64_t i = 0; i < 1024; ++i)
    {
        input_data[i] = (float)i;
    }

    MemRefDescriptor input_desc = {.allocatedPtr = input_data,
                                   .alignedPtr = input_data,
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

    printf("Host program: Calling compiled function ...\n");
    _mlir_ciface_model(&input_desc, &output_desc);
    printf("Host program: Compiled function returned.\n");

    // Verify results (Check first non-padding related output element)
    printf("Result at output[0,0,0,0]: %f\n", output_data[0]);

    free(input_data);
    free(output_data);

    return 0;
}
