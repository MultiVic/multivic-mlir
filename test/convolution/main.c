#include "conv_op_manifest.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

struct MemRefDescriptor4D
{
    void *allocatedPtr;
    void *alignedPtr;
    size_t offset;
    size_t sizes[4];
    size_t strides[4];
};

// Declare the function signature from the compiled MLIR object file.
extern void _mlir_ciface_model(struct MemRefDescriptor4D *conv_weights, struct MemRefDescriptor4D *conv_bias,
                               struct MemRefDescriptor4D *input, struct MemRefDescriptor4D *output);

extern unsigned char __weights_start[];
unsigned char *base_weight_ptr = __weights_start;

int main()
{
    printf("Host program: Starting...\n");

    uint32_t num_elements_input = 1;
    uint32_t num_elements_output = 1;
    for (int i = 0; i < MAX_DIMS; i++)
    {
        num_elements_input *= input_shape[i];
        num_elements_output *= output_shape[i];
    }

    // Allocate input and output buffers
    // TODO Just assuming float for now; in practice, use the dtype from the manifest.
    float *input_data = (float *)malloc(num_elements_input * sizeof(float));
    float *output_data = (float *)malloc(num_elements_output * sizeof(float));

    // // Initialize input data
    for (int64_t i = 0; i < num_elements_input; ++i)
    {
        input_data[i] = (float)i;
    }

    struct MemRefDescriptor4D conv_weights_desc = {
        .allocatedPtr = base_weight_ptr + model_tensors[1].offset,
        .alignedPtr = base_weight_ptr + model_tensors[1].offset,
        .offset = 0,
        .sizes = {model_tensors[1].shape[0], model_tensors[1].shape[1], model_tensors[1].shape[2],
                  model_tensors[1].shape[3]},
        .strides = {model_tensors[1].shape[1] * model_tensors[1].shape[2] * model_tensors[1].shape[3],
                    model_tensors[1].shape[2] * model_tensors[1].shape[3], model_tensors[1].shape[3], 1}};

    struct MemRefDescriptor4D conv_bias_desc = {.allocatedPtr = base_weight_ptr + model_tensors[0].offset,
                                                .alignedPtr = base_weight_ptr + model_tensors[0].offset,
                                                .offset = 0,
                                                .sizes = {model_tensors[0].shape[0], model_tensors[0].shape[1],
                                                          model_tensors[0].shape[2], model_tensors[0].shape[3]},
                                                .strides = {0, 0, 0, 0}}; // Bias is 1D, so strides are not used.

    struct MemRefDescriptor4D input_desc = {.allocatedPtr = input_data,
                                            .alignedPtr = input_data,
                                            .offset = 0,
                                            .sizes = {input_shape[0], input_shape[1], input_shape[2], input_shape[3]},
                                            .strides = {input_shape[1] * input_shape[2] * input_shape[3],
                                                        input_shape[2] * input_shape[3], input_shape[3], 1}};

    struct MemRefDescriptor4D output_desc = {
        .allocatedPtr = output_data,
        .alignedPtr = output_data,
        .offset = 0,
        .sizes = {output_shape[0], output_shape[1], output_shape[2], output_shape[3]},
        .strides = {output_shape[1] * output_shape[2] * output_shape[3], output_shape[2] * output_shape[3],
                    output_shape[3], 1}};

    printf("Host program: Calling compiled function ...\n");
    _mlir_ciface_model(&conv_weights_desc, &conv_bias_desc, &input_desc, &output_desc);
    printf("Host program: Compiled function returned.\n");

    // Verify results (Check first non-padding related output element)
    printf("Result at output[0,0,1,1]: %f\n", output_data[33]);

    free(input_data);
    free(output_data);

    return 0;
}
