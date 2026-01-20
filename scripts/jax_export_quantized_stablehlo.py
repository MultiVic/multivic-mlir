import jax
import jax.numpy as jnp
from jax import export
import argparse
import numpy as np

def make_quantized_conv_model_with_constants():
    # --- 1. Prepare Weights & Quantization Constants ---
    # In a real scenario, these come from your training/calibration process.
    
    # Shapes
    input_shape = (1, 1, 32, 32)   # NCHW
    weight_shape = (1, 1, 3, 3)    # OIHW (8 output channels)
    
    # Initialize Weights (int8)
    # We use numpy first, then convert to jnp to "freeze" them
    np_weights = np.ones(weight_shape).astype(np.int8)
    np_weights = np_weights * 63  # Scale to int8 range
    frozen_weights = jnp.array(np_weights)
    
    # Initialize Bias (int32) - Bias usually has higher precision
    np_bias = np.ones((1,)).astype(np.int32)
    frozen_bias = jnp.array(np_bias)

    # Quantization Params (Fixed Point)
    # Scalar values for per-tensor quantization
    frozen_multiplier = jnp.array(18943, dtype=jnp.int32) # Example fixed-point scaler
    frozen_shift = jnp.array(23, dtype=jnp.int32)          # Example bit shift
    frozen_zp = jnp.array(-128, dtype=jnp.int32)           # Output zero point

    # --- 2. Define the Model Function ---
    # Notice: The function only takes 'activations'. 
    # Everything else is captured from the scope above, becoming constants.
    
    def model_fn(activations):
        # A. Convolution (int8 input/weights -> int32 accumulator)
        conv_res = jax.lax.conv_general_dilated(
            activations,     
            frozen_weights,   # <--- Baked in constant
            window_strides=(1, 1),
            padding='SAME', 
            dimension_numbers=('NCHW', 'OIHW', 'NCHW'),
            preferred_element_type=jnp.int32
        )
        
        # B. Add Bias (int32)
        # We need to broadcast bias (shape [1]) to [1, 1, 32, 32]
        bias_broadcast = frozen_bias.reshape(1, 1, 1, 1)
        acc = jax.lax.add(conv_res, bias_broadcast)

        # C. Requantize (Fixed Point Arithmetic)
        
        # 1. Cast to int64 for scaling
        acc_64 = acc.astype(jnp.int64)
        mult_64 = frozen_multiplier.astype(jnp.int64)
        
        # 2. Multiply (Fixed Point Scale)
        scaled = jax.lax.mul(acc_64, mult_64)
        
        # 3. Bit Shift (Fixed Point Divide)
        # Note: We must cast shift to int64 to match operands in StableHLO
        shifted = jax.lax.shift_right_arithmetic(scaled, frozen_shift.astype(jnp.int64))
        
        # 4. Add Zero Point
        zp_64 = frozen_zp.astype(jnp.int64)
        result_with_zp = jax.lax.add(shifted, zp_64)
        
        # 5. Clamp [-128, 127]
        clamped = jax.lax.clamp(
            jnp.int64(-128), 
            result_with_zp, 
            jnp.int64(127)
        )
        
        # 6. Final Cast to int8
        return clamped.astype(jnp.int8)

    return model_fn, input_shape

def main(args):
    sample_input = np.arange(1*1*32*32, dtype=np.int8).reshape(1, 1, 32, 32)

    model, in_shape = make_quantized_conv_model_with_constants()

    sample_output = model(jnp.array(sample_input))
    print("Sample input:", sample_input)
    print("Sample output first 10 values:", sample_output[0,0,0,:10])  # Print first 10 values of first row

    input_signature = jax.ShapeDtypeStruct(shape=in_shape, dtype=jnp.int8)

    # --- Export ---
    print("Exporting Quantized Block to StableHLO...")
    
    exported = export.export(jax.jit(model))(input_signature)

    # --- Print Result ---
    mlir_code = str(exported.mlir_module())
    
    with open(args.output_prefix + "_stablehlo.mlir", "w") as f:
        f.write(mlir_code)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export Quantized StableHLO Module")
    parser.add_argument("--output_prefix", type=str, required=True, help="Prefix for the output StableHLO file.")
    
    args = parser.parse_args()
    main(args)
