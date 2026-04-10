# LinearizeAndUnrollLoops Pass
The tiled IR might contain nested loops over the tiles in multiple dimensions. These are linearized into a single loop and then unrolled fully.
Unrolling the loops allows the bubble-up pass to work correctly on all kernel calls, and enables further optimizations like SPM buffer reuse across different tiles. But it also increases the compile-time of all following passes, which need to operate on a much larger IR. The resulting code size might also increase.

After unrolling, the worker core ids are assigned to the kernel calls in a round-robin fashion. The worker core id is annotated as an attribute to the kernel call.
