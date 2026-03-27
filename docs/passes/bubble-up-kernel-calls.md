# BubbleUpKernelCalls Pass
Finds kernel call slices consisting of a kernel call and its dependencies (SPM allocation, copy-in, casts, etc.) and moves the entire slice up the IR as far as possible without violating dependencies. Kernel calls can not be moved above other kernel calls on the running on the same core or above the calculation of their arguments.

The kernel completion fence, copy-out, and deallocation are not part of the slice and remain in place. This pass is useful to increase the distance between kernel calls and their copy-out operations, allowing for better overlapping of computation and communication.
