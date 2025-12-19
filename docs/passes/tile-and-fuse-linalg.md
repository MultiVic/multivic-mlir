# TileAndFuseLinalg Pass
Performs tiling and fusion of Linalg operations for the execution on a multicore target.

Currently the tiling is done by splitting the first non-trivial parallel loop of the Linalg operation by the number of available cores. Tiling is currently onyly supported if the number of iterations of the first non-trivial parallel loop is divisible by the number of available cores.
The fusion is done greedily by fusing producers into consumers when possible. 

For each tile the pass generates a linalg.generic operation that computes the tile. The linalg operation is annotated with a `multivic.worker_core_id` attribute that indicates which core is responsible for executing the tile.
This pass generates a lot of duplicated code since each tile is represented by a separate linalg.generic operation. The following outline pass checks for identical operations and only generated unique kernel functions.
