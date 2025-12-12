# ClusterWorkerOps Pass
Iterates over operations marked for execution on worker cores and groups them into clusters.

Currently we cluster greedy by grouping consecutive operations that are marked for worker core execution. 

Each cluster is assigned a unique `multivic.cluster_id` attribute, which is used in later passes to identify and outline these clusters into separate kernel functions.

Glue operations like `arith.constant` and `tensor.empty` that are used between two worker core operations are not annotated with the cluster_id but considered part of the cluster.
