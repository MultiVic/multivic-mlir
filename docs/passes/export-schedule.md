# ExportSchedule Pass
Extracts the schedule of kernel executions, DMA transfers and management core computations as a DAG and exports it into a JSON file. 
The operation blocks which form a node in the DAG are bounded by worker kernel launch operations and wait operations. The edges in the DAG represent the execution order of these operations. Kernel launch operations split the execution in parallel branches, while wait operations join parallel branches.

Each node contains an ID, the core it is executed on, the type of node and a list of nodes which are the direct predecessors in the graph.
For management compute and kernel computations a snippet file is linked. For DMA transfers the shape and data type are included in the JSON file, which can be used to estimate the transfer time.
