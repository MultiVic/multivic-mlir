# InsertGem5ProfilingHooks Pass
Runs on llvm dialect. It inserts calls to m5_dump_stats. Currently before and after every kernel launch.
When executing the generated code in gem5, these calls will trigger gem5 to dump statistics at those points. This can be used to profile the execution time of certain sections of code.
