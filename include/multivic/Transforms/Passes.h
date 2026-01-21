#pragma once
#include "mlir/Pass/Pass.h"
// These includes are REQUIRED because the generated base classes
// inherit from OperationPass<FuncOp>, etc.
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinOps.h" // For ModuleOp

namespace mlir::multivic
{
#define GEN_PASS_DECL
#include "multivic/Transforms/Passes.h.inc"

std::unique_ptr<Pass> createCustomBufferizationPass();
std::unique_ptr<Pass> createOutlineWorkerCoreComputationsPass();
std::unique_ptr<Pass> createLinearizeAndUnrollLoopsPass();
std::unique_ptr<Pass> createInsertExplicitDataMovementsPass();
std::unique_ptr<Pass> createSplitModulePass();

std::unique_ptr<Pass> createAssignKernelIDsPass();
std::unique_ptr<Pass> createTileAndFuseLinalgPass();
std::unique_ptr<Pass> createGenerateKernelWrappersPass();
std::unique_ptr<Pass> createLowerWorkerCallsToLaunchCommandsPass();

std::unique_ptr<Pass> createBubbleUpKernelCallsPass();
std::unique_ptr<Pass> createRemoveRedundantCopiesPass();
std::unique_ptr<Pass> createHoistTensorAllocationsPass();
std::unique_ptr<Pass> createDecomposeStridedCopiesPass();

std::unique_ptr<Pass> createInsertGem5ProfilingHooksPass();

void registerMultivicTransformsPasses();

} // namespace mlir::multivic
