#pragma once
#include "mlir/Pass/Pass.h"

#include "mlir/IR/BuiltinOps.h"

namespace mlir::multivic
{
#define GEN_PASS_DECL
#include "multivic/Analysis/Passes.h.inc"

std::unique_ptr<Pass> createInferKernelAccessAttributesPass();
std::unique_ptr<Pass> createClusterWorkerOpsPass();

void registerMultivicAnalysisPasses();

} // namespace mlir::multivic
