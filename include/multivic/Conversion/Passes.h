#pragma once
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "multivic/Dialect/MultiVicDialect.h"

namespace mlir::multivic
{
#define GEN_PASS_DECL
#include "multivic/Conversion/Passes.h.inc"

std::unique_ptr<Pass> createConvertMultiVicToLLVMPass();

void registerMultivicConversionPasses();

} // namespace mlir::multivic
