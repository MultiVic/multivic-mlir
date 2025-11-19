#pragma once
#include "mlir/Pass/Pass.h"

namespace mlir
{
namespace multivic
{

std::unique_ptr<Pass> createMarkWorkerCoreComputationsPass();
std::unique_ptr<Pass> createOutlineWorkerCoreComputationsPass();

} // namespace multivic
} // namespace mlir
