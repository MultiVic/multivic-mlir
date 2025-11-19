#pragma once
#include "mlir/Pass/Pass.h"

namespace mlir
{
namespace mvm
{

std::unique_ptr<Pass> createMarkWorkerCoreComputationsPass();
std::unique_ptr<Pass> createOutlineWorkerCoreComputationsPass();

} // namespace mvm
} // namespace mlir
