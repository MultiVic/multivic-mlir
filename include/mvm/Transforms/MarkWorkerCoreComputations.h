#pragma once
#include "mlir/Pass/Pass.h"

namespace mlir
{
namespace mvm
{

std::unique_ptr<Pass> createMarkWorkerCoreComputationsPass();

} // namespace mvm
} // namespace mlir
