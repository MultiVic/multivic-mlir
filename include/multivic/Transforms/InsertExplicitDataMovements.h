#pragma once
#include "mlir/Pass/Pass.h"

namespace mlir
{
namespace multivic
{

std::unique_ptr<Pass> createInsertExplicitDataMovementsPass();
}
} // namespace mlir
