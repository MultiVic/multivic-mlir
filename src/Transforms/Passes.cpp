#include "multivic/Transforms/Passes.h"
#include "mlir/Pass/Pass.h"

#define GEN_PASS_REGISTRATION
#include "multivic/Transforms/Passes.h.inc"

namespace mlir::multivic
{

void registerMultivicTransformsPasses()
{
    registerPasses();
}

} // namespace mlir::multivic
