#include "multivic/Transforms/Passes.h"
#include "mlir/Pass/Pass.h"

namespace mlir::multivic::transforms
{
#define GEN_PASS_REGISTRATION
#include "multivic/Transforms/Passes.h.inc"
} // namespace mlir::multivic::transforms

namespace mlir::multivic
{
void registerMultivicTransformsPasses()
{
    transforms::registerPasses();
}
} // namespace mlir::multivic
