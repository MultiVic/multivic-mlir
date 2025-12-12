#include "multivic/Conversion/Passes.h"
#include "mlir/Pass/Pass.h"

namespace mlir::multivic::conversion
{
#define GEN_PASS_REGISTRATION
#include "multivic/Conversion/Passes.h.inc"
} // namespace mlir::multivic::conversion

namespace mlir::multivic
{
void registerMultivicConversionPasses()
{
    conversion::registerPasses();
}
} // namespace mlir::multivic
