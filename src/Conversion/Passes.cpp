#include "multivic/Conversion/Passes.h"
#include "mlir/Pass/Pass.h"

#define GEN_PASS_REGISTRATION
#include "multivic/Conversion/Passes.h.inc"

namespace mlir::multivic
{
void registerMultivicConversionPasses()
{
    registerPasses();
}
} // namespace mlir::multivic
