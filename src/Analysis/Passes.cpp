#include "multivic/Analysis/Passes.h"
#include "mlir/Pass/Pass.h"

#define GEN_PASS_REGISTRATION
#include "multivic/Analysis/Passes.h.inc"

namespace mlir::multivic
{
void registerMultivicAnalysisPasses()
{
    registerPasses();
}
} // namespace mlir::multivic
