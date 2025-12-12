#include "multivic/Analysis/Passes.h"
#include "mlir/Pass/Pass.h"

namespace mlir::multivic::analysis
{
#define GEN_PASS_REGISTRATION
#include "multivic/Analysis/Passes.h.inc"
} // namespace mlir::multivic::analysis

namespace mlir::multivic
{
void registerMultivicAnalysisPasses()
{
    analysis::registerPasses();
}
} // namespace mlir::multivic
