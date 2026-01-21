#include "multivic/Transforms/Passes.h"

#include "mlir/Dialect/Bufferization/Transforms/OneShotAnalysis.h"
#include "mlir/Dialect/Bufferization/Transforms/Transforms.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

namespace mlir::multivic
{
#define GEN_PASS_DEF_CUSTOMBUFFERIZATION
#include "multivic/Transforms/Passes.h.inc"
} // namespace mlir::multivic

using namespace mlir;

namespace
{
struct CustomBufferizationPass : public multivic::impl::CustomBufferizationBase<CustomBufferizationPass>
{
    using Base = multivic::impl::CustomBufferizationBase<CustomBufferizationPass>;
    using Base::Base;

    void runOnOperation() override
    {
        ModuleOp module = getOperation();

        bufferization::OneShotBufferizationOptions options;
        options.bufferizeFunctionBoundaries = true;
        options.allowReturnAllocsFromLoops = false;
        options.analysisHeuristic = bufferization::OneShotBufferizationOptions::AnalysisHeuristic::BottomUp;

        bufferization::BufferizationState bufferizeState;

        if (failed(bufferization::runOneShotBufferize(module, options, bufferizeState)))
        {
            signalPassFailure();
        }
    }
};
} // namespace

std::unique_ptr<Pass> mlir::multivic::createCustomBufferizationPass()
{
    return std::make_unique<CustomBufferizationPass>();
}
