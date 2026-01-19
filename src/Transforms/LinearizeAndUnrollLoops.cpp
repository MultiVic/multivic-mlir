#include "multivic/Transforms/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"

namespace mlir::multivic
{
#define GEN_PASS_DEF_LINEARIZEANDUNROLLLOOPS
#include "multivic/Transforms/Passes.h.inc"
} // namespace mlir::multivic

using namespace mlir;

namespace
{
struct LinearizeAndUnrollLoopsPass : public multivic::impl::LinearizeAndUnrollLoopsBase<LinearizeAndUnrollLoopsPass>
{
    using Base = multivic::impl::LinearizeAndUnrollLoopsBase<LinearizeAndUnrollLoopsPass>;
    using Base::Base;

    void linearizeAndUnroll(scf::ForallOp forallOp)
    {
        OpBuilder builder(forallOp);
        Location loc = forallOp.getLoc();

        // TODO For simplicity we assume a 2D loop here
        if (forallOp.getRank() != 2)
            return;

        int y_lb = getConstantIntValue(forallOp.getMixedLowerBound()[0]).value_or(0);
        int x_lb = getConstantIntValue(forallOp.getMixedLowerBound()[1]).value_or(0);
        int y_ub = getConstantIntValue(forallOp.getMixedUpperBound()[0]).value_or(0);
        int x_ub = getConstantIntValue(forallOp.getMixedUpperBound()[1]).value_or(0);
        int y_step = getConstantIntValue(forallOp.getMixedStep()[0]).value_or(1);
        int x_step = getConstantIntValue(forallOp.getMixedStep()[1]).value_or(1);

        int grid_h = (y_ub - y_lb) / y_step;
        int grid_w = (x_ub - x_lb) / x_step;
        int total_tiles = grid_h * grid_w;

        Value c0 = builder.create<arith::ConstantIndexOp>(loc, 0);
        Value cTotal = builder.create<arith::ConstantIndexOp>(loc, total_tiles);
        Value cUnrollStep = builder.create<arith::ConstantIndexOp>(loc, numCores);
        Value cGridW = builder.create<arith::ConstantIndexOp>(loc, grid_w);
        Value cStepY = builder.create<arith::ConstantIndexOp>(loc, y_step);
        Value cStepX = builder.create<arith::ConstantIndexOp>(loc, x_step);

        SmallVector<Value> initArgs(forallOp.getOutputs().begin(), forallOp.getOutputs().end());

        auto linearLoop = builder.create<scf::ForOp>(loc, c0, cTotal, cUnrollStep, initArgs);

        // Build the unrolled body
        builder.setInsertionPointToStart(linearLoop.getBody());

        SmallVector<Value> currentAccs(linearLoop.getRegionIterArgs().begin(), linearLoop.getRegionIterArgs().end());
        Value mainIv = linearLoop.getInductionVar();

        for (int i = 0; i < numCores; ++i)
        {
            // Calculate linear index
            Value offset = builder.create<arith::ConstantIndexOp>(loc, i);
            Value linearIdx = builder.create<arith::AddIOp>(loc, mainIv, offset);

            // Check if within bounds
            Value cond = builder.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ult, linearIdx, cTotal);

            SmallVector<Type> accTypes;
            for (auto v : currentAccs)
                accTypes.push_back(v.getType());

            auto ifOp = builder.create<scf::IfOp>(loc, accTypes, cond, true);

            // Then block: valid tile
            builder.setInsertionPointToStart(&ifOp.getThenRegion().front());

            // Delinearize to get original IVs
            Value row = builder.create<arith::DivUIOp>(loc, linearIdx, cGridW);
            Value col = builder.create<arith::RemUIOp>(loc, linearIdx, cGridW);
            Value y = builder.create<arith::MulIOp>(loc, row, cStepY);
            Value x = builder.create<arith::MulIOp>(loc, col, cStepX);

            // Clone Body
            IRMapping mapping;
            mapping.map(forallOp.getBody()->getArgument(0), y);
            mapping.map(forallOp.getBody()->getArgument(1), x);

            // Map original shared_outs block args to current IfOp block args (accumulators)
            // forall args: [IVs..., SharedOuts...]
            int numIVs = forallOp.getRank();
            for (auto [idx, acc] : llvm::enumerate(currentAccs))
            {
                mapping.map(forallOp.getBody()->getArgument(numIVs + idx), acc);
            }

            // Clone operations in the body without terminator
            for (Operation &op : forallOp.getBody()->without_terminator())
            {
                Operation *clonedOp = builder.clone(op, mapping);

                if (auto callOp = dyn_cast<func::CallOp>(clonedOp))
                {
                    // Look up the callee in the module symbol table
                    ModuleOp module = getOperation();
                    auto calleeFunc = module.lookupSymbol<func::FuncOp>(callOp.getCallee());

                    // Check if the callee exists and has the required attribute
                    if (calleeFunc && calleeFunc->hasAttr("multivic.worker_kernel"))
                    {
                        callOp->setAttr("multivic.worker_core_id", builder.getI64IntegerAttr(i));
                    }
                }
            }

            // Handle Terminator (scf.in_parallel)
            // The insert operations are inside the terminator.
            auto terminator = cast<scf::InParallelOp>(forallOp.getBody()->getTerminator());

            // We need to track the updated accumulators to yield them
            SmallVector<Value> yieldOperands = currentAccs;

            for (Operation &op : terminator.getRegion().front())
            {
                if (auto parInsert = dyn_cast<tensor::ParallelInsertSliceOp>(op))
                {
                    // Identify which output this insert targets
                    // The 'dest' of ParallelInsertSlice is the block argument corresponding to the output
                    Value originalDest = parInsert.getDest();
                    Value mappedDest = mapping.lookup(originalDest);

                    // Find which yieldOperand this corresponds to
                    // (Simple linear search is fine for small num outputs)
                    int outIdx = -1;
                    for (auto [idx, acc] : llvm::enumerate(currentAccs))
                    {
                        if (mappedDest == acc)
                        {
                            outIdx = idx;
                            break;
                        }
                    }

                    if (outIdx != -1)
                    {
                        // Create standard InsertSlice
                        Value source = mapping.lookup(parInsert.getSource());

                        // Remap dynamic offsets/sizes/strides
                        auto remap = [&](OpFoldResult ofr) -> OpFoldResult {
                            if (auto v = ofr.dyn_cast<Value>())
                                return mapping.lookup(v);
                            return ofr;
                        };

                        SmallVector<OpFoldResult> offsets, sizes, strides;
                        for (auto o : parInsert.getMixedOffsets())
                            offsets.push_back(remap(o));
                        for (auto s : parInsert.getMixedSizes())
                            sizes.push_back(remap(s));
                        for (auto s : parInsert.getMixedStrides())
                            strides.push_back(remap(s));

                        // Note: We insert into the *current state* of that accumulator.
                        // If multiple inserts target the same tensor in one tile (rare),
                        // this relies on yieldOperands being updated.
                        Value inserted = builder.create<tensor::InsertSliceOp>(loc, source, yieldOperands[outIdx],
                                                                               offsets, sizes, strides);

                        yieldOperands[outIdx] = inserted;
                    }
                }
            }
            builder.create<scf::YieldOp>(loc, yieldOperands);

            // Else block: (out of bounds)
            builder.setInsertionPointToStart(&ifOp.getElseRegion().front());
            builder.create<scf::YieldOp>(loc, currentAccs);

            // Update accumulator for netx unroll step
            builder.setInsertionPointAfter(ifOp);
            currentAccs = ifOp.getResults();
        }

        // Yield final result of the loop
        builder.create<scf::YieldOp>(loc, currentAccs);

        // Replace original
        forallOp.replaceAllUsesWith(linearLoop.getResults());
        forallOp.erase();
    }

    void runOnOperation() override
    {
        ModuleOp module = getOperation();
        module.walk([&](scf::ForallOp forallOp) { linearizeAndUnroll(forallOp); });
    }
};
} // namespace

std::unique_ptr<Pass> mlir::multivic::createLinearizeAndUnrollLoopsPass()
{
    return std::make_unique<LinearizeAndUnrollLoopsPass>();
}
