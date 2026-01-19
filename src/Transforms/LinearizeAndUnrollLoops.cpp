#include "multivic/Dialect/MultiVicDialect.h"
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

        // ---------------------------------------------------------
        // PHASE 1: LAUNCH KERNELS (Alloc, CopyIn, Call)
        // ---------------------------------------------------------
        // We capture the "results" of the calls here.
        // Even though these are Tensors, we treat them as "futures" conceptually.
        SmallVector<Value> launchResults;

        // We also need to know which 'If' op produced which result to handle the Else case correctly
        // But simply: If the tile is invalid, we return a "Dummy" value.
        // Note: For Tensors, we need a valid value. We can use 'currentAccs' (or a slice of it)
        // but since we don't insert in Phase 1, we just need *some* value of the correct type.
        // We will pass the call results (from the kernel).

        for (int i = 0; i < numCores; ++i)
        {
            Value offset = builder.create<arith::ConstantIndexOp>(loc, i);
            Value linearIdx = builder.create<arith::AddIOp>(loc, mainIv, offset);
            Value cond = builder.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ult, linearIdx, cTotal);

            // Determine Result Types (The kernel returns the computed tile)
            // We need to look at the 'forall' body to see what the kernel returns.
            // Assumption: The terminator ParallelInsertSlice source tells us the type.
            SmallVector<Type> resultTypes;
            auto terminator = cast<scf::InParallelOp>(forallOp.getBody()->getTerminator());
            for (Operation &op : terminator.getRegion().front())
            {
                if (auto parInsert = dyn_cast<tensor::ParallelInsertSliceOp>(op))
                {
                    resultTypes.push_back(parInsert.getSource().getType());
                }
            }

            auto ifOp = builder.create<scf::IfOp>(loc, resultTypes, cond, true);

            // --- THEN (Launch) ---
            builder.setInsertionPointToStart(&ifOp.getThenRegion().front());

            Value row = builder.create<arith::DivUIOp>(loc, linearIdx, cGridW);
            Value col = builder.create<arith::RemUIOp>(loc, linearIdx, cGridW);
            Value y = builder.create<arith::MulIOp>(loc, row, cStepY);
            Value x = builder.create<arith::MulIOp>(loc, col, cStepX);

            IRMapping mapping;
            mapping.map(forallOp.getBody()->getArgument(0), y);
            mapping.map(forallOp.getBody()->getArgument(1), x);

            // Map shared_outs to currentAccs (needed if kernel uses them as input)
            int numIVs = forallOp.getRank();
            for (auto [idx, acc] : llvm::enumerate(currentAccs))
            {
                mapping.map(forallOp.getBody()->getArgument(numIVs + idx), acc);
            }

            SmallVector<Value> callResults;
            for (Operation &op : forallOp.getBody()->without_terminator())
            {
                Operation *cloned = builder.clone(op, mapping);

                // TAGGING: Mark the kernel call
                if (auto callOp = dyn_cast<func::CallOp>(cloned))
                {
                    ModuleOp module = getOperation();
                    auto calleeFunc = module.lookupSymbol<func::FuncOp>(callOp.getCallee());
                    if (calleeFunc && calleeFunc->hasAttr("multivic.worker_kernel"))
                    {
                        callOp->setAttr("multivic.worker_core_id", builder.getI64IntegerAttr(i));
                        callOp->setAttr("multivic.split_id", builder.getI64IntegerAttr(i));
                        // Collect results of the kernel call
                        for (auto res : callOp.getResults())
                            callResults.push_back(res);
                    }
                }
            }
            // Yield the KERNEL RESULTS (The computed tiles)
            builder.create<scf::YieldOp>(loc, callResults);

            // --- ELSE (Dummy) ---
            builder.setInsertionPointToStart(&ifOp.getElseRegion().front());

            // We need to yield *dummy* values of the correct type because this branch runs
            // when the tile is out of bounds. The subsequent Sync phase will check bounds again
            // and ignore this value.
            SmallVector<Value> dummies;
            for (Type t : resultTypes)
            {
                // Create undefined/empty tensor as placeholder
                Value undef = builder.create<tensor::EmptyOp>(loc, cast<RankedTensorType>(t).getShape(),
                                                              cast<RankedTensorType>(t).getElementType());
                dummies.push_back(undef);
            }
            builder.create<scf::YieldOp>(loc, dummies);

            // Store results for Phase 2
            builder.setInsertionPointAfter(ifOp);
            for (auto res : ifOp.getResults())
                launchResults.push_back(res);
        }

        // ---------------------------------------------------------
        // PHASE 2: SYNCHRONIZE & UPDATE (Wait, CopyOut, Insert)
        // ---------------------------------------------------------

        // We use a separate iterator for the flat list of launchResults
        int resIdx = 0;

        for (int i = 0; i < numCores; ++i)
        {
            Value offset = builder.create<arith::ConstantIndexOp>(loc, i);
            Value linearIdx = builder.create<arith::AddIOp>(loc, mainIv, offset);
            Value cond = builder.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ult, linearIdx, cTotal);

            // Types match Accumulators
            SmallVector<Type> accTypes;
            for (auto v : currentAccs)
                accTypes.push_back(v.getType());

            auto ifOp = builder.create<scf::IfOp>(loc, accTypes, cond, true);

            // --- THEN (Sync) ---
            builder.setInsertionPointToStart(&ifOp.getThenRegion().front());

            // Re-calculate coords (needed for insert_slice offsets)
            Value row = builder.create<arith::DivUIOp>(loc, linearIdx, cGridW);
            Value col = builder.create<arith::RemUIOp>(loc, linearIdx, cGridW);
            Value y = builder.create<arith::MulIOp>(loc, row, cStepY);
            Value x = builder.create<arith::MulIOp>(loc, col, cStepX);

            IRMapping mapping;
            // We only need IVs for calculating offsets now
            mapping.map(forallOp.getBody()->getArgument(0), y);
            mapping.map(forallOp.getBody()->getArgument(1), x);

            SmallVector<Value> yieldOperands = currentAccs;
            auto terminator = cast<scf::InParallelOp>(forallOp.getBody()->getTerminator());

            int callResCount = 0; // Local counter for this core's results

            for (Operation &op : terminator.getRegion().front())
            {
                if (auto parInsert = dyn_cast<tensor::ParallelInsertSliceOp>(op))
                {
                    Value originalDest = parInsert.getDest();

                    // IMPORTANT: Map original shared_out arg to the CORRECT current accumulator
                    // The mapping needs to point to the currentAccs value we are updating
                    Value mappedDest;
                    int numIVs = forallOp.getRank();
                    for (auto [argIdx, arg] : llvm::enumerate(forallOp.getBody()->getArguments().drop_front(numIVs)))
                    {
                        if (arg == originalDest)
                        {
                            mappedDest = currentAccs[argIdx];
                            break;
                        }
                    }

                    int outIdx = -1;
                    for (auto [idx, val] : llvm::enumerate(currentAccs))
                    {
                        if (mappedDest == val)
                        {
                            outIdx = idx;
                            break;
                        }
                    }

                    if (outIdx != -1)
                    {
                        // SOURCE is the result from Phase 1
                        // launchResults acts as a flat buffer.
                        // For core 'i', its results start at 'resIdx'.
                        Value source = launchResults[resIdx + callResCount];
                        callResCount++;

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

                        // Wait for core 'i' to finish before copying its tile back.
                        builder.create<multivic::WaitWorkerOp>(loc, builder.getI64IntegerAttr(i));

                        Value inserted = builder.create<tensor::InsertSliceOp>(loc, source, yieldOperands[outIdx],
                                                                               offsets, sizes, strides);

                        yieldOperands[outIdx] = inserted;
                    }
                }
            }

            // Advance the flat index for the next core
            resIdx += callResCount;

            builder.create<scf::YieldOp>(loc, yieldOperands);

            // --- ELSE (Pass Through) ---
            builder.setInsertionPointToStart(&ifOp.getElseRegion().front());
            builder.create<scf::YieldOp>(loc, currentAccs);

            builder.setInsertionPointAfter(ifOp);
            currentAccs = ifOp.getResults();
        }

        builder.create<scf::YieldOp>(loc, currentAccs);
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
