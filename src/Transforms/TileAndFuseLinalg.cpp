#include "multivic/Transforms/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Utils/Utils.h"

// #include "mlir/Dialect/Linalg/IR/LinalgOps.h"

namespace mlir::multivic
{
#define GEN_PASS_DEF_TILEANDFUSELINALG
#include "multivic/Transforms/Passes.h.inc"
} // namespace mlir::multivic

using namespace mlir;

namespace
{
struct TileAndFuseLinalgPass : public multivic::impl::TileAndFuseLinalgBase<TileAndFuseLinalgPass>
{
    using Base = multivic::impl::TileAndFuseLinalgBase<TileAndFuseLinalgPass>;
    using Base::Base;

    void runOnOperation() override
    {
        func::FuncOp func = getOperation();
        MLIRContext *context = &getContext();
        OpBuilder builder(context);
        IRRewriter rewriter(builder);
        uint32_t numCores = this->numCores;

        // Identify the consumers to tile
        // Iterate in reverse order (tile the last op), if previous op is fused into it, it will be handled

        SmallVector<linalg::LinalgOp> opsToTile;
        func.walk([&](linalg::LinalgOp op) {
            // Only tile parallel generic ops
            if (isa<linalg::GenericOp>(op) && op.getNumLoops() > 0 &&
                op.getIteratorTypesArray()[0] == utils::IteratorType::parallel)
            {
                opsToTile.push_back(op);
            }
        });

        // Process in reverse to handle consumers first
        std::reverse(opsToTile.begin(), opsToTile.end());

        // Track ops we have already processed (tiled or fused into another tile)
        llvm::DenseSet<Operation *> processedOps;

        for (linalg::LinalgOp op : opsToTile)
        {
            if (processedOps.contains(op))
                continue;

            // Find suitable dimension to tile
            SmallVector<int64_t> loopRanges = op.getStaticLoopRanges();
            auto iteratorTypes = op.getIteratorTypesArray();

            SmallVector<int64_t> tileSizes(op.getNumLoops(), 0); // 0 means no tiling
            bool foundSplitDimension = false;

            for (uint64_t i = 0; i < op.getNumLoops(); ++i)
            {
                if (iteratorTypes[i] != utils::IteratorType::parallel)
                    continue;

                int64_t size = loopRanges[i];

                if (ShapedType::isDynamic(size))
                    continue;

                if (size >= numCores && (size % numCores == 0))
                {
                    // TODO Also handle "rest" tiles, when size is not divisible by numCores
                    tileSizes[i] = size / numCores;
                    foundSplitDimension = true;

                    // TODO We currently only tile one dimension
                    break;
                }
            }

            if (!foundSplitDimension)
                continue;

            // // Check static shape
            // auto outputType = cast<RankedTensorType>(op.getDpsInits()[0].getType());
            // if (!outputType.hasStaticShape())
            // {
            //     llvm::outs() << "DistributeToCoresPass: Skipping op due to dynamic shape.\n";
            //     continue;
            // }
            // int64_t totalSize = outputType.getDimSize(0);
            // if (totalSize % numCores != 0)
            // {
            //     llvm::outs() << "DistributeToCoresPass: Skipping op due to size not divisible by number of cores.\n";
            //     llvm::outs() << "  Total size: " << totalSize << ", Num cores: " << numCores << "\n";
            //     continue;
            // }
            // int64_t tileSize = totalSize / numCores;

            // Tile the consumer
            linalg::LinalgTilingOptions tilingOptions;
            tilingOptions.setLoopType(linalg::LinalgTilingLoopType::Loops);
            tilingOptions.setTileSizes(tileSizes);

            FailureOr<linalg::TiledLinalgOp> tiledResult = linalg::tileLinalgOp(rewriter, op, tilingOptions);

            if (failed(tiledResult))
                continue;

            // Replace original op
            rewriter.replaceOp(op, tiledResult->tensorResults);
            processedOps.insert(op);

            scf::ForOp loop = cast<scf::ForOp>(tiledResult->loops[0]);

            // Greedily fuse producers into the tile
            Operation *tiledOp = tiledResult->op;

            // Queue for greedy fusion
            SmallVector<Operation *> worklist;
            worklist.push_back(tiledOp);

            while (!worklist.empty())
            {
                Operation *currentOp = worklist.pop_back_val();

                // We only care about inputs for fusion
                for (OpOperand &operand : currentOp->getOpOperands())
                {
                    auto sliceOp = operand.get().getDefiningOp<tensor::ExtractSliceOp>();
                    if (!sliceOp)
                        continue;

                    Operation *producerOp = sliceOp.getSource().getDefiningOp();
                    if (!producerOp || !isa<linalg::LinalgOp>(producerOp))
                        continue;

                    // Dont fuse if the producer was already processed/tiled
                    if (processedOps.contains(producerOp))
                        continue;

                    // Attempt to fuse
                    FailureOr<linalg::FusionInfo> fusionResult = linalg::fuseProducerOfTensor(rewriter, operand);

                    if (succeeded(fusionResult))
                    {
                        auto *fusedOp = fusionResult->fusedProducer.getOperation();
                        worklist.push_back(fusedOp);
                        processedOps.insert(producerOp);
                    }
                }
            }

            // The unroller will erase the loop. We need to find the new result value
            // after unrolling. We do this by tracking a user of the current loop result.
            Value loopResult = tiledResult->tensorResults[0];
            Operation *resultUser = nullptr;
            unsigned resultOperandIndex = 0;

            if (!loopResult.use_empty())
            {
                OpOperand &use = *loopResult.getUses().begin();
                resultUser = use.getOwner();
                resultOperandIndex = use.getOperandNumber();
            }
            else
            {
                // If the loop result has no users, the computation is dead code.
                // We can skip tagging.
                rewriter.eraseOp(tiledResult->loops[0]);
                continue;
            }

            // Unroll the loop
            if (failed(loopUnrollByFactor(loop, numCores)))
                continue;

            // Assign core IDs
            Value currentVal = resultUser->getOperand(resultOperandIndex);
            for (int i = numCores - 1; i >= 0; --i)
            {
                if (auto insertOp = currentVal.getDefiningOp<tensor::InsertSliceOp>())
                {
                    Operation *consumerSlice = insertOp.getSource().getDefiningOp();

                    if (consumerSlice)
                    {
                        // Tag the consumer
                        consumerSlice->setAttr("multivic.worker_core_id", rewriter.getI32IntegerAttr(i));

                        // Tag the producers used by this consumer
                        SmallVector<Operation *> tagWorkList;
                        tagWorkList.push_back(consumerSlice);

                        while (!tagWorkList.empty())
                        {
                            Operation *opToTag = tagWorkList.pop_back_val();

                            for (Value operand : opToTag->getOperands())
                            {
                                Operation *def = operand.getDefiningOp();
                                // Only tag linalgOps that define inputs
                                if (def && isa<linalg::LinalgOp>(def))
                                {
                                    if (!def->hasAttr("multivic.worker_core_id"))
                                    {
                                        def->setAttr("multivic.worker_core_id", rewriter.getI32IntegerAttr(i));
                                        tagWorkList.push_back(def);
                                    }
                                }
                            }
                        }
                    }

                    currentVal = insertOp.getDest();
                }
            }
        }
    }
};
} // namespace

namespace mlir::multivic
{
std::unique_ptr<Pass> createTileAndFuseLinalgPass()
{
    return std::make_unique<TileAndFuseLinalgPass>();
}
} // namespace mlir::multivic
