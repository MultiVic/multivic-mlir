#include "multivic/Transforms/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/SCF/Transforms/TileUsingInterface.h"

#define DEBUG_TYPE "tile-and-fuse-linalg"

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
        MLIRContext *context = &getContext();
        auto func = getOperation();
        IRRewriter rewriter(context);

        func.walk([&](linalg::GenericOp op) {
            auto linalgOp = dyn_cast<linalg::LinalgOp>(op.getOperation());
            if (!linalgOp)
                return;

            // Detect the op to tile
            // TODO do this with a heuristic. For now we try to detect the bias add: 4 loops, all parallel, convolution
            // (with reductions) as producer
            if (op.getNumLoops() != 4)
                return;
            if (op.getNumReductionLoops() != 0)
                return;
            // Check that the producer is a convolution
            bool inputsFromConv = llvm::any_of(op->getOperands(), [](Value v) {
                auto defOp = v.getDefiningOp();
                return defOp && isa<linalg::GenericOp>(defOp) &&
                       cast<linalg::GenericOp>(defOp).getNumReductionLoops() > 0;
            });
            if (!inputsFromConv)
                return;

            // Define the tiling options
            scf::SCFTilingOptions tilingOptions;
            SmallVector<int64_t> rawTileSize = {0, 0, 28, 28};
            SmallVector<OpFoldResult> tileSizes;
            for (auto size : rawTileSize)
            {
                tileSizes.push_back(rewriter.getIndexAttr(size));
            }

            tilingOptions.setTileSizes(tileSizes);
            tilingOptions.setLoopType(scf::SCFTilingOptions::LoopType::ForallOp);

            scf::SCFTileAndFuseOptions tileAndFuseOptions;
            tileAndFuseOptions.setTilingOptions(tilingOptions);

            // Perform tile and fuse
            auto tilingResult = scf::tileConsumerAndFuseProducersUsingSCF(
                rewriter, cast<TilingInterface>(op.getOperation()), tileAndFuseOptions);

            if (failed(tilingResult))
            {
                linalgOp->emitError("Tile and fuse failed");
                return;
            }

            if (!tilingResult->loops.empty())
            {
                // Replace uses of original op with the tiled version
                Operation *tiledLoop = tilingResult->loops.front();
                rewriter.replaceOp(op, tiledLoop->getResults());
            }
        });

        // TODO assign core_ids to all tiles in round-robin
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
