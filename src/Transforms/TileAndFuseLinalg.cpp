#include "multivic/Transforms/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Utils/Utils.h"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "tile-and-fuse-linalg"

namespace mlir::multivic
{
#define GEN_PASS_DEF_TILEANDFUSELINALG
#include "multivic/Transforms/Passes.h.inc"
} // namespace mlir::multivic

using namespace mlir;

namespace
{

/// Helper struct to represent a 2D tile configuration
struct TileConfig
{
    int64_t dim1;         // First spatial dimension index
    int64_t dim2;         // Second spatial dimension index
    int64_t tileSize1;    // Tile size for first dimension
    int64_t tileSize2;    // Tile size for second dimension
    int64_t numTiles1;    // Number of tiles in first dimension
    int64_t numTiles2;    // Number of tiles in second dimension
    int64_t totalTiles;   // Total number of tiles (numTiles1 * numTiles2)
};

/// Compute 2D tiling configuration for a linalg operation
/// Returns std::nullopt if 2D tiling is not applicable
std::optional<TileConfig> compute2DTileConfig(linalg::LinalgOp op, int64_t maxTileSize)
{
    SmallVector<int64_t> loopRanges = op.getStaticLoopRanges();
    auto iteratorTypes = op.getIteratorTypesArray();

    // Find two parallel dimensions suitable for tiling
    SmallVector<std::pair<int64_t, int64_t>> parallelDims; // (index, size)
    for (uint64_t i = 0; i < op.getNumLoops(); ++i)
    {
        if (iteratorTypes[i] != utils::IteratorType::parallel)
            continue;

        int64_t size = loopRanges[i];
        if (ShapedType::isDynamic(size) || size <= 1)
            continue;

        parallelDims.push_back({i, size});
    }

    // Need at least 2 parallel dimensions for 2D tiling
    if (parallelDims.size() < 2)
        return std::nullopt;

    // Select the two largest parallel dimensions (typically spatial dimensions for convolutions)
    std::sort(parallelDims.begin(), parallelDims.end(),
              [](const auto &a, const auto &b) { return a.second > b.second; });

    int64_t dim1 = parallelDims[0].first;
    int64_t dim2 = parallelDims[1].first;
    int64_t size1 = parallelDims[0].second;
    int64_t size2 = parallelDims[1].second;

    // Compute tile sizes and counts
    // Tile size should not exceed maxTileSize and should divide the dimension evenly if possible
    auto computeTileSizeAndCount = [](int64_t dimSize, int64_t maxSize) -> std::pair<int64_t, int64_t>
    {
        // Try to find a tile size that divides evenly and is <= maxSize
        for (int64_t tileSize = maxSize; tileSize > 0; --tileSize)
        {
            if (dimSize % tileSize == 0)
            {
                return {tileSize, dimSize / tileSize};
            }
        }
        // Fallback: use maxSize and accept remainder
        int64_t numTiles = (dimSize + maxSize - 1) / maxSize;
        return {maxSize, numTiles};
    };

    auto [tileSize1, numTiles1] = computeTileSizeAndCount(size1, maxTileSize);
    auto [tileSize2, numTiles2] = computeTileSizeAndCount(size2, maxTileSize);

    TileConfig config;
    config.dim1 = dim1;
    config.dim2 = dim2;
    config.tileSize1 = tileSize1;
    config.tileSize2 = tileSize2;
    config.numTiles1 = numTiles1;
    config.numTiles2 = numTiles2;
    config.totalTiles = numTiles1 * numTiles2;

    LLVM_DEBUG(llvm::dbgs() << "2D Tile Config: dim1=" << dim1 << " (" << size1 << "->" << numTiles1 << "x"
                            << tileSize1 << "), dim2=" << dim2 << " (" << size2 << "->" << numTiles2 << "x"
                            << tileSize2 << "), total tiles=" << config.totalTiles << "\n");

    return config;
}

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
        uint32_t maxTileSize = this->maxTileSize;

        LLVM_DEBUG(llvm::dbgs() << "TileAndFuseLinalg: numCores=" << numCores
                                << ", maxTileSize=" << maxTileSize << "\n");

        // Identify operations to tile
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

            // Compute 2D tiling configuration
            std::optional<TileConfig> configOpt = compute2DTileConfig(op, maxTileSize);
            if (!configOpt)
            {
                LLVM_DEBUG(llvm::dbgs() << "Skipping op: cannot apply 2D tiling\n");
                continue;
            }

            TileConfig config = *configOpt;

            // Build tile sizes array
            SmallVector<int64_t> tileSizes(op.getNumLoops(), 0);
            tileSizes[config.dim1] = config.tileSize1;
            tileSizes[config.dim2] = config.tileSize2;

            // Perform tiling
            linalg::LinalgTilingOptions tilingOptions;
            tilingOptions.setLoopType(linalg::LinalgTilingLoopType::Loops);
            tilingOptions.setTileSizes(tileSizes);

            FailureOr<linalg::TiledLinalgOp> tiledResult = linalg::tileLinalgOp(rewriter, op, tilingOptions);

            if (failed(tiledResult))
            {
                LLVM_DEBUG(llvm::dbgs() << "Failed to tile operation\n");
                continue;
            }

            // Replace original op
            rewriter.replaceOp(op, tiledResult->tensorResults);
            processedOps.insert(op);

            // We should now have nested loops
            if (tiledResult->loops.size() < 2)
            {
                LLVM_DEBUG(llvm::dbgs() << "Expected 2 nested loops, got " << tiledResult->loops.size() << "\n");
                continue;
            }

            // Greedily fuse producers into the tiles
            Operation *tiledOp = tiledResult->op;
            SmallVector<Operation *> worklist;
            worklist.push_back(tiledOp);

            while (!worklist.empty())
            {
                Operation *currentOp = worklist.pop_back_val();

                for (OpOperand &operand : currentOp->getOpOperands())
                {
                    auto sliceOp = operand.get().getDefiningOp<tensor::ExtractSliceOp>();
                    if (!sliceOp)
                        continue;

                    Operation *producerOp = sliceOp.getSource().getDefiningOp();
                    if (!producerOp || !isa<linalg::LinalgOp>(producerOp))
                        continue;

                    if (processedOps.contains(producerOp))
                        continue;

                    // Attempt to fuse
                    FailureOr<linalg::FusionInfo> fusionResult = linalg::fuseProducerOfTensor(rewriter, operand);

                    if (succeeded(fusionResult))
                    {
                        auto *fusedOp = fusionResult->fusedProducer.getOperation();
                        worklist.push_back(fusedOp);
                        processedOps.insert(producerOp);
                        LLVM_DEBUG(llvm::dbgs() << "Fused producer into tile\n");
                    }
                }
            }

            // Now unroll the nested loops and assign core IDs in round-robin fashion
            // We have outer loop (dim1) and inner loop (dim2)
            scf::ForOp outerLoop = cast<scf::ForOp>(tiledResult->loops[0]);
            
            // Track the result value for tagging
            Value loopResult = tiledResult->tensorResults[0];
            if (loopResult.use_empty())
            {
                LLVM_DEBUG(llvm::dbgs() << "Loop result has no users, erasing\n");
                rewriter.eraseOp(outerLoop);
                continue;
            }

            // Collect all inner loops before unrolling the outer loop
            SmallVector<scf::ForOp> innerLoops;
            outerLoop.walk([&](scf::ForOp forOp) {
                if (forOp != outerLoop)
                {
                    innerLoops.push_back(forOp);
                }
            });

            LLVM_DEBUG(llvm::dbgs() << "Found " << innerLoops.size() << " inner loops before unrolling\n");

            // Unroll the outer loop first
            if (failed(loopUnrollByFactor(outerLoop, config.numTiles1)))
            {
                LLVM_DEBUG(llvm::dbgs() << "Failed to unroll outer loop\n");
                continue;
            }

            // After unrolling the outer loop, find all the new inner loops
            // (there should be numTiles1 copies of the original inner loop)
            SmallVector<scf::ForOp> newInnerLoops;
            func.walk([&](scf::ForOp forOp) {
                newInnerLoops.push_back(forOp);
            });

            LLVM_DEBUG(llvm::dbgs() << "Found " << newInnerLoops.size() << " inner loops after unrolling outer\n");

            // Unroll all inner loops
            for (scf::ForOp innerLoop : newInnerLoops)
            {
                if (failed(loopUnrollByFactor(innerLoop, config.numTiles2)))
                {
                    LLVM_DEBUG(llvm::dbgs() << "Failed to unroll inner loop\n");
                }
            }

            // Now assign core IDs to all tiles in round-robin fashion
            // Collect all tensor.insert_slice ops that reassemble the result
            // We need to traverse them in the correct order (row-major: outer dim first, then inner dim)
            SmallVector<tensor::InsertSliceOp> insertOps;
            
            // Walk the function to find all insert_slice operations
            // We'll sort them based on their position to ensure correct ordering
            func.walk([&](tensor::InsertSliceOp insertOp) {
                insertOps.push_back(insertOp);
            });

            LLVM_DEBUG(llvm::dbgs() << "Found " << insertOps.size() << " insert_slice ops for assignment\n");

            // Assign core IDs in round-robin based on tile index
            // The tiles should be numbered in row-major order
            int64_t tileIdx = 0;
            for (auto insertOp : insertOps)
            {
                Operation *tileComputation = insertOp.getSource().getDefiningOp();
                if (!tileComputation)
                    continue;

                // Assign core ID in round-robin fashion
                int32_t coreId = tileIdx % numCores;
                
                LLVM_DEBUG(llvm::dbgs() << "Assigning tile " << tileIdx << " to core " << coreId << "\n");
                
                // Tag the computation for this tile
                tileComputation->setAttr("multivic.worker_core_id", rewriter.getI32IntegerAttr(coreId));

                // Also tag any fused producers used by this tile
                SmallVector<Operation *> tagWorkList;
                tagWorkList.push_back(tileComputation);

                while (!tagWorkList.empty())
                {
                    Operation *opToTag = tagWorkList.pop_back_val();

                    for (Value operand : opToTag->getOperands())
                    {
                        Operation *def = operand.getDefiningOp();
                        // Only tag linalg ops that define inputs (fused producers)
                        if (def && isa<linalg::LinalgOp>(def))
                        {
                            if (!def->hasAttr("multivic.worker_core_id"))
                            {
                                def->setAttr("multivic.worker_core_id", rewriter.getI32IntegerAttr(coreId));
                                tagWorkList.push_back(def);
                                LLVM_DEBUG(llvm::dbgs() << "  Tagged fused producer for core " << coreId << "\n");
                            }
                        }
                    }
                }

                tileIdx++;
            }

            LLVM_DEBUG(llvm::dbgs() << "Assigned core IDs to " << tileIdx << " tiles (expected " 
                                    << config.totalTiles << ")\n");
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
