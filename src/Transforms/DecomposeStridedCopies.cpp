#include "multivic/Transforms/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

namespace mlir::multivic
{
#define GEN_PASS_DEF_DECOMPOSESTRIDEDCOPIES
#include "multivic/Transforms/Passes.h.inc"
} // namespace mlir::multivic

using namespace mlir;

namespace
{

// Helper to check if a dimension is densely packed
// For dimension i to be dense: stride[i] == size[i+1] * stride[i+1]
bool isDimensionDense(ArrayRef<int64_t> sizes, ArrayRef<int64_t> strides, int64_t dim)
{
    if (dim >= static_cast<int64_t>(sizes.size()) - 1)
        return true; // Last dimension is always "dense"

    // Dimensions with size 1 don't matter - their stride is irrelevant
    if (sizes[dim] == 1)
        return true;

    int64_t expectedStride = sizes[dim + 1] * strides[dim + 1];
    return strides[dim] == expectedStride;
}

// Find the first non-dense dimension (excluding the innermost dimension)
// Returns -1 if all outer dimensions are dense
int64_t findFirstNonDenseDimension(ArrayRef<int64_t> sizes, ArrayRef<int64_t> strides)
{
    if (sizes.size() < 2)
        return -1;

    // Check dimensions from outermost to second-to-last
    // (We don't check the last dimension - that's the inner contiguous one)
    for (int64_t i = 0; i < static_cast<int64_t>(sizes.size()) - 1; ++i)
    {
        if (!isDimensionDense(sizes, strides, i))
            return i;
    }
    return -1;
}

struct DecomposeStridedCopyPattern : public OpRewritePattern<memref::CopyOp>
{
    using OpRewritePattern<memref::CopyOp>::OpRewritePattern;

    LogicalResult matchAndRewrite(memref::CopyOp copyOp, PatternRewriter &rewriter) const override
    {
        auto srcType = dyn_cast<MemRefType>(copyOp.getSource().getType());
        auto dstType = dyn_cast<MemRefType>(copyOp.getTarget().getType());

        if (!srcType || !dstType)
            return failure();

        // Only handle ranked memrefs
        if (!srcType.hasRank() || !dstType.hasRank())
            return failure();

        // Both must have same rank
        if (srcType.getRank() != dstType.getRank())
            return failure();

        int64_t rank = srcType.getRank();

        // Must be at least 2D to decompose
        if (rank < 2)
            return failure();

        // Get strides - check if strided layout
        SmallVector<int64_t> srcStridesVec, dstStridesVec;

        auto srcStridedLayout = dyn_cast<StridedLayoutAttr>(srcType.getLayout());

        // Source must have strided layout
        if (!srcStridedLayout)
            return failure();

        srcStridesVec.append(srcStridedLayout.getStrides().begin(), srcStridedLayout.getStrides().end());

        // For destination, if it has identity layout, compute default strides
        auto dstStridedLayout = dyn_cast<StridedLayoutAttr>(dstType.getLayout());
        if (dstStridedLayout)
        {
            dstStridesVec.append(dstStridedLayout.getStrides().begin(), dstStridedLayout.getStrides().end());
        }
        else
        {
            // Compute default dense strides
            auto dstShape = dstType.getShape();
            int64_t stride = 1;
            dstStridesVec.resize(rank);
            for (int64_t i = rank - 1; i >= 0; --i)
            {
                dstStridesVec[i] = stride;
                stride *= dstShape[i];
            }
        }

        // Check if innermost dimension is contiguous in both src and dst
        if (srcStridesVec[rank - 1] != 1 || dstStridesVec[rank - 1] != 1)
            return failure(); // Inner dimension not contiguous

        auto srcShape = srcType.getShape();
        auto dstShape = dstType.getShape();

        // Find first non-dense dimension in source
        int64_t nonDenseDim = findFirstNonDenseDimension(srcShape, srcStridesVec);

        // Also check destination
        int64_t dstNonDenseDim = findFirstNonDenseDimension(dstShape, dstStridesVec);

        // If both are fully dense, no need to decompose
        if (nonDenseDim == -1 && dstNonDenseDim == -1)
            return failure();

        // Pick the outermost non-dense dimension to loop over
        int64_t loopDim = (nonDenseDim != -1) ? nonDenseDim : dstNonDenseDim;

        // Key optimization: After decomposing the outermost non-dense dimension,
        // the resulting copy should be 2D-DMA compatible (at most one non-dense
        // stride dimension: the next-to-inner dimension).
        // So we should ONLY decompose if:
        // 1. The loop dimension is in the outer part (not next-to-inner or inner)
        // 2. After taking size-1 slices of outer dims, we're left with essentially
        //    a rank-2 copy that can use 2D DMA

        // Don't decompose the next-to-inner or inner dimension - those should use 2D DMA
        if (loopDim >= rank - 2)
        {
            return failure();
        }

        // Build the decomposition: loop over the non-dense dimension
        Location loc = copyOp.getLoc();

        Value zero = rewriter.create<arith::ConstantIndexOp>(loc, 0);
        Value one = rewriter.create<arith::ConstantIndexOp>(loc, 1);
        Value dimSize = rewriter.create<arith::ConstantIndexOp>(loc, srcShape[loopDim]);

        // Create the loop
        auto forOp = rewriter.create<scf::ForOp>(loc, zero, dimSize, one);
        rewriter.setInsertionPointToStart(forOp.getBody());

        Value iv = forOp.getInductionVar();

        // Create subviews for this slice
        SmallVector<OpFoldResult> subviewSrcOffsets, subviewSrcSizes, subviewSrcStrides;
        SmallVector<OpFoldResult> subviewDstOffsets, subviewDstSizes, subviewDstStrides;

        for (int64_t i = 0; i < rank; ++i)
        {
            if (i == loopDim)
            {
                // For the loop dimension, offset by the induction variable
                subviewSrcOffsets.push_back(iv);
                subviewDstOffsets.push_back(iv);
                // Size is 1 (we're taking one slice)
                subviewSrcSizes.push_back(rewriter.getIndexAttr(1));
                subviewDstSizes.push_back(rewriter.getIndexAttr(1));
            }
            else
            {
                // For other dimensions, offset is 0
                subviewSrcOffsets.push_back(rewriter.getIndexAttr(0));
                subviewDstOffsets.push_back(rewriter.getIndexAttr(0));
                // Size is the full dimension
                subviewSrcSizes.push_back(rewriter.getIndexAttr(srcShape[i]));
                subviewDstSizes.push_back(rewriter.getIndexAttr(dstShape[i]));
            }
            // Strides remain 1 (we're not skipping)
            subviewSrcStrides.push_back(rewriter.getIndexAttr(1));
            subviewDstStrides.push_back(rewriter.getIndexAttr(1));
        }

        // Create subviews
        auto srcSubview = rewriter.create<memref::SubViewOp>(loc, copyOp.getSource(), subviewSrcOffsets,
                                                             subviewSrcSizes, subviewSrcStrides);
        auto dstSubview = rewriter.create<memref::SubViewOp>(loc, copyOp.getTarget(), subviewDstOffsets,
                                                             subviewDstSizes, subviewDstStrides);

        // Create copy for this slice
        rewriter.create<memref::CopyOp>(loc, srcSubview, dstSubview);

        // Erase the original copy
        rewriter.eraseOp(copyOp);

        return success();
    }
};

struct DecomposeStridedCopiesPass : public multivic::impl::DecomposeStridedCopiesBase<DecomposeStridedCopiesPass>
{
    void runOnOperation() override
    {
        RewritePatternSet patterns(&getContext());
        patterns.add<DecomposeStridedCopyPattern>(&getContext());

        if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
        {
            signalPassFailure();
        }
    }
};

} // namespace

std::unique_ptr<Pass> mlir::multivic::createDecomposeStridedCopiesPass()
{
    return std::make_unique<DecomposeStridedCopiesPass>();
}
