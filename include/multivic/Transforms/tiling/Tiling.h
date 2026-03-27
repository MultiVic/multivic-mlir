#pragma once
#include "mlir/Dialect/Linalg/IR/Linalg.h"

using namespace mlir;

// A generic configuration that works for ANY operation
struct TileCost
{
    int64_t totalTransferBytes = std::numeric_limits<int64_t>::max();
    SmallVector<int64_t> loopTileSizes; // Direct mapping to the op's loops
    bool valid = false;

    // Sort by lowest transfer cost
    bool operator<(const TileCost &other) const
    {
        return totalTransferBytes < other.totalTransferBytes;
    }
};

// The base class for all operation types
class TilingStrategy
{
  public:
    virtual ~TilingStrategy() = default;

    // 1. Can this strategy handle this specific operation?
    virtual bool match(Operation *op) const = 0;

    // 2. The core logic: evaluate all tile sizes and return the best one
    virtual TileCost getBestTileConfig(Operation *anchorOp, Operation *rootOp, int64_t numCores,
                                       int64_t usableSPM) const = 0;

  protected:
    // Helper to get element size in bytes for a specific value
    int64_t getElemSize(Value v) const
    {
        auto type = cast<ShapedType>(v.getType());
        return std::max((int64_t)1, (int64_t)type.getElementType().getIntOrFloatBitWidth() / 8);
    }

    // Helper: Find loop index for a dimension in the output map
    int getLoopIndexForDim(linalg::LinalgOp op, int dimIdx) const
    {
        // We inspect the map for the Output (DpsInit)
        // DpsInits starts after DpsInputs. Usually it's the last operand.
        auto map = op.getIndexingMapsArray().back(); // Assumes single output
        auto expr = map.getResult(dimIdx);
        if (auto dimExpr = dyn_cast<AffineDimExpr>(expr))
        {
            return dimExpr.getPosition();
        }
        return -1;
    }

    // Helper function to get divisors of a dimension, descending order
    SmallVector<int64_t> getDivisors(int64_t dim) const
    {
        SmallVector<int64_t> divisors;
        for (int64_t i = 1; i * i <= dim; ++i)
        {
            if (dim % i == 0)
            {
                divisors.push_back(i);
                if (i * i != dim)
                    divisors.push_back(dim / i);
            }
        }
        std::sort(divisors.begin(), divisors.end(), std::greater<int64_t>());
        return divisors;
    }
};
