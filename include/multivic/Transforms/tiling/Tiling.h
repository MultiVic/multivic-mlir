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
};
