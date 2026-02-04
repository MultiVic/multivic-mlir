#include "multivic/Transforms/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "multivic/Dialect/MultiVicDialect.h"

namespace mlir::multivic
{
#define GEN_PASS_DEF_SPMBUFFERREUSE
#include "multivic/Transforms/Passes.h.inc"
} // namespace mlir::multivic

using namespace mlir;

namespace
{
struct SPMBufferReusePass : public multivic::impl::SPMBufferReuseBase<SPMBufferReusePass>
{
    using Base = multivic::impl::SPMBufferReuseBase<SPMBufferReusePass>;
    using Base::Base;

    void runOnBlock(Block *block)
    {
        // Maintain a map of free SPM buffers (coreID, type) -> list of buffers
        llvm::DenseMap<int64_t, llvm::DenseMap<Type, llvm::SmallVector<Value>>> freePool;

        // Track which buffers are managed by our optimization to avoid touching others
        DenseSet<Value> managedBuffers;

        // List of operations to erase (to avoid invalidating the iterator while walking)
        std::vector<Operation *> opsToErase;

        for (Operation &op : *block)
        {
            // Handle Allocations
            if (auto allocOp = dyn_cast<multivic::AllocSPMOp>(op))
            {
                int64_t coreId = allocOp.getWorkerCoreId();
                Type type = allocOp.getType();

                auto &corePool = freePool[coreId];
                auto &bufferList = corePool[type];

                if (!bufferList.empty())
                {
                    // REUSE: Pop a buffer from the pool
                    Value reusedBuffer = bufferList.back();
                    bufferList.pop_back();

                    // Replace the new alloc's results with the reused buffer
                    allocOp.replaceAllUsesWith(reusedBuffer);

                    // Mark for deletion
                    opsToErase.push_back(allocOp);
                }
                else
                {
                    // NEW: No buffer available, this is a "root" allocation
                    managedBuffers.insert(allocOp.getResult());
                }
                continue;
            }

            // Handle Deallocations
            if (auto deallocOp = dyn_cast<multivic::DeallocSPMOp>(op))
            {
                Value buffer = deallocOp.getMemref();

                // Only optimize if we are tracking this buffer (it was allocated in this block)
                // If the alloc was reused, 'buffer' is pointing to the original root alloc.
                if (managedBuffers.count(buffer))
                {
                    int64_t coreId = deallocOp.getWorkerCoreId();
                    Type type = buffer.getType();

                    // "Return" the buffer to the pool instead of destroying it
                    freePool[coreId][type].push_back(buffer);

                    // Erase the dealloc op
                    opsToErase.push_back(deallocOp);
                }
                continue;
            }
        }
        // Cleanup: Erase the optimized away operations
        for (Operation *eraseOp : opsToErase)
        {
            eraseOp->erase();
        }

        // TODO instead of deallocating at the end of the block, we should deallocate earlier when we know the buffer is
        // no longer needed. Before we run out of SPM space.
        // Final Deallocation Deallocate all remaining buffers in the free pool at the end of the
        // block
        Operation *terminator = block->getTerminator();
        OpBuilder builder(terminator);

        for (auto &coreEntry : freePool)
        {
            int64_t coreId = coreEntry.first;
            for (auto &typeEntry : coreEntry.second)
            {
                llvm::SmallVector<Value> &buffers = typeEntry.second;
                for (Value buffer : buffers)
                {
                    builder.create<multivic::DeallocSPMOp>(terminator->getLoc(), buffer, coreId);
                }
            }
        }
    }

    void runOnOperation() override
    {
        func::FuncOp func = getOperation();
        // TODO: For now process each block independently. Complex CFG requires dominance analysis.
        for (Block &block : func.getBody())
        {
            runOnBlock(&block);
        }
    }
};
} // namespace

namespace mlir::multivic
{
std::unique_ptr<Pass> createSPMBufferReusePass()
{
    return std::make_unique<SPMBufferReusePass>();
}
} // namespace mlir::multivic
