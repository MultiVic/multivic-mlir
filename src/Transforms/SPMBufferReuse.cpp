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

        // Content map (CoreID, GlobalSymbol) -> Active buffer holding this constant
        llvm::DenseMap<int64_t, llvm::DenseMap<Attribute, Value>> loadedConstants;

        // Track which buffers are managed by our optimization to avoid touching others
        DenseSet<Value> managedBuffers;
        // Track buffers currently in the pool
        DenseSet<Value> buffersInPool;

        // Track the latest dealloc operation seen for each managed buffer.
        // When a buffer is reused across multiple alloc/dealloc cycles, the final
        // dealloc should be placed at the latest original dealloc position (the last
        // point where the buffer was known to be safe to free).
        DenseMap<Value, Operation *> latestDeallocOp;

        // List of operations to erase (to avoid invalidating the iterator while walking)
        std::vector<Operation *> opsToErase;

        for (Operation &op : *block)
        {
            // Handle Copy Operations
            if (auto copyOp = dyn_cast<memref::CopyOp>(op))
            {
                Value source = copyOp.getSource();
                Value dest = copyOp.getTarget();

                if (managedBuffers.count(dest))
                {
                    if (auto getGlobalOp = source.getDefiningOp<memref::GetGlobalOp>())
                    {
                        Attribute globalSymbol = getGlobalOp.getNameAttr();

                        if (auto allocOp = dest.getDefiningOp<multivic::AllocSPMOp>())
                        {
                            int64_t coreId = allocOp.getWorkerCoreId();

                            // Is the constant already loaded in the SPM for this core?
                            if (loadedConstants[coreId].count(globalSymbol))
                            {
                                Value existingBuffer = loadedConstants[coreId][globalSymbol];
                                if (dest == existingBuffer)
                                {
                                    // Redundant copy, same buffer
                                    opsToErase.push_back(copyOp);
                                }
                                else
                                {
                                    // Replace dest with existing buffer
                                    dest.replaceAllUsesWith(existingBuffer);
                                    opsToErase.push_back(copyOp);
                                    opsToErase.push_back(allocOp);
                                }
                            }
                            else
                            {
                                // Mark this constant as loaded in SPM
                                loadedConstants[coreId][globalSymbol] = dest;
                            }
                        }
                    }
                }
            }

            // Handle Calls
            if (auto callOp = dyn_cast<func::CallOp>(op))
            {
                if (!callOp->hasAttr("multivic.worker_core_id"))
                    continue;

                FunctionType funcType = callOp.getCalleeType();
                StringRef calleeName = callOp.getCallee();

                Operation *calleeOp = SymbolTable::lookupNearestSymbolFrom(callOp, callOp.getCalleeAttr());
                if (auto funcOp = dyn_cast_or_null<func::FuncOp>(calleeOp))
                {
                    if (!funcOp->hasAttr("multivic.worker_kernel"))
                        continue;

                    for (unsigned i = 0; i < callOp.getNumOperands(); i++)
                    {
                        Value arg = callOp.getOperand(i);

                        auto accessAttr = funcOp.getArgAttrOfType<StringAttr>(i, "multivic.access");
                        bool isReadOnly = accessAttr && accessAttr.getValue() == "read";

                        if (!isReadOnly)
                        {
                            // Buffer is changed by the kernel function - remove from loaded constants
                            if (auto allocOp = arg.getDefiningOp<multivic::AllocSPMOp>())
                            {
                                int64_t coreId = allocOp.getWorkerCoreId();
                                auto &coreConstants = loadedConstants[coreId];

                                // Linear search to invalidate
                                for (auto it = coreConstants.begin(); it != coreConstants.end();)
                                {
                                    if (it->second == arg)
                                    {
                                        coreConstants.erase(it++);
                                    }
                                    else
                                    {
                                        ++it;
                                    }
                                }
                            }
                        }
                    }
                }
            }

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
                    buffersInPool.erase(reusedBuffer);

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
                    if (!buffersInPool.count(buffer))
                    {
                        int64_t coreId = deallocOp.getWorkerCoreId();
                        Type type = buffer.getType();

                        // "Return" the buffer to the pool instead of destroying it
                        freePool[coreId][type].push_back(buffer);
                        buffersInPool.insert(buffer);
                    }

                    // Track the latest dealloc position for this buffer.
                    // When a buffer is reused, multiple deallocs point to the same
                    // root buffer. We keep the latest one as the final dealloc position.
                    latestDeallocOp[buffer] = deallocOp;

                    // Erase the dealloc op
                    opsToErase.push_back(deallocOp);
                }
                continue;
            }
        }
        // Re-insert deallocs at the latest original dealloc position for each managed buffer.
        // This preserves the liveness information for downstream passes (e.g. static-spm-allocation)
        // while still allowing buffer reuse to eliminate intermediate alloc/dealloc pairs.
        // Must happen BEFORE erasing the old deallocs, since we use them as insertion points.
        for (auto &[buffer, lastDealloc] : latestDeallocOp)
        {
            auto origDealloc = cast<multivic::DeallocSPMOp>(lastDealloc);
            int64_t coreId = origDealloc.getWorkerCoreId();

            // Insert right before the original last dealloc (same position)
            OpBuilder builder(origDealloc.getContext());
            builder.setInsertionPoint(origDealloc);
            builder.create<multivic::DeallocSPMOp>(origDealloc.getLoc(), buffer, coreId);
        }

        // Cleanup: Erase the optimized away operations
        for (Operation *eraseOp : opsToErase)
        {
            eraseOp->erase();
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
