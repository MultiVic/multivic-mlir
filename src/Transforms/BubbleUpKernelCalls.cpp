#include "multivic/Transforms/Passes.h"

#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "multivic/Dialect/MultiVicDialect.h"

namespace mlir::multivic
{
#define GEN_PASS_DEF_BUBBLEUPKERNELCALLS
#include "multivic/Transforms/Passes.h.inc"
} // namespace mlir::multivic

using namespace mlir;

namespace
{
struct BubbleUpKernelCallsPass : public multivic::impl::BubbleUpKernelCallsBase<BubbleUpKernelCallsPass>
{
    using Base = multivic::impl::BubbleUpKernelCallsBase<BubbleUpKernelCallsPass>;
    using Base::Base;

    // Helper: Extract Core IDs
    std::optional<int64_t> getCoreId(Operation *op)
    {
        static const char *attrNames[] = {"multivic.worker_core_id", "worker_core_id"};

        for (const char *attrName : attrNames)
        {
            if (auto attr = op->getAttrOfType<IntegerAttr>(attrName))
            {
                return attr.getInt();
            }
        }

        return std::nullopt;
    }

    // Helper: Collect Submission Cluster
    // The submission cluster is the start of a kernel function and consits of: alloc_spm, copy-in, call
    bool collectSubmissionCluster(func::CallOp launchOp, SmallVectorImpl<Operation *> &cluster)
    {
        cluster.push_back(launchOp);

        // 1. Trace Allocations (Launch Operands)
        for (Value arg : launchOp.getOperands())
        {
            if (auto allocOp = arg.getDefiningOp<multivic::AllocSPMOp>())
            {
                // Ensure Alloc is in the same block
                if (allocOp->getBlock() != launchOp->getBlock())
                    continue;

                // Check if we already added it (diamond dependencies)
                if (!llvm::is_contained(cluster, allocOp))
                {
                    cluster.push_back(allocOp);
                }

                // 2. Trace Copy-In (Users of Allocation)
                // A Copy is "Copy-In" if it writes TO the alloc and happens BEFORE the launch
                for (Operation *user : allocOp->getUsers())
                {
                    if (auto copyOp = dyn_cast<memref::CopyOp>(user))
                    {
                        if (copyOp.getTarget() == allocOp.getResult())
                        {
                            // It writes to SPM. Is it before launch?
                            if (copyOp->isBeforeInBlock(launchOp))
                            {
                                if (!llvm::is_contained(cluster, copyOp))
                                {
                                    cluster.push_back(copyOp);
                                }
                            }
                        }
                    }
                }
            }
        }

        // 3. Handle two-step copy-in patterns:
        // When a copy-in to SPM has a local memref.alloc as its source (a staging buffer
        // used to linearize strided data), include the copy that populates the staging
        // buffer. Without this, the staging copy acts as a data hazard barrier and
        // prevents the cluster from being bubbled past it.
        SmallVector<Operation *> stagingOps;
        for (Operation *clusterOp : cluster)
        {
            auto copyOp = dyn_cast<memref::CopyOp>(clusterOp);
            if (!copyOp)
                continue;

            // Only process copy-ins (target is SPM, memory space 1)
            auto targetType = dyn_cast<MemRefType>(copyOp.getTarget().getType());
            if (!targetType || targetType.getMemorySpaceAsInt() != 1)
                continue;

            // Check if source is a local memref.alloc (staging buffer)
            Value src = copyOp.getSource();
            auto srcAlloc = src.getDefiningOp<memref::AllocOp>();
            if (!srcAlloc || srcAlloc->getBlock() != launchOp->getBlock())
                continue;

            // Find copies that populate the staging buffer before the launch
            for (Operation *user : srcAlloc->getUsers())
            {
                if (user == clusterOp)
                    continue;

                if (auto stagingCopy = dyn_cast<memref::CopyOp>(user))
                {
                    if (stagingCopy.getTarget() == srcAlloc.getResult() && stagingCopy->isBeforeInBlock(launchOp))
                    {
                        if (!llvm::is_contained(cluster, stagingCopy) && !llvm::is_contained(stagingOps, stagingCopy))
                        {
                            stagingOps.push_back(stagingCopy);
                        }
                    }
                }
            }
        }
        cluster.append(stagingOps.begin(), stagingOps.end());

        return true;
    }

    void collectMovableDependencies(Operation *op, SmallVectorImpl<Operation *> &movableOps,
                                    SmallPtrSetImpl<Operation *> &visited)
    {
        for (Value operand : op->getOperands())
        {
            Operation *defOp = operand.getDefiningOp();
            if (!defOp || visited.contains(defOp))
                continue;
            if (defOp->getBlock() != op->getBlock())
                continue;

            // If definition is a View/Cast/Constant/Alloc, we can likely move it.
            // Include memref::AllocOp: it has no data-flow inputs from the block
            // so it is always safe to hoist alongside the cluster that uses it.
            if (isa<ViewLikeOpInterface, memref::ViewOp, memref::AllocOp>(defOp))
            {
                // Recurse first (depth-first) to ensure dependencies of this view are handled
                collectMovableDependencies(defOp, movableOps, visited);

                movableOps.push_back(defOp);
                visited.insert(defOp);
            }
        }
    }

    // Helper: Trace Root buffer (returns the original value to preserve subview information)
    // We want to track the actual subview, not just the base allocation
    Value getRootBuffer(Value val)
    {
        // For subviews, return the subview itself (preserves offset information)
        // For allocs or block arguments, return them directly
        if (auto defOp = val.getDefiningOp())
        {
            if (isa<memref::SubViewOp>(defOp))
                return val; // Keep subview as-is
            if (isa<memref::AllocOp>(defOp))
                return val;
        }
        if (isa<BlockArgument>(val))
            return val;
        
        return val;
    }
    
    // Helper: Check if two memref values may alias
    bool mayAlias(Value lhs, Value rhs)
    {
        if (lhs == rhs)
            return true;
        
        // Check if both are subviews of the same buffer
        auto lhsSubview = lhs.getDefiningOp<memref::SubViewOp>();
        auto rhsSubview = rhs.getDefiningOp<memref::SubViewOp>();
        
        if (lhsSubview && rhsSubview)
        {
            // Different base buffers -> no alias
            if (lhsSubview.getSource() != rhsSubview.getSource())
                return false;
            
            // Same base buffer - check if regions overlap
            // For now, conservatively assume they may alias if they have the same source
            // A more sophisticated analysis could check if offsets/sizes don't overlap
            auto lhsOffsets = lhsSubview.getStaticOffsets();
            auto rhsOffsets = rhsSubview.getStaticOffsets();
            auto lhsSizes = lhsSubview.getStaticSizes();
            auto rhsSizes = rhsSubview.getStaticSizes();
            
            // If all offsets and sizes are static, we can check for overlap
            bool allStatic = true;
            for (size_t i = 0; i < lhsOffsets.size(); ++i)
            {
                if (mlir::ShapedType::isDynamic(lhsOffsets[i]) || 
                    mlir::ShapedType::isDynamic(rhsOffsets[i]) ||
                    mlir::ShapedType::isDynamic(lhsSizes[i]) ||
                    mlir::ShapedType::isDynamic(rhsSizes[i]))
                {
                    allStatic = false;
                    break;
                }
            }
            
            if (allStatic)
            {
                // Check for overlap in each dimension
                for (size_t i = 0; i < lhsOffsets.size(); ++i)
                {
                    int64_t lhsStart = lhsOffsets[i];
                    int64_t lhsEnd = lhsStart + lhsSizes[i];
                    int64_t rhsStart = rhsOffsets[i];
                    int64_t rhsEnd = rhsStart + rhsSizes[i];
                    
                    // No overlap in this dimension means no overall overlap
                    if (lhsEnd <= rhsStart || rhsEnd <= lhsStart)
                        return false;
                }
                // All dimensions overlap
                return true;
            }
            
            // Dynamic offsets/sizes - conservatively assume they may alias
            return true;
        }
        
        // One or both are not subviews - use pointer equality
        return false;
    }

    void getHostWrittenBuffers(Operation *op, SmallVectorImpl<Value> &writtenRoots)
    {
        // 1. Skip Worker Ops (AllocSPM/DeallocSPM are not Host Writes)
        if (isa<multivic::AllocSPMOp, multivic::DeallocSPMOp>(op))
            return;

        // 2. Check MemRef Copy
        if (auto copyOp = dyn_cast<memref::CopyOp>(op))
        {
            Value target = copyOp.getTarget();
            // Only count if target is NOT SPM (Space 1)
            if (auto memType = dyn_cast<MemRefType>(target.getType()))
            {
                if (memType.getMemorySpaceAsInt() != 1)
                {
                    writtenRoots.push_back(getRootBuffer(target));
                }
            }
            return;
        }

        // 3. Check Linalg (Fill, Map, Generic)
        if (auto linalgOp = dyn_cast<linalg::LinalgOp>(op))
        {
            // Simpler Linalg check:
            for (Value out : linalgOp.getDpsInits())
            {
                if (auto memType = dyn_cast<MemRefType>(out.getType()))
                {
                    if (memType.getMemorySpaceAsInt() != 1)
                    {
                        writtenRoots.push_back(getRootBuffer(out));
                    }
                }
            }
            return;
        }

        // 4. Generic Side Effects (Fall back for calls, etc)
        auto memInterface = dyn_cast<MemoryEffectOpInterface>(op);
        if (!memInterface && !isPure(op))
        {
            // If unknown side effects, return nullptr to signify "Writes Everything/Unknown"
            writtenRoots.push_back(nullptr);
            return;
        }

        if (memInterface)
        {
            SmallVector<SideEffects::EffectInstance<MemoryEffects::Effect>, 4> effects;
            memInterface.getEffects(effects);
            for (const auto &effect : effects)
            {
                if (isa<MemoryEffects::Write>(effect.getEffect()))
                {
                    Value ptr = effect.getValue();
                    if (ptr)
                    {
                        if (auto memType = dyn_cast<MemRefType>(ptr.getType()))
                        {
                            if (memType.getMemorySpaceAsInt() == 1)
                                continue; // Skip SPM
                        }
                        writtenRoots.push_back(getRootBuffer(ptr));
                    }
                    else
                    {
                        writtenRoots.push_back(nullptr); // Global write
                    }
                }
            }
        }
    }

    bool isHostWrite(Operation *op)
    {
        // 1. If it's a known Worker Op (AllocSPM), it's not a Host Write.
        if (isa<multivic::AllocSPMOp, multivic::DeallocSPMOp>(op))
            return false;

        // 2. Check Memory Effects
        auto memInterface = dyn_cast<MemoryEffectOpInterface>(op);
        if (!memInterface)
        {
            // Conservative: If op has no effect interface but might have side effects (like generic Call),
            // assume it writes to Host to be safe.
            // Exception: Pure ops (Arithmetic) don't need the interface to be known safe.
            return !isPure(op);
        }

        SmallVector<SideEffects::EffectInstance<MemoryEffects::Effect>, 4> effects;
        memInterface.getEffects(effects);

        for (const auto &effect : effects)
        {
            if (isa<MemoryEffects::Write>(effect.getEffect()))
            {
                Value ptr = effect.getValue();

                // If we can identify the memory space, check it.
                if (ptr)
                {
                    if (auto memType = dyn_cast<MemRefType>(ptr.getType()))
                    {
                        // Space 1 is Worker Memory -> Not a Host Barrier
                        if (memType.getMemorySpaceAsInt() == 1)
                            continue;
                    }
                }

                // If pointer is unknown or Space 0, it's a Host Write Barrier.
                return true;
            }
        }
        return false;
    }

    // Optimization Logic
    void optimizeBlock(Block *block)
    {
        DenseMap<int64_t, Operation *> coreResourceBarriers;
        DenseMap<Value, Operation *> bufferLastWrite;
        // Special barrier for unknown writes (aliasing unknown)
        Operation *globalWriteBarrier = nullptr;

        SmallVector<Operation *> opsToProcess;
        for (Operation &op : *block)
            opsToProcess.push_back(&op);

        for (Operation *op : opsToProcess)
        {
            // --- 1. Identify Barriers ---

            // A. Core Resource Barriers (Wait/Dealloc)
            if (isa<multivic::WaitWorkerOp, multivic::DeallocSPMOp>(op))
            {
                if (auto coreId = getCoreId(op))
                    coreResourceBarriers[*coreId] = op;
                continue; // These ops don't bubble up
            }

            // B. Global Memory Write Barriers
            // We track the last op that modified Host Memory.
            // We only update this if the op is NOT part of a cluster we are about to move
            // (though in this single-pass greedy approach, we haven't moved it yet).
            // For simplicity: Any Host Write acts as a barrier for *subsequent* ops.
            bool wasMoved = false;
            auto launchOp = dyn_cast<func::CallOp>(op);

            if (launchOp && launchOp->hasAttr("multivic.worker_core_id"))
            {
                auto calleeRef = dyn_cast<FlatSymbolRefAttr>(launchOp.getCalleeAttr());
                if (!calleeRef)
                    continue;

                auto calleeFunc = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(launchOp, calleeRef);
                if (!calleeFunc || !calleeFunc->hasAttr("multivic.worker_kernel"))
                    continue;

                auto coreIdOpt = getCoreId(launchOp);
                if (coreIdOpt)
                {
                    int64_t coreId = *coreIdOpt;

                    // --- Build Group ---
                    SmallVector<Operation *> cluster;
                    collectSubmissionCluster(launchOp, cluster);

                    SmallVector<Operation *> viewDeps;
                    SmallPtrSet<Operation *, 8> visitedDeps;
                    for (Operation *clusterOp : cluster)
                    {
                        collectMovableDependencies(clusterOp, viewDeps, visitedDeps);
                    }

                    SmallVector<Operation *> fullGroup = viewDeps;
                    fullGroup.append(cluster.begin(), cluster.end());

                    // --- Determine Insertion Point ---
                    Operation *insertionPoint = nullptr;

                    // Constraint A: Resource (Same Core)
                    if (coreResourceBarriers.count(coreId))
                    {
                        insertionPoint = coreResourceBarriers[coreId];
                    }

                    // Constraint B: Global Barrier (Unknown Writes)
                    if (globalWriteBarrier)
                    {
                        if (!insertionPoint || insertionPoint->isBeforeInBlock(globalWriteBarrier))
                        {
                            insertionPoint = globalWriteBarrier;
                        }
                    }

                    // Constraint C: Data Hazards (Read-after-Write)
                    // For every READ in the group, check when it was last WRITTEN.
                    for (Operation *grpOp : fullGroup)
                    {
                        // Check Reads (MemRef operands)
                        for (Value operand : grpOp->getOperands())
                        {
                            if (isa<MemRefType>(operand.getType()))
                            {
                                Value readBuffer = operand;
                                // Check if this buffer was written by any tracked write
                                for (auto &[writtenBuffer, barrier] : bufferLastWrite)
                                {
                                    if (mayAlias(readBuffer, writtenBuffer))
                                    {
                                        // If the writer is NOT in our own group (internal logic), it's a barrier
                                        if (!llvm::is_contained(fullGroup, barrier))
                                        {
                                            if (!insertionPoint || insertionPoint->isBeforeInBlock(barrier))
                                            {
                                                insertionPoint = barrier;
                                            }
                                        }
                                    }
                                }
                            }

                            // Also check SSA Definition dominance (Standard SSA rules)
                            Operation *defOp = operand.getDefiningOp();
                            if (defOp && defOp->getBlock() == block && !llvm::is_contained(fullGroup, defOp))
                            {
                                if (!insertionPoint || insertionPoint->isBeforeInBlock(defOp))
                                {
                                    insertionPoint = defOp;
                                }
                            }
                        }
                    }

                    // --- Move Group ---
                    llvm::sort(fullGroup, [](Operation *a, Operation *b) { return a->isBeforeInBlock(b); });

                    for (Operation *grpOp : fullGroup)
                    {
                        if (insertionPoint)
                        {
                            // Only move if we are actually bubbling UP
                            if (insertionPoint->isBeforeInBlock(grpOp))
                            {
                                grpOp->moveAfter(insertionPoint);
                                insertionPoint = grpOp;
                                wasMoved = true;
                            }
                        }
                        else
                        {
                            // No barriers? Top of block!
                            grpOp->moveBefore(block, block->begin());
                            insertionPoint = grpOp;
                            wasMoved = true;
                        }
                    }
                }
            }

            // ---------------------------------------------------------
            // 3. Update Write Barriers (After potential move)
            // ---------------------------------------------------------
            // If this op writes to memory, it becomes a barrier for future reads of THAT memory.
            SmallVector<Value> writtenRoots;
            getHostWrittenBuffers(op, writtenRoots);

            for (Value root : writtenRoots)
            {
                if (root)
                {
                    bufferLastWrite[root] = op;
                }
                else
                {
                    // Null root means "Writes Unknown/All" -> Global Barrier
                    globalWriteBarrier = op;
                    // Also clears specific barriers since global covers everything
                    bufferLastWrite.clear();
                }
            }
        }
    }

    void runOnOperation() override
    {
        func::FuncOp func = getOperation();

        // Process each block in the function
        for (Block &block : func.getBody())
        {
            optimizeBlock(&block);
        }
    }
};
} // namespace

namespace mlir::multivic
{
std::unique_ptr<Pass> createBubbleUpKernelCallsPass()
{
    return std::make_unique<BubbleUpKernelCallsPass>();
}
} // namespace mlir::multivic
