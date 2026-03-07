#include "multivic/Dialect/MultiVicDialect.h"
#include "multivic/Transforms/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/MathExtras.h"

#include <list>

#define DEBUG_TYPE "static-spm-allocation"

namespace mlir::multivic
{
#define GEN_PASS_DEF_STATICSPMALLOCATION
#include "multivic/Transforms/Passes.h.inc"
} // namespace mlir::multivic

using namespace mlir;

namespace
{

/// Represents a free region in the SPM address space.
struct FreeSegment
{
    int64_t offset;
    int64_t size;
};

/// Represents a buffer's lifetime and allocation info.
struct BufferInterval
{
    multivic::AllocSPMOp allocOp;
    multivic::DeallocSPMOp deallocOp = nullptr;
    int64_t sizeBytes;
    int64_t startPos;
    int64_t endPos;
    int64_t assignedOffset = -1;
};

struct StaticSPMAllocationPass : public multivic::impl::StaticSPMAllocationBase<StaticSPMAllocationPass>
{
    using Base = multivic::impl::StaticSPMAllocationBase<StaticSPMAllocationPass>;
    using Base::Base;

    void runOnOperation() override
    {
        ModuleOp module = getOperation();

        if (dSpmGlobalAddresses.empty() || dSpmSizes.empty() || stackSizes.empty())
        {
            LLVM_DEBUG(llvm::dbgs() << "static-spm-allocation: no hardware config provided, skipping\n");
            return;
        }

        module.walk([&](func::FuncOp funcOp) {
            for (Block &block : funcOp.getBody())
            {
                if (failed(processBlock(&block)))
                {
                    signalPassFailure();
                    return;
                }
            }
        });
    }

    LogicalResult processBlock(Block *block)
    {
        // Step 1: Assign position indices to all operations in the block
        DenseMap<Operation *, int64_t> opPositions;
        int64_t numOps = 0;
        for (Operation &op : *block)
            opPositions[&op] = numOps++;

        // Step 2: Collect alloc_spm operations grouped by core
        DenseMap<int64_t, SmallVector<BufferInterval>> coreIntervals;

        for (Operation &op : *block)
        {
            auto allocOp = dyn_cast<multivic::AllocSPMOp>(op);
            if (!allocOp)
                continue;

            MemRefType memType = allocOp.getMemref().getType();
            if (!memType.hasStaticShape())
                return allocOp.emitError("static-spm-allocation requires static shapes");

            int64_t numElements = memType.getNumElements();
            unsigned elemBits = memType.getElementType().getIntOrFloatBitWidth();
            int64_t sizeBytes = numElements * (elemBits / 8);
            int64_t coreId = allocOp.getWorkerCoreId();

            BufferInterval interval;
            interval.allocOp = allocOp;
            interval.sizeBytes = sizeBytes;
            interval.startPos = opPositions[&op];
            interval.endPos = numOps; // default: lives until end of block

            coreIntervals[coreId].push_back(interval);
        }

        if (coreIntervals.empty())
            return success();

        // Step 3: Match dealloc_spm to alloc_spm via SSA value.
        // Build the map after all push_backs to avoid pointer invalidation.
        DenseMap<Value, BufferInterval *> allocToInterval;
        for (auto &[coreId, intervals] : coreIntervals)
            for (auto &interval : intervals)
                allocToInterval[interval.allocOp.getResult()] = &interval;

        for (Operation &op : *block)
        {
            auto deallocOp = dyn_cast<multivic::DeallocSPMOp>(op);
            if (!deallocOp)
                continue;

            auto it = allocToInterval.find(deallocOp.getMemref());
            if (it != allocToInterval.end())
            {
                it->second->deallocOp = deallocOp;
                it->second->endPos = opPositions[&op];
            }
        }

        // Step 4: For each core, assign offsets using liveness-based first-fit
        DenseSet<Value> annotatedAllocs;

        for (auto &[coreId, intervals] : coreIntervals)
        {
            if (coreId < 0 || static_cast<size_t>(coreId) >= dSpmSizes.size())
            {
                return block->getParentOp()->emitError() << "Core ID " << coreId << " out of range for hardware config "
                                                         << "(have " << dSpmSizes.size() << " cores)";
            }

            int64_t spmSize = static_cast<int64_t>(dSpmSizes[coreId]);
            int64_t stackSize = static_cast<int64_t>(stackSizes[coreId]);
            int64_t heapOffset =
                (static_cast<size_t>(coreId) < heapOffsets.size()) ? static_cast<int64_t>(heapOffsets[coreId]) : 0;
            int64_t available = spmSize - stackSize - heapOffset;
            uint64_t baseAddr = dSpmGlobalAddresses[coreId] + static_cast<uint64_t>(heapOffset);

            LLVM_DEBUG(llvm::dbgs() << "Core " << coreId << ": SPM size=" << spmSize << ", stack=" << stackSize
                                    << ", heap-offset=" << heapOffset << ", available=" << available
                                    << " bytes, base=0x" << llvm::format_hex(baseAddr, 10) << "\n");

            if (failed(assignOffsets(intervals, available, baseAddr, coreId)))
                return failure();

            for (auto &interval : intervals)
                annotatedAllocs.insert(interval.allocOp.getResult());
        }

        // Step 5: Erase dealloc_spm operations whose buffers were statically assigned
        SmallVector<multivic::DeallocSPMOp> deallocsToErase;
        for (Operation &op : *block)
        {
            if (auto deallocOp = dyn_cast<multivic::DeallocSPMOp>(op))
            {
                if (annotatedAllocs.contains(deallocOp.getMemref()))
                    deallocsToErase.push_back(deallocOp);
            }
        }
        for (auto deallocOp : deallocsToErase)
            deallocOp.erase();

        return success();
    }

    /// Assign offsets to buffer intervals for a single core using liveness-based first-fit.
    ///
    /// Buffers are processed in allocation order (by start position). When a buffer's lifetime
    /// ends before the current buffer's start, its space is returned to the free list and can
    /// be reused. This reduces peak SPM usage when buffer lifetimes do not overlap.
    LogicalResult assignOffsets(SmallVector<BufferInterval> &intervals, int64_t available, uint64_t baseAddr,
                                int64_t coreId)
    {
        // Sort by start position (allocation order)
        llvm::sort(intervals, [](const BufferInterval &a, const BufferInterval &b) { return a.startPos < b.startPos; });

        // Free list: sorted list of free memory segments
        std::list<FreeSegment> freeList;
        freeList.push_back({0, available});

        // Active intervals (currently allocated, not yet freed)
        struct ActiveEntry
        {
            int64_t endPos;
            int64_t offset;
            int64_t allocatedSize;
        };
        SmallVector<ActiveEntry> active;

        constexpr int64_t kAlignment = 8;

        for (auto &interval : intervals)
        {
            // Expire active intervals whose lifetime ended before this allocation
            SmallVector<ActiveEntry> stillActive;
            for (auto &entry : active)
            {
                if (entry.endPos <= interval.startPos)
                {
                    // Buffer lifetime ended — return space to free list
                    returnToFreeList(freeList, entry.offset, entry.allocatedSize);
                    LLVM_DEBUG(llvm::dbgs() << "  Core " << coreId << ": freed offset " << entry.offset << " ("
                                            << entry.allocatedSize << " bytes)\n");
                }
                else
                {
                    stillActive.push_back(entry);
                }
            }
            active = std::move(stillActive);

            // Align allocation size
            int64_t alignedSize = llvm::alignTo(interval.sizeBytes, kAlignment);

            // First-fit: find the first free segment that fits this buffer
            bool allocated = false;
            for (auto it = freeList.begin(); it != freeList.end(); ++it)
            {
                int64_t alignedOffset = llvm::alignTo(it->offset, kAlignment);
                int64_t padding = alignedOffset - it->offset;

                if (it->size - padding >= alignedSize)
                {
                    interval.assignedOffset = alignedOffset;

                    // Carve out the used portion from the free segment
                    int64_t usedEnd = alignedOffset + alignedSize;
                    int64_t segEnd = it->offset + it->size;
                    int64_t suffixSize = segEnd - usedEnd;

                    if (padding > 0 && suffixSize > 0)
                    {
                        // Keep prefix, insert suffix after
                        it->size = padding;
                        freeList.insert(std::next(it), {usedEnd, suffixSize});
                    }
                    else if (padding > 0)
                    {
                        it->size = padding;
                    }
                    else if (suffixSize > 0)
                    {
                        it->offset = usedEnd;
                        it->size = suffixSize;
                    }
                    else
                    {
                        freeList.erase(it);
                    }

                    allocated = true;
                    break;
                }
            }

            if (!allocated)
            {
                return interval.allocOp.emitError()
                       << "SPM overflow on core " << coreId << ": cannot allocate " << interval.sizeBytes
                       << " bytes (available capacity: " << available << " bytes)";
            }

            active.push_back({interval.endPos, interval.assignedOffset, alignedSize});

            uint64_t staticAddr = baseAddr + static_cast<uint64_t>(interval.assignedOffset);
            LLVM_DEBUG(llvm::dbgs() << "  Core " << coreId << ": allocated " << interval.sizeBytes << " bytes at SPM+"
                                    << interval.assignedOffset << " (addr " << llvm::format_hex(staticAddr, 10)
                                    << "), live [" << interval.startPos << ", " << interval.endPos << ")\n");

            // Annotate the alloc op with the computed static address
            interval.allocOp->setAttr("static_address",
                                      IntegerAttr::get(IntegerType::get(interval.allocOp.getContext(), 64),
                                                       static_cast<int64_t>(staticAddr)));
        }

        return success();
    }

    /// Return a freed memory region to the free list, merging with adjacent segments.
    void returnToFreeList(std::list<FreeSegment> &freeList, int64_t offset, int64_t size)
    {
        // Find insertion point (keep list sorted by offset)
        auto it = freeList.begin();
        while (it != freeList.end() && it->offset < offset)
            ++it;

        auto inserted = freeList.insert(it, {offset, size});

        // Merge with next segment if adjacent
        auto next = std::next(inserted);
        if (next != freeList.end() && inserted->offset + inserted->size == next->offset)
        {
            inserted->size += next->size;
            freeList.erase(next);
        }

        // Merge with previous segment if adjacent
        if (inserted != freeList.begin())
        {
            auto prev = std::prev(inserted);
            if (prev->offset + prev->size == inserted->offset)
            {
                prev->size += inserted->size;
                freeList.erase(inserted);
            }
        }
    }
};

} // namespace

std::unique_ptr<Pass> mlir::multivic::createStaticSPMAllocationPass()
{
    return std::make_unique<StaticSPMAllocationPass>();
}
