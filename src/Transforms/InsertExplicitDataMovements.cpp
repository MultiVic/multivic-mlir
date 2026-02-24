#include "multivic/Dialect/MultiVicDialect.h"
#include "multivic/Transforms/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/SymbolTable.h"

#include "llvm/ADT/STLExtras.h"

#include <map>

namespace mlir::multivic
{
#define GEN_PASS_DEF_INSERTEXPLICITDATAMOVEMENTS
#include "multivic/Transforms/Passes.h.inc"
} // namespace mlir::multivic

using namespace mlir;

namespace
{
struct InsertExplicitDataMovementsPass
    : public multivic::impl::InsertExplicitDataMovementsBase<InsertExplicitDataMovementsPass>
{
    using Base = multivic::impl::InsertExplicitDataMovementsBase<InsertExplicitDataMovementsPass>;
    using Base::Base;

    const int managementCoreMemorySpaceId = 0;
    const int workerCoreMemorySpaceId = 1;

    // Update the signatures of kernel functions, so that memrefs are in memory space of the worker cores.
    // Memory space 0: Management core, memory space 1 Worker cores
    // All worker cores use the same memory space, even though they are separate in hardware. Otherwise we would need
    // different kernel functions for each core, because the kernel function signatures becomes incompatible.
    void updateKernelSignatures(ModuleOp module)
    {
        module.walk([&](func::FuncOp funcOp) {
            if (!funcOp->hasAttr("multivic.worker_kernel"))
                return;

            SmallVector<Type> newArgTypes;
            for (Type argType : funcOp.getArgumentTypes())
            {
                if (auto memRefType = dyn_cast<MemRefType>(argType))
                {
                    // Change memory space to Worker Memory (1)
                    auto newType = MemRefType::get(
                        memRefType.getShape(), memRefType.getElementType(),
                        MemRefLayoutAttrInterface(), // Dense layout (default strides), assuming this for tiles
                        IntegerAttr::get(IntegerType::get(module.getContext(), 32), workerCoreMemorySpaceId));
                    newArgTypes.push_back(newType);
                }
                else
                {
                    newArgTypes.push_back(argType);
                }
            }

            auto newFuncType = FunctionType::get(module.getContext(), newArgTypes, funcOp.getResultTypes());
            funcOp.setType(newFuncType);

            Block &entryBlock = funcOp.front();
            for (unsigned i = 0; i < entryBlock.getNumArguments(); ++i)
            {
                entryBlock.getArgument(i).setType(newArgTypes[i]);
            }
        });
    }

    void transformCallSites(ModuleOp module)
    {
        OpBuilder builder(module.getContext());

        SmallVector<func::CallOp> callsToTransform;
        module.walk([&](func::CallOp callOp) {
            auto callee = module.lookupSymbol<func::FuncOp>(callOp.getCallee());
            if (callee && callee->hasAttr("multivic.worker_kernel"))
            {
                callsToTransform.push_back(callOp);
            }
        });

        for (func::CallOp callOp : callsToTransform)
        {
            func::FuncOp callee = module.lookupSymbol<func::FuncOp>(callOp.getCallee());
            builder.setInsertionPoint(callOp);

            // 1. Get Worker Core ID
            // Default to 0 if missing (should not happen with correct pipeline)
            int64_t coreIdVal = 0;
            if (auto attr = callOp->getAttrOfType<IntegerAttr>("multivic.worker_core_id"))
            {
                coreIdVal = attr.getInt();
            }
            IntegerAttr coreIdAttr = builder.getI64IntegerAttr(coreIdVal);

            SmallVector<Value> newOperands;
            SmallVector<std::pair<Value, Value>> copyInPairs; // {Src(Host), Dst(SPM)}
            SmallVector<Value> spmBuffersToDealloc;
            SmallVector<std::pair<Value, Value>> copyOutPairs; // {Src(SPM), Dst(Host)}

            for (unsigned i = 0; i < callOp.getNumOperands(); ++i)
            {
                Value hostArg = callOp.getOperand(i);

                StringAttr accessAttr = callee.getArgAttrOfType<StringAttr>(i, "multivic.access");
                StringRef accessMode = accessAttr ? accessAttr.getValue() : "read";

                if (!isa<MemRefType>(hostArg.getType()))
                {
                    newOperands.push_back(hostArg);
                    continue;
                }

                auto hostMemType = cast<MemRefType>(hostArg.getType());

                // Define SPM Type
                auto spmType = MemRefType::get(
                    hostMemType.getShape(), hostMemType.getElementType(),
                    MemRefLayoutAttrInterface(), // Dense layout (default strides), assuming this for tiles
                    builder.getI32IntegerAttr(workerCoreMemorySpaceId));

                // A. Alloc SPM (multivic.alloc_spm)
                // ---------------------------------------------------------
                // Gather dynamic sizes if needed
                SmallVector<Value> dynamicSizes;
                for (unsigned d = 0; d < hostMemType.getRank(); ++d)
                {
                    if (hostMemType.isDynamicDim(d))
                    {
                        dynamicSizes.push_back(builder.create<memref::DimOp>(callOp.getLoc(), hostArg, d));
                    }
                }

                // Create custom Alloc Op
                // Arguments: dynamicSizes, worker_core_id, alignment (optional)
                Value spmBuf =
                    builder.create<multivic::AllocSPMOp>(callOp.getLoc(), spmType, dynamicSizes, coreIdAttr,
                                                         /*alignment=*/nullptr // Or builder.getI64IntegerAttr(64)
                    );

                spmBuffersToDealloc.push_back(spmBuf);
                newOperands.push_back(spmBuf);

                // B. Copy In (Host -> SPM)
                // ---------------------------------------------------------
                if (accessMode == "read" || accessMode == "read_write")
                {
                    copyInPairs.push_back({hostArg, spmBuf});
                }

                // Track for Copy Out
                if (accessMode == "write" || accessMode == "read_write")
                {
                    copyOutPairs.push_back({spmBuf, hostArg});
                }
            }

            for (auto [src, dst] : copyInPairs)
            {
                builder.create<memref::CopyOp>(callOp.getLoc(), src, dst);
            }

            // 2. Create New Call
            auto newCall = builder.create<func::CallOp>(callOp.getLoc(), callee, newOperands);
            // We can preserve the generic attribute, but the custom ops now hold the ID too.
            newCall->setAttr("multivic.worker_core_id", coreIdAttr);

            // 3. Wait Operation (multivic.wait_worker)
            // ---------------------------------------------------------
            builder.create<multivic::WaitWorkerOp>(callOp.getLoc(), coreIdAttr);

            // 4. Copy Out (SPM -> Host)
            // ---------------------------------------------------------
            for (auto [src, dst] : copyOutPairs)
            {
                builder.create<memref::CopyOp>(callOp.getLoc(), src, dst);
            }

            // 5. Dealloc SPM (multivic.dealloc_spm)
            // ---------------------------------------------------------
            for (Value spmBuf : spmBuffersToDealloc)
            {
                builder.create<multivic::DeallocSPMOp>(callOp.getLoc(), spmBuf, coreIdAttr);
            }

            callOp.erase();
        }
    }

    void runOnOperation() override
    {
        ModuleOp module = getOperation();
        updateKernelSignatures(module);
        transformCallSites(module);
    }
};
} // namespace

std::unique_ptr<Pass> mlir::multivic::createInsertExplicitDataMovementsPass()
{
    return std::make_unique<InsertExplicitDataMovementsPass>();
}
