#include "multivic/Dialect/MultiVicDialect.h"
#include "multivic/Transforms/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/SymbolTable.h"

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

    // Inherit constructors from the base class
    using Base::Base;

    void runOnOperation() override
    {
        ModuleOp module = getOperation();
        SymbolTable symbolTable(module);
        MLIRContext *ctx = &getContext();

        // Identify all Worker Kernels
        std::vector<func::FuncOp> kernels;
        module.walk([&](func::FuncOp funcOp) {
            if (funcOp->hasAttr("multivic.worker_kernel"))
            {
                kernels.push_back(funcOp);
            }
        });

        for (func::FuncOp kernel : kernels)
        {
            // Create canonical type for kernel input types
            SmallVector<Type> canonicalInputTypes;
            for (Type t : kernel.getArgumentTypes())
            {
                if (auto mrt = dyn_cast<MemRefType>(t))
                {
                    // Ensure we keep the shape (likely dynamic) but strip affine maps
                    canonicalInputTypes.push_back(MemRefType::get(mrt.getShape(), mrt.getElementType()));
                }
                else
                {
                    canonicalInputTypes.push_back(t);
                }
            }

            // Same canonicallization for result types
            SmallVector<Type> canonicalResultTypes;
            for (Type t : kernel.getResultTypes())
            {
                if (auto mrt = dyn_cast<MemRefType>(t))
                {
                    canonicalResultTypes.push_back(MemRefType::get(mrt.getShape(), mrt.getElementType()));
                }
                else
                {
                    canonicalResultTypes.push_back(t);
                }
            }

            // --- Update the Kernel (Callee) ---
            // Update the function type to use the canonical types
            auto newFuncType = FunctionType::get(ctx, canonicalInputTypes, canonicalResultTypes);
            kernel.setType(newFuncType);

            // Update the entry block arguments to match
            Block &entryBlock = kernel.front();
            for (unsigned i = 0; i < entryBlock.getNumArguments(); ++i)
            {
                entryBlock.getArgument(i).setType(canonicalInputTypes[i]);
            }

            // --- Update all Call Sites (Host) ---
            // Find all calls to this kernel and insert the data movement adapters
            auto uses = symbolTable.getSymbolUses(kernel, module);
            if (!uses)
                continue;

            // Collect calls to vector to avoid iterator invalidation
            std::vector<func::CallOp> callsToUpdate;
            for (auto use : *uses)
            {
                if (auto callOp = dyn_cast<func::CallOp>(use.getUser()))
                {
                    callsToUpdate.push_back(callOp);
                }
            }

            for (func::CallOp callOp : callsToUpdate)
            {
                OpBuilder builder(callOp);
                Location loc = callOp.getLoc();

                // Values passed to the call (dynamic shapes)
                SmallVector<Value> newCallArgs;
                // Hold the actual buffers allocated (static types)
                SmallVector<Value> allocatedBuffers;

                int64_t worker_core_id = 0;
                if (callOp->hasAttr("multivic.worker_core_id"))
                {
                    worker_core_id = callOp->getAttrOfType<IntegerAttr>("multivic.worker_core_id").getInt();
                }
                auto workerCoreIdAttr = builder.getI64IntegerAttr(worker_core_id);

                // 1. Alloc & Copy (Host -> Scratchpad)
                for (auto [idx, pair] : llvm::enumerate(llvm::zip(callOp.getOperands(), canonicalInputTypes)))
                {
                    auto [operand, canonicalType] = pair;

                    // Check access mode from Callee
                    StringRef access = "read_write"; // Default to read_write

                    // Peak through cast to find static source
                    Value sourceBuffer = operand;
                    MemRefType allocationType = dyn_cast<MemRefType>(canonicalType);

                    while (auto castOp = sourceBuffer.getDefiningOp<memref::CastOp>())
                    {
                        sourceBuffer = castOp.getSource();
                    }

                    // Determine allocation type
                    if (auto staticSourceType = dyn_cast<MemRefType>(sourceBuffer.getType()))
                    {
                        if (staticSourceType.hasStaticShape() && allocationType)
                        {
                            // Create a MemRefType with the STATIC shape but generic layout
                            allocationType =
                                MemRefType::get(staticSourceType.getShape(), staticSourceType.getElementType());
                        }
                    }

                    // Attempt to get the attribute
                    if (auto attr = kernel.getArgAttrOfType<StringAttr>(idx, "multivic.access"))
                    {
                        access = attr.getValue();
                    }

                    if (allocationType)
                    {
                        auto allocOp = builder.create<multivic::AllocSPMOp>(loc, allocationType, ValueRange{},
                                                                            workerCoreIdAttr, IntegerAttr());

                        Value scratchpad = allocOp.getMemref();
                        allocatedBuffers.push_back(scratchpad);

                        // SMART COPY IN:
                        // Copy if it is "read" OR "read_write".
                        // Do NOT copy if it is "write" (Result Buffer).
                        if (access == "read" || access == "read_write")
                        {
                            builder.create<memref::CopyOp>(loc, operand, allocOp.getMemref());
                        }

                        if (scratchpad.getType() != canonicalType)
                        {
                            Value castArg = builder.create<memref::CastOp>(loc, canonicalType, scratchpad);
                            newCallArgs.push_back(castArg);
                        }
                        else
                        {
                            newCallArgs.push_back(scratchpad);
                        }
                    }
                    else
                    {
                        // Pass through non-memref args (e.g. indices)
                        newCallArgs.push_back(operand);
                        allocatedBuffers.push_back(operand);
                    }
                }

                // 2. Perform the Call (Canonical -> Canonical)
                auto newCallOp =
                    builder.create<func::CallOp>(loc, kernel.getSymName(), canonicalResultTypes, newCallArgs);
                // Preserve attributes from the original call operation
                newCallOp->setAttrs(callOp->getAttrs());

                // Find latest possible insertion point for wait, copy-back and dealloc
                // Before the next call on the same worker core or before the results are used
                // TODO
                builder.setInsertionPointAfter(newCallOp);

                // Wait for completion of the launched worker
                builder.create<multivic::WaitWorkerOp>(loc, workerCoreIdAttr);

                // 3. Copy Back (Scratchpad -> Host)
                // In bufferization, output buffers are usually passed as args.
                // We copy from the scratchpad buffer back to the original host buffer.
                int argIdx = 0;
                for (Value originalOperand : callOp.getOperands())
                {
                    Value sourceBuffer = originalOperand;
                    if (auto castOp = originalOperand.getDefiningOp<memref::CastOp>())
                    {
                        sourceBuffer = castOp.getSource();
                    }

                    if (isa<MemRefType>(sourceBuffer.getType()))
                    {
                        Value spadBuffer = allocatedBuffers[argIdx];

                        // Default to "write" if no attribute is found, ensuring copy-back
                        StringRef access = "read_write"; // Default to read_write

                        // Check the attribute on the kernel function
                        if (auto attr = kernel.getArgAttrOfType<StringAttr>(argIdx, "multivic.access"))
                        {
                            access = attr.getValue();
                        }

                        // SMART COPY BACK logic:
                        // Copy if "write" (Result) OR "read_write" (Accumulator/In-Out)
                        // Do NOT copy if "read" (Input)
                        if (access == "write" || access == "read_write")
                        {
                            builder.create<memref::CopyOp>(loc, spadBuffer, sourceBuffer);
                        }
                    }
                    argIdx++;
                }

                // 4. Dealloc
                for (Value buffer : allocatedBuffers)
                {
                    if (isa<MemRefType>(buffer.getType()))
                    {
                        builder.create<multivic::DeallocSPMOp>(loc, buffer, workerCoreIdAttr);
                    }
                }

                // 5. Reconnect Host Dataflow
                // The old call returned 'Strided MemRefs'. The new call returns 'Canonical MemRefs'.
                // To replace uses, we must Cast the new Canonical results back to Strided.
                if (callOp.getNumResults() > 0)
                {
                    SmallVector<Value> replacements;
                    for (auto [newResult, oldResult] : llvm::zip(newCallOp.getResults(), callOp.getResults()))
                    {
                        if (newResult.getType() != oldResult.getType())
                        {
                            Value cast = builder.create<memref::CastOp>(loc, oldResult.getType(), newResult);
                            replacements.push_back(cast);
                        }
                        else
                        {
                            replacements.push_back(newResult);
                        }
                    }
                    callOp->replaceAllUsesWith(replacements);
                }

                callOp.erase();
            }
        }
    }
};
} // namespace

std::unique_ptr<Pass> mlir::multivic::createInsertExplicitDataMovementsPass()
{
    return std::make_unique<InsertExplicitDataMovementsPass>();
}
