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

    struct CoreResources
    {
        SmallVector<Value> spmBuffers;
    };

    void runOnOperation() override
    {
        ModuleOp module = getOperation();
        SymbolTable symbolTable(module);
        MLIRContext *ctx = &getContext();

        // 1. Canonicalize Kernels (Update signatures to MemRef)
        std::vector<func::FuncOp> kernels;
        module.walk([&](func::FuncOp funcOp) {
            if (funcOp->hasAttr("multivic.worker_kernel"))
                kernels.push_back(funcOp);
        });

        for (func::FuncOp kernel : kernels)
        {
            SmallVector<Type> inputTypes;
            for (Type t : kernel.getArgumentTypes())
            {
                if (auto mrt = dyn_cast<MemRefType>(t))
                    inputTypes.push_back(MemRefType::get(mrt.getShape(), mrt.getElementType()));
                else
                    inputTypes.push_back(t);
            }
            // Kernels return void in this model
            kernel.setType(FunctionType::get(ctx, inputTypes, {}));

            Block &entry = kernel.front();
            for (unsigned i = 0; i < entry.getNumArguments(); ++i)
                entry.getArgument(i).setType(inputTypes[i]);
        }

        // 2. Process Loops
        // We look for scf.for loops created by the previous pass
        module.walk([&](scf::ForOp loop) { processLoop(loop, symbolTable); });
    }

    void processLoop(scf::ForOp loop, SymbolTable &symbolTable)
    {
        // Map: CoreID -> Buffers allocated for this iteration
        std::map<int64_t, CoreResources> resources;
        Block *body = loop.getBody();
        OpBuilder allocBuilder(&body->front()); // Insert at top of loop

        // A. ALLOCATION PHASE
        // Scan body for calls to find what we need to allocate
        loop.walk([&](func::CallOp callOp) {
            if (!callOp->hasAttr("multivic.worker_core_id"))
                return;
            int64_t coreId = callOp->getAttrOfType<IntegerAttr>("multivic.worker_core_id").getInt();

            // Only allocate once per core per loop iteration
            if (resources.count(coreId))
                return;

            func::FuncOp kernel = symbolTable.lookup<func::FuncOp>(callOp.getCallee());
            auto coreIdAttr = allocBuilder.getI64IntegerAttr(coreId);
            CoreResources &res = resources[coreId];

            for (Type t : kernel.getArgumentTypes())
            {
                if (auto memT = dyn_cast<MemRefType>(t))
                {
                    auto alloc = allocBuilder.create<multivic::AllocSPMOp>(callOp.getLoc(), memT, ValueRange{},
                                                                           coreIdAttr, IntegerAttr());
                    res.spmBuffers.push_back(alloc);
                }
                else
                {
                    res.spmBuffers.push_back(nullptr);
                }
            }
        });

        // B. LAUNCH PHASE (Replace Calls)
        loop.walk([&](func::CallOp callOp) {
            if (!callOp->hasAttr("multivic.worker_core_id"))
                return;
            int64_t coreId = callOp->getAttrOfType<IntegerAttr>("multivic.worker_core_id").getInt();

            OpBuilder b(callOp);
            func::FuncOp kernel = symbolTable.lookup<func::FuncOp>(callOp.getCallee());
            CoreResources &res = resources[coreId];
            SmallVector<Value> newArgs;

            for (auto [idx, opArg] : llvm::enumerate(callOp.getOperands()))
            {
                Value spmBuf = res.spmBuffers[idx];
                if (spmBuf)
                {
                    // Check access type
                    StringRef access = "read_write";
                    if (auto attr = kernel.getArgAttrOfType<StringAttr>(idx, "multivic.access"))
                        access = attr.getValue();

                    // COPY IN (Host -> SPM)
                    if (access != "write" && access != "temp_var")
                    {
                        b.create<memref::CopyOp>(callOp.getLoc(), opArg, spmBuf);
                    }

                    // Cast if needed (Static vs Dynamic)
                    if (spmBuf.getType() != kernel.getArgumentTypes()[idx])
                    {
                        Value cast = b.create<memref::CastOp>(callOp.getLoc(), kernel.getArgumentTypes()[idx], spmBuf);
                        newArgs.push_back(cast);
                    }
                    else
                    {
                        newArgs.push_back(spmBuf);
                    }
                }
                else
                {
                    newArgs.push_back(opArg);
                }
            }

            auto newCall = b.create<func::CallOp>(callOp.getLoc(), callOp.getCallee(), TypeRange{}, newArgs);
            newCall->setAttrs(callOp->getAttrs());
            callOp.erase();
        });

        // C. SYNC PHASE (CopyOut + Dealloc around explicit waits)
        loop.walk([&](multivic::WaitWorkerOp waitOp) {
            int64_t coreId = waitOp.getWorkerCoreId();
            auto resIt = resources.find(coreId);
            if (resIt == resources.end())
                return;
            CoreResources &res = resIt->second;

            OpBuilder b(waitOp);
            auto coreIdAttr = b.getI64IntegerAttr(coreId);

            // Find the buffer corresponding to the kernel output (heuristic: match dest shape)
            auto findCopyOut = [&](Operation *start) -> memref::CopyOp {
                for (Operation *cursor = start->getNextNode(); cursor; cursor = cursor->getNextNode())
                {
                    if (auto nextWait = dyn_cast<multivic::WaitWorkerOp>(cursor))
                        break; // Do not cross into the next core's sync block
                    if (isa<scf::YieldOp>(cursor))
                        break;
                    if (auto copy = dyn_cast<memref::CopyOp>(cursor))
                        return copy;
                }
                return memref::CopyOp();
            };

            memref::CopyOp copyOp = findCopyOut(waitOp.getOperation());

            if (copyOp)
            {
                Value spmOutput = nullptr;
                Type destType = copyOp.getTarget().getType();
                for (Value buf : llvm::reverse(res.spmBuffers))
                {
                    if (buf && cast<MemRefType>(buf.getType()).getShape() == cast<MemRefType>(destType).getShape())
                    {
                        spmOutput = buf;
                        break;
                    }
                }

                if (spmOutput)
                    copyOp.setOperand(0, spmOutput);
            }

            // Deallocate SPM buffers after the copy (or immediately after wait if copy missing)
            Operation *insertAfter = copyOp ? static_cast<Operation *>(copyOp.getOperation())
                                            : static_cast<Operation *>(waitOp.getOperation());
            OpBuilder cleanupBuilder(waitOp);
            cleanupBuilder.setInsertionPointAfter(insertAfter);
            for (Value buf : res.spmBuffers)
            {
                if (buf)
                    cleanupBuilder.create<multivic::DeallocSPMOp>(waitOp.getLoc(), buf, coreIdAttr);
            }
        });
    }
};
} // namespace

std::unique_ptr<Pass> mlir::multivic::createInsertExplicitDataMovementsPass()
{
    return std::make_unique<InsertExplicitDataMovementsPass>();
}
