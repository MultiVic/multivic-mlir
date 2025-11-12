#ifndef MVM_UTILS_H
#define MVM_UTILS_H
#include "mlir/IR/BuiltinOps.h"
#include "llvm/IR/Module.h"

namespace mvm
{
enum TargetArchEnum
{
    HOST,
    RISCV32_BAREMETAL
};

void applyMLIRPipeline(mlir::MLIRContext *mlirContextPtr, mlir::OwningOpRef<mlir::ModuleOp> &module,
                       const std::string &intermediateIRDir);
std::unique_ptr<llvm::Module> convertMLIRToLLVMIR(mlir::MLIRContext *mlirContextPtr, llvm::LLVMContext *llvmContextPtr,
                                                  mlir::OwningOpRef<mlir::ModuleOp> &mlirModule);
void generateObjectFile(llvm::Module &llvmModule, const std::string &outputFilename, const TargetArchEnum targetArch);

void writeLLVMIRToFile(llvm::Module &llvmModule, const std::string &filename);
} // namespace mvm

#endif // MVM_UTILS_H
