#ifndef MULTIVIC_UTILS_H
#define MULTIVIC_UTILS_H
#include "mlir/IR/BuiltinOps.h"
#include "llvm/IR/Module.h"

// TODO separate namespace for Utils and main, to separate this from the multivic dialect and passes
namespace multivic
{
enum TargetArchEnum
{
    HOST,
    RISCV32_BAREMETAL
};

void applyMLIRPipelineWithSplit(mlir::MLIRContext *mlirContextPtr, mlir::OwningOpRef<mlir::ModuleOp> &module,
                                const std::string &intermediateIRDir,
                                mlir::OwningOpRef<mlir::ModuleOp> &workerCoresModule,
                                mlir::OwningOpRef<mlir::ModuleOp> &managementCoreModule);

void applyMLIRPipelineWorkerCores(mlir::MLIRContext *mlirContextPtr, mlir::OwningOpRef<mlir::ModuleOp> &module,
                                  const std::string &intermediateIRDir);

void applyMLIRPipelineManagementCore(mlir::MLIRContext *mlirContextPtr, mlir::OwningOpRef<mlir::ModuleOp> &module,
                                     const std::string &intermediateIRDir);

std::unique_ptr<llvm::Module> convertMLIRToLLVMIR(mlir::MLIRContext *mlirContextPtr, llvm::LLVMContext *llvmContextPtr,
                                                  mlir::OwningOpRef<mlir::ModuleOp> &mlirModule);
void generateObjectFile(llvm::Module &llvmModule, const std::string &outputFilename, const TargetArchEnum targetArch);

void writeLLVMIRToFile(llvm::Module &llvmModule, const std::string &filename);
} // namespace multivic

#endif // MULTIVIC_UTILS_H
