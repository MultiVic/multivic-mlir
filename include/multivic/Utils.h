#ifndef MULTIVIC_UTILS_H
#define MULTIVIC_UTILS_H
#include "mlir/IR/BuiltinOps.h"
#include "llvm/IR/Module.h"
#include "llvm/Passes/OptimizationLevel.h"

// TODO separate namespace for Utils and main, to separate this from the multivic dialect and passes
namespace multivic
{
enum TargetArchEnum
{
    HOST,
    RISCV32_BAREMETAL,
    MULTIVIC
};

struct TargetConfig
{
    std::string tripleStr;
    std::string cpu;
    std::string features;
    std::string abiName; // empty => default
    std::optional<llvm::Reloc::Model> reloc;
};

std::unique_ptr<llvm::Module> convertMLIRToLLVMIR(mlir::MLIRContext *mlirContextPtr, llvm::LLVMContext *llvmContextPtr,
                                                  mlir::OwningOpRef<mlir::ModuleOp> &mlirModule);
void generateObjectFile(llvm::Module &llvmModule, const std::string &outputFilename, const TargetArchEnum targetArch,
                        llvm::OptimizationLevel optLevel = llvm::OptimizationLevel::O0,
                        const std::string &debugIRPath = "");

// Emit object file after running LLVM middle-end optimizations (O3),
// enabling autovectorization when supported by the target.
// Intended for performance-critical worker modules (e.g., RISC-V Vector).
void generateObjectFileVectorized(llvm::Module &llvmModule, const std::string &outputFilename,
                                  const TargetArchEnum targetArch);

void writeLLVMIRToFile(llvm::Module &llvmModule, const std::string &filename);

void exportWorkerKernelSnippets(mlir::OwningOpRef<mlir::ModuleOp> &workerModule, const std::string &outputDir);
void exportWorkerKernelSnippets(llvm::Module &llvmModule, const std::string &outputDir);

void exportManagementComputeSnippets(llvm::Module &llvmModule, const std::string &outputDir);

} // namespace multivic

#endif // MULTIVIC_UTILS_H
