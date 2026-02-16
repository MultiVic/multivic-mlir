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
void generateObjectFile(llvm::Module &llvmModule, const std::string &outputFilename, const TargetArchEnum targetArch);

// Emit object file after running LLVM middle-end optimizations (O3),
// enabling autovectorization when supported by the target.
// Intended for performance-critical worker modules (e.g., RISC-V Vector).
void generateObjectFileVectorized(llvm::Module &llvmModule, const std::string &outputFilename,
                                  const TargetArchEnum targetArch);

void writeLLVMIRToFile(llvm::Module &llvmModule, const std::string &filename);

void produceWCETInformation(mlir::OwningOpRef<mlir::ModuleOp> &managementModule,
                            mlir::OwningOpRef<mlir::ModuleOp> &workerModule, const std::string &outputFilename);

void addLineWCETInfo(llvm::raw_fd_ostream &wcetInfoFile, const std::string &operationName, const unsigned wcetCycles,
                     const std::optional<unsigned> startAfterId);

} // namespace multivic

#endif // MULTIVIC_UTILS_H
