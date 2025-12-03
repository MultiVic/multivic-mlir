#include "multivic/Utils.h"

#include "multivic/Dialect/MultiVicDialect.h"

// MLIR Pipeline includes
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"

#include "multivic/Transforms/Passes.h"

// MLIR to LLVM IR includes
#include "mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Export.h"

// LLVM code generation includes
#include "llvm/IR/LegacyPassManager.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/Target/TargetOptions.h"
#include "llvm/TargetParser/Host.h"

namespace multivic
{

std::unique_ptr<llvm::Module> convertMLIRToLLVMIR(mlir::MLIRContext *mlirContextPtr, llvm::LLVMContext *llvmContextPtr,
                                                  mlir::OwningOpRef<mlir::ModuleOp> &mlirModule)
{
    mlir::registerBuiltinDialectTranslation(*mlirContextPtr);
    mlir::registerLLVMDialectTranslation(*mlirContextPtr);

    std::unique_ptr<llvm::Module> llvmModule = mlir::translateModuleToLLVMIR(*mlirModule, *llvmContextPtr);
    if (!llvmModule)
    {
        llvm::errs() << "Failed to translate MLIR module to LLVM IR module.\n";
        exit(1);
    }

    llvm::outs() << "Successfully generated LLVM IR module.\n";

    return llvmModule;
}

void generateObjectFile(llvm::Module &llvmModule, const std::string &outputFilename, const TargetArchEnum targetArch)
{
    std::string targetTripleStr;
    std::string cpu;
    std::string features;
    std::optional<llvm::Reloc::Model> relocModel;

    if (targetArch == HOST)
    {
        // Setup LLVM target machine
        LLVMInitializeX86TargetInfo();
        LLVMInitializeX86Target();
        LLVMInitializeX86TargetMC();
        LLVMInitializeX86AsmPrinter();
        LLVMInitializeX86AsmParser();

        targetTripleStr = llvm::sys::getDefaultTargetTriple();
        cpu = "generic";
        features = "";
        relocModel = std::optional<llvm::Reloc::Model>(llvm::Reloc::Model::PIC_);
    }
    else if (targetArch == RISCV32_BAREMETAL || targetArch == MULTIVIC)
    {
        // Setup LLVM target machine
        LLVMInitializeRISCVTargetInfo();
        LLVMInitializeRISCVTarget();
        LLVMInitializeRISCVTargetMC();
        LLVMInitializeRISCVAsmPrinter();
        LLVMInitializeRISCVAsmParser();

        targetTripleStr = "riscv32-unknown-elf";
        cpu = "generic";
        features = "+m,+a,+f";
        relocModel = std::optional<llvm::Reloc::Model>(llvm::Reloc::Model::Static);
    }
    else
    {
        llvm::errs() << "Unsupported target architecture: " << targetArch << "\n";
        exit(1);
    }

    // Get the target triple
    llvm::Triple targetTriple(targetTripleStr);
    llvmModule.setTargetTriple(targetTriple);

    // Lookup the target in the registry
    std::string error;
    auto target = llvm::TargetRegistry::lookupTarget(targetTriple, error);
    if (!target)
    {
        llvm::errs() << "Failed to lookup target: " << error << "\n";
        exit(1);
    }

    llvm::outs() << "Compiling for target triple: " << targetTripleStr << "\n";

    // Create the target machine
    llvm::TargetOptions targetOptions;
    auto *targetMachine = target->createTargetMachine(targetTriple, cpu, features, targetOptions, relocModel);

    llvmModule.setDataLayout(targetMachine->createDataLayout());

    // Setup the output file
    std::error_code ec;
    llvm::raw_fd_ostream dest(outputFilename, ec, llvm::sys::fs::OpenFlags::OF_None);
    if (ec)
    {
        llvm::errs() << "Failed to open output file: " << ec.message() << "\n";
        exit(1);
    }

    // Create a pass manager to emit the object code
    llvm::legacy::PassManager pass;
    auto fileType = llvm::CodeGenFileType::ObjectFile;

    if (targetMachine->addPassesToEmitFile(pass, dest, nullptr, fileType))
    {
        llvm::errs() << "Target machine can't emit a file of this type\n";
        exit(1);
    }

    pass.run(llvmModule);
    dest.flush();

    llvm::outs() << "Successfully emitted object file: " << outputFilename << "\n";
}

void writeLLVMIRToFile(llvm::Module &llvmModule, const std::string &filename)
{
    std::error_code ec;
    llvm::raw_fd_ostream llvmIRFile(filename, ec, llvm::sys::fs::OpenFlags::OF_None);
    if (ec)
    {
        llvm::errs() << "Failed to open LLVM IR output file: " << ec.message() << "\n";
        exit(1);
    }
    llvmModule.print(llvmIRFile, nullptr);
    llvm::outs() << "Wrote intermediate LLVM IR to: " << filename << "\n";
}

} // namespace multivic
