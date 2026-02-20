#include "multivic/Utils.h"

#include "multivic/Dialect/MultiVicDialect.h"

// MLIR Pipeline includes
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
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
// LLVM optimization pipeline (new pass manager)
#include "llvm/Passes/OptimizationLevel.h"
#include "llvm/Passes/PassBuilder.h"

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

static void initLLVMForTarget(TargetArchEnum arch)
{
    if (arch == HOST)
    {
        LLVMInitializeX86TargetInfo();
        LLVMInitializeX86Target();
        LLVMInitializeX86TargetMC();
        LLVMInitializeX86AsmPrinter();
        LLVMInitializeX86AsmParser();
    }
    else if (arch == RISCV32_BAREMETAL || arch == MULTIVIC)
    {
        LLVMInitializeRISCVTargetInfo();
        LLVMInitializeRISCVTarget();
        LLVMInitializeRISCVTargetMC();
        LLVMInitializeRISCVAsmPrinter();
        LLVMInitializeRISCVAsmParser();
    }
}

static TargetConfig makeTargetConfig(TargetArchEnum arch, bool vectorized)
{
    TargetConfig cfg{};
    if (arch == HOST)
    {
        cfg.tripleStr = llvm::sys::getDefaultTargetTriple();
        cfg.cpu = "generic";
        cfg.features = "";
        cfg.reloc = llvm::Reloc::Model::PIC_;
        // abiName left empty
    }
    else if (arch == RISCV32_BAREMETAL || arch == MULTIVIC)
    {
        cfg.tripleStr = "riscv32-unknown-elf";
        cfg.cpu = vectorized ? "generic-rv32" : "generic";
        cfg.features = vectorized ? "+m,+f,+zve32f,+zvl512b" : "+m,+f";
        cfg.reloc = llvm::Reloc::Model::Static;
        cfg.abiName = "ilp32f";
    }
    else
    {
        llvm::errs() << "Unsupported target architecture: " << arch << "\n";
        exit(1);
    }
    return cfg;
}

static std::unique_ptr<llvm::TargetMachine> makeTargetMachine(
    const llvm::Target &target, const TargetConfig &cfg, llvm::CodeGenOptLevel cgOpt = llvm::CodeGenOptLevel::Default)
{
    llvm::TargetOptions topts;
    if (!cfg.abiName.empty())
        topts.MCOptions.ABIName = cfg.abiName;
    return std::unique_ptr<llvm::TargetMachine>(target.createTargetMachine(
        llvm::Triple(cfg.tripleStr), cfg.cpu, cfg.features, topts, cfg.reloc, std::nullopt, cgOpt));
}

static void runO3Optimizations(llvm::Module &module, llvm::TargetMachine *TM)
{
    llvm::LoopAnalysisManager LAM;
    llvm::FunctionAnalysisManager FAM;
    llvm::CGSCCAnalysisManager CGAM;
    llvm::ModuleAnalysisManager MAM;

    llvm::PassBuilder PB(TM);
    PB.registerModuleAnalyses(MAM);
    PB.registerCGSCCAnalyses(CGAM);
    PB.registerFunctionAnalyses(FAM);
    PB.registerLoopAnalyses(LAM);
    PB.crossRegisterProxies(LAM, FAM, CGAM, MAM);

    llvm::ModulePassManager MPM = PB.buildPerModuleDefaultPipeline(llvm::OptimizationLevel::O3);
    MPM.run(module, MAM);
}

static void emitObject(llvm::Module &module, llvm::TargetMachine *TM, llvm::StringRef outputFilename)
{
    std::error_code ec;
    llvm::raw_fd_ostream dest(outputFilename, ec, llvm::sys::fs::OpenFlags::OF_None);
    if (ec)
    {
        llvm::errs() << "Failed to open output file: " << ec.message() << "\n";
        exit(1);
    }
    llvm::legacy::PassManager PM;
    auto fileType = llvm::CodeGenFileType::ObjectFile;
    if (TM->addPassesToEmitFile(PM, dest, nullptr, fileType))
    {
        llvm::errs() << "Target machine can't emit a file of this type\n";
        exit(1);
    }
    PM.run(module);
    dest.flush();
}

void generateObjectFile(llvm::Module &llvmModule, const std::string &outputFilename, const TargetArchEnum targetArch)
{
    initLLVMForTarget(targetArch);
    auto cfg = makeTargetConfig(targetArch, false);

    llvm::Triple triple(cfg.tripleStr);
    llvmModule.setTargetTriple(triple);

    std::string error;
    auto target = llvm::TargetRegistry::lookupTarget(triple, error);
    if (!target)
    {
        llvm::errs() << "Failed to lookup target: " << error << "\n";
        exit(1);
    }
    llvm::outs() << "Compiling for target triple: " << cfg.tripleStr << "\n";

    auto TM = makeTargetMachine(*target, cfg, llvm::CodeGenOptLevel::Default);
    llvmModule.setDataLayout(TM->createDataLayout());

    emitObject(llvmModule, TM.get(), outputFilename);
    llvm::outs() << "Successfully emitted object file: " << outputFilename << "\n";
}

void generateObjectFileVectorized(llvm::Module &llvmModule, const std::string &outputFilename,
                                  const TargetArchEnum targetArch)
{
    initLLVMForTarget(targetArch);
    auto cfg = makeTargetConfig(targetArch, true);

    llvm::Triple triple(cfg.tripleStr);
    llvmModule.setTargetTriple(triple);

    std::string error;
    auto target = llvm::TargetRegistry::lookupTarget(triple, error);
    if (!target)
    {
        llvm::errs() << "Failed to lookup target: " << error << "\n";
        exit(1);
    }
    llvm::outs() << "Compiling (vectorized) for target triple: " << cfg.tripleStr << "\n";

    auto TM = makeTargetMachine(*target, cfg, llvm::CodeGenOptLevel::Default);
    llvmModule.setDataLayout(TM->createDataLayout());

    runO3Optimizations(llvmModule, TM.get());

    emitObject(llvmModule, TM.get(), outputFilename);
    llvm::outs() << "Successfully emitted vectorized object file: " << outputFilename << "\n";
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
