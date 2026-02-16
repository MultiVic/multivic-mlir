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

void produceWCETInformation(mlir::OwningOpRef<mlir::ModuleOp> &managementModule,
                            mlir::OwningOpRef<mlir::ModuleOp> &workerModule, const std::string &outputFilename)
{
    std::error_code ec;
    llvm::raw_fd_ostream wcetInfoFile(outputFilename, ec, llvm::sys::fs::OpenFlags::OF_None);
    if (ec)
    {
        llvm::errs() << "Failed to open WCET information output file: " << ec.message() << "\n";
        exit(1);
    }

    // Write CSV header
    wcetInfoFile << "id, operation, wcet_cycles, start_after_id\n";

    // Iterate over all operations in the management module
    managementModule->walk([&](mlir::Operation *op) {
        if (auto copyOp = mlir::dyn_cast<mlir::memref::CopyOp>(op))
        {
            int64_t sourceSpace = copyOp.getSource().getType().getMemorySpaceAsInt();
            int64_t targetSpace = copyOp.getTarget().getType().getMemorySpaceAsInt();

            if (sourceSpace == 1 || targetSpace == 1)
            {
                std::string opName;
                if (sourceSpace == 1 && targetSpace == 1)
                {
                    opName = "copy:worker-to-worker";
                }
                else if (sourceSpace == 1)
                {
                    opName = "copy:worker-to-main";
                }
                else
                {
                    opName = "copy:main-to-worker";
                }

                auto memRefType = mlir::cast<mlir::MemRefType>(copyOp.getSource().getType());

                std::string sizeStr;
                if (memRefType.getRank() == 0)
                {
                    sizeStr = "scalar";
                }
                else
                {
                    llvm::SmallVector<std::string> dims;
                    for (auto dim : memRefType.getShape())
                    {
                        dims.push_back(std::to_string(dim));
                    }
                    sizeStr = llvm::join(dims, "x");
                }
                std::string typeStr = std::to_string(memRefType.getElementTypeBitWidth());

                // This is a copy operation involving the memory space of the worker cores
                // TODO Calculate WCET based on size of copy and type
                // TODO Find the dependencies of this copy operation and use the id of the last dependency as
                // start_after_id
                addLineWCETInfo(wcetInfoFile, opName + ":" + sizeStr + ":" + typeStr, 111, std::nullopt);
            }
        }
        if (auto callOp = mlir::dyn_cast<mlir::func::CallOp>(op))
        {
            if (callOp->hasAttr("multivic.worker_core_id"))
            {
                // This is a kernel function running on a worker core
                // TODO Integrate interface for WCET estimation
                // TODO Find the dependencies of this kernel function and use the id of the last dependency as
                // start_after_id
                addLineWCETInfo(wcetInfoFile, callOp.getCallee().str(), 123, std::nullopt);
            }
        }
    });
}

void addLineWCETInfo(llvm::raw_fd_ostream &wcetInfoFile, const std::string &operationName, const unsigned wcetCycles,
                     const std::optional<unsigned> startAfterId)
{
    static unsigned idCounter = 0;

    // Replace possible ',' in operationName with ';' to avoid CSV issues
    std::string operationNameCSV = operationName;
    std::replace(operationNameCSV.begin(), operationNameCSV.end(), ',', ';');

    wcetInfoFile << idCounter++ << ", " << operationNameCSV << ", " << wcetCycles;
    if (startAfterId.has_value())
    {
        wcetInfoFile << ", " << startAfterId.value();
    }
    else
    {
        wcetInfoFile << ", -1";
    }
    wcetInfoFile << "\n";
}
} // namespace multivic
