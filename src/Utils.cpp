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

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/OwningOpRef.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/Regex.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Transforms/Utils/Cloning.h"

using namespace mlir;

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

static void runOptimizations(llvm::Module &module, llvm::TargetMachine *TM, llvm::OptimizationLevel optLevel)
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

    llvm::ModulePassManager MPM = PB.buildPerModuleDefaultPipeline(optLevel);
    MPM.run(module, MAM);
}

static void runO3Optimizations(llvm::Module &module, llvm::TargetMachine *TM)
{
    runOptimizations(module, TM, llvm::OptimizationLevel::O3);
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

void generateObjectFile(llvm::Module &llvmModule, const std::string &outputFilename, const TargetArchEnum targetArch,
                        llvm::OptimizationLevel optLevel, const std::string &debugIRPath)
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

    // Run LLVM IR optimizations if requested
    if (optLevel != llvm::OptimizationLevel::O0)
    {
        // Lifetime markers disabled - cause corruption in launch_kernel printf output
        // The allocations are still needed after memrefCopy by launch_kernel
        // llvm::outs() << "Adding lifetime markers to help stack slot merging...\n";
        // addMemrefCopyLifetimeMarkers(llvmModule);

        // Write IR if debug path specified
        if (!debugIRPath.empty())
        {
            writeLLVMIRToFile(llvmModule, debugIRPath);
            llvm::outs() << "Wrote IR to: " << debugIRPath << "\n";
        }

        llvm::outs() << "Running LLVM optimizations...\n";
        runOptimizations(llvmModule, TM.get(), optLevel);
    }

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

    // Clone the module to avoid modifying the original
    std::unique_ptr<llvm::Module> clonedModule = llvm::CloneModule(llvmModule);

    // Elide large constant initializers (weights) to reduce file size
    const size_t LARGE_CONSTANT_THRESHOLD = 64; // elements
    for (llvm::GlobalVariable &GV : clonedModule->globals())
    {
        if (!GV.isConstant() || !GV.hasInitializer())
            continue;

        llvm::Constant *initializer = GV.getInitializer();

        // Check if this is a large constant array/vector/struct
        if (auto *constDataArray = llvm::dyn_cast<llvm::ConstantDataArray>(initializer))
        {
            if (constDataArray->getNumElements() > LARGE_CONSTANT_THRESHOLD)
            {
                // Replace with zeroinitializer to preserve type info
                GV.setInitializer(llvm::Constant::getNullValue(GV.getValueType()));
            }
        }
        else if (auto *constArray = llvm::dyn_cast<llvm::ConstantArray>(initializer))
        {
            if (constArray->getNumOperands() > LARGE_CONSTANT_THRESHOLD)
            {
                GV.setInitializer(llvm::Constant::getNullValue(GV.getValueType()));
            }
        }
        else if (auto *constVector = llvm::dyn_cast<llvm::ConstantVector>(initializer))
        {
            if (constVector->getNumOperands() > LARGE_CONSTANT_THRESHOLD)
            {
                GV.setInitializer(llvm::Constant::getNullValue(GV.getValueType()));
            }
        }
    }

    clonedModule->print(llvmIRFile, nullptr);
    llvm::outs() << "Wrote intermediate LLVM IR to: " << filename << "\n";
}

void exportWorkerKernelSnippets(OwningOpRef<ModuleOp> &moduleRef, const std::string &outputDir)
{
    ModuleOp workerDomain = moduleRef.get();

    SymbolTable symbolTable(workerDomain);

    // Iterate over all functions in the worker domain
    for (auto funcOp : workerDomain.getOps<LLVM::LLVMFuncOp>())
    {
        StringAttr funcNameAttr = funcOp.getSymNameAttr();
        if (!funcOp->hasAttr("multivic.worker_kernel"))
            continue; // Skip non-worker-kernel functions

        auto kernelIdAttr = funcOp->getAttrOfType<IntegerAttr>("multivic.kernel_id");
        if (!kernelIdAttr)
            continue; // Skip if kernel_id attribute is missing
        int64_t kernelId = kernelIdAttr.getInt();

        std::string kernelName = funcNameAttr.getValue().str();
        std::string wrapperName = kernelName + "_wrapper";

        // Find the corresponding wrapper function
        auto wrapperFuncOp = symbolTable.lookup<LLVM::LLVMFuncOp>(wrapperName);
        if (!wrapperFuncOp)
        {
            llvm::errs() << "Warning: No wrapper function found for worker kernel: " << kernelName << "\n";
        }

        // Create a temporary module and clone the functions into the module
        OwningOpRef<ModuleOp> tempModule = ModuleOp::create(funcOp.getLoc());
        OpBuilder builder(tempModule->getBodyRegion());
        builder.insert(funcOp.clone());
        if (wrapperFuncOp)
        {
            builder.insert(wrapperFuncOp.clone());
        }

        // Translate the temporary module to LLVM IR
        llvm::LLVMContext llvmContext;
        std::unique_ptr<llvm::Module> llvmModule = convertMLIRToLLVMIR(funcOp.getContext(), &llvmContext, tempModule);

        // Create output directory if it doesn't exist
        std::error_code ec = llvm::sys::fs::create_directories(outputDir);
        if (ec)
        {
            llvm::errs() << "Failed to create output directory: " << ec.message() << "\n";
        }

        // Export to a .ll file
        std::string filename = outputDir + "/worker_kernel_" + std::to_string(kernelId) + ".ll";
        writeLLVMIRToFile(*llvmModule, filename);
    }
}

void exportWorkerKernelSnippets(llvm::Module &optModule, const std::string &outputDir)
{
    // Collect all kernel IDs based on the function names
    std::vector<std::string> kernelNames;
    llvm::Regex kernelRegex("^worker_kernel_([0-Globals]+)$");

    for (llvm::Function &F : optModule)
    {
        if (kernelRegex.match(F.getName()))
        {
            kernelNames.push_back(F.getName().str());
        }
    }

    // Create snippet for each kernel
    for (const std::string &kernelName : kernelNames)
    {
        std::string wrapperName = kernelName + "_wrapper";

        // 1. Clone the entire optimized module to preserve globals, types, and target triples
        std::unique_ptr<llvm::Module> snippetModule = llvm::CloneModule(optModule);

        // 2. Strip out the bodies of everything EXCEPT our kernel and its wrapper
        for (llvm::Function &F : *snippetModule)
        {
            if (F.isDeclaration())
                continue; // Already just a declaration

            if (F.getName() != kernelName && F.getName() != wrapperName)
            {
                // Delete the body, turning it into an external declaration.
                // This keeps the snippet compilable/analyzable if the kernel somehow
                // references external functions, without bloating the WCET snippet.
                F.deleteBody();
            }
        }

        // 3. Remove unnecessary global variables
        // Add any other runtime-specific globals to this list as needed
        std::vector<std::string> globalsToRemove = {"kernel_table", "kernel_table_size"};

        for (const std::string &globalName : globalsToRemove)
        {
            if (llvm::GlobalVariable *GV = snippetModule->getNamedGlobal(globalName))
            {
                // Crucial: The kernel_table references the wrapper function.
                // We must drop its references before erasing it to avoid LLVM assertion failures.
                GV->dropAllReferences();
                GV->eraseFromParent();
            }
        }

        // Create output directory if it doesn't exist
        std::error_code ec = llvm::sys::fs::create_directories(outputDir);
        if (ec)
        {
            llvm::errs() << "Failed to create output directory: " << ec.message() << "\n";
        }

        // Export to a .ll file
        std::string kernelId = kernelName.substr(14);
        std::string filename = outputDir + "/worker_kernel_" + kernelId + ".ll";
        writeLLVMIRToFile(*snippetModule, filename);
    }
}

void exportManagementComputeSnippets(llvm::Module &llvmModule, const std::string &outputDir)
{
    std::vector<std::string> computeNames;
    llvm::Regex computeRegex("^mc_compute_([0-9]+)$");

    // Collect all compute block function names
    for (llvm::Function &F : llvmModule)
    {
        if (computeRegex.match(F.getName().str()))
        {
            computeNames.push_back(F.getName().str());
        }
    }

    // Extract a snippet for each compute block
    for (const std::string &computeName : computeNames)
    {

        // Clone the whole optimized module to preserve globals and types
        std::unique_ptr<llvm::Module> snippetModule = llvm::CloneModule(llvmModule);

        // Strip out the bodies of all OTHER functions
        for (llvm::Function &F : *snippetModule)
        {
            if (F.isDeclaration())
                continue;

            if (F.getName() != computeName)
            {
                // By deleting the body, the @model function and worker kernels
                // become mere declarations, keeping the file clean.
                F.deleteBody();
            }
        }

        // Promote linkage so the WCET tool can use it as an entry point
        if (llvm::Function *targetF = snippetModule->getFunction(computeName))
        {
            targetF->setLinkage(llvm::GlobalValue::ExternalLinkage);
        }

        // Create output directory if it doesn't exist
        std::error_code ec = llvm::sys::fs::create_directories(outputDir);
        if (ec)
        {
            llvm::errs() << "Failed to create output directory: " << ec.message() << "\n";
        }

        // Export to .ll file
        std::string filename = outputDir + "/" + computeName + ".ll";
        writeLLVMIRToFile(*snippetModule, filename);
    }
}

} // namespace multivic
