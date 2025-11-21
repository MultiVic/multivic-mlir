#include "multivic/Utils.h"

#include "multivic/Dialect/MultiVicDialect.h"

// MLIR Pipeline includes

#include "mlir/Dialect/Bufferization/Transforms/Passes.h"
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
void applyMLIRPipelineWithSplit(mlir::MLIRContext *mlirContextPtr, mlir::OwningOpRef<mlir::ModuleOp> &module,
                                const std::string &intermediateIRDir,
                                mlir::OwningOpRef<mlir::ModuleOp> &workerCoresModule,
                                mlir::OwningOpRef<mlir::ModuleOp> &managementCoreModule)
{
    mlirContextPtr->loadDialect<mlir::multivic::MultiVicDialect>();

    // Create a pass manager
    mlir::PassManager pm(mlirContextPtr);

    if (intermediateIRDir != "")
    {
        (*mlirContextPtr).disableMultithreading();
        pm.enableIRPrintingToFileTree(
            nullptr, [](mlir::Pass *pass, mlir::Operation *op) { return true; }, true, true, false, intermediateIRDir);
    }

    // Define pipeline passes with strings (mlir-opt Syntax)
    std::string pipeline = "cse,"
                           "func.func(stablehlo-legalize-to-linalg),"
                           "func.func(linalg-fuse-elementwise-ops),"
                           "func.func(mark-worker-core-computations),"
                           "outline-worker-core-computations,"
                           "one-shot-bufferize{bufferize-function-boundaries},"
                           "func.func(insert-explicit-data-movements),"
                           "buffer-results-to-out-params{hoist-static-allocs=true},"
                           "split-module";

    // Use the pipeline parser to build the pass manager.
    if (mlir::failed(mlir::parsePassPipeline(pipeline, pm)))
    {
        llvm::errs() << "Failed to parse pass pipeline: " << pipeline << "\n";
        exit(1);
    }

    // Apply the pipeline
    if (mlir::failed(pm.run(*module)))
    {
        llvm::errs() << "Failed to apply Passes\n";
        exit(1);
    }
    llvm::outs() << "Successfully applied MLIR Passes and splitted the module in worker and management parts.\n";

    mlir::ModuleOp managementDomain;
    mlir::ModuleOp workerDomain;

    for (auto &op : module->getBody()->getOperations())
    {
        if (auto mod = mlir::dyn_cast<mlir::ModuleOp>(op))
        {
            if (mod.getName() == "worker_domain")
            {
                workerDomain = mod;
            }
            if (mod.getName() == "management_domain")
            {
                managementDomain = mod;
            }
        }
    }

    if (!workerDomain || !managementDomain)
    {
        llvm::errs() << "Failed to split the module into worker and management domains.\n";
        exit(1);
    }

    workerCoresModule = workerDomain.clone();
    managementCoreModule = managementDomain.clone();
}

void applyMLIRPipelineWorkerCores(mlir::MLIRContext *mlirContextPtr, mlir::OwningOpRef<mlir::ModuleOp> &module,
                                  const std::string &intermediateIRDir)
{
    mlir::PassManager pm(mlirContextPtr);

    const std::string intermediateIRSubDir = intermediateIRDir + "/worker_cores";
    if (!intermediateIRDir.empty())
    {
        if (std::error_code ec = llvm::sys::fs::create_directories(intermediateIRSubDir))
        {
            llvm::errs() << "Failed to create worker cores directory: " << ec.message() << "\n";
            exit(1);
        }

        const std::string outputPath = intermediateIRSubDir + "/worker_cores_input_module.mlir";
        std::error_code fileError;
        llvm::raw_fd_ostream outputFile(outputPath, fileError, llvm::sys::fs::OpenFlags::OF_None);
        if (fileError)
        {
            llvm::errs() << "Failed to open worker cores file: " << fileError.message() << "\n";
            exit(1);
        }

        module->print(outputFile);
        llvm::outs() << "Wrote worker cores module before lowering to: " << outputPath << "\n";

        // Enable IR printing for the passmanager
        (*mlirContextPtr).disableMultithreading();
        pm.enableIRPrintingToFileTree(
            nullptr, [](mlir::Pass *pass, mlir::Operation *op) { return true; }, true, true, false,
            intermediateIRSubDir);
    }

    // Define pipeline passes with strings (mlir-opt Syntax)
    std::string pipeline = "func.func(convert-linalg-to-affine-loops),"
                           "expand-strided-metadata,"
                           "lower-affine,"
                           "convert-scf-to-cf,"
                           "func.func(llvm-request-c-wrappers)," // XXX Be careful, to apply the same transformation to
                                                                 // the kernel stub, as to the actual kernel
                           "convert-arith-to-llvm,"
                           "convert-math-to-llvm,"
                           "convert-cf-to-llvm,"
                           "finalize-memref-to-llvm,"
                           "convert-func-to-llvm,"
                           "canonicalize,"
                           "reconcile-unrealized-casts";

    // Use the pipeline parser to build the pass manager.
    if (mlir::failed(mlir::parsePassPipeline(pipeline, pm)))
    {
        llvm::errs() << "Failed to parse pass pipeline: " << pipeline << "\n";
        exit(1);
    }

    // Apply the pipeline
    if (mlir::failed(pm.run(*module)))
    {
        llvm::errs() << "Failed to apply Passes\n";
        exit(1);
    }

    llvm::outs() << "Successfully applied MLIR Passes to worker core module.\n";
}

void applyMLIRPipelineManagementCore(mlir::MLIRContext *mlirContextPtr, mlir::OwningOpRef<mlir::ModuleOp> &module,
                                     const std::string &intermediateIRDir)
{
    mlir::PassManager pm(mlirContextPtr);

    const std::string intermediateIRSubDir = intermediateIRDir + "/management_core";
    if (!intermediateIRDir.empty())
    {
        if (std::error_code ec = llvm::sys::fs::create_directories(intermediateIRSubDir))
        {
            llvm::errs() << "Failed to create management core directory: " << ec.message() << "\n";
            exit(1);
        }

        const std::string outputPath = intermediateIRSubDir + "/management_core_input_module.mlir";
        std::error_code fileError;
        llvm::raw_fd_ostream outputFile(outputPath, fileError, llvm::sys::fs::OpenFlags::OF_None);
        if (fileError)
        {
            llvm::errs() << "Failed to open management core file: " << fileError.message() << "\n";
            exit(1);
        }

        module->print(outputFile);
        llvm::outs() << "Wrote management core module before lowering to: " << outputPath << "\n";

        // Enable IR printing for the passmanager
        (*mlirContextPtr).disableMultithreading();
        pm.enableIRPrintingToFileTree(
            nullptr, [](mlir::Pass *pass, mlir::Operation *op) { return true; }, true, true, false,
            intermediateIRSubDir);
    }

    // Define pipeline passes with strings (mlir-opt Syntax)
    std::string pipeline = "func.func(convert-linalg-to-affine-loops),"
                           "expand-strided-metadata,"
                           "lower-affine,"
                           "convert-scf-to-cf,"
                           "func.func(llvm-request-c-wrappers)," // XXX Be careful, to apply the same transformation to
                                                                 // the kernel stub, as to the actual kernel
                           "convert-arith-to-llvm,"
                           "convert-math-to-llvm,"
                           "convert-cf-to-llvm,"
                           "finalize-memref-to-llvm,"
                           "convert-func-to-llvm,"
                           "canonicalize,"
                           "reconcile-unrealized-casts";

    // Use the pipeline parser to build the pass manager.
    if (mlir::failed(mlir::parsePassPipeline(pipeline, pm)))
    {
        llvm::errs() << "Failed to parse pass pipeline: " << pipeline << "\n";
        exit(1);
    }

    // Apply the pipeline
    if (mlir::failed(pm.run(*module)))
    {
        llvm::errs() << "Failed to apply Passes\n";
        exit(1);
    }

    llvm::outs() << "Successfully applied MLIR Passes to management core module.\n";
}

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
    else if (targetArch == RISCV32_BAREMETAL)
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
