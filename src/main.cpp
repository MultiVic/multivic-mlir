#include "mvm/Passes.h"

#include "mlir/Conversion/ReconcileUnrealizedCasts/ReconcileUnrealizedCasts.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/InitAllDialects.h"
#include "mlir/InitAllPasses.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassOptions.h"
#include "stablehlo/conversions/linalg/transforms/Passes.h"
#include "stablehlo/dialect/Register.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/raw_ostream.h"

// --- HEADERS FOR LLVM CODE GENERATION ---
#include "mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Export.h"
#include "llvm/IR/LegacyPassManager.h"
#include "llvm/IR/Module.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/Target/TargetOptions.h"
#include "llvm/TargetParser/Host.h"

static llvm::cl::opt<std::string> inputFilename(llvm::cl::Positional, llvm::cl::desc("<input mlir file>"),
                                                llvm::cl::Required);

// TODO make optional, remove default value, otherwise multithreading is always disabled and debug output is always
// generated
static llvm::cl::opt<std::string> intermediateIRDir(
    "intermediate-ir-dir",
    llvm::cl::desc(
        "Directory to save the intermediate IR files. IMPORTANT: If set compiler passes are not multithreaded"),
    llvm::cl::init("./data/intermediate-results/"));

static llvm::cl::opt<std::string> outputFilename("o", llvm::cl::desc("Output filename for the generated object file"),
                                                 llvm::cl::Required);

enum TargetArchEnum
{
    HOST,
    RISCV32_BAREMETAL
};

static llvm::cl::opt<TargetArchEnum> targetArch(
    "target", llvm::cl::desc("Specify the target architecture"),
    llvm::cl::values(clEnumValN(HOST, "host", "Generate code for x86_64 host (default)"),
                     clEnumValN(RISCV32_BAREMETAL, "riscv32-baremetal", "Generate code for RISC-V 32-bit bare metal")),
    llvm::cl::init(HOST));

int main(int argc, char **argv)
{
    mlir::registerPassManagerCLOptions();
    llvm::cl::ParseCommandLineOptions(argc, argv, "StableHLO to Linalg converter\n");

    // Set up the MLIR context and register the necessary dialects
    mlir::MLIRContext context;
    mlir::DialectRegistry registry;

    // TODO register only necessary dialects, to reduce binary size, currently not clear which ones are
    // necessary
    mlir::registerAllDialects(registry);
    mlir::stablehlo::registerAllDialects(registry);

    mlir::registerAllPasses();
    mlir::stablehlo::registerStablehloLinalgTransformsPasses();

    context.appendDialectRegistry(registry);
    context.loadAllAvailableDialects();

    // Parse the input file
    mlir::OwningOpRef<mlir::ModuleOp> module = mlir::parseSourceFile<mlir::ModuleOp>(inputFilename, &context);

    if (!module)
    {
        llvm::errs() << "Failed to load file: " << inputFilename << "\n";
        return 1;
    }

    // TODO Assumes the main function is called "main", this is the case for JAX generated stableHLO
    // Rename the main function to avoid conflicts later
    if (auto mainFunc = module->lookupSymbol<mlir::func::FuncOp>("main"))
    {
        mainFunc.setName("model");
    }

    // Create a pass manager
    mlir::PassManager pm(&context);
    if (mlir::failed(mlir::applyPassManagerCLOptions(pm)))
    {
        llvm::errs() << "Failed to apply pass manager CL options\n";
        return 1;
    }

    // Enable IR printing if intermediateIRDir is set, disable multithreading to do so
    if (intermediateIRDir.getValue() != "")
    {
        context.disableMultithreading();
        pm.enableIRPrintingToFileTree(
            nullptr, [](mlir::Pass *pass, mlir::Operation *op) { return true; }, true, true, false,
            intermediateIRDir.getValue());
    }

    // Define pipeline passes with strings (mlir-opt Syntax)
    std::string pipeline = "cse,"
                           "func.func(stablehlo-legalize-to-linalg),"
                           "func.func(linalg-fuse-elementwise-ops),"
                           "one-shot-bufferize{bufferize-function-boundaries},"
                           "buffer-results-to-out-params{hoist-static-allocs=true},"
                           "func.func(convert-linalg-to-affine-loops),"
                           "lower-affine,"
                           "expand-strided-metadata,"
                           "convert-scf-to-cf,"
                           "func.func(llvm-request-c-wrappers),"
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
        return 1;
    }

    // TODO Tiling commented out, optimizations will be added later
    // TODO Tile size is completely random here, should depend on heuristic and system parameters
    // std::vector<int64_t> tileSizes = {8, 8};
    // funcPM.addPass(std::make_unique<MVMLinalgTilePass>(tileSizes));

    // Apply the pass
    if (mlir::failed(pm.run(*module)))
    {
        llvm::errs() << "Failed to apply Passes\n";
        return 1;
    }

    llvm::outs() << "Successfully applied MLIR Passes.\n";
    llvm::outs() << "Starting LLVM IR generation...\n";

    mlir::registerBuiltinDialectTranslation(*module->getContext());
    mlir::registerLLVMDialectTranslation(*module->getContext());

    // Translate the MLIR module to an LLVM IR module.
    llvm::LLVMContext llvmContext;
    std::unique_ptr<llvm::Module> llvmModule = mlir::translateModuleToLLVMIR(*module, llvmContext);
    if (!llvmModule)
    {
        llvm::errs() << "Failed to translate MLIR module to LLVM IR module.\n";
        return 1;
    }

    llvm::outs() << "Successfully generated LLVM IR module.\n";

    if (intermediateIRDir.getValue() != "")
    {
        std::string llvmIRFilename = intermediateIRDir.getValue() + "/module.ll";
        std::error_code ec;
        llvm::raw_fd_ostream llvmIRFile(llvmIRFilename, ec, llvm::sys::fs::OpenFlags::OF_None);
        if (ec)
        {
            llvm::errs() << "Failed to open LLVM IR output file: " << ec.message() << "\n";
            return 1;
        }
        llvmModule->print(llvmIRFile, nullptr);
        llvm::outs() << "Wrote intermediate LLVM IR to: " << llvmIRFilename << "\n";
    }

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
        return 1;
    }

    // Get the target triple
    llvm::Triple targetTriple(targetTripleStr);
    llvmModule->setTargetTriple(targetTriple);

    // Lookup the target in the registry
    std::string error;
    auto target = llvm::TargetRegistry::lookupTarget(targetTriple, error);
    if (!target)
    {
        llvm::errs() << "Failed to lookup target: " << error << "\n";
        return 1;
    }

    llvm::outs() << "Compiling for target triple: " << targetTripleStr << "\n";

    // Create the target machine
    llvm::TargetOptions targetOptions;
    auto *targetMachine = target->createTargetMachine(targetTriple, cpu, features, targetOptions, relocModel);

    llvmModule->setDataLayout(targetMachine->createDataLayout());

    // Setup the output file
    std::error_code ec;
    llvm::raw_fd_ostream dest(outputFilename, ec, llvm::sys::fs::OpenFlags::OF_None);
    if (ec)
    {
        llvm::errs() << "Failed to open output file: " << ec.message() << "\n";
        return 1;
    }

    // Create a pass manager to emit the object code
    llvm::legacy::PassManager pass;
    auto fileType = llvm::CodeGenFileType::ObjectFile;

    if (targetMachine->addPassesToEmitFile(pass, dest, nullptr, fileType))
    {
        llvm::errs() << "Target machine can't emit a file of this type\n";
        return 1;
    }

    pass.run(*llvmModule);
    dest.flush();

    llvm::outs() << "Successfully emitted object file: " << outputFilename << "\n";

    return 0;
}
