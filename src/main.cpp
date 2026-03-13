#include "multivic/Analysis/Passes.h"
#include "multivic/Conversion/Passes.h"
#include "multivic/Dialect/MultiVicDialect.h"
#include "multivic/HardwareConfig.h"
#include "multivic/MLIRPipelines.h"
#include "multivic/Transforms/Passes.h"
#include "multivic/Utils.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/InitAllDialects.h"
#include "mlir/InitAllExtensions.h"
#include "mlir/InitAllPasses.h"
#include "mlir/Parser/Parser.h"
#include "stablehlo/conversions/linalg/transforms/Passes.h"
#include "stablehlo/dialect/Register.h"
#include "stablehlo/transforms/optimization/Passes.h"
#include "llvm/Support/CommandLine.h"

static llvm::cl::opt<std::string> inputFilename(llvm::cl::Positional, llvm::cl::desc("<input mlir file>"),
                                                llvm::cl::Required);

static llvm::cl::opt<std::string> intermediateIRDir(
    "intermediate-ir-dir",
    llvm::cl::desc(
        "Directory to save the intermediate IR files. IMPORTANT: If set compiler passes are not multithreaded"));

static llvm::cl::opt<std::string> outputDir("o", llvm::cl::desc("Output directory for the generated object file(s)"),
                                            llvm::cl::Required);

static llvm::cl::opt<std::string> multivicTargetConfig(
    "multivic-target-config", llvm::cl::desc("Path to the MultiVic target configuration YAML file"));

static llvm::cl::opt<multivic::TargetArchEnum> targetArch(
    "target", llvm::cl::desc("Specify the target architecture"),
    llvm::cl::values(clEnumValN(multivic::TargetArchEnum::HOST, "host", "Generate code for x86_64 host (default)"),
                     clEnumValN(multivic::TargetArchEnum::RISCV32_BAREMETAL, "riscv32-baremetal",
                                "Generate code for RISC-V 32-bit single core bare metal"),
                     clEnumValN(multivic::TargetArchEnum::MULTIVIC, "multivic",
                                "Generate code for MultiVic architecture")),
    llvm::cl::init(multivic::TargetArchEnum::HOST));

static llvm::cl::opt<bool> enableVectorization("enable-vectorization",
                                               llvm::cl::desc("Enable vectorization optimizations where applicable"),
                                               llvm::cl::init(false));

static llvm::cl::opt<bool> enableWCETInfo(
    "enable-wcet-info",
    llvm::cl::desc(
        "Enables an additional MLIR pipeline which extracts schedule information and snippets for WCET estimation"),
    llvm::cl::init(false));

int main(int argc, char **argv)
{
    llvm::cl::ParseCommandLineOptions(argc, argv, "StableHLO to Linalg converter\n");

    // Set up the MLIR context and register the necessary dialects
    mlir::MLIRContext context;
    mlir::DialectRegistry registry;

    // TODO register only necessary dialects, to reduce binary size, currently not clear which ones are
    // necessary
    mlir::registerAllDialects(registry);
    mlir::registerAllExtensions(registry);
    mlir::stablehlo::registerAllDialects(registry);
    registry.insert<mlir::multivic::MultiVicDialect>();

    mlir::registerAllPasses();
    mlir::stablehlo::registerStablehloLinalgTransformsPasses();
    mlir::stablehlo::registerOptimizationPasses();

    mlir::multivic::registerMultivicAnalysisPasses();
    mlir::multivic::registerMultivicTransformsPasses();
    mlir::multivic::registerMultivicConversionPasses();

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

        // Set the emit_c_interface parameter to get a C interface wrapper for the top-level function
        mainFunc->setAttr("llvm.emit_c_interface", mlir::UnitAttr::get(&context));
    }

    MLIRPipelines mlirPipelines(&context, intermediateIRDir.getValue());

    if (targetArch == multivic::TargetArchEnum::MULTIVIC)
    {
        if (multivicTargetConfig.getValue() == "")
        {
            llvm::errs() << "multivic-target-config must be specified when targeting MultiVic architecture\n";
            return 1;
        }

        multivic::HardwareConfig hwConfig = multivic::HardwareConfig::fromYAMLFile(multivicTargetConfig.getValue());
        llvm::outs() << "Compiling for MultiVic architecture with " << hwConfig.workerCoreCount << " worker cores\n";

        mlirPipelines.setHwConfig(hwConfig);

        mlir::OwningOpRef<mlir::ModuleOp> workerCoresModule;
        mlir::OwningOpRef<mlir::ModuleOp> managementCoreModule;
        mlir::OwningOpRef<mlir::ModuleOp> managementCoreModuleWCETInfo;

        mlirPipelines.applyMLIRPipelineWithSplit(module, workerCoresModule, managementCoreModule);

        // Clone managementModule to have modifications for WCET estimation separate
        managementCoreModuleWCETInfo = mlir::cast<mlir::ModuleOp>(managementCoreModule->clone());

        mlirPipelines.applyMLIRPipelineWorkerCores(workerCoresModule);
        mlirPipelines.applyMLIRPipelineManagementCore(managementCoreModule, false, "");

        if (enableWCETInfo)
        {
            mlirPipelines.applyMLIRPipelineManagementCore(managementCoreModuleWCETInfo, true,
                                                          outputDir.getValue() + "/schedule.json");
        }

        llvm::LLVMContext llvmContext;
        std::unique_ptr<llvm::Module> workerCoresLLVMModulePtr =
            multivic::convertMLIRToLLVMIR(&context, &llvmContext, workerCoresModule);
        std::unique_ptr<llvm::Module> managementCoreLLVMModulePtr =
            multivic::convertMLIRToLLVMIR(&context, &llvmContext, managementCoreModule);

        if (intermediateIRDir.getValue() != "")
        {
            multivic::writeLLVMIRToFile(*workerCoresLLVMModulePtr, intermediateIRDir.getValue() + "/worker_module.ll");
            multivic::writeLLVMIRToFile(*managementCoreLLVMModulePtr,
                                        intermediateIRDir.getValue() + "/management_module.ll");
        }

        if (enableVectorization)
        {
            // Generate a vectorized object file for the worker cores to leverage RVV
            multivic::generateObjectFileVectorized(
                *workerCoresLLVMModulePtr, outputDir.getValue() + "/worker_core_module.o", targetArch.getValue());
        }
        else
        {
            // Generate a non-vectorized object file for the worker cores
            multivic::generateObjectFile(*workerCoresLLVMModulePtr, outputDir.getValue() + "/worker_core_module.o",
                                         targetArch.getValue());
        }

        if (enableWCETInfo)
        {
            multivic::exportWorkerKernelSnippets(*workerCoresLLVMModulePtr,
                                                 outputDir.getValue() + "/worker_kernel_snippets");

            std::unique_ptr<llvm::Module> managementCoreLLVMModuleWCETInfoPtr =
                multivic::convertMLIRToLLVMIR(&context, &llvmContext, managementCoreModuleWCETInfo);
            multivic::exportManagementComputeSnippets(*managementCoreLLVMModuleWCETInfoPtr,
                                                      outputDir.getValue() + "/management_compute_snippets");
        }

        // Save optimized IR after vectorization for inspection
        if (intermediateIRDir.getValue() != "")
        {
            multivic::writeLLVMIRToFile(*workerCoresLLVMModulePtr,
                                        intermediateIRDir.getValue() + "/worker_module-optimized.ll");
        }
        // Use O2 optimization for management core to reduce stack usage via aggressive slot merging and dead allocation
        // elimination
        std::string lifetimeMarkerIRPath =
            intermediateIRDir.getValue() != "" ? intermediateIRDir.getValue() + "/management_module-optimized.ll" : "";
        multivic::generateObjectFile(*managementCoreLLVMModulePtr, outputDir.getValue() + "/management_core_module.o",
                                     targetArch.getValue(), llvm::OptimizationLevel::O2, lifetimeMarkerIRPath);
    }
    else
    {
        mlirPipelines.applyMLIRPipelineSingleCore(module);

        llvm::LLVMContext llvmContext;
        std::unique_ptr<llvm::Module> llvmModulePtr = multivic::convertMLIRToLLVMIR(&context, &llvmContext, module);

        if (intermediateIRDir.getValue() != "")
        {
            multivic::writeLLVMIRToFile(*llvmModulePtr, intermediateIRDir.getValue() + "/module.ll");
        }

        if (enableVectorization)
        {
            multivic::generateObjectFileVectorized(*llvmModulePtr, outputDir.getValue() + "/output.o",
                                                   targetArch.getValue());
        }
        else
        {
            multivic::generateObjectFile(*llvmModulePtr, outputDir.getValue() + "/output.o", targetArch.getValue());
        }
    }

    return 0;
}
