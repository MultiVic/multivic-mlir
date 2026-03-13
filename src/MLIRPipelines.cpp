#include "multivic/MLIRPipelines.h"

// #include "mlir/Conversion/LLVMCommon/LoweringOptions.h"
#include "mlir/Conversion/Passes.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Transforms/Passes.h"
#include "multivic/Dialect/MultiVicDialect.h"
#include "llvm/Support/FileSystem.h"

MLIRPipelines::MLIRPipelines(mlir::MLIRContext *mlirContextPtr, const std::string &intermediateIRDir)
    : mlirContextPtr(mlirContextPtr), intermediateIRDir(intermediateIRDir)
{
    enableIntermediateIRFileOutput = !intermediateIRDir.empty();

    if (enableIntermediateIRFileOutput)
    {
        llvm::outs() << "Intermediate IR file output enabled. Disabling multithreading for pass managers.\n";
        (*mlirContextPtr).disableMultithreading();
    }
}

void MLIRPipelines::applyMLIRPipelineWithSplit(mlir::OwningOpRef<mlir::ModuleOp> &module,
                                               mlir::OwningOpRef<mlir::ModuleOp> &workerCoresModule,
                                               mlir::OwningOpRef<mlir::ModuleOp> &managementCoreModule)
{
    mlir::PassManager pm(mlirContextPtr);
    mlirContextPtr->loadDialect<mlir::multivic::MultiVicDialect>();

    if (enableIntermediateIRFileOutput)
    {
        std::string irSubdir = intermediateIRDir + "/initial";
        writeMLIRModuleToFile(*module, irSubdir, "input.mlir");
        mlir::OpPrintingFlags flags;
        flags.elideLargeElementsAttrs(16);
        pm.enableIRPrintingToFileTree(
            nullptr, [](mlir::Pass *pass, mlir::Operation *op) { return true; }, true, true, false, irSubdir, flags);
    }

    std::string tileAndFusePass =
        "tile-and-fuse-linalg{spm-size=" +
        std::to_string(hwConfig.workerDSpmSizes[0] - hwConfig.workerStackSizes[0] - hwConfig.workerDSpmHeapOffsets[0]) +
        " num-cores=" + std::to_string(hwConfig.workerCoreCount) + "}";

    // Build static-spm-allocation pass options from hardware config
    std::string staticSpmPass = "static-spm-allocation{";
    {
        std::string globalAddrs = "dspm-global-addresses=";
        std::string spmSizes = "dspm-sizes=";
        std::string stacks = "stack-sizes=";
        std::string heapOffs = "heap-offsets=";
        for (size_t i = 0; i < hwConfig.workerCoreCount; ++i)
        {
            std::string sep = (i == 0) ? "" : ",";
            globalAddrs += sep + std::to_string(hwConfig.workerDSpmGlobalAddresses[i]);
            spmSizes += sep + std::to_string(hwConfig.workerDSpmSizes[i]);
            stacks += sep + std::to_string(hwConfig.workerStackSizes[i]);
            heapOffs += sep + std::to_string(hwConfig.workerDSpmHeapOffsets[i]);
        }
        staticSpmPass += globalAddrs + " " + spmSizes + " " + stacks + " " + heapOffs + "}";
    }

    std::string pipelineStr =
        "func.func(stablehlo-target-independent-optimization),"
        "inline,"
        "func.func(canonicalize,cse),"
        "func.func(stablehlo-legalize-to-linalg),"
        "cse,"
        "canonicalize,"
        "func.func(" +
        tileAndFusePass +
        "),"
        "cse,"
        "canonicalize,"
        "custom-bufferization,"
        "buffer-results-to-out-params{hoist-static-allocs=true}," // Important to run this before the
                                                                  // insert-explicit-data-movements pass (to
                                                                  // insert copies around the out params)

        "outline-worker-core-computations,"
        "canonicalize,"
        "linearize-and-unroll-loops{num-cores=" +
        std::to_string(hwConfig.workerCoreCount) +
        "},"
        "canonicalize,"
        "infer-kernel-access-attributes,"
        "insert-explicit-data-movements,"
        "canonicalize,"
        "func.func(bubble-up-kernel-calls),"
        "canonicalize,"
        "func.func(spm-buffer-reuse),"
        "canonicalize," +
        staticSpmPass +
        ","
        "assign-kernel-ids,"
        // "func.func(decompose-strided-copies),"
        "func.func(expand-strided-metadata),"
        "split-module";

    // Parse pipeline
    if (mlir::failed(mlir::parsePassPipeline(pipelineStr, pm)))
    {
        llvm::errs() << "Failed to parse pass pipeline: " << pipelineStr << "\n";
        exit(1);
    }

    // Apply the pipeline
    if (mlir::failed(pm.run(*module)))
    {
        llvm::errs() << "Failed to apply Passes\n";
        exit(1);
    }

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

    llvm::outs() << "Successfully applied MLIR Passes and splitted the module in worker and management parts.\n";
}

void MLIRPipelines::applyMLIRPipelineWorkerCores(mlir::OwningOpRef<mlir::ModuleOp> &module)
{
    mlir::PassManager pm(mlirContextPtr);
    if (enableIntermediateIRFileOutput)
    {
        std::string irSubdir = intermediateIRDir + "/worker_cores";
        writeMLIRModuleToFile(*module, irSubdir, "input_worker_cores.mlir");
        mlir::OpPrintingFlags flags;
        flags.elideLargeElementsAttrs(16);
        pm.enableIRPrintingToFileTree(
            nullptr, [](mlir::Pass *pass, mlir::Operation *op) { return true; }, true, true, false, irSubdir, flags);
    }

    // Define pipeline passes with strings (mlir-opt Syntax)
    std::string pipeline =
        "func.func(buffer-hoisting),"
        "func.func(promote-buffers-to-stack{max-alloc-size-in-bytes=65536})," // XXX Be careful with stack overflow
        "func.func(convert-linalg-to-affine-loops),"
        "lower-affine,"
        // "memref-expand,"
        "convert-scf-to-cf,"
        "convert-arith-to-llvm{index-bitwidth=32},"
        "convert-math-to-llvm,"
        "convert-cf-to-llvm{index-bitwidth=32},"
        "finalize-memref-to-llvm{index-bitwidth=32},"
        "convert-func-to-llvm{index-bitwidth=32},"
        "generate-kernel-wrappers{index-bitwidth=32},"
        "canonicalize,"
        "reconcile-unrealized-casts";

    // Parse pipeline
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

    llvm::outs() << "Successfully applied MLIR Passes for Worker Cores.\n";
}

void MLIRPipelines::applyMLIRPipelineManagementCore(mlir::OwningOpRef<mlir::ModuleOp> &module, bool enableWCETInfo,
                                                    const std::string &scheduleJsonPath)
{
    mlir::PassManager pm(mlirContextPtr);
    if (enableIntermediateIRFileOutput)
    {
        std::string irSubdir = intermediateIRDir + "/management_core";
        if (enableWCETInfo)
        {
            irSubdir += "_wcet_info";
        }

        writeMLIRModuleToFile(*module, irSubdir, "input_management_core.mlir");
        mlir::OpPrintingFlags flags;
        flags.elideLargeElementsAttrs(16);
        pm.enableIRPrintingToFileTree(
            nullptr, [](mlir::Pass *pass, mlir::Operation *op) { return true; }, true, true, false, irSubdir, flags);
    }

    std::string addrString = "";
    std::string localAddrString = " dspm-local-addresses=";
    std::string globalAddrString = " dspm-global-addresses=";
    for (size_t i = 0; i < hwConfig.workerCoreCount; ++i)
    {
        localAddrString += ((i == 0) ? "" : ",") + std::to_string(hwConfig.workerDSpmLocalAddresses[i]);
        globalAddrString += ((i == 0) ? "" : ",") + std::to_string(hwConfig.workerDSpmGlobalAddresses[i]);
    }
    if (hwConfig.workerCoreCount > 0)
    {
        addrString = localAddrString + globalAddrString;
    }

    // Define pipeline passes with strings (mlir-opt Syntax)
    std::string pipeline = enableWCETInfo ? "export-schedule{output-file=" + scheduleJsonPath + "}," : "";

    pipeline += "func.func(skip-buffer-initializations),"
                "func.func(convert-linalg-to-affine-loops),"
                "lower-affine,"
                "convert-scf-to-cf,"
                "convert-arith-to-llvm{index-bitwidth=32},"
                "convert-math-to-llvm,"
                "convert-cf-to-llvm{index-bitwidth=32},"
                "insert-gem5-profiling-hooks,"
                "convert-multivic-to-llvm{index-bitwidth=32},"
                "canonicalize,"
                "cse,"
                "finalize-memref-to-llvm{index-bitwidth=32},"
                "convert-func-to-llvm{index-bitwidth=32},";

    pipeline += "lower-worker-calls-to-launch-commands{index-bitwidth=32" + addrString + "},";

    pipeline += "canonicalize,"
                "reconcile-unrealized-casts";

    // Parse pipeline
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

    llvm::outs() << "Successfully applied MLIR Passes for Management Core.\n";
}

void MLIRPipelines::writeMLIRModuleToFile(const mlir::ModuleOp &module, const std::string &subDir,
                                          const std::string &filename)
{
    if (std::error_code ec = llvm::sys::fs::create_directories(subDir))
    {
        llvm::errs() << "Failed to create " << subDir << " directory: " << ec.message() << "\n";
        exit(1);
    }

    const std::string outputPath = subDir + "/" + filename;
    std::error_code fileError;
    llvm::raw_fd_ostream outputFile(outputPath, fileError, llvm::sys::fs::OpenFlags::OF_None);
    if (fileError)
    {
        llvm::errs() << "Failed to open file " << outputPath << ": " << fileError.message() << "\n";
        exit(1);
    }

    // Use OpPrintingFlags to elide large element attributes (weights)
    mlir::OpPrintingFlags flags;
    flags.elideLargeElementsAttrs(16);
    module->print(outputFile, flags);
}

void MLIRPipelines::applyMLIRPipelineSingleCore(mlir::OwningOpRef<mlir::ModuleOp> &module)
{
    mlir::PassManager pm(mlirContextPtr);
    if (enableIntermediateIRFileOutput)
    {
        std::string irSubdir = intermediateIRDir + "/single_core";
        writeMLIRModuleToFile(*module, irSubdir, "input.mlir");
        mlir::OpPrintingFlags flags;
        flags.elideLargeElementsAttrs(16);
        pm.enableIRPrintingToFileTree(
            nullptr, [](mlir::Pass *pass, mlir::Operation *op) { return true; }, true, true, false, irSubdir, flags);
    }

    // Define pipeline passes with strings (mlir-opt Syntax)
    std::string pipeline = "func.func(stablehlo-target-independent-optimization),"
                           "inline,"
                           "cse,canonicalize,"
                           "func.func(stablehlo-legalize-to-linalg),"
                           "cse,canonicalize,"
                           "one-shot-bufferize{bufferize-function-boundaries},"
                           "buffer-results-to-out-params{hoist-static-allocs=true},"
                           "cse,canonicalize,"
                           "func.func(skip-buffer-initializations),"
                           "func.func(convert-linalg-to-affine-loops),"
                           "expand-strided-metadata,"
                           "cse,canonicalize,"
                           "lower-affine,"
                           "cse,canonicalize,"
                           "convert-scf-to-cf,"
                           "cse,canonicalize,"
                           "convert-arith-to-llvm{index-bitwidth=32},"
                           "convert-math-to-llvm,"
                           "convert-cf-to-llvm{index-bitwidth=32},"
                           "finalize-memref-to-llvm{index-bitwidth=32},"
                           "cse,canonicalize,"
                           "convert-func-to-llvm{index-bitwidth=32},"
                           "cse,canonicalize,"
                           "reconcile-unrealized-casts";

    // Parse pipeline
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

    llvm::outs() << "Successfully applied MLIR Passes for Single Core Target.\n";
}

void MLIRPipelines::setHwConfig(const multivic::HardwareConfig &config)
{
    hwConfig = config;
}
