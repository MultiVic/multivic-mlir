#pragma once
#include "mlir/IR/BuiltinOps.h"

class MLIRPipelines
{
  public:
    MLIRPipelines(mlir::MLIRContext *mlirContextPtr, const std::string &intermediateIRDir);
    void applyMLIRPipelineWithSplit(mlir::OwningOpRef<mlir::ModuleOp> &module,
                                    mlir::OwningOpRef<mlir::ModuleOp> &workerCoresModule,
                                    mlir::OwningOpRef<mlir::ModuleOp> &managementCoreModule);
    void applyMLIRPipelineWorkerCores(mlir::OwningOpRef<mlir::ModuleOp> &module);
    void applyMLIRPipelineManagementCore(mlir::OwningOpRef<mlir::ModuleOp> &module);
    void applyMLIRPipelineSingleCore(mlir::OwningOpRef<mlir::ModuleOp> &module);

  private:
    mlir::MLIRContext *mlirContextPtr;
    bool enableIntermediateIRFileOutput = false;
    std::string intermediateIRDir;

    void writeMLIRModuleToFile(const mlir::ModuleOp &module, const std::string &subDir, const std::string &filename);
};
