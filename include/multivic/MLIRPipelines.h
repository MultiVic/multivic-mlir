#pragma once
#include "mlir/IR/BuiltinOps.h"
#include "multivic/HardwareConfig.h"

class MLIRPipelines
{
  public:
    MLIRPipelines(mlir::MLIRContext *mlirContextPtr, const std::string &intermediateIRDir);

    void applyMLIRPipelineWithSplit(mlir::OwningOpRef<mlir::ModuleOp> &module,
                                    mlir::OwningOpRef<mlir::ModuleOp> &workerCoresModule,
                                    mlir::OwningOpRef<mlir::ModuleOp> &managementCoreModule);
    void applyMLIRPipelineWorkerCores(mlir::OwningOpRef<mlir::ModuleOp> &module);
    void applyMLIRPipelineManagementCore(mlir::OwningOpRef<mlir::ModuleOp> &module, bool enableWCETInfo,
                                         const std::string &scheduleJsonPath);

    void applyMLIRPipelineSingleCore(mlir::OwningOpRef<mlir::ModuleOp> &module);

    void setHwConfig(const multivic::HardwareConfig &config);

  private:
    mlir::MLIRContext *mlirContextPtr;
    bool enableIntermediateIRFileOutput = false;
    std::string intermediateIRDir;
    multivic::HardwareConfig hwConfig;

    void writeMLIRModuleToFile(const mlir::ModuleOp &module, const std::string &subDir, const std::string &filename);
};
