#pragma once
#include "llvm/Support/YAMLTraits.h"
#include <stdint.h>
#include <string>

namespace multivic
{

struct HardwareConfig
{
    // Worker cores configuration
    uint32_t workerCoreCount;
    uint64_t workerISpmStartAddress;
    uint64_t workerISpmTotalSize;
    uint64_t workerDSpmStartAddress;
    uint64_t workerDSpmStackSize;
    uint64_t workerDSpmTotalSize;
    uint32_t workerVregLength;

    // Management core configuration
    uint64_t managementMainMemoryStartAddress;
    uint64_t managementMainMemoryStackSize;
    uint64_t managementMainMemoryTotalSize;

    HardwareConfig()
        : workerCoreCount(0), workerISpmStartAddress(0), workerISpmTotalSize(0), workerDSpmStartAddress(0),
          workerDSpmStackSize(0), workerDSpmTotalSize(0), workerVregLength(0), managementMainMemoryStartAddress(0),
          managementMainMemoryStackSize(0), managementMainMemoryTotalSize(0)
    {
    }

    // Factory function to load from YAML file
    static HardwareConfig fromYAMLFile(const std::string &filePath);
};

} // namespace multivic

// LLVM YAML trait mappings
namespace llvm
{
namespace yaml
{

// Helper structs for parsing nested YAML structure
struct MemoryRegion
{
    uint64_t startAddress;
    uint64_t totalSize;
    uint64_t stackSize;
    MemoryRegion() : startAddress(0), totalSize(0), stackSize(0)
    {
    }
};

struct WorkerCoreConfig
{
    uint32_t count;
    MemoryRegion iSpm;
    MemoryRegion dSpm;
    uint32_t vregLength;
    WorkerCoreConfig() : count(0), vregLength(0)
    {
    }
};

struct ManagementCoreConfig
{
    MemoryRegion mainMemory;
};

template <> struct MappingTraits<MemoryRegion>
{
    static void mapping(IO &io, MemoryRegion &region)
    {
        io.mapRequired("start-address", region.startAddress);
        io.mapRequired("total-size", region.totalSize);
        io.mapOptional("stack-size", region.stackSize, (uint64_t)0);
    }
};

template <> struct MappingTraits<WorkerCoreConfig>
{
    static void mapping(IO &io, WorkerCoreConfig &config)
    {
        io.mapRequired("count", config.count);
        io.mapRequired("i-spm", config.iSpm);
        io.mapRequired("d-spm", config.dSpm);
        io.mapRequired("vreg-length", config.vregLength);
    }
};

template <> struct MappingTraits<ManagementCoreConfig>
{
    static void mapping(IO &io, ManagementCoreConfig &config)
    {
        io.mapRequired("main-memory", config.mainMemory);
    }
};

template <> struct MappingTraits<multivic::HardwareConfig>
{
    static void mapping(IO &io, multivic::HardwareConfig &config)
    {
        // Use temporary structs to parse nested YAML, then flatten
        WorkerCoreConfig workerCores;
        ManagementCoreConfig managementCore;

        io.mapRequired("worker_cores", workerCores);
        io.mapRequired("management_core", managementCore);

        // Flatten into the flat structure
        config.workerCoreCount = workerCores.count;
        config.workerISpmStartAddress = workerCores.iSpm.startAddress;
        config.workerISpmTotalSize = workerCores.iSpm.totalSize;
        config.workerDSpmStartAddress = workerCores.dSpm.startAddress;
        config.workerDSpmStackSize = workerCores.dSpm.stackSize;
        config.workerDSpmTotalSize = workerCores.dSpm.totalSize;
        config.workerVregLength = workerCores.vregLength;
        config.managementMainMemoryStartAddress = managementCore.mainMemory.startAddress;
        config.managementMainMemoryStackSize = managementCore.mainMemory.stackSize;
        config.managementMainMemoryTotalSize = managementCore.mainMemory.totalSize;
    }
};

} // namespace yaml
} // namespace llvm
