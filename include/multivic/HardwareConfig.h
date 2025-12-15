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
    uint64_t workerISpmLocalAddress;
    uint64_t workerISpmGlobalAddress;
    uint64_t workerISpmSize;
    uint64_t workerDSpmLocalAddress;
    uint64_t workerDSpmGlobalAddress;
    uint64_t workerDSpmSize;
    uint64_t workerStackSize;
    uint32_t workerVregLength;

    // Management core configuration
    uint64_t managementMainMemoryAddress;
    uint64_t managementMainMemorySize;
    uint64_t managementStackSize;

    HardwareConfig()
        : workerCoreCount(0), workerISpmLocalAddress(0), workerISpmGlobalAddress(0), workerISpmSize(0),
          workerDSpmLocalAddress(0), workerDSpmGlobalAddress(0), workerDSpmSize(0), workerStackSize(0),
          workerVregLength(0), managementMainMemoryAddress(0), managementMainMemorySize(0), managementStackSize(0)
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
struct SpmConfig
{
    uint64_t localAddress;
    uint64_t globalAddress;
    uint64_t size;
    SpmConfig() : localAddress(0), globalAddress(0), size(0)
    {
    }
};

struct MainMemoryConfig
{
    uint64_t address;
    uint64_t size;
    MainMemoryConfig() : address(0), size(0)
    {
    }
};

struct WorkerCoreConfig
{
    uint32_t count;
    SpmConfig iSpm;
    SpmConfig dSpm;
    uint64_t stackSize;
    uint32_t vregLength;
    WorkerCoreConfig() : count(0), stackSize(0), vregLength(0)
    {
    }
};

struct ManagementCoreConfig
{
    MainMemoryConfig mainMemory;
    uint64_t stackSize;
    ManagementCoreConfig() : stackSize(0)
    {
    }
};

template <> struct MappingTraits<SpmConfig>
{
    static void mapping(IO &io, SpmConfig &spm)
    {
        io.mapRequired("local-address", spm.localAddress);
        io.mapRequired("global-address", spm.globalAddress);
        io.mapRequired("size", spm.size);
    }
};

template <> struct MappingTraits<MainMemoryConfig>
{
    static void mapping(IO &io, MainMemoryConfig &mem)
    {
        io.mapRequired("address", mem.address);
        io.mapRequired("size", mem.size);
    }
};

template <> struct MappingTraits<WorkerCoreConfig>
{
    static void mapping(IO &io, WorkerCoreConfig &config)
    {
        io.mapRequired("count", config.count);
        io.mapRequired("i-spm", config.iSpm);
        io.mapRequired("d-spm", config.dSpm);
        io.mapRequired("stack-size", config.stackSize);
        io.mapRequired("vreg-length", config.vregLength);
    }
};

template <> struct MappingTraits<ManagementCoreConfig>
{
    static void mapping(IO &io, ManagementCoreConfig &config)
    {
        io.mapRequired("main-memory", config.mainMemory);
        io.mapRequired("stack-size", config.stackSize);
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
        config.workerISpmLocalAddress = workerCores.iSpm.localAddress;
        config.workerISpmGlobalAddress = workerCores.iSpm.globalAddress;
        config.workerISpmSize = workerCores.iSpm.size;
        config.workerDSpmLocalAddress = workerCores.dSpm.localAddress;
        config.workerDSpmGlobalAddress = workerCores.dSpm.globalAddress;
        config.workerDSpmSize = workerCores.dSpm.size;
        config.workerStackSize = workerCores.stackSize;
        config.workerVregLength = workerCores.vregLength;
        config.managementMainMemoryAddress = managementCore.mainMemory.address;
        config.managementMainMemorySize = managementCore.mainMemory.size;
        config.managementStackSize = managementCore.stackSize;
    }
};

} // namespace yaml
} // namespace llvm
