#pragma once
#include "llvm/Support/YAMLTraits.h"
#include <stdint.h>
#include <string>
#include <vector>

namespace multivic
{

struct HardwareConfig
{
    // Worker cores configuration
    uint32_t workerCoreCount;
    std::vector<uint64_t> workerISpmLocalAddresses;
    std::vector<uint64_t> workerISpmGlobalAddresses;
    std::vector<uint64_t> workerISpmSizes;
    std::vector<uint64_t> workerDSpmLocalAddresses;
    std::vector<uint64_t> workerDSpmGlobalAddresses;
    std::vector<uint64_t> workerDSpmSizes;
    std::vector<uint64_t> workerDSpmHeapOffsets;
    std::vector<uint64_t> workerStackSizes;
    std::vector<uint32_t> workerVregLengths;

    // Management core configuration
    uint64_t managementMainMemoryAddress;
    uint64_t managementMainMemorySize;
    uint64_t managementStackSize;

    HardwareConfig()
        : workerCoreCount(0), workerISpmLocalAddresses(), workerISpmGlobalAddresses(), workerISpmSizes(),
          workerDSpmLocalAddresses(), workerDSpmGlobalAddresses(), workerDSpmSizes(), workerDSpmHeapOffsets(),
          workerStackSizes(), workerVregLengths(), managementMainMemoryAddress(0), managementMainMemorySize(0),
          managementStackSize(0)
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

// New helper structs for the updated YAML layout
struct WorkerCoreDefaults
{
    uint64_t stackSize;
    uint64_t heapOffset;
    uint32_t vregLength;
    WorkerCoreDefaults() : stackSize(0), heapOffset(0), vregLength(0)
    {
    }
};

struct WorkerCoreEntry
{
    uint32_t id;
    SpmConfig iSpm;
    SpmConfig dSpm;
    uint64_t stackSize;
    uint64_t heapOffset;
    uint32_t vregLength;
    WorkerCoreEntry() : id(0), stackSize(0), heapOffset(0), vregLength(0)
    {
    }
};

struct WorkerCoresConfig
{
    WorkerCoreDefaults defaults;
    std::vector<WorkerCoreEntry> cores;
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

template <> struct MappingTraits<WorkerCoreDefaults>
{
    static void mapping(IO &io, WorkerCoreDefaults &defaults)
    {
        io.mapRequired("stack-size", defaults.stackSize);
        io.mapOptional("heap-offset", defaults.heapOffset, static_cast<uint64_t>(0));
        io.mapRequired("vreg-length", defaults.vregLength);
    }
};

template <> struct MappingTraits<WorkerCoreEntry>
{
    static void mapping(IO &io, WorkerCoreEntry &entry)
    {
        io.mapRequired("id", entry.id);
        io.mapRequired("i-spm", entry.iSpm);
        io.mapRequired("d-spm", entry.dSpm);
        io.mapOptional("stack-size", entry.stackSize);
        io.mapOptional("heap-offset", entry.heapOffset);
        io.mapOptional("vreg-length", entry.vregLength);
    }
};

template <> struct MappingTraits<WorkerCoresConfig>
{
    static void mapping(IO &io, WorkerCoresConfig &config)
    {
        io.mapRequired("defaults", config.defaults);
        io.mapRequired("cores", config.cores);
    }
};

template <> struct SequenceTraits<std::vector<WorkerCoreEntry>>
{
    static size_t size(IO &io, std::vector<WorkerCoreEntry> &seq)
    {
        return seq.size();
    }
    static WorkerCoreEntry &element(IO &io, std::vector<WorkerCoreEntry> &seq, size_t index)
    {
        if (index >= seq.size())
            seq.resize(index + 1);
        return seq[index];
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
        WorkerCoresConfig workerCores;
        ManagementCoreConfig managementCore;

        io.mapRequired("worker_cores", workerCores);
        io.mapRequired("management_core", managementCore);

        config.workerCoreCount = static_cast<uint32_t>(workerCores.cores.size());
        config.workerISpmLocalAddresses.clear();
        config.workerISpmGlobalAddresses.clear();
        config.workerISpmSizes.clear();
        config.workerDSpmLocalAddresses.clear();
        config.workerDSpmGlobalAddresses.clear();
        config.workerDSpmSizes.clear();
        config.workerDSpmHeapOffsets.clear();
        config.workerStackSizes.clear();
        config.workerVregLengths.clear();

        for (const auto &core : workerCores.cores)
        {
            config.workerISpmLocalAddresses.push_back(core.iSpm.localAddress);
            config.workerISpmGlobalAddresses.push_back(core.iSpm.globalAddress);
            config.workerISpmSizes.push_back(core.iSpm.size);
            config.workerDSpmLocalAddresses.push_back(core.dSpm.localAddress);
            config.workerDSpmGlobalAddresses.push_back(core.dSpm.globalAddress);
            config.workerDSpmSizes.push_back(core.dSpm.size);

            uint64_t stackSize = core.stackSize ? core.stackSize : workerCores.defaults.stackSize;
            uint64_t heapOffset = core.heapOffset ? core.heapOffset : workerCores.defaults.heapOffset;
            uint32_t vregLength = core.vregLength ? core.vregLength : workerCores.defaults.vregLength;
            config.workerDSpmHeapOffsets.push_back(heapOffset);
            config.workerStackSizes.push_back(stackSize);
            config.workerVregLengths.push_back(vregLength);
        }

        config.managementMainMemoryAddress = managementCore.mainMemory.address;
        config.managementMainMemorySize = managementCore.mainMemory.size;
        config.managementStackSize = managementCore.stackSize;
    }
};

} // namespace yaml
} // namespace llvm
