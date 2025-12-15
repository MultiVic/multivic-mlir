#include "multivic/HardwareConfig.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/YAMLTraits.h"
#include <system_error>

namespace multivic
{

HardwareConfig HardwareConfig::fromYAMLFile(const std::string &filePath)
{
    HardwareConfig config;

    // Read the file into a memory buffer
    llvm::ErrorOr<std::unique_ptr<llvm::MemoryBuffer>> fileOrErr = llvm::MemoryBuffer::getFile(filePath);

    if (std::error_code ec = fileOrErr.getError())
    {
        llvm::errs() << "Error reading YAML file '" << filePath << "': " << ec.message() << "\n";
        return config;
    }

    // Parse the YAML
    llvm::yaml::Input yin(fileOrErr.get()->getBuffer());
    yin >> config;

    if (yin.error())
    {
        llvm::errs() << "Error parsing YAML file '" << filePath << "'\n";
        return config;
    }

    return config;
}

} // namespace multivic
