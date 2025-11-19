#ifndef MULTIVIC_PASSES_H
#define MULTIVIC_PASSES_H
#include <memory>
#include <vector>

// Forward-declare the Pass class
namespace mlir
{
class Pass;
} // namespace mlir

namespace mlir::multivic
{

// Factory function for your custom tiling pass.
std::unique_ptr<mlir::Pass> createmultivicLinalgTilePass(const std::vector<int64_t> &tileSizes);

} // namespace mlir::multivic

#endif
