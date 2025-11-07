#ifndef MVM_PASSES_H
#define MVM_PASSES_H
#include <memory>
#include <vector>

// Forward-declare the Pass class
namespace mlir
{
class Pass;
} // namespace mlir

namespace mlir::mvm
{

// Factory function for your custom tiling pass.
std::unique_ptr<mlir::Pass> createMVMLinalgTilePass(const std::vector<int64_t> &tileSizes);

// Factory function for your final lowering pass.
std::unique_ptr<mlir::Pass> createFinalLoweringPassToLLVM();

} // namespace mlir::mvm

#endif
