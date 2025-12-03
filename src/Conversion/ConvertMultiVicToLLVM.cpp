#include "multivic/Conversion/Passes.h"

namespace mlir::multivic
{
#define GEN_PASS_DEF_CONVERTMULTIVICTOLLVM
#include "multivic/Conversion/Passes.h.inc"
} // namespace mlir::multivic

using namespace mlir;

namespace
{
struct ConvertMultiVicToLLVMPass : public multivic::impl::ConvertMultiVicToLLVMBase<ConvertMultiVicToLLVMPass>
{
    using Base = multivic::impl::ConvertMultiVicToLLVMBase<ConvertMultiVicToLLVMPass>;
    using Base::Base;

    void runOnOperation() override
    {
    }
};
} // anonymous namespace

namespace mlir::multivic
{
std::unique_ptr<Pass> createConvertMultiVicToLLVMPass()
{
    return std::make_unique<ConvertMultiVicToLLVMPass>();
}
} // namespace mlir::multivic
