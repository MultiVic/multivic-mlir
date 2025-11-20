#include "multivic/Dialect/MultiVicDialect.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace mlir;
using namespace mlir::multivic;

#include "multivic/Dialect/MultiVicDialect.cpp.inc"
#include "multivic/Dialect/MultiVicDialectEnums.cpp.inc"

#define GET_ATTRDEF_CLASSES
#include "multivic/Dialect/MultiVicDialectAttributes.cpp.inc"
// #include "multivic/Dialect/MultiVicDialectOps.cpp.inc"

void MultiVicDialect::initialize()
{
    //     addOperations<
    // #define GET_OP_LIST
    // #include "multivic/Dialect/MultiVicDialectOps.cpp.inc"
    //         >();

    addAttributes<
#define GET_ATTRDEF_LIST
#include "multivic/Dialect/MultiVicDialectAttributes.cpp.inc"
        >();
}
