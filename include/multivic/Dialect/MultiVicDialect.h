#pragma once
#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OpImplementation.h"

// Include auto-generated headers
#include "multivic/Dialect/MultiVicDialect.h.inc"

#include "multivic/Dialect/MultiVicDialectEnums.h.inc"

#define GET_ATTRDEF_CLASSES
#include "multivic/Dialect/MultiVicDialectAttributes.h.inc"

#define GET_OP_CLASSES
#include "multivic/Dialect/MultiVicDialectOps.h.inc"
