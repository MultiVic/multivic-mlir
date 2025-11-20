# ---------------------------------------------------------------------------
# Function: multivic_tablegen_passes
# Description: Generates the standard .h.inc and .cpp.inc files for Passes.
# Arguments:
#   TARGET: The name of the cmake target to create (e.g., MultiVicPassesIncGen)
#   TD_FILE: The source .td file (e.g., Passes.td)
#   OUTPUT_BASE: The base name for output files (e.g., Passes)
# ---------------------------------------------------------------------------
function(multivic_tablegen_passes TARGET TD_FILE OUTPUT_BASE)
  # Point TableGen to the definition file
  set(LLVM_TARGET_DEFINITIONS ${TD_FILE})

  # Generate the declarations header (-gen-pass-decls)
  mlir_tablegen(${OUTPUT_BASE}.h.inc -gen-pass-decls)

  # Create the CMake target so other libraries can depend on this
  add_public_tablegen_target(${TARGET})
endfunction()

# ---------------------------------------------------------------------------
# Function: multivic_tablegen_dialect
# Description: Generates Dialect, Enum, and Attribute declarations/definitions.
# Arguments:
#   TARGET: The name of the cmake target to create (e.g., MultiVicDialectIncGen)
#   TD_FILE: The source .td file (e.g., MultiVicDialect.td)
#   DIALECT_NAME: The base name for dialect files (e.g., MultiVicDialect)
# ---------------------------------------------------------------------------
function(multivic_tablegen_dialect TARGET TD_FILE DIALECT_NAME)
  set(LLVM_TARGET_DEFINITIONS ${TD_FILE})

  # 1. Generate Dialect Definitions
  mlir_tablegen(${DIALECT_NAME}.h.inc -gen-dialect-decls)
  mlir_tablegen(${DIALECT_NAME}.cpp.inc -gen-dialect-defs)

  # 2. Generate Enum Definitions (Required for your MemoryRegion enum)
  # We assume the output filenames follow the pattern ${DIALECT_NAME}Enums...
  mlir_tablegen(${DIALECT_NAME}Enums.h.inc -gen-enum-decls)
  mlir_tablegen(${DIALECT_NAME}Enums.cpp.inc -gen-enum-defs)

  # 3. Generate Attribute Definitions
  mlir_tablegen(${DIALECT_NAME}Attributes.h.inc -gen-attrdef-decls)
  mlir_tablegen(${DIALECT_NAME}Attributes.cpp.inc -gen-attrdef-defs)

  # 4. Generate Operations
  # mlir_tablegen(${DIALECT_NAME}Ops.h.inc -gen-op-decls)
  # mlir_tablegen(${DIALECT_NAME}Ops.cpp.inc -gen-op-defs)

  # Create the CMake target
  add_public_tablegen_target(${TARGET})
endfunction()
