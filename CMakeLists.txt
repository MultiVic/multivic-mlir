cmake_minimum_required(VERSION 3.29)

include(FetchContent)

set(CMAKE_C_COMPILER clang)
set(CMAKE_CXX_COMPILER clang++)
set(CMAKE_LINKER_TYPE LLD)

project(MVM C CXX ASM)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)

# Set the default CMake build type so some of the build type dependent setting
# in the submodules and functions (IREE assertion) can be set properly.
set(DEFAULT_CMAKE_BUILD_TYPE "Release")
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  message(STATUS "No build type selected, default to ${DEFAULT_CMAKE_BUILD_TYPE}")
  set(CMAKE_BUILD_TYPE "${DEFAULT_CMAKE_BUILD_TYPE}" CACHE STRING "Build type (default ${DEFAULT_CMAKE_BUILD_TYPE})" FORCE)
endif()

# ------------------- CMake modules --------------------------
list(APPEND CMAKE_MODULE_PATH
  ${CMAKE_CURRENT_LIST_DIR}/build_tools/cmake/
)

include(mvm_llvm)
include(mvm_tablegen)

# Add LLVM
mvm_llvm_configure_bundled()

# Add external projects
message(STATUS "Configuring third_party/stablehlo")
list(APPEND CMAKE_MESSAGE_INDENT "  ")
mvm_llvm_add_external_project(stablehlo ${CMAKE_CURRENT_SOURCE_DIR}/third_party/stablehlo)
list(POP_BACK CMAKE_MESSAGE_INDENT)

# YAML C++ library
FetchContent_Declare(
  yaml-cpp
  GIT_REPOSITORY https://github.com/jbeder/yaml-cpp.git
  GIT_TAG bbf8bdb087bb3f3621ca0a5ace06047805f4e9f3
)
FetchContent_MakeAvailable(yaml-cpp)

# Create the executable
file(GLOB SRC_FILES_ANALYSIS "src/Analysis/*.cpp")
file(GLOB SRC_FILES_CONVERSION "src/Conversion/*.cpp")
file(GLOB SRC_FILES_TRANSFORMS "src/Transforms/*.cpp")
file(GLOB SRC_FILES_DIALECTS "src/Dialect/*.cpp")

add_executable(mvm_compile 
  src/main.cpp
  src/Utils.cpp
  src/MLIRPipelines.cpp
  ${SRC_FILES_ANALYSIS}
  ${SRC_FILES_CONVERSION}
  ${SRC_FILES_TRANSFORMS}
  ${SRC_FILES_DIALECTS}
)

# Use llvm and mlir include dirs, to find the base includes for tablegen
include_directories(
  ${LLVM_INCLUDE_DIRS}
  ${MLIR_INCLUDE_DIRS}
)

# Add tablegen targets for Passes and Dialect
multivic_tablegen_passes(
  MultivicPassesIncGen_Analysis
  include/multivic/Analysis/Passes.td
  include/multivic/Analysis/Passes
)

multivic_tablegen_passes(
  MultiVicPassesIncGen_Transforms
  include/multivic/Transforms/Passes.td
  include/multivic/Transforms/Passes
)

multivic_tablegen_passes(
  MultiVicPassesIncGen_Conversion
  include/multivic/Conversion/Passes.td
  include/multivic/Conversion/Passes
)

multivic_tablegen_dialect(
  MultiVicDialectIncGen
  include/multivic/Dialect/MultiVicDialect.td
  include/multivic/Dialect/MultiVicDialect
)

# set_property(TARGET mvm_compile PROPERTY LINKER_TYPE LLD)

target_include_directories(mvm_compile PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_BINARY_DIR}/include
)

# Add dependencies to trigger the tablegen generation
add_dependencies(mvm_compile PassesIncGen StablehloLinalgTransformsPassIncGen)
add_dependencies(mvm_compile mlir_c_runner_utils)  # emits libmlir_c_runner_utils without linking it
add_dependencies(mvm_compile MultivicPassesIncGen_Analysis MultiVicPassesIncGen_Transforms MultiVicPassesIncGen_Conversion MultiVicDialectIncGen)

# Link against libraries (this also triggers compilation of these dependencies)
target_link_libraries(mvm_compile PRIVATE 
  StablehloOps
  StablehloRegister
  StablehloLinalgTransforms
  
  MLIRRegisterAllDialects # TODO currently linking all dialects, reduce to necessary ones later
  MLIRRegisterAllPasses # TODO currently linking all passes, reduce to necessary ones later
  MLIRParser
  MLIRPass
  MLIRIR
  MLIRBuiltinToLLVMIRTranslation
  MLIRLLVMToLLVMIRTranslation

  LLVMX86Info
  LLVMX86Desc
  LLVMSupport
  LLVMTarget
  LLVMCodeGen
  LLVMX86CodeGen
  LLVMMC

  yaml-cpp::yaml-cpp
)

target_include_directories(mvm_compile PRIVATE 
  ${LLVM_INCLUDE_DIRS}
  ${MLIR_INCLUDE_DIRS}
)

# Deactivate RTTI for now (LLVM is built without it), if you need it, you have to change the LLVM config in mvm_llvm.cmake
set(NO_RTTI "-fno-rtti")
add_definitions(${NO_RTTI})
