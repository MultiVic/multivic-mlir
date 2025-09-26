cmake_minimum_required(VERSION 3.21...3.24)

project(MVM C CXX ASM)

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

mvm_llvm_configure_bundled()

# Add a simple target that depends on LLVM to trigger compilation
add_executable(mvm_test src/main.cpp)
target_link_libraries(mvm_test PRIVATE LLVMCore LLVMSupport)
target_include_directories(mvm_test PRIVATE ${LLVM_INCLUDE_DIRS})
