# CMakeLists.txt for CUDA Optimizations
# Supports: Windows (Visual Studio + NVCC), Linux (NVCC)
#
# Build instructions:
#   Windows (Visual Studio):
#     mkdir build && cd build
#     cmake -G "Visual Studio 17 2022" -A x64 ..
#     cmake --build . --config Release
#
#   Windows (Ninja):
#     mkdir build && cd build
#     cmake -G Ninja -DCMAKE_CUDA_COMPILER=nvcc ..
#     cmake --build .
#
#   Linux:
#     mkdir build && cd build
#     cmake -DCMAKE_CUDA_COMPILER=nvcc ..
#     make -j$(nproc)
#
# Output: libcuda_optimizations.dll (Windows) or libcuda_optimizations.so (Linux)

cmake_minimum_required(VERSION 3.20)

# Enable CUDA language
project(cuda_optimizations VERSION 1.0.0 LANGUAGES CXX CUDA)

# ============================================================================
# CUDA Configuration
# ============================================================================

# Find CUDA
find_package(CUDAToolkit REQUIRED)

if(NOT CUDAToolkit_FOUND)
    message(FATAL_ERROR "CUDA Toolkit not found. Please install CUDA from https://developer.nvidia.com/cuda-downloads")
endif()

message(STATUS "CUDA Toolkit Version: ${CUDAToolkit_VERSION}")
message(STATUS "CUDA Compiler: ${CMAKE_CUDA_COMPILER}")

# Set CUDA architectures based on detected GPU or user specification
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    # Try to detect GPU architecture
    execute_process(
        COMMAND ${CMAKE_CUDA_COMPILER} --list-gpu-arch
        OUTPUT_VARIABLE CUDA_ARCH_OUTPUT
        ERROR_QUIET
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    
    if(CUDA_ARCH_OUTPUT MATCHES "sm_86")
        set(CMAKE_CUDA_ARCHITECTURES 86)
    elseif(CUDA_ARCH_OUTPUT MATCHES "sm_75")
        set(CMAKE_CUDA_ARCHITECTURES 75)
    elseif(CUDA_ARCH_OUTPUT MATCHES "sm_70")
        set(CMAKE_CUDA_ARCHITECTURES 70)
    elseif(CUDA_ARCH_OUTPUT MATCHES "sm_61")
        set(CMAKE_CUDA_ARCHITECTURES 61)
    elseif(CUDA_ARCH_OUTPUT MATCHES "sm_60")
        set(CMAKE_CUDA_ARCHITECTURES 60)
    elseif(CUDA_ARCH_OUTPUT MATCHES "sm_52")
        set(CMAKE_CUDA_ARCHITECTURES 52)
    elseif(CUDA_ARCH_OUTPUT MATCHES "sm_50")
        set(CMAKE_CUDA_ARCHITECTURES 50)
    else()
        # Default to multiple architectures for compatibility
        set(CMAKE_CUDA_ARCHITECTURES 60 61 70 75 80 86)
    endif()
endif()

message(STATUS "CUDA Architectures: ${CMAKE_CUDA_ARCHITECTURES}")

# ============================================================================
# C++ Standard
# ============================================================================
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# ============================================================================
# Platform-specific settings
# ============================================================================
if(WIN32)
    set(CMAKE_SHARED_LIBRARY_PREFIX "")
    set(CMAKE_SHARED_LIBRARY_SUFFIX ".dll")
    add_definitions(-D_WIN32_WINNT=0x0601)
    add_definitions(-DWIN32_LEAN_AND_MEAN)
    add_definitions(-DNOMINMAX)
    add_definitions(-D_CRT_SECURE_NO_WARNINGS)
    
    if(MSVC)
        message(STATUS "Using Visual Studio Compiler (MSVC_VERSION=${MSVC_VERSION})")
        add_compile_options(/O2 /W3 /std:c++17 /MP)
        add_compile_options(/permissive-)
        add_compile_options(/wd4267 /wd4244 /wd4996)
        
        # CUDA specific MSVC options
        set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xcompiler=\"/O2 /W3\"")
    endif()
else()
    set(CMAKE_SHARED_LIBRARY_PREFIX "lib")
    set(CMAKE_SHARED_LIBRARY_SUFFIX ".so")
    set(CMAKE_POSITION_INDEPENDENT_CODE ON)
    
    # GCC/Clang optimization flags
    set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG -march=native")
    set(CMAKE_CUDA_FLAGS_RELEASE "-O3 -DNDEBUG")
endif()

# ============================================================================
# Output directories
# ============================================================================
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/src/inference_pio/plugins/cuda)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/src/inference_pio/plugins/cuda)
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/src/inference_pio/plugins/cuda)

foreach(CONFIG_TYPE ${CMAKE_CONFIGURATION_TYPES})
    string(TOUPPER ${CONFIG_TYPE} CONFIG_TYPE_UPPER)
    set(CMAKE_LIBRARY_OUTPUT_DIRECTORY_${CONFIG_TYPE_UPPER} ${CMAKE_SOURCE_DIR}/src/inference_pio/plugins/cuda)
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_${CONFIG_TYPE_UPPER} ${CMAKE_SOURCE_DIR}/src/inference_pio/plugins/cuda)
    set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY_${CONFIG_TYPE_UPPER} ${CMAKE_SOURCE_DIR}/src/inference_pio/plugins/cuda)
endforeach()

# ============================================================================
# CUDA Source Files
# ============================================================================
set(CUDA_SOURCES
    c_src/cuda_stream_manager.cu
    c_src/cuda_async_prefetch.cu
    c_src/cuda_multi_stream_pipeline.cu
    c_src/cuda_fused_kernels.cu
)

# ============================================================================
# CUDA Compiler Flags
# ============================================================================
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --use_fast_math")
set(CMAKE_CUDA_FLAGS_RELEASE "${CMAKE_CUDA_FLAGS_RELEASE} --use_fast_math")

# Enable verbose PTX output for debugging (optional)
# set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -ptxas-options=-v")

# ============================================================================
# Library: cuda_optimizations
# ============================================================================
add_library(cuda_optimizations SHARED ${CUDA_SOURCES})

# Include directories
target_include_directories(cuda_optimizations PRIVATE
    ${CMAKE_SOURCE_DIR}/c_src
    ${CUDAToolkit_INCLUDE_DIRS}
)

# Link CUDA runtime
target_link_libraries(cuda_optimizations PRIVATE
    CUDA::cudart
    CUDA::cuda_driver
)

# Set CUDA properties
set_target_properties(cuda_optimizations PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
)

# Windows specific: export all symbols
if(WIN32 AND MSVC)
    set_target_properties(cuda_optimizations PROPERTIES
        WINDOWS_EXPORT_ALL_SYMBOLS TRUE
    )
endif()

# ============================================================================
# Installation
# ============================================================================
install(TARGETS cuda_optimizations
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
    RUNTIME DESTINATION bin
)

# Install header files (if any)
# install(FILES c_src/cuda_optimizations.h DESTINATION include)

# ============================================================================
# Configuration Summary
# ============================================================================
message(STATUS "")
message(STATUS "===============================================")
message(STATUS "CUDA Optimizations Configuration Summary")
message(STATUS "===============================================")
message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")
message(STATUS "C++ Standard: ${CMAKE_CXX_STANDARD}")
message(STATUS "CUDA Standard: ${CMAKE_CUDA_STANDARD}")
message(STATUS "Platform: ${CMAKE_SYSTEM_NAME} ${CMAKE_SYSTEM_PROCESSOR}")
message(STATUS "")
message(STATUS "CUDA:")
message(STATUS "  - Toolkit Version: ${CUDAToolkit_VERSION}")
message(STATUS "  - Compiler: ${CMAKE_CUDA_COMPILER}")
message(STATUS "  - Architectures: ${CMAKE_CUDA_ARCHITECTURES}")
message(STATUS "")
message(STATUS "Compiler:")
if(MSVC)
    message(STATUS "  - Visual Studio: ${MSVC_VERSION}")
else()
    message(STATUS "  - CXX Compiler: ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}")
endif()
message(STATUS "")
message(STATUS "Output directory: ${CMAKE_LIBRARY_OUTPUT_DIRECTORY}")
message(STATUS "===============================================")
message(STATUS "")
