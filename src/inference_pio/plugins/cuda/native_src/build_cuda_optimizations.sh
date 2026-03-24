#!/bin/bash
# Build script for CUDA Optimizations on Linux
# Requires: CUDA Toolkit, GCC/G++, CMake (optional)
#
# Usage: ./build_cuda_optimizations.sh [Release|Debug]

set -e

# Configuration
BUILD_TYPE="${1:-Release}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUTPUT_DIR="$(dirname "$SCRIPT_DIR")"
SOURCE_DIR="$SCRIPT_DIR"
BUILD_DIR="$SCRIPT_DIR/build"

echo "==============================================="
echo "CUDA Optimizations Build Script (Linux)"
echo "==============================================="
echo "Build Type: $BUILD_TYPE"
echo "Output Dir: $OUTPUT_DIR"
echo "==============================================="

# Check for CUDA
if [ -z "$CUDA_PATH" ]; then
    if [ -d "/usr/local/cuda" ]; then
        CUDA_PATH="/usr/local/cuda"
    elif [ -d "/opt/cuda" ]; then
        CUDA_PATH="/opt/cuda"
    else
        echo "ERROR: CUDA not found. Please set CUDA_PATH or install CUDA."
        exit 1
    fi
fi

echo "CUDA Path: $CUDA_PATH"

# Add CUDA to PATH
export PATH="$CUDA_PATH/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_PATH/lib64:$LD_LIBRARY_PATH"

# Create build directory
mkdir -p "$BUILD_DIR"
cd "$BUILD_DIR"

# Source files
SOURCES=(
    "$SOURCE_DIR/cuda_stream_manager.cu"
    "$SOURCE_DIR/cuda_async_prefetch.cu"
    "$SOURCE_DIR/cuda_multi_stream_pipeline.cu"
    "$SOURCE_DIR/cuda_fused_kernels.cu"
)

# Compiler flags
NVCC_FLAGS="-O3 -use_fast_math -std=c++17"
if [ "$BUILD_TYPE" == "Debug" ]; then
    NVCC_FLAGS="-G -g -std=c++17"
fi

# Detect GPU architecture
echo "Detecting GPU architecture..."
GPU_ARCHS=$(nvcc --list-gpu-arch 2>/dev/null || echo "")

if [ -z "$GPU_ARCHS" ]; then
    echo "WARNING: Could not detect GPU architecture, using sm_61 as default"
    CUDA_ARCH="sm_61"
else
    echo "Detected GPU architectures: $GPU_ARCHS"
    # Use first detected architecture
    CUDA_ARCH=$(echo "$GPU_ARCHS" | head -n1)
fi

echo "Using CUDA architecture: $CUDA_ARCH"

# Build command
echo "Building CUDA optimizations library..."
nvcc -shared -o "$OUTPUT_DIR/libcuda_optimizations.so" \
    -arch=$CUDA_ARCH \
    $NVCC_FLAGS \
    -Xcompiler="-O3 -fPIC" \
    -lcudart -L"$CUDA_PATH/lib64" \
    "${SOURCES[@]}"

# Check if build succeeded
if [ -f "$OUTPUT_DIR/libcuda_optimizations.so" ]; then
    echo "==============================================="
    echo "Build successful!"
    echo "Output: $OUTPUT_DIR/libcuda_optimizations.so"
    echo "==============================================="
    
    # Copy to common plugins directory
    if [ -d "$SCRIPT_DIR/../common" ]; then
        cp "$OUTPUT_DIR/libcuda_optimizations.so" "$SCRIPT_DIR/../common/"
        echo "Copied to common plugins directory"
    fi
else
    echo "ERROR: Build completed but output file not found!"
    exit 1
fi

# Cleanup
cd "$SCRIPT_DIR"
