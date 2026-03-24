#!/bin/bash
# Build script for C++ Loader Optimizations on Linux
#
# Requirements:
#   - g++ with C++17 support
#   - CMake 3.10+
#   - OpenMP (libomp-dev)
#
# Usage:
#   ./build_cpp.sh [Release|Debug]
#

set -e

# Configuration
BUILD_TYPE="${1:-Release}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
OUTPUT_DIR="${SCRIPT_DIR}/src/inference_pio/plugins/common"

echo "============================================"
echo "Building C++ Loader Optimizations"
echo "============================================"
echo "Build type: ${BUILD_TYPE}"
echo ""

# Check for g++
if ! command -v g++ &> /dev/null; then
    echo "ERROR: g++ not found"
    echo "Please install build-essential: sudo apt-get install build-essential"
    exit 1
fi

# Check for cmake
if ! command -v cmake &> /dev/null; then
    echo "ERROR: cmake not found"
    echo "Please install cmake: sudo apt-get install cmake"
    exit 1
fi

# Create build directory
mkdir -p "${BUILD_DIR}"

# Run cmake
echo "Running cmake..."
cd "${BUILD_DIR}"
cmake -DCMAKE_BUILD_TYPE="${BUILD_TYPE}" ..

# Build
echo ""
echo "Building libraries..."
make -j$(nproc)

echo ""
echo "============================================"
echo "Build completed successfully!"
echo "============================================"
echo ""
echo "Output directory: ${OUTPUT_DIR}"
echo ""
echo "Generated libraries:"
ls -la "${OUTPUT_DIR}"/*.so 2>/dev/null || echo "No .so files found"
echo ""
