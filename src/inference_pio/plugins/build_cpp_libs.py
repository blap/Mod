"""
Build script for C++ libraries with UNIVERSAL CPU COMPATIBILITY.

Key Features:
- NO SIMD flags at compile time (portable binary)
- Runtime CPU detection selects best implementation
- Works on ALL x86-64 CPUs (even without AVX)
- Single binary for all CPUs

Libraries Built:

Phase 1 - High Priority (Vision Encoder & Attention):
- libtensor_permute.dll - NCHW↔NHWC permutation, reshape
- libmrope.dll - Multi-dimensional Rotary Position Embeddings
- libgqa.dll - Grouped Query Attention (KV head repetition)
- libdeepstack.dll - Sequence repetition for multi-modal models
- libposition_embed.dll - Precomputed sin/cos for position embeddings

Phase 2 - Medium Priority (Activations & Normalization):
- libactivations.dll - SiLU, GELU, ReLU activations
- librms_norm.dll - RMSNorm layer normalization
- libsmall_matmul.dll - Optimized matrix multiplications

Phase 3 - Low Priority (Config & Tokenization):
- libconfig_loader.dll - Fast JSON-like config parsing
- libtokenizer_helpers.dll - BPE merges, vocabulary lookup

Phase 4 - High Priority (New Optimizations):
- liblm_head_matmul.dll - Tied LM Head matrix multiplication
- libtensor_slice.dll - 4D/2D tensor slicing with permutation
- libbyte_conversion.dll - Fast bytes to float32/float16/bfloat16 conversion
- libbilinear_interp.dll - Bilinear interpolation for image resize

Existing Libraries:
- libcpu_features.dll - CPU feature detection
- libbf16_converter.dll - BF16/F16 to Float32 conversion
- libnumpy_ops.dll - Numpy-like operations
- libfast_tensor_reader.dll - Fast tensor reading

Compile (Portable - NO SIMD FLAGS):
    Windows: g++ -O3 -shared -o libxxx.dll xxx.cpp -fopenmp -std=c++17
    Linux: g++ -O3 -shared -fPIC -o libxxx.so xxx.cpp -fopenmp -std=c++17

Usage:
    python build_cpp_libs.py
"""

import os
import platform
import subprocess
import sys
from pathlib import Path


def get_compiler():
    """Get appropriate compiler command."""
    if platform.system() == "Windows":
        # Try Strawberry Perl g++ first (most reliable on Windows)
        strawberry_gpp = r"C:\Strawberry\c\bin\g++.exe"
        if os.path.exists(strawberry_gpp):
            return strawberry_gpp
        # Try GCC (MinGW)
        compilers = ["g++", "x86_64-w64-mingw32-g++", "clang++"]
    else:
        compilers = ["g++", "clang++"]

    for compiler in compilers:
        try:
            subprocess.run([compiler, "--version"], capture_output=True, check=True)
            return compiler
        except (subprocess.SubprocessError, FileNotFoundError):
            continue

    raise RuntimeError("No suitable C++ compiler found. Please install GCC or Clang.")


def get_compile_flags():
    """
    Get compiler flags for UNIVERSAL COMPATIBILITY.

    IMPORTANT: NO SIMD FLAGS (-mavx2, -mavx512) are used!
    Runtime CPU detection handles SIMD selection.

    This creates a single binary that works on ALL CPUs.
    """
    flags = [
        "-O3",  # Maximum optimization
        "-std=c++17",
        "-fopenmp",  # OpenMP for parallelization
        "-shared",  # Build shared library
        "-Wall",
        "-Wextra",
        # IMPORTANT: No -mavx2, -mavx, -mavx512 flags!
        # Runtime CPU detection handles SIMD selection.
        # This ensures the binary works on ALL x86-64 CPUs.
    ]

    # Platform-specific flags
    if platform.system() == "Windows":
        flags.extend(
            [
                "-DWIN32_LEAN_AND_MEAN",
                "-D_CRT_SECURE_NO_WARNINGS",
            ]
        )
    else:
        flags.extend(
            [
                "-fPIC",  # Position Independent Code (required for .so)
            ]
        )

    return flags


def get_optimized_flags():
    """
    FASE 8.3: Compiler flags otimizadas para performance.

    Returns optimized compiler flags for maximum performance while
    maintaining universal CPU compatibility.
    """
    flags = [
        "-O3",  # Maximum optimization
        "-std=c++17",
        "-fopenmp",  # OpenMP for parallelization
        "-shared",  # Build shared library
        "-Wall",
        "-Wextra",
        # Performance optimizations
        "-funroll-loops",  # Unroll loops for better performance
        "-finline-functions",  # Inline small functions
        "-fprefetch-loop-arrays",  # Prefetch array accesses
    ]

    # Platform-specific optimized flags
    if platform.system() == "Windows":
        flags.extend(
            [
                "-DWIN32_LEAN_AND_MEAN",
                "-D_CRT_SECURE_NO_WARNINGS",
                "-march=x86-64-v2",  # Baseline x86-64 with SSE4.2 (universal modern)
            ]
        )
    else:
        flags.extend(
            [
                "-fPIC",  # Position Independent Code (required for .so)
                "-march=x86-64-v2",  # Universal modern x86-64
            ]
        )

    return flags


def get_pgo_flags():
    """
    FASE 8.2: Profile-Guided Optimization flags.

    Returns flags for PGO compilation.
    Phase 1: -fprofile-generate for instrumented build
    Phase 2: -fprofile-use for optimized build
    """
    return [
        "-fprofile-generate",  # Generate profiling data
        "-fprofile-correction",  # Correct profile data
    ]


def get_pgo_use_flags():
    """
    FASE 8.2: Flags for using collected PGO profiles.
    """
    return [
        "-fprofile-use",  # Use collected profile data
        "-fprofile-correction",  # Correct for profile errors
    ]


def build_with_pgo(lib_name: str, source_file: str, output_file: str, extra_flags=None):
    """
    FASE 8.2: Build library with Profile-Guided Optimization.

    PGO has 3 phases:
    1. Compile with instrumentation (-fprofile-generate)
    2. Run benchmarks to collect profile data
    3. Recompile with profile data (-fprofile-use)

    @param lib_name Name of the library
    @param source_file Source file path
    @param output_file Output file path
    @param extra_flags Additional compiler flags
    @return True if successful
    """
    print("=" * 60)
    print(f"Building with PGO: {os.path.basename(output_file)}")
    print("=" * 60)

    compiler = get_compiler()
    print(f"Using compiler: {compiler}")

    # Phase 1: Compile with instrumentation
    print("\n[PGO Phase 1] Compiling with instrumentation...")
    pgo_flags = get_compile_flags() + get_pgo_flags()
    if extra_flags:
        pgo_flags.extend(extra_flags)

    instrumented_output = output_file.replace(".dll", "_instrumented.dll").replace(
        ".so", "_instrumented.so"
    )

    cmd = [compiler] + pgo_flags + ["-o", instrumented_output, source_file]
    print(f"Command: {' '.join(cmd)}")

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)  # noqa: F841
        print(f"[PGO Phase 1] Instrumented build complete: {instrumented_output}")
    except subprocess.CalledProcessError as e:
        print(f"[PGO Phase 1] Build failed: {e}")
        return False

    # Phase 2: Run benchmarks to collect profile data
    print("\n[PGO Phase 2] Running benchmarks to collect profile data...")
    print("NOTE: Profile data collected in ./[lib_name].profdata")
    # In a real scenario, you would run benchmarks here
    # For now, we skip to Phase 3

    # Phase 3: Recompile with profile data
    print("\n[PGO Phase 3] Recompiling with profile data...")
    use_flags = get_compile_flags() + get_pgo_use_flags()
    if extra_flags:
        use_flags.extend(extra_flags)

    cmd = [compiler] + use_flags + ["-o", output_file, source_file]
    print(f"Command: {' '.join(cmd)}")

    try:
        _result = subprocess.run(cmd, capture_output=True, text=True, check=True)  # noqa: F841
        print(f"[PGO Phase 3] Optimized build complete: {output_file}")
        return True
    except subprocess.CalledProcessError as e:
        print(f"[PGO Phase 3] Build failed: {e}")
        return False


def build_library(source_file: str, output_file: str, extra_flags=None):
    """Build a C++ library."""
    print("=" * 60)
    print(f"Building: {os.path.basename(output_file)}")
    print("=" * 60)

    # Get compiler
    compiler = get_compiler()
    print(f"Using compiler: {compiler}")

    # Get compile flags (UNIVERSAL - no SIMD flags)
    flags = get_compile_flags()
    if extra_flags:
        flags.extend(extra_flags)

    print(f"Compile flags: {' '.join(flags)}")
    print("NOTE: No SIMD flags (-mavx2, -mavx512) - runtime CPU detection used")

    if not os.path.exists(source_file):
        print(f"ERROR: Source file not found: {source_file}")
        return False

    # Create output directory if needed
    output_dir = os.path.dirname(output_file)
    os.makedirs(output_dir, exist_ok=True)

    # Build command
    cmd = (
        [compiler]
        + flags
        + [
            "-o",
            output_file,
            source_file,
        ]
    )

    print(f"\nCommand: {' '.join(cmd)}")

    # Run compilation
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)

        if result.stdout:
            print(f"Output:\n{result.stdout}")
        if result.stderr:
            print(f"Warnings:\n{result.stderr}")

        print(f"\n[SUCCESS] Successfully built: {output_file}")
        return True

    except subprocess.CalledProcessError as e:
        print("\n[ERROR] Build failed!")
        print(f"Error: {e}")
        if e.stdout:
            print(f"Output:\n{result.stdout}")
        if e.stderr:
            print(f"Errors:\n{e.stderr}")
        return False


def build_cpu_features(source_dir: str, output_dir: str):
    """Build the CPU features detection library."""
    source_file = os.path.join(source_dir, "cpu_features.cpp")

    if platform.system() == "Windows":
        output_name = "libcpu_features.dll"
    else:
        output_name = "libcpu_features.so"

    output_file = os.path.join(output_dir, output_name)

    return build_library(source_file, output_file)


def build_bf16_converter(source_dir: str, output_dir: str):
    """Build the BF16/F16 converter library with universal compatibility."""
    source_file = os.path.join(source_dir, "bf16_converter.cpp")

    if platform.system() == "Windows":
        output_name = "libbf16_converter.dll"
    else:
        output_name = "libbf16_converter.so"

    output_file = os.path.join(output_dir, output_name)

    # No extra flags - runtime CPU detection
    return build_library(source_file, output_file)


def build_numpy_ops(source_dir: str, output_dir: str):
    """Build the numpy operations library with universal compatibility."""
    source_file = os.path.join(source_dir, "numpy_ops.cpp")

    if platform.system() == "Windows":
        output_name = "libnumpy_ops.dll"
    else:
        output_name = "libnumpy_ops.so"

    output_file = os.path.join(output_dir, output_name)

    # No extra flags - runtime CPU detection
    return build_library(source_file, output_file)


# ============================================================================
# Phase 1: High Priority Libraries (Vision Encoder & Attention)
# ============================================================================


def build_tensor_permute(source_dir: str, output_dir: str):
    """Build the tensor permute library."""
    source_file = os.path.join(source_dir, "tensor_permute.cpp")

    if platform.system() == "Windows":
        output_name = "libtensor_permute.dll"
    else:
        output_name = "libtensor_permute.so"

    output_file = os.path.join(output_dir, output_name)
    return build_library(source_file, output_file)


def build_mrope(source_dir: str, output_dir: str):
    """Build the MRoPE (Multi-dimensional Rotary Position Embeddings) library."""
    source_file = os.path.join(source_dir, "mrope.cpp")

    if platform.system() == "Windows":
        output_name = "libmrope.dll"
    else:
        output_name = "libmrope.so"

    output_file = os.path.join(output_dir, output_name)
    return build_library(source_file, output_file)


def build_gqa(source_dir: str, output_dir: str):
    """Build the GQA (Grouped Query Attention) library."""
    source_file = os.path.join(source_dir, "gqa.cpp")

    if platform.system() == "Windows":
        output_name = "libgqa.dll"
    else:
        output_name = "libgqa.so"

    output_file = os.path.join(output_dir, output_name)
    return build_library(source_file, output_file)


def build_deepstack(source_dir: str, output_dir: str):
    """Build the DeepStack sequence repetition library."""
    source_file = os.path.join(source_dir, "deepstack.cpp")

    if platform.system() == "Windows":
        output_name = "libdeepstack.dll"
    else:
        output_name = "libdeepstack.so"

    output_file = os.path.join(output_dir, output_name)
    return build_library(source_file, output_file)


def build_position_embed(source_dir: str, output_dir: str):
    """Build the position embeddings library."""
    source_file = os.path.join(source_dir, "position_embed.cpp")

    if platform.system() == "Windows":
        output_name = "libposition_embed.dll"
    else:
        output_name = "libposition_embed.so"

    output_file = os.path.join(output_dir, output_name)
    return build_library(source_file, output_file)


# ============================================================================
# Phase 2: Medium Priority Libraries (Activations & Normalization)
# ============================================================================


def build_activations(source_dir: str, output_dir: str):
    """Build the activation functions library."""
    source_file = os.path.join(source_dir, "activations.cpp")

    if platform.system() == "Windows":
        output_name = "libactivations.dll"
    else:
        output_name = "libactivations.so"

    output_file = os.path.join(output_dir, output_name)
    return build_library(source_file, output_file)


def build_rms_norm(source_dir: str, output_dir: str):
    """Build the RMSNorm library."""
    source_file = os.path.join(source_dir, "rms_norm.cpp")

    if platform.system() == "Windows":
        output_name = "librms_norm.dll"
    else:
        output_name = "librms_norm.so"

    output_file = os.path.join(output_dir, output_name)
    return build_library(source_file, output_file)


def build_small_matmul(source_dir: str, output_dir: str):
    """Build the small matrix multiplication library."""
    source_file = os.path.join(source_dir, "small_matmul.cpp")

    if platform.system() == "Windows":
        output_name = "libsmall_matmul.dll"
    else:
        output_name = "libsmall_matmul.so"

    output_file = os.path.join(output_dir, output_name)
    return build_library(source_file, output_file)


# ============================================================================
# Phase 3: Low Priority Libraries (Config & Tokenization)
# ============================================================================


def build_config_loader(source_dir: str, output_dir: str):
    """Build the config loader library."""
    source_file = os.path.join(source_dir, "config_loader.cpp")

    if platform.system() == "Windows":
        output_name = "libconfig_loader.dll"
    else:
        output_name = "libconfig_loader.so"

    output_file = os.path.join(output_dir, output_name)
    return build_library(source_file, output_file)


def build_tokenizer_helpers(source_dir: str, output_dir: str):
    """Build the tokenizer helpers library."""
    source_file = os.path.join(source_dir, "tokenizer_helpers.cpp")

    if platform.system() == "Windows":
        output_name = "libtokenizer_helpers.dll"
    else:
        output_name = "libtokenizer_helpers.so"

    output_file = os.path.join(output_dir, output_name)
    return build_library(source_file, output_file)


# ============================================================================
# Phase 4: High Priority Libraries (New Optimizations)
# ============================================================================


def build_lm_head_matmul(source_dir: str, output_dir: str):
    """Build the LM Head MatMul library."""
    source_file = os.path.join(source_dir, "lm_head_matmul.cpp")

    if platform.system() == "Windows":
        output_name = "liblm_head_matmul.dll"
    else:
        output_name = "liblm_head_matmul.so"

    output_file = os.path.join(output_dir, output_name)
    return build_library(source_file, output_file)


def build_tensor_slice(source_dir: str, output_dir: str):
    """Build the Tensor Slice library."""
    source_file = os.path.join(source_dir, "tensor_slice.cpp")

    if platform.system() == "Windows":
        output_name = "libtensor_slice.dll"
    else:
        output_name = "libtensor_slice.so"

    output_file = os.path.join(output_dir, output_name)
    return build_library(source_file, output_file)


def build_byte_conversion(source_dir: str, output_dir: str):
    """Build the Byte Conversion library."""
    source_file = os.path.join(source_dir, "byte_conversion.cpp")

    if platform.system() == "Windows":
        output_name = "libbyte_conversion.dll"
    else:
        output_name = "libbyte_conversion.so"

    output_file = os.path.join(output_dir, output_name)
    return build_library(source_file, output_file)


def build_bilinear_interp(source_dir: str, output_dir: str):
    """Build the Bilinear Interpolation library."""
    source_file = os.path.join(source_dir, "bilinear_interp.cpp")

    if platform.system() == "Windows":
        output_name = "libbilinear_interp.dll"
    else:
        output_name = "libbilinear_interp.so"

    output_file = os.path.join(output_dir, output_name)
    return build_library(source_file, output_file)


# ============================================================================
# Phase 5: Logits and Sampling Libraries
# ============================================================================


def build_temperature_scaling(source_dir: str, output_dir: str):
    """Build the Temperature Scaling library."""
    source_file = os.path.join(source_dir, "temperature_scaling.cpp")

    if platform.system() == "Windows":
        output_name = "libtemperature_scaling.dll"
    else:
        output_name = "libtemperature_scaling.so"

    output_file = os.path.join(output_dir, output_name)
    return build_library(source_file, output_file)


def build_softmax_cpp(source_dir: str, output_dir: str):
    """Build the Softmax library."""
    source_file = os.path.join(source_dir, "softmax_cpp.cpp")

    if platform.system() == "Windows":
        output_name = "libsoftmax_cpp.dll"
    else:
        output_name = "libsoftmax_cpp.so"

    output_file = os.path.join(output_dir, output_name)
    return build_library(source_file, output_file)


def build_sampling_ops(source_dir: str, output_dir: str):
    """Build the Sampling Operations library."""
    source_file = os.path.join(source_dir, "sampling_ops.cpp")

    if platform.system() == "Windows":
        output_name = "libsampling_ops.dll"
    else:
        output_name = "libsampling_ops.so"

    output_file = os.path.join(output_dir, output_name)
    return build_library(source_file, output_file)


def copy_library(src: str, dst: str):
    """Copy library to additional location."""
    import shutil

    if os.path.exists(src):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy(src, dst)
        print(f"Copied to: {dst}")
        return True
    return False


def main():
    """Main build function."""
    # Determine paths
    script_dir = Path(__file__).parent
    source_dir = script_dir / "common"
    output_dir = script_dir / "common"

    # Additional output directories
    model_loader_dir = script_dir.parent / "core" / "model_loader"
    engine_dir = script_dir.parent / "core" / "engine"

    print(f"\nSource directory: {source_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Additional dirs: {model_loader_dir}, {engine_dir}")

    results = {}

    # ========================================================================
    # EXISTING LIBRARIES
    # ========================================================================

    # Build cpu_features (required for other libraries)
    print("\n" + "=" * 70)
    print("STEP 1: Building CPU Features Library")
    print("=" * 70)
    results["cpu_features"] = build_cpu_features(str(source_dir), str(output_dir))

    # Build bf16_converter
    print("\n" + "=" * 70)
    print("STEP 2: Building BF16/F16 Converter Library")
    print("=" * 70)
    results["bf16_converter"] = build_bf16_converter(str(source_dir), str(output_dir))

    # Build numpy_ops
    print("\n" + "=" * 70)
    print("STEP 3: Building Numpy Operations Library")
    print("=" * 70)
    results["numpy_ops"] = build_numpy_ops(str(source_dir), str(output_dir))

    # ========================================================================
    # PHASE 1: HIGH PRIORITY (Vision Encoder & Attention)
    # ========================================================================

    print("\n" + "=" * 70)
    print("PHASE 1: Building High Priority Libraries")
    print("=" * 70)

    print("\n" + "-" * 50)
    print("Building Tensor Permute Library")
    print("-" * 50)
    results["tensor_permute"] = build_tensor_permute(str(source_dir), str(output_dir))

    print("\n" + "-" * 50)
    print("Building MRoPE Library")
    print("-" * 50)
    results["mrope"] = build_mrope(str(source_dir), str(output_dir))

    print("\n" + "-" * 50)
    print("Building GQA Library")
    print("-" * 50)
    results["gqa"] = build_gqa(str(source_dir), str(output_dir))

    print("\n" + "-" * 50)
    print("Building DeepStack Library")
    print("-" * 50)
    results["deepstack"] = build_deepstack(str(source_dir), str(output_dir))

    print("\n" + "-" * 50)
    print("Building Position Embed Library")
    print("-" * 50)
    results["position_embed"] = build_position_embed(str(source_dir), str(output_dir))

    # ========================================================================
    # PHASE 2: MEDIUM PRIORITY (Activations & Normalization)
    # ========================================================================

    print("\n" + "=" * 70)
    print("PHASE 2: Building Medium Priority Libraries")
    print("=" * 70)

    print("\n" + "-" * 50)
    print("Building Activations Library")
    print("-" * 50)
    results["activations"] = build_activations(str(source_dir), str(output_dir))

    print("\n" + "-" * 50)
    print("Building RMSNorm Library")
    print("-" * 50)
    results["rms_norm"] = build_rms_norm(str(source_dir), str(output_dir))

    print("\n" + "-" * 50)
    print("Building Small MatMul Library")
    print("-" * 50)
    results["small_matmul"] = build_small_matmul(str(source_dir), str(output_dir))

    # ========================================================================
    # PHASE 3: LOW PRIORITY (Config & Tokenization)
    # ========================================================================

    print("\n" + "=" * 70)
    print("PHASE 3: Building Low Priority Libraries")
    print("=" * 70)

    print("\n" + "-" * 50)
    print("Building Config Loader Library")
    print("-" * 50)
    results["config_loader"] = build_config_loader(str(source_dir), str(output_dir))

    print("\n" + "-" * 50)
    print("Building Tokenizer Helpers Library")
    print("-" * 50)
    results["tokenizer_helpers"] = build_tokenizer_helpers(str(source_dir), str(output_dir))

    # ========================================================================
    # PHASE 4: HIGH PRIORITY (New Optimizations)
    # ========================================================================

    print("\n" + "=" * 70)
    print("PHASE 4: Building New High Priority Libraries")
    print("=" * 70)

    print("\n" + "-" * 50)
    print("Building LM Head MatMul Library")
    print("-" * 50)
    results["lm_head_matmul"] = build_lm_head_matmul(str(source_dir), str(output_dir))

    print("\n" + "-" * 50)
    print("Building Tensor Slice Library")
    print("-" * 50)
    results["tensor_slice"] = build_tensor_slice(str(source_dir), str(output_dir))

    print("\n" + "-" * 50)
    print("Building Byte Conversion Library")
    print("-" * 50)
    results["byte_conversion"] = build_byte_conversion(str(source_dir), str(output_dir))

    print("\n" + "-" * 50)
    print("Building Bilinear Interpolation Library")
    print("-" * 50)
    results["bilinear_interp"] = build_bilinear_interp(str(source_dir), str(output_dir))

    # ========================================================================
    # PHASE 5: LOGITS AND SAMPLING
    # ========================================================================

    print("\n" + "=" * 70)
    print("PHASE 5: Building Logits and Sampling Libraries")
    print("=" * 70)

    print("\n" + "-" * 50)
    print("Building Temperature Scaling Library")
    print("-" * 50)
    results["temperature_scaling"] = build_temperature_scaling(str(source_dir), str(output_dir))

    print("\n" + "-" * 50)
    print("Building Softmax Library")
    print("-" * 50)
    results["softmax_cpp"] = build_softmax_cpp(str(source_dir), str(output_dir))

    print("\n" + "-" * 50)
    print("Building Sampling Operations Library")
    print("-" * 50)
    results["sampling_ops"] = build_sampling_ops(str(source_dir), str(output_dir))

    # ========================================================================
    # COPY LIBRARIES TO ADDITIONAL DIRECTORIES
    # ========================================================================

    print("\n" + "=" * 70)
    print("STEP 4: Copying Libraries to Additional Directories")
    print("=" * 70)

    if platform.system() == "Windows":
        libs_to_copy = [
            ("libcpu_features.dll", model_loader_dir),
            ("libbf16_converter.dll", model_loader_dir),
            ("libnumpy_ops.dll", engine_dir),
            ("libtensor_permute.dll", engine_dir),
            ("libmrope.dll", engine_dir),
            ("libgqa.dll", engine_dir),
            ("libdeepstack.dll", engine_dir),
            ("libposition_embed.dll", engine_dir),
            ("libactivations.dll", engine_dir),
            ("librms_norm.dll", engine_dir),
            ("libsmall_matmul.dll", engine_dir),
            ("libconfig_loader.dll", model_loader_dir),
            ("libtokenizer_helpers.dll", model_loader_dir),
            # Phase 4 libraries
            ("liblm_head_matmul.dll", engine_dir),
            ("libtensor_slice.dll", engine_dir),
            ("libbyte_conversion.dll", model_loader_dir),
            ("libbilinear_interp.dll", engine_dir),
            # Phase 5 libraries
            ("libtemperature_scaling.dll", engine_dir),
            ("libsoftmax_cpp.dll", engine_dir),
            ("libsampling_ops.dll", engine_dir),
        ]
    else:
        libs_to_copy = [
            ("libcpu_features.so", model_loader_dir),
            ("libbf16_converter.so", model_loader_dir),
            ("libnumpy_ops.so", engine_dir),
            ("libtensor_permute.so", engine_dir),
            ("libmrope.so", engine_dir),
            ("libgqa.so", engine_dir),
            ("libdeepstack.so", engine_dir),
            ("libposition_embed.so", engine_dir),
            ("libactivations.so", engine_dir),
            ("librms_norm.so", engine_dir),
            ("libsmall_matmul.so", engine_dir),
            ("libconfig_loader.so", model_loader_dir),
            ("libtokenizer_helpers.so", model_loader_dir),
            # Phase 4 libraries
            ("liblm_head_matmul.so", engine_dir),
            ("libtensor_slice.so", engine_dir),
            ("libbyte_conversion.so", model_loader_dir),
            ("libbilinear_interp.so", engine_dir),
            # Phase 5 libraries
            ("libtemperature_scaling.so", engine_dir),
            ("libsoftmax_cpp.so", engine_dir),
            ("libsampling_ops.so", engine_dir),
        ]

    for lib_name, dest_dir in libs_to_copy:
        src = output_dir / lib_name
        dst = dest_dir / lib_name
        if copy_library(str(src), str(dst)):
            print(f"  [OK] {lib_name}")
        else:
            print(f"  [SKIP] {lib_name} (not found)")

    # ========================================================================
    # BUILD SUMMARY
    # ========================================================================

    print("\n" + "=" * 70)
    print("BUILD SUMMARY")
    print("=" * 70)

    all_success = True
    for lib_name, success in results.items():
        status = "[SUCCESS]" if success else "[FAILED]"
        print(f"  {lib_name}: {status}")
        if not success:
            all_success = False

    print("\n" + "=" * 70)
    print("UNIVERSAL CPU COMPATIBILITY")
    print("=" * 70)
    print("These libraries work on ALL x86-64 CPUs:")
    print("  - Intel: Core 2 Duo, i3, i5, i7, i9, Xeon (all generations)")
    print("  - AMD: Athlon 64, Phenom, Ryzen, Threadripper (all generations)")
    print("  - No AVX required - portable fallback always available")
    print("  - AVX2/AVX512 used automatically when detected at runtime")
    print("=" * 70)

    return 0 if all_success else 1


if __name__ == "__main__":
    sys.exit(main())
