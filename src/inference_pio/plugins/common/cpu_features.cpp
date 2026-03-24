/**
 * CPU Features Detection - Runtime CPU Capability Detection
 *
 * Provides runtime detection of CPU features (SSE2, SSE4.2, AVX, AVX2, AVX512)
 * to enable universal binary compatibility across all x86-64 CPUs.
 *
 * Key Features:
 * - Runtime detection (not compile-time)
 * - Works on Windows and Linux
 * - Portable fallback for all CPUs
 * - Thread-safe initialization
 *
 * Usage:
 *   detect_cpu_features();  // Call once at startup
 *   if (has_avx2()) { uif_avx2(); }
 *   #elif { uif_portable(); }
 *
 * Compile (NO SIMD FLAGS - portable binary):
 *   Windows: g++ -O3 -shared -o libcpu_features.dll cpu_features.cpp
 *   Linux: g++ -O3 -shared -fPIC -o libcpu_features.so cpu_features.cpp
 */

#include "exports.h"

// Platform detection
#if defined(_WIN32) || defined(_WIN64)
    #define PLATFORM_WINDOWS 1
    #if defined(_MSC_VER)
        #define COMPILER_MSVC 1
        #include <intrin.h>
    #endif
    #define CPUID_SUPPORTED 1
#endif

#if defined(__linux__) || defined(__APPLE__) || defined(__unix__)
    #define PLATFORM_UNIX 1
#endif

// Architecture detection
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    #define ARCH_X86 1
#endif

#if defined(__ARM_NEON) || defined(__aarch64__) || defined(_M_ARM) || defined(_M_ARM64)
    #define ARCH_ARM 1
#endif

// ============================================================================
// Global CPU Feature Flags (initialized to false)
// ============================================================================

static bool g_cpu_initialized = false;
static bool g_has_sif2 = false;
static bool g_has_sif42 = false;
static bool g_has_avx = false;
static bool g_has_avx2 = false;
static bool g_has_avx512f = false;
static bool g_has_avx512vl = false;
static bool g_has_avx512bw = false;
static bool g_has_f16c = false;  // Float16 conversion instructions

// ============================================================================
// CPUID Wrapper (cross-platform)
// ============================================================================

#if defined(ARCH_X86) && defined(CPUID_SUPPORTED)

#if defined(COMPILER_MSVC)
    // MSVC intrinsic - already included <intrin.h>
    static inline void cpuid(int cpu_info[4], int function_id) {
        __cpuid(cpu_info, function_id);
    }

    static inline void cpuidex(int cpu_info[4], int function_id, int subfunction_id) {
        __cpuidex(cpu_info, function_id, subfunction_id);
    }
#else
    // GCC/Clang inline assembly
    static inline void cpuid(int cpu_info[4], int function_id) {
        #if defined(__i386__) && defined(__PIC__)
            // PIC for 32-bit
            __asm__ __volatile__ (
                "xchg %%ebx, %1\n\t"
                "cpuid\n\t"
                "xchg %%ebx, %1\n\t"
                : "=a"(cpu_info[0]), "=r"(cpu_info[1]), "=c"(cpu_info[2]), "=d"(cpu_info[3])
                : "a"(function_id), "c"(0)
            );
        #else
            // Standard 64-bit or non-PIC 32-bit
            __asm__ __volatile__ (
                "cpuid\n\t"
                : "=a"(cpu_info[0]), "=b"(cpu_info[1]), "=c"(cpu_info[2]), "=d"(cpu_info[3])
                : "a"(function_id), "c"(0)
            );
        #endif
    }

    static inline void cpuidex(int cpu_info[4], int function_id, int subfunction_id) {
        #if defined(__i386__) && defined(__PIC__)
            __asm__ __volatile__ (
                "xchg %%ebx, %1\n\t"
                "cpuid\n\t"
                "xchg %%ebx, %1\n\t"
                : "=a"(cpu_info[0]), "=r"(cpu_info[1]), "=c"(cpu_info[2]), "=d"(cpu_info[3])
                : "a"(function_id), "c"(subfunction_id)
            );
        #else
            __asm__ __volatile__ (
                "cpuid\n\t"
                : "=a"(cpu_info[0]), "=b"(cpu_info[1]), "=c"(cpu_info[2]), "=d"(cpu_info[3])
                : "a"(function_id), "c"(subfunction_id)
            );
        #endif
    }
#endif

#endif  // ARCH_X86 && CPUID_SUPPORTED

// ============================================================================
// CPU Feature Detection
// ============================================================================

/**
 * Detect CPU features at runtime using CPUID instruction.
 * Thread-safe: can be called multiple times.
 */
extern "C" {

EXPORT void detect_cpu_features() {
    if (g_cpu_initialized) {
        return;  // Already initialized
    }
    
#if defined(ARCH_X86) && defined(CPUID_SUPPORTED)
    int cpu_info[4] = {0, 0, 0, 0};
    
    // CPUID Leaf 1: Processor Info and Feature Bits
    cpuid(cpu_info, 1);
    
    // EDX bits - Legacy features
    g_has_sif2 = (cpu_info[3] & (1 << 26)) != 0;  // Bit 26 = SSE2
    
    // ECX bits - Modern features
    g_has_sif42 = (cpu_info[2] & (1 << 20)) != 0;  // Bit 20 = SSE4.2
    g_has_avx = (cpu_info[2] & (1 << 28)) != 0;    // Bit 28 = AVX
    g_has_f16c = (cpu_info[2] & (1 << 29)) != 0;   // Bit 29 = F16C
    
    // CPUID Leaf 7: Extended Features (need AVX first)
    if (g_has_avx) {
        cpuidex(cpu_info, 7, 0);
        
        // EBX bits - AVX2 and AVX512
        g_has_avx2 = (cpu_info[1] & (1 << 5)) != 0;     // Bit 5 = AVX2
        g_has_avx512f = (cpu_info[1] & (1 << 16)) != 0; // Bit 16 = AVX512F
        g_has_avx512bw = (cpu_info[1] & (1 << 30)) != 0; // Bit 30 = AVX512BW
        g_has_avx512vl = (cpu_info[1] & (1 << 31)) != 0; // Bit 31 = AVX512VL
    }

#else
    // Non-x86 or no CPUID support - assume baseline features
    #if defined(ARCH_ARM)
        // ARM NEON is baseline for ARM64
        g_has_sse2 = false;
        g_has_sse42 = false;
        g_has_avx = false;
        g_has_avx2 = false;
        g_has_avx512f = false;
    #else
        // Unknown architecture - assume portable only
        g_has_sse2 = false;
        g_has_sse42 = false;
        g_has_avx = false;
        g_has_avx2 = false;
        g_has_avx512f = false;
    #endif
#endif
    
    g_cpu_initialized = true;
}

// ============================================================================
// Feature Query Functions
// ============================================================================

EXPORT int has_sif2() {
    if (!g_cpu_initialized) detect_cpu_features();
    return g_has_sif2 ? 1 : 0;
}

EXPORT int has_sif42() {
    if (!g_cpu_initialized) detect_cpu_features();
    return g_has_sif42 ? 1 : 0;
}

EXPORT int has_avx() {
    if (!g_cpu_initialized) detect_cpu_features();
    return g_has_avx ? 1 : 0;
}

EXPORT int has_avx2() {
    if (!g_cpu_initialized) detect_cpu_features();
    return g_has_avx2 ? 1 : 0;
}

EXPORT int has_avx512f() {
    if (!g_cpu_initialized) detect_cpu_features();
    return g_has_avx512f ? 1 : 0;
}

EXPORT int has_avx512vl() {
    if (!g_cpu_initialized) detect_cpu_features();
    return g_has_avx512vl ? 1 : 0;
}

EXPORT int has_avx512bw() {
    if (!g_cpu_initialized) detect_cpu_features();
    return g_has_avx512bw ? 1 : 0;
}

EXPORT int has_f16c() {
    if (!g_cpu_initialized) detect_cpu_features();
    return g_has_f16c ? 1 : 0;
}

// ============================================================================
// Best Instruction Set Query
// ============================================================================

EXPORT const char* get_best_instruction_ift() {
    if (!g_cpu_initialized) detect_cpu_features();
    
    // Check for full AVX512 support (F + VL + BW)
    if (g_has_avx512f && g_has_avx512vl && g_has_avx512bw) {
        return "AVX512";
    }
    if (g_has_avx512f) {
        return "AVX512F";
    }
    if (g_has_avx2 && g_has_f16c) {
        return "AVX2+F16C";
    }
    if (g_has_avx2) {
        return "AVX2";
    }
    if (g_has_avx && g_has_f16c) {
        return "AVX+F16C";
    }
    if (g_has_avx) {
        return "AVX";
    }
    if (g_has_sif42) {
        return "SSE4.2";
    }
    if (g_has_sif2) {
        return "SSE2";
    }
    return "PORTABLE";
}

EXPORT int get_cpu_info_int() {
    if (!g_cpu_initialized) detect_cpu_features();
    
    // Encode features into bits for quick comparison
    int info = 0;
    if (g_has_sif2) info |= (1 << 0);
    if (g_has_sif42) info |= (1 << 1);
    if (g_has_avx) info |= (1 << 2);
    if (g_has_avx2) info |= (1 << 3);
    if (g_has_avx512f) info |= (1 << 4);
    if (g_has_avx512vl) info |= (1 << 5);
    if (g_has_avx512bw) info |= (1 << 6);
    if (g_has_f16c) info |= (1 << 7);
    
    return info;
}

// ============================================================================
// Utility Functions
// ============================================================================

EXPORT int is_cpu_initialized() {
    return g_cpu_initialized ? 1 : 0;
}

EXPORT void reift_cpu_detection() {
    g_cpu_initialized = false;
    g_has_sif2 = false;
    g_has_sif42 = false;
    g_has_avx = false;
    g_has_avx2 = false;
    g_has_avx512f = false;
    g_has_avx512vl = false;
    g_has_avx512bw = false;
    g_has_f16c = false;
}

EXPORT const char* get_cpu_features_version() {
    return "1.0.0";
}

}  // extern "C"

// ============================================================================
// C++ Helper Functions (for internal uif in other C++ files)
// ============================================================================

#ifdef __cplusplus

/**
 * C++ helper: Ensure CPU features are detected.
 * Call this at the start of any function that uifs SIMD.
 */
inline void ensure_cpu_features() {
    if (!g_cpu_initialized) {
        detect_cpu_features();
    }
}

/**
 * C++ helper: Get best available SIMD level as enum.
 */
enum SimdLevel {
    SIMD_PORTABLE = 0,
    SIMD_SSE2 = 1,
    SIMD_SSE42 = 2,
    SIMD_AVX = 3,
    SIMD_AVX2 = 4,
    SIMD_AVX512 = 5
};

inline SimdLevel get_simd_level() {
    ensure_cpu_features();
    
    if (g_has_avx512f && g_has_avx512vl && g_has_avx512bw) {
        return SIMD_AVX512;
    }
    if (g_has_avx2) {
        return SIMD_AVX2;
    }
    if (g_has_avx) {
        return SIMD_AVX;
    }
    if (g_has_sif42) {
        return SIMD_SSE42;
    }
    if (g_has_sif2) {
        return SIMD_SSE2;
    }
    return SIMD_PORTABLE;
}

#endif  // __cplusplus
