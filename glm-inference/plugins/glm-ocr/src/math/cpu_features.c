#include "cpu_features.h"
#include <stdio.h>

#ifdef _WIN32
#include <intrin.h>
#endif

/* Static feature detection result (cached after first call) */
static int g_cpu_features_detected = 0;
static int g_has_avx2 = 0;
static int g_has_avx512f = 0;
static int g_has_fma = 0;
static int g_has_avx512_bf16 = 0;

static void detect_cpu_features(void) {
    if (g_cpu_features_detected) return;

#ifdef _WIN32
    int cpu_info[4];

    /* Check if CPUID supports leaf 7 (extended features) */
    __cpuid(cpu_info, 0);
    if (cpu_info[0] >= 7) {
        /* Leaf 7, subleaf 0: Extended Features */
        __cpuidex(cpu_info, 7, 0);

        /* EBX bit 5 = AVX2 */
        g_has_avx2 = (cpu_info[1] & (1 << 5)) != 0;

        /* EBX bit 16 = AVX-512F */
        g_has_avx512f = (cpu_info[1] & (1 << 16)) != 0;

        /* EBX bit 12 = AVX-512F (alternative check) */
        /* Already covered by bit 16 */

        /* ECX bit 12 = AVX-512_BF16 (Cooper Lake+) */
        g_has_avx512_bf16 = (cpu_info[2] & (1 << 5)) != 0;
    }

    /* Leaf 1: Feature Information */
    __cpuid(cpu_info, 1);

    /* ECX bit 12 = FMA */
    g_has_fma = (cpu_info[2] & (1 << 12)) != 0;

#else
    /* Linux: use /proc/cpuinfo or __get_cpuid (GCC intrinsic) */
    /* For now, assume no SIMD on non-Windows (can be extended) */
#endif

    g_cpu_features_detected = 1;
}

int cpu_has_avx2(void) {
    detect_cpu_features();
    return g_has_avx2;
}

int cpu_has_avx512f(void) {
    detect_cpu_features();
    return g_has_avx512f;
}

int cpu_has_fma(void) {
    detect_cpu_features();
    return g_has_fma;
}

int cpu_has_avx512_bf16(void) {
    detect_cpu_features();
    return g_has_avx512_bf16;
}

const char* cpu_features_string(void) {
    detect_cpu_features();

    static char buf[256];
    int pos = 0;

    if (g_has_avx2) pos += snprintf(buf + pos, sizeof(buf) - pos, "AVX2 ");
    if (g_has_avx512f) pos += snprintf(buf + pos, sizeof(buf) - pos, "AVX-512F ");
    if (g_has_avx512_bf16) pos += snprintf(buf + pos, sizeof(buf) - pos, "AVX-512_BF16 ");
    if (g_has_fma) pos += snprintf(buf + pos, sizeof(buf) - pos, "FMA ");

    if (pos == 0) {
        snprintf(buf, sizeof(buf), "None (x86 baseline)");
    } else {
        buf[pos - 1] = '\0'; /* Trim trailing space */
    }

    return buf;
}
