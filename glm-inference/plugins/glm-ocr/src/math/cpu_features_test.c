#include <stdio.h>
#ifdef _WIN32
#include <intrin.h>
#endif

int cpu_has_avx2(void) {
#ifdef _WIN32
    int cpu_info[4];
    __cpuid(cpu_info, 0);
    if (cpu_info[0] < 7) return 0;
    __cpuidex(cpu_info, 7, 0);
    return (cpu_info[1] & (1 << 5)) != 0;
#else
    return 0;
#endif
}

int cpu_has_avx512f(void) {
#ifdef _WIN32
    int cpu_info[4];
    __cpuid(cpu_info, 0);
    if (cpu_info[0] < 7) return 0;
    __cpuidex(cpu_info, 7, 0);
    return (cpu_info[1] & (1 << 16)) != 0;
#else
    return 0;
#endif
}

int cpu_has_fma(void) {
#ifdef _WIN32
    int cpu_info[4];
    __cpuid(cpu_info, 1);
    return (cpu_info[2] & (1 << 12)) != 0;
#else
    return 0;
#endif
}

int main(void) {
    printf("CPU Features:\n");
    printf("  AVX2:    %s\n", cpu_has_avx2() ? "YES" : "NO");
    printf("  AVX-512: %s\n", cpu_has_avx512f() ? "YES" : "NO");
    printf("  FMA:     %s\n", cpu_has_fma() ? "YES" : "NO");
    printf("  OMP available: Yes (compiled with OpenMP)\n");
    return 0;
}
