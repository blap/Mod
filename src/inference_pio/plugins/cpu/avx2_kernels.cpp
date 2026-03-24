/**
 * AVX2 Kernels Implementation - Vetoriza??o CPU para Qwen3-VL-2B
 * 
 * Otimiza??o #3: AVX2 Intrinsics
 * 
 * Implementa??o:
 * - Usa intr?nsicos AVX2 (_mm256_*)
 * - Processa 8 floats por vez (256-bit)
 * - Usa FMA (Fused Multiply-Add) quando dispon?vel
 * 
 * Detectar CPU:
 * - cpu_has_avx2(): Verifica bit AVX2 via CPUID
 * - cpu_has_fma(): Verifica bit FMA via CPUID
 * 
 * Notas de Implementa??o:
 * - Mem?ria deve ser alinhada a 32 bytes
 * - Usar _mm256_loadu_ps para unaligned, _mm256_load_ps para aligned
 * - FMA reduz arredondamento e melhora performance
 */

#include "avx2_kernels.h"
#include <stdio.h>
#include <math.h>

// AVX2 headers
#ifdef _WIN32
#include <intrin.h>
#else
#include <immintrin.h>
#endif

// CPUID detection - Windows uses intrin.h, Linux uses cpuid.h
#ifndef _WIN32
#include <cpuid.h>
#endif

// Alignment macro for cross-platform compatibility
#ifdef _WIN32
#define ALIGN32 __declspec(align(32))
#else
#define ALIGN32 __attribute__((aligned(32)))
#endif

/**
 * Detectar AVX2 em runtime via CPUID
 * 
 * CPUID Fn00000001h, EBX bit 5 = AVX2
 */
int cpu_has_avx2(void) {
#ifdef __AVX2__
    // Se compilado com AVX2, verificar em runtime
    #if defined(_WIN32)
        int cpu_info[4];
        __cpuid(cpu_info, 1);
        // EBX bit 5 = AVX2
        return (cpu_info[3] & (1 << 5)) != 0;
    #elif defined(__GNUC__)
        unsigned int eax, ebx, ecx, edx;
        if (__get_cpuid(1, &eax, &ebx, &ecx, &edx)) {
            // EBX bit 5 = AVX2
            return (ebx & (1 << 5)) != 0;
        }
    #endif
    return 0;
#else
    return 0;
#endif
}

/**
 * Detectar FMA em runtime via CPUID
 * 
 * CPUID Fn00000001h, ECX bit 12 = FMA
 */
int cpu_has_fma(void) {
#ifdef __FMA__
    #if defined(_WIN32)
        int cpu_info[4];
        __cpuid(cpu_info, 1);
        // ECX bit 12 = FMA
        return (cpu_info[2] & (1 << 12)) != 0;
    #elif defined(__GNUC__)
        unsigned int eax, ebx, ecx, edx;
        if (__get_cpuid(1, &eax, &ebx, &ecx, &edx)) {
            // ECX bit 12 = FMA
            return (ecx & (1 << 12)) != 0;
        }
    #endif
    return 0;
#else
    return 0;
#endif
}

/**
 * #3 AVX2: Matmul vetorizado
 * 
 * Opera??o: C = A @ B
 * 
 * Implementa??o:
 * - Para cada row i de A:
 *   - Para cada column j de B (passo 8):
 *     - Carregar 8 elementos de B
 *     - Multiplicar com elemento de A
 *     - Acumular em registrador AVX2
 *     - Armazenar 8 resultados em C
 */
void avx2_matmul(
    const float* a,
    const float* b,
    float* c,
    size_t M,
    size_t K,
    size_t N
) {
    if (!a || !b || !c) {
        fprintf(stderr, "[avx2_matmul] ERROR: NULL pointer\n");
        return;
    }

    // AVX2: 8 floats por opera??o (256-bit / 32-bit)
    const size_t AVX2_WIDTH = 8;

    for (size_t i = 0; i < M; i++) {
        for (size_t j = 0; j < N; j += AVX2_WIDTH) {
            // Inicializar acumulador com zeros
            __m256 sum = _mm256_setzero_ps();
            
            for (size_t k = 0; k < K; k++) {
                // Carregar valor de A (broadcast para todos os 8 lanes)
                __m256 a_val = _mm256_set1_ps(a[i * K + k]);
                
                // Carregar 8 valores de B (unaligned load)
                __m256 b_val = _mm256_loadu_ps(&b[k * N + j]);
                
                // Fused Multiply-Add: sum = a_val * b_val + sum
                #ifdef __FMA__
                sum = _mm256_fmadd_ps(a_val, b_val, sum);
                #else
                // Fallback sem FMA: multiply + add separados
                __m256 prod = _mm256_mul_ps(a_val, b_val);
                sum = _mm256_add_ps(prod, sum);
                #endif
            }
            
            // Armazenar 8 resultados em C (unaligned store)
            _mm256_storeu_ps(&c[i * N + j], sum);
        }
        
        // Handle remaining columns (N n?o m?ltiplo de 8)
        for (size_t j = (N / AVX2_WIDTH) * AVX2_WIDTH; j < N; j++) {
            float sum = 0.0f;
            for (size_t k = 0; k < K; k++) {
                sum += a[i * K + k] * b[k * N + j];
            }
            c[i * N + j] = sum;
        }
    }
}

/**
 * #3 AVX2: RMSNorm vetorizado
 * 
 * Opera??o: output = (input / RMS) * weight
 * 
 * Implementa??o:
 * - Processa 8 elementos por vez
 * - Usa AVX2 para square, add, sqrt, divide, multiply
 */
void avx2_rmsnorm(
    const float* input,
    const float* weight,
    float* output,
    size_t batch,
    size_t seq_len,
    size_t hidden_size,
    float epsilon
) {
    if (!input || !weight || !output) {
        fprintf(stderr, "[avx2_rmsnorm] ERROR: NULL pointer\n");
        return;
    }

    size_t total = batch * seq_len * hidden_size;
    const size_t AVX2_WIDTH = 8;

    // Broadcast epsilon para todos os 8 lanes
    __m256 eps_vec = _mm256_set1_ps(epsilon);

    for (size_t i = 0; i < total; i += AVX2_WIDTH) {
        // Carregar 8 elementos de input (unaligned)
        __m256 input_vec = _mm256_loadu_ps(&input[i]);
        
        // Calcular quadrado: input^2
        __m256 sq = _mm256_mul_ps(input_vec, input_vec);
        
        // Adicionar epsilon: input^2 + epsilon
        __m256 sq_eps = _mm256_add_ps(sq, eps_vec);
        
        // Calcular RMS: sqrt(input^2 + epsilon)
        __m256 rms_vec = _mm256_sqrt_ps(sq_eps);
        
        // Normalizar: input / RMS
        __m256 normed = _mm256_div_ps(input_vec, rms_vec);

        // Carregar 8 elementos de weight (com wraparound)
        // Nota: weight tem tamanho hidden_size, precisamos de wraparound
        ALIGN32 float weight_buf[8];
        for (int w = 0; w < 8; w++) {
            weight_buf[w] = weight[(i + w) % hidden_size];
        }
        __m256 weight_vec = _mm256_load_ps(weight_buf);
        
        // Aplicar weight: normed * weight
        __m256 result = _mm256_mul_ps(normed, weight_vec);
        
        // Armazenar 8 resultados em output
        _mm256_storeu_ps(&output[i], result);
    }

    // Handle remaining elements (total n?o m?ltiplo de 8)
    for (size_t i = (total / AVX2_WIDTH) * AVX2_WIDTH; i < total; i++) {
        float x = input[i];
        float rms = sqrtf(x * x + epsilon);
        output[i] = x / rms * weight[i % hidden_size];
    }
}

/**
 * #3 AVX2: SiLU vetorizado
 * 
 * Opera??o: output = silu(input) = input / (1 + exp(-input))
 * 
 * Nota: AVX2 n?o tem instru??o exp, ent?o usamos fallback escalar
 * para o c?lculo de exp. Mas ainda vetorizamos as outras opera??es.
 */
void avx2_silu(
    const float* input,
    float* output,
    size_t size
) {
    if (!input || !output) {
        fprintf(stderr, "[avx2_silu] ERROR: NULL pointer\n");
        return;
    }

    const size_t AVX2_WIDTH = 8;

    // Broadcast constants
    __m256 neg_one = _mm256_set1_ps(-1.0f);
    __m256 one = _mm256_set1_ps(1.0f);
    __m256 threshold_neg = _mm256_set1_ps(-20.0f);
    __m256 threshold_pos = _mm256_set1_ps(20.0f);
    __m256 zero = _mm256_setzero_ps();

    for (size_t i = 0; i < size; i += AVX2_WIDTH) {
        // Carregar 8 elementos de input
        __m256 input_vec = _mm256_loadu_ps(&input[i]);
        
        // Calcular -input
        __m256 neg_input = _mm256_mul_ps(input_vec, neg_one);

        // Calcular exp(-input) - fallback escalar (AVX2 n?o tem exp)
        ALIGN32 float exp_vals[8];
        ALIGN32 float input_vals[8];
        _mm256_storeu_ps(input_vals, input_vec);
        
        for (int w = 0; w < 8; w++) {
            if (input_vals[w] < -20.0f) {
                exp_vals[w] = 0.0f;  // exp(-x) muito grande, silu ~= 0
            } else if (input_vals[w] > 20.0f) {
                exp_vals[w] = 0.0f;  // exp(-x) ~= 0, silu ~= x
            } else {
                exp_vals[w] = expf(-input_vals[w]);
            }
        }
        __m256 exp_vec = _mm256_load_ps(exp_vals);
        
        // Calcular denominador: 1 + exp(-input)
        __m256 denom = _mm256_add_ps(one, exp_vec);
        
        // Calcular SiLU: input / (1 + exp(-input))
        __m256 silu_vec = _mm256_div_ps(input_vec, denom);
        
        // Aplicar threshold para casos extremos
        // Se input < -20, silu = 0
        // Se input > 20, silu = input
        __m256 mask_neg = _mm256_cmp_ps(input_vec, threshold_neg, _CMP_LT_OQ);
        __m256 mask_pos = _mm256_cmp_ps(input_vec, threshold_pos, _CMP_GT_OQ);
        
        // Selecionar resultado baseado em masks
        __m256 result_neg = _mm256_and_ps(mask_neg, zero);
        __m256 result_pos = _mm256_and_ps(mask_pos, input_vec);
        __m256 result_normal = _mm256_andnot_ps(
            _mm256_or_ps(mask_neg, mask_pos), silu_vec
        );
        
        __m256 result = _mm256_or_ps(
            _mm256_or_ps(result_neg, result_pos), result_normal
        );
        
        // Armazenar 8 resultados
        _mm256_storeu_ps(&output[i], result);
    }

    // Handle remaining elements
    for (size_t i = (size / AVX2_WIDTH) * AVX2_WIDTH; i < size; i++) {
        float x = input[i];
        if (x < -20.0f) {
            output[i] = 0.0f;
        } else if (x > 20.0f) {
            output[i] = x;
        } else {
            output[i] = x / (1.0f + expf(-x));
        }
    }
}
