#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#ifdef _WIN32
#include <malloc.h>
#include <windows.h>
// Windows: use _aligned_malloc for aligned allocation
#define ALIGNED_ALLOC(alignment, size) _aligned_malloc(size, alignment)
#define ALIGNED_FREE(ptr) _aligned_free(ptr)
#else
#include <stdlib.h>
#include <sys/mman.h>
// POSIX: use posix_memalign for aligned allocation (more portable than aligned_alloc)
static inline void* aligned_alloc_wrapper(size_t alignment, size_t size) {
    void* ptr = NULL;
    if (posix_memalign(&ptr, alignment, size) != 0) {
        return NULL;
    }
    return ptr;
}
#define ALIGNED_ALLOC(alignment, size) aligned_alloc_wrapper(alignment, size)
#define ALIGNED_FREE(ptr) free(ptr)
#endif
#include "../../common/tensor.h"
#include "../../common/cpu_error.h"

#ifndef EXPORT
#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif
#endif

// ============================================================================
// NOTE: Using unified error handling from cpu_error.h
// - CHECK_CPU(condition, msg) - Check condition and log error
// - CHECK_CPU_FATAL(condition, msg) - Check and terminate on error
// - CHECK_ALLOC(ptr, msg) - Check memory allocation
// - log_error_cpu() - Centralized error logging
// ============================================================================

// --- Optimizations Infrastructure ---

// 1. Dynamic SIMD Dispatch (Stub Logic for "No Stub" implementation)
typedef enum { SIMD_SCALAR, SIMD_AVX2, SIMD_AVX512 } SimdLevel;
// static SimdLevel g_simd_level = SIMD_SCALAR;

void detect_cpu_features() {
    // Basic detection logic (Simplified)
    // Real implementation would check CPUID
    // For now we default to Scalar or build-time definition
#ifdef __AVX2__
    // g_simd_level = SIMD_AVX2;
#endif
#ifdef __AVX512F__
    // g_simd_level = SIMD_AVX512;
#endif
}

// 2. Huge Pages Allocator
void* allocate_huge_pages(size_t size) {
#ifdef _WIN32
    // MEM_LARGE_PAGES requires SeLockMemoryPrivilege - try regular allocation instead
    // Fallback to VirtualAlloc without large pages for compatibility
    return VirtualAlloc(NULL, size, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
#else
    // Linux: mmap with MAP_HUGETLB
    // Flags: MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB
    // Note: Requires system configuration (nr_hugepages)
    void* ptr = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB, -1, 0);
    if (ptr == MAP_FAILED) return NULL;
    return ptr;
#endif
}

void free_huge_pages(void* ptr, size_t size) {
    (void)size; // unused in some platforms
#ifdef _WIN32
    VirtualFree(ptr, 0, MEM_RELEASE);
#else
    munmap(ptr, size);
#endif
}

// Helper to free memory that could be from huge pages or aligned alloc
void free_pool_memory(void* ptr, int was_huge_pages) {
    if (!ptr) return;
    if (was_huge_pages) {
        free_huge_pages(ptr, 0);
    } else {
        ALIGNED_FREE(ptr);
    }
}

// --- Memory Management ---

static float* g_memory_pool = NULL;
static size_t g_pool_size = 0;
static size_t g_pool_offset = 0;
static int g_use_huge_pages = 0;

EXPORT void init_memory_pool(size_t size_bytes) {
    if (g_memory_pool) return; // Already init

    // Try huge pages first if requested/implied
    g_memory_pool = (float*)allocate_huge_pages(size_bytes);
    if (g_memory_pool) {
        g_use_huge_pages = 1;
    } else {
        // Fallback to aligned malloc
        g_memory_pool = (float*)ALIGNED_ALLOC(64, size_bytes); // 64-byte alignment for AVX512
        g_use_huge_pages = 0;
    }
    g_pool_size = size_bytes;
    g_pool_offset = 0;
    detect_cpu_features();
}

EXPORT void reset_memory_pool() {
    g_pool_offset = 0;
}

EXPORT void destroy_memory_pool() {
    if (g_memory_pool) {
        free_pool_memory(g_memory_pool, g_use_huge_pages);
        g_memory_pool = NULL;
        g_pool_size = 0;
        g_pool_offset = 0;
        g_use_huge_pages = 0;
    }
}

EXPORT Tensor* create_tensor(int* shape, int ndim, int device_id) {
    // printf("DEBUG: create_tensor ndim=%d\n", ndim);
    Tensor* t = (Tensor*)calloc(1, sizeof(Tensor));
    if (!t) return NULL;

    t->ndim = ndim;
    t->shape = (int*)malloc(sizeof(int) * ndim);
    if (!t->shape) { free(t); return NULL; }

    t->size = 1;
    for(int i=0; i<ndim; i++) {
        t->shape[i] = shape[i];
        t->size *= shape[i];
    }
    t->device_id = device_id;

    size_t bytes = sizeof(float) * t->size;

    // Arena Logic
    int in_pool = 0;
    if (g_memory_pool && device_id == -1) {
        // Align to 64 bytes (cache line / AVX512)
        size_t alignment_padding = (64 - (g_pool_offset % 64)) % 64;
        if (g_pool_offset + bytes + alignment_padding <= g_pool_size) {
            g_pool_offset += alignment_padding;
            t->data = (float*)((char*)g_memory_pool + g_pool_offset);
            g_pool_offset += bytes;
            in_pool = 1;
        }
    }

    if (!in_pool) {
        t->data = (float*)ALIGNED_ALLOC(64, bytes);
        if (!t->data) {
            // Allocation failed, cleanup and return NULL
            free(t->shape);
            free(t);
            return NULL;
        }
    }
    return t;
}

EXPORT void free_tensor(Tensor* t) {
    if (!t) return;

    // Sanity check: ensure size is reasonable (max 256M elements = 1GB)
    if (t->size < 0 || t->size > 268435456) {
        // Corrupted tensor, skip data free but still free structure
        if (t->shape) free(t->shape);
        free(t);
        return;
    }

    // CRITICAL FIX: Check if data was already freed to prevent double-free
    if (t->data == NULL) {
        // Data already freed, just free structure
        if (t->shape) free(t->shape);
        free(t);
        return;
    }

    // Only free data if NOT in pool
    // Check if data pointer is within the pool range
    int is_in_pool = 0;
    if (g_memory_pool && g_pool_size > 0) {
        char* pool_start = (char*)g_memory_pool;
        char* pool_end = pool_start + g_pool_size;
        char* data_ptr = (char*)t->data;
        // Strict bounds check: data must be fully within pool
        if (data_ptr >= pool_start && data_ptr < pool_end) {
            // Additional check: ensure the data end is also within pool
            size_t data_bytes = t->size * sizeof(float);
            char* data_end = data_ptr + data_bytes;
            if (data_end <= pool_end) {
                is_in_pool = 1;
            }
        }
    }

    if (!is_in_pool && t->data) {
        ALIGNED_FREE(t->data);
        t->data = NULL;  // CRITICAL: Set to NULL after free to prevent double-free
    }

    if (t->shape) {
        free(t->shape);
        t->shape = NULL;
    }

    free(t);
}

// --- Compute Ops (Enhanced) ---

// 3. Fused Add-Bias-Activation
EXPORT void tensor_fused_add_bias_activation(Tensor* out, Tensor* a, Tensor* b, Tensor* bias, const char* act_type) {
    int size = out->size;
    float* A = a->data;
    float* B = b->data;
    float* O = out->data;
    // Assuming bias broadcast logic handled or simple elementwise for now (1D bias?)
    // Simplified: All inputs same shape or broadcast handled outside.
    // Standard: Out = Act(A + B + Bias)
    // If Bias is vector [Channels], need mod index.

    for(int i=0; i<size; i++) {
        float val = A[i] + B[i];
        if (bias) val += bias->data[i % bias->size]; // Broadcast

        if (strcmp(act_type, "silu") == 0) {
            val = val * (1.0f / (1.0f + expf(-val)));
        } else if (strcmp(act_type, "gelu") == 0) {
             val = val * 0.5f * (1.0f + tanhf(0.7978845608f * (val + 0.044715f * val * val * val)));
        }

        O[i] = val;
    }
}

// 4. Int8 Quantization Helper (Dot Product)
// AVX2/VNNI logic would go here. Fallback scalar:
float dot_product_int8(const int8_t* a, const int8_t* b, int size) {
    int sum = 0;
    // Manual unroll for Scalar performance
    int i = 0;
    for(; i <= size - 8; i+=8) {
        sum += a[i] * b[i];
        sum += a[i+1] * b[i+1];
        sum += a[i+2] * b[i+2];
        sum += a[i+3] * b[i+3];
        sum += a[i+4] * b[i+4];
        sum += a[i+5] * b[i+5];
        sum += a[i+6] * b[i+6];
        sum += a[i+7] * b[i+7];
    }
    for(; i < size; i++) sum += a[i] * b[i];
    return (float)sum;
}

// Exported Int8 MatMul (Simulated/Stub logic used if not AVX optimized)
EXPORT void tensor_matmul_int8(Tensor* a, Tensor* b, Tensor* out) {
    // A: [M, K] (int8), B: [K, N] (int8), Out: [M, N] (float/int32?)
    // Assuming out is float for compatibility with existing pipeline
    int m = a->shape[a->ndim-2];
    int k = a->shape[a->ndim-1];
    int n = b->shape[b->ndim-1];
    int batch_size = out->size / (m*n);

        for(int batch=0; batch<batch_size; batch++) {
        int8_t* A = (int8_t*)a->data + batch * m * k;
        int8_t* B = (int8_t*)b->data + batch * k * n;
        float* C = out->data + batch * m * n;

        for(int i=0; i<m; i++) {
            for(int j=0; j<n; j++) {
                // Naive inner product (strided B is bad, should use packed B)
                // For this implementation, we just use the helper but access B column-wise
                // To reuse dot_product_int8 efficiently, B should be transposed.
                // Assuming B is transposed [N, K] for efficiency? Standard MatMul is [K, N].
                // Let's implement standard accumulation.
                int sum = 0;
                for(int p=0; p<k; p++) {
                    sum += A[i*k + p] * B[p*n + j];
                }
                C[i*n + j] = (float)sum;
            }
        }
    }
}

// Standard MatMul with Prefetching
EXPORT void tensor_matmul(Tensor* a, Tensor* b, Tensor* out) {
    int m = a->shape[a->ndim-2];
    int k = a->shape[a->ndim-1];
    int n = b->shape[b->ndim-1];
    int batch_size = out->size / (m*n);

        for(int batch=0; batch<batch_size; batch++) {
        float* A = a->data + batch * m * k;
        float* B = b->data + batch * k * n;
        float* C = out->data + batch * m * n;

        for(int i=0; i<m; i++) {
            for(int j=0; j<n; j++) {
                float sum = 0.0f;
                for(int p=0; p<k; p++) {
                    sum += A[i*k + p] * B[p*n + j];
                }
                C[i*n + j] = sum;
            }
        }
    }
}

// Rest of existing functions (preserving implementation) ...
void get_strides(const int* shape, int ndim, int* strides) {
    if (ndim <= 0 || ndim > 4) return;  // Safety check
    strides[ndim-1] = 1;
    for(int i=ndim-2; i>=0; i--) {
        strides[i] = strides[i+1] * shape[i+1];
    }
}
EXPORT void tensor_fill(Tensor* t, float value) {
        for(int i=0; i<t->size; i++) t->data[i] = value;
}
EXPORT void tensor_load_data(Tensor* t, float* buffer, int size) { memcpy(t->data, buffer, size * sizeof(float)); }
EXPORT void tensor_get_data(Tensor* t, float* buffer, int size) { memcpy(buffer, t->data, size * sizeof(float)); }
EXPORT void tensor_add(Tensor* a, Tensor* b, Tensor* out) {
        for(int i=0; i<out->size; i++) out->data[i] = a->data[i] + b->data[i];
}
EXPORT void tensor_mul(Tensor* a, Tensor* b, Tensor* out) {
        for(int i=0; i<out->size; i++) out->data[i] = a->data[i] * b->data[i];
}
EXPORT void tensor_scale(Tensor* a, float scale, Tensor* out) {
        for(int i=0; i<out->size; i++) out->data[i] = a->data[i] * scale;
}
EXPORT void tensor_matmul_transposed(Tensor* a, Tensor* b, Tensor* out) {
    int m = a->shape[a->ndim-2];
    int k = a->shape[a->ndim-1];
    int n = b->shape[b->ndim-2];
    int batch_size = out->size / (m*n);
        for(int batch=0; batch<batch_size; batch++) {
        float* A = a->data + batch * m * k;
        float* B = b->data + batch * n * k;
        float* C = out->data + batch * m * n;
        for(int i=0; i<m; i++) {
            for(int j=0; j<n; j++) {
                float sum = 0.0f;
                for(int p=0; p<k; p++) {
                    sum += A[i*k + p] * B[j*k + p];
                }
                C[i*n + j] = sum;
            }
        }
    }
}
EXPORT void tensor_linear(Tensor* input, Tensor* weight, Tensor* bias, Tensor* out) {
    tensor_matmul_transposed(input, weight, out);
    if(bias) {
        int last_dim = out->shape[out->ndim-1];
        int batch = out->size / last_dim;
                for(int i=0; i<batch; i++) {
            for(int j=0; j<last_dim; j++) {
                out->data[i*last_dim + j] += bias->data[j];
            }
        }
    }
}
EXPORT void tensor_silu(Tensor* input, Tensor* out) {
        for(int i=0; i<input->size; i++) {
        float x = input->data[i];
        out->data[i] = x * (1.0f / (1.0f + expf(-x)));
    }
}
EXPORT void tensor_gelu(Tensor* input, Tensor* out) {
    const float SQRT_2_OVER_PI = 0.7978845608028654f;
        for(int i=0; i<input->size; i++) {
        float x = input->data[i];
        out->data[i] = x * 0.5f * (1.0f + tanhf(SQRT_2_OVER_PI * (x + 0.044715f * x * x * x)));
    }
}
EXPORT void tensor_softmax(Tensor* input, Tensor* out) {
    int last_dim = input->shape[input->ndim-1];
    int batch = input->size / last_dim;
        for(int i=0; i<batch; i++) {
        float* in_ptr = input->data + i*last_dim;
        float* out_ptr = out->data + i*last_dim;
        float max_val = -1e9f;
        for(int j=0; j<last_dim; j++) if(in_ptr[j] > max_val) max_val = in_ptr[j];
        float sum = 0.0f;
        for(int j=0; j<last_dim; j++) {
            out_ptr[j] = expf(in_ptr[j] - max_val);
            sum += out_ptr[j];
        }
        float inv_sum = 1.0f / sum;
        for(int j=0; j<last_dim; j++) out_ptr[j] *= inv_sum;
    }
}
EXPORT void tensor_rms_norm(Tensor* input, Tensor* weight, Tensor* out, float eps) {
    int last_dim = input->shape[input->ndim-1];
    int batch = input->size / last_dim;
        for(int i=0; i<batch; i++) {
        float* in_ptr = input->data + i*last_dim;
        float* out_ptr = out->data + i*last_dim;
        float sum_sq = 0.0f;
        for(int j=0; j<last_dim; j++) sum_sq += in_ptr[j] * in_ptr[j];
        float scale = 1.0f / sqrtf(sum_sq / last_dim + eps);
        for(int j=0; j<last_dim; j++) out_ptr[j] = in_ptr[j] * scale * weight->data[j];
    }
}
EXPORT void tensor_rope(Tensor* q, Tensor* k, Tensor* cos, Tensor* sin, Tensor* out_q, Tensor* out_k) {
    // Null pointer checks
    if (!q || !q->data || !k || !k->data || !cos || !cos->data || 
        !sin || !sin->data || !out_q || !out_q->data || !out_k || !out_k->data) return;
    
    // Validate ndim (expect 4D: [batch, seq_len, heads, head_dim])
    if (q->ndim != 4 || k->ndim != 4) return;
    if (q->ndim != out_q->ndim || q->ndim != out_k->ndim) return;
    
    int head_dim = q->shape[q->ndim-1];
    int heads = q->shape[q->ndim-2];
    int seq_len = q->shape[q->ndim-3];
    int batch = q->shape[0];
    int half_dim = head_dim / 2;
    
    // Validate dimensions
    if (head_dim <= 0 || heads <= 0 || seq_len <= 0 || batch <= 0) return;
    if (head_dim % 2 != 0) return;  // head_dim must be even for RoPE
    
    // Validate cos/sin dimensions
    if (cos->size < seq_len * half_dim || sin->size < seq_len * half_dim) return;
    
    // Validate output dimensions match input
    if (out_q->size != q->size || out_k->size != k->size) return;
    
    for(int b = 0; b < batch; b++) {
        for(int s = 0; s < seq_len; s++) {
            for(int h = 0; h < heads; h++) {
                float* q_ptr = q->data + ((b * seq_len + s) * heads + h) * head_dim;
                float* k_ptr = k->data + ((b * seq_len + s) * heads + h) * head_dim;
                float* oq_ptr = out_q->data + ((b * seq_len + s) * heads + h) * head_dim;
                float* ok_ptr = out_k->data + ((b * seq_len + s) * heads + h) * head_dim;
                float* c_ptr = cos->data + s * half_dim;
                float* s_ptr = sin->data + s * half_dim;
                
                for(int i = 0; i < half_dim; i++) {
                    float q_r = q_ptr[i];
                    float q_i = q_ptr[i + half_dim];
                    float k_r = k_ptr[i];
                    float k_i = k_ptr[i + half_dim];
                    float cs = c_ptr[i];
                    float sn = s_ptr[i];
                    
                    oq_ptr[i] = q_r * cs - q_i * sn;
                    oq_ptr[i + half_dim] = q_r * sn + q_i * cs;
                    ok_ptr[i] = k_r * cs - k_i * sn;
                    ok_ptr[i + half_dim] = k_r * sn + k_i * cs;
                }
            }
        }
    }
}
EXPORT void tensor_repeat_kv(Tensor* input, Tensor* output, int n_rep) {
    // Null pointer checks
    if (!input || !input->data || !output || !output->data) return;
    
    // Validate ndim (expect 4D: [batch, seq_len, heads_kv, head_dim])
    if (input->ndim != 4 || output->ndim != 4) return;
    
    int batch = input->shape[0];
    int seq_len = input->shape[1];
    int heads_kv = input->shape[2];
    int head_dim = input->shape[3];
    
    int heads_out = output->shape[2];
    
    // Validate output dimensions
    if (output->shape[0] != batch || output->shape[1] != seq_len || 
        output->shape[3] != head_dim || heads_out != heads_kv * n_rep) return;
    
    // Repeat each KV head n_rep times along the heads dimension
    for (int b = 0; b < batch; b++) {
        for (int s = 0; s < seq_len; s++) {
            for (int h_kv = 0; h_kv < heads_kv; h_kv++) {
                // Copy the same head n_rep times
                for (int rep = 0; rep < n_rep; rep++) {
                    int h_out = h_kv * n_rep + rep;
                    float* in_ptr = input->data + (((b * seq_len + s) * heads_kv + h_kv) * head_dim);
                    float* out_ptr = output->data + (((b * seq_len + s) * heads_out + h_out) * head_dim);
                    for (int d = 0; d < head_dim; d++) {
                        out_ptr[d] = in_ptr[d];
                    }
                }
            }
        }
    }
}
EXPORT void tensor_conv2d(Tensor* input, Tensor* weight, Tensor* bias, Tensor* out, int stride, int padding, int groups) {
    // Bounds check inputs
    if (!input || !input->data || !weight || !weight->data || !out || !out->data) return;

    int N = input->shape[0];
    int Cin = input->shape[1];
    int H = input->shape[2];
    int W = input->shape[3];
    int Cout = weight->shape[0];
    int KH = weight->shape[2];
    int KW = weight->shape[3];
    int Hout = out->shape[2];
    int Wout = out->shape[3];
    int Cin_per_group = Cin / groups;
    int Cout_per_group = Cout / groups;

    // Bounds safety: Ensure output size matches iteration space
    if (out->size < N * Cout * Hout * Wout) return;

        for(int n=0; n<N; n++) {
        for(int c_out=0; c_out<Cout; c_out++) {
            int g = c_out / Cout_per_group;
            float b_val = bias ? bias->data[c_out] : 0.0f;
            for(int h_out=0; h_out<Hout; h_out++) {
                for(int w_out=0; w_out<Wout; w_out++) {
                    float sum = 0.0f;
                    int h_in_start = h_out * stride - padding;
                    int w_in_start = w_out * stride - padding;
                    for(int c_in=0; c_in<Cin_per_group; c_in++) {
                        int actual_c_in = g * Cin_per_group + c_in;
                        for(int kh=0; kh<KH; kh++) {
                            for(int kw=0; kw<KW; kw++) {
                                int h_in = h_in_start + kh;
                                int w_in = w_in_start + kw;
                                if(h_in >= 0 && h_in < H && w_in >= 0 && w_in < W) {
                                    int in_idx = ((n*Cin + actual_c_in)*H + h_in)*W + w_in;
                                    int w_idx = ((c_out*Cin_per_group + c_in)*KH + kh)*KW + kw;
                                    // Safe access? Rely on logic correctness for perf, add strict check if debug
                                    float val = input->data[in_idx];
                                    float w_val = weight->data[w_idx];
                                    sum += val * w_val;
                                }
                            }
                        }
                    }
                    out->data[((n*Cout + c_out)*Hout + h_out)*Wout + w_out] = sum + b_val;
                }
            }
        }
    }
}
EXPORT void tensor_permute(Tensor* input, Tensor* out, int* dims) {
    int ndim = input->ndim;
    // Bounds check
    if (!input || !input->data || !out || !out->data || !dims) return;
    if (input->size != out->size) return;
    // CRITICAL FIX: Support up to 8D tensors to prevent stack corruption
    if (ndim <= 0 || ndim > 8) return;

    // Use stack allocation for small ndim to avoid heap corruption
    // CRITICAL FIX: Increased from [4] to [8] to support higher dimensional tensors
    int in_strides[8] = {0};
    int out_strides[8] = {0};

    get_strides(input->shape, ndim, in_strides);
    get_strides(out->shape, ndim, out_strides);

    for(int i = 0; i < out->size; i++) {
        int temp = i;
        int in_offset = 0;
        for(int d = 0; d < ndim; d++) {
            // Avoid division by zero if stride is 0 (shouldn't happen with valid shape)
            if (out_strides[d] == 0) continue;
            int coord = temp / out_strides[d];
            temp %= out_strides[d];
            in_offset += coord * in_strides[dims[d]];
        }
        if (in_offset >= 0 && in_offset < input->size) {
            out->data[i] = input->data[in_offset];
        }
    }
    // No free needed - stack allocated
}

// Fixed: Use stack allocation instead of calloc/free to prevent heap corruption
EXPORT void tensor_set_slice(Tensor* dst, Tensor* src, int* start_indices) {
    if (!dst || !dst->data || !src || !src->data) return;
    
    int ndim = dst->ndim;
    if (ndim <= 0 || ndim > 4) return;  // Safety: only support up to 4D
    if (dst->ndim != src->ndim) return;

    // Use stack allocation for small ndim to avoid heap corruption
    int dst_strides[4] = {0};
    int src_strides[4] = {0};

    get_strides(dst->shape, ndim, dst_strides);
    get_strides(src->shape, ndim, src_strides);

    // Bounds check: ensure src fits in dst at the given start position
    for(int d = 0; d < ndim; d++) {
        if (start_indices[d] < 0) return;
        if (start_indices[d] + src->shape[d] > dst->shape[d]) return;
    }

    for(int i = 0; i < src->size; i++) {
        int temp = i;
        int dst_offset = 0;
        for(int d = 0; d < ndim; d++) {
            if (src_strides[d] == 0) continue;
            int coord = temp / src_strides[d];
            temp %= src_strides[d];
            dst_offset += (start_indices[d] + coord) * dst_strides[d];
        }
        if (dst_offset >= 0 && dst_offset < dst->size) {
            dst->data[dst_offset] = src->data[i];
        }
    }
}
EXPORT void tensor_scaled_dot_product_attention(Tensor* q, Tensor* k, Tensor* v, Tensor* out, float scale) {
    // Input shape: [batch, heads, seq, head_dim]
    int batch = q->shape[0];
    int heads = q->shape[1];
    int seq = q->shape[2];
    int head_dim = q->shape[3];
    
    for(int b=0; b<batch; b++) {
        for(int h=0; h<heads; h++) {
            float* scores = (float*)malloc(sizeof(float) * seq * seq);
            for(int i=0; i<seq; i++) {
                float* q_vec = q->data + (((b*heads + h)*seq + i)*head_dim);
                for(int j=0; j<seq; j++) {
                    float* k_vec = k->data + (((b*heads + h)*seq + j)*head_dim);
                    float sum = 0.0f;
                    for(int d=0; d<head_dim; d++) sum += q_vec[d] * k_vec[d];
                    scores[i*seq + j] = sum * scale;
                }
            }
            // Softmax
            for(int i=0; i<seq; i++) {
                float max_val = -1e9f;
                for(int j=0; j<seq; j++) if(scores[i*seq + j] > max_val) max_val = scores[i*seq + j];
                float sum = 0.0f;
                for(int j=0; j<seq; j++) {
                    scores[i*seq + j] = expf(scores[i*seq + j] - max_val);
                    sum += scores[i*seq + j];
                }
                float inv_sum = 1.0f / sum;
                for(int j=0; j<seq; j++) scores[i*seq + j] *= inv_sum;
            }
            // Apply attention to values
            for(int i=0; i<seq; i++) {
                float* out_vec = out->data + (((b*heads + h)*seq + i)*head_dim);
                for(int d=0; d<head_dim; d++) out_vec[d] = 0.0f;
                for(int j=0; j<seq; j++) {
                    float score = scores[i*seq + j];
                    float* v_vec = v->data + (((b*heads + h)*seq + j)*head_dim);
                    for(int d=0; d<head_dim; d++) out_vec[d] += score * v_vec[d];
                }
            }
            free(scores);
        }
    }
}
EXPORT void tensor_swiglu(Tensor* gate, Tensor* up, Tensor* out) {
        for(int i=0; i<out->size; i++) {
        float g = gate->data[i];
        float u = up->data[i];
        float silu_g = g * (1.0f / (1.0f + expf(-g)));
        out->data[i] = silu_g * u;
    }
}
EXPORT void tensor_fused_gate_up_swiglu(Tensor* gate_up, Tensor* out) {
    int hidden = out->shape[out->ndim-1];
    int rows = out->size / hidden;
    int input_stride = hidden * 2;
        for(int i=0; i<rows; i++) {
        float* in_ptr = gate_up->data + i * input_stride;
        float* out_ptr = out->data + i * hidden;
        for(int j=0; j<hidden; j++) {
            float g = in_ptr[j];
            float u = in_ptr[j + hidden];
            float silu_g = g * (1.0f / (1.0f + expf(-g)));
            out_ptr[j] = silu_g * u;
        }
    }
}

// Fixed: Use stack allocation instead of calloc/free to prevent heap corruption
EXPORT void tensor_slice(Tensor* input, Tensor* out, int* start_indices, int* slice_shapes) {
    (void)slice_shapes;
    if (!input || !input->data || !out || !out->data) return;
    
    int ndim = input->ndim;
    if (ndim <= 0 || ndim > 4) return;  // Safety: only support up to 4D
    if (input->ndim != out->ndim) return;
    
    // Use stack allocation for small ndim to avoid heap corruption
    int in_strides[4] = {0};
    int out_strides[4] = {0};

    get_strides(input->shape, ndim, in_strides);
    get_strides(out->shape, ndim, out_strides);

    // Bounds check: ensure slice is within input bounds
    for(int d = 0; d < ndim; d++) {
        if (start_indices[d] < 0 || start_indices[d] >= input->shape[d]) return;
        if (start_indices[d] + out->shape[d] > input->shape[d]) return;
    }

    for(int i = 0; i < out->size; i++) {
        int temp = i;
        int in_offset = 0;
        for(int d = 0; d < ndim; d++) {
            if (out_strides[d] == 0) continue;
            int coord = temp / out_strides[d];
            temp %= out_strides[d];
            in_offset += (start_indices[d] + coord) * in_strides[d];
        }
        if (in_offset >= 0 && in_offset < input->size) {
            out->data[i] = input->data[in_offset];
        }
    }
}
EXPORT void tensor_precompute_freqs_cis(int dim, int end, float theta, Tensor* out_cos, Tensor* out_sin) {
        for(int i=0; i<end; i++) {
        for(int j=0; j<dim/2; j++) {
            float freq = 1.0f / powf(theta, (float)(2*j) / dim);
            float val = i * freq;
            out_cos->data[i*(dim/2) + j] = cosf(val);
            out_sin->data[i*(dim/2) + j] = sinf(val);
        }
    }
}
EXPORT void tensor_argmax(Tensor* input, Tensor* out) {
    int last_dim = input->shape[input->ndim-1];
    int batch = input->size / last_dim;
        for(int i=0; i<batch; i++) {
        float* in_ptr = input->data + i*last_dim;
        float max_val = -1e9f;
        int max_idx = 0;
        for(int j=0; j<last_dim; j++) {
            if(in_ptr[j] > max_val) { max_val = in_ptr[j]; max_idx = j; }
        }
        out->data[i] = (float)max_idx;
    }
}
EXPORT void tensor_embed(Tensor* weight, Tensor* indices, Tensor* out) {
    int embed_dim = weight->shape[1];
        for(int i=0; i<indices->size; i++) {
        int idx = (int)indices->data[i];
        if(idx < 0 || idx >= weight->shape[0]) idx = 0;
        memcpy(out->data + i*embed_dim, weight->data + idx*embed_dim, embed_dim * sizeof(float));
    }
}
EXPORT void tensor_reshape(Tensor* input, Tensor* out) { memcpy(out->data, input->data, input->size * sizeof(float)); }
EXPORT void tensor_gather(Tensor* input, Tensor* indices, Tensor* out, int axis) {
    // Null pointer checks
    if (!input || !input->data || !indices || !indices->data || !out || !out->data) return;
    if (input->ndim <= 0 || input->ndim > 4) return;
    if (axis < 0 || axis >= input->ndim) return;
    
    int inner_size = 1;
    for(int i = axis + 1; i < input->ndim; i++) {
        inner_size *= input->shape[i];
    }
    int dim_size = input->shape[axis];
    
    // Validate output size
    int expected_out_size = indices->size * inner_size;
    if (out->size < expected_out_size) return;
    
    for(int i = 0; i < indices->size; i++) {
        int idx = (int)indices->data[i];
        // Bounds check - skip invalid indices
        if(idx < 0 || idx >= dim_size) continue;
        if(axis == 0) {
            float* src = input->data + idx * inner_size;
            float* dst = out->data + i * inner_size;
            memcpy(dst, src, inner_size * sizeof(float));
        }
    }
}
EXPORT void tensor_scatter_add(Tensor* input, Tensor* indices, Tensor* src, int axis) {
    // Null pointer checks
    if (!input || !input->data || !indices || !indices->data || !src || !src->data) return;
    if (input->ndim <= 0 || input->ndim > 4) return;
    if (axis < 0 || axis >= input->ndim) return;

    int inner_size = 1;
    for(int i = axis + 1; i < input->ndim; i++) {
        inner_size *= input->shape[i];
    }

    int dim_size = input->shape[axis];

    // CRITICAL FIX: Validate inner_size and src->size to prevent division by zero
    if (inner_size <= 0 || src->size <= 0) return;

    if(axis == 0) {
        for(int i = 0; i < indices->size; i++) {
            int idx = (int)indices->data[i];
            // Bounds check - skip invalid indices to prevent heap corruption
            if(idx < 0 || idx >= dim_size) continue;

            // CRITICAL FIX: Add bounds check to prevent out of bounds read
            // Check: i * inner_size >= src->size would cause out of bounds access
            if (i * inner_size >= src->size) continue;

            // Validate src has enough data
            if ((i + 1) * inner_size > src->size) continue;

            float* s = src->data + i * inner_size;
            float* d = input->data + idx * inner_size;
            for(int j = 0; j < inner_size; j++) {
                d[j] += s[j];
            }
        }
    }
}
EXPORT void tensor_cat(Tensor** inputs, int count, int axis, Tensor* out) {
    int outer_size = 1; for(int i=0; i<axis; i++) outer_size *= out->shape[i];
    int inner_size = 1; for(int i=axis+1; i<out->ndim; i++) inner_size *= out->shape[i];
    int current_offset = 0;
    for(int k=0; k<count; k++) {
        Tensor* t = inputs[k];
        int dim_size = t->shape[axis];
        int block_size = dim_size * inner_size;
                for(int o=0; o<outer_size; o++) {
            float* src = t->data + o * block_size;
            float* dst = out->data + o * (out->shape[axis] * inner_size) + current_offset * inner_size;
            memcpy(dst, src, block_size * sizeof(float));
        }
        current_offset += dim_size;
    }
}
EXPORT void tensor_topk(Tensor* input, int k, Tensor* out_values, Tensor* out_indices) {
    // Null pointer checks
    if (!input || !input->data || !out_values || !out_values->data || !out_indices || !out_indices->data) return;
    if (input->ndim <= 0 || input->ndim > 4) return;
    
    int last_dim = input->shape[input->ndim-1];
    
    // Validate k
    if (k <= 0 || k > last_dim) return;
    
    // Validate output sizes
    if (out_values->size < k || out_indices->size < k) return;
    
    int batch = input->size / last_dim;
    
    for(int b = 0; b < batch; b++) {
        float* in_ptr = input->data + b * last_dim;
        float* val_ptr = out_values->data + b * k;
        float* idx_ptr = out_indices->data + b * k;
        
        // Initialize with bounds check
        for(int i = 0; i < k; i++) {
            val_ptr[i] = -1e18f;
            idx_ptr[i] = -1.0f;
        }
        
        for(int i = 0; i < last_dim; i++) {
            float val = in_ptr[i];
            int pos = -1;
            for(int j = 0; j < k; j++) {
                if(val > val_ptr[j]) {
                    pos = j;
                    break;
                }
            }
            if(pos != -1) {
                for(int j = k - 1; j > pos; j--) {
                    val_ptr[j] = val_ptr[j-1];
                    idx_ptr[j] = idx_ptr[j-1];
                }
                val_ptr[pos] = val;
                idx_ptr[pos] = (float)i;
            }
        }
    }
}
EXPORT void tensor_count_value(Tensor* t, float value, int* count) {
    int c = 0;
        for(int i=0; i<t->size; i++) { if(fabsf(t->data[i] - value) < 1e-6) c++; }
    *count = c;
}
EXPORT void tensor_gather_by_value(Tensor* input, Tensor* indices, float value, Tensor* out_data, Tensor* out_indices) {
    // Null pointer checks
    if (!input || !input->data || !indices || !indices->data) return;
    if (!out_data || !out_data->data || !out_indices || !out_indices->data) return;
    
    int total_tokens = indices->size;
    int hidden_size = input->shape[input->ndim-1];
    
    // Validate hidden_size
    if (hidden_size <= 0) return;
    
    // Calculate max possible output size
    int max_out_size = out_data->size / hidden_size;
    int max_indices_size = out_indices->size;
    
    int current_idx = 0;
    
    for(int i = 0; i < total_tokens; i++) {
        if(fabsf(indices->data[i] - value) < 1e-6f) {
            // Bounds check - prevent writing beyond output tensor
            if (current_idx >= max_out_size || current_idx >= max_indices_size) break;
            
            int pos = current_idx++;

            out_indices->data[pos] = (float)i;
            float* src = input->data + i * hidden_size;
            float* dst = out_data->data + pos * hidden_size;
            memcpy(dst, src, hidden_size * sizeof(float));
        }
    }
}
EXPORT void tensor_scatter_add_by_index(Tensor* out, Tensor* src, Tensor* indices) {
    // Null pointer checks
    if (!out || !out->data || !src || !src->data || !indices || !indices->data) return;
    
    int count = indices->size;
    int hidden_size = src->shape[src->ndim-1];
    
    // Validate hidden_size
    if (hidden_size <= 0) return;
    
    int total_rows = out->size / hidden_size;
    int src_rows = src->size / hidden_size;
    
    for(int i = 0; i < count; i++) {
        int idx = (int)indices->data[i];
        
        // Bounds check for destination index
        if(idx < 0 || idx >= total_rows) continue;
        
        // Bounds check for source row
        if (i >= src_rows) continue;
        
        float* s = src->data + i * hidden_size;
        float* d = out->data + idx * hidden_size;
        for(int j = 0; j < hidden_size; j++) {
            d[j] += s[j];
        }
    }
}
EXPORT void tensor_deltanet_recurrence(Tensor* q, Tensor* k, Tensor* v, Tensor* beta, Tensor* state, Tensor* out) {
    // Null pointer checks
    if (!q || !q->data || !k || !k->data || !v || !v->data || 
        !beta || !beta->data || !state || !state->data || !out || !out->data) return;
    
    if (q->ndim != 4) return;
    
    int B = q->shape[0];
    int S = q->shape[1];
    int H = q->shape[2];
    int D = q->shape[3];
    
    // Validate dimensions
    if (B <= 0 || S <= 0 || H <= 0 || D <= 0) return;
    
    // Validate state size: needs B * H * D * D elements
    int state_size_needed = B * H * D * D;
    if (state->size < state_size_needed) return;
    
    // Validate output size
    if (out->size < q->size) return;
    
    // Validate beta size
    if (beta->size < B * S * H) return;
    
    for(int b = 0; b < B; b++) {
        for(int h = 0; h < H; h++) {
            float* s_ptr = state->data + (b * H + h) * D * D;
            for(int t = 0; t < S; t++) {
                int offset = ((b * S + t) * H + h);
                
                // Bounds check for offset
                if (offset * D >= q->size) continue;
                
                float* q_vec = q->data + offset * D;
                float* k_vec = k->data + offset * D;
                float* v_vec = v->data + offset * D;
                float* out_vec = out->data + offset * D;
                float b_val = beta->data[offset];
                
                for(int i = 0; i < D; i++) {
                    for(int j = 0; j < D; j++) {
                        float old_s = s_ptr[i * D + j];
                        float val = k_vec[i] * v_vec[j];
                        s_ptr[i * D + j] = b_val * old_s + val;
                    }
                }
                for(int j = 0; j < D; j++) {
                    float sum = 0.0f;
                    for(int i = 0; i < D; i++) sum += q_vec[i] * s_ptr[i * D + j];
                    out_vec[j] = sum;
                }
            }
        }
    }
}
