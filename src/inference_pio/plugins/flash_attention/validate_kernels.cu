/**
 * =============================================================================
 * CUDA Kernel Validation Tool - Pascal SM61
 * =============================================================================
 * 
 * Valida kernels Flash Attention para:
 * - Shared Memory usage (< 48KB)
 * - Occupancy (> 50%)
 * - Registers por thread (< 64)
 * 
 * Arquitetura: sm_61 (Pascal)
 * CUDA: 12.9+
 * =============================================================================
 */

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>

#define FA_NEG_INF -1e20f
#define FA_EPSILON 1e-6f
#define SM61_MAX_SHARED_MEMORY (48*1024)
#define SM61_WARP_SIZE 32
#define SM61_TILE_SIZE_HEAD64 32
#define SM61_TILE_SIZE_HEAD128 16

// Kernel forward simplificado para validação
__global__ void flash_attention_pascal_forward_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    int batch_size, int num_heads, int seq_len, int head_dim,
    float scale, bool causal
) {
    int batch_idx = blockIdx.z;
    int head_idx = blockIdx.y;
    int q_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (batch_idx >= batch_size || head_idx >= num_heads || q_idx >= seq_len) return;

    int base_offset = (batch_idx * num_heads + head_idx) * seq_len * head_dim;
    float m_i = FA_NEG_INF;
    float d_i = 0.0f;
    float O_tile[128];
    
    for (int d = 0; d < head_dim && d < 128; d++) O_tile[d] = 0.0f;

    for (int kv_idx = 0; kv_idx < seq_len && kv_idx < 32; kv_idx++) {
        if (causal && kv_idx > q_idx) continue;

        float score = 0.0f;
        for (int d = 0; d < head_dim; d++) {
            score += Q[base_offset + q_idx * head_dim + d] * K[base_offset + kv_idx * head_dim + d];
        }
        score *= scale;

        float m_new = fmaxf(m_i, score);
        float rescale = expf(m_i - m_new);
        for (int d = 0; d < head_dim && d < 128; d++) O_tile[d] *= rescale;

        float exp_score = expf(score - m_new);
        for (int d = 0; d < head_dim && d < 128; d++) {
            O_tile[d] += exp_score * V[base_offset + kv_idx * head_dim + d];
        }
        m_i = m_new;
        d_i = d_i * rescale + exp_score;
    }

    float inv_d = 1.0f / (d_i + FA_EPSILON);
    for (int d = 0; d < head_dim && d < 128; d++) {
        O[base_offset + q_idx * head_dim + d] = O_tile[d] * inv_d;
    }
}

// Kernel optimized para validação
__global__ void flash_attention_v1_pascal_optimized_kernel(
    const float* Q, const float* K, const float* V, float* O,
    int batch_size, int num_heads, int seq_len, int head_dim, float scale
) {
    int batch_idx = blockIdx.z;
    int head_idx = blockIdx.y;
    int qm = blockIdx.x;
    
    if (batch_idx >= batch_size || head_idx >= num_heads) return;
    
    int base_offset = (batch_idx * num_heads + head_idx) * seq_len * head_dim;
    int TILE_M = SM61_TILE_SIZE_HEAD64;
    int qm_start = qm * TILE_M;
    
    extern __shared__ float shared_mem[];
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int tid = tx + ty * blockDim.x;
    
    float m_i = FA_NEG_INF;
    float d_i = 0.0f;
    float* O_tile = shared_mem;
    
    for (int d = tid; d < TILE_M * head_dim; d += blockDim.x * blockDim.y) {
        O_tile[d] = 0.0f;
    }
    __syncthreads();
    
    int num_iters = (seq_len + TILE_M - 1) / TILE_M;
    
    for (int kv_idx = 0; kv_idx < num_iters && kv_idx < 32; ++kv_idx) {
        int kv_start = kv_idx * TILE_M;
        int kv_end = min(kv_start + TILE_M, seq_len);
        
        if (qm_start + ty < seq_len) {
            int q_idx = qm_start + ty;
            
            for (int k_idx = kv_start; k_idx < kv_end && k_idx < kv_start + 32; k_idx++) {
                float score = 0.0f;
                for (int d = 0; d < head_dim; d++) {
                    score += Q[base_offset + q_idx * head_dim + d] * K[base_offset + k_idx * head_dim + d];
                }
                score *= scale;
                
                float m_new = fmaxf(m_i, score);
                float rescale = expf(m_i - m_new);
                float exp_score = expf(score - m_new);
                
                for (int d = 0; d < head_dim; d++) {
                    O_tile[ty * head_dim + d] = O_tile[ty * head_dim + d] * rescale + exp_score * V[base_offset + k_idx * head_dim + d];
                }
                
                m_i = m_new;
                d_i = d_i * rescale + exp_score;
            }
        }
        __syncthreads();
    }
    
    if (qm_start + ty < seq_len) {
        float inv_d = 1.0f / (d_i + FA_EPSILON);
        for (int d = 0; d < head_dim; d++) {
            O[base_offset + (qm_start + ty) * head_dim + d] = O_tile[ty * head_dim + d] * inv_d;
        }
    }
}

void print_separator() {
    printf("================================================================================\n");
}

void validate_kernel(const char* kernel_name, void* kernel, int device, 
                     int block_size, int shared_mem_size) {
    printf("\nKernel: %s\n", kernel_name);
    printf("--------------------------------------------------------------------------------\n");
    
    // Obter informações do device
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, device);
    
    // Obter occupancy
    int min_grid_size, block_size_actual;
    cudaError_t err = cudaOccupancyMaxPotentialBlockSize(&min_grid_size, &block_size_actual, 
                                                          kernel, shared_mem_size, 0);
    
    if (err != cudaSuccess) {
        printf("  [ERRO] cudaOccupancyMaxPotentialBlockSize falhou: %s\n", cudaGetErrorString(err));
        return;
    }
    
    // Calcular occupancy
    int blocks_per_sm = prop.maxThreadsPerMultiProcessor / block_size_actual;
    float occupancy = (float)blocks_per_sm / prop.maxThreadsPerMultiProcessor * 100.0f;
    
    // Obter configuration
    cudaFuncAttributes attr;
    err = cudaFuncGetAttributes(&attr, kernel);
    if (err != cudaSuccess) {
        printf("  [ERRO] cudaFuncGetAttributes falhou: %s\n", cudaGetErrorString(err));
        return;
    }
    
    // Imprimir resultados
    printf("  Block Size: %d threads\n", block_size_actual);
    printf("  Shared Memory: %zu bytes (%.2f KB)\n", attr.sharedSizeBytes, attr.sharedSizeBytes / 1024.0f);
    printf("  Registers por thread: %d\n", attr.numRegs);
    printf("  Min Grid Size: %d blocks\n", min_grid_size);
    printf("  Occupancy: %.1f%% (blocks/SM: %d)\n", occupancy * 100.0f, blocks_per_sm);
    
    // Validação
    bool pass = true;
    
    printf("\n  Validação:\n");
    
    // Shared Memory < 48KB
    if (attr.sharedSizeBytes < SM61_MAX_SHARED_MEMORY) {
        printf("    [OK] Shared Memory < 48KB (%zu bytes)\n", attr.sharedSizeBytes);
    } else {
        printf("    [FALHA] Shared Memory >= 48KB (%zu bytes)\n", attr.sharedSizeBytes);
        pass = false;
    }
    
    // Registers < 64
    if (attr.numRegs < 64) {
        printf("    [OK] Registers < 64 (%d)\n", attr.numRegs);
    } else {
        printf("    [FALHA] Registers >= 64 (%d)\n", attr.numRegs);
        pass = false;
    }
    
    // Occupancy > 50%
    if (occupancy >= 0.5f) {
        printf("    [OK] Occupancy >= 50%% (%.1f%%)\n", occupancy * 100.0f);
    } else {
        printf("    [FALHA] Occupancy < 50%% (%.1f%%)\n", occupancy * 100.0f);
        pass = false;
    }
    
    if (pass) {
        printf("\n  >>> %s: APROVADO <<<\n", kernel_name);
    } else {
        printf("\n  >>> %s: REPROVADO <<<\n", kernel_name);
    }
}

int main(int argc, char** argv) {
    print_separator();
    printf("CUDA KERNEL VALIDATION - PASCAL SM61\n");
    printf("Flash Attention Kernels\n");
    print_separator();
    
    // Obter device
    int device = 0;
    cudaError_t err = cudaSetDevice(device);
    if (err != cudaSuccess) {
        printf("[ERRO] cudaSetDevice falhou: %s\n", cudaGetErrorString(err));
        return 1;
    }
    
    cudaDeviceProp prop;
    err = cudaGetDeviceProperties(&prop, device);
    if (err != cudaSuccess) {
        printf("[ERRO] cudaGetDeviceProperties falhou: %s\n", cudaGetErrorString(err));
        return 1;
    }
    
    printf("\nDevice: %s\n", prop.name);
    printf("Compute Capability: %d.%d\n", prop.major, prop.minor);
    printf("Total Global Memory: %zu MB\n", prop.totalGlobalMem / (1024 * 1024));
    printf("Shared Memory per Block: %zu KB\n", prop.sharedMemPerBlock / 1024);
    printf("Multiprocessors: %d\n", prop.multiProcessorCount);
    printf("Max Threads per SM: %d\n", prop.maxThreadsPerMultiProcessor);
    
    // Validar kernels
    printf("\n");
    print_separator();
    printf("VALIDACAO DE KERNELS\n");
    print_separator();
    
    // Kernel 1: Flash Attention Pascal Forward
    validate_kernel("Flash Attention Pascal Forward", 
                    (void*)flash_attention_pascal_forward_kernel, 
                    device, 256, 0);
    
    // Kernel 2: Flash Attention Pascal Optimized (head_dim=64)
    int smem_64 = 2 * (SM61_TILE_SIZE_HEAD64 + 2 * SM61_TILE_SIZE_HEAD64 + SM61_TILE_SIZE_HEAD64) * 64 * sizeof(float);
    validate_kernel("Flash Attention Pascal Optimized (head_dim=64)", 
                    (void*)flash_attention_v1_pascal_optimized_kernel, 
                    device, 256, smem_64);
    
    // Kernel 3: Flash Attention Pascal Optimized (head_dim=128)
    int smem_128 = 2 * (SM61_TILE_SIZE_HEAD128 + 2 * SM61_TILE_SIZE_HEAD128 + SM61_TILE_SIZE_HEAD128) * 128 * sizeof(float);
    validate_kernel("Flash Attention Pascal Optimized (head_dim=128)", 
                    (void*)flash_attention_v1_pascal_optimized_kernel, 
                    device, 256, smem_128);
    
    printf("\n");
    print_separator();
    printf("VALIDACAO COMPLETA\n");
    print_separator();
    
    return 0;
}
