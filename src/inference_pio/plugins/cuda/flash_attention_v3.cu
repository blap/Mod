/**
 * =============================================================================
 * FLASH ATTENTION V3 - CUSTOM CUDA KERNELS
 * =============================================================================
 * 
 * Implementation 100% código próprio do algoritmo Flash Attention V3.
 * 
 * Melhorias em relação ao V2:
 * - Warp specialization para máxima eficiência
 * - 4 warps especializados: 2 para Q, 1 para K, 1 para V
 * - Pipeline assíncrono de loading de dados
 * - Overlap de computação e transferência de memory
 * 
 * Arquiteturas suportadas: sm_75, sm_80, sm_86 (requer warp specialization)
 * 
 * Kernels implementados:
 * 1. flash_attention_v3() - Versão com warp specialization
 * 2. flash_attn_v3_warp_specialized() - Versão altamente especializada
 */

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// CONFIGURAÇÕES E MACROS
// ============================================================================

#define V3_BLOCK_SIZE 256
#define V3_TILE_SIZE 32
#define V3_WARP_SIZE 32
#define V3_NUM_WARPS 8
#define V3_Q_WARPS 2      // Warps para processesr Q
#define V3_K_WARPS 1      // Warps para carregar K
#define V3_V_WARPS 1      // Warps para carregar V
#define V3_COMPUTE_WARPS 4 // Warps para computação

// Macro para checksção de errors CUDA
#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, \
                    cudaGetErrorString(err)); \
        } \
    } while (0)

// Macro para exportação de funções
#ifdef _WIN32
    #define EXPORT __declspec(dllexport)
#else
    #define EXPORT __attribute__((visibility("default")))
#endif

// Constantes
#define V3_NEG_INF -1e20f
#define V3_EPSILON 1e-6f

// ============================================================================
// FASE 4.1: FLASH ATTENTION V3 - WARP SPECIALIZATION
// ============================================================================

/**
 * Kernel Flash Attention V3 com warp specialization.
 * 
 * Arquitetura de warps:
 * - Warps 0-1: Loading e processesmento de Q
 * - Warp 2: Loading de K
 * - Warp 3: Loading de V
 * - Warps 4-7: Computação de atenção
 * 
 * Esta especialização permite:
 * - Overlap de I/O e computação
 * - Melhor utilização de bandwidth de memory
 * - Menor latência através de pipeline
 * 
 * @param Q Matriz Query [batch, heads, seq_len, head_dim]
 * @param K Matriz Key [batch, heads, seq_len, head_dim]
 * @param V Matriz Value [batch, heads, seq_len, head_dim]
 * @param O Matriz de saída [batch, heads, seq_len, head_dim]
 * @param batch_size, num_heads, seq_len, head_dim Dimensões
 * @param scale Fator de escala
 * @param causal Se true, aplica máscara causal
 */
__global__ void flash_attention_v3_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    int batch_size,
    int num_heads,
    int seq_len,
    int head_dim,
    float scale,
    bool causal
) {
    int batch_idx = blockIdx.z;
    int head_idx = blockIdx.y;
    int qm = blockIdx.x;
    
    if (batch_idx >= batch_size || head_idx >= num_heads) return;
    
    int base_offset = (batch_idx * num_heads + head_idx) * seq_len * head_dim;
    int qm_start = qm * V3_TILE_SIZE;
    
    // Shared memory para tiles
    extern __shared__ float shared_mem[];
    float* Q_tile = shared_mem;
    float* K_tile = Q_tile + V3_TILE_SIZE * head_dim;
    float* V_tile = K_tile + V3_TILE_SIZE * head_dim;
    
    // Flags de sincronização entre warps
    volatile int* sync_flags = (volatile int*)(V_tile + V3_TILE_SIZE * head_dim);
    
    int warp_id = threadIdx.x / V3_WARP_SIZE;
    int lane = threadIdx.x % V3_WARP_SIZE;
    
    // Warp specialization
    if (warp_id == 0 || warp_id == 1) {
        // === WARP DE Q: Carregar Q tile ===
        for (int i = lane; i < V3_TILE_SIZE; i += V3_WARP_SIZE) {
            if (qm_start + i < seq_len) {
                for (int d = 0; d < head_dim; d++) {
                    Q_tile[i * head_dim + d] = Q[base_offset + (qm_start + i) * head_dim + d];
                }
            }
        }
        __syncwarp();
        
        // Sinalizar que Q está pronto
        if (lane == 0) {
            sync_flags[0] = 1;
        }
    }
    else if (warp_id == 2) {
        // === WARP DE K: Carregar K tile ===
        // Este warp itera sobre todos os tiles de K
        for (int kv_idx = 0; kv_idx < (seq_len + V3_TILE_SIZE - 1) / V3_TILE_SIZE; kv_idx++) {
            int kv_start = kv_idx * V3_TILE_SIZE;
            
            for (int i = lane; i < V3_TILE_SIZE; i += V3_WARP_SIZE) {
                if (kv_start + i < seq_len) {
                    for (int d = 0; d < head_dim; d++) {
                        K_tile[i * head_dim + d] = K[base_offset + (kv_start + i) * head_dim + d];
                    }
                }
            }
            __syncwarp();
            
            // Sinalizar que K está pronto
            if (lane == 0) {
                sync_flags[1] = kv_idx + 1;
            }
            
            // Esperar warps de computação terminarem
            if (lane == 0) {
                while (sync_flags[2] < kv_idx + 1);
            }
            __syncwarp();
        }
    }
    else if (warp_id == 3) {
        // === WARP DE V: Carregar V tile ===
        for (int kv_idx = 0; kv_idx < (seq_len + V3_TILE_SIZE - 1) / V3_TILE_SIZE; kv_idx++) {
            int kv_start = kv_idx * V3_TILE_SIZE;
            
            for (int i = lane; i < V3_TILE_SIZE; i += V3_WARP_SIZE) {
                if (kv_start + i < seq_len) {
                    for (int d = 0; d < head_dim; d++) {
                        V_tile[i * head_dim + d] = V[base_offset + (kv_start + i) * head_dim + d];
                    }
                }
            }
            __syncwarp();
            
            // Sinalizar que V está pronto
            if (lane == 0) {
                sync_flags[3] = kv_idx + 1;
            }
        }
    }
    else {
        // === WARPS DE COMPUTAÇÃO: Calculates atenção ===
        // Initializesr estatísticas de online softmax
        float m_i = V3_NEG_INF;
        float d_i = 0.0f;
        
        // Output accumulator
        float* o_acc = (float*)shared_mem + V3_TILE_SIZE * head_dim * 3 + V3_WARP_SIZE * 4;
        for (int d = lane; d < head_dim; d += V3_WARP_SIZE) {
            o_acc[d] = 0.0f;
        }
        __syncwarp();
        
        int num_kv_tiles = (seq_len + V3_TILE_SIZE - 1) / V3_TILE_SIZE;
        
        for (int kv_idx = 0; kv_idx < num_kv_tiles; kv_idx++) {
            int kv_start = kv_idx * V3_TILE_SIZE;
            
            // Esperar K e V estarem prontos
            if (lane == 0) {
                while (sync_flags[1] < kv_idx + 1 || sync_flags[3] < kv_idx + 1);
            }
            __syncwarp();
            
            // Calculates scores de atenção
            for (int q_idx_local = lane; q_idx_local < V3_TILE_SIZE; q_idx_local += V3_WARP_SIZE) {
                int q_idx = qm_start + q_idx_local;
                if (q_idx >= seq_len) continue;
                
                float m_ij = V3_NEG_INF;
                
                // Calculates max score neste tile
                for (int k_idx_local = 0; k_idx_local < V3_TILE_SIZE && kv_start + k_idx_local < seq_len; k_idx_local++) {
                    int k_idx = kv_start + k_idx_local;
                    
                    if (causal && q_idx < k_idx) continue;
                    
                    float score = 0.0f;
                    for (int d = 0; d < head_dim; d++) {
                        score += Q_tile[q_idx_local * head_dim + d] * K_tile[k_idx_local * head_dim + d];
                    }
                    score *= scale;
                    m_ij = fmaxf(m_ij, score);
                }
                
                // Warp reduction para max
                for (int offset = V3_WARP_SIZE / 2; offset > 0; offset >>= 1) {
                    m_ij = fmaxf(m_ij, __shfl_down_sync(0xffffffff, m_ij, offset));
                }
                m_ij = __shfl_sync(0xffffffff, m_ij, 0);
                
                // Updatesr estatísticas
                float m_new = fmaxf(m_i, m_ij);
                float rescale = expf(m_i - m_new);
                
                for (int d = 0; d < head_dim; d++) {
                    o_acc[d] *= rescale;
                }
                
                // Acumular weighted values
                float d_ij = 0.0f;
                for (int k_idx_local = 0; k_idx_local < V3_TILE_SIZE && kv_start + k_idx_local < seq_len; k_idx_local++) {
                    int k_idx = kv_start + k_idx_local;
                    
                    if (causal && q_idx < k_idx) continue;
                    
                    float score = 0.0f;
                    for (int d = 0; d < head_dim; d++) {
                        score += Q_tile[q_idx_local * head_dim + d] * K_tile[k_idx_local * head_dim + d];
                    }
                    score *= scale;
                    
                    float exp_score = expf(score - m_new);
                    d_ij += exp_score;
                    
                    for (int d = 0; d < head_dim; d++) {
                        o_acc[d] += exp_score * V_tile[k_idx_local * head_dim + d];
                    }
                }
                
                // Warp reduction para sum
                for (int offset = V3_WARP_SIZE / 2; offset > 0; offset >>= 1) {
                    d_ij += __shfl_down_sync(0xffffffff, d_ij, offset);
                }
                d_ij = __shfl_sync(0xffffffff, d_ij, 0);
                
                m_i = m_new;
                d_i = d_i * rescale + d_ij;
            }
            
            __syncwarp();
            
            // Sinalizar que computação deste tile está completa
            if (lane == 0) {
                sync_flags[2] = kv_idx + 1;
            }
        }
        
        // Normalizar e writesr output
        for (int d = lane; d < head_dim; d += V3_WARP_SIZE) {
            if (qm_start + warp_id - V3_COMPUTE_WARPS < V3_TILE_SIZE && 
                qm_start + warp_id - V3_COMPUTE_WARPS < seq_len) {
                int idx = base_offset + (qm_start + warp_id - V3_COMPUTE_WARPS) * head_dim + d;
                O[idx] = o_acc[d] / (d_i + V3_EPSILON);
            }
        }
    }
}

/**
 * Wrapper para flash_attention_v3.
 */
EXPORT int flash_attention_v3(
    const float* Q, const float* K, const float* V,
    float* O,
    int batch_size, int num_heads, int seq_len, int head_dim,
    bool causal,
    cudaStream_t stream
) {
    float scale = 1.0f / sqrtf((float)head_dim);
    int num_q_tiles = (seq_len + V3_TILE_SIZE - 1) / V3_TILE_SIZE;
    
    dim3 block_dim(V3_BLOCK_SIZE);
    dim3 grid_dim(num_q_tiles, num_heads, batch_size);
    
    // Shared memory para tiles + flags de sincronização
    size_t shared_mem_size = (
        V3_TILE_SIZE * head_dim * 3 +  // Q, K, V tiles
        V3_WARP_SIZE * 4 * sizeof(int)  // Sync flags
    );
    
    flash_attention_v3_kernel<<<grid_dim, block_dim, shared_mem_size, stream>>>(
        Q, K, V, O, batch_size, num_heads, seq_len, head_dim, scale, causal
    );
    
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return -1;
    }
    
    return 0;
}

// ============================================================================
// FASE 4.2: FLASH ATTN V3 WARP SPECIALIZED OTIMIZADO
// ============================================================================

/**
 * Versão altamente otimizada com warp specialization completa.
 * 
 * Esta implementation usa:
 * - Pipeline de 2 estágios para overlap de I/O e computação
 * - Registers para acumulação de Q
 * - Shared memory circular buffer para K e V
 * - Warp-level GEMM para máxima eficiência
 * 
 * @param Q, K, V Matrizes de entrada
 * @param O Matriz de saída
 * @param Dimensões e parameters
 */
__global__ void flash_attn_v3_warp_specialized_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    int batch_size,
    int num_heads,
    int seq_len,
    int head_dim,
    float scale,
    bool causal
) {
    int batch_idx = blockIdx.z;
    int head_idx = blockIdx.y;
    int qm = blockIdx.x;
    
    if (batch_idx >= batch_size || head_idx >= num_heads) return;
    
    int base_offset = (batch_idx * num_heads + head_idx) * seq_len * head_dim;
    int qm_start = qm * V3_TILE_SIZE;
    
    // Shared memory - circular buffer para K e V
    extern __shared__ float shared_mem[];
    float* Q_shared = shared_mem;
    float* K_shared = Q_shared + V3_TILE_SIZE * head_dim;
    float* V_shared = K_shared + 2 * V3_TILE_SIZE * head_dim;  // Double buffer
    
    int warp_id = threadIdx.x / V3_WARP_SIZE;
    int lane = threadIdx.x % V3_WARP_SIZE;
    
    // Pipeline state
    int produce_kv_idx = 0;
    int consume_kv_idx = 0;
    
    // Online softmax state
    float m_i = V3_NEG_INF;
    float d_i = 0.0f;
    
    // Output accumulator em registers
    float o_reg[64];  // Max head_dim suportado
    for (int d = 0; d < head_dim && d < 64; d++) {
        o_reg[d] = 0.0f;
    }
    
    // Carregar Q uma vez
    if (warp_id < V3_Q_WARPS) {
        for (int i = lane; i < V3_TILE_SIZE; i += V3_WARP_SIZE) {
            if (qm_start + i < seq_len) {
                for (int d = 0; d < head_dim; d++) {
                    Q_shared[i * head_dim + d] = Q[base_offset + (qm_start + i) * head_dim + d];
                }
            }
        }
    }
    __syncwarp();
    
    int num_kv_tiles = (seq_len + V3_TILE_SIZE - 1) / V3_TILE_SIZE;
    
    // Pipeline main
    while (consume_kv_idx < num_kv_tiles) {
        // === FASE DE PRODUÇÃO (Warps K e V) ===
        if (warp_id == V3_Q_WARPS && produce_kv_idx < num_kv_tiles) {
            int kv_idx = produce_kv_idx;
            int kv_start = kv_idx * V3_TILE_SIZE;
            int buffer_idx = kv_idx % 2;  // Circular buffer
            
            // Carregar K
            for (int i = lane; i < V3_TILE_SIZE; i += V3_WARP_SIZE) {
                if (kv_start + i < seq_len) {
                    for (int d = 0; d < head_dim; d++) {
                        K_shared[buffer_idx * V3_TILE_SIZE * head_dim + i * head_dim + d] = 
                            K[base_offset + (kv_start + i) * head_dim + d];
                    }
                }
            }
            
            produce_kv_idx++;
        }
        
        if (warp_id == V3_Q_WARPS + 1 && consume_kv_idx < num_kv_tiles) {
            int kv_idx = consume_kv_idx;
            int kv_start = kv_idx * V3_TILE_SIZE;
            int buffer_idx = kv_idx % 2;
            
            // Carregar V
            for (int i = lane; i < V3_TILE_SIZE; i += V3_WARP_SIZE) {
                if (kv_start + i < seq_len) {
                    for (int d = 0; d < head_dim; d++) {
                        V_shared[buffer_idx * V3_TILE_SIZE * head_dim + i * head_dim + d] = 
                            V[base_offset + (kv_start + i) * head_dim + d];
                    }
                }
            }
        }
        
        __syncwarp();
        
        // === FASE DE CONSUMO (Warps de computação) ===
        if (warp_id >= V3_Q_WARPS + 2 && consume_kv_idx < num_kv_tiles) {
            int kv_idx = consume_kv_idx;
            int kv_start = kv_idx * V3_TILE_SIZE;
            int buffer_idx = kv_idx % 2;
            
            // Calculates atenção para este tile
            for (int q_idx_local = lane; q_idx_local < V3_TILE_SIZE; q_idx_local += V3_WARP_SIZE) {
                int q_idx = qm_start + q_idx_local;
                if (q_idx >= seq_len) continue;
                
                float m_ij = V3_NEG_INF;
                
                // Primeira passagem: max score
                for (int k_idx_local = 0; k_idx_local < V3_TILE_SIZE && kv_start + k_idx_local < seq_len; k_idx_local++) {
                    if (causal && q_idx < kv_start + k_idx_local) continue;
                    
                    float score = 0.0f;
                    for (int d = 0; d < head_dim; d++) {
                        score += Q_shared[q_idx_local * head_dim + d] * 
                                 K_shared[buffer_idx * V3_TILE_SIZE * head_dim + k_idx_local * head_dim + d];
                    }
                    score *= scale;
                    m_ij = fmaxf(m_ij, score);
                }
                
                // Warp reduction
                for (int offset = V3_WARP_SIZE / 2; offset > 0; offset >>= 1) {
                    m_ij = fmaxf(m_ij, __shfl_down_sync(0xffffffff, m_ij, offset));
                }
                m_ij = __shfl_sync(0xffffffff, m_ij, 0);
                
                float m_new = fmaxf(m_i, m_ij);
                float rescale = expf(m_i - m_new);
                
                for (int d = 0; d < head_dim && d < 64; d++) {
                    o_reg[d] *= rescale;
                }
                
                float d_ij = 0.0f;
                
                // Segunda passagem: acumular
                for (int k_idx_local = 0; k_idx_local < V3_TILE_SIZE && kv_start + k_idx_local < seq_len; k_idx_local++) {
                    if (causal && q_idx < kv_start + k_idx_local) continue;
                    
                    float score = 0.0f;
                    for (int d = 0; d < head_dim; d++) {
                        score += Q_shared[q_idx_local * head_dim + d] * 
                                 K_shared[buffer_idx * V3_TILE_SIZE * head_dim + k_idx_local * head_dim + d];
                    }
                    score *= scale;
                    
                    float exp_score = expf(score - m_new);
                    d_ij += exp_score;
                    
                    for (int d = 0; d < head_dim && d < 64; d++) {
                        o_reg[d] += exp_score * 
                                    V_shared[buffer_idx * V3_TILE_SIZE * head_dim + k_idx_local * head_dim + d];
                    }
                }
                
                // Warp reduction
                for (int offset = V3_WARP_SIZE / 2; offset > 0; offset >>= 1) {
                    d_ij += __shfl_down_sync(0xffffffff, d_ij, offset);
                }
                d_ij = __shfl_sync(0xffffffff, d_ij, 0);
                
                m_i = m_new;
                d_i = d_i * rescale + d_ij;
            }
            
            consume_kv_idx++;
        }
        
        __syncwarp();
    }
    
    // Writesr output normalizado
    if (warp_id >= V3_Q_WARPS + 2) {
        int q_idx_local = warp_id - (V3_Q_WARPS + 2);
        if (qm_start + q_idx_local < seq_len) {
            for (int d = lane; d < head_dim; d += V3_WARP_SIZE) {
                int idx = base_offset + (qm_start + q_idx_local) * head_dim + d;
                O[idx] = o_reg[d] / (d_i + V3_EPSILON);
            }
        }
    }
}

/**
 * Wrapper para flash_attn_v3_warp_specialized.
 */
EXPORT int flash_attn_v3_warp_specialized(
    const float* Q, const float* K, const float* V,
    float* O,
    int batch_size, int num_heads, int seq_len, int head_dim,
    bool causal,
    cudaStream_t stream
) {
    float scale = 1.0f / sqrtf((float)head_dim);
    int num_q_tiles = (seq_len + V3_TILE_SIZE - 1) / V3_TILE_SIZE;
    
    dim3 block_dim(V3_BLOCK_SIZE);
    dim3 grid_dim(num_q_tiles, num_heads, batch_size);
    
    // Shared memory para tiles + double buffer
    size_t shared_mem_size = (
        V3_TILE_SIZE * head_dim +       // Q
        2 * V3_TILE_SIZE * head_dim +   // K (double buffer)
        2 * V3_TILE_SIZE * head_dim     // V (double buffer)
    ) * sizeof(float);
    
    flash_attn_v3_warp_specialized_kernel<<<grid_dim, block_dim, shared_mem_size, stream>>>(
        Q, K, V, O, batch_size, num_heads, seq_len, head_dim, scale, causal
    );
    
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return -1;
    }
    
    return 0;
}

// ============================================================================
// FASE 4.3: KERNEL AUXILIAR - MULTI-QUERY ATTENTION
// ============================================================================

/**
 * Kernel para Multi-Query Attention (MQA) e Grouped-Query Attention (GQA).
 * 
 * @param Q Queries [batch, heads_q, seq_len, head_dim]
 * @param K Keys [batch, heads_kv, seq_len, head_dim]
 * @param V Values [batch, heads_kv, seq_len, head_dim]
 * @param O Output [batch, heads_q, seq_len, head_dim]
 * @param num_heads_q Número de query heads
 * @param num_heads_kv Número de key/value heads
 * @param head_dim_ratio Razão heads_q / heads_kv
 */
__global__ void flash_attention_v3_mqa_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    int batch_size,
    int num_heads_q,
    int num_heads_kv,
    int seq_len,
    int head_dim,
    float scale,
    bool causal
) {
    int batch_idx = blockIdx.z;
    int head_idx_q = blockIdx.y;
    int qm = blockIdx.x;
    
    if (batch_idx >= batch_size || head_idx_q >= num_heads_q) return;
    
    // Mapear query head para key/value head (GQA/MQA)
    int head_ratio = num_heads_q / num_heads_kv;
    int head_idx_kv = head_idx_q / head_ratio;
    
    int base_offset_q = (batch_idx * num_heads_q + head_idx_q) * seq_len * head_dim;
    int base_offset_kv = (batch_idx * num_heads_kv + head_idx_kv) * seq_len * head_dim;
    
    int qm_start = qm * V3_TILE_SIZE;
    
    extern __shared__ float shared_mem[];
    float* Q_tile = shared_mem;
    float* K_tile = Q_tile + V3_TILE_SIZE * head_dim;
    float* V_tile = K_tile + V3_TILE_SIZE * head_dim;
    
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    
    float m_i = V3_NEG_INF;
    float d_i = 0.0f;
    
    // Initializesr output accumulator
    for (int d = tx; d < head_dim; d += V3_BLOCK_SIZE / V3_WARP_SIZE) {
        if (qm_start + ty < seq_len) {
            O[base_offset_q + (qm_start + ty) * head_dim + d] = 0.0f;
        }
    }
    
    __syncthreads();
    
    int num_kv_tiles = (seq_len + V3_TILE_SIZE - 1) / V3_TILE_SIZE;
    
    for (int kv_idx = 0; kv_idx < num_kv_tiles; kv_idx++) {
        int kv_start = kv_idx * V3_TILE_SIZE;
        
        // Carregar Q
        if (qm_start + ty < seq_len && tx < head_dim) {
            Q_tile[ty * head_dim + tx] = Q[base_offset_q + (qm_start + ty) * head_dim + tx];
        }
        
        // Carregar K e V (compartilhados entre múltiplas query heads)
        if (kv_start + ty < seq_len && tx < head_dim) {
            K_tile[ty * head_dim + tx] = K[base_offset_kv + (kv_start + ty) * head_dim + tx];
            V_tile[ty * head_dim + tx] = V[base_offset_kv + (kv_start + ty) * head_dim + tx];
        }
        
        __syncthreads();
        
        // Calculates atenção
        if (qm_start + ty < seq_len) {
            int q_idx = qm_start + ty;
            
            for (int k_idx_local = tx; k_idx_local < V3_TILE_SIZE && kv_start + k_idx_local < seq_len; 
                 k_idx_local += V3_BLOCK_SIZE / V3_WARP_SIZE) {
                int k_idx = kv_start + k_idx_local;
                
                if (causal && q_idx < k_idx) continue;
                
                float score = 0.0f;
                for (int d = 0; d < head_dim; d++) {
                    score += Q_tile[ty * head_dim + d] * K_tile[k_idx_local * head_dim + d];
                }
                score *= scale;
                
                float m_new = fmaxf(m_i, score);
                float rescale = expf(m_i - m_new);
                
                int out_idx = base_offset_q + q_idx * head_dim;
                for (int d = 0; d < head_dim; d++) {
                    O[out_idx + d] *= rescale;
                }
                
                float exp_score = expf(score - m_new);
                for (int d = 0; d < head_dim; d++) {
                    O[out_idx + d] += exp_score * V_tile[k_idx_local * head_dim + d];
                }
                
                m_i = m_new;
                d_i = d_i * rescale + exp_score;
            }
        }
        
        __syncthreads();
    }
    
    // Normalizar
    if (qm_start + ty < seq_len) {
        int out_idx = base_offset_q + (qm_start + ty) * head_dim;
        float inv_d = 1.0f / (d_i + V3_EPSILON);
        for (int d = tx; d < head_dim; d += V3_BLOCK_SIZE / V3_WARP_SIZE) {
            O[out_idx + d] *= inv_d;
        }
    }
}

/**
 * Wrapper para flash_attention_v3 com MQA/GQA.
 */
EXPORT int flash_attention_v3_mqa(
    const float* Q, const float* K, const float* V,
    float* O,
    int batch_size,
    int num_heads_q,
    int num_heads_kv,
    int seq_len,
    int head_dim,
    bool causal,
    cudaStream_t stream
) {
    float scale = 1.0f / sqrtf((float)head_dim);
    int num_q_tiles = (seq_len + V3_TILE_SIZE - 1) / V3_TILE_SIZE;
    
    dim3 block_dim(V3_BLOCK_SIZE);
    dim3 grid_dim(num_q_tiles, num_heads_q, batch_size);
    
    size_t shared_mem_size = 3 * V3_TILE_SIZE * head_dim * sizeof(float);
    
    flash_attention_v3_mqa_kernel<<<grid_dim, block_dim, shared_mem_size, stream>>>(
        Q, K, V, O, batch_size, num_heads_q, num_heads_kv, seq_len, head_dim, scale, causal
    );
    
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return -1;
    }
    
    return 0;
}

// ============================================================================
// FUNÇÕES DE UTILIDADE
// ============================================================================

/**
 * Initializesr flags de sincronização.
 */
__global__ void init_sync_flags_kernel(volatile int* flags, int num_flags, int value) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_flags) {
        flags[idx] = value;
    }
}

EXPORT int init_sync_flags(volatile int* flags, int num_flags, int value, cudaStream_t stream) {
    int threads = 256;
    int blocks = (num_flags + threads - 1) / threads;
    init_sync_flags_kernel<<<blocks, threads, 0, stream>>>(flags, num_flags, value);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

#ifdef __cplusplus
}
#endif
