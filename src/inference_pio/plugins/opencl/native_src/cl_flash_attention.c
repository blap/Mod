/**
 * =============================================================================
 * FLASH ATTENTION V1 - OPENCL KERNELS
 * =============================================================================
 *
 * Implementação 100% código próprio do algoritmo Flash Attention V1 para OpenCL.
 *
 * Flash Attention é um algoritmo de atenção que:
 * - Reduz complexidade de memória de O(N²) para O(N)
 * - Usa tiling para manter dados em shared memory (local memory em OpenCL)
 * - Implementa online softmax para estabilidade numérica
 *
 * Kernels implementados:
 * 1. cl_flash_attention() - Tiled attention O(S) com local memory
 * 2. cl_flash_attention_causal() - Versão com máscara causal
 * 3. cl_flash_attention_batched() - Versão batched otimizada
 *
 * Autor: Custom Implementation
 * =============================================================================
 */

#pragma OPENCL EXTENSION cl_khr_fp64 : enable

// ============================================================================
// CONFIGURAÇÕES E CONSTANTES
// ============================================================================

#define TILE_SIZE 32
#define BLOCK_SIZE 256
#define WARP_SIZE 32
#define NEG_INF -1e20f
#define EPSILON 1e-6f

// ============================================================================
// FASE 1: FLASH ATTENTION V1 - KERNEL PRINCIPAL
// ============================================================================

/**
 * Kernel Flash Attention V1 usando tiled algorithm.
 *
 * Estratégia:
 * - Divide a sequência em tiles de tamanho fixo
 * - Cada work-group processa uma query tile
 * - Usa local memory para armazenar tiles de Q, K, V
 * - Implementa online softmax para estabilidade numérica
 *
 * @param Q Matriz Query [batch, heads, seq_len, head_dim]
 * @param K Matriz Key [batch, heads, seq_len, head_dim]
 * @param V Matriz Value [batch, heads, seq_len, head_dim]
 * @param O Matriz de saída [batch, heads, seq_len, head_dim]
 * @param B Número de samples no batch
 * @param H Número de heads de atenção
 * @param S Comprimento da sequência
 * @param D Dimensão de cada head
 * @param scale Fator de escala (1/sqrt(head_dim))
 */
__kernel void cl_flash_attention(
    __global const float* Q,
    __global const float* K,
    __global const float* V,
    __global float* O,
    int B, int H, int S, int D,
    float scale
) {
    // Índices do batch e head
    int batch_idx = get_group_id(2);
    int head_idx = get_group_id(1);
    int qm = get_group_id(0);

    if (batch_idx >= B || head_idx >= H) return;

    // Offset base para este (batch, head)
    int base_offset = (batch_idx * H + head_idx) * S * D;

    // Tile index para Q
    int qm_start = qm * TILE_SIZE;

    // Local memory para tiles
    __local float Q_tile[TILE_SIZE * TILE_SIZE];
    __local float K_tile[TILE_SIZE * TILE_SIZE];
    __local float V_tile[TILE_SIZE * TILE_SIZE];
    __local float scores[TILE_SIZE * TILE_SIZE];

    // Thread indices
    int tx = get_local_id(0);
    int ty = get_local_id(1);

    // Inicializar estatísticas de online softmax
    float m_i = NEG_INF;  // Max score
    float d_i = 0.0f;     // Sum of exp scores

    // Inicializar output accumulator em registers privados
    float o_acc[TILE_SIZE];
    for (int d = 0; d < TILE_SIZE; d++) {
        o_acc[d] = 0.0f;
    }

    barrier(CLK_LOCAL_MEM_FENCE);

    // Loop sobre tiles de K e V
    int num_kv_tiles = (S + TILE_SIZE - 1) / TILE_SIZE;

    for (int kv_idx = 0; kv_idx < num_kv_tiles; kv_idx++) {
        int kv_start = kv_idx * TILE_SIZE;
        int kv_end = min(kv_start + TILE_SIZE, S);

        // Carregar tile de Q
        if (qm_start + ty < S && tx < D) {
            Q_tile[ty * TILE_SIZE + tx] = Q[base_offset + (qm_start + ty) * D + tx];
        } else {
            Q_tile[ty * TILE_SIZE + tx] = 0.0f;
        }

        // Carregar tile de K
        if (kv_start + ty < S && tx < D) {
            K_tile[ty * TILE_SIZE + tx] = K[base_offset + (kv_start + ty) * D + tx];
        } else {
            K_tile[ty * TILE_SIZE + tx] = 0.0f;
        }

        // Carregar tile de V
        if (kv_start + ty < S && tx < D) {
            V_tile[ty * TILE_SIZE + tx] = V[base_offset + (kv_start + ty) * D + tx];
        } else {
            V_tile[ty * TILE_SIZE + tx] = 0.0f;
        }

        barrier(CLK_LOCAL_MEM_FENCE);

        // Calcular scores de atenção (Q @ K^T)
        if (ty < TILE_SIZE && tx < TILE_SIZE) {
            int q_idx = qm_start + ty;
            int k_idx = kv_start + tx;

            float score = NEG_INF;
            if (q_idx < S && k_idx < S) {
                score = 0.0f;
                for (int d = 0; d < D; d++) {
                    score += Q_tile[ty * TILE_SIZE + d] * K_tile[tx * TILE_SIZE + d];
                }
                score *= scale;
            }
            scores[ty * TILE_SIZE + tx] = score;
        }

        barrier(CLK_LOCAL_MEM_FENCE);

        // Online softmax e acumulação
        if (ty < TILE_SIZE) {
            int q_idx = qm_start + ty;

            if (q_idx < S) {
                // Encontrar max score neste tile
                float m_ij = NEG_INF;
                for (int k = 0; k < TILE_SIZE && kv_start + k < S; k++) {
                    m_ij = fmax(m_ij, scores[ty * TILE_SIZE + k]);
                }

                // Atualizar max global
                float m_new = fmax(m_i, m_ij);

                // Rescalar acumulador
                float rescale = exp(m_i - m_new);
                for (int d = 0; d < TILE_SIZE; d++) {
                    o_acc[d] *= rescale;
                }

                // Calcular soma de exp e acumular
                float d_ij = 0.0f;
                for (int k = 0; k < TILE_SIZE && kv_start + k < S; k++) {
                    float exp_score = exp(scores[ty * TILE_SIZE + k] - m_new);
                    d_ij += exp_score;

                    for (int d = 0; d < TILE_SIZE; d++) {
                        o_acc[d] += exp_score * V_tile[k * TILE_SIZE + d];
                    }
                }

                // Atualizar estatísticas
                m_i = m_new;
                d_i = d_i * rescale + d_ij;
            }
        }

        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // Normalizar output e escrever na memória global
    if (qm_start + ty < S) {
        int out_offset = base_offset + (qm_start + ty) * D;
        float inv_d = 1.0f / (d_i + EPSILON);

        for (int d = tx; d < D; d += TILE_SIZE) {
            O[out_offset + d] = o_acc[d] * inv_d;
        }
    }
}

// ============================================================================
// FASE 2: FLASH ATTENTION COM MÁSCARA CAUSAL
// ============================================================================

/**
 * Kernel Flash Attention V1 com máscara causal.
 *
 * Aplica máscara triangular inferior para atenção causal.
 *
 * @param Q Matriz Query
 * @param K Matriz Key
 * @param V Matriz Value
 * @param O Matriz de saída
 * @param B, H, S, D Dimensões
 * @param scale Fator de escala
 */
__kernel void cl_flash_attention_causal(
    __global const float* Q,
    __global const float* K,
    __global const float* V,
    __global float* O,
    int B, int H, int S, int D,
    float scale
) {
    int batch_idx = get_group_id(2);
    int head_idx = get_group_id(1);
    int qm = get_group_id(0);

    if (batch_idx >= B || head_idx >= H) return;

    int base_offset = (batch_idx * H + head_idx) * S * D;
    int qm_start = qm * TILE_SIZE;

    __local float Q_tile[TILE_SIZE * TILE_SIZE];
    __local float K_tile[TILE_SIZE * TILE_SIZE];
    __local float V_tile[TILE_SIZE * TILE_SIZE];
    __local float scores[TILE_SIZE * TILE_SIZE];

    int tx = get_local_id(0);
    int ty = get_local_id(1);

    float m_i = NEG_INF;
    float d_i = 0.0f;

    float o_acc[TILE_SIZE];
    for (int d = 0; d < TILE_SIZE; d++) {
        o_acc[d] = 0.0f;
    }

    barrier(CLK_LOCAL_MEM_FENCE);

    int num_kv_tiles = (S + TILE_SIZE - 1) / TILE_SIZE;

    for (int kv_idx = 0; kv_idx < num_kv_tiles; kv_idx++) {
        int kv_start = kv_idx * TILE_SIZE;

        // Carregar tiles
        if (qm_start + ty < S && tx < D) {
            Q_tile[ty * TILE_SIZE + tx] = Q[base_offset + (qm_start + ty) * D + tx];
            K_tile[ty * TILE_SIZE + tx] = K[base_offset + (kv_start + ty) * D + tx];
            V_tile[ty * TILE_SIZE + tx] = V[base_offset + (kv_start + ty) * D + tx];
        }

        barrier(CLK_LOCAL_MEM_FENCE);

        // Calcular scores com máscara causal
        if (ty < TILE_SIZE && tx < TILE_SIZE) {
            int q_idx = qm_start + ty;
            int k_idx = kv_start + tx;

            float score = NEG_INF;

            // Máscara causal: q pode atender apenas k <= q
            if (q_idx < S && k_idx < S && q_idx >= k_idx) {
                score = 0.0f;
                for (int d = 0; d < D; d++) {
                    score += Q_tile[ty * TILE_SIZE + d] * K_tile[tx * TILE_SIZE + d];
                }
                score *= scale;
            }
            scores[ty * TILE_SIZE + tx] = score;
        }

        barrier(CLK_LOCAL_MEM_FENCE);

        // Online softmax
        if (ty < TILE_SIZE) {
            int q_idx = qm_start + ty;

            if (q_idx < S) {
                float m_ij = NEG_INF;
                for (int k = 0; k < TILE_SIZE && kv_start + k < S; k++) {
                    m_ij = fmax(m_ij, scores[ty * TILE_SIZE + k]);
                }

                float m_new = fmax(m_i, m_ij);
                float rescale = exp(m_i - m_new);

                for (int d = 0; d < TILE_SIZE; d++) {
                    o_acc[d] *= rescale;
                }

                float d_ij = 0.0f;
                for (int k = 0; k < TILE_SIZE && kv_start + k < S; k++) {
                    float exp_score = exp(scores[ty * TILE_SIZE + k] - m_new);
                    d_ij += exp_score;

                    for (int d = 0; d < TILE_SIZE; d++) {
                        o_acc[d] += exp_score * V_tile[k * TILE_SIZE + d];
                    }
                }

                m_i = m_new;
                d_i = d_i * rescale + d_ij;
            }
        }

        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // Normalizar e escrever output
    if (qm_start + ty < S) {
        int out_offset = base_offset + (qm_start + ty) * D;
        float inv_d = 1.0f / (d_i + EPSILON);

        for (int d = tx; d < D; d += TILE_SIZE) {
            O[out_offset + d] = o_acc[d] * inv_d;
        }
    }
}

// ============================================================================
// FASE 3: FLASH ATTENTION BATCHED OTIMIZADA
// ============================================================================

/**
 * Kernel Flash Attention batched otimizada.
 *
 * Processa múltiplos batches em paralelo com melhor utilização
 * de work-items.
 *
 * @param Q, K, V Matrizes de entrada
 * @param O Matriz de saída
 * @param B, H, S, D Dimensões
 * @param scale Fator de escala
 */
__kernel void cl_flash_attention_batched(
    __global const float* Q,
    __global const float* K,
    __global const float* V,
    __global float* O,
    int B, int H, int S, int D,
    float scale
) {
    // Work-group ID combina batch e head
    int bh_idx = get_group_id(1);
    int qm = get_group_id(0);

    int batch_idx = bh_idx / H;
    int head_idx = bh_idx % H;

    if (batch_idx >= B || head_idx >= H) return;

    int base_offset = (batch_idx * H + head_idx) * S * D;
    int qm_start = qm * TILE_SIZE;

    __local float Q_tile[TILE_SIZE * TILE_SIZE];
    __local float K_tile[TILE_SIZE * TILE_SIZE];
    __local float V_tile[TILE_SIZE * TILE_SIZE];
    __local float scores[TILE_SIZE * TILE_SIZE];

    int tx = get_local_id(0);
    int ty = get_local_id(1);

    float m_i = NEG_INF;
    float d_i = 0.0f;

    float o_acc[TILE_SIZE];
    for (int d = 0; d < TILE_SIZE; d++) {
        o_acc[d] = 0.0f;
    }

    barrier(CLK_LOCAL_MEM_FENCE);

    int num_kv_tiles = (S + TILE_SIZE - 1) / TILE_SIZE;

    for (int kv_idx = 0; kv_idx < num_kv_tiles; kv_idx++) {
        int kv_start = kv_idx * TILE_SIZE;

        // Carregar tiles
        if (qm_start + ty < S && tx < D) {
            Q_tile[ty * TILE_SIZE + tx] = Q[base_offset + (qm_start + ty) * D + tx];
            K_tile[ty * TILE_SIZE + tx] = K[base_offset + (kv_start + ty) * D + tx];
            V_tile[ty * TILE_SIZE + tx] = V[base_offset + (kv_start + ty) * D + tx];
        }

        barrier(CLK_LOCAL_MEM_FENCE);

        // Calcular scores
        if (ty < TILE_SIZE && tx < TILE_SIZE) {
            int q_idx = qm_start + ty;
            int k_idx = kv_start + tx;

            float score = NEG_INF;
            if (q_idx < S && k_idx < S) {
                score = 0.0f;
                for (int d = 0; d < D; d++) {
                    score += Q_tile[ty * TILE_SIZE + d] * K_tile[tx * TILE_SIZE + d];
                }
                score *= scale;
            }
            scores[ty * TILE_SIZE + tx] = score;
        }

        barrier(CLK_LOCAL_MEM_FENCE);

        // Online softmax
        if (ty < TILE_SIZE && qm_start + ty < S) {
            float m_ij = NEG_INF;
            for (int k = 0; k < TILE_SIZE && kv_start + k < S; k++) {
                m_ij = fmax(m_ij, scores[ty * TILE_SIZE + k]);
            }

            float m_new = fmax(m_i, m_ij);
            float rescale = exp(m_i - m_new);

            for (int d = 0; d < TILE_SIZE; d++) {
                o_acc[d] *= rescale;
            }

            float d_ij = 0.0f;
            for (int k = 0; k < TILE_SIZE && kv_start + k < S; k++) {
                float exp_score = exp(scores[ty * TILE_SIZE + k] - m_new);
                d_ij += exp_score;

                for (int d = 0; d < TILE_SIZE; d++) {
                    o_acc[d] += exp_score * V_tile[k * TILE_SIZE + d];
                }
            }

            m_i = m_new;
            d_i = d_i * rescale + d_ij;
        }

        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // Normalizar e escrever
    if (qm_start + ty < S) {
        int out_offset = base_offset + (qm_start + ty) * D;
        float inv_d = 1.0f / (d_i + EPSILON);

        for (int d = tx; d < D; d += TILE_SIZE) {
            O[out_offset + d] = o_acc[d] * inv_d;
        }
    }
}

// ============================================================================
// FASE 4: KERNEL AUXILIAR - SOFTMAX
// ============================================================================

/**
 * Kernel softmax padrão para comparação.
 */
__kernel void cl_softmax(
    __global const float* input,
    __global float* output,
    int rows,
    int cols
) {
    int row = get_group_id(0);
    if (row >= rows) return;

    int tid = get_local_id(0);
    int lid = get_local_size(0);

    __local float shared_max[BLOCK_SIZE];
    __local float shared_sum[BLOCK_SIZE];

    // Encontrar máximo
    float max_val = NEG_INF;
    for (int i = tid; i < cols; i += lid) {
        max_val = fmax(max_val, input[row * cols + i]);
    }

    shared_max[tid] = max_val;
    barrier(CLK_LOCAL_MEM_FENCE);

    // Redução em local memory
    for (int stride = lid / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared_max[tid] = fmax(shared_max[tid], shared_max[tid + stride]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    max_val = shared_max[0];
    barrier(CLK_LOCAL_MEM_FENCE);

    // Calcular soma de exp
    float sum = 0.0f;
    for (int i = tid; i < cols; i += lid) {
        sum += exp(input[row * cols + i] - max_val);
    }

    shared_sum[tid] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);

    // Redução para soma
    for (int stride = lid / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared_sum[tid] += shared_sum[tid + stride];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    sum = shared_sum[0];
    float inv_sum = 1.0f / (sum + EPSILON);

    // Normalizar
    for (int i = tid; i < cols; i += lid) {
        output[row * cols + i] = exp(input[row * cols + i] - max_val) * inv_sum;
    }
}

// ============================================================================
// FUNÇÕES DE UTILIDADE
// ============================================================================

/**
 * Kernel para preencher matriz com valor constante.
 */
__kernel void cl_fill_kernel(
    __global float* data,
    float value,
    int size
) {
    int idx = get_global_id(0);
    if (idx < size) {
        data[idx] = value;
    }
}

/**
 * Kernel para copiar matriz.
 */
__kernel void cl_copy_kernel(
    __global const float* src,
    __global float* dst,
    int size
) {
    int idx = get_global_id(0);
    if (idx < size) {
        dst[idx] = src[idx];
    }
}

/**
 * Kernel para transpor matriz.
 */
__kernel void cl_transpose_kernel(
    __global const float* input,
    __global float* output,
    int M,
    int N
) {
    __local float tile[TILE_SIZE][TILE_SIZE + 1];

    int x = get_group_id(0) * TILE_SIZE + get_local_id(0);
    int y = get_group_id(1) * TILE_SIZE + get_local_id(1);

    // Carregar tile da matriz de entrada
    if (x < N && y < M) {
        tile[get_local_id(1)][get_local_id(0)] = input[y * N + x];
    }

    barrier(CLK_LOCAL_MEM_FENCE);

    // Calcular índices para a matriz transposta
    x = get_group_id(1) * TILE_SIZE + get_local_id(0);
    y = get_group_id(0) * TILE_SIZE + get_local_id(1);

    // Armazenar tile transposto
    if (x < M && y < N) {
        output[y * M + x] = tile[get_local_id(0)][get_local_id(1)];
    }
}
