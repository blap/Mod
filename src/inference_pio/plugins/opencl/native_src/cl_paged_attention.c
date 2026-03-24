/**
 * =============================================================================
 * PAGGED ATTENTION - OPENCL KERNELS
 * =============================================================================
 *
 * Implementação 100% código próprio do algoritmo Paged Attention para OpenCL.
 *
 * Paged Attention é um algoritmo que:
 * - Usa paginação para gerenciar memória de KV cache eficientemente
 * - Permite atendimento de múltiplas requisições com memória não-contígua
 * - Mapeia blocos lógicos para blocos físicos via block table
 *
 * Kernels implementados:
 * 1. cl_paged_attention() - Paged Attention padrão
 * 2. cl_paged_attention_causal() - Versão com máscara causal
 * 3. cl_paged_attention_varlen() - Versão para sequências de tamanho variável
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
#define MAX_BLOCKS 4096

// ============================================================================
// FASE 1: PAGGED ATTENTION - KERNEL PRINCIPAL
// ============================================================================

/**
 * Kernel Paged Attention.
 *
 * Estratégia:
 * - Block table mapeia blocos lógicos para físicos
 * - Cada work-group processa um (batch, head)
 * - Local memory para tiles de Q, K, V
 * - Online softmax para estabilidade numérica
 *
 * @param Q Matriz Query [B, H, S, D]
 * @param K_cache KV cache [num_blocks, block_size, H, D]
 * @param V_cache KV cache [num_blocks, block_size, H, D]
 * @param block_table Tabela de blocos [B, max_blocks_per_seq]
 * @param O Matriz de saída [B, H, S, D]
 * @param B Número de samples no batch
 * @param H Número de heads de atenção
 * @param S Comprimento da sequência
 * @param D Dimensão de cada head
 * @param block_size Tamanho de cada bloco
 * @param scale Fator de escala (1/sqrt(head_dim))
 */
__kernel void cl_paged_attention(
    __global const float* Q,
    __global const float* K_cache,
    __global const float* V_cache,
    __global const int* block_table,
    __global float* O,
    int B, int H, int S, int D,
    int block_size,
    float scale
) {
    int batch_idx = get_group_id(2);
    int head_idx = get_group_id(1);
    int qm = get_group_id(0);

    if (batch_idx >= B || head_idx >= H) return;

    int qm_start = qm * TILE_SIZE;

    // Local memory para tiles
    __local float Q_tile[TILE_SIZE * TILE_SIZE];
    __local float K_tile[TILE_SIZE * TILE_SIZE];
    __local float V_tile[TILE_SIZE * TILE_SIZE];
    __local float scores[TILE_SIZE * TILE_SIZE];

    int tx = get_local_id(0);
    int ty = get_local_id(1);

    // Estatísticas de online softmax
    float m_i = NEG_INF;
    float d_i = 0.0f;

    // Output accumulator
    float o_acc[TILE_SIZE];
    for (int d = 0; d < TILE_SIZE; d++) {
        o_acc[d] = 0.0f;
    }

    barrier(CLK_LOCAL_MEM_FENCE);

    // Calcular número de blocos necessários
    int num_blocks = (S + block_size - 1) / block_size;

    // Loop sobre blocos do KV cache
    for (int block_idx = 0; block_idx < num_blocks; block_idx++) {
        // Obter índice do bloco físico da block table
        int physical_block_idx = block_table[batch_idx * num_blocks + block_idx];

        // Calcular início do bloco na sequência
        int block_start = block_idx * block_size;
        int block_end = min(block_start + block_size, S);

        // Loop sobre tiles dentro do bloco
        int num_tiles_in_block = (block_size + TILE_SIZE - 1) / TILE_SIZE;

        for (int tile_in_block = 0; tile_in_block < num_tiles_in_block; tile_in_block++) {
            int kv_start = block_start + tile_in_block * TILE_SIZE;
            int kv_end = min(kv_start + TILE_SIZE, block_end);

            if (kv_start >= S) break;

            // Carregar tile de Q
            if (qm_start + ty < S && tx < D) {
                Q_tile[ty * TILE_SIZE + tx] = Q[(batch_idx * H + head_idx) * S * D + (qm_start + ty) * D + tx];
            } else {
                Q_tile[ty * TILE_SIZE + tx] = 0.0f;
            }

            // Carregar tile de K do cache físico
            if (kv_start + ty < S && tx < D) {
                int k_offset = (physical_block_idx * block_size + tile_in_block * TILE_SIZE + ty) * H * D + head_idx * D + tx;
                K_tile[ty * TILE_SIZE + tx] = K_cache[k_offset];
            } else {
                K_tile[ty * TILE_SIZE + tx] = 0.0f;
            }

            // Carregar tile de V do cache físico
            if (kv_start + ty < S && tx < D) {
                int v_offset = (physical_block_idx * block_size + tile_in_block * TILE_SIZE + ty) * H * D + head_idx * D + tx;
                V_tile[ty * TILE_SIZE + tx] = V_cache[v_offset];
            } else {
                V_tile[ty * TILE_SIZE + tx] = 0.0f;
            }

            barrier(CLK_LOCAL_MEM_FENCE);

            // Calcular scores de atenção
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
    }

    // Normalizar e escrever output
    if (qm_start + ty < S) {
        int out_offset = (batch_idx * H + head_idx) * S * D + (qm_start + ty) * D;
        float inv_d = 1.0f / (d_i + EPSILON);

        for (int d = tx; d < D; d += TILE_SIZE) {
            O[out_offset + d] = o_acc[d] * inv_d;
        }
    }
}

// ============================================================================
// FASE 2: PAGGED ATTENTION COM MÁSCARA CAUSAL
// ============================================================================

/**
 * Kernel Paged Attention com máscara causal.
 *
 * @param Q Matriz Query
 * @param K_cache KV cache
 * @param V_cache KV cache
 * @param block_table Tabela de blocos
 * @param O Matriz de saída
 * @param B, H, S, D Dimensões
 * @param block_size Tamanho do bloco
 * @param scale Fator de escala
 */
__kernel void cl_paged_attention_causal(
    __global const float* Q,
    __global const float* K_cache,
    __global const float* V_cache,
    __global const int* block_table,
    __global float* O,
    int B, int H, int S, int D,
    int block_size,
    float scale
) {
    int batch_idx = get_group_id(2);
    int head_idx = get_group_id(1);
    int qm = get_group_id(0);

    if (batch_idx >= B || head_idx >= H) return;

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

    int num_blocks = (S + block_size - 1) / block_size;

    for (int block_idx = 0; block_idx < num_blocks; block_idx++) {
        int physical_block_idx = block_table[batch_idx * num_blocks + block_idx];
        int block_start = block_idx * block_size;

        int num_tiles_in_block = (block_size + TILE_SIZE - 1) / TILE_SIZE;

        for (int tile_in_block = 0; tile_in_block < num_tiles_in_block; tile_in_block++) {
            int kv_start = block_start + tile_in_block * TILE_SIZE;
            int kv_end = min(kv_start + TILE_SIZE, S);

            if (kv_start >= S) break;

            // Carregar tiles
            if (qm_start + ty < S && tx < D) {
                Q_tile[ty * TILE_SIZE + tx] = Q[(batch_idx * H + head_idx) * S * D + (qm_start + ty) * D + tx];

                int kv_idx = kv_start + ty;
                if (kv_idx < S) {
                    int offset = (physical_block_idx * block_size + tile_in_block * TILE_SIZE + ty) * H * D + head_idx * D + tx;
                    K_tile[ty * TILE_SIZE + tx] = K_cache[offset];
                    V_tile[ty * TILE_SIZE + tx] = V_cache[offset];
                }
            }

            barrier(CLK_LOCAL_MEM_FENCE);

            // Calcular scores com máscara causal
            if (ty < TILE_SIZE && tx < TILE_SIZE) {
                int q_idx = qm_start + ty;
                int k_idx = kv_start + tx;

                float score = NEG_INF;

                // Máscara causal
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
    }

    // Normalizar e escrever
    if (qm_start + ty < S) {
        int out_offset = (batch_idx * H + head_idx) * S * D + (qm_start + ty) * D;
        float inv_d = 1.0f / (d_i + EPSILON);

        for (int d = tx; d < D; d += TILE_SIZE) {
            O[out_offset + d] = o_acc[d] * inv_d;
        }
    }
}

// ============================================================================
// FASE 3: PAGGED ATTENTION PARA SEQUÊNCIAS DE TAMANHO VARIÁVEL
// ============================================================================

/**
 * Kernel Paged Attention para sequências de tamanho variável.
 *
 * @param Q Matriz Query
 * @param K_cache KV cache
 * @param V_cache KV cache
 * @param block_table Tabela de blocos [B, max_blocks]
 * @param seq_lens Comprimento real de cada sequência [B]
 * @param O Matriz de saída
 * @param B, H, S, D Dimensões
 * @param block_size Tamanho do bloco
 * @param max_blocks Máximo de blocos por sequência
 * @param scale Fator de escala
 */
__kernel void cl_paged_attention_varlen(
    __global const float* Q,
    __global const float* K_cache,
    __global const float* V_cache,
    __global const int* block_table,
    __global const int* seq_lens,
    __global float* O,
    int B, int H, int S, int D,
    int block_size,
    int max_blocks,
    float scale
) {
    int batch_idx = get_group_id(2);
    int head_idx = get_group_id(1);
    int qm = get_group_id(0);

    if (batch_idx >= B || head_idx >= H) return;

    // Obter comprimento real desta sequência
    int seq_len = seq_lens[batch_idx];
    if (seq_len <= 0) return;

    int qm_start = qm * TILE_SIZE;

    // Não processar tiles além do comprimento real
    if (qm_start >= seq_len) return;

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

    int num_blocks = (seq_len + block_size - 1) / block_size;

    for (int block_idx = 0; block_idx < num_blocks; block_idx++) {
        int physical_block_idx = block_table[batch_idx * max_blocks + block_idx];
        int block_start = block_idx * block_size;
        int block_end = min(block_start + block_size, seq_len);

        int num_tiles_in_block = (block_size + TILE_SIZE - 1) / TILE_SIZE;

        for (int tile_in_block = 0; tile_in_block < num_tiles_in_block; tile_in_block++) {
            int kv_start = block_start + tile_in_block * TILE_SIZE;
            int kv_end = min(kv_start + TILE_SIZE, block_end);

            if (kv_start >= seq_len) break;

            // Carregar tiles
            if (qm_start + ty < seq_len && tx < D) {
                Q_tile[ty * TILE_SIZE + tx] = Q[(batch_idx * H + head_idx) * S * D + (qm_start + ty) * D + tx];

                int kv_idx = kv_start + ty;
                if (kv_idx < seq_len) {
                    int offset = (physical_block_idx * block_size + tile_in_block * TILE_SIZE + ty) * H * D + head_idx * D + tx;
                    K_tile[ty * TILE_SIZE + tx] = K_cache[offset];
                    V_tile[ty * TILE_SIZE + tx] = V_cache[offset];
                }
            }

            barrier(CLK_LOCAL_MEM_FENCE);

            // Calcular scores
            if (ty < TILE_SIZE && tx < TILE_SIZE) {
                int q_idx = qm_start + ty;
                int k_idx = kv_start + tx;

                float score = NEG_INF;
                if (q_idx < seq_len && k_idx < seq_len) {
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
            if (ty < TILE_SIZE && qm_start + ty < seq_len) {
                float m_ij = NEG_INF;
                for (int k = 0; k < TILE_SIZE && kv_start + k < seq_len; k++) {
                    m_ij = fmax(m_ij, scores[ty * TILE_SIZE + k]);
                }

                float m_new = fmax(m_i, m_ij);
                float rescale = exp(m_i - m_new);

                for (int d = 0; d < TILE_SIZE; d++) {
                    o_acc[d] *= rescale;
                }

                float d_ij = 0.0f;
                for (int k = 0; k < TILE_SIZE && kv_start + k < seq_len; k++) {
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
    }

    // Normalizar e escrever
    if (qm_start + ty < seq_len) {
        int out_offset = (batch_idx * H + head_idx) * S * D + (qm_start + ty) * D;
        float inv_d = 1.0f / (d_i + EPSILON);

        for (int d = tx; d < D; d += TILE_SIZE) {
            O[out_offset + d] = o_acc[d] * inv_d;
        }
    }
}

// ============================================================================
// FASE 4: KERNEL AUXILIAR - BLOCK TABLE COPY
// ============================================================================

/**
 * Kernel para copiar block table para a GPU.
 */
__kernel void cl_copy_block_table(
    __global const int* src,
    __global int* dst,
    int size
) {
    int idx = get_global_id(0);
    if (idx < size) {
        dst[idx] = src[idx];
    }
}

/**
 * Kernel para inicializar block table.
 */
__kernel void cl_init_block_table(
    __global int* block_table,
    int value,
    int size
) {
    int idx = get_global_id(0);
    if (idx < size) {
        block_table[idx] = value;
    }
}
