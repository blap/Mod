/**
 * =============================================================================
 * DELTANET RECURRENCE - OPENCL KERNELS
 * =============================================================================
 *
 * Implementação 100% código próprio do algoritmo DeltaNet para OpenCL.
 *
 * DeltaNet é um mecanismo de atenção linear que:
 * - Usa recorrência para computação eficiente O(S) em vez de O(S²)
 * - Mantém um estado recorrente que acumula informações ao longo do tempo
 * - Usa beta para controlar o esquecimento do estado
 *
 * Kernels implementados:
 * 1. cl_deltanet_recurrence() - Recorrência DeltaNet padrão
 * 2. cl_deltanet_recurrence_parallel() - Versão paralela otimizada
 * 3. cl_deltanet_state_update() - Atualização de estado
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
#define MAX_HEAD_DIM 256

// ============================================================================
// FASE 1: DELTANET RECURRENCE - KERNEL PRINCIPAL
// ============================================================================

/**
 * Kernel DeltaNet recurrence.
 *
 * Estratégia:
 * - Cada work-group processa um (batch, head)
 * - Recorrência ao longo da sequência
 * - Estado mantido em local memory
 * - Beta controla o fator de esquecimento
 *
 * Equação de recorrência:
 *   state[t] = beta[t] * state[t-1] + k[t] * v[t]^T
 *   out[t] = q[t]^T @ state[t]
 *
 * @param x Input features [B, S, D] (usado como query)
 * @param k Keys [B, S, D]
 * @param v Values [B, S, D]
 * @param beta Fator de esquecimento [B, S, H]
 * @param state Estado recorrente [B, H, D, D]
 * @param out Output [B, S, D]
 * @param B Número de samples no batch
 * @param S Comprimento da sequência
 * @param D Dimensão das features
 */
__kernel void cl_deltanet_recurrence(
    __global const float* x,
    __global const float* k,
    __global const float* v,
    __global const float* beta,
    __global float* state,
    __global float* out,
    int B, int S, int D
) {
    int batch_idx = get_group_id(1);
    int seq_idx = get_group_id(0);

    if (batch_idx >= B || seq_idx >= S) return;

    int tx = get_local_id(0);
    int ty = get_local_id(1);

    // Calcular offset base
    int base_offset = batch_idx * S * D;
    int seq_offset = base_offset + seq_idx * D;

    // Carregar x, k, v para este timestep
    float x_val[MAX_HEAD_DIM];
    float k_val[MAX_HEAD_DIM];
    float v_val[MAX_HEAD_DIM];

    for (int d = tx; d < D; d += TILE_SIZE) {
        x_val[d] = x[seq_offset + d];
        k_val[d] = k[seq_offset + d];
        v_val[d] = v[seq_offset + d];
    }

    barrier(CLK_LOCAL_MEM_FENCE);

    // Processar recorrência para cada dimensão
    // Nota: Em OpenCL, cada work-item processa uma dimensão
    for (int d_out = ty; d_out < D; d_out += TILE_SIZE) {
        float sum = 0.0f;

        // Recorrência ao longo da sequência
        for (int t = 0; t <= seq_idx; t++) {
            int t_offset = base_offset + t * D;

            // Obter beta para este timestep
            float b = beta[t_offset + d_out];

            // Calcular produto k[t] * v[t]
            float kv_product = 0.0f;
            for (int d = 0; d < D; d++) {
                kv_product += k[t_offset + d] * v[t_offset + d];
            }

            // Acumular com decaimento beta
            if (t == seq_idx) {
                // Timestep atual: contribui diretamente
                for (int d = 0; d < D; d++) {
                    sum += x[seq_offset + d] * k[t_offset + d] * v[t_offset + d_out];
                }
            } else {
                // Timesteps anteriores: contribuem com decaimento
                float decay = 1.0f;
                for (int i = t + 1; i <= seq_idx; i++) {
                    decay *= beta[base_offset + i * D + d_out];
                }

                for (int d = 0; d < D; d++) {
                    sum += decay * x[t_offset + d] * k[t_offset + d] * v[t_offset + d_out];
                }
            }
        }

        out[seq_offset + d_out] = sum;
    }
}

// ============================================================================
// FASE 2: DELTANET RECURRENCE PARALELA OTIMIZADA
// ============================================================================

/**
 * Kernel DeltaNet recurrence paralela otimizada.
 *
 * Esta versão usa parallel scan para computar a recorrência
 * de forma mais eficiente em GPU.
 *
 * @param x Input features
 * @param k Keys
 * @param v Values
 * @param beta Fator de esquecimento
 * @param state Estado recorrente
 * @param out Output
 * @param B, S, D Dimensões
 */
__kernel void cl_deltanet_recurrence_parallel(
    __global const float* x,
    __global const float* k,
    __global const float* v,
    __global const float* beta,
    __global float* state,
    __global float* out,
    int B, int S, int D
) {
    int batch_idx = get_group_id(2);
    int head_idx = get_group_id(1);
    int d_out = get_group_id(0);

    if (batch_idx >= B || d_out >= D) return;

    int tx = get_local_id(0);

    __local float shared_beta[BLOCK_SIZE];
    __local float shared_kv[BLOCK_SIZE];

    // Processar sequência em tiles
    int num_tiles = (S + TILE_SIZE - 1) / TILE_SIZE;

    for (int tile_idx = 0; tile_idx < num_tiles; tile_idx++) {
        int tile_start = tile_idx * TILE_SIZE;
        int tile_end = min(tile_start + TILE_SIZE, S);

        // Carregar beta e k*v para este tile
        for (int t = tile_start + tx; t < tile_end; t += TILE_SIZE) {
            int offset = (batch_idx * S + t) * D;
            shared_beta[t - tile_start] = beta[offset + d_out];
            shared_kv[t - tile_start] = k[offset + d_out] * v[offset + d_out];
        }

        barrier(CLK_LOCAL_MEM_FENCE);

        // Parallel scan para computar prefix products de beta
        for (int stride = 1; stride < TILE_SIZE; stride *= 2) {
            int idx = (tx + 1) * stride * 2 - 1;
            if (idx < TILE_SIZE && tile_start + idx < S) {
                int prev_idx = idx - stride;
                if (prev_idx >= 0 && tile_start + prev_idx < S) {
                    shared_beta[idx] *= shared_beta[prev_idx];
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }

        // Computar output para este tile
        for (int t = tile_start + tx; t < tile_end; t += TILE_SIZE) {
            int offset = (batch_idx * S + t) * D;
            float result = 0.0f;

            // Somar contribuições de timesteps anteriores
            for (int t_prev = 0; t_prev <= t; t_prev++) {
                int prev_offset = (batch_idx * S + t_prev) * D;

                // Calcular decay de t_prev+1 até t
                float decay = 1.0f;
                if (t_prev < t) {
                    // Usar beta acumulado do scan
                    int beta_idx_t = t - tile_start;
                    int beta_idx_prev = t_prev - tile_start;

                    if (t_prev >= tile_start) {
                        // Mesmo tile: usar shared memory
                        decay = shared_beta[beta_idx_t] / shared_beta[beta_idx_prev];
                    } else {
                        // Tile diferente: computar diretamente
                        for (int i = t_prev + 1; i <= t; i++) {
                            decay *= beta[(batch_idx * S + i) * D + d_out];
                        }
                    }
                }

                result += decay * x[prev_offset + d_out] * shared_kv[t_prev - tile_start];
            }

            out[offset + d_out] = result;
        }

        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

// ============================================================================
// FASE 3: DELTANET STATE UPDATE
// ============================================================================

/**
 * Kernel para atualizar o estado recorrente.
 *
 * @param k Keys [B, S, D]
 * @param v Values [B, S, D]
 * @param beta Fator de esquecimento [B, S]
 * @param state Estado recorrente [B, D, D]
 * @param B, S, D Dimensões
 */
__kernel void cl_deltanet_state_update(
    __global const float* k,
    __global const float* v,
    __global const float* beta,
    __global float* state,
    int B, int S, int D
) {
    int batch_idx = get_group_id(2);
    int i = get_group_id(1);
    int j = get_group_id(0);

    if (batch_idx >= B || i >= D || j >= D) return;

    int tx = get_local_id(0);

    float state_update = 0.0f;

    // Somar contribuições de todos os timesteps
    for (int t = tx; t < S; t += TILE_SIZE) {
        int offset = (batch_idx * S + t) * D;
        float b = beta[offset];

        // Calcular contribuição: beta^t * k[i] * v[j]
        float contribution = k[offset + i] * v[offset + j];

        // Aplicar decaimento acumulado
        float decay = 1.0f;
        for (int t2 = 0; t2 < t; t2++) {
            decay *= beta[(batch_idx * S + t2) * D + i];
        }

        state_update += decay * contribution;
    }

    // Redução em local memory seria necessária para versão completa
    // Por enquanto, cada work-item escreve sua contribuição
    // Uma implementação completa usaria atomicAdd ou redução

    // Atualizar estado (versão simplificada)
    if (tx == 0) {
        int state_offset = batch_idx * D * D + i * D + j;
        state[state_offset] = state_update;
    }
}

// ============================================================================
// FASE 4: DELTANET FORWARD PASS COMPLETO
// ============================================================================

/**
 * Kernel DeltaNet forward pass completo.
 *
 * Combina recorrência e output em um único kernel.
 *
 * @param q Queries [B, S, D]
 * @param k Keys [B, S, D]
 * @param v Values [B, S, D]
 * @param beta Fator de esquecimento [B, S]
 * @param out Output [B, S, D]
 * @param B, S, D Dimensões
 */
__kernel void cl_deltanet_forward(
    __global const float* q,
    __global const float* k,
    __global const float* v,
    __global const float* beta,
    __global float* out,
    int B, int S, int D
) {
    int batch_idx = get_group_id(2);
    int seq_idx = get_group_id(1);
    int d_out = get_group_id(0);

    if (batch_idx >= B || seq_idx >= S || d_out >= D) return;

    int base_offset = (batch_idx * S + seq_idx) * D;

    float result = 0.0f;

    // Recorrência: somar contribuições de todos os timesteps anteriores
    for (int t = 0; t <= seq_idx; t++) {
        int t_offset = (batch_idx * S + t) * D;

        // Calcular decay de t+1 até seq_idx
        float decay = 1.0f;
        for (int i = t + 1; i <= seq_idx; i++) {
            decay *= beta[(batch_idx * S + i) * D];
        }

        // Calcular produto k[t] · v[t]
        float kv = 0.0f;
        for (int d = 0; d < D; d++) {
            kv += k[t_offset + d] * v[t_offset + d];
        }

        // Contribuição: decay * q[seq] · k[t] * v[t][d_out]
        float qk = 0.0f;
        for (int d = 0; d < D; d++) {
            qk += q[base_offset + d] * k[t_offset + d];
        }

        result += decay * qk * v[t_offset + d_out];
    }

    out[base_offset + d_out] = result;
}

// ============================================================================
// FASE 5: DELTANET CUMULATIVE SUM
// ============================================================================

/**
 * Kernel para cumulative sum (prefix sum) usado no DeltaNet.
 *
 * @param input Input array
 * @param output Output array (prefix sums)
 * @param size Tamanho do array
 */
__kernel void cl_cumsum(
    __global const float* input,
    __global float* output,
    int size
) {
    int block_idx = get_group_id(0);
    int tx = get_local_id(0);
    int lid = get_local_size(0);

    __local float shared[BLOCK_SIZE];

    int base = block_idx * BLOCK_SIZE;
    int idx = base + tx;

    // Carregar dados
    if (idx < size) {
        shared[tx] = input[idx];
    } else {
        shared[tx] = 0.0f;
    }

    barrier(CLK_LOCAL_MEM_FENCE);

    // Parallel scan (Blelloch)
    // Upsweep phase
    for (int stride = 1; stride < BLOCK_SIZE; stride *= 2) {
        int index = (tx + 1) * stride * 2 - 1;
        if (index < BLOCK_SIZE) {
            shared[index] += shared[index - stride];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // Downsweep phase
    if (BLOCK_SIZE > 0) {
        shared[BLOCK_SIZE - 1] = 0.0f;
    }

    for (int stride = BLOCK_SIZE / 2; stride > 0; stride /= 2) {
        int index = (tx + 1) * stride * 2 - 1;
        if (index < BLOCK_SIZE) {
            float temp = shared[index];
            shared[index] += shared[index - stride];
            shared[index - stride] = temp;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // Escrever output
    if (idx < size) {
        output[idx] = shared[tx];
    }
}

// ============================================================================
// FASE 6: KERNEL AUXILIAR - STATE INIT
// ============================================================================

/**
 * Kernel para inicializar o estado recorrente.
 */
__kernel void cl_init_state(
    __global float* state,
    float value,
    int size
) {
    int idx = get_global_id(0);
    if (idx < size) {
        state[idx] = value;
    }
}

/**
 * Kernel para zerar o estado recorrente.
 */
__kernel void cl_zero_state(
    __global float* state,
    int size
) {
    int idx = get_global_id(0);
    if (idx < size) {
        state[idx] = 0.0f;
    }
}

/**
 * Kernel para copiar estado.
 */
__kernel void cl_copy_state(
    __global const float* src,
    __global float* dst,
    int size
) {
    int idx = get_global_id(0);
    if (idx < size) {
        dst[idx] = src[idx];
    }
}
