1:/**
11: * - Tiled algorithm para reduzir acessos à memória global
21: *
31: * =============================================================================
41:
51: * - Cada thread block processa uma query tile
61: * @param K Matriz Key [batch, heads, seq_len, head_dim]
71:__global__ void flash_attention_v1_kernel(
81:    float scale
91:    // Offset base para este (batch, head)
101:    float* Q_tile = shared_mem;
111:    float m_i = FA_NEG_INF;  // Max score acumulado
121:    __syncthreads();
131:        // Carregar tile de Q da memória global para shared memory
141:        // Carregar tile de V da memória global para shared memory
151:            int q_idx = qm_start + ty;
161:
171:                // Acumular weighted values
181:        }
191:            O[base_offset + (qm_start + ty) * head_dim + d] = O_tile[ty * head_dim + d] * inv_d;
201:/* ============================================================================
211: * @param O Matriz de saída [batch, heads, seq_len, head_dim] (pre-allocated)
221:    const float* Q,
231:) {
241:                         "Invalid dimension", cudaErrorInvalidValue);
251:    // Configurar dimensões do grid e block
261:    int device = 0;
271:                return -1;
281:    // Verificar erro de lançamento
291:
301:    int num_heads,
311:}
