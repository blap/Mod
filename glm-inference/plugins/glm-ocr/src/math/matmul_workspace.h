#ifndef MATMUL_WORKSPACE_H
#define MATMUL_WORKSPACE_H

#include "../core/bfloat16.h"
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Pre-allocated workspace for matmul operations.
 * Eliminates malloc/free overhead in the hot path (DRY: used by all matmul variants).
 * 
 * Usage:
 *   1. Create once: ws = matmul_workspace_create(max_M, max_N, max_K);
 *   2. Reset each iteration: matmul_workspace_reset(ws);
 *   3. Use buffers: ws->A_block, ws->B_block, ws->C_block
 *   4. Free at end: matmul_workspace_free(ws);
 */

typedef struct {
    float* A_block;  // [max_M * max_K]
    float* B_block;  // [max_K * max_N]
    float* C_block;  // [max_M * max_N]
    size_t max_M;
    size_t max_N;
    size_t max_K;
    size_t total_bytes;
} MatmulWorkspace;

/**
 * Create workspace with pre-allocated buffers (call ONCE at init).
 */
static inline MatmulWorkspace* matmul_workspace_create(size_t max_M, size_t max_N, size_t max_K) {
    MatmulWorkspace* ws = (MatmulWorkspace*)malloc(sizeof(MatmulWorkspace));
    if (!ws) return NULL;
    
    ws->max_M = max_M;
    ws->max_N = max_N;
    ws->max_K = max_K;
    
    ws->A_block = (float*)malloc(max_M * max_K * sizeof(float));
    ws->B_block = (float*)malloc(max_K * max_N * sizeof(float));
    ws->C_block = (float*)malloc(max_M * max_N * sizeof(float));
    
    ws->total_bytes = (max_M * max_K + max_K * max_N + max_M * max_N) * sizeof(float) + sizeof(MatmulWorkspace);
    
    if (!ws->A_block || !ws->B_block || !ws->C_block) {
        free(ws->A_block); free(ws->B_block); free(ws->C_block);
        free(ws);
        return NULL;
    }
    
    return ws;
}

/**
 * Reset workspace for next iteration (zero C_block only).
 * Much faster than reallocating.
 */
static inline void matmul_workspace_reset(MatmulWorkspace* ws) {
    if (!ws) return;
    memset(ws->C_block, 0, ws->max_M * ws->max_N * sizeof(float));
}

/**
 * Free workspace buffers.
 */
static inline void matmul_workspace_free(MatmulWorkspace* ws) {
    if (!ws) return;
    free(ws->A_block);
    free(ws->B_block);
    free(ws->C_block);
    free(ws);
}

#ifdef __cplusplus
}
#endif

#endif // MATMUL_WORKSPACE_H
