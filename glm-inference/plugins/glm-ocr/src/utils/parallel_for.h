#ifndef PARALLEL_FOR_H
#define PARALLEL_FOR_H

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Generic parallel for loop wrapper (DRY: used by all parallelizable loops).
 * Automatically uses OpenMP when available, falls back to sequential.
 * 
 * Usage:
 *   parallel_for(0, seq_len, 12, process_token, context);
 */

#ifdef _OPENMP
#include <omp.h>
#endif

/**
 * Task function type: processes range [start, end)
 */
typedef void (*parallel_task_fn)(void* context, int start, int end);

/**
 * Execute parallel for loop.
 * 
 * @param start Start index (inclusive)
 * @param end End index (exclusive)
 * @param chunk_size Chunk size for dynamic scheduling
 * @param task Task function to call for each chunk
 * @param context User context passed to task
 */
static inline void parallel_for(int start, int end, int chunk_size, parallel_task_fn task, void* context) {
#ifdef _OPENMP
    int i;
    #pragma omp parallel for private(i) schedule(dynamic, chunk_size)
#endif
    for (i = start; i < end; i += chunk_size) {
        int chunk_end = (i + chunk_size < end) ? i + chunk_size : end;
        task(context, i, chunk_end);
    }
}

/**
 * Simple parallel for with per-iteration callback.
 */
typedef void (*parallel_iter_fn)(void* context, int index);

static inline void parallel_for_each(int start, int end, parallel_iter_fn task, void* context) {
#ifdef _OPENMP
    int i;
    #pragma omp parallel for schedule(dynamic, 16)
#endif
    for (i = start; i < end; i++) {
        task(context, i);
    }
}

#ifdef __cplusplus
}
#endif

#endif // PARALLEL_FOR_H
