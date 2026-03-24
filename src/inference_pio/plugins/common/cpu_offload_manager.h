/**
 * =============================================================================
 * CPU_OFFLOAD_MANAGER.H - Gerenciamento de Memória CPU↔GPU
 * =============================================================================
 *
 * Gerenciador de offloading de tensores entre GPU e CPU.
 * Implementa cache LRU para tensores na CPU e estatísticas de transferência.
 *
 * Features:
 * - Transferência GPU→CPU e CPU→GPU
 * - LRU cache para tensores na CPU
 * - Limite configurável de memória CPU
 * - Estatísticas de transferências
 *
 * Usage Example:
 * @code
 * // Criar gerenciador com 4GB de memória CPU máxima
 * CpuOffloadManager manager(4096 * 1024 * 1024);
 *
 * // Offload de tensor da GPU para CPU
 * Tensor* gpu_tensor = create_tensor(shape, 2, 0);  // GPU 0
 * Tensor* cpu_tensor = create_tensor(shape, 2, -1); // CPU
 * manager.offload_to_cpu(gpu_tensor, cpu_tensor);
 *
 * // Carregar de volta para GPU
 * manager.load_to_gpu(cpu_tensor, gpu_tensor);
 *
 * // Obter estatísticas
 * OffloadStats stats = manager.get_stats();
 * printf("Total transfers: %zu\n", stats.total_transfers);
 * @endcode
 *
 * Thread Safety:
 * - Todas as funções são thread-safe
 * - Usa mutex para proteger operações no cache
 *
 * Author: Inference PIO Team
 * Date: 2026-03-06
 * =============================================================================
 */

#ifndef INFERENCE_PIO_CPU_OFFLOAD_MANAGER_H
#define INFERENCE_PIO_CPU_OFFLOAD_MANAGER_H

#ifdef _WIN32
  #define EXPORT __declspec(dllexport)
#else
  #define EXPORT __attribute__((visibility("default")))
#endif

#include "tensor.h"
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * FORWARD DECLARATIONS
 * ============================================================================ */

/**
 * Opaque handle for CpuOffloadManager.
 */
typedef struct CpuOffloadManager CpuOffloadManager;

/**
 * Opaque handle for TensorCache (LRU cache).
 */
typedef struct TensorCache TensorCache;

/* ============================================================================
 * STATISTICS STRUCTURES
 * ============================================================================ */

/**
 * Offload statistics.
 *
 * Estatísticas de transferências GPU↔CPU.
 */
typedef struct {
    size_t total_transfers;      /**< Número total de transferências */
    size_t gpu_to_cpu_count;     /**< Transferências GPU→CPU */
    size_t cpu_to_gpu_count;     /**< Transferências CPU→GPU */
    size_t total_bytes_transferred; /**< Total de bytes transferidos */
    size_t cache_hits;           /**< Cache hits no LRU */
    size_t cache_misses;         /**< Cache misses no LRU */
    size_t current_cpu_memory;   /**< Memória CPU atual em uso */
    size_t max_cpu_memory;       /**< Memória CPU máxima configurada */
    size_t cache_evictions;      /**< Número de evicções do cache */
    double avg_transfer_time_ms; /**< Tempo médio de transferência (ms) */
} OffloadStats;

/* ============================================================================
 * CORE API
 * ============================================================================ */

/**
 * Create CPU Offload Manager.
 *
 * @form max_cpu_memory_bytes Memória CPU máxima em bytes
 * @return Handle do gerenciador ou NULL em caso de erro
 *
 * @note O caller é responsável por chamar cpu_offload_manager_destroy()
 */
EXPORT CpuOffloadManager* cpu_offload_manager_create(size_t max_cpu_memory_bytes);

/**
 * Destroy CPU Offload Manager.
 *
 * @form manager Handle do gerenciador
 *
 * @note Libera todos os recursos associados
 */
EXPORT void cpu_offload_manager_destroy(CpuOffloadManager* manager);

/**
 * Offload tensor from GPU to CPU.
 *
 * Copia dados do tensor GPU para tensor CPU.
 *
 * @form manager Handle do gerenciador
 * @form gpu_tensor Tensor na GPU (device_id >= 0)
 * @form cpu_tensor Tensor na CPU (device_id = -1)
 * @return 0 em sucesso, -1 em erro
 *
 * @note gpu_tensor e cpu_tensor devem ter o mesmo shape
 * @note Usa cudaMemcpyAsync para transferência assíncrona
 */
EXPORT int cpu_offload_manager_offload_to_cpu(
    CpuOffloadManager* manager,
    Tensor* gpu_tensor,
    Tensor* cpu_tensor
);

/**
 * Load tensor from CPU to GPU.
 *
 * Copia dados do tensor CPU para tensor GPU.
 *
 * @form manager Handle do gerenciador
 * @form cpu_tensor Tensor na CPU (device_id = -1)
 * @form gpu_tensor Tensor na GPU (device_id >= 0)
 * @return 0 em sucesso, -1 em erro
 *
 * @note cpu_tensor e gpu_tensor devem ter o mesmo shape
 */
EXPORT int cpu_offload_manager_load_to_gpu(
    CpuOffloadManager* manager,
    Tensor* cpu_tensor,
    Tensor* gpu_tensor
);

/**
 * Offload tensor to CPU cache.
 *
 * Cria uma cópia do tensor no cache LRU da CPU.
 *
 * @form manager Handle do gerenciador
 * @form gpu_tensor Tensor na GPU para offload
 * @param tensor_id ID único para identificar o tensor no cache
 * @return 0 em sucesso, -1 em erro
 *
 * @note Se o cache estiver cheio, tensores menos usados são evictados
 */
EXPORT int cpu_offload_manager_cache_tensor(
    CpuOffloadManager* manager,
    Tensor* gpu_tensor,
    const char* tensor_id
);

/**
 * Load tensor from CPU cache to GPU.
 *
 * Recupera tensor do cache LRU e copia para GPU.
 *
 * @form manager Handle do gerenciador
 * @form gpu_tensor Tensor GPU destino
 * @param tensor_id ID do tensor no cache
 * @return 0 em sucesso, -1 em erro (tensor não encontrado)
 *
 * @note Se tensor não estiver no cache, retorna -1
 */
EXPORT int cpu_offload_manager_load_from_cache(
    CpuOffloadManager* manager,
    Tensor* gpu_tensor,
    const char* tensor_id
);

/**
 * Check if tensor is in cache.
 *
 * @form manager Handle do gerenciador
 * @param tensor_id ID do tensor para verificar
 * @return true se tensor está no cache, false caso contrário
 */
EXPORT bool cpu_offload_manager_is_cached(
    CpuOffloadManager* manager,
    const char* tensor_id
);

/**
 * Remove tensor from cache.
 *
 * @form manager Handle do gerenciador
 * @param tensor_id ID do tensor para remover
 * @return 0 em sucesso, -1 se tensor não encontrado
 */
EXPORT int cpu_offload_manager_remove_from_cache(
    CpuOffloadManager* manager,
    const char* tensor_id
);

/**
 * Clear entire cache.
 *
 * @form manager Handle do gerenciador
 *
 * @note Libera toda a memória do cache
 */
EXPORT void cpu_offload_manager_clear_cache(CpuOffloadManager* manager);

/**
 * Get offload statistics.
 *
 * @form manager Handle do gerenciador
 * @return Estrutura com estatísticas
 */
EXPORT OffloadStats cpu_offload_manager_get_stats(CpuOffloadManager* manager);

/**
 * Set maximum CPU memory.
 *
 * @form manager Handle do gerenciador
 * @param max_memory_bytes Nova memória máxima em bytes
 *
 * @note Se menor que uso atual, pode triggerar evicções
 */
EXPORT void cpu_offload_manager_set_max_memory(
    CpuOffloadManager* manager,
    size_t max_memory_bytes
);

/**
 * Get current CPU memory usage.
 *
 * @form manager Handle do gerenciador
 * @return Memória CPU atual em bytes
 */
EXPORT size_t cpu_offload_manager_get_current_memory(CpuOffloadManager* manager);

/**
 * Get cache size (number of tensors).
 *
 * @form manager Handle do gerenciador
 * @return Número de tensores no cache
 */
EXPORT size_t cpu_offload_manager_get_cache_size(CpuOffloadManager* manager);

#ifdef __cplusplus
}
#endif

#endif /* INFERENCE_PIO_CPU_OFFLOAD_MANAGER_H */
