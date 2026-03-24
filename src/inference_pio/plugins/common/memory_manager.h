/**
 * =============================================================================
 * MEMORY_MANAGER.H - Gerenciamento Dinâmico de Memória
 * =============================================================================
 *
 * Gerenciador dinâmico de memória com monitoramento de pressão,
 * alocação com prioridade e liberação automática sob pressão.
 *
 * Features:
 * - Verificar pressão de memória (NORMAL, HIGH, CRITICAL, SEVERE)
 * - Alocar tensor com gerenciamento automático
 * - Liberar tensor com atualização de estatísticas
 * - Configurar limites de RAM e GPU
 * - Obter estatísticas detalhadas de uso
 *
 * Usage Example:
 * @code
 * // Criar gerenciador com 8GB RAM e 4GB GPU
 * DynamicMemoryManager* manager = memory_manager_create(
 *     8192 * 1024 * 1024,  // 8GB RAM
 *     4096 * 1024 * 1024   // 4GB GPU
 * );
 *
 * // Verificar pressão de memória
 * MemoryPressure pressure = memory_manager_check_pressure(manager);
 *
 * if (pressure == MEMORY_PRESSURE_CRITICAL) {
 *     // Liberar tensores de baixa prioridade
 *     memory_manager_free_low_priority(manager);
 * }
 *
 * // Alocar tensor com prioridade
 * Tensor* tensor = memory_manager_allocate_tensor(
 *     manager,
 *     shape,
 *     ndim,
 *     ALLOCATION_PRIORITY_NORMAL
 * );
 *
 * // Obter estatísticas
 * MemoryStats stats = memory_manager_get_stats(manager);
 * printf("RAM usage: %zu / %zu bytes\n", stats.ram_used, stats.ram_max);
 *
 * memory_manager_destroy(manager);
 * @endcode
 *
 * Memory Pressure Levels:
 * - NORMAL:   < 80% usage
 * - HIGH:     80-90% usage
 * - CRITICAL: 90-95% usage
 * - SEVERE:   > 95% usage
 *
 * Allocation Priorities:
 * - LOW:      Primeiro a ser liberado sob pressão
 * - NORMAL:   Prioridade padrão
 * - HIGH:     Só liberado sob pressão severa
 * - CRITICAL: Nunca liberado automaticamente
 *
 * Thread Safety:
 * - Todas as funções são thread-safe
 * - Usa mutex para proteger operações
 *
 * Author: Inference PIO Team
 * Date: 2026-03-06
 * =============================================================================
 */

#ifndef INFERENCE_PIO_MEMORY_MANAGER_H
#define INFERENCE_PIO_MEMORY_MANAGER_H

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
 * ENUMS AND STRUCTURES
 * ============================================================================ */

/**
 * Memory pressure levels.
 */
typedef enum {
    MEMORY_PRESSURE_NORMAL = 0,    /**< < 80% usage */
    MEMORY_PRESSURE_HIGH = 1,      /**< 80-90% usage */
    MEMORY_PRESSURE_CRITICAL = 2,  /**< 90-95% usage */
    MEMORY_PRESSURE_SEVERE = 3     /**< > 95% usage */
} MemoryPressure;

/**
 * Allocation priority levels.
 */
typedef enum {
    ALLOCATION_PRIORITY_LOW = 0,       /**< Primeiro a ser liberado */
    ALLOCATION_PRIORITY_NORMAL = 1,    /**< Prioridade padrão */
    ALLOCATION_PRIORITY_HIGH = 2,      /**< Só liberado sob pressão severa */
    ALLOCATION_PRIORITY_CRITICAL = 3   /**< Nunca liberado automaticamente */
} AllocationPriority;

/**
 * Memory statistics.
 */
typedef struct {
    // RAM
    size_t ram_used;           /**< RAM atualmente em uso */
    size_t ram_max;            /**< RAM máxima configurada */
    size_t ram_total;          /**< RAM total do sistema */
    size_t ram_available;      /**< RAM disponível no sistema */
    double ram_usage_percent;  /**< Porcentagem de uso de RAM */

    // GPU
    size_t gpu_used;           /**< GPU memory em uso */
    size_t gpu_max;            /**< GPU memory máxima configurada */
    size_t gpu_total;          /**< GPU memory total */
    double gpu_usage_percent;  /**< Porcentagem de uso de GPU */

    // Allocations
    size_t total_allocations;  /**< Total de alocações */
    size_t active_allocations; /**< Alocações ativas */
    size_t total_frees;        /**< Total de liberações */
    size_t evictions;          /**< Evicções por pressão */

    // Pressure
    MemoryPressure current_pressure;  /**< Pressão atual */
    size_t peak_ram_usage;            /**< Pico de uso de RAM */
    size_t peak_gpu_usage;            /**< Pico de uso de GPU */
} MemoryStats;

/**
 * Tensor allocation info.
 */
typedef struct {
    Tensor* tensor;
    size_t memory_bytes;
    AllocationPriority priority;
    uint64_t allocation_time;
    bool is_locked;  // true se não pode ser liberado
} TensorInfo;

/* ============================================================================
 * FORWARD DECLARATIONS
 * ============================================================================ */

/**
 * Opaque handle for DynamicMemoryManager.
 */
typedef struct DynamicMemoryManager DynamicMemoryManager;

/* ============================================================================
 * CORE API
 * ============================================================================ */

/**
 * Create Dynamic Memory Manager.
 *
 * @param max_ram_bytes Memória RAM máxima em bytes
 * @param max_gpu_bytes Memória GPU máxima em bytes
 * @return Handle do gerenciador ou NULL em caso de erro
 */
EXPORT DynamicMemoryManager* memory_manager_create(
    size_t max_ram_bytes,
    size_t max_gpu_bytes
);

/**
 * Destroy Dynamic Memory Manager.
 *
 * @form manager Handle do gerenciador
 *
 * @note Libera todos os recursos e tensores gerenciados
 */
EXPORT void memory_manager_destroy(DynamicMemoryManager* manager);

/**
 * Check memory pressure.
 *
 * @form manager Handle do gerenciador
 * @return Nível de pressão de memória
 */
EXPORT MemoryPressure memory_manager_check_pressure(DynamicMemoryManager* manager);

/**
 * Allocate tensor with priority.
 *
 * @form manager Handle do gerenciador
 * @form shape Array com dimensões do tensor
 * @param ndim Número de dimensões
 * @param priority Prioridade de alocação
 * @param device_id Device para alocação (-1=CPU, >=0=GPU)
 * @return Tensor alocado ou NULL em caso de erro
 *
 * @note Se memória insuficiente, tenta liberar tensores de baixa prioridade
 */
EXPORT Tensor* memory_manager_allocate_tensor(
    DynamicMemoryManager* manager,
    int* shape,
    int ndim,
    AllocationPriority priority,
    int device_id
);

/**
 * Free tensor.
 *
 * @form manager Handle do gerenciador
 * @form tensor Tensor para liberar
 * @return 0 em sucesso, -1 em erro
 */
EXPORT int memory_manager_free_tensor(
    DynamicMemoryManager* manager,
    Tensor* tensor
);

/**
 * Set memory limits.
 *
 * @form manager Handle do gerenciador
 * @param max_ram_bytes Nova memória RAM máxima em bytes
 * @param max_gpu_bytes Nova memória GPU máxima em bytes
 */
EXPORT void memory_manager_set_limits(
    DynamicMemoryManager* manager,
    size_t max_ram_bytes,
    size_t max_gpu_bytes
);

/**
 * Get memory statistics.
 *
 * @form manager Handle do gerenciador
 * @return Estrutura com estatísticas
 */
EXPORT MemoryStats memory_manager_get_stats(DynamicMemoryManager* manager);

/**
 * Free low priority tensors.
 *
 * Libera tensores de baixa prioridade para aliviar pressão de memória.
 *
 * @form manager Handle do gerenciador
 * @param target_bytes Bytes para liberar (0 = liberar o máximo possível)
 * @return Número de tensores liberados
 */
EXPORT size_t memory_manager_free_low_priority(
    DynamicMemoryManager* manager,
    size_t target_bytes
);

/**
 * Lock tensor (prevent automatic freeing).
 *
 * @form manager Handle do gerenciador
 * @form tensor Tensor para bloquear
 * @return 0 em sucesso, -1 em erro
 */
EXPORT int memory_manager_lock_tensor(
    DynamicMemoryManager* manager,
    Tensor* tensor
);

/**
 * Unlock tensor.
 *
 * @form manager Handle do gerenciador
 * @form tensor Tensor para desbloquear
 * @return 0 em sucesso, -1 em erro
 */
EXPORT int memory_manager_unlock_tensor(
    DynamicMemoryManager* manager,
    Tensor* tensor
);

/**
 * Get system RAM info.
 *
 * @param total_bytes Ponteiro para RAM total (pode ser NULL)
 * @param available_bytes Ponteiro para RAM disponível (pode ser NULL)
 * @return 0 em sucesso, -1 em erro
 */
EXPORT int memory_manager_get_system_ram(
    size_t* total_bytes,
    size_t* available_bytes
);

/**
 * Get current RAM usage.
 *
 * @form manager Handle do gerenciador
 * @return Bytes de RAM atualmente em uso
 */
EXPORT size_t memory_manager_get_ram_usage(DynamicMemoryManager* manager);

/**
 * Get current GPU usage.
 *
 * @form manager Handle do gerenciador
 * @return Bytes de GPU atualmente em uso
 */
EXPORT size_t memory_manager_get_gpu_usage(DynamicMemoryManager* manager);

/**
 * Get number of active allocations.
 *
 * @form manager Handle do gerenciador
 * @return Número de alocações ativas
 */
EXPORT size_t memory_manager_get_allocation_count(DynamicMemoryManager* manager);

/**
 * Clear all allocations.
 *
 * @form manager Handle do gerenciador
 *
 * @note Libera todos os tensores gerenciados (exceto locked)
 */
EXPORT void memory_manager_clear(DynamicMemoryManager* manager);

/**
 * Auto-configure memory limits based on hardware.
 *
 * Detecta hardware disponível e configura limites ótimos automaticamente.
 *
 * @form manager Handle do gerenciador
 */
EXPORT void memory_manager_auto_configure(DynamicMemoryManager* manager);

/**
 * Calculate optimal cache size.
 *
 * Calcula tamanho ótimo de cache baseado em memória disponível.
 *
 * @form manager Handle do gerenciador
 * @return Tamanho ótimo de cache em bytes
 */
EXPORT size_t memory_manager_calculate_optimal_cache_size(DynamicMemoryManager* manager);

#ifdef __cplusplus
}
#endif

#endif /* INFERENCE_PIO_MEMORY_MANAGER_H */
