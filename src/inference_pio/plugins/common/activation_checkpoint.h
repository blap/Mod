/**
 * =============================================================================
 * ACTIVATION_CHECKPOINT.H - Activation Checkpointing para Economia de Memória
 * =============================================================================
 *
 * Sistema de checkpointing de activations para reduzir uso de memória
 * durante treinamento/inferência de modelos grandes.
 *
 * Features:
 * - Salvar activations intermediárias
 * - Recuperar activations do checkpoint
 * - Liberar checkpoints para liberar memória
 * - Forward com checkpointing automático (recomputa se necessário)
 *
 * Usage Example:
 * @code
 * // Criar checkpoint
 * ActivationCheckpoint* checkpoint = activation_checkpoint_create();
 *
 * // Salvar activation
 * Tensor* activation = create_tensor(shape, 2, -1);
 * activation_checkpoint_save(checkpoint, "layer_0_output", activation);
 *
 * // Liberar memória (mas manter referência)
 * activation_checkpoint_release(checkpoint, "layer_0_output");
 *
 * // Recuperar (ou recomputar se necessário)
 * Tensor* recovered = activation_checkpoint_get(checkpoint, "layer_0_output");
 *
 * // Forward com checkpointing
 * Tensor* output = activation_checkpoint_forward(
 *     checkpoint,
 *     my_forward_fn,
 *     input,
 *     "my_layer"
 * );
 *
 * activation_checkpoint_destroy(checkpoint);
 * @endcode
 *
 * Memory Strategy:
 * - Checkpoints são armazenados em memória RAM
 * - Quando liberado, os dados são marcados como "released" mas metadados persistem
 * - Se tentar recuperar checkpoint released, retorna NULL (caller deve recomputar)
 *
 * Thread Safety:
 * - Todas as funções são thread-safe
 * - Usa mutex para proteger operações no cache
 *
 * Author: Inference PIO Team
 * Date: 2026-03-06
 * =============================================================================
 */

#ifndef INFERENCE_PIO_ACTIVATION_CHECKPOINT_H
#define INFERENCE_PIO_ACTIVATION_CHECKPOINT_H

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
 * Opaque handle for ActivationCheckpoint.
 */
typedef struct ActivationCheckpoint ActivationCheckpoint;

/**
 * Function pointer type for forward functions.
 *
 * @form user_data Dados do usuário passados para a função
 * @form input Tensor de entrada
 * @return Tensor de saída (deve ser alocado pela função)
 */
typedef Tensor* (*ForwardFunction)(void* user_data, Tensor* input);

/**
 * Checkpoint statistics.
 */
typedef struct {
    size_t total_checkpoints;     /**< Número total de checkpoints criados */
    size_t active_checkpoints;    /**< Checkpoints atualmente ativos (não released) */
    size_t released_checkpoints;  /**< Checkpoints released */
    size_t total_saves;           /**< Total de operações de save */
    size_t total_gets;            /**< Total de operações de get */
    size_t total_releases;        /**< Total de operações de release */
    size_t cache_hits;            /**< Gets que encontraram checkpoint ativo */
    size_t cache_misses;          /**< Gets que encontraram checkpoint released */
    size_t total_memory_bytes;    /**< Memória total usada pelos checkpoints */
} CheckpointStats;

/* ============================================================================
 * CORE API
 * ============================================================================ */

/**
 * Create Activation Checkpoint manager.
 *
 * @return Handle do gerenciador ou NULL em caso de erro
 */
EXPORT ActivationCheckpoint* activation_checkpoint_create(void);

/**
 * Destroy Activation Checkpoint manager.
 *
 * @form checkpoint Handle do gerenciador
 *
 * @note Libera todos os checkpoints e recursos associados
 */
EXPORT void activation_checkpoint_destroy(ActivationCheckpoint* checkpoint);

/**
 * Save activation to checkpoint.
 *
 * Salva uma cópia do tensor no checkpoint.
 *
 * @form checkpoint Handle do gerenciador
 * @param name Nome único para identificar o checkpoint
 * @form activation Tensor para salvar (será copiado internamente)
 * @return 0 em sucesso, -1 em erro
 *
 * @note Se name já existe, o checkpoint anterior é sobrescrito
 * @note O tensor é copiado internamente, caller pode liberar activation após chamada
 */
EXPORT int activation_checkpoint_save(
    ActivationCheckpoint* checkpoint,
    const char* name,
    Tensor* activation
);

/**
 * Get activation from checkpoint.
 *
 * Recupera tensor do checkpoint.
 *
 * @form checkpoint Handle do gerenciador
 * @param name Nome do checkpoint
 * @return Tensor do checkpoint, ou NULL se não encontrado/released
 *
 * @note Tensor retornado é uma cópia, caller deve liberar após uso
 * @note Retorna NULL se checkpoint foi released
 */
EXPORT Tensor* activation_checkpoint_get(
    ActivationCheckpoint* checkpoint,
    const char* name
);

/**
 * Release checkpoint memory.
 *
 * Libera memória do checkpoint mas mantém metadados.
 *
 * @form checkpoint Handle do gerenciador
 * @param name Nome do checkpoint para liberar
 * @return 0 em sucesso, -1 se não encontrado
 *
 * @note Após release, get_activation() retornará NULL
 * @note Útil para liberar memória durante backward pass
 */
EXPORT int activation_checkpoint_release(
    ActivationCheckpoint* checkpoint,
    const char* name
);

/**
 * Check if checkpoint exists and is active.
 *
 * @form checkpoint Handle do gerenciador
 * @param name Nome do checkpoint
 * @return true se checkpoint existe e não foi released
 */
EXPORT bool activation_checkpoint_exists(
    ActivationCheckpoint* checkpoint,
    const char* name
);

/**
 * Checkpointed forward pass.
 *
 * Executa forward e salva activation automaticamente.
 * Se checkpoint já existe e está ativo, retorna do checkpoint.
 *
 * @form checkpoint Handle do gerenciador
 * @form forward_fn Função de forward a ser executada
 * @form user_data Dados do usuário para forward_fn
 * @form input Tensor de entrada
 * @param name Nome do checkpoint
 * @param should_save Se true, salva resultado no checkpoint
 * @return Tensor de saída
 *
 * @note Se should_save=false, apenas executa forward sem checkpointing
 * @note Se checkpoint já existe e está ativo, retorna cópia do checkpoint
 */
EXPORT Tensor* activation_checkpoint_forward(
    ActivationCheckpoint* checkpoint,
    ForwardFunction forward_fn,
    void* user_data,
    Tensor* input,
    const char* name,
    bool should_save
);

/**
 * Get checkpoint statistics.
 *
 * @form checkpoint Handle do gerenciador
 * @return Estrutura com estatísticas
 */
EXPORT CheckpointStats activation_checkpoint_get_stats(ActivationCheckpoint* checkpoint);

/**
 * Clear all checkpoints.
 *
 * @form checkpoint Handle do gerenciador
 *
 * @note Libera toda a memória de todos os checkpoints
 */
EXPORT void activation_checkpoint_clear(ActivationCheckpoint* checkpoint);

/**
 * Get total memory used by checkpoints.
 *
 * @form checkpoint Handle do gerenciador
 * @return Memória total em bytes
 */
EXPORT size_t activation_checkpoint_get_memory_usage(ActivationCheckpoint* checkpoint);

/**
 * Get number of active checkpoints.
 *
 * @form checkpoint Handle do gerenciador
 * @return Número de checkpoints ativos (não released)
 */
EXPORT size_t activation_checkpoint_get_count(ActivationCheckpoint* checkpoint);

#ifdef __cplusplus
}
#endif

#endif /* INFERENCE_PIO_ACTIVATION_CHECKPOINT_H */
