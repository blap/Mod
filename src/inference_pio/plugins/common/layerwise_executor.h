/**
 * =============================================================================
 * LAYERWISE_EXECUTOR.H - Execução Layer-by-Layer para Economia de Memória
 * =============================================================================
 *
 * Executor que processa modelos camada por camada, carregando/descarregando
 * pesos do disco conforme necessário para minimizar uso de memória.
 *
 * Features:
 * - Executar forward de uma única camada
 * - Carregar camada do disco (mmap)
 * - Salvar camada em disco
 * - Executar forward completo (layer-by-layer)
 * - Gerenciamento de cache de camadas
 *
 * Usage Example:
 * @code
 * // Criar executor com diretório de cache
 * LayerwiseExecutor* executor = layerwise_executor_create("./layer_cache");
 *
 * // Carregar camada do disco
 * LayerConfig* config = layer_config_create();
 * layer_config_set_weights(config, weight_data, bias_data);
 * layerwise_executor_load_layer(executor, 0, config);
 *
 * // Executar forward de uma camada
 * Tensor* input = create_tensor(shape, 2, -1);
 * Tensor* output = layerwise_executor_execute_layer(executor, 0, input, config);
 *
 * // Executar forward completo
 * Tensor* final_output = layerwise_executor_execute_layerwise(
 *     executor,
 *     input_ids,
 *     layers,
 *     num_layers
 * );
 *
 * layerwise_executor_destroy(executor);
 * @endcode
 *
 * Memory Strategy:
 * - Mantém apenas 1-2 camadas na memória por vez
 * - Usa memory-mapped files para carregar pesos
 * - Pré-carrega próxima camada enquanto processa atual (async prefetch)
 *
 * Thread Safety:
 * - Todas as funções são thread-safe
 * - Usa mutex para proteger operações no cache
 *
 * Author: Inference PIO Team
 * Date: 2026-03-06
 * =============================================================================
 */

#ifndef INFERENCE_PIO_LAYERWISE_EXECUTOR_H
#define INFERENCE_PIO_LAYERWISE_EXECUTOR_H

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
 * Opaque handle for LayerwiseExecutor.
 */
typedef struct LayerwiseExecutor LayerwiseExecutor;

/**
 * Opaque handle for LayerConfig.
 */
typedef struct LayerConfig LayerConfig;

/**
 * Layer function pointer type.
 *
 * @form user_data Dados do usuário (pesos da camada, etc.)
 * @form input Tensor de entrada
 * @return Tensor de saída
 */
typedef Tensor* (*LayerFunction)(void* user_data, Tensor* input);

/**
 * Async prefetch configuration.
 */
typedef struct {
    int prefetch_buffer_size;      /**< Número de camadas para pré-carregar */
    int prefetch_ahead;            /**< Quantas camadas à frente pré-carregar */
    bool use_async_prefetch;       /**< Habilitar prefetch assíncrono */
    size_t max_prefetch_memory;    /**< Memória máxima para buffer de prefetch */
} AsyncPrefetchConfig;

/**
 * Executor statistics.
 */
typedef struct {
    size_t total_layers_executed;    /**< Total de camadas executadas */
    size_t cache_hits;               /**< Camadas encontradas no cache */
    size_t cache_misses;             /**< Camadas não encontradas no cache */
    size_t disk_loads;               /**< Carregamentos do disco */
    size_t disk_saves;               /**< Salvamentos em disco */
    size_t current_cached_layers;    /**< Camadas atualmente em cache */
    size_t total_memory_bytes;       /**< Memória total usada pelo cache */
    double avg_layer_time_ms;        /**< Tempo médio por camada (ms) */
    
    /* Prefetch statistics */
    size_t prefetch_hits;            /**< Prefetches bem-sucedidos */
    size_t prefetch_misses;          /**< Prefetches falhos */
    size_t prefetch_active;          /**< Prefetch atualmente ativo */
    double avg_prefetch_time_ms;     /**< Tempo médio de prefetch (ms) */
} ExecutorStats;

/* ============================================================================
 * LAYER CONFIG API
 * ============================================================================ */

/**
 * Create layer configuration.
 *
 * @return Handle da configuração ou NULL em caso de erro
 */
EXPORT LayerConfig* layer_config_create(void);

/**
 * Destroy layer configuration.
 *
 * @form config Handle da configuração
 */
EXPORT void layer_config_destroy(LayerConfig* config);

/**
 * Set layer weights.
 *
 * @form config Handle da configuração
 * @param weight_data Dados dos pesos (serão copiados)
 * @param weight_shape Shape dos pesos
 * @param weight_ndim Número de dimensões dos pesos
 * @param bias_data Dados do bias (pode ser NULL)
 * @param bias_size Tamanho do bias
 * @return 0 em sucesso, -1 em erro
 */
EXPORT int layer_config_set_weights(
    LayerConfig* config,
    float* weight_data,
    int* weight_shape,
    int weight_ndim,
    float* bias_data,
    int bias_size
);

/**
 * Set layer function.
 *
 * @form config Handle da configuração
 * @form fn Função da camada
 * @param user_data Dados do usuário para a função
 * @return 0 em sucesso, -1 em erro
 */
EXPORT int layer_config_set_function(
    LayerConfig* config,
    LayerFunction fn,
    void* user_data
);

/**
 * Set layer index.
 *
 * @form config Handle da configuração
 * @param layer_idx Índice da camada
 */
EXPORT void layer_config_set_index(LayerConfig* config, int layer_idx);

/**
 * Get layer index.
 *
 * @form config Handle da configuração
 * @return Índice da camada
 */
EXPORT int layer_config_get_index(LayerConfig* config);

/* ============================================================================
 * CORE API
 * ============================================================================ */

/**
 * Create Layerwise Executor.
 *
 * @param cache_directory Diretório para cache de camadas
 * @return Handle do executor ou NULL em caso de erro
 */
EXPORT LayerwiseExecutor* layerwise_executor_create(const char* cache_directory);

/**
 * Destroy Layerwise Executor.
 *
 * @form executor Handle do executor
 */
EXPORT void layerwise_executor_destroy(LayerwiseExecutor* executor);

/**
 * Execute single layer forward.
 *
 * @form executor Handle do executor
 * @param layer_idx Índice da camada
 * @form input Tensor de entrada
 * @form config Configuração da camada
 * @return Tensor de saída
 */
EXPORT Tensor* layerwise_executor_execute_layer(
    LayerwiseExecutor* executor,
    int layer_idx,
    Tensor* input,
    LayerConfig* config
);

/**
 * Load layer from disk.
 *
 * Carrega pesos da camada do disco usando memory-mapped files.
 *
 * @form executor Handle do executor
 * @param layer_idx Índice da camada
 * @form config Configuração para receber os pesos
 * @return 0 em sucesso, -1 em erro
 */
EXPORT int layerwise_executor_load_layer_from_disk(
    LayerwiseExecutor* executor,
    int layer_idx,
    LayerConfig* config
);

/**
 * Save layer to disk.
 *
 * Salva pesos da camada em disco.
 *
 * @form executor Handle do executor
 * @param layer_idx Índice da camada
 * @form config Configuração com pesos para salvar
 * @return 0 em sucesso, -1 em erro
 */
EXPORT int layerwise_executor_save_layer_to_disk(
    LayerwiseExecutor* executor,
    int layer_idx,
    LayerConfig* config
);

/**
 * Execute layerwise forward (complete model).
 *
 * Executa forward camada por camada, carregando/descarregando conforme necessário.
 *
 * @form executor Handle do executor
 * @form input_ids Tensor de entrada (input IDs)
 * @form layers Array de configurações de camada
 * @param num_layers Número de camadas
 * @return Tensor de saída (logits)
 */
EXPORT Tensor* layerwise_executor_execute_layerwise(
    LayerwiseExecutor* executor,
    Tensor* input_ids,
    LayerConfig** layers,
    int num_layers
);

/**
 * Check if layer is cached.
 *
 * @form executor Handle do executor
 * @param layer_idx Índice da camada
 * @return true se camada está em cache
 */
EXPORT bool layerwise_executor_is_layer_cached(
    LayerwiseExecutor* executor,
    int layer_idx
);

/**
 * Evict layer from cache.
 *
 * @form executor Handle do executor
 * @param layer_idx Índice da camada
 * @return 0 em sucesso, -1 se não encontrada
 */
EXPORT int layerwise_executor_evict_layer(
    LayerwiseExecutor* executor,
    int layer_idx
);

/**
 * Clear entire cache.
 *
 * @form executor Handle do executor
 */
EXPORT void layerwise_executor_clear_cache(LayerwiseExecutor* executor);

/**
 * Get executor statistics.
 *
 * @form executor Handle do executor
 * @return Estrutura com estatísticas
 */
EXPORT ExecutorStats layerwise_executor_get_stats(LayerwiseExecutor* executor);

/**
 * Set maximum cached layers.
 *
 * @form executor Handle do executor
 * @param max_layers Número máximo de camadas em cache
 */
EXPORT void layerwise_executor_set_max_cached_layers(
    LayerwiseExecutor* executor,
    int max_layers
);

/**
 * Prefetch next layer (async).
 *
 * Pré-carrega próxima camada em background.
 *
 * @form executor Handle do executor
 * @param layer_idx Índice da camada para pré-carregar
 * @return 0 em sucesso, -1 em erro
 */
EXPORT int layerwise_executor_prefetch_layer(
    LayerwiseExecutor* executor,
    int layer_idx
);

/* ============================================================================
 * ASYNC PREFETCH API
 * ============================================================================ */

/**
 * Start async prefetch thread.
 *
 * Inicia thread em background para pré-carregar camadas.
 *
 * @form executor Handle do executor
 * @param config Configuração de prefetch
 * @return 0 em sucesso, -1 em erro
 */
EXPORT int layerwise_executor_start_async_prefetch(
    LayerwiseExecutor* executor,
    AsyncPrefetchConfig* config
);

/**
 * Stop async prefetch thread.
 *
 * Para thread de prefetch e limpa buffer.
 *
 * @form executor Handle do executor
 * @return 0 em sucesso, -1 em erro
 */
EXPORT int layerwise_executor_stop_async_prefetch(LayerwiseExecutor* executor);

/**
 * Set prefetch buffer size.
 *
 * Configura número máximo de camadas no buffer de prefetch.
 *
 * @form executor Handle do executor
 * @param buffer_size Número de camadas no buffer
 */
EXPORT void layerwise_executor_set_prefetch_buffer_size(
    LayerwiseExecutor* executor,
    int buffer_size
);

/**
 * Get prefetch statistics.
 *
 * Obtém estatísticas de prefetch.
 *
 * @form executor Handle do executor
 * @return Estrutura com estatísticas de prefetch
 */
EXPORT ExecutorStats layerwise_executor_get_prefetch_stats(LayerwiseExecutor* executor);

/**
 * Check if layer is in prefetch buffer.
 *
 * Verifica se camada está no buffer de prefetch.
 *
 * @form executor Handle do executor
 * @param layer_idx Índice da camada
 * @return true se camada está no buffer de prefetch
 */
EXPORT bool layerwise_executor_is_layer_in_prefetch_buffer(
    LayerwiseExecutor* executor,
    int layer_idx
);

/**
 * Get optimal cache directory (SSD detection).
 *
 * Detecta automaticamente melhor diretório de cache baseado em tipo de disco.
 *
 * @param buffer Buffer para receber caminho (mínimo 260 caracteres)
 * @param buffer_size Tamanho do buffer
 * @return 0 em sucesso, -1 em erro
 */
EXPORT int layerwise_executor_get_optimal_cache_dir(char* buffer, int buffer_size);

#ifdef __cplusplus
}
#endif

#endif /* INFERENCE_PIO_LAYERWISE_EXECUTOR_H */
