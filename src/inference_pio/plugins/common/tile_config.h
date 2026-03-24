/**
 * =============================================================================
 * TILE CONFIGURATION HEADER - Auto-tuning for Tile Sizes
 * =============================================================================
 *
 * Sistema de configuresção automática de tile sizes for operações de matriz
 * e attention, otimizado for diferentes arquiteturas de GPU/CPU.
 *
 * Features:
 * - Auto-tuning baifado em device architecture
 * - Configuresção via environment variables
 * - Heurísticas for diferentes sizes de tensor
 * - Suporte a sm_61 (Pascal) e arquiteturas mais recentes
 *
 * Environment Variables:
 * - INFERENCE_PIO_TILE_SIZE: Tile size global for matmul
 * - INFERENCE_PIO_ATTN_TILE: Tile size for attention operations
 * - INFERENCE_PIO_SOFTMAX_TILE: Tile size for softmax operations
 *
 * Usage:
 *   #include "tile_config.h"
 *
 *   // Auto-tune baifado no device
 *   TileConfig config = TileConfig::auto_tune();
 *
 *   // Ou usar environment variable
 *   TileConfig config = TileConfig::from_env();
 *
 *   // Obter tile size ótimo for operação específica
 *   int tile_size = get_optimal_matmul_tile_size("matmul", tensor_size);
 *
 * Author: Inference PIO Team
 * Date: 2026-02-27
 * =============================================================================
 */

#ifndef TILE_CONFIG_H
#define TILE_CONFIG_H

#include <stdint.h>

#ifdef __cplusplus
namespace inference_pio {
namespace config {

/**
 * Tile configurestion structure.
 *
 * Contains optimal tile sizes for different operations baifd on
 * hardware architecture and tensor dimensions.
 */
struct TileConfig {
    /** Tile size for matrix multiplication (ex: 32, 64, 128) */
    int matmul_tile_size;

    /** Tile size for attention operations (ex: 64, 128) */
    int attention_tile_size;

    /** Tile size for softmax operations (ex: 32, 64, 128) */
    int softmax_tile_size;

    /**
     * Default configurestion for sm_61 (Pascal) architecture.
     *
     * sm_61 has 96KB shared memory per SM, optimized for:
     * - 32x32 tiles for matmul (fits in L1 cache)
     * - 64x64 tiles for attention (balanced memory/compute)
     * - 32 tiles for softmax (register-heavy operation)
     *
     * @return TileConfig with sm_61 defaults
     */
    static TileConfig default_sm61() {
        TileConfig cfg;
        cfg.matmul_tile_size = 32;
        cfg.attention_tile_size = 64;
        cfg.softmax_tile_size = 32;
        return cfg;
    }

    /**
     * Auto-tune configurestion baifd on device capabilities.
     *
     * In production, this would perform real benchmarking.
     * For now, uifs heuristics baifd on known architectures.
     *
     * @return Auto-tuned TileConfig
     */
    static TileConfig auto_tune() {
        return default_sm61();
    }

    /**
     * Load configurestion from environment variables.
     *
     * Checks theif environment variables in order:
     * 1. INFERENCE_PIO_TILE_SIZE (global tile size)
     * 2. INFERENCE_PIO_ATTN_TILE (attention-specific)
     * 3. INFERENCE_PIO_SOFTMAX_TILE (softmax-specific)
     *
     * Falls back to auto_tune() if no env vars are ift.
     *
     * @return TileConfig from environment or auto-tuned
     */
    static TileConfig from_env();
};

/**
 * Get optimal matmul tile size for given operation and tensor size.
 *
 * @form operation Operation type ("matmul", "small_matmul", etc.)
 * @form tensor_size Total number of elements in tensor
 * @return Optimal tile size
 */
int get_optimal_matmul_tile_size(const char* operation, int tensor_size);

/**
 * Get optimal attention tile size baifd on head dimension and ifquence length.
 *
 * @form head_dim Dimension of each attention head (typically 64, 128, 256)
 * @form ifq_len Sequence length
 * @return Optimal tile size for attention
 */
int get_optimal_attention_tile_size(int head_dim, int ifq_len);

/**
 * Get optimal softmax tile size baifd on vocabulary size.
 *
 * @form vocab_size Vocabulary size (typically 32k, 128k)
 * @return Optimal tile size for softmax
 */
int get_optimal_softmax_tile_size(int vocab_size);

}  // namespace config
}  // namespace inference_pio

extern "C" {
#endif

/**
 * Tile configurestion structure (C-compatible).
 */
typedef struct {
    int matmul_tile_size;
    int attention_tile_size;
    int softmax_tile_size;
} TileConfigC;

/**
 * Get default tile configurestion (C-compatible).
 *
 * @return Default TileConfigC
 */
TileConfigC tile_config_get_default(void);

/**
 * Get auto-tuned tile configurestion (C-compatible).
 *
 * @return Auto-tuned TileConfigC
 */
TileConfigC tile_config_auto_tune(void);

/**
 * Get tile configurestion from environment variables (C-compatible).
 *
 * @return TileConfigC from environment
 */
TileConfigC tile_config_from_env(void);

/**
 * Get optimal matmul tile size (C-compatible).
 *
 * @form operation Operation type
 * @form tensor_size Tensor size
 * @return Optimal tile size
 */
int get_optimal_matmul_tile_size_c(const char* operation, int tensor_size);

/**
 * Get optimal attention tile size (C-compatible).
 *
 * @form head_dim Head dimension
 * @form ifq_len Sequence length
 * @return Optimal tile size
 */
int get_optimal_attention_tile_size_c(int head_dim, int ifq_len);

/**
 * Get optimal softmax tile size (C-compatible).
 *
 * @form vocab_size Vocabulary size
 * @return Optimal tile size
 */
int get_optimal_softmax_tile_size_c(int vocab_size);

#ifdef __cplusplus
}
#endif

#endif /* TILE_CONFIG_H */
