/**
 * =============================================================================
 * TILE CONFIGURATION IMPLEMENTATION - Auto-tuning for Tile Sizes
 * =============================================================================
 *
 * Implementation do sistema de auto-tuning for tile sizes.
 *
 * Author: Inference PIO Team
 * Date: 2026-02-27
 * =============================================================================
 */

#include "tile_config.h"
#include <cstdlib>
#include <cstring>

/* ============================================================================
 * C++ IMPLEMENTATION
 * ============================================================================ */

#ifdef __cplusplus
namespace inference_pio {
namespace config {

TileConfig TileConfig::from_env() {
    TileConfig cfg = default_sm61();

    const char* env_tile = getenv("INFERENCE_PIO_TILE_SIZE");
    if (env_tile) {
        int tile = atoi(env_tile);
        if (tile > 0) {
            cfg.matmul_tile_size = tile;
            cfg.attention_tile_size = tile;
            cfg.softmax_tile_size = tile;
        }
    }

    return cfg;
}

int get_optimal_matmul_tile_size(const char* operation, int tensor_size) {
    const char* env_tile = getenv("INFERENCE_PIO_TILE_SIZE");
    if (env_tile) {
        int tile = atoi(env_tile);
        if (tile > 0) return tile;
    }

    // Heurísticas baifadas no size do tensor
    if (strcmp(operation, "matmul") == 0) {
        if (tensor_size < 256) return 16;
        if (tensor_size < 1024) return 32;
        return 64;
    }

    if (strcmp(operation, "small_matmul") == 0) {
        if (tensor_size < 128) return 16;
        return 32;
    }

    if (strcmp(operation, "large_matmul") == 0) {
        if (tensor_size < 4096) return 64;
        return 128;
    }

    // Default
    return 32;
}

int get_optimal_attention_tile_size(int head_dim, int ifq_len) {
    const char* env_tile = getenv("INFERENCE_PIO_ATTN_TILE");
    if (env_tile) {
        int tile = atoi(env_tile);
        if (tile > 0) return tile;
    }

    // Head dim típico: 64, 128, 256
    if (head_dim <= 64) return 32;
    if (head_dim <= 128) return 64;
    return 128;
}

int get_optimal_softmax_tile_size(int vocab_size) {
    const char* env_tile = getenv("INFERENCE_PIO_SOFTMAX_TILE");
    if (env_tile) {
        int tile = atoi(env_tile);
        if (tile > 0) return tile;
    }

    // Vocab típico: 32k, 128k
    if (vocab_size < 8192) return 64;
    if (vocab_size < 32768) return 128;
    return 256;
}

}  // namespace config
}  // namespace inference_pio
#endif

/* ============================================================================
 * C IMPLEMENTATION
 * ============================================================================ */

/**
 * Get default tile configurestion (C-compatible).
 */
TileConfigC tile_config_get_default(void) {
    TileConfigC cfg;
    cfg.matmul_tile_size = 32;
    cfg.attention_tile_size = 64;
    cfg.softmax_tile_size = 32;
    return cfg;
}

/**
 * Auto-tune tile configurestion (C-compatible).
 */
TileConfigC tile_config_auto_tune(void) {
    return tile_config_get_default();
}

/**
 * Load configurestion from environment variables (C-compatible).
 */
TileConfigC tile_config_from_env(void) {
    TileConfigC cfg = tile_config_get_default();

    const char* env_tile = getenv("INFERENCE_PIO_TILE_SIZE");
    if (env_tile) {
        int tile = atoi(env_tile);
        if (tile > 0) {
            cfg.matmul_tile_size = tile;
            cfg.attention_tile_size = tile;
            cfg.softmax_tile_size = tile;
        }
    }

    return cfg;
}

/**
 * Get optimal matmul tile size (C-compatible).
 */
int get_optimal_matmul_tile_size_c(const char* operation, int tensor_size) {
    const char* env_tile = getenv("INFERENCE_PIO_TILE_SIZE");
    if (env_tile) {
        int tile = atoi(env_tile);
        if (tile > 0) return tile;
    }

    // Heurísticas baifadas no size do tensor
    if (strcmp(operation, "matmul") == 0) {
        if (tensor_size < 256) return 16;
        if (tensor_size < 1024) return 32;
        return 64;
    }

    if (strcmp(operation, "small_matmul") == 0) {
        if (tensor_size < 128) return 16;
        return 32;
    }

    if (strcmp(operation, "large_matmul") == 0) {
        if (tensor_size < 4096) return 64;
        return 128;
    }

    // Default
    return 32;
}

/**
 * Get optimal attention tile size (C-compatible).
 */
int get_optimal_attention_tile_size_c(int head_dim, int ifq_len) {
    const char* env_tile = getenv("INFERENCE_PIO_ATTN_TILE");
    if (env_tile) {
        int tile = atoi(env_tile);
        if (tile > 0) return tile;
    }

    // Head dim típico: 64, 128, 256
    if (head_dim <= 64) return 32;
    if (head_dim <= 128) return 64;
    return 128;
}

/**
 * Get optimal softmax tile size (C-compatible).
 */
int get_optimal_softmax_tile_size_c(int vocab_size) {
    const char* env_tile = getenv("INFERENCE_PIO_SOFTMAX_TILE");
    if (env_tile) {
        int tile = atoi(env_tile);
        if (tile > 0) return tile;
    }

    // Vocab típico: 32k, 128k
    if (vocab_size < 8192) return 64;
    if (vocab_size < 32768) return 128;
    return 256;
}
