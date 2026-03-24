/**
 * =============================================================================
 * ACTIVATION_CHECKPOINT.CPP - Activation Checkpointing para Economia de Memória
 * =============================================================================
 *
 * Implementação do sistema de checkpointing de activations.
 *
 * Author: Inference PIO Team
 * Date: 2026-03-06
 * =============================================================================
 */

#include "activation_checkpoint.h"
#include "tensor.h"
#include <cstring>
#include <unordered_map>
#include <string>
#include <mutex>
#include <vector>

/* ============================================================================
 * INTERNAL STRUCTURES
 * ============================================================================ */

/**
 * Checkpoint entry.
 */
struct CheckpointEntry {
    std::string name;
    float* data;
    std::vector<int> shape;
    size_t size;
    size_t memory_bytes;
    bool is_released;  // true se memória foi liberada
};

/**
 * Activation Checkpoint implementation.
 */
struct ActivationCheckpoint {
    std::unordered_map<std::string, CheckpointEntry> checkpoints;
    CheckpointStats stats;
    std::mutex mtx;

    ActivationCheckpoint() {
        std::memset(&stats, 0, sizeof(CheckpointStats));
    }
};

/* ============================================================================
 * HELPER FUNCTIONS
 * ============================================================================ */

/**
 * Copy tensor data.
 */
static Tensor* copy_tensor(Tensor* src) {
    if (!src) {
        return nullptr;
    }

    Tensor* dst = create_tensor(src->shape, src->ndim, src->device_id);
    if (!dst) {
        return nullptr;
    }

    std::memcpy(dst->data, src->data, src->size * sizeof(float));
    return dst;
}

/* ============================================================================
 * CORE API IMPLEMENTATION
 * ============================================================================ */

EXPORT ActivationCheckpoint* activation_checkpoint_create(void) {
    return new ActivationCheckpoint();
}

EXPORT void activation_checkpoint_destroy(ActivationCheckpoint* checkpoint) {
    if (!checkpoint) {
        return;
    }

    std::lock_guard<std::mutex> lock(checkpoint->mtx);

    // Free all checkpoint data
    for (auto& pair : checkpoint->checkpoints) {
        if (pair.second.data) {
            std::free(pair.second.data);
        }
    }

    delete checkpoint;
}

EXPORT int activation_checkpoint_save(
    ActivationCheckpoint* checkpoint,
    const char* name,
    Tensor* activation
) {
    if (!checkpoint || !name || !activation) {
        return -1;
    }

    std::lock_guard<std::mutex> lock(checkpoint->mtx);

    size_t bytes = activation->size * sizeof(float);

    // Check if checkpoint already exists
    auto it = checkpoint->checkpoints.find(name);
    if (it != checkpoint->checkpoints.end()) {
        // Free existing data if not released
        if (!it->second.is_released && it->second.data) {
            checkpoint->stats.total_memory_bytes -= it->second.memory_bytes;
            std::free(it->second.data);
        }
    }

    // Allocate and copy data
    float* data = (float*)std::malloc(bytes);
    if (!data) {
        return -1;
    }

    std::memcpy(data, activation->data, bytes);

    // Create or update entry
    CheckpointEntry entry;
    entry.name = std::string(name);
    entry.data = data;
    entry.shape = std::vector<int>(activation->shape, activation->shape + activation->ndim);
    entry.size = activation->size;
    entry.memory_bytes = bytes;
    entry.is_released = false;

    if (it != checkpoint->checkpoints.end()) {
        it->second = entry;
    } else {
        checkpoint->checkpoints[name] = entry;
        checkpoint->stats.total_checkpoints++;
    }

    // Update statistics
    checkpoint->stats.total_saves++;
    checkpoint->stats.active_checkpoints++;
    checkpoint->stats.total_memory_bytes += bytes;

    return 0;
}

EXPORT Tensor* activation_checkpoint_get(
    ActivationCheckpoint* checkpoint,
    const char* name
) {
    if (!checkpoint || !name) {
        return nullptr;
    }

    std::lock_guard<std::mutex> lock(checkpoint->mtx);

    auto it = checkpoint->checkpoints.find(name);
    if (it == checkpoint->checkpoints.end()) {
        checkpoint->stats.cache_misses++;
        checkpoint->stats.total_gets++;
        return nullptr;  // Not found
    }

    checkpoint->stats.total_gets++;

    CheckpointEntry& entry = it->second;

    if (entry.is_released) {
        checkpoint->stats.cache_misses++;
        return nullptr;  // Released - caller must recompute
    }

    checkpoint->stats.cache_hits++;

    // Return a copy of the tensor
    Tensor* result = create_tensor(
        const_cast<int*>(entry.shape.data()),
        static_cast<int>(entry.shape.size()),
        -1  // CPU
    );

    if (!result) {
        return nullptr;
    }

    std::memcpy(result->data, entry.data, entry.memory_bytes);
    return result;
}

EXPORT int activation_checkpoint_release(
    ActivationCheckpoint* checkpoint,
    const char* name
) {
    if (!checkpoint || !name) {
        return -1;
    }

    std::lock_guard<std::mutex> lock(checkpoint->mtx);

    auto it = checkpoint->checkpoints.find(name);
    if (it == checkpoint->checkpoints.end()) {
        return -1;  // Not found
    }

    CheckpointEntry& entry = it->second;

    if (!entry.is_released) {
        // Free data
        if (entry.data) {
            std::free(entry.data);
            entry.data = nullptr;
            checkpoint->stats.total_memory_bytes -= entry.memory_bytes;
        }
        entry.is_released = true;
        checkpoint->stats.active_checkpoints--;
        checkpoint->stats.released_checkpoints++;
    }

    checkpoint->stats.total_releases++;

    return 0;
}

EXPORT bool activation_checkpoint_exists(
    ActivationCheckpoint* checkpoint,
    const char* name
) {
    if (!checkpoint || !name) {
        return false;
    }

    std::lock_guard<std::mutex> lock(checkpoint->mtx);

    auto it = checkpoint->checkpoints.find(name);
    if (it == checkpoint->checkpoints.end()) {
        return false;
    }

    return !it->second.is_released;
}

EXPORT Tensor* activation_checkpoint_forward(
    ActivationCheckpoint* checkpoint,
    ForwardFunction forward_fn,
    void* user_data,
    Tensor* input,
    const char* name,
    bool should_save
) {
    if (!checkpoint || !forward_fn || !input || !name) {
        return nullptr;
    }

    // Check if checkpoint exists and is active
    if (should_save) {
        std::lock_guard<std::mutex> lock(checkpoint->mtx);

        auto it = checkpoint->checkpoints.find(name);
        if (it != checkpoint->checkpoints.end() && !it->second.is_released) {
            // Return copy from checkpoint
            checkpoint->stats.cache_hits++;
            checkpoint->stats.total_gets++;

            Tensor* result = create_tensor(
                const_cast<int*>(it->second.shape.data()),
                static_cast<int>(it->second.shape.size()),
                -1  // CPU
            );

            if (!result) {
                return nullptr;
            }

            std::memcpy(result->data, it->second.data, it->second.memory_bytes);
            return result;
        }
    }

    // Execute forward function
    Tensor* output = forward_fn(user_data, input);
    if (!output) {
        return nullptr;
    }

    // Save to checkpoint if requested
    if (should_save) {
        // Need to release lock before calling save (which also acquires lock)
        checkpoint->mtx.unlock();
        
        int result = activation_checkpoint_save(checkpoint, name, output);
        
        checkpoint->mtx.lock();
        
        if (result != 0) {
            // Save failed, but we still return the output
        }
    }

    return output;
}

EXPORT CheckpointStats activation_checkpoint_get_stats(ActivationCheckpoint* checkpoint) {
    if (!checkpoint) {
        CheckpointStats empty;
        std::memset(&empty, 0, sizeof(CheckpointStats));
        return empty;
    }

    std::lock_guard<std::mutex> lock(checkpoint->mtx);
    return checkpoint->stats;
}

EXPORT void activation_checkpoint_clear(ActivationCheckpoint* checkpoint) {
    if (!checkpoint) {
        return;
    }

    std::lock_guard<std::mutex> lock(checkpoint->mtx);

    for (auto& pair : checkpoint->checkpoints) {
        if (pair.second.data) {
            std::free(pair.second.data);
        }
    }

    checkpoint->checkpoints.clear();
    checkpoint->stats.total_memory_bytes = 0;
    checkpoint->stats.active_checkpoints = 0;
    checkpoint->stats.released_checkpoints = 0;
}

EXPORT size_t activation_checkpoint_get_memory_usage(ActivationCheckpoint* checkpoint) {
    if (!checkpoint) {
        return 0;
    }

    std::lock_guard<std::mutex> lock(checkpoint->mtx);
    return checkpoint->stats.total_memory_bytes;
}

EXPORT size_t activation_checkpoint_get_count(ActivationCheckpoint* checkpoint) {
    if (!checkpoint) {
        return 0;
    }

    std::lock_guard<std::mutex> lock(checkpoint->mtx);
    return checkpoint->stats.active_checkpoints;
}
