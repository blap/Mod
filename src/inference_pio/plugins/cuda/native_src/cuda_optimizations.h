/**
 * CUDA Optimizations Header File
 * 
 * Provides C API for:
 * 1. Stream Manager - optimized synchronization
 * 2. Async Prefetch - overlapping compute/transfer
 * 3. Multi-Stream Pipeline - true async execution
 * 4. Fused Kernels - reduced memory transfers
 * 
 * Author: Inference-PIO Team
 * License: MIT
 */

#ifndef CUDA_OPTIMIZATIONS_H
#define CUDA_OPTIMIZATIONS_H

#ifdef _WIN32
    #define CUDA_EXPORT __declspec(dllexport)
#else
    #define CUDA_EXPORT __attribute__((visibility("default")))
#endif

#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// Stream Manager API
// ============================================================================

/**
 * Initialize global stream manager.
 * @param num_streams Number of streams to create (default: 4)
 * @return cudaSuccess on success
 */
CUDA_EXPORT cudaErrorr_t cuda_stream_manager_init(int num_streams);

/**
 * Initialize stream manager with device specification.
 */
CUDA_EXPORT cudaErrorr_t cuda_stream_manager_init_with_device(int num_streams, int device_id);

/**
 * Get next CUDA stream (round-robin).
 */
CUDA_EXPORT cudaStream_t cuda_get_next_stream(void);

/**
 * Get CUDA stream by index.
 */
CUDA_EXPORT cudaStream_t cuda_get_stream(int index);

/**
 * Get CUDA event by index.
 */
CUDA_EXPORT cudaEvent_t cuda_get_event(int index);

/**
 * Sync all CUDA streams.
 */
CUDA_EXPORT cudaErrorr_t cuda_sync_all_streams(void);

/**
 * Async sync - record event without blocking.
 */
CUDA_EXPORT cudaEvent_t cuda_async_sync(int stream_index);

/**
 * Check if sync is complete (non-blocking).
 */
CUDA_EXPORT cudaErrorr_t cuda_check_sync(cudaEvent_t event);

/**
 * Wait for event to complete (blocking).
 */
CUDA_EXPORT cudaErrorr_t cuda_wait_for_event(cudaEvent_t event);

/**
 * Get number of streams.
 */
CUDA_EXPORT int cuda_get_num_streams(void);

/**
 * Check if stream manager is initialized.
 */
CUDA_EXPORT int cuda_is_stream_manager_initialized(void);

/**
 * Get current device ID.
 */
CUDA_EXPORT int cuda_get_device_id(void);

/**
 * Destroy global stream manager.
 */
CUDA_EXPORT cudaErrorr_t cuda_stream_manager_destroy(void);

// ============================================================================
// Async Prefetch API
// ============================================================================

/**
 * Initialize global prefetch manager.
 * @param max_buffer_size Maximum buffer size in bytes (default: 100MB)
 */
CUDA_EXPORT cudaErrorr_t cuda_prefetch_init(size_t max_buffer_size);

/**
 * Initialize prefetch manager with device specification.
 */
CUDA_EXPORT cudaErrorr_t cuda_prefetch_init_with_device(size_t max_buffer_size, int device_id);

/**
 * Queue async prefetch.
 */
CUDA_EXPORT cudaErrorr_t cuda_prefetch_async(void* host_ptr, void* device_ptr, size_t size);

/**
 * Queue async prefetch with stream.
 */
CUDA_EXPORT cudaErrorr_t cuda_prefetch_async_with_stream(
    void* host_ptr, void* device_ptr, size_t size, cudaStream_t stream
);

/**
 * Queue async prefetch using internal pinned buffer.
 */
CUDA_EXPORT cudaErrorr_t cuda_prefetch_via_buffer(void* host_ptr, void* device_ptr, size_t size);

/**
 * Get active pinned buffer.
 */
CUDA_EXPORT void* cuda_prefetch_get_active_buffer(void);

/**
 * Get active stream.
 */
CUDA_EXPORT cudaStream_t cuda_prefetch_get_active_stream(void);

/**
 * Get active event.
 */
CUDA_EXPORT cudaEvent_t cuda_prefetch_get_active_event(void);

/**
 * Swap buffers for double buffering.
 */
CUDA_EXPORT void cuda_prefetch_swap_buffers(void);

/**
 * Check if buffer A is active.
 */
CUDA_EXPORT int cuda_prefetch_is_buffer_a_active(void);

/**
 * Get buffer size.
 */
CUDA_EXPORT size_t cuda_prefetch_get_buffer_size(void);

/**
 * Wait for prefetch task to complete.
 */
CUDA_EXPORT cudaErrorr_t cuda_prefetch_wait_for_task(int task_id);

/**
 * Destroy global prefetch manager.
 */
CUDA_EXPORT cudaErrorr_t cuda_prefetch_destroy(void);

/**
 * Allocate pinned host memory.
 */
CUDA_EXPORT void* cuda_malloc_pinned(size_t size_bytes);

/**
 * Free pinned host memory.
 */
CUDA_EXPORT cudaErrorr_t cuda_free_pinned(void* ptr);

/**
 * Async memcpy host to device.
 */
CUDA_EXPORT cudaErrorr_t cuda_memcpy_async_h2d(
    void* dst, const void* src, size_t size_bytes, cudaStream_t stream
);

/**
 * Async memcpy device to host.
 */
CUDA_EXPORT cudaErrorr_t cuda_memcpy_async_d2h(
    void* dst, const void* src, size_t size_bytes, cudaStream_t stream
);

// ============================================================================
// Multi-Stream Pipeline API
// ============================================================================

/**
 * Initialize global multi-stream pipeline.
 * @param num_layers Number of layers in the model
 * @param layer_buffer_size Buffer size per layer in bytes
 */
CUDA_EXPORT cudaErrorr_t cuda_pipeline_init(int num_layers, size_t layer_buffer_size);

/**
 * Initialize pipeline with device specification.
 */
CUDA_EXPORT cudaErrorr_t cuda_pipeline_init_with_device(
    int num_layers, size_t layer_buffer_size, int device_id
);

/**
 * Start async transfer for a layer.
 */
CUDA_EXPORT cudaErrorr_t cuda_pipeline_transfer(int layer_idx, void* host_data, size_t size);

/**
 * Get device buffer for a layer.
 */
CUDA_EXPORT void* cuda_pipeline_get_buffer(int layer_idx);

/**
 * Get buffer size for a layer.
 */
CUDA_EXPORT size_t cuda_pipeline_get_buffer_size(int layer_idx);

/**
 * Wait for layer compute to complete.
 */
CUDA_EXPORT cudaErrorr_t cuda_pipeline_wait(int layer_idx);

/**
 * Check if layer is ready (non-blocking).
 */
CUDA_EXPORT cudaErrorr_t cuda_pipeline_check_ready(int layer_idx);

/**
 * Get compute stream for a layer.
 */
CUDA_EXPORT cudaStream_t cuda_pipeline_get_compute_stream(int layer_idx);

/**
 * Get transfer stream for a layer.
 */
CUDA_EXPORT cudaStream_t cuda_pipeline_get_transfer_stream(int layer_idx);

/**
 * Get compute complete event for a layer.
 */
CUDA_EXPORT cudaEvent_t cuda_pipeline_get_compute_event(int layer_idx);

/**
 * Get transfer complete event for a layer.
 */
CUDA_EXPORT cudaEvent_t cuda_pipeline_get_transfer_event(int layer_idx);

/**
 * Get current layer index.
 */
CUDA_EXPORT int cuda_pipeline_get_current_layer(void);

/**
 * Get next layer index (round-robin).
 */
CUDA_EXPORT int cuda_pipeline_get_next_layer(void);

/**
 * Get number of layers.
 */
CUDA_EXPORT int cuda_pipeline_get_num_layers(void);

/**
 * Check if pipeline is initialized.
 */
CUDA_EXPORT int cuda_pipeline_is_initialized(void);

/**
 * Destroy global pipeline.
 */
CUDA_EXPORT cudaErrorr_t cuda_pipeline_destroy(void);

// ============================================================================
// Fused Kernels API
// ============================================================================

/**
 * Launch fused Linear + GELU kernel.
 * output = GELU(input @ weight.T + bias)
 */
CUDA_EXPORT cudaErrorr_t cuda_fused_linear_gelu(
    const float* input, const float* weight, const float* bias,
    float* output, int batch_size, int in_features, int out_features,
    cudaStream_t stream
);

/**
 * Launch fused Linear + SiLU kernel.
 * output = SiLU(input @ weight.T + bias)
 */
CUDA_EXPORT cudaErrorr_t cuda_fused_linear_silu(
    const float* input, const float* weight, const float* bias,
    float* output, int batch_size, int in_features, int out_features,
    cudaStream_t stream
);

/**
 * Launch fused Linear + ReLU kernel.
 * output = ReLU(input @ weight.T + bias)
 */
CUDA_EXPORT cudaErrorr_t cuda_fused_linear_relu(
    const float* input, const float* weight, const float* bias,
    float* output, int batch_size, int in_features, int out_features,
    cudaStream_t stream
);

/**
 * Launch fused LayerNorm + Linear kernel.
 * output = Linear(LayerNorm(input))
 */
CUDA_EXPORT cudaErrorr_t cuda_fused_layernorm_linear(
    const float* input, const float* ln_weight, const float* ln_bias,
    const float* weight, const float* bias, float* output,
    int batch_size, int features, float eps, cudaStream_t stream
);

/**
 * Launch fused RMSNorm + Linear kernel.
 * output = Linear(RMSNorm(input))
 */
CUDA_EXPORT cudaErrorr_t cuda_fused_rmsnorm_linear(
    const float* input, const float* rms_weight,
    const float* weight, const float* bias, float* output,
    int batch_size, int features, float eps, cudaStream_t stream
);

/**
 * Launch fused MatMul + Bias + Activation kernel.
 * C = Activation(A @ B + bias)
 * activation_type: 0=none, 1=gelu, 2=silu, 3=relu, 4=sigmoid
 */
CUDA_EXPORT cudaErrorr_t cuda_fused_matmul_bias_activation(
    const float* A, const float* B, const float* bias, float* C,
    int M, int N, int K, int activation_type, cudaStream_t stream
);

/**
 * Launch fused MatMul (tiled) + Bias + Activation kernel.
 */
CUDA_EXPORT cudaErrorr_t cuda_fused_matmul_tiled(
    const float* A, const float* B, const float* bias, float* C,
    int M, int N, int K, int activation_type, cudaStream_t stream
);

/**
 * Launch fused QKV projection kernel.
 */
CUDA_EXPORT cudaErrorr_t cuda_fused_qkv_projection(
    const float* hidden, const float* W_q, const float* W_k, const float* W_v,
    const float* b_q, const float* b_k, const float* b_v,
    float* Q, float* K, float* V,
    int batch_size, int seq_len, int hidden_dim, int num_heads, int head_dim,
    cudaStream_t stream
);

/**
 * Launch fused Add + RMSNorm kernel.
 * output = RMSNorm(x + residual)
 */
CUDA_EXPORT cudaErrorr_t cuda_fused_add_rmsnorm(
    const float* x, const float* residual, const float* weight, float* output,
    int batch_size, int features, float eps, cudaStream_t stream
);

/**
 * Launch fused Add + RMSNorm + Linear kernel.
 * output = Linear(RMSNorm(x + residual))
 */
CUDA_EXPORT cudaErrorr_t cuda_fused_add_rmsnorm_linear(
    const float* x, const float* residual, const float* rms_weight,
    const float* linear_weight, const float* linear_bias, float* output,
    int batch_size, int features, float eps, cudaStream_t stream
);

/**
 * Get activation type from string name.
 * Returns: 0=none, 1=gelu, 2=silu, 3=relu, 4=sigmoid
 */
CUDA_EXPORT int cuda_get_activation_type(const char* name);

/**
 * Get recommended block size for fused kernels.
 */
CUDA_EXPORT int cuda_get_recommended_block_size(int problem_size);

#ifdef __cplusplus
}
#endif

#endif // CUDA_OPTIMIZATIONS_H
