"""
Intel GPU OpenCL Plugin
Provides OpenCL-based acceleration for Intel integrated GPUs.

Fixed version with:
- None checks for all buffers
- Detailed logging for debugging with timestamps
- precompute_freqs_cis for RoPE weights
- Errorr handling with fallback
- Thread safety with locks for allocate operations
"""

import array
import ctypes
import logging
import math
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


def _to_float_array(data) -> array.array:
    """Convert data to float32 array without numpy."""
    if isinstance(data, array.array) and data.typecode == "f":
        return data
    if isinstance(data, list):
        return array.array("f", data)
    # Handle any iterable
    return array.array("f", data)


def _create_float_array(size: int, value: float = 0.0) -> array.array:
    """Create a float32 array of given size."""
    return array.array("f", [value] * size)


def _create_int_array(size: int, value: int = 0) -> array.array:
    """Create an int32 array of given size."""
    return array.array("i", [value] * size)


def _arange_float(start: float, stop: float, step: float = 1.0) -> array.array:
    """Create a float array with range-like behavior."""
    result = []
    current = start
    while current < stop:
        result.append(current)
        current += step
    return array.array("f", result)


def _outer_product(a: List[float], b: List[float]) -> List[List[float]]:
    """Compute outer product of two arrays."""
    return [[ai * bj for bj in b] for ai in a]


def _apply_cos(values: List[float]) -> List[float]:
    """Apply cosine to all values."""
    return [math.cos(v) for v in values]


def _apply_sin(values: List[float]) -> List[float]:
    """Apply sine to all values."""
    return [math.sin(v) for v in values]


def _ts() -> str:
    """Get current timestamp for logging."""
    return f"{time.time():.6f}"


class OpenCLContext:
    """OpenCL context manager for Intel GPU."""

    def __init__(self):
        self.platform = None
        self.device = None
        self.context = None
        self.queue = None
        self._cl = None
        self._initialized = False
        self._allocate_lock = threading.Lock()  # Thread safety for allocate

    def initialize(self) -> bool:
        """Initialize OpenCL context for Intel GPU."""
        try:
            import pyopencl as cl

            self._cl = cl

            # Find Intel platform
            platforms = cl.get_platforms()
            intel_platform = None

            for platform in platforms:
                if "intel" in platform.name.lower():
                    intel_platform = platform
                    logger.info(f"Found Intel OpenCL platform: {platform.name}")
                    break

            if not intel_platform:
                # Try to find any GPU platform as fallback
                for platform in platforms:
                    devices = platform.get_devices()
                    for device in devices:
                        if device.type & cl.device_type.GPU:
                            intel_platform = platform
                            logger.info(f"Using GPU platform: {platform.name}")
                            break
                    if intel_platform:
                        break

            if not intel_platform:
                logger.warning("No suitable OpenCL platform found")
                return False

            self.platform = intel_platform

            # Get GPU device
            devices = self.platform.get_devices(device_type=cl.device_type.GPU)
            if not devices:
                # Fallback to any device
                devices = self.platform.get_devices()

            if not devices:
                logger.warning("No OpenCL devices found")
                return False

            self.device = devices[0]
            logger.info(f"Using OpenCL device: {self.device.name}")

            # Create context and queue
            self.context = cl.Context([self.device])
            self.queue = cl.CommandQueue(self.context)

            self._initialized = True
            return True

        except ImportError:
            logger.warning("pyopencl not installed. Install with: pip install pyopencl")
            return False
        except Exception as e:
            logger.error(f"Failed to initialize OpenCL: {e}")
            return False

    def allocate(self, size_bytes: int) -> Optional[Any]:
        """Allocate memory on Intel GPU.

        Args:
            size_bytes: Size in bytes to allocate.

        Returns:
            OpenCL buffer object or None if allocation fails.
        """
        if not self._initialized:
            if not self.initialize():
                return None

        ts_start = time.time()
        logger.debug(
            f"[{_ts()}] allocate START: size={size_bytes} bytes ({size_bytes / 1024 / 1024:.2f} MB)"
        )

        # Thread-safe allocation
        with self._allocate_lock:
            # Allocate OpenCL buffer
            mf = self._cl.mem_flags
            buffer = self._cl.Buffer(self.context, mf.READ_WRITE, size_bytes)

        ts_end = time.time()
        logger.debug(f"[{_ts()}] allocate END: dt={ts_end - ts_start:.4f}s, buffer={buffer}")
        return buffer

    def memcpy_h2d(self, cl_buffer: Any, host_data: Any, size_bytes: int) -> bool:
        """Copy data from host (CPU) to device (GPU).

        Args:
            cl_buffer: OpenCL buffer to copy to.
            host_data: Host data (numpy array, list, or bytes) to copy from.
            size_bytes: Size in bytes.

        Returns:
            True if copy succeeded, False otherwise.
        """
        if not self.queue:
            logger.error(f"[{_ts()}] memcpy_h2d: queue is None")
            return False
        try:
            ts_start = time.time()
            logger.debug(f"[{_ts()}] memcpy_h2d START: size={size_bytes} bytes")

            # Convert list to array if needed
            if isinstance(host_data, list):
                host_data = _to_float_array(host_data)
            elif not isinstance(host_data, array.array):
                host_data = _to_float_array(host_data)

            logger.debug(
                f"[{_ts()}] memcpy_h2d: buffer={cl_buffer}, data_sample={host_data[:5] if len(host_data) > 5 else host_data}"
            )
            self._cl.enqueue_copy(self.queue, cl_buffer, host_data)
            # Synchronize to ensure data is written
            self.queue.finish()

            ts_end = time.time()
            logger.debug(f"[{_ts()}] memcpy_h2d END: dt={ts_end - ts_start:.4f}s")
            return True
        except Exception as e:
            logger.error(f"[{_ts()}] memcpy_h2d ERROR: {e}")
            return False

    def memcpy_d2h(self, host_data: Any, cl_buffer: Any, size_bytes: int) -> bool:
        """Copy data from device (GPU) to host (CPU).

        Args:
            host_data: Host buffer to copy to.
            cl_buffer: OpenCL buffer to copy from.
            size_bytes: Size in bytes.

        Returns:
            True if copy succeeded, False otherwise.
        """
        ts_start = time.time()
        if not self.queue:
            logger.error(f"[{_ts()}] memcpy_d2h: queue is None")
            return False
        try:
            # Create array for destination
            if isinstance(host_data, list):
                result = _create_float_array(size_bytes // 4)
            else:
                result = host_data

            logger.debug(f"[{_ts()}] memcpy_d2h: buffer={cl_buffer}")
            self._cl.enqueue_copy(self.queue, result, cl_buffer)
            logger.debug(
                f"[{_ts()}] memcpy_d2h: result_sample={result[:5] if len(result) > 5 else result}"
            )

            # Copy back to list if needed
            if isinstance(host_data, list):
                host_data[:] = result.tolist()

            ts_end = time.time()
            logger.debug(f"[{_ts()}] memcpy_d2h END: dt={ts_end - ts_start:.4f}s")

            return True
        except Exception as e:
            logger.error(f"[{_ts()}] memcpy_d2h ERROR: {e}")
            return False

    def allocate_buffer(self, size_bytes: int) -> Optional[Any]:
        """Allocate OpenCL buffer."""
        if not self._initialized:
            return None
        try:
            return self._cl.Buffer(self.context, self._cl.mem_flags.READ_WRITE, size_bytes)
        except Exception as e:
            logger.error(f"Failed to allocate OpenCL buffer: {e}")
            return None

    def free_buffer(self, buffer: Any):
        """Free OpenCL buffer (Python GC handles it)."""
        # Python GC will handle it, but we can explicitly delete
        del buffer

    def copy_host_to_device(self, buffer: Any, host_data: List[float]) -> bool:
        """Copy data from host to device."""
        if not self._initialized or not buffer:
            return False
        try:
            import array

            np_data = _to_float_array(host_data)
            self._cl.enqueue_copy(self.queue, buffer, np_data)
            return True
        except ImportError:
            # Fallback without numpy
            import array

            arr = array.array("f", host_data)
            self._cl.enqueue_copy(self.queue, buffer, arr)
            return True
        except Exception as e:
            logger.error(f"Failed to copy host to device: {e}")
            return False

    def copy_device_to_host(self, buffer: Any, size: int) -> Optional[List[float]]:
        """Copy data from device to host."""
        if not self._initialized or not buffer:
            return None
        try:
            import array

            result = _create_float_array(size)
            self._cl.enqueue_copy(self.queue, result, buffer)
            return result.tolist()
        except ImportError:
            import array

            arr = array.array("f", [0.0] * size)
            self._cl.enqueue_copy(self.queue, arr, buffer)
            return list(arr)
        except Exception as e:
            logger.error(f"Failed to copy device to host: {e}")
            return None

    def synchronize(self):
        """Synchronize command queue."""
        if self._initialized and self.queue:
            self.queue.finish()

    def get_device_info(self) -> Dict[str, Any]:
        """Get device information."""
        if not self._initialized or not self.device:
            return {}

        return {
            "name": self.device.name,
            "vendor": self.device.vendor,
            "type": str(self.device.type),
            "global_mem_mb": self.device.global_mem_size // (1024 * 1024),
            "local_mem_kb": self.device.local_mem_size // 1024,
            "max_work_group_size": self.device.max_work_group_size,
            "max_compute_units": self.device.max_compute_units,
            "clock_mhz": self.device.max_clock_frequency,
        }


class IntelOpenCLPlugin:
    """
    Intel GPU Plugin using OpenCL backend.
    Provides tensor operations on Intel integrated GPUs.
    """

    def __init__(self):
        self.context: Optional[OpenCLContext] = None
        self._initialized = False
        self._kernels: Dict[str, Any] = {}
        self._kernels_compiled = False
        self._op_lock = threading.Lock()  # Thread safety for operations

    def initialize(self, **kwargs) -> bool:
        """Initialize the plugin."""
        self.context = OpenCLContext()
        if not self.context.initialize():
            return False

        self._initialized = True
        self._use_opencl = True  # Set flag to use OpenCL backend
        logger.info("Intel OpenCL plugin initialized successfully")
        return True

    def get_device_info(self) -> Dict[str, Any]:
        """Get device information."""
        if self.context:
            return self.context.get_device_info()
        return {}

    def allocate(self, size_bytes: int) -> Optional[Any]:
        """Allocate memory on Intel GPU."""
        if not self._initialized or not self.context:
            logger.error(f"[{_ts()}] allocate: plugin not initialized or context is None")
            return None

        ts_start = time.time()
        logger.debug(f"[{_ts()}] allocate: requesting {size_bytes} bytes")

        result = self.context.allocate(size_bytes)

        ts_end = time.time()
        logger.debug(f"[{_ts()}] allocate: completed in {ts_end - ts_start:.4f}s")
        return result

    def free(self, ptr: Any):
        """Free memory on Intel GPU."""
        if self.context:
            self.context.free_buffer(ptr)

    def memcpy_h2d(self, dst_ptr: Any, src_data: List[float], size_bytes: int) -> bool:
        """Copy data from host to device."""
        if not self.context:
            return False
        # Use the OpenCLContext.memcpy_h2d method directly
        return self.context.memcpy_h2d(dst_ptr, src_data, size_bytes)

    def memcpy_d2h(
        self, dst_data: List[float], src_ptr: Any, size_bytes: int
    ) -> Optional[List[float]]:
        """Copy data from device to host."""
        if not self.context:
            return None
        # Use the OpenCLContext.memcpy_d2h method directly
        result = [0.0] * (size_bytes // 4)
        success = self.context.memcpy_d2h(result, src_ptr, size_bytes)
        if success:
            return result
        return None

    def synchronize(self):
        """Synchronize operations."""
        if self.context:
            self.context.synchronize()

    def precompute_freqs_cis(self, dim: int, end: int, theta: float = 1000000.0) -> Tuple[Any, Any]:
        """
        Precompute cosine and sine values for RoPE (Rotary Position Embedding).

        This generates the frequency tensors needed for rotary embeddings.
        The cos/sin buffers are allocated on the OpenCL device.

        Args:
            dim: Dimension of the embedding (head_dim)
            end: Maximum sequence length
            theta: Base frequency (default: 1000000.0 for Qwen3)

        Returns:
            Tuple of (cos_buffer, sin_buffer) OpenCL buffers
        """
        logger.debug(f"precompute_freqs_cis: dim={dim}, end={end}, theta={theta}")

        if not self._initialized or not self.context:
            logger.error("precompute_freqs_cis: plugin not initialized")
            return None, None

        try:
            # Compute frequencies on CPU using pure Python
            half_dim = dim // 2

            # Create frequency array: 1.0 / (theta ** (i / (dim // 2))) for i in range(0, half_dim, 2)
            freqs = []
            for i in range(0, half_dim, 2):
                freq = 1.0 / (theta ** (i / (dim // 2)))
                freqs.append(freq)

            # Create outer product with time steps
            cos_data = []
            sin_data = []
            for t in range(end):
                for freq in freqs:
                    angle = t * freq
                    cos_data.append(math.cos(angle))
                    sin_data.append(math.sin(angle))

            logger.debug(f"precompute_freqs_cis: cos len={len(cos_data)}, sin len={len(sin_data)}")

            # Allocate OpenCL buffers
            cos_buf = self.allocate(len(cos_data) * 4)  # 4 bytes per float32
            sin_buf = self.allocate(len(sin_data) * 4)

            if cos_buf is None or sin_buf is None:
                logger.error("precompute_freqs_cis: failed to allocate buffers")
                return None, None

            # Copy data to device
            # Convert lists to ctypes arrays for memcpy_h2d
            import ctypes

            cos_array = (ctypes.c_float * len(cos_data))(*cos_data)
            sin_array = (ctypes.c_float * len(sin_data))(*sin_data)

            success_cos = self.memcpy_h2d(cos_buf, cos_array, len(cos_data) * 4)
            success_sin = self.memcpy_h2d(sin_buf, sin_array, len(sin_data) * 4)

            if not success_cos or not success_sin:
                logger.error("precompute_freqs_cis: failed to copy data to device")
                return None, None

            logger.debug("precompute_freqs_cis: buffers allocated and data copied successfully")
            return cos_buf, sin_buf

        except Exception as e:
            logger.error(f"precompute_freqs_cis failed: {e}")
            import traceback

            logger.error(traceback.format_exc())
            return None, None

    def _ensure_kernels(self):
        """Compile optimized OpenCL kernels."""
        if self._kernels_compiled or not self.context:
            return

        cl = self.context._cl

        # Optimized OpenCL kernel source with tiling and parallel reduction
        kernel_source = """
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#define TILE_SIZE 16
#define FLT_MAX 3.40282347e+38f

// === Basic Element-wise Kernels ===
__kernel void fill_kernel(__global float* data, float value, int size) {
    int idx = get_global_id(0);
    if (idx < size) {
        data[idx] = value;
    }
}

__kernel void add_kernel(__global float* a, __global float* b, __global float* out, int size) {
    int idx = get_global_id(0);
    if (idx < size) {
        out[idx] = a[idx] + b[idx];
    }
}

__kernel void mul_kernel(__global float* a, __global float* b, __global float* out, int size) {
    int idx = get_global_id(0);
    if (idx < size) {
        out[idx] = a[idx] * b[idx];
    }
}

__kernel void scale_kernel(__global float* input, float scale, __global float* out, int size) {
    int idx = get_global_id(0);
    if (idx < size) {
        out[idx] = input[idx] * scale;
    }
}

// === Simple Matrix Multiplication for small matrices ===
__kernel void matmul_simple_kernel(
    __global const float* A,
    __global const float* B,
    __global float* C,
    int M, int N, int K) {

    int row = get_global_id(1);
    int col = get_global_id(0);

    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < K; k++) {
            sum += A[row * K + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}

// === Optimized Matrix Multiplication with Tiling ===
__kernel void matmul_kernel(
    __global const float* A,
    __global const float* B,
    __global float* C,
    int M, int N, int K) {

    __local float As[TILE_SIZE][TILE_SIZE];
    __local float Bs[TILE_SIZE][TILE_SIZE];

    int bx = get_group_id(0);
    int by = get_group_id(1);
    int tx = get_local_id(0);
    int ty = get_local_id(1);

    int row = by * TILE_SIZE + ty;
    int col = bx * TILE_SIZE + tx;

    float sum = 0.0f;

    int num_tiles = (K + TILE_SIZE - 1) / TILE_SIZE;
    for (int t = 0; t < num_tiles; t++) {
        int a_row = row;
        int a_col = t * TILE_SIZE + tx;
        As[ty][tx] = (a_row < M && a_col < K) ? A[a_row * K + a_col] : 0.0f;

        int b_row = t * TILE_SIZE + ty;
        int b_col = col;
        Bs[ty][tx] = (b_row < K && b_col < N) ? B[b_row * N + b_col] : 0.0f;

        barrier(CLK_LOCAL_MEM_FENCE);

        for (int k = 0; k < TILE_SIZE; k++) {
            sum += As[ty][k] * Bs[k][tx];
        }

        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (row < M && col < N) {
        C[row * N + col] = sum;
    }
}

// === RoPE (Rotary Position Embedding) - Optimized ===
__kernel void rope_kernel(
    __global const float* q, __global const float* k,
    __global const float* cos, __global const float* sin,
    __global float* out_q, __global float* out_k,
    int B, int S, int H, int D) {

    int idx = get_global_id(0);
    int total = B * S * H * (D / 2);
    if (idx >= total) return;

    int pair_idx = idx % (D / 2);
    int tmp = idx / (D / 2);
    int h = tmp % H;
    tmp /= H;
    int s = tmp % S;
    int b = tmp / S;

    float cos_val = cos[s * (D/2) + pair_idx];
    float sin_val = sin[s * (D/2) + pair_idx];

    int base = ((b * S + s) * H + h) * D + pair_idx * 2;

    float q0 = q[base];
    float q1 = q[base + 1];
    float k0 = k[base];
    float k1 = k[base + 1];

    float q0_rot = q0 * cos_val - q1 * sin_val;
    float q1_rot = q0 * sin_val + q1 * cos_val;
    float k0_rot = k0 * cos_val - k1 * sin_val;
    float k1_rot = k0 * sin_val + k1 * cos_val;

    out_q[base] = q0_rot;
    out_q[base + 1] = q1_rot;
    out_k[base] = k0_rot;
    out_k[base + 1] = k1_rot;
}

// === Optimized Softmax with Parallel Reduction ===
__kernel void softmax_kernel(__global const float* input, __global float* out, int cols) {
    int row = get_global_id(0);
    int lid = get_local_id(0);
    int local_size = get_local_size(0);

    __local float local_max[256];
    __local float local_sum[256];

    float max_val = -FLT_MAX;
    for (int i = lid; i < cols; i += local_size) {
        float val = input[row * cols + i];
        if (val > max_val) max_val = val;
    }
    local_max[lid] = max_val;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int stride = local_size / 2; stride > 0; stride /= 2) {
        if (lid < stride) {
            local_max[lid] = max(local_max[lid], local_max[lid + stride]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    max_val = local_max[0];

    float sum_val = 0.0f;
    for (int i = lid; i < cols; i += local_size) {
        float exp_val = exp(input[row * cols + i] - max_val);
        out[row * cols + i] = exp_val;
        sum_val += exp_val;
    }
    local_sum[lid] = sum_val;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int stride = local_size / 2; stride > 0; stride /= 2) {
        if (lid < stride) {
            local_sum[lid] += local_sum[lid + stride];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    sum_val = local_sum[0];

    float inv_sum = 1.0f / (sum_val + 1e-6f);
    for (int i = lid; i < cols; i += local_size) {
        out[row * cols + i] *= inv_sum;
    }
}

// === Vectorized SiLU Activation ===
__kernel void silu_kernel(__global const float* input, __global float* out, int size) {
    int idx = get_global_id(0) * 4;
    if (idx >= size) return;

    for (int i = idx; i < min(idx + 4, size); i++) {
        float x = input[i];
        float sig = 1.0f / (1.0f + exp(-x));
        out[i] = x * sig;
    }
}

// === Optimized RMS Normalization with Parallel Reduction ===
__kernel void rms_norm_kernel(
    __global const float* input, __global const float* weight, __global float* out,
    int cols, float eps) {

    int row = get_global_id(0);
    int lid = get_local_id(0);
    int local_size = get_local_size(0);

    __local float local_sum[256];

    float sum_sq = 0.0f;
    for (int i = lid; i < cols; i += local_size) {
        float val = input[row * cols + i];
        sum_sq += val * val;
    }
    local_sum[lid] = sum_sq;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int stride = local_size / 2; stride > 0; stride /= 2) {
        if (lid < stride) {
            local_sum[lid] += local_sum[lid + stride];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    sum_sq = local_sum[0];

    float scale = 1.0f / sqrt(sum_sq / cols + eps);

    for (int i = lid; i < cols; i += local_size) {
        out[row * cols + i] = input[row * cols + i] * scale * weight[i];
    }
}

// === Repeat KV for GQA ===
__kernel void repeat_kv_kernel(
    __global const float* input, __global float* out,
    int B, int S, int H_kv, int D, int n_rep) {

    int idx = get_global_id(0);
    int total_out = B * S * H_kv * n_rep * D;
    if (idx >= total_out) return;

    int tmp = idx;
    int d = tmp % D; tmp /= D;
    int h_out = tmp % (H_kv * n_rep); tmp /= (H_kv * n_rep);
    int s = tmp % S; tmp /= S;
    int b = tmp;

    int h_in = h_out / n_rep;
    int in_idx = ((b * S + s) * H_kv + h_in) * D + d;
    out[idx] = input[in_idx];
}

// === Optimized ArgMax with Parallel Reduction ===
__kernel void argmax_kernel(
    __global const float* input, __global int* out,
    int rows, int cols) {

    int row = get_global_id(0);
    int lid = get_local_id(0);
    int local_size = get_local_size(0);

    __local float local_max[256];
    __local int local_idx[256];

    float max_val = -FLT_MAX;
    int max_idx = 0;
    for (int i = lid; i < cols; i += local_size) {
        float val = input[row * cols + i];
        if (val > max_val) {
            max_val = val;
            max_idx = i;
        }
    }
    local_max[lid] = max_val;
    local_idx[lid] = max_idx;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int stride = local_size / 2; stride > 0; stride /= 2) {
        if (lid < stride) {
            if (local_max[lid + stride] > local_max[lid]) {
                local_max[lid] = local_max[lid + stride];
                local_idx[lid] = local_idx[lid + stride];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (lid == 0) {
        out[row] = local_idx[0];
    }
}

// === Embedding Lookup ===
__kernel void embed_kernel(
    __global const float* weight, __global const float* indices, __global float* out,
    int num_indices, int embed_dim) {

    int idx = get_global_id(0);
    int total = num_indices * embed_dim;
    if (idx >= total) return;

    int d = idx % embed_dim;
    int i = idx / embed_dim;
    int token_id = (int)indices[i];
    out[idx] = weight[token_id * embed_dim + d];
}

// === Concatenate ===
__kernel void cat_kernel(
    __global const float* in1, __global const float* in2, __global float* out,
    int size1, int size2, int axis_dim, int stride) {

    int idx = get_global_id(0);
    int total = size1 + size2;
    if (idx >= total) return;

    if (idx < size1) {
        out[idx] = in1[idx];
    } else {
        out[idx] = in2[idx - size1];
    }
}

// === Scaled Dot Product Attention ===
__kernel void sdpa_kernel(
    __global const float* q, __global const float* k, __global const float* v, __global float* out,
    int B, int H, int S, int D, float scale) {

    int b = get_group_id(0);
    int h = get_group_id(1);
    int s = get_global_id(0);

    if (b >= B || h >= H || s >= S) return;

    int q_base = ((b * H + h) * S + s) * D;

    for (int d = 0; d < D; d++) {
        float sum = 0.0f;
        float total_weight = 0.0f;

        for (int s2 = 0; s2 <= s; s2++) {
            int k_base = ((b * H + h) * S + s2) * D;
            int v_base = ((b * H + h) * S + s2) * D;

            float score = 0.0f;
            for (int dd = 0; dd < D; dd++) {
                score += q[q_base + dd] * k[k_base + dd];
            }
            score *= scale;

            float weight = exp(score - 10.0f);
            sum += weight * v[v_base + d];
            total_weight += weight;
        }

        out[((b * H + h) * S + s) * D + d] = sum / (total_weight + 1e-6f);
    }
}

// === Slice (extract sub-tensor) ===
__kernel void slice_kernel(
    __global const float* input, __global float* out,
    __global const int* start, __global const int* shape,
    __global const int* strides, int ndim, int out_size) {

    int idx = get_global_id(0);
    if (idx >= out_size) return;

    int tmp = idx;
    int out_offset = 0;
    for (int i = ndim - 1; i >= 0; i--) {
        int dim_idx = tmp % shape[i];
        tmp /= shape[i];
        out_offset += (start[i] + dim_idx) * strides[i];
    }

    out[idx] = input[out_offset];
}

// === Set Slice (write sub-tensor) ===
__kernel void set_slice_kernel(
    __global const float* input, __global float* dest,
    __global const int* start, __global const int* shape,
    __global const int* strides, int ndim, int in_size) {

    int idx = get_global_id(0);
    if (idx >= in_size) return;

    int tmp = idx;
    int dest_offset = 0;
    for (int i = ndim - 1; i >= 0; i--) {
        int dim_idx = tmp % shape[i];
        tmp /= shape[i];
        dest_offset += (start[i] + dim_idx) * strides[i];
    }

    dest[dest_offset] = input[idx];
}

// === Reshape/Copy Kernel ===
__kernel void reshape_copy_kernel(
    __global const float* input, __global float* out, int size) {

    int idx = get_global_id(0);
    if (idx < size) {
        out[idx] = input[idx];
    }
}

// === Transpose 2D Kernel ===
__kernel void transpose_2d_kernel(
    __global const float* input, __global float* out,
    int rows, int cols) {

    int row = get_global_id(0);
    int col = get_global_id(1);

    if (row < rows && col < cols) {
        out[col * rows + row] = input[row * cols + col];
    }
}

// === General Permute Kernel for 4D tensors ===
__kernel void permute_4d_kernel(
    __global const float* input, __global float* out,
    __global const int* perm,
    __global const int* in_shape, __global const int* out_shape,
    __global const int* in_strides, __global const int* out_strides,
    int total_size) {

    int idx = get_global_id(0);
    if (idx >= total_size) return;

    int tmp = idx;
    int out_coords[4];
    for (int i = 3; i >= 0; i--) {
        out_coords[i] = tmp % out_shape[i];
        tmp /= out_shape[i];
    }

    int in_coords[4];
    for (int i = 0; i < 4; i++) {
        in_coords[i] = out_coords[perm[i]];
    }

    int in_idx = 0;
    for (int i = 0; i < 4; i++) {
        in_idx += in_coords[i] * in_strides[i];
    }

    out[idx] = input[in_idx];
}

// === Fused Add RMS Norm ===
__kernel void fused_add_rms_norm_kernel(
    __global const float* input, __global const float* residual,
    __global const float* weight, __global float* out,
    int cols, float eps) {

    int row = get_global_id(0);

    float sum_sq = 0.0f;
    for (int i = 0; i < cols; i++) {
        float val = input[row * cols + i] + residual[row * cols + i];
        sum_sq += val * val;
    }

    float scale = 1.0f / sqrt(sum_sq / cols + eps);

    for (int i = 0; i < cols; i++) {
        float val = input[row * cols + i] + residual[row * cols + i];
        out[row * cols + i] = val * scale * weight[i];
    }
}

// === GELU Activation ===
__kernel void gelu_kernel(__global const float* input, __global float* out, int size) {
    int idx = get_global_id(0);
    if (idx >= size) return;

    float x = input[idx];
    float sqrt_2_pi = 0.7978845608f;
    float x3 = x * x * x;
    float tanh_arg = sqrt_2_pi * (x + 0.044715f * x3);
    float tanh_val = tanh(tanh_arg);
    out[idx] = 0.5f * x * (1.0f + tanh_val);
}

// === im2col Kernel for Conv2d ===
// Transforms input [N, C, H, W] into columns for GEMM
// Output: [N * C * KH * KW, H_out * W_out]
__kernel void im2col_kernel(
    __global const float* input, __global float* columns,
    int N, int C, int H, int W,
    int KH, int KW,
    int stride_h, int stride_w,
    int pad_h, int pad_w,
    int H_out, int W_out) {

    int idx = get_global_id(0);
    int total_cols = H_out * W_out;
    int channel_kernel = C * KH * KW;

    if (idx >= N * channel_kernel * total_cols) return;

    // Decompose index
    int tmp = idx;
    int col_idx = tmp % total_cols;
    tmp /= total_cols;
    int kw = tmp % KW;
    tmp /= KW;
    int kh = tmp % KH;
    tmp /= KH;
    int c = tmp % C;
    tmp /= C;
    int n = tmp;

    // Calculateste output position
    int ho = col_idx / W_out;
    int wo = col_idx % W_out;

    // Calculateste input position
    int hi = ho * stride_h + kh - pad_h;
    int wi = wo * stride_w + kw - pad_w;

    // Get input value (0 if out of bounds)
    float val = 0.0f;
    if (hi >= 0 && hi < H && wi >= 0 && wi < W) {
        int in_idx = ((n * C + c) * H + hi) * W + wi;
        val = input[in_idx];
    }

    // Store in column-major order for GEMM
    int col_row = (c * KH + kh) * KW + kw;
    int out_idx = (n * channel_kernel + col_row) * total_cols + col_idx;
    columns[out_idx] = val;
}

// === Add Bias Kernel for Conv2d ===
// Adds bias [C_out] to output [N, C_out, H_out, W_out]
__kernel void add_bias_kernel(
    __global float* output, __global const float* bias,
    int N, int C, int H, int W) {

    int idx = get_global_id(0);
    int total = N * C * H * W;

    if (idx >= total) return;

    // Calculateste channel index
    int tmp = idx;
    int w = tmp % W;
    tmp /= W;
    int h = tmp % H;
    tmp /= H;
    int c = tmp % C;

    output[idx] += bias[c];
}
"""

        try:
            program = cl.Program(self.context.context, kernel_source)
            program.build()

            self._kernels = {
                "fill": program.fill_kernel,
                "add": program.add_kernel,
                "mul": program.mul_kernel,
                "scale": program.scale_kernel,
                "matmul": program.matmul_kernel,
                "matmul_simple": program.matmul_simple_kernel,
                "rope": program.rope_kernel,
                "softmax": program.softmax_kernel,
                "silu": program.silu_kernel,
                "gelu": program.gelu_kernel,
                "rms_norm": program.rms_norm_kernel,
                "repeat_kv": program.repeat_kv_kernel,
                "argmax": program.argmax_kernel,
                "embed": program.embed_kernel,
                "cat": program.cat_kernel,
                "sdpa": program.sdpa_kernel,
                "slice": program.slice_kernel,
                "set_slice": program.set_slice_kernel,
                "fused_add_rms_norm": program.fused_add_rms_norm_kernel,
                "reshape_copy": program.reshape_copy_kernel,
                "transpose_2d": program.transpose_2d_kernel,
                "permute_4d": program.permute_4d_kernel,
                "im2col": program.im2col_kernel,
                "add_bias": program.add_bias_kernel,
            }
            self._kernels_compiled = True
            logger.info("OpenCL kernels compiled successfully")

        except Exception as e:
            logger.error(f"Failed to compile OpenCL kernels: {e}")

    def fill(self, buffer: Any, value: float, size: int) -> bool:
        """Fill buffer with a value."""
        if not self._initialized:
            logger.error("fill: plugin not initialized")
            return False
        self._ensure_kernels()

        # Check for None buffer
        if buffer is None:
            logger.error("fill: buffer is None")
            return False

        try:
            kernel = self._kernels["fill"]
            global_size = (size,)
            kernel.set_arg(0, buffer)
            kernel.set_arg(1, ctypes.c_float(value))
            kernel.set_arg(2, ctypes.c_int(size))
            cl = self.context._cl
            cl.enqueue_nd_range_kernel(self.context.queue, kernel, global_size, None)
            logger.debug(f"fill: completed size={size}, value={value}")
            return True
        except Exception as e:
            logger.error(f"Fill kernel failed: {e}")
            import traceback

            logger.error(traceback.format_exc())
            return False

    def add(self, a: Any, b: Any, out: Any, size: int) -> bool:
        """Element-wise addition."""
        if not self._initialized:
            logger.error("add: plugin not initialized")
            return False
        self._ensure_kernels()

        # Check for None buffers
        if a is None:
            logger.error("add: buffer 'a' is None")
            return False
        if b is None:
            logger.error("add: buffer 'b' is None")
            return False
        if out is None:
            logger.error("add: buffer 'out' is None")
            return False

        try:
            kernel = self._kernels["add"]
            global_size = (size,)
            kernel.set_arg(0, a)
            kernel.set_arg(1, b)
            kernel.set_arg(2, out)
            kernel.set_arg(3, ctypes.c_int(size))
            cl = self.context._cl
            cl.enqueue_nd_range_kernel(self.context.queue, kernel, global_size, None)
            logger.debug(f"add: completed size={size}")
            return True
        except Exception as e:
            logger.error(f"Add kernel failed: {e}")
            import traceback

            logger.error(traceback.format_exc())
            return False

    def mul(self, a: Any, b: Any, out: Any, size: int) -> bool:
        """Element-wise multiplication."""
        if not self._initialized:
            logger.error("mul: plugin not initialized")
            return False
        self._ensure_kernels()

        # Check for None buffers
        if a is None:
            logger.error("mul: buffer 'a' is None")
            return False
        if b is None:
            logger.error("mul: buffer 'b' is None")
            return False
        if out is None:
            logger.error("mul: buffer 'out' is None")
            return False

        try:
            kernel = self._kernels["mul"]
            global_size = (size,)
            kernel.set_arg(0, a)
            kernel.set_arg(1, b)
            kernel.set_arg(2, out)
            kernel.set_arg(3, ctypes.c_int(size))
            cl = self.context._cl
            cl.enqueue_nd_range_kernel(self.context.queue, kernel, global_size, None)
            logger.debug(f"mul: completed size={size}")
            return True
        except Exception as e:
            logger.error(f"Mul kernel failed: {e}")
            import traceback

            logger.error(traceback.format_exc())
            return False

    def matmul(self, a: Any, b: Any, out: Any, M: int, N: int, K: int) -> bool:
        """Matrix multiplication C = A @ B."""
        if not self._initialized:
            logger.error("matmul: plugin not initialized")
            return False
        self._ensure_kernels()

        # Check for None buffers
        if a is None:
            logger.error("matmul: buffer 'a' is None")
            return False
        if b is None:
            logger.error("matmul: buffer 'b' is None")
            return False
        if out is None:
            logger.error("matmul: buffer 'out' is None")
            return False

        try:
            cl = self.context._cl

            # Choose kernel strategy based on matrix size
            # Tiled kernel is efficient for larger matrices (>= 16x16x16)
            if M >= 16 and N >= 16 and K >= 16:
                kernel = self._kernels["matmul"]
                # Tiled kernel with 16x16 work-groups
                global_size = (((N + 15) // 16) * 16, ((M + 15) // 16) * 16)
                local_size = (16, 16)
            else:
                kernel = self._kernels["matmul_simple"]
                # Simple kernel for small matrices
                global_size = (N, M)
                local_size = None

            kernel.set_arg(0, a)
            kernel.set_arg(1, b)
            kernel.set_arg(2, out)
            kernel.set_arg(3, ctypes.c_int(M))
            kernel.set_arg(4, ctypes.c_int(N))
            kernel.set_arg(5, ctypes.c_int(K))

            if local_size:
                cl.enqueue_nd_range_kernel(self.context.queue, kernel, global_size, local_size)
            else:
                cl.enqueue_nd_range_kernel(self.context.queue, kernel, global_size, None)

            logger.debug(f"matmul: completed M={M}, N={N}, K={K}")
            return True
        except Exception as e:
            logger.error(f"MatMul kernel failed: {e}")
            import traceback

            logger.error(traceback.format_exc())
            return False

    def softmax(self, input_buf: Any, out: Any, rows: int, cols: int) -> bool:
        """Softmax activation with parallel reduction."""
        if not self._initialized:
            logger.error("softmax: plugin not initialized")
            return False
        self._ensure_kernels()

        if input_buf is None or out is None:
            return False

        try:
            kernel = self._kernels["softmax"]
            # Use 256 threads per work-group for parallel reduction
            local_size = 256
            global_size = (rows * local_size,)
            kernel.set_arg(0, input_buf)
            kernel.set_arg(1, out)
            kernel.set_arg(2, ctypes.c_int(cols))
            cl = self.context._cl
            cl.enqueue_nd_range_kernel(self.context.queue, kernel, global_size, (local_size,))
            logger.debug(f"softmax: completed rows={rows}, cols={cols}")
            return True
        except Exception as e:
            logger.error(f"Softmax kernel failed: {e}")
            import traceback

            logger.error(traceback.format_exc())
            return False

    def silu(self, input_buf: Any, out: Any, size: int) -> bool:
        """SiLU activation with vectorization."""
        if not self._initialized:
            logger.error("silu: plugin not initialized")
            return False
        self._ensure_kernels()

        if input_buf is None or out is None:
            return False

        try:
            kernel = self._kernels["silu"]
            # Vectorized kernel processes 4 elements per thread
            global_size = ((size + 3) // 4,)
            kernel.set_arg(0, input_buf)
            kernel.set_arg(1, out)
            kernel.set_arg(2, ctypes.c_int(size))
            cl = self.context._cl
            cl.enqueue_nd_range_kernel(self.context.queue, kernel, global_size, None)
            logger.debug(f"silu: completed size={size}")
            return True
        except Exception as e:
            logger.error(f"SiLU kernel failed: {e}")
            import traceback

            logger.error(traceback.format_exc())
            return False

    def rms_norm(
        self, input_buf: Any, weight_buf: Any, out: Any, rows: int, cols: int, eps: float
    ) -> bool:
        """RMS normalization with parallel reduction."""
        if not self._initialized:
            logger.error("rms_norm: plugin not initialized")
            return False
        self._ensure_kernels()

        if input_buf is None or weight_buf is None or out is None:
            return False

        try:
            kernel = self._kernels["rms_norm"]
            # Use 256 threads per work-group for parallel reduction
            local_size = 256
            global_size = (rows * local_size,)
            kernel.set_arg(0, input_buf)
            kernel.set_arg(1, weight_buf)
            kernel.set_arg(2, out)
            kernel.set_arg(3, ctypes.c_int(cols))
            kernel.set_arg(4, ctypes.c_float(eps))
            cl = self.context._cl
            cl.enqueue_nd_range_kernel(self.context.queue, kernel, global_size, (local_size,))
            logger.debug(f"rms_norm: completed rows={rows}, cols={cols}, eps={eps}")
            return True
        except Exception as e:
            logger.error(f"RMS Norm kernel failed: {e}")
            import traceback

            logger.error(traceback.format_exc())
            return False

    def rope(
        self,
        q_buf: Any,
        k_buf: Any,
        cos_buf: Any,
        sin_buf: Any,
        out_q_buf: Any,
        out_k_buf: Any,
        B: int,
        S: int,
        H: int,
        D: int,
    ) -> bool:
        """Rotary Position Embedding."""
        if not self._initialized:
            logger.error("rope: plugin not initialized")
            return False
        self._ensure_kernels()

        # Check for None buffers - critical for RoPE
        if q_buf is None:
            logger.error("rope: q_buf is None")
            return False
        if k_buf is None:
            logger.error("rope: k_buf is None")
            return False
        if cos_buf is None:
            logger.error("rope: cos_buf is None - RoPE weights not precomputed!")
            return False
        if sin_buf is None:
            logger.error("rope: sin_buf is None - RoPE weights not precomputed!")
            return False
        if out_q_buf is None:
            logger.error("rope: out_q_buf is None")
            return False
        if out_k_buf is None:
            logger.error("rope: out_k_buf is None")
            return False

        try:
            cl = self.context._cl
            kernel = self._kernels["rope"]
            total = B * S * H * D
            global_size = (total,)
            kernel.set_arg(0, q_buf)
            kernel.set_arg(1, k_buf)
            kernel.set_arg(2, cos_buf)
            kernel.set_arg(3, sin_buf)
            kernel.set_arg(4, out_q_buf)
            kernel.set_arg(5, out_k_buf)
            kernel.set_arg(6, ctypes.c_int(B))
            kernel.set_arg(7, ctypes.c_int(S))
            kernel.set_arg(8, ctypes.c_int(H))
            kernel.set_arg(9, ctypes.c_int(D))
            cl.enqueue_nd_range_kernel(self.context.queue, kernel, global_size, None)
            logger.debug(f"rope: completed B={B}, S={S}, H={H}, D={D}")
            return True
        except Exception as e:
            logger.error(f"RoPE kernel failed: {e}")
            import traceback

            logger.error(traceback.format_exc())
            return False

    def repeat_kv(
        self, input_buf: Any, out_buf: Any, B: int, S: int, H_kv: int, D: int, n_rep: int
    ) -> bool:
        """Repeat KV heads for GQA."""
        if not self._initialized:
            logger.error("repeat_kv: plugin not initialized")
            return False
        self._ensure_kernels()

        # Check for None buffers
        if input_buf is None:
            logger.error("repeat_kv: input_buf is None")
            return False
        if out_buf is None:
            logger.error("repeat_kv: out_buf is None")
            return False

        try:
            cl = self.context._cl
            kernel = self._kernels["repeat_kv"]
            total_out = B * S * H_kv * n_rep * D
            global_size = (total_out,)
            kernel.set_arg(0, input_buf)
            kernel.set_arg(1, out_buf)
            kernel.set_arg(2, ctypes.c_int(B))
            kernel.set_arg(3, ctypes.c_int(S))
            kernel.set_arg(4, ctypes.c_int(H_kv))
            kernel.set_arg(5, ctypes.c_int(D))
            kernel.set_arg(6, ctypes.c_int(n_rep))
            cl.enqueue_nd_range_kernel(self.context.queue, kernel, global_size, None)
            logger.debug(f"repeat_kv: completed B={B}, S={S}, H_kv={H_kv}, D={D}, n_rep={n_rep}")
            return True
        except Exception as e:
            logger.error(f"Repeat KV kernel failed: {e}")
            import traceback

            logger.error(traceback.format_exc())
            return False

    def argmax(self, input_buf: Any, out_buf: Any, rows: int, cols: int) -> bool:
        """Argmax along last dimension."""
        if not self._initialized:
            logger.error("argmax: plugin not initialized")
            return False
        self._ensure_kernels()

        # Check for None buffers
        if input_buf is None:
            logger.error("argmax: input_buf is None")
            return False
        if out_buf is None:
            logger.error("argmax: out_buf is None")
            return False

        try:
            cl = self.context._cl
            kernel = self._kernels["argmax"]
            global_size = (rows,)
            kernel.set_arg(0, input_buf)
            kernel.set_arg(1, out_buf)
            kernel.set_arg(2, ctypes.c_int(rows))
            kernel.set_arg(3, ctypes.c_int(cols))
            cl.enqueue_nd_range_kernel(self.context.queue, kernel, global_size, None)
            logger.debug(f"argmax: completed rows={rows}, cols={cols}")
            return True
        except Exception as e:
            logger.error(f"ArgMax kernel failed: {e}")
            import traceback

            logger.error(traceback.format_exc())
            return False

    def embed(
        self, weight_buf: Any, indices_buf: Any, out_buf: Any, num_indices: int, embed_dim: int
    ) -> bool:
        """Embedding lookup."""
        if not self._initialized:
            logger.error("embed: plugin not initialized")
            return False
        self._ensure_kernels()

        # Check for None buffers - critical for embedding
        if weight_buf is None:
            logger.error("embed: weight_buf is None")
            return False
        if indices_buf is None:
            logger.error("embed: indices_buf is None")
            return False
        if out_buf is None:
            logger.error("embed: out_buf is None")
            return False

        try:
            cl = self.context._cl
            kernel = self._kernels["embed"]
            total = num_indices * embed_dim
            global_size = (total,)
            kernel.set_arg(0, weight_buf)
            kernel.set_arg(1, indices_buf)
            kernel.set_arg(2, out_buf)
            kernel.set_arg(3, ctypes.c_int(num_indices))
            kernel.set_arg(4, ctypes.c_int(embed_dim))
            cl.enqueue_nd_range_kernel(self.context.queue, kernel, global_size, None)
            logger.debug(f"embed: completed num_indices={num_indices}, embed_dim={embed_dim}")
            return True
        except Exception as e:
            logger.error(f"Embed kernel failed: {e}")
            import traceback

            logger.error(traceback.format_exc())
            return False

    def cat(
        self,
        in1_buf: Any,
        in2_buf: Any,
        out_buf: Any,
        size1: int,
        size2: int,
        axis_dim: int,
        stride: int,
    ) -> bool:
        """Concatenate two tensors along axis."""
        if not self._initialized:
            logger.error("cat: plugin not initialized")
            return False
        self._ensure_kernels()

        # Check for None buffers
        if in1_buf is None:
            logger.error("cat: in1_buf is None")
            return False
        if in2_buf is None:
            logger.error("cat: in2_buf is None")
            return False
        if out_buf is None:
            logger.error("cat: out_buf is None")
            return False

        try:
            cl = self.context._cl
            kernel = self._kernels["cat"]
            total = size1 + size2
            global_size = (total,)
            kernel.set_arg(0, in1_buf)
            kernel.set_arg(1, in2_buf)
            kernel.set_arg(2, out_buf)
            kernel.set_arg(3, ctypes.c_int(size1))
            kernel.set_arg(4, ctypes.c_int(size2))
            kernel.set_arg(5, ctypes.c_int(axis_dim))
            kernel.set_arg(6, ctypes.c_int(stride))
            cl.enqueue_nd_range_kernel(self.context.queue, kernel, global_size, None)
            logger.debug(f"cat: completed size1={size1}, size2={size2}")
            return True
        except Exception as e:
            logger.error(f"Cat kernel failed: {e}")
            import traceback

            logger.error(traceback.format_exc())
            return False

    def sdpa(
        self,
        q_buf: Any,
        k_buf: Any,
        v_buf: Any,
        out_buf: Any,
        B: int,
        H: int,
        S: int,
        D: int,
        scale: float,
    ) -> bool:
        """Scaled Dot Product Attention."""
        if not self._initialized:
            logger.error("sdpa: plugin not initialized")
            return False
        self._ensure_kernels()

        # Check for None buffers - critical for attention
        if q_buf is None:
            logger.error("sdpa: q_buf is None")
            return False
        if k_buf is None:
            logger.error("sdpa: k_buf is None")
            return False
        if v_buf is None:
            logger.error("sdpa: v_buf is None")
            return False
        if out_buf is None:
            logger.error("sdpa: out_buf is None")
            return False

        try:
            cl = self.context._cl
            kernel = self._kernels["sdpa"]
            global_size = (S,)
            kernel.set_arg(0, q_buf)
            kernel.set_arg(1, k_buf)
            kernel.set_arg(2, v_buf)
            kernel.set_arg(3, out_buf)
            kernel.set_arg(4, ctypes.c_int(B))
            kernel.set_arg(5, ctypes.c_int(H))
            kernel.set_arg(6, ctypes.c_int(S))
            kernel.set_arg(7, ctypes.c_int(D))
            kernel.set_arg(8, ctypes.c_float(scale))
            cl.enqueue_nd_range_kernel(self.context.queue, kernel, global_size, None)
            logger.debug(f"sdpa: completed B={B}, H={H}, S={S}, D={D}, scale={scale}")
            return True
        except Exception as e:
            logger.error(f"SDPA kernel failed: {e}")
            import traceback

            logger.error(traceback.format_exc())
            return False

    def scale(self, input_buf: Any, out_buf: Any, scale: float, size: int) -> bool:
        """Scale tensor by constant."""
        if not self._initialized:
            logger.error("scale: plugin not initialized")
            return False
        self._ensure_kernels()

        # Check for None buffers
        if input_buf is None:
            logger.error("scale: input_buf is None")
            return False
        if out_buf is None:
            logger.error("scale: out_buf is None")
            return False

        try:
            cl = self.context._cl
            kernel = self._kernels["scale"]
            global_size = (size,)
            kernel.set_arg(0, input_buf)
            kernel.set_arg(1, ctypes.c_float(scale))
            kernel.set_arg(2, out_buf)
            kernel.set_arg(3, ctypes.c_int(size))
            cl.enqueue_nd_range_kernel(self.context.queue, kernel, global_size, None)
            logger.debug(f"scale: completed scale={scale}, size={size}")
            return True
        except Exception as e:
            logger.error(f"Scale kernel failed: {e}")
            import traceback

            logger.error(traceback.format_exc())
            return False

    def gelu(self, input_buf: Any, out_buf: Any, size: int) -> bool:
        """GELU activation."""
        if not self._initialized:
            logger.error("gelu: plugin not initialized")
            return False
        self._ensure_kernels()

        # Check for None buffers
        if input_buf is None:
            logger.error("gelu: input_buf is None")
            return False
        if out_buf is None:
            logger.error("gelu: out_buf is None")
            return False

        try:
            cl = self.context._cl
            kernel = self._kernels["gelu"]
            global_size = (size,)
            kernel.set_arg(0, input_buf)
            kernel.set_arg(1, out_buf)
            kernel.set_arg(2, ctypes.c_int(size))
            cl.enqueue_nd_range_kernel(self.context.queue, kernel, global_size, None)
            logger.debug(f"gelu: completed size={size}")
            return True
        except Exception as e:
            logger.error(f"GELU kernel failed: {e}")
            import traceback

            logger.error(traceback.format_exc())
            return False

    def fused_add_rms_norm(
        self,
        input_buf: Any,
        residual_buf: Any,
        weight_buf: Any,
        out_buf: Any,
        rows: int,
        cols: int,
        eps: float,
    ) -> bool:
        """Fused add + RMS normalization."""
        if not self._initialized:
            logger.error("fused_add_rms_norm: plugin not initialized")
            return False
        self._ensure_kernels()

        # Check for None buffers
        if input_buf is None:
            logger.error("fused_add_rms_norm: input_buf is None")
            return False
        if residual_buf is None:
            logger.error("fused_add_rms_norm: residual_buf is None")
            return False
        if weight_buf is None:
            logger.error("fused_add_rms_norm: weight_buf is None")
            return False
        if out_buf is None:
            logger.error("fused_add_rms_norm: out_buf is None")
            return False

        try:
            cl = self.context._cl
            kernel = self._kernels["fused_add_rms_norm"]
            global_size = (rows,)
            kernel.set_arg(0, input_buf)
            kernel.set_arg(1, residual_buf)
            kernel.set_arg(2, weight_buf)
            kernel.set_arg(3, out_buf)
            kernel.set_arg(4, ctypes.c_int(cols))
            kernel.set_arg(5, ctypes.c_float(eps))
            cl.enqueue_nd_range_kernel(self.context.queue, kernel, global_size, None)
            logger.debug(f"fused_add_rms_norm: completed rows={rows}, cols={cols}, eps={eps}")
            return True
        except Exception as e:
            logger.error(f"Fused Add RMS Norm kernel failed: {e}")
            import traceback

            logger.error(traceback.format_exc())
            return False

    def slice(
        self,
        src_buffer: Any,
        dst_buffer: Any,
        start_indices: List[int],
        slice_shapes: List[int],
        strides: List[int],
        ndim: int,
        size: int,
    ) -> bool:
        """Tensor slice operation for OpenCL.

        Args:
            src_buffer: Source OpenCL buffer
            dst_buffer: Destination OpenCL buffer
            start_indices: Starting indices for each dimension
            slice_shapes: Shape of the output slice
            strides: Strides for the input tensor
            ndim: Number of dimensions
            size: Total size of the output slice

        Returns:
            True if operation succeeded, False otherwise
        """
        if not self._initialized:
            logger.error(f"[{_ts()}] slice: plugin not initialized")
            return False

        # Validateste ndim - OpenCL kernel supports up to 4 dimensions
        if ndim > 4:
            logger.error(f"[{_ts()}] slice: ndim={ndim} > 4 not supported by OpenCL kernel")
            return False
        if ndim < 1:
            logger.error(f"[{_ts()}] slice: ndim={ndim} must be >= 1")
            return False

        self._ensure_kernels()

        # Check for None buffers
        if src_buffer is None:
            logger.error(f"[{_ts()}] slice: src_buffer is None")
            return False
        if dst_buffer is None:
            logger.error(f"[{_ts()}] slice: dst_buffer is None")
            return False

        ts_start = time.time()
        logger.debug(
            f"[{_ts()}] slice START: ndim={ndim}, size={size}, start={start_indices}, shape={slice_shapes}"
        )

        try:
            cl = self.context._cl
            kernel = self._kernels["slice"]
            global_size = (size,)

            # Allocate and copy index/stride arrays to device
            start_buf = cl.Buffer(
                self.context.context,
                cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR,
                hostbuf=array.array("i", start_indices),
            )
            shape_buf = cl.Buffer(
                self.context.context,
                cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR,
                hostbuf=array.array("i", slice_shapes),
            )
            strides_buf = cl.Buffer(
                self.context.context,
                cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR,
                hostbuf=array.array("i", strides),
            )

            kernel.set_arg(0, src_buffer)
            kernel.set_arg(1, dst_buffer)
            kernel.set_arg(2, start_buf)
            kernel.set_arg(3, shape_buf)
            kernel.set_arg(4, strides_buf)
            kernel.set_arg(5, ctypes.c_int(ndim))
            kernel.set_arg(6, ctypes.c_int(size))

            cl.enqueue_nd_range_kernel(self.context.queue, kernel, global_size, None)
            self.context.queue.finish()  # Synchronize to ensure completion

            ts_end = time.time()
            logger.debug(f"[{_ts()}] slice END: dt={ts_end - ts_start:.4f}s")
            return True
        except Exception as e:
            logger.error(f"[{_ts()}] slice ERROR: {e}")
            import traceback

            logger.error(traceback.format_exc())
            return False

    def set_slice(
        self,
        src_buffer: Any,
        dst_buffer: Any,
        start_indices: List[int],
        slice_shapes: List[int],
        strides: List[int],
        ndim: int,
        size: int,
    ) -> bool:
        """Tensor set_slice operation for OpenCL (write slice to destination).

        Args:
            src_buffer: Source OpenCL buffer (the slice data)
            dst_buffer: Destination OpenCL buffer (the larger tensor)
            start_indices: Starting indices for each dimension in destination
            slice_shapes: Shape of the source slice
            strides: Strides for the destination tensor
            ndim: Number of dimensions
            size: Total size of the source slice

        Returns:
            True if operation succeeded, False otherwise
        """
        if not self._initialized:
            logger.error(f"[{_ts()}] set_slice: plugin not initialized")
            return False

        # Validateste ndim - OpenCL kernel supports up to 4 dimensions
        if ndim > 4:
            logger.error(f"[{_ts()}] set_slice: ndim={ndim} > 4 not supported by OpenCL kernel")
            return False
        if ndim < 1:
            logger.error(f"[{_ts()}] set_slice: ndim={ndim} must be >= 1")
            return False

        self._ensure_kernels()

        # Check for None buffers
        if src_buffer is None:
            logger.error(f"[{_ts()}] set_slice: src_buffer is None")
            return False
        if dst_buffer is None:
            logger.error(f"[{_ts()}] set_slice: dst_buffer is None")
            return False

        ts_start = time.time()
        logger.debug(
            f"[{_ts()}] set_slice START: ndim={ndim}, size={size}, start={start_indices}, shape={slice_shapes}"
        )

        try:
            cl = self.context._cl
            kernel = self._kernels["set_slice"]
            global_size = (size,)

            # Allocate and copy index/stride arrays to device
            start_buf = cl.Buffer(
                self.context.context,
                cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR,
                hostbuf=array.array("i", start_indices),
            )
            shape_buf = cl.Buffer(
                self.context.context,
                cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR,
                hostbuf=array.array("i", slice_shapes),
            )
            strides_buf = cl.Buffer(
                self.context.context,
                cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR,
                hostbuf=array.array("i", strides),
            )

            kernel.set_arg(0, src_buffer)
            kernel.set_arg(1, dst_buffer)
            kernel.set_arg(2, start_buf)
            kernel.set_arg(3, shape_buf)
            kernel.set_arg(4, strides_buf)
            kernel.set_arg(5, ctypes.c_int(ndim))
            kernel.set_arg(6, ctypes.c_int(size))

            cl.enqueue_nd_range_kernel(self.context.queue, kernel, global_size, None)
            self.context.queue.finish()  # Synchronize to ensure completion

            ts_end = time.time()
            logger.debug(f"[{_ts()}] set_slice END: dt={ts_end - ts_start:.4f}s")
            return True
        except Exception as e:
            logger.error(f"[{_ts()}] set_slice ERROR: {e}")
            import traceback

            logger.error(traceback.format_exc())
            return False

    def reshape_copy(self, input_buf: Any, out_buf: Any, size: int) -> bool:
        """
        Reshape copy kernel - copies data from input to output buffer.
        Used for reshape operations where data layout is contiguous row-major.

        Args:
            input_buf: Source OpenCL buffer
            out_buf: Destination OpenCL buffer
            size: Number of float32 elements to copy

        Returns:
            True if operation succeeded, False otherwise
        """
        if not self._initialized:
            logger.error(f"[{_ts()}] reshape_copy: plugin not initialized")
            return False

        self._ensure_kernels()

        # Check for None buffers
        if input_buf is None:
            logger.error(f"[{_ts()}] reshape_copy: input_buf is None")
            return False
        if out_buf is None:
            logger.error(f"[{_ts()}] reshape_copy: out_buf is None")
            return False

        ts_start = time.time()
        logger.debug(f"[{_ts()}] reshape_copy START: size={size}")

        try:
            cl = self.context._cl
            kernel = self._kernels["reshape_copy"]
            global_size = (size,)

            kernel.set_arg(0, input_buf)
            kernel.set_arg(1, out_buf)
            kernel.set_arg(2, ctypes.c_int(size))

            cl.enqueue_nd_range_kernel(self.context.queue, kernel, global_size, None)
            self.context.queue.finish()

            ts_end = time.time()
            logger.debug(f"[{_ts()}] reshape_copy END: dt={ts_end - ts_start:.4f}s")
            return True
        except Exception as e:
            logger.error(f"[{_ts()}] reshape_copy ERROR: {e}")
            import traceback

            logger.error(traceback.format_exc())
            return False

    def transpose_2d(self, input_buf: Any, out_buf: Any, rows: int, cols: int) -> bool:
        """
        Transpose 2D matrix: out[i,j] = input[j,i]

        Args:
            input_buf: Source OpenCL buffer (row-major, shape [rows, cols])
            out_buf: Destination OpenCL buffer (row-major, shape [cols, rows])
            rows: Number of rows in input
            cols: Number of columns in input

        Returns:
            True if operation succeeded, False otherwise
        """
        if not self._initialized:
            logger.error(f"[{_ts()}] transpose_2d: plugin not initialized")
            return False

        self._ensure_kernels()

        # Check for None buffers
        if input_buf is None:
            logger.error(f"[{_ts()}] transpose_2d: input_buf is None")
            return False
        if out_buf is None:
            logger.error(f"[{_ts()}] transpose_2d: out_buf is None")
            return False

        ts_start = time.time()
        logger.debug(f"[{_ts()}] transpose_2d START: rows={rows}, cols={cols}")

        try:
            cl = self.context._cl
            kernel = self._kernels["transpose_2d"]
            global_size = (rows, cols)

            kernel.set_arg(0, input_buf)
            kernel.set_arg(1, out_buf)
            kernel.set_arg(2, ctypes.c_int(rows))
            kernel.set_arg(3, ctypes.c_int(cols))

            cl.enqueue_nd_range_kernel(self.context.queue, kernel, global_size, None)
            self.context.queue.finish()

            ts_end = time.time()
            logger.debug(f"[{_ts()}] transpose_2d END: dt={ts_end - ts_start:.4f}s")
            return True
        except Exception as e:
            logger.error(f"[{_ts()}] transpose_2d ERROR: {e}")
            import traceback

            logger.error(traceback.format_exc())
            return False

    def permute_4d(
        self,
        input_buf: Any,
        out_buf: Any,
        perm: List[int],
        in_shape: List[int],
        out_shape: List[int],
        in_strides: List[int],
        out_strides: List[int],
        total_size: int,
    ) -> bool:
        """
        Permute 4D tensor according to permutation array.

        Args:
            input_buf: Source OpenCL buffer
            out_buf: Destination OpenCL buffer
            perm: Permutation array (e.g., [0, 2, 1, 3] for NHWC -> NCHW)
            in_shape: Shape of input tensor [N, H, W, C]
            out_shape: Shape of output tensor after permutation
            in_strides: Strides for input tensor
            out_strides: Strides for output tensor
            total_size: Total number of elements

        Returns:
            True if operation succeeded, False otherwise
        """
        if not self._initialized:
            logger.error(f"[{_ts()}] permute_4d: plugin not initialized")
            return False

        # Validateste perm
        if len(perm) != 4:
            logger.error(f"[{_ts()}] permute_4d: perm must have 4 elements, got {len(perm)}")
            return False

        self._ensure_kernels()

        # Check for None buffers
        if input_buf is None:
            logger.error(f"[{_ts()}] permute_4d: input_buf is None")
            return False
        if out_buf is None:
            logger.error(f"[{_ts()}] permute_4d: out_buf is None")
            return False

        ts_start = time.time()
        logger.debug(
            f"[{_ts()}] permute_4d START: perm={perm}, in_shape={in_shape}, out_shape={out_shape}"
        )

        try:
            cl = self.context._cl
            kernel = self._kernels["permute_4d"]
            global_size = (total_size,)

            # Allocate and copy arrays to device
            perm_buf = cl.Buffer(
                self.context.context,
                cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR,
                hostbuf=array.array("i", perm),
            )
            in_shape_buf = cl.Buffer(
                self.context.context,
                cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR,
                hostbuf=array.array("i", in_shape),
            )
            out_shape_buf = cl.Buffer(
                self.context.context,
                cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR,
                hostbuf=array.array("i", out_shape),
            )
            in_strides_buf = cl.Buffer(
                self.context.context,
                cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR,
                hostbuf=array.array("i", in_strides),
            )
            out_strides_buf = cl.Buffer(
                self.context.context,
                cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR,
                hostbuf=array.array("i", out_strides),
            )

            kernel.set_arg(0, input_buf)
            kernel.set_arg(1, out_buf)
            kernel.set_arg(2, perm_buf)
            kernel.set_arg(3, in_shape_buf)
            kernel.set_arg(4, out_shape_buf)
            kernel.set_arg(5, in_strides_buf)
            kernel.set_arg(6, out_strides_buf)
            kernel.set_arg(7, ctypes.c_int(total_size))

            cl.enqueue_nd_range_kernel(self.context.queue, kernel, global_size, None)
            self.context.queue.finish()

            ts_end = time.time()
            logger.debug(f"[{_ts()}] permute_4d END: dt={ts_end - ts_start:.4f}s")
            return True
        except Exception as e:
            logger.error(f"[{_ts()}] permute_4d ERROR: {e}")
            import traceback

            logger.error(traceback.format_exc())
            return False

    def im2col(
        self,
        input_buf: Any,
        col_buf: Any,
        N: int,
        C: int,
        H: int,
        W: int,
        KH: int,
        KW: int,
        stride_h: int,
        stride_w: int,
        pad_h: int,
        pad_w: int,
        H_out: int,
        W_out: int,
    ) -> bool:
        """
        im2col transformation for Conv2d.
        Transforms input [N, C, H, W] into columns for GEMM.

        Args:
            input_buf: Input buffer [N, C, H, W]
            col_buf: Output column buffer [N * C * KH * KW, H_out * W_out]
            N, C, H, W: Input dimensions
            KH, KW: Kernel dimensions
            stride_h, stride_w: Strides
            pad_h, pad_w: Padding
            H_out, W_out: Output dimensions

        Returns:
            True if operation succeeded
        """
        if not self._initialized:
            logger.error(f"[{_ts()}] im2col: plugin not initialized")
            return False

        self._ensure_kernels()

        if input_buf is None or col_buf is None:
            logger.error(f"[{_ts()}] im2col: buffer is None")
            return False

        ts_start = time.time()
        logger.debug(f"[{_ts()}] im2col START: N={N}, C={C}, H={H}, W={W}, KH={KH}, KW={KW}")

        try:
            cl = self.context._cl
            kernel = self._kernels["im2col"]
            total = N * C * KH * KW * H_out * W_out
            global_size = (total,)

            kernel.set_arg(0, input_buf)
            kernel.set_arg(1, col_buf)
            kernel.set_arg(2, ctypes.c_int(N))
            kernel.set_arg(3, ctypes.c_int(C))
            kernel.set_arg(4, ctypes.c_int(H))
            kernel.set_arg(5, ctypes.c_int(W))
            kernel.set_arg(6, ctypes.c_int(KH))
            kernel.set_arg(7, ctypes.c_int(KW))
            kernel.set_arg(8, ctypes.c_int(stride_h))
            kernel.set_arg(9, ctypes.c_int(stride_w))
            kernel.set_arg(10, ctypes.c_int(pad_h))
            kernel.set_arg(11, ctypes.c_int(pad_w))
            kernel.set_arg(12, ctypes.c_int(H_out))
            kernel.set_arg(13, ctypes.c_int(W_out))

            cl.enqueue_nd_range_kernel(self.context.queue, kernel, global_size, None)
            self.context.queue.finish()

            ts_end = time.time()
            logger.debug(f"[{_ts()}] im2col END: dt={ts_end - ts_start:.4f}s")
            return True
        except Exception as e:
            logger.error(f"[{_ts()}] im2col ERROR: {e}")
            import traceback

            logger.error(traceback.format_exc())
            return False

    def add_bias(self, output_buf: Any, bias_buf: Any, N: int, C: int, H: int, W: int) -> bool:
        """
        Add bias to Conv2d output.

        Args:
            output_buf: Output buffer [N, C, H, W]
            bias_buf: Bias buffer [C]
            N, C, H, W: Output dimensions

        Returns:
            True if operation succeeded
        """
        if not self._initialized:
            logger.error(f"[{_ts()}] add_bias: plugin not initialized")
            return False

        self._ensure_kernels()

        if output_buf is None or bias_buf is None:
            logger.error(f"[{_ts()}] add_bias: buffer is None")
            return False

        ts_start = time.time()
        logger.debug(f"[{_ts()}] add_bias START: N={N}, C={C}, H={H}, W={W}")

        try:
            cl = self.context._cl
            kernel = self._kernels["add_bias"]
            total = N * C * H * W
            global_size = (total,)

            kernel.set_arg(0, output_buf)
            kernel.set_arg(1, bias_buf)
            kernel.set_arg(2, ctypes.c_int(N))
            kernel.set_arg(3, ctypes.c_int(C))
            kernel.set_arg(4, ctypes.c_int(H))
            kernel.set_arg(5, ctypes.c_int(W))

            cl.enqueue_nd_range_kernel(self.context.queue, kernel, global_size, None)
            self.context.queue.finish()

            ts_end = time.time()
            logger.debug(f"[{_ts()}] add_bias END: dt={ts_end - ts_start:.4f}s")
            return True
        except Exception as e:
            logger.error(f"[{_ts()}] add_bias ERROR: {e}")
            import traceback

            logger.error(traceback.format_exc())
            return False

    def cleanup(self):
        """Cleanup resources."""
        if self.context:
            self.context.synchronize()
        self._initialized = False


def create_intel_opencl_plugin() -> IntelOpenCLPlugin:
    """Factory function to create Intel OpenCL plugin."""
    return IntelOpenCLPlugin()
