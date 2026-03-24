import ctypes
import logging
from typing import List

from .utils.lib_loader import load_backend_lib
from ..base.gpu_interface import GPUHardwareInterface

logger = logging.getLogger(__name__)


class IntelBasePlugin(GPUHardwareInterface):
    """
    Standard Intel GPU Plugin utilizing OpenCL backend.
    Supports both native DLL and pyopencl-based execution.
    """

    def __init__(self):
        self.lib = None
        self.opencl_plugin = None
        self._use_opencl = False
        self._initialized = False
        self._load_library()

    def _load_library(self):
        """Try to load Intel backend, fallback to OpenCL."""
        # Try 1: Native DLL
        try:
            self.lib = load_backend_lib("intel")
            self._setup_signatures()
            logger.info("Loaded Intel native backend DLL")
        except Exception as e:
            logger.info(f"Intel native DLL not available: {e}")

        # Try 2: OpenCL
        if not self.lib:
            try:
                from .opencl_plugin import IntelOpenCLPlugin

                self.opencl_plugin = IntelOpenCLPlugin()
                if self.opencl_plugin.initialize():
                    self._use_opencl = True
                    logger.info("Initialized Intel OpenCL backend")
            except Exception as e:
                logger.warning(f"Failed to initialize Intel OpenCL: {e}")

    def _setup_signatures(self):
        """Setup ctypes function signatures."""
        if not self.lib:
            return
        self.lib.create_tensor.restype = ctypes.c_void_p
        self.lib.create_tensor.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
        self.lib.free_tensor.argtypes = [ctypes.c_void_p]

    def initialize(self, **kwargs) -> bool:
        """Initialize the plugin."""
        if self._use_opencl:
            self._initialized = self.opencl_plugin is not None
        else:
            self._initialized = self.lib is not None
        return self._initialized

    def get_device_info(self) -> dict:
        """Get device information."""
        if self._use_opencl and self.opencl_plugin:
            info = self.opencl_plugin.get_device_info()
            info["vendor"] = "Intel"
            info["backend"] = "OpenCL"
            return info
        return {"vendor": "Intel", "backend": "OpenCL (fallback)"}

    def allocate(self, size_bytes: int):
        """Allocate memory."""
        if self._use_opencl:
            if self.opencl_plugin:
                return self.opencl_plugin.allocate(size_bytes)
            return None

        if not self.lib:
            return None
        elements = size_bytes // 4
        if elements == 0:
            elements = 1
        shape = (ctypes.c_int * 1)(elements)
        return self.lib.create_tensor(shape, 1, 0)

    def free(self, ptr):
        """Free memory."""
        if self._use_opencl:
            if self.opencl_plugin:
                self.opencl_plugin.free(ptr)
            return

        if self.lib and ptr:
            self.lib.free_tensor(ptr)

    def memcpy_h2d(self, dst_ptr, src_data: List[float], size_bytes: int):
        """Copy data from host to device."""
        if self._use_opencl:
            if self.opencl_plugin:
                self.opencl_plugin.memcpy_h2d(dst_ptr, src_data, size_bytes)
            return

        if not self.lib:
            return
        c_float_p = ctypes.POINTER(ctypes.c_float)
        if hasattr(src_data, "ctypes"):
            data_ptr = src_data.ctypes.data_as(c_float_p)
        else:
            c_data = (ctypes.c_float * len(src_data))(*src_data)
            data_ptr = c_data
        self.lib.tensor_load_data(dst_ptr, data_ptr, size_bytes // 4)

    def memcpy_d2h(self, dst_data, src_ptr, size_bytes: int):
        """Copy data from device to host."""
        if self._use_opencl:
            if self.opencl_plugin:
                return self.opencl_plugin.memcpy_d2h(dst_data, src_ptr, size_bytes)
            return None

        if not self.lib:
            return None
        self.lib.tensor_get_data(src_ptr, dst_data, size_bytes // 4)

    def synchronize(self):
        """Synchronize operations."""
        if self._use_opencl:
            if self.opencl_plugin:
                self.opencl_plugin.synchronize()
            return
        # Native backend sync is implicit

    def matmul(self, a, b, c, M: int, N: int, K: int):
        """Matrix multiplication."""
        if self._use_opencl:
            if self.opencl_plugin:
                self.opencl_plugin.matmul(a, b, c, M, N, K)
            return

        if self.lib:
            self.lib.tensor_matmul(a, b, c)

    def fill(self, buffer, value: float, size: int):
        """Fill buffer with value."""
        if self._use_opencl:
            if self.opencl_plugin:
                self.opencl_plugin.fill(buffer, value, size)
            return

        # Native: create temp tensor and fill
        if self.lib:
            shape = (ctypes.c_int * 1)(size)
            tensor = self.lib.create_tensor(shape, 1, 0)
            self.lib.tensor_fill(tensor, value)
            # Copy to buffer
            self.memcpy_h2d(buffer, [value] * size, size * 4)
            self.lib.free_tensor(tensor)

    def add(self, a, b, out, size: int):
        """Element-wise addition."""
        if self._use_opencl:
            if self.opencl_plugin:
                self.opencl_plugin.add(a, b, out, size)
            return

        if self.lib:
            self.lib.tensor_add(a, b, out)

    def mul(self, a, b, out, size: int):
        """Element-wise multiplication."""
        if self._use_opencl:
            if self.opencl_plugin:
                self.opencl_plugin.mul(a, b, out, size)
            return

        if self.lib:
            self.lib.tensor_mul(a, b, out)

    def softmax(self, input_buf, out, rows: int, cols: int):
        """Softmax activation."""
        if self._use_opencl:
            if self.opencl_plugin:
                self.opencl_plugin.softmax(input_buf, out, rows, cols)
            return

        if self.lib:
            self.lib.tensor_softmax(input_buf, out)

    def silu(self, input_buf, out, size: int):
        """SiLU activation."""
        if self._use_opencl:
            if self.opencl_plugin:
                self.opencl_plugin.silu(input_buf, out, size)
            return

        if self.lib:
            self.lib.tensor_silu(input_buf, out)

    def rms_norm(self, input_buf, weight_buf, out, rows: int, cols: int, eps: float):
        """RMS normalization."""
        if self._use_opencl:
            if self.opencl_plugin:
                self.opencl_plugin.rms_norm(input_buf, weight_buf, out, rows, cols, eps)
            return

        if self.lib:
            self.lib.tensor_rms_norm(input_buf, weight_buf, out, eps)

    def rope(
        self, q_buf, k_buf, cos_buf, sin_buf, out_q_buf, out_k_buf, B: int, S: int, H: int, D: int
    ):
        """Rotary Position Embedding."""
        if self._use_opencl:
            if self.opencl_plugin:
                self.opencl_plugin.rope(
                    q_buf, k_buf, cos_buf, sin_buf, out_q_buf, out_k_buf, B, S, H, D
                )
            return

    def repeat_kv(self, input_buf, out_buf, B: int, S: int, H_kv: int, D: int, n_rep: int):
        """Repeat KV heads for GQA."""
        if self._use_opencl:
            if self.opencl_plugin:
                self.opencl_plugin.repeat_kv(input_buf, out_buf, B, S, H_kv, D, n_rep)
            return

    def argmax(self, input_buf, out_buf, rows: int, cols: int):
        """Argmax along last dimension."""
        if self._use_opencl:
            if self.opencl_plugin:
                self.opencl_plugin.argmax(input_buf, out_buf, rows, cols)
            return

    def embed(self, weight_buf, indices_buf, out_buf, num_indices: int, embed_dim: int):
        """Embedding lookup."""
        if self._use_opencl:
            if self.opencl_plugin:
                self.opencl_plugin.embed(weight_buf, indices_buf, out_buf, num_indices, embed_dim)
            return

    def cat(self, in1_buf, in2_buf, out_buf, size1: int, size2: int, axis_dim: int, stride: int):
        """Concatenate tensors."""
        if self._use_opencl:
            if self.opencl_plugin:
                self.opencl_plugin.cat(in1_buf, in2_buf, out_buf, size1, size2, axis_dim, stride)
            return

    def sdpa(self, q_buf, k_buf, v_buf, out_buf, B: int, H: int, S: int, D: int, scale: float):
        """Scaled Dot Product Attention."""
        if self._use_opencl:
            if self.opencl_plugin:
                self.opencl_plugin.sdpa(q_buf, k_buf, v_buf, out_buf, B, H, S, D, scale)
            return

    def slice(self, input_buf, out_buf, start, shape, strides, ndim: int, out_size: int):
        """Extract slice from tensor."""
        if self._use_opencl:
            if self.opencl_plugin:
                self.opencl_plugin.slice(input_buf, out_buf, start, shape, strides, ndim, out_size)
            return

    def set_slice(self, input_buf, dest_buf, start, shape, strides, ndim: int, in_size: int):
        """Write slice to tensor."""
        if self._use_opencl:
            if self.opencl_plugin:
                self.opencl_plugin.set_slice(
                    input_buf, dest_buf, start, shape, strides, ndim, in_size
                )
            return

    def fused_add_rms_norm(
        self, input_buf, residual_buf, weight_buf, out_buf, rows: int, cols: int, eps: float
    ):
        """Fused add + RMS normalization."""
        if self._use_opencl:
            if self.opencl_plugin:
                self.opencl_plugin.fused_add_rms_norm(
                    input_buf, residual_buf, weight_buf, out_buf, rows, cols, eps
                )
            return

    def gelu(self, input_buf, out_buf, size: int):
        """GELU activation."""
        if self._use_opencl:
            if self.opencl_plugin:
                self.opencl_plugin.gelu(input_buf, out_buf, size)
            return

    def scale(self, input_buf, out_buf, scale: float, size: int):
        """Scale tensor by constant."""
        if self._use_opencl:
            if self.opencl_plugin:
                self.opencl_plugin.scale(input_buf, out_buf, scale, size)
            return

    def cleanup(self):
        """Cleanup resources."""
        if self._use_opencl:
            if self.opencl_plugin:
                self.opencl_plugin.cleanup()
        self._initialized = False
