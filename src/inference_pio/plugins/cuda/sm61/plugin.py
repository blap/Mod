import ctypes
import logging

from ..utils.lib_loader import load_backend_lib
from ..base import CUDABasePlugin

logger = logging.getLogger(__name__)


def _test_cuda_memory(lib) -> bool:
    """
    Test CUDA memory allocation to verify functionality.
    Returns True if CUDA is working, False otherwise.
    """
    if not lib:
        return False

    try:
        # Setup function signatures first (critical!)
        # Use CTensor pointer type for compatibility with backend
        from ....core.engine.backend import CTensor

        lib.create_tensor.restype = ctypes.POINTER(CTensor)
        lib.create_tensor.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
        lib.free_tensor.argtypes = [ctypes.POINTER(CTensor)]
        lib.tensor_fill.argtypes = [ctypes.POINTER(CTensor), ctypes.c_float]
        lib.tensor_get_data.argtypes = [
            ctypes.POINTER(CTensor),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
        ]

        # Test 1: Create a small tensor (1KB)
        test_size = 256  # 256 floats = 1KB
        c_shape = (ctypes.c_int * 1)(test_size)

        # Try to allocate on device 0
        tensor_ptr = lib.create_tensor(c_shape, 1, 0)

        if not tensor_ptr:
            logger.warning("CUDA memory test failed: create_tensor returned NULL")
            return False

        # Test 2: Fill with data using tensor_fill (safer than load_data)
        try:
            lib.tensor_fill(tensor_ptr, 1.0)
        except Exception as e:
            logger.warning(f"CUDA memory test failed at tensor_fill: {e}")
            lib.free_tensor(tensor_ptr)
            return False

        # Test 3: Read back data
        result = (ctypes.c_float * test_size)()
        lib.tensor_get_data(tensor_ptr, result, test_size)

        # Check if all values are 1.0
        all_ones = all(abs(v - 1.0) < 1e-5 for v in result)

        # Clean up
        lib.free_tensor(tensor_ptr)

        if not all_ones:
            logger.warning("CUDA memory test failed: Data mismatch")
            return False

        logger.info("CUDA memory test passed successfully")
        return True

    except Exception as e:
        logger.warning(f"CUDA memory test failed with exception: {e}")
        return False


class CUDASM61Plugin(CUDABasePlugin):
    """
    Optimized CUDA Plugin for Pascal architecture (SM 6.1).
    Specifically tuned for GTX 10xx series and MX330.
    """

    def __init__(self):
        self.lib = None
        self._load_library()

    def _load_library(self):
        try:
            # Use standardized loader with specific target
            self.lib = load_backend_lib("cuda", specific_target="sm61")
            logger.info("Loaded optimized CUDA SM61 (Pascal) backend")

            # Setup signatures
            from ....core.engine.backend import CTensor

            self.lib.create_tensor.restype = ctypes.POINTER(CTensor)
            self.lib.create_tensor.argtypes = [
                ctypes.POINTER(ctypes.c_int),
                ctypes.c_int,
                ctypes.c_int,
            ]
            self.lib.free_tensor.argtypes = [ctypes.POINTER(CTensor)]

        except Exception as e:
            logger.warning(f"Failed to load CUDA SM61 backend: {e}")
            logger.info("Falling back to generic CUDA backend")
            try:
                self.lib = load_backend_lib("cuda")
            except Exception as e2:
                logger.error(f"Failed to load generic CUDA backend: {e2}")

    def initialize(self, **kwargs) -> bool:
        if not self.lib:
            return False

        # Test CUDA memory allocation
        if not _test_cuda_memory(self.lib):
            logger.warning("CUDA SM61 plugin initialization failed memory test")
            return False

        logger.info("CUDA SM61 (Pascal) plugin initialized successfully")
        return True

    def get_device_info(self) -> dict:
        return {
            "vendor": "NVIDIA",
            "backend": "CUDA",
            "architecture": "Pascal (SM 6.1)",
            "optimized": True,
        }
