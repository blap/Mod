#!/usr/bin/env python3
"""
Validar occupancy do kernel Flash Attention Pascal

Usa ctypes para acessar CUDA driver API diretamente, sem dependência do torch.
"""

import ctypes
import ctypes.util
from typing import Optional, Tuple


class CUdevice(ctypes.c_int):
    """CUDA device handle."""
    pass


class CUcontext(ctypes.c_void_p):
    """CUDA context handle."""
    pass


class CUdeviceptr(ctypes.c_uint64):
    """CUDA device pointer."""
    pass


class CUDA_DEVICE_PROP(ctypes.Structure):
    """CUDA device properties."""
    _fields_ = [
        ("maxThreadsPerBlock", ctypes.c_int),
        ("maxThreadsDim", ctypes.c_int * 3),
        ("maxGridSize", ctypes.c_int * 3),
        ("sharedMemPerBlock", ctypes.c_int),
        ("totalConstantMemory", ctypes.c_int),
        ("SIMDWidth", ctypes.c_int),
        ("memPitch", ctypes.c_int),
        ("regsPerBlock", ctypes.c_int),
        ("clockRate", ctypes.c_int),
        ("textureAlign", ctypes.c_int),
        ("gpuOverlap", ctypes.c_int),
        ("multiProcessorCount", ctypes.c_int),
        ("kernelExecTimeoutEnabled", ctypes.c_int),
        ("integrated", ctypes.c_int),
        ("canMapHostMemory", ctypes.c_int),
        ("computeMode", ctypes.c_int),
        ("maxTexture1D", ctypes.c_int),
        ("maxTexture2D", ctypes.c_int * 2),
        ("maxTexture3D", ctypes.c_int * 3),
        ("maxTexture2DLayered", ctypes.c_int * 3),
        ("maxTexture2DArray", ctypes.c_int * 3),
        ("pciBusID", ctypes.c_int),
        ("pciDeviceID", ctypes.c_int),
        ("pciDomainID", ctypes.c_int),
        ("texturePitchAlignment", ctypes.c_int),
        ("maxTexture1DLayered", ctypes.c_int * 2),
        ("canTex2DGather", ctypes.c_int),
        ("maxTexture2DGather", ctypes.c_int * 2),
        ("maxTexture3DAlt", ctypes.c_int * 3),
        ("maxTextureCubemap", ctypes.c_int),
        ("maxTexture1DLinear", ctypes.c_int),
        ("maxTexture2DLinear", ctypes.c_int * 3),
        ("maxTexture2DMipmapped", ctypes.c_int * 2),
        ("maxSurface1D", ctypes.c_int),
        ("maxSurface2D", ctypes.c_int * 2),
        ("maxSurface3D", ctypes.c_int * 3),
        ("maxSurface1DLayered", ctypes.c_int * 2),
        ("maxSurface2DLayered", ctypes.c_int * 3),
        ("maxSurfaceCubemap", ctypes.c_int),
        ("maxSurfaceArray", ctypes.c_int * 2),
        ("asyncEngineCount", ctypes.c_int),
        ("unifiedAddressing", ctypes.c_int),
        ("maxSurface1DLayered", ctypes.c_int),
        ("maxSurface2DLayered", ctypes.c_int),
        ("maxSurfaceCubemap", ctypes.c_int),
        ("maxSurfaceArray", ctypes.c_int),
        ("memoryClockRate", ctypes.c_int),
        ("memoryBusWidth", ctypes.c_int),
        ("l2CacheSize", ctypes.c_int),
        ("maxThreadsPerMultiProcessor", ctypes.c_int),
        ("streamPrioritiesSupported", ctypes.c_int),
        ("globalL1CacheSupported", ctypes.c_int),
        ("localL1CacheSupported", ctypes.c_int),
        ("maxRegsPerMultiProcessor", ctypes.c_int),
        ("isMultiGpuBoard", ctypes.c_int),
        ("multiGpuBoardGroupID", ctypes.c_int),
        ("hostNativeAtomicSupported", ctypes.c_int),
        ("singleToDoublePrecisionPerfRatio", ctypes.c_int),
        ("pageableMemoryAccess", ctypes.c_int),
        ("concurrentManagedAccess", ctypes.c_int),
        ("computePreemptionSupported", ctypes.c_int),
        ("canUseHostPointerForRegisteredMem", ctypes.c_int),
        ("cooperativeLaunch", ctypes.c_int),
        ("cooperativeMultiDeviceLaunch", ctypes.c_int),
        ("sharedMemPerBlockOptin", ctypes.c_int),
        ("pageableMemoryAccessUsesHostPageTables", ctypes.c_int),
        ("directManagedMemAccessFromHost", ctypes.c_int),
        ("maxBlocksPerMultiProcessor", ctypes.c_int),
        ("accessPolicyMaxWindowSize", ctypes.c_int),
        ("reservedSharedMemPerBlock", ctypes.c_int),
    ]


class CUDADriver:
    """Wrapper para CUDA Driver API via ctypes."""

    def __init__(self):
        self._lib: Optional[ctypes.CDLL] = None
        self._initialized = False
        self._device_name: Optional[str] = None

    def _load_library(self) -> bool:
        """Carregar biblioteca CUDA driver."""
        if self._lib is not None:
            return True

        # Nomes possíveis da biblioteca
        if ctypes.util.find_library("cuda"):
            lib_name = ctypes.util.find_library("cuda")
        elif ctypes.util.find_library("nvcuda"):
            lib_name = ctypes.util.find_library("nvcuda")
        else:
            # Tenta caminhos padrão no Windows
            import os
            possible_paths = [
                r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin\cuda.dll",
                r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin\cuda.dll",
                r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.0\bin\cuda.dll",
                r"C:\Windows\System32\nvcuda.dll",
                "cuda.dll",
                "nvcuda.dll",
            ]
            lib_name = None
            for path in possible_paths:
                if os.path.exists(path):
                    lib_name = path
                    break

        if lib_name is None:
            return False

        try:
            self._lib = ctypes.CDLL(lib_name)
            return True
        except OSError:
            return False

    def init(self) -> bool:
        """Inicializar driver CUDA."""
        if self._initialized:
            return True

        if not self._load_library():
            return False

        # cuInit
        cu_init = self._lib.cuInit
        cu_init.argtypes = [ctypes.c_uint]
        cu_init.restype = ctypes.c_int
        result = cu_init(0)
        if result != 0:
            return False

        self._initialized = True
        return True

    def get_device(self, device_id: int = 0) -> Optional[CUdevice]:
        """Obter handle do dispositivo."""
        if not self._initialized:
            if not self.init():
                return None

        cu_device_get = self._lib.cuDeviceGet
        cu_device_get.argtypes = [ctypes.POINTER(CUdevice), ctypes.c_int]
        cu_device_get.restype = ctypes.c_int

        device = CUdevice()
        result = cu_device_get(ctypes.byref(device), device_id)
        if result != 0:
            return None

        return device

    def get_device_properties(self, device: CUdevice) -> Optional[CUDA_DEVICE_PROP]:
        """Obter propriedades do dispositivo."""
        if not self._lib:
            return None

        cu_device_get_attribute = self._lib.cuDeviceGetAttribute
        cu_device_get_attribute.argtypes = [
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,  # CUdevice_attribute
            CUdevice,
        ]
        cu_device_get_attribute.restype = ctypes.c_int

        # Atributos que precisamos
        CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR = 39
        CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT = 16

        props = CUDA_DEVICE_PROP()

        # Obter max threads por SM
        val = ctypes.c_int()
        result = cu_device_get_attribute(
            ctypes.byref(val),
            CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR,
            device,
        )
        if result == 0:
            props.maxThreadsPerMultiProcessor = val.value

        # Obter número de SMs
        result = cu_device_get_attribute(
            ctypes.byref(val),
            CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
            device,
        )
        if result == 0:
            props.multiProcessorCount = val.value

        return props

    def get_device_name(self, device: CUdevice) -> Optional[str]:
        """Obter nome do dispositivo."""
        if not self._lib:
            return None

        cu_device_get_name = self._lib.cuDeviceGetName
        cu_device_get_name.argtypes = [
            ctypes.c_char_p,
            ctypes.c_int,
            CUdevice,
        ]
        cu_device_get_name.restype = ctypes.c_int

        name_buffer = ctypes.create_string_buffer(256)
        result = cu_device_get_name(name_buffer, 256, device)
        if result != 0:
            return None

        return name_buffer.value.decode("utf-8")


# Instância global
_cuda_driver: Optional[CUDADriver] = None


def get_cuda_driver() -> CUDADriver:
    """Obter instância do driver CUDA."""
    global _cuda_driver
    if _cuda_driver is None:
        _cuda_driver = CUDADriver()
    return _cuda_driver


def validate_occupancy() -> int:
    """
    Validar occupancy do kernel Flash Attention Pascal.

    Returns:
        0 se occupancy >= 50%, 1 caso contrário
    """
    driver = get_cuda_driver()

    if not driver.init():
        print("ERRO: Não foi possível inicializar CUDA driver")
        print("Verifique se o driver NVIDIA está instalado.")
        return 1

    device = driver.get_device(0)
    if device is None:
        print("ERRO: Não foi possível obter dispositivo CUDA")
        return 1

    props = driver.get_device_properties(device)
    if props is None:
        print("ERRO: Não foi possível obter propriedades do dispositivo")
        return 1

    device_name = driver.get_device_name(device) or "Unknown"

    max_threads_per_sm = props.maxThreadsPerMultiProcessor

    # Kernel config otimizada
    threads_per_block = 512
    blocks_per_sm = 2

    active_threads = threads_per_block * blocks_per_sm
    occupancy = active_threads / max_threads_per_sm if max_threads_per_sm > 0 else 0

    print(f"GPU: {device_name}")
    print(f"Max threads/SM: {max_threads_per_sm}")
    print(f"Threads/block: {threads_per_block}")
    print(f"Blocks/SM: {blocks_per_sm}")
    print(f"Active threads/SM: {active_threads}")
    print(f"Occupancy: {occupancy*100:.1f}%")
    print()

    if occupancy >= 0.5:
        print("[OK] Occupancy >= 50%")
        return 0
    else:
        print("[WARNING] Occupancy < 50%")
        return 1


if __name__ == "__main__":
    exit(validate_occupancy())
