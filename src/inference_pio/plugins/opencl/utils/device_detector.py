"""
Device Detector para OpenCL

Detecta e gerencia dispositivos OpenCL (Intel GPU, AMD GPU, CPU).
Não importa nada de common/, plugins/cpu/, plugins/cuda/, ou models/.
Importa apenas:
- core/engine/backend.py (Tensor, Module)
- plugins/base/interface.py (IPlugin)
"""

import ctypes
import os
import sys
from typing import Any, Dict, List, Optional

# Import do loader OpenCL local
from inference_pio.plugins.opencl.cl_loader import OpenCLLoader
from inference_pio.plugins.opencl.cl_api import OpenCLAPI
from inference_pio.plugins.opencl.cl_constants import (
    CL_DEVICE_TYPE_GPU,
    CL_DEVICE_TYPE_CPU,
    CL_DEVICE_TYPE_ACCELERATOR,
    CL_DEVICE_NAME,
    CL_DEVICE_VENDOR,
    CL_DEVICE_TYPE,
    CL_DEVICE_GLOBAL_MEM_SIZE,
    CL_DEVICE_MAX_COMPUTE_UNITS,
)


class DeviceDetector:
    """
    Detector de dispositivos OpenCL.

    Detecta GPUs Intel, AMD, e CPUs como fallback.
    """

    def __init__(self):
        self.loader: Optional[OpenCLLoader] = None
        self.api: Optional[OpenCLAPI] = None
        self._devices: List[Dict[str, Any]] = []
        self._initialized = False

    def detect_devices(self) -> List[Dict[str, Any]]:
        """
        Detecta todos os dispositivos OpenCL disponíveis.

        Returns:
            Lista de dicionários com informações dos dispositivos.
        """
        self._devices = []

        try:
            # Carregar OpenCL
            self.loader = OpenCLLoader()
            self.api = OpenCLAPI(self.loader.lib)

            # Obter plataformas
            platforms = self.api.get_platform_ids()
            if not platforms:
                return self._devices

            # Obter dispositivos de cada plataforma
            for platform in platforms:
                # GPUs
                gpu_devices = self.api.get_device_ids(platform, CL_DEVICE_TYPE_GPU)
                for device in gpu_devices:
                    info = self._get_device_info(device, "GPU")
                    if info:
                        self._devices.append(info)

                # CPUs
                cpu_devices = self.api.get_device_ids(platform, CL_DEVICE_TYPE_CPU)
                for device in cpu_devices:
                    info = self._get_device_info(device, "CPU")
                    if info:
                        self._devices.append(info)

                # Accelerators
                acc_devices = self.api.get_device_ids(platform, CL_DEVICE_TYPE_ACCELERATOR)
                for device in acc_devices:
                    info = self._get_device_info(device, "ACCELERATOR")
                    if info:
                        self._devices.append(info)

            self._initialized = len(self._devices) > 0
            return self._devices

        except (RuntimeError, OSError):
            # OpenCL não disponível
            self._initialized = False
            return self._devices

    def _get_device_info(self, device_id, device_type: str) -> Optional[Dict[str, Any]]:
        """
        Obtém informações de um dispositivo.

        Args:
            device_id: ID do dispositivo OpenCL
            device_type: Tipo do dispositivo (GPU, CPU, ACCELERATOR)

        Returns:
            Dicionário com informações ou None se falhar.
        """
        if not self.api:
            return None

        try:
            # Obter nome
            name = self._get_device_string(device_id, CL_DEVICE_NAME)
            vendor = self._get_device_string(device_id, CL_DEVICE_VENDOR)

            # Obter memória global
            mem_size = self._get_device_size(device_id, CL_DEVICE_GLOBAL_MEM_SIZE)

            # Obter unidades de computação
            compute_units = self._get_device_int(device_id, CL_DEVICE_MAX_COMPUTE_UNITS)

            return {
                "id": device_id,
                "name": name or f"Unknown {device_type}",
                "vendor": vendor or "Unknown",
                "type": device_type,
                "memory": mem_size // (1024 * 1024) if mem_size else 0,  # Em MB
                "compute_units": compute_units or 0,
            }

        except Exception:
            return None

    def _get_device_string(self, device_id, param: int) -> str:
        """Obtém string de informação do dispositivo."""
        if not self.api or not self.loader:
            return ""

        size = ctypes.c_size_t()
        self.api.lib.clGetDeviceInfo(device_id, param, 0, None, ctypes.byref(size))

        if size.value == 0:
            return ""

        buffer = ctypes.create_string_buffer(size.value)
        self.api.lib.clGetDeviceInfo(device_id, param, size.value, buffer, None)

        return buffer.value.decode("utf-8").strip()

    def _get_device_int(self, device_id, param: int) -> int:
        """Obtém inteiro de informação do dispositivo."""
        if not self.api:
            return 0

        value = ctypes.c_uint()
        self.api.lib.clGetDeviceInfo(device_id, param, ctypes.sizeof(value), ctypes.byref(value), None)
        return value.value

    def _get_device_size(self, device_id, param: int) -> int:
        """Obtém size_t de informação do dispositivo."""
        if not self.api:
            return 0

        value = ctypes.c_size_t()
        self.api.lib.clGetDeviceInfo(device_id, param, ctypes.sizeof(value), ctypes.byref(value), None)
        return value.value

    def get_device_info(self, device: Dict[str, Any]) -> Dict[str, Any]:
        """
        Obtém informações detalhadas de um dispositivo.

        Args:
            device: Dicionário do dispositivo

        Returns:
            Informações detalhadas.
        """
        return device.copy()

    def select_device(
        self,
        prefer_gpu: bool = True,
        vendor: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Seleciona um dispositivo.

        Args:
            prefer_gpu: Preferir GPU sobre CPU
            vendor: Vendor preferencial (Intel, AMD)

        Returns:
            Dispositivo selecionado ou None.
        """
        if not self._devices:
            self.detect_devices()

        if not self._devices:
            return None

        # Filtrar por vendor se especificado
        candidates = self._devices
        if vendor:
            candidates = [d for d in self._devices if vendor.lower() in d.get("vendor", "").lower()]

        if not candidates:
            candidates = self._devices

        # Preferir GPU
        if prefer_gpu:
            gpus = [d for d in candidates if d.get("type") == "GPU"]
            if gpus:
                return gpus[0]

        # Fallback para CPU
        cpus = [d for d in candidates if d.get("type") == "CPU"]
        if cpus:
            return cpus[0]

        # Qualquer dispositivo
        return candidates[0] if candidates else None

    def is_gpu_available(self) -> bool:
        """
        Verifica se GPU está disponível.

        Returns:
            True se GPU disponível.
        """
        if not self._devices:
            self.detect_devices()

        return any(d.get("type") == "GPU" for d in self._devices)

    def is_opencl_available(self) -> bool:
        """
        Verifica se OpenCL está disponível.

        Returns:
            True se OpenCL disponível.
        """
        if not self._devices:
            self.detect_devices()

        return len(self._devices) > 0

    def get_device_count(self) -> int:
        """
        Obtém número total de dispositivos.

        Returns:
            Número de dispositivos.
        """
        if not self._devices:
            self.detect_devices()

        return len(self._devices)

    def get_gpu_count(self) -> int:
        """
        Obtém número de GPUs.

        Returns:
            Número de GPUs.
        """
        if not self._devices:
            self.detect_devices()

        return sum(1 for d in self._devices if d.get("type") == "GPU")

    def supports_multi_gpu(self) -> bool:
        """
        Verifica se suporta multi-GPU.

        Returns:
            True se múltiplas GPUs disponíveis.
        """
        if not self._devices:
            self.detect_devices()

        gpu_count = sum(1 for d in self._devices if d.get("type") == "GPU")
        return gpu_count > 1

    def get_fallback_device(self) -> Optional[Dict[str, Any]]:
        """
        Obtém dispositivo de fallback (CPU).

        Returns:
            Dispositivo CPU ou None.
        """
        if not self._devices:
            self.detect_devices()

        cpus = [d for d in self._devices if d.get("type") == "CPU"]
        return cpus[0] if cpus else None

    def get_recommended_device(self, workload: str = "batch") -> Optional[Dict[str, Any]]:
        """
        Obtém dispositivo recomendado para carga de trabalho.

        Args:
            workload: Tipo de carga ("batch", "inference", "training")

        Returns:
            Dispositivo recomendado.
        """
        if not self._devices:
            self.detect_devices()

        # Para batch, GPU é preferida
        if workload == "batch":
            return self.select_device(prefer_gpu=True)

        # Para inference, GPU ou CPU rápido
        if workload == "inference":
            return self.select_device(prefer_gpu=True)

        # Default
        return self.select_device(prefer_gpu=True)
