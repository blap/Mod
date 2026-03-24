"""
Resource Manager - Usa hardware_config.dll existente.

ZERO dependências externas.
Usa apenas hardware_config.dll para detecção de hardware.

Usage:
    from inference_pio.core.engine.resource_manager import ResourceManager

    rm = ResourceManager()

    # Verificar se pode usar GPU
    if rm.can_use_gpu(500):  # 500 MB
        print("Pode usar GPU")

    # Decidir dispositivo automaticamente
    device = rm.decide_device(500)
    print(f"Dispositivo recomendado: {device}")
"""

import ctypes
import os

from inference_pio.plugins.common.hardware_config_wrapper import (
    detect_all_hardware,
    get_cuda_device_count,
    get_cuda_memory_mb,
    get_recommended_cpu_threads,
    is_cuda_available,
)


class ResourceManager:
    """
    Gerenciador de recursos usando hardware_config.dll.

    Detecta hardware via DLL.
    Decide onde executar baseado em recursos.

    Attributes:
        gpu_available: True se GPU CUDA está disponível
        gpu_vram_total: VRAM total da GPU em MB
        gpu_vram_available: VRAM disponível em MB
        cpu_cores: Número de cores físicos da CPU
        cpu_threads: Número de threads lógicos da CPU
        max_gpu_vram: Limite seguro de VRAM (80% do total)
        max_ram: Limite seguro de RAM do sistema (80% do total)
    """

    # Class-level cache for hardware detection (avoid repeated detection)
    _hardware_detected = False
    _cached_gpu_available = None
    _cached_gpu_vram_total = None
    _cached_cpu_threads = None

    def __init__(self):
        """Inicializar ResourceManager detectando hardware."""
        # Detectar hardware via DLL (apenas uma vez)
        if not ResourceManager._hardware_detected:
            detect_all_hardware()
            ResourceManager._cached_gpu_available = is_cuda_available()
            ResourceManager._cached_gpu_vram_total = (
                get_cuda_memory_mb() if ResourceManager._cached_gpu_available else 0
            )
            ResourceManager._cached_cpu_threads = get_recommended_cpu_threads()
            ResourceManager._hardware_detected = True

        # Usar valores em cache
        self.gpu_available = ResourceManager._cached_gpu_available
        self.gpu_device_count = get_cuda_device_count() if self.gpu_available else 0
        self.gpu_vram_total = ResourceManager._cached_gpu_vram_total
        # Para VRAM disponível, usamos total como estimativa (em produção, usar cudaMemGetInfo)
        self.gpu_vram_available = self.gpu_vram_total * 0.9 if self.gpu_available else 0

        self.cpu_threads = ResourceManager._cached_cpu_threads
        self.cpu_cores = max(1, self.cpu_threads // 2)  # Estimativa

        # Calcular limites seguros
        self.max_gpu_vram = int(self.gpu_vram_total * 0.8)  # 80% da VRAM
        self.max_ram = self._get_system_ram() * 0.8  # 80% da RAM

        print(f"[RESOURCE] GPU: {self.gpu_available}")
        print(f"[RESOURCE] VRAM: {self.gpu_vram_available:.0f} MB disponíveis")
        print(f"[RESOURCE] CPU: {self.cpu_cores} cores / {self.cpu_threads} threads")

    def _get_system_ram(self) -> int:
        """
        Obter RAM total do sistema em MB.

        Usa Windows API ou /proc/meminfo no Linux.

        Returns:
            Total system RAM in MB
        """
        try:
            if os.name == "nt":
                # Windows
                kernel32 = ctypes.windll.kernel32
                c_ulonglong = ctypes.c_ulonglong

                class MEMORYSTATUSEX(ctypes.Structure):
                    _fields_ = [
                        ("dwLength", ctypes.c_ulong),
                        ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", c_ulonglong),
                        ("ullAvailPhys", c_ulonglong),
                    ]

                mem = MEMORYSTATUSEX()
                mem.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
                kernel32.GlobalMemoryStatusEx(ctypes.byref(mem))
                return mem.ullTotalPhys / (1024 * 1024)
            else:
                # Linux
                with open("/proc/meminfo") as f:
                    for line in f:
                        if line.startswith("MemTotal:"):
                            return int(line.split()[1])
        except Exception as e:
            print(f"[WARN] Failed to get system RAM: {e}")
            return 8192  # Fallback: 8GB

    def can_use_gpu(self, size_mb: float) -> bool:
        """
        Verificar se operação cabe na GPU.

        Args:
            size_mb: Tamanho da operação em MB

        Returns:
            True se pode usar GPU, False caso contrário
        """
        if not self.gpu_available:
            return False

        # Verificar se cabe na VRAM disponível com margem de 500MB
        return size_mb < (self.gpu_vram_available - 500)

    def can_use_cpu(self, size_mb: float) -> bool:
        """
        Verificar se operação cabe na RAM do sistema.

        Args:
            size_mb: Tamanho da operação em MB

        Returns:
            True se pode usar CPU, False caso contrário
        """
        ram_available = self._get_system_ram() * 0.5  # 50% disponível

        # Verificar se cabe na RAM disponível com margem de 1GB
        return size_mb < (ram_available - 1000)

    def decide_device(self, size_mb: float) -> str:
        """
        Decidir onde executar baseado em recursos.

        Estratégia:
        1. Tenta GPU se couber
        2. Fallback para CPU se couber
        3. Libera memória e tenta CPU novamente
        4. Raise MemoryError se não couber

        Args:
            size_mb: Tamanho da operação em MB

        Returns:
            'cuda' ou 'cpu'

        Raises:
            MemoryError: Se operação não cabe em nenhum dispositivo
        """
        if self.can_use_gpu(size_mb):
            return "cuda"
        elif self.can_use_cpu(size_mb):
            return "cpu"
        else:
            # Não cabe → libera memória e tenta CPU
            print(f"[RESOURCE] Memória cheia ({size_mb:.2f} MB), liberando...")
            self._free_memory()

            if self.can_use_cpu(size_mb):
                return "cpu"
            else:
                raise MemoryError(
                    f"Operação de {size_mb:.2f} MB não cabe. "
                    f"VRAM: {self.gpu_vram_available} MB, "
                    f"RAM: {self._get_system_ram() * 0.5} MB"
                )

    def _free_memory(self):
        """Liberar memória via memory_manager.dll e garbage collector."""
        try:
            from inference_pio.plugins.common.memory_manager_wrapper import free_low_priority

            free_low_priority()
        except Exception as e:
            print(f"[WARN] Failed to free memory via memory_manager: {e}")

        # Python garbage collector
        import gc

        gc.collect()

        print("[RESOURCE] Memória liberada")

    def get_summary(self) -> dict:
        """
        Obter resumo dos recursos.

        Returns:
            Dictionary with resource summary
        """
        return {
            "gpu_available": self.gpu_available,
            "gpu_vram_total_mb": self.gpu_vram_total,
            "gpu_vram_available_mb": self.gpu_vram_available,
            "cpu_cores": self.cpu_cores,
            "cpu_threads": self.cpu_threads,
            "max_gpu_vram_mb": self.max_gpu_vram,
            "max_ram_mb": self.max_ram,
        }


__all__ = ["ResourceManager"]
