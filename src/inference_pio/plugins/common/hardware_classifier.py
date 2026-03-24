#!/usr/bin/env python3
"""
Hardware Classifier - Classificar hardware e sugerir configurações otimizadas.

Este módulo fornece classificação automática de hardware baseada em:
- RAM total do sistema
- VRAM da GPU (se disponível)
- Número de threads CPU

Configurações recomendadas são ajustadas dinamicamente baseado na classe
de hardware e memória disponível atual.

Uso:
    from inference_pio.plugins.common.hardware_classifier import HardwareClassifier

    classifier = HardwareClassifier()
    config = classifier.get_config()

    print(f"Hardware class: {classifier.hardware_class}")
    print(f"Recommended config: {config}")
"""

import os
import logging
import platform
import subprocess
from dataclasses import dataclass
from typing import Any, Dict

logger = logging.getLogger(__name__)


@dataclass
class HardwareConfig:
    """Configuração recomendada para geração."""

    batch_size: int
    speculative_k: int
    kv_cache_size: int
    token_cache_size: int
    enable_flash_attn: bool = True
    enable_gqa: bool = True


class HardwareClassifier:
    """
    Classificar hardware e sugerir configurações otimizadas.

    Classes de hardware:
        - 'low': 2-4GB RAM total (baixo desempenho)
        - 'medium': 4-8GB RAM total (desempenho médio)
        - 'high': 8GB+ RAM total (alto desempenho)

    Configurações são ajustadas baseado em:
        1. Classe de hardware (RAM + VRAM)
        2. Memória disponível atual
        3. Pressão de memória em tempo real
    """

    # Configurações recomendadas por classe de hardware
    CONFIGS: Dict[str, Dict[str, Any]] = {
        "low": {
            "batch_size": 1,
            "speculative_k": 2,
            "kv_cache_size": 256,
            "token_cache_size": 1000,
            "enable_flash_attn": False,
            "enable_gqa": True,
        },
        "medium": {
            "batch_size": 8,
            "speculative_k": 4,
            "kv_cache_size": 512,
            "token_cache_size": 5000,
            "enable_flash_attn": True,
            "enable_gqa": True,
        },
        "high": {
            "batch_size": 16,
            "speculative_k": 6,
            "kv_cache_size": 1024,
            "token_cache_size": 10000,
            "enable_flash_attn": True,
            "enable_gqa": True,
        },
    }

    def __init__(self):
        """
        Inicializar classificador de hardware.

        Detecta automaticamente:
            - RAM total do sistema
            - VRAM da GPU (se disponível)
            - Número de threads CPU
            - Classe de hardware
            - Configuração recomendada
        """
        self.ram_total = self._get_ram_total()
        self.vram_total = self._get_vram_total()
        self.cpu_threads = self._get_cpu_threads()
        self.has_cuda = self._has_cuda_available()

        # Classificar hardware
        self.hardware_class = self._classify()

        # Obter configuração recomendada base
        self.base_config = self._get_recommended_config()

        # Ajustar baseado em memória disponível atual
        self.config = self._adjust_for_available_memory()

        logger.info("Hardware Classifier initialized:")
        logger.info(f"  RAM: {self.ram_total:.1f} MB ({self.ram_total / 1024:.1f} GB)")
        logger.info(f"  VRAM: {self.vram_total:.1f} MB ({self.vram_total / 1024:.1f} GB)")
        logger.info(f"  CPU Threads: {self.cpu_threads}")
        logger.info(f"  Has CUDA: {self.has_cuda}")
        logger.info(f"  Hardware Class: {self.hardware_class}")
        logger.info(
            f"  Base Config: batch_size={self.base_config.batch_size}, "
            f"speculative_k={self.base_config.speculative_k}"
        )
        logger.info(
            f"  Adjusted Config: batch_size={self.config.batch_size}, "
            f"speculative_k={self.config.speculative_k}"
        )

    def _get_ram_total(self) -> float:
        """
        Obter RAM total do sistema em MB.

        Returns:
            float: RAM total em MB
        """
        try:
            if platform.system() == "Windows":
                # Windows: usar ctypes para GlobalMemoryStatusEx
                import ctypes.wintypes

                class MEMORYSTATUSEX(ctypes.Structure):
                    _fields_ = [
                        ("dwLength", ctypes.wintypes.DWORD),
                        ("dwMemoryLoad", ctypes.wintypes.DWORD),
                        ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                    ]

                mem_status = MEMORYSTATUSEX()
                mem_status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)

                kernel32 = ctypes.windll.kernel32
                if kernel32.GlobalMemoryStatusEx(ctypes.byref(mem_status)):
                    return mem_status.ullTotalPhys / (1024)  # KB -> MB

            elif platform.system() == "Linux":
                # Linux: ler /proc/meminfo
                with open("/proc/meminfo", "r") as f:
                    for line in f:
                        if line.startswith("MemTotal:"):
                            kb = int(line.split()[1])
                            return kb / 1024  # KB -> MB

            elif platform.system() == "Darwin":
                # macOS: usar sysctl
                result = subprocess.run(
                    ["sysctl", "-n", "hw.memsize"], capture_output=True, text=True
                )
                if result.returncode == 0:
                    return int(result.stdout.strip()) / (1024 * 1024)  # Bytes -> MB

        except Exception as e:
            logger.warning(f"Erro ao detectar RAM total: {e}")

        # Fallback seguro: assumir 8GB
        return 8192.0

    def _get_ram_available(self) -> float:
        """
        Obter RAM disponível atual em MB.

        Returns:
            float: RAM disponível em MB
        """
        try:
            if platform.system() == "Windows":
                import ctypes.wintypes

                class MEMORYSTATUSEX(ctypes.Structure):
                    _fields_ = [
                        ("dwLength", ctypes.wintypes.DWORD),
                        ("dwMemoryLoad", ctypes.wintypes.DWORD),
                        ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong),
                    ]

                mem_status = MEMORYSTATUSEX()
                mem_status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)

                kernel32 = ctypes.windll.kernel32
                if kernel32.GlobalMemoryStatusEx(ctypes.byref(mem_status)):
                    return mem_status.ullAvailPhys / 1024  # KB -> MB

            elif platform.system() == "Linux":
                with open("/proc/meminfo", "r") as f:
                    for line in f:
                        if line.startswith("MemAvailable:"):
                            kb = int(line.split()[1])
                            return kb / 1024  # KB -> MB

            elif platform.system() == "Darwin":
                import subprocess

                result = subprocess.run(
                    ["sysctl", "-n", "vm.page_free_count"], capture_output=True, text=True
                )
                if result.returncode == 0:
                    # Aproximação para macOS
                    return float(result.stdout.strip()) * 4 / 1024  # Pages -> MB (approx)

        except Exception as e:
            logger.debug(f"Erro ao detectar RAM disponível: {e}")

        # Fallback: assumir 50% disponível
        return self.ram_total * 0.5

    def _get_vram_total(self) -> float:
        """
        Obter VRAM total da GPU em MB.

        Returns:
            float: VRAM total em MB (0 se não detectar GPU)
        """
        try:
            if platform.system() == "Windows":
                # Tentar detectar via nvidia-smi
                try:
                    result = subprocess.run(
                        ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                        capture_output=True,
                        text=True,
                        timeout=5,
                    )
                    if result.returncode == 0:
                        lines = result.stdout.strip().split("\n")
                        total_mb = sum(int(line.strip()) for line in lines if line.strip())
                        return float(total_mb)
                except (subprocess.TimeoutExpired, FileNotFoundError):
                    pass

                # Fallback: assumir 0 se não detectar NVIDIA
                return 0.0

            elif platform.system() == "Linux":
                # Linux: nvidia-smi
                try:
                    result = subprocess.run(
                        ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                        capture_output=True,
                        text=True,
                        timeout=5,
                    )
                    if result.returncode == 0:
                        lines = result.stdout.strip().split("\n")
                        total_mb = sum(int(line.strip()) for line in lines if line.strip())
                        return float(total_mb)
                except (subprocess.TimeoutExpired, FileNotFoundError):
                    pass

                # Tentar detectar AMD GPU
                try:
                    result = subprocess.run(
                        ["rocm-smi", "--showmeminfo", "vram"],
                        capture_output=True,
                        text=True,
                        timeout=5,
                    )
                    if result.returncode == 0:
                        # Parse output (formato varia)
                        pass
                except Exception:
                    pass

                return 0.0

        except Exception as e:
            logger.debug(f"Erro ao detectar VRAM: {e}")

        return 0.0

    def _get_cpu_threads(self) -> int:
        """
        Obter número de threads CPU.

        Returns:
            int: Número de threads
        """
        try:
            return os.cpu_count() or 4
        except Exception:
            return 4

    def _has_cuda_available(self) -> bool:
        """
        Verificar se CUDA está disponível.

        Returns:
            bool: True se CUDA disponível
        """
        try:
            # Tentar detectar via nvidia-smi
            result = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=5)
            return result.returncode == 0
        except Exception:
            return False

    def _classify(self) -> str:
        """
        Classificar hardware baseado em RAM + VRAM.

        Returns:
            str: 'low', 'medium', ou 'high'
        """
        total_memory = self.ram_total + self.vram_total

        if total_memory < 4096:
            return "low"  # 2-4GB
        elif total_memory < 8192:
            return "medium"  # 4-8GB
        else:
            return "high"  # 8GB+

    def _get_recommended_config(self) -> HardwareConfig:
        """
        Obter configuração recomendada baseada na classe de hardware.

        Returns:
            HardwareConfig: Configuração recomendada
        """
        config_dict = self.CONFIGS[self.hardware_class]
        return HardwareConfig(**config_dict)

    def _adjust_for_available_memory(self) -> HardwareConfig:
        """
        Ajustar configuração baseado em memória disponível atual.

        Reduz parâmetros se memória disponível estiver baixa:
            - <30% disponível: reduzir batch_size e speculative_k
            - <50% disponível: reduzir moderadamente

        Returns:
            HardwareConfig: Configuração ajustada
        """
        available_mb = self._get_ram_available()
        total_mb = self.ram_total

        if total_mb == 0:
            return self.base_config

        usage_percent = (available_mb / total_mb) * 100

        # Copiar configuração base
        config = HardwareConfig(
            batch_size=self.base_config.batch_size,
            speculative_k=self.base_config.speculative_k,
            kv_cache_size=self.base_config.kv_cache_size,
            token_cache_size=self.base_config.token_cache_size,
            enable_flash_attn=self.base_config.enable_flash_attn,
            enable_gqa=self.base_config.enable_gqa,
        )

        if usage_percent < 30:
            # Baixa memória disponível - reduzir tudo
            logger.info(
                f"Memória disponível baixa ({usage_percent:.1f}%) - reduzindo configurações"
            )
            config.batch_size = max(1, config.batch_size // 4)
            config.speculative_k = max(1, config.speculative_k // 2)
            config.kv_cache_size = max(128, config.kv_cache_size // 2)
            config.token_cache_size = max(500, config.token_cache_size // 2)

        elif usage_percent < 50:
            # Memória moderada - reduzir moderadamente
            logger.info(f"Memória disponível moderada ({usage_percent:.1f}%) - ajuste moderado")
            config.batch_size = max(1, config.batch_size // 2)
            config.speculative_k = max(2, config.speculative_k - 1)

        return config

    def get_config(self) -> HardwareConfig:
        """
        Obter configuração recomendada (já ajustada).

        Returns:
            HardwareConfig: Configuração otimizada para hardware atual
        """
        return self.config

    def get_config_dict(self) -> Dict[str, Any]:
        """
        Obter configuração como dicionário.

        Returns:
            Dict: Configuração em formato de dicionário
        """
        return {
            "batch_size": self.config.batch_size,
            "speculative_k": self.config.speculative_k,
            "kv_cache_size": self.config.kv_cache_size,
            "token_cache_size": self.config.token_cache_size,
            "enable_flash_attn": self.config.enable_flash_attn,
            "enable_gqa": self.config.enable_gqa,
        }

    def get_hardware_summary(self) -> Dict[str, Any]:
        """
        Obter resumo completo do hardware.

        Returns:
            Dict: Informações de hardware
        """
        return {
            "ram_total_mb": self.ram_total,
            "ram_total_gb": self.ram_total / 1024,
            "vram_total_mb": self.vram_total,
            "vram_total_gb": self.vram_total / 1024,
            "cpu_threads": self.cpu_threads,
            "has_cuda": self.has_cuda,
            "hardware_class": self.hardware_class,
            "total_memory_mb": self.ram_total + self.vram_total,
            "total_memory_gb": (self.ram_total + self.vram_total) / 1024,
        }

    def is_memory_critical(self, threshold_percent: float = 10.0) -> bool:
        """
        Verificar se memória disponível está crítica.

        Args:
            threshold_percent: Limite percentual para considerar crítico

        Returns:
            bool: True se memória crítica
        """
        available_mb = self._get_ram_available()
        total_mb = self.ram_total

        if total_mb == 0:
            return False

        usage_percent = (available_mb / total_mb) * 100
        return usage_percent < threshold_percent

    def get_adaptive_batch_size(self, base_size: int) -> int:
        """
        Obter batch size ajustado em tempo real.

        Similar ao get_adaptive_batch_size do C++, mas em Python.

        Args:
            base_size: Batch size base desejado

        Returns:
            int: Batch size ajustado
        """
        available_mb = self._get_ram_available()
        limit_mb = self.ram_total  # Usar RAM total como referência

        if limit_mb == 0:
            return base_size

        # Check critical: less than 10% available
        if available_mb < limit_mb * 10 / 100:
            return 1  # Crítico: batch 1

        # Check low: less than 30% available
        if available_mb < limit_mb * 30 / 100:
            reduced = base_size // 4
            return max(1, reduced)

        # Check medium: less than 50% available
        if available_mb < limit_mb * 50 / 100:
            reduced = base_size // 2
            return max(1, reduced)

        return base_size  # Alto: batch completo


# Import necessário no início do arquivo

__all__ = ["HardwareClassifier", "HardwareConfig"]
