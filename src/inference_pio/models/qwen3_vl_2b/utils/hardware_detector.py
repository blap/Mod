#!/usr/bin/env python3
"""
HardwareDetector - Componente especializado para detecção de hardware.

Este módulo extrai a lógica de detecção de hardware do Qwen3VLGenerator
para um componente reutilizável e testável.

Uso:
    from inference_pio.models.qwen3_vl_2b.utils.hardware_detector import HardwareDetector

    detector = HardwareDetector()
    hardware_info = detector.detect()
    config = detector.get_recommended_config()
"""

import ctypes
import logging
import os
import platform
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class HardwareInfo:
    """
    Informações de hardware detectado.

    Attributes:
        ram_gb: RAM total do sistema em GB
        vram_gb: VRAM total da GPU em GB (0.0 se não disponível)
        cpu_threads: Número de threads CPU disponíveis
        has_cuda: True se CUDA está disponível
        classification: Classificação do hardware ('low', 'medium', 'high')
    """

    ram_gb: float
    vram_gb: float
    cpu_threads: int
    has_cuda: bool
    classification: str  # 'low', 'medium', 'high'


@dataclass
class HardwareConfig:
    """
    Configuração baseada em hardware.

    Attributes:
        batch_size: Batch size recomendado para inferência
        speculative_k: Número de tokens para speculative decoding
        kv_cache_size: Tamanho do cache KV
        token_cache_size: Tamanho do cache de tokens
        enable_flash_attn: True para habilitar flash attention
        enable_gqa: True para habilitar grouped-query attention
    """

    batch_size: int
    speculative_k: int
    kv_cache_size: int
    token_cache_size: int
    enable_flash_attn: bool
    enable_gqa: bool


class HardwareDetector:
    """
    Detector de hardware para inferência.

    Responsável por detectar automaticamente as capacidades de hardware
    do sistema e recomendar configurações otimizadas para inferência.

    Detecta:
        - RAM total do sistema
        - VRAM da GPU (via nvidia-smi)
        - Número de threads CPU
        - Disponibilidade de CUDA

    Classifica hardware em:
        - 'low': < 4GB memória total (RAM + VRAM)
        - 'medium': 4-8GB memória total
        - 'high': >= 8GB memória total

    Exemplo:
        >>> detector = HardwareDetector()
        >>> info = detector.detect()
        >>> print(f"RAM: {info.ram_gb:.1f}GB, VRAM: {info.vram_gb:.1f}GB")
        >>> config = detector.get_recommended_config()
        >>> print(f"Batch size: {config.batch_size}")
    """

    def __init__(self):
        """
        Inicializar detector de hardware.

        Configura logging e prepara para detecção.
        """
        logger.info("Inicializando HardwareDetector...")

    def detect(self) -> HardwareInfo:
        """
        Detectar hardware do sistema.

        Executa detecção completa de todos os componentes de hardware:
        - RAM via APIs do sistema operacional
        - VRAM via nvidia-smi
        - CPU threads via os.cpu_count()
        - CUDA via detecção de DLLs

        Returns:
            HardwareInfo com detalhes completos do hardware

        Example:
            >>> detector = HardwareDetector()
            >>> info = detector.detect()
            >>> info.classification
            'medium'
        """
        logger.info("Detectando hardware...")

        ram_gb = self._get_ram_gb()
        vram_gb = self._get_vram_gb()
        cpu_threads = self._get_cpu_threads()
        has_cuda = self._has_cuda_available()

        # Classificar baseado em RAM+VRAM
        total_memory = ram_gb + vram_gb

        if total_memory < 4:
            classification = "low"
        elif total_memory < 8:
            classification = "medium"
        else:
            classification = "high"

        logger.info(
            f"Hardware detectado: RAM={ram_gb:.1f}GB, VRAM={vram_gb:.1f}GB, "
            f"CPU Threads={cpu_threads}, CUDA={has_cuda}, Class={classification}"
        )

        return HardwareInfo(
            ram_gb=ram_gb,
            vram_gb=vram_gb,
            cpu_threads=cpu_threads,
            has_cuda=has_cuda,
            classification=classification,
        )

    def get_recommended_config(self) -> HardwareConfig:
        """
        Obter configuração recomendada baseada em hardware.

        Analisa o hardware detectado e retorna configurações otimizadas
        para inferência, incluindo batch size, speculative decoding,
        cache sizes e flags de otimização.

        Configurações por classificação:
            - low (<4GB): batch_size=1, speculative_k=2, caches reduzidos
            - medium (4-8GB): batch_size=8, speculative_k=4, caches moderados
            - high (8GB+): batch_size=16, speculative_k=6, caches máximos

        Returns:
            HardwareConfig com parâmetros otimizados para o hardware

        Example:
            >>> detector = HardwareDetector()
            >>> config = detector.get_recommended_config()
            >>> config.batch_size
            8
        """
        logger.info("Configurando parâmetros baseados em hardware...")

        # Detectar hardware se necessário
        if not hasattr(self, "_hardware_info"):
            self._hardware_info = self.detect()

        classification = self._hardware_info.classification

        if classification == "low":
            # Baixo: 2-4GB RAM
            logger.info("  → Hardware classificado como BAIXO (2-4GB)")
            return HardwareConfig(
                batch_size=1,
                speculative_k=2,
                kv_cache_size=256,
                token_cache_size=1000,
                enable_flash_attn=False,
                enable_gqa=True,
            )

        elif classification == "medium":
            # Médio: 4-8GB RAM
            logger.info("  → Hardware classificado como MÉDIO (4-8GB)")
            return HardwareConfig(
                batch_size=8,
                speculative_k=4,
                kv_cache_size=512,
                token_cache_size=5000,
                enable_flash_attn=True,
                enable_gqa=True,
            )

        else:
            # Alto: 8GB+ RAM
            logger.info("  → Hardware classificado como ALTO (8GB+)")
            return HardwareConfig(
                batch_size=16,
                speculative_k=6,
                kv_cache_size=1024,
                token_cache_size=10000,
                enable_flash_attn=True,
                enable_gqa=True,
            )

    def _get_ram_gb(self) -> float:
        """
        Obter RAM total em GB.

        Detecta RAM usando APIs nativas do sistema operacional:
        - Windows: GlobalMemoryStatusEx via ctypes
        - Linux: Leitura de /proc/meminfo
        - macOS: sysctl hw.memsize

        Returns:
            float: RAM total em GB, ou 8.0 como fallback seguro

        Note:
            Em caso de falha na detecção, retorna 8.0 como valor seguro.
        """
        system = platform.system()

        try:
            if system == "Windows":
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
                    ram_gb = mem_status.ullTotalPhys / (1024**3)
                    logger.debug(f"RAM detectada (Windows): {ram_gb:.2f} GB")
                    return ram_gb

            elif system == "Linux":
                # Linux: ler /proc/meminfo
                with open("/proc/meminfo", "r") as f:
                    for line in f:
                        if line.startswith("MemTotal:"):
                            kb = int(line.split()[1])
                            ram_gb = kb / (1024 * 1024)
                            logger.debug(f"RAM detectada (Linux): {ram_gb:.2f} GB")
                            return ram_gb

            elif system == "Darwin":
                # macOS: usar sysctl
                import subprocess

                result = subprocess.run(
                    ["sysctl", "-n", "hw.memsize"], capture_output=True, text=True
                )
                if result.returncode == 0:
                    ram_gb = int(result.stdout.strip()) / (1024**3)
                    logger.debug(f"RAM detectada (macOS): {ram_gb:.2f} GB")
                    return ram_gb

        except Exception as e:
            logger.warning(f"Erro ao detectar RAM: {e}")

        # Fallback seguro
        logger.debug("Usando fallback RAM: 8.0 GB")
        return 8.0

    def _get_vram_gb(self) -> float:
        """
        Obter VRAM total em GB usando nvidia-smi.

        Detecta VRAM executando nvidia-smi para consultar memória total
        de todas as GPUs NVIDIA disponíveis.

        Returns:
            float: VRAM total em GB, ou 0.0 se não disponível

        Note:
            - Retorna soma de VRAM de todas GPUs se múltiplas disponíveis
            - Retorna 0.0 se nvidia-smi não encontrado ou falhar
            - Timeout de 5 segundos para evitar bloqueio
        """
        try:
            # Detectar NVIDIA GPU via nvidia-smi (Windows/Linux)
            if platform.system() in ("Windows", "Linux"):
                try:
                    import subprocess

                    result = subprocess.run(
                        ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                        capture_output=True,
                        text=True,
                        timeout=5,
                    )
                    if result.returncode == 0:
                        lines = result.stdout.strip().split("\n")
                        total_mb = sum(int(line.strip()) for line in lines if line.strip())
                        vram_gb = total_mb / 1024
                        logger.info(f"VRAM detectada: {vram_gb:.2f} GB ({total_mb} MB)")
                        return vram_gb
                except subprocess.TimeoutExpired:
                    logger.warning("Timeout ao detectar VRAM via nvidia-smi")
                except FileNotFoundError:
                    logger.debug("nvidia-smi não encontrado")
                except Exception as e:
                    logger.debug(f"Erro ao executar nvidia-smi: {e}")

        except Exception as e:
            logger.debug(f"Erro ao detectar VRAM: {e}")

        logger.debug("VRAM não detectada, retornando 0.0 GB")
        return 0.0

    def _get_cpu_threads(self) -> int:
        """
        Obter número de threads CPU.

        Returns:
            int: Número de threads CPU, ou 4 como fallback seguro

        Note:
            Usa os.cpu_count() com fallback para 4 em caso de falha.
        """
        try:
            threads = os.cpu_count() or 4
            logger.debug(f"CPU threads detectadas: {threads}")
            return threads
        except Exception:
            logger.debug("Falha ao detectar CPU threads, usando fallback: 4")
            return 4

    def _has_cuda_available(self) -> bool:
        """
        Verificar se CUDA está disponível.

        Tenta detectar CUDA através de:
        1. GPU Detector (se disponível)
        2. Carregamento de DLLs cudart64 (Windows)
        3. Carregamento de libcudart.so (Linux)

        Returns:
            bool: True se CUDA disponível, False caso contrário

        Note:
            - Tenta múltiplas versões do CUDA (12, 11, 10) no Windows
            - Retorna False silenciosamente se nenhuma DLL encontrada
        """
        # Tentar usar GPU Detector primeiro (mais confiável)
        try:
            from inference_pio.models.qwen3_vl_2b.gpu_detector import is_cuda_available

            if is_cuda_available():
                logger.debug("CUDA detectado via gpu_detector")
                return True
        except ImportError:
            logger.debug("gpu_detector não disponível, tentando detecção direta")

        # Fallback: tentar carregar cudart64.dll (nome específico)
        try:
            if platform.system() == "Windows":
                # Tentar versões específicas do CUDA (12, 11, 10)
                for version in ["12", "11", "10"]:
                    try:
                        ctypes.CDLL(f"cudart64_{version}.dll")
                        logger.debug(f"CUDA {version} detectado via cudart64_{version}.dll")
                        return True
                    except OSError:
                        continue
            elif platform.system() == "Linux":
                ctypes.CDLL("libcudart.so")
                logger.debug("CUDA detectado via libcudart.so")
                return True
        except Exception as e:
            logger.debug(f"CUDA não disponível: {e}")

        logger.debug("CUDA não detectado")
        return False
