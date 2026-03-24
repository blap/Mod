"""
GPU Detector - Detecção automática de GPU/CUDA para inferência.

Este módulo fornece detecção automática de hardware GPU e configuração
de backend para inferência com CUDA.

Features:
- Detecção automática de GPUs NVIDIA via CUDA
- Detecção de compute capability (sm_61, sm_75, etc.)
- Verificação de VRAM disponível
- Seleção automática de DLLs CUDA otimizadas
- Fallback seguro para CPU se GPU não disponível
- Logging detalhado sobre backend selecionado

Usage:
    from inference_pio.models.qwen3_vl_2b.gpu_detector import GPUDetector

    detector = GPUDetector()

    if detector.cuda_available:
        print(f"GPU: {detector.gpu_name}")
        print(f"VRAM: {detector.vram_total_mb} MB")
        print(f"Compute: {detector.compute_capability}")
        print(f"Backend: {detector.recommended_backend}")
    else:
        print("GPU não disponível, usando CPU")
"""

import logging
import os
import subprocess
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class GPUInfo:
    """Informações sobre GPU detectada."""

    name: str
    compute_capability_major: int
    compute_capability_minor: int
    vram_total_mb: int
    vram_available_mb: int
    cuda_version: str
    device_id: int


@dataclass
class BackendConfig:
    """Configuração do backend de inferência."""

    backend: str  # 'cuda', 'cpu', 'opencl'
    device_id: int
    dll_path: str
    compute_capability: Optional[str] = None
    vram_mb: int = 0
    optimized: bool = False


class GPUDetector:
    """
    Detector de GPU/CUDA para inferência automática.

    Detecta automaticamente:
    - GPUs NVIDIA disponíveis
    - Compute capability (arquitetura)
    - VRAM total e disponível
    - Versão do CUDA
    - DLLs otimizadas disponíveis

    Atributos:
        cuda_available: True se CUDA disponível
        gpu_info: Lista de GPUs detectadas
        recommended_backend: Backend recomendado
        vram_total_mb: VRAM total disponível
        compute_capability: Compute capability da GPU primária
    """

    # Mapeamento de compute capability para bibliotecas otimizadas
    SM_LIB_MAP = {
        (6, 0): "sm_60",
        (6, 1): "sm_61",  # GTX 10xx, MX330
        (6, 2): "sm_62",
        (7, 0): "sm_70",
        (7, 5): "sm_75",  # Turing
        (8, 0): "sm_80",  # Ampere
        (8, 6): "sm_86",
        (8, 9): "sm_89",
        (9, 0): "sm_90",  # Hopper
    }

    # CUDA paths para diferentes versões
    CUDA_PATHS = [
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.7",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.5",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.3",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.2",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.1",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.0",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.7",
    ]

    def __init__(self):
        """Inicializar detector de GPU."""
        self.cuda_available = False
        self.gpu_info: List[GPUInfo] = []
        self.recommended_backend: Optional[BackendConfig] = None
        self.vram_total_mb = 0
        self.vram_available_mb = 0
        self.compute_capability: Optional[str] = None
        self.cuda_version: Optional[str] = None
        self.cuda_path: Optional[str] = None

        # Detectar hardware
        self._detect_cuda()
        self._find_optimized_dll()

    def _detect_cuda(self):
        """Detectar GPUs NVIDIA via CUDA."""
        logger.info("[GPU] Detectando CUDA...")

        # 1. Tentar detectar via nvidia-smi
        nvidia_smi_available = self._check_nvidia_smi()

        if not nvidia_smi_available:
            logger.info("[GPU] nvidia-smi não disponível")
            self.cuda_available = False
            return

        # 2. Obter informações das GPUs
        self.gpu_info = self._get_gpu_info_from_smi()

        if not self.gpu_info:
            logger.warning("[GPU] Nenhuma GPU NVIDIA detectada")
            self.cuda_available = False
            return

        # 3. Detectar CUDA toolkit
        self.cuda_path = self._find_cuda_toolkit()

        if self.cuda_path:
            self.cuda_version = self._get_cuda_version()
            logger.info(f"[GPU] CUDA toolkit encontrado: {self.cuda_path}")
            logger.info(f"[GPU] Versão CUDA: {self.cuda_version}")
        else:
            logger.warning("[GPU] CUDA toolkit não encontrado")

        # 4. Obter compute capability
        if self.gpu_info:
            primary_gpu = self.gpu_info[0]
            self.compute_capability = (
                f"sm_{primary_gpu.compute_capability_major}{primary_gpu.compute_capability_minor}"
            )
            self.vram_total_mb = primary_gpu.vram_total_mb
            self.vram_available_mb = primary_gpu.vram_available_mb

            logger.info(f"[GPU] GPU primária: {primary_gpu.name}")
            logger.info(f"[GPU] Compute capability: {self.compute_capability}")
            logger.info(
                f"[GPU] VRAM: {self.vram_total_mb} MB total, {self.vram_available_mb} MB disponível"
            )

            self.cuda_available = True

    def _check_nvidia_smi(self) -> bool:
        """Verificar se nvidia-smi está disponível."""
        try:
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            return result.returncode == 0
        except (subprocess.TimeoutExpired, FileNotFoundError, Exception) as e:
            logger.debug(f"[GPU] nvidia-smi check failed: {e}")
            return False

    def _get_gpu_info_from_smi(self) -> List[GPUInfo]:
        """Obter informações das GPUs via nvidia-smi."""
        gpus = []

        try:
            # Obter nomes das GPUs
            result = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.total,memory.free,compute_cap",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=10,
            )

            if result.returncode != 0:
                return gpus

            lines = result.stdout.strip().split("\n")

            for i, line in enumerate(lines):
                if not line.strip():
                    continue

                parts = [p.strip() for p in line.split(",")]

                if len(parts) >= 4:
                    name = parts[0]
                    vram_total = int(parts[1])
                    vram_free = int(parts[2])
                    compute_cap_str = parts[3]

                    # Parse compute capability (e.g., "6.1" -> (6, 1))
                    try:
                        cap_parts = compute_cap_str.split(".")
                        major = int(cap_parts[0])
                        minor = int(cap_parts[1]) if len(cap_parts) > 1 else 0
                    except (ValueError, IndexError):
                        major, minor = 6, 1  # Fallback

                    gpu = GPUInfo(
                        name=name,
                        compute_capability_major=major,
                        compute_capability_minor=minor,
                        vram_total_mb=vram_total,
                        vram_available_mb=vram_free,
                        cuda_version=self.cuda_version or "unknown",
                        device_id=i,
                    )
                    gpus.append(gpu)

        except Exception as e:
            logger.warning(f"[GPU] Erro ao obter info GPU: {e}")

        return gpus

    def _find_cuda_toolkit(self) -> Optional[str]:
        """Encontrar instalação do CUDA toolkit."""
        for path in self.CUDA_PATHS:
            if os.path.exists(path):
                logger.debug(f"[GPU] CUDA toolkit encontrado: {path}")
                return path

        # Tentar via variável de ambiente
        cuda_home = os.environ.get("CUDA_PATH") or os.environ.get("CUDA_HOME")
        if cuda_home and os.path.exists(cuda_home):
            logger.debug(f"[GPU] CUDA toolkit via env: {cuda_home}")
            return cuda_home

        return None

    def _get_cuda_version(self) -> str:
        """Obter versão do CUDA."""
        if not self.cuda_path:
            return "unknown"

        version_file = os.path.join(self.cuda_path, "version.txt")
        if os.path.exists(version_file):
            try:
                with open(version_file, "r") as f:
                    content = f.read().strip()
                    # Extrair versão (e.g., "CUDA Version 12.9.0")
                    if "Version" in content:
                        return content.split("Version")[-1].strip()
            except Exception:
                pass

        # Fallback: usar nome do diretório
        base = os.path.basename(self.cuda_path)
        if base.startswith("v"):
            return base[1:]

        return "unknown"

    def _find_optimized_dll(self):
        """Encontrar DLL CUDA otimizada para a GPU detectada."""
        if not self.cuda_available or not self.gpu_info:
            logger.info("[GPU] CUDA não disponível, backend CPU será usado")
            self.recommended_backend = BackendConfig(
                backend="cpu", device_id=-1, dll_path="", optimized=False
            )
            return

        primary_gpu = self.gpu_info[0]
        major = primary_gpu.compute_capability_major
        minor = primary_gpu.compute_capability_minor

        # Diretório base para DLLs - USAR __file__ para path absoluto
        current_file = os.path.abspath(__file__)
        # gpu_detector.py está em: src/inference_pio/models/qwen3_vl_2b/gpu_detector.py
        # DLLs estão em: src/inference_pio/plugins/cuda/
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(current_file)))
        plugins_cuda_dir = os.path.join(base_dir, "plugins", "cuda")

        # Lista de DLLs CUDA válidas para verificar
        cuda_dlls = [
            "cuda_norm.dll",
            "cuda_attention.dll", 
            "cuda_kernels.dll",
            "cuda_matmul.dll",
            "cuda_mlp.dll",
            "cuda_softmax.dll",
            "libtensor_ops.dll",
            "libcuda_optimizations.dll",
        ]

        # Verificar se alguma DLL CUDA existe
        dll_found = False
        dll_path = ""
        
        for dll_name in cuda_dlls:
            candidate_path = os.path.join(plugins_cuda_dir, dll_name)
            if os.path.exists(candidate_path):
                logger.info(f"[GPU] DLL CUDA encontrada: {dll_name}")
                dll_found = True
                dll_path = candidate_path
                break
        
        if dll_found:
            logger.info(f"[GPU] Backend CUDA disponível com {dll_path}")
            self.recommended_backend = BackendConfig(
                backend="cuda",
                device_id=primary_gpu.device_id,
                dll_path=dll_path,
                compute_capability=self.compute_capability,
                vram_mb=primary_gpu.vram_total_mb,
                optimized=True,
            )
        else:
            logger.warning("[GPU] DLLs CUDA não encontradas, fallback para CPU")
            self.recommended_backend = BackendConfig(
                backend="cpu", device_id=-1, dll_path="", optimized=False
            )

    def get_backend_config(self) -> BackendConfig:
        """
        Obter configuração de backend recomendada.

        Returns:
            BackendConfig com configuração recomendada
        """
        if self.recommended_backend:
            return self.recommended_backend

        # Fallback
        return BackendConfig(backend="cpu", device_id=-1, dll_path="", optimized=False)

    def can_use_gpu(self, required_vram_mb: int = 0) -> bool:
        """
        Verificar se GPU pode ser usada.

        Args:
            required_vram_mb: VRAM mínima necessária em MB

        Returns:
            True se GPU pode ser usada
        """
        if not self.cuda_available:
            return False

        if required_vram_mb > 0 and self.vram_available_mb < required_vram_mb:
            logger.debug(
                f"[GPU] VRAM insuficiente: {self.vram_available_mb} MB < {required_vram_mb} MB"
            )
            return False

        return True

    def get_hardware_summary(self) -> Dict[str, Any]:
        """
        Obter resumo do hardware GPU.

        Returns:
            Dicionário com informações de hardware
        """
        return {
            "cuda_available": self.cuda_available,
            "gpu_count": len(self.gpu_info),
            "primary_gpu": self.gpu_info[0].name if self.gpu_info else None,
            "compute_capability": self.compute_capability,
            "vram_total_mb": self.vram_total_mb,
            "vram_available_mb": self.vram_available_mb,
            "cuda_version": self.cuda_version,
            "cuda_path": self.cuda_path,
            "backend": self.recommended_backend.backend if self.recommended_backend else "cpu",
            "optimized": self.recommended_backend.optimized if self.recommended_backend else False,
        }

    def print_summary(self):
        """Imprimir resumo do hardware."""
        summary = self.get_hardware_summary()

        print("=" * 60)
        print("GPU/CUDA DETECTION SUMMARY")
        print("=" * 60)
        print(f"CUDA Available: {summary['cuda_available']}")

        if summary["cuda_available"]:
            print(f"GPU Count: {summary['gpu_count']}")
            print(f"Primary GPU: {summary['primary_gpu']}")
            print(f"Compute Capability: {summary['compute_capability']}")
            print(
                f"VRAM: {summary['vram_total_mb']} MB total, {summary['vram_available_mb']} MB available"
            )
            print(f"CUDA Version: {summary['cuda_version']}")
            print(f"CUDA Path: {summary['cuda_path']}")
            print()
            print(f"Recommended Backend: {summary['backend'].upper()}")
            if summary["optimized"]:
                print(f"  -> Using optimized DLL for {summary['compute_capability']}")
            else:
                print("  -> Using generic DLL")
        else:
            print("No NVIDIA GPU detected or CUDA not available")
            print()
            print("Recommended Backend: CPU")

        print("=" * 60)


# Singleton global para detector
_gpu_detector_instance: Optional[GPUDetector] = None


def get_gpu_detector() -> GPUDetector:
    """
    Obter singleton GPU detector.

    Returns:
        GPUDetector instance
    """
    global _gpu_detector_instance
    if _gpu_detector_instance is None:
        _gpu_detector_instance = GPUDetector()
    return _gpu_detector_instance


def detect_gpu() -> Dict[str, Any]:
    """
    Detectar GPU e retornar resumo.

    Returns:
        Dicionário com informações de GPU
    """
    detector = get_gpu_detector()
    return detector.get_hardware_summary()


def get_recommended_backend() -> str:
    """
    Obter backend recomendado ('cuda' ou 'cpu').

    Returns:
        Backend recomendado
    """
    detector = get_gpu_detector()
    return detector.get_backend_config().backend


def is_cuda_available() -> bool:
    """
    Verificar se CUDA está disponível.

    Returns:
        True se CUDA disponível
    """
    detector = get_gpu_detector()
    return detector.cuda_available


__all__ = [
    "GPUDetector",
    "GPUInfo",
    "BackendConfig",
    "get_gpu_detector",
    "detect_gpu",
    "get_recommended_backend",
    "is_cuda_available",
]
