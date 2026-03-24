#!/usr/bin/env python3
"""
GPU Inference Integration - Integração de GPU/CUDA para Qwen3VLGenerator.

Este módulo adiciona detecção automática de GPU ao Qwen3VLGenerator existente.

Usage:
    from inference_pio.models.qwen3_vl_2b.gpu_inference_integration import (
        configure_gpu_inference,
        get_gpu_backend_config,
        print_gpu_status
    )

    # Configurar inferência GPU automaticamente
    backend_config = configure_gpu_inference()

    # Usar configuração no generator
    generator = Qwen3VLGenerator(model_path, device=backend_config['device'])
"""

import ctypes
import logging
import os
from typing import Any, Dict, Optional, Tuple

logger = logging.getLogger(__name__)

# Import GPU Detector
try:
    from .gpu_detector import (
        BackendConfig,
        get_gpu_detector,
    )

    GPU_DETECTOR_AVAILABLE = True
except (ImportError, RuntimeError) as e:
    logger.warning(f"GPU Detector não disponível: {e}")
    GPU_DETECTOR_AVAILABLE = False


def print_gpu_status():
    """
    Imprimir status detalhado da GPU/CUDA.

    Uso:
        print_gpu_status()
    """
    if not GPU_DETECTOR_AVAILABLE:
        print("=" * 60)
        print("GPU DETECTION STATUS")
        print("=" * 60)
        print("GPU Detector não disponível")
        print("Verifique se gpu_detector.py está instalado")
        print("=" * 60)
        return

    detector = get_gpu_detector()
    detector.print_summary()


def get_gpu_backend_config() -> Optional[BackendConfig]:
    """
    Obter configuração de backend GPU.

    Returns:
        BackendConfig com configuração recomendada, ou None se GPU não disponível
    """
    if not GPU_DETECTOR_AVAILABLE:
        return None

    detector = get_gpu_detector()
    return detector.get_backend_config()


def configure_gpu_inference(force_cpu: bool = False, min_vram_mb: int = 1024) -> Dict[str, Any]:
    """
    Configurar inferência GPU automaticamente.

    Este função detecta GPU disponível e retorna configuração ótima
    para inferência.

    Args:
        force_cpu: Forçar uso de CPU (ignora GPU)
        min_vram_mb: VRAM mínima necessária em MB

    Returns:
        Dicionário com configuração:
        {
            'device': 'cuda' ou 'cpu',
            'device_id': 0 ou -1,
            'dll_path': caminho para DLL otimizada,
            'vram_mb': VRAM disponível,
            'compute_capability': 'sm_61' ou None,
            'optimized': True se DLL otimizada,
            'backend': 'cuda' ou 'cpu'
        }
    """
    logger.info("[GPU] Configurando inferência GPU...")

    # Se forçar CPU, retornar configuração CPU
    if force_cpu:
        logger.info("[GPU] Forçando modo CPU (force_cpu=True)")
        return {
            "device": "cpu",
            "device_id": -1,
            "dll_path": "",
            "vram_mb": 0,
            "compute_capability": None,
            "optimized": False,
            "backend": "cpu",
            "reason": "CPU forçado por force_cpu=True",
        }

    # Se GPU detector não disponível, fallback para CPU
    if not GPU_DETECTOR_AVAILABLE:
        logger.warning("[GPU] GPU Detector não disponível, usando CPU")
        return {
            "device": "cpu",
            "device_id": -1,
            "dll_path": "",
            "vram_mb": 0,
            "compute_capability": None,
            "optimized": False,
            "backend": "cpu",
            "reason": "GPU Detector não disponível",
        }

    # Obter detector
    detector = get_gpu_detector()

    # Verificar se CUDA disponível
    if not detector.cuda_available:
        logger.info("[GPU] CUDA não disponível, usando CPU")
        return {
            "device": "cpu",
            "device_id": -1,
            "dll_path": "",
            "vram_mb": 0,
            "compute_capability": None,
            "optimized": False,
            "backend": "cpu",
            "reason": "CUDA não disponível",
        }

    # Obter configuração recomendada
    backend_config = detector.get_backend_config()

    # Verificar se backend é CUDA
    if backend_config.backend != "cuda":
        logger.info(f"[GPU] Backend recomendado: {backend_config.backend.upper()}")
        return {
            "device": "cpu",
            "device_id": -1,
            "dll_path": "",
            "vram_mb": 0,
            "compute_capability": None,
            "optimized": False,
            "backend": "cpu",
            "reason": f"Backend recomendado: {backend_config.backend}",
        }

    # Verificar VRAM mínima
    if detector.vram_available_mb < min_vram_mb:
        logger.warning(
            f"[GPU] VRAM insuficiente: {detector.vram_available_mb} MB < {min_vram_mb} MB"
        )
        logger.info("[GPU] Fallback para CPU")
        return {
            "device": "cpu",
            "device_id": -1,
            "dll_path": "",
            "vram_mb": 0,
            "compute_capability": None,
            "optimized": False,
            "backend": "cpu",
            "reason": f"VRAM insuficiente ({detector.vram_available_mb} MB < {min_vram_mb} MB)",
        }

    # GPU disponível e adequada
    logger.info(
        f"[GPU] GPU detectada: {detector.gpu_info[0].name if detector.gpu_info else 'Unknown'}"
    )
    logger.info(f"[GPU] VRAM: {detector.vram_available_mb} MB disponível")
    logger.info(f"[GPU] Compute: {detector.compute_capability}")
    logger.info(f"[GPU] DLL: {backend_config.dll_path}")
    logger.info(f"[GPU] Otimizada: {backend_config.optimized}")

    return {
        "device": "cuda",
        "device_id": backend_config.device_id,
        "dll_path": backend_config.dll_path,
        "vram_mb": detector.vram_available_mb,
        "compute_capability": detector.compute_capability,
        "optimized": backend_config.optimized,
        "backend": "cuda",
        "reason": "GPU CUDA disponível e adequada",
    }


def load_cuda_dll(dll_path: str) -> Optional[ctypes.CDLL]:
    """
    Carregar DLL CUDA.

    Args:
        dll_path: Caminho para DLL CUDA

    Returns:
        DLL carregada ou None se falhar
    """
    if not os.path.exists(dll_path):
        logger.warning(f"[GPU] DLL não encontrada: {dll_path}")
        return None

    try:
        # Adicionar diretório da DLL ao PATH
        dll_dir = os.path.dirname(dll_path)
        if os.name == "nt" and dll_dir not in os.environ.get("PATH", ""):
            os.environ["PATH"] = dll_dir + os.pathsep + os.environ.get("PATH", "")

            # Python 3.8+
            if hasattr(os, "add_dll_directory"):
                try:
                    os.add_dll_directory(dll_dir)
                except Exception as e:
                    logger.debug(f"[GPU] add_dll_directory falhou: {e}")

        # Carregar DLL
        lib = ctypes.CDLL(dll_path)
        logger.info(f"[GPU] DLL carregada: {dll_path}")
        return lib

    except Exception as e:
        logger.error(f"[GPU] Erro ao carregar DLL {dll_path}: {e}")
        return None


def setup_cuda_dll_signatures(lib: ctypes.CDLL):
    """
    Configurar assinaturas de funções da DLL CUDA.

    Args:
        lib: DLL CUDA carregada
    """
    if not lib:
        return

    # Configurar assinaturas básicas
    try:
        # create_tensor
        if hasattr(lib, "create_tensor"):
            lib.create_tensor.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
            lib.create_tensor.restype = ctypes.c_void_p

        # free_tensor
        if hasattr(lib, "free_tensor"):
            lib.free_tensor.argtypes = [ctypes.c_void_p]
            lib.free_tensor.restype = None

        # tensor_load_data
        if hasattr(lib, "tensor_load_data"):
            lib.tensor_load_data.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_int,
            ]

        # tensor_get_data
        if hasattr(lib, "tensor_get_data"):
            lib.tensor_get_data.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_int,
            ]

        # tensor_fill
        if hasattr(lib, "tensor_fill"):
            lib.tensor_fill.argtypes = [ctypes.c_void_p, ctypes.c_double]

        logger.debug("[GPU] Assinaturas CUDA configuradas")

    except Exception as e:
        logger.warning(f"[GPU] Erro ao configurar assinaturas: {e}")


def get_gpu_memory_info() -> Dict[str, int]:
    """
    Obter informações de memória GPU.

    Returns:
        Dicionário com informações de memória:
        {
            'total_mb': VRAM total em MB,
            'available_mb': VRAM disponível em MB,
            'used_mb': VRAM usada em MB
        }
    """
    if not GPU_DETECTOR_AVAILABLE:
        return {"total_mb": 0, "available_mb": 0, "used_mb": 0}

    detector = get_gpu_detector()

    if not detector.cuda_available:
        return {"total_mb": 0, "available_mb": 0, "used_mb": 0}

    return {
        "total_mb": detector.vram_total_mb,
        "available_mb": detector.vram_available_mb,
        "used_mb": detector.vram_total_mb - detector.vram_available_mb,
    }


def can_use_gpu_for_inference(
    required_vram_mb: int = 2048, min_compute_capability: Tuple[int, int] = (6, 0)
) -> bool:
    """
    Verificar se GPU pode ser usada para inferência.

    Args:
        required_vram_mb: VRAM mínima necessária em MB
        min_compute_capability: Compute capability mínima (major, minor)

    Returns:
        True se GPU pode ser usada
    """
    if not GPU_DETECTOR_AVAILABLE:
        return False

    detector = get_gpu_detector()

    if not detector.cuda_available:
        return False

    # Verificar VRAM
    if detector.vram_available_mb < required_vram_mb:
        logger.debug(f"[GPU] VRAM insuficiente: {detector.vram_available_mb} < {required_vram_mb}")
        return False

    # Verificar compute capability
    if detector.gpu_info:
        gpu = detector.gpu_info[0]
        current_cap = (gpu.compute_capability_major, gpu.compute_capability_minor)

        if current_cap < min_compute_capability:
            logger.debug(
                f"[GPU] Compute capability insuficiente: "
                f"{current_cap} < {min_compute_capability}"
            )
            return False

    return True


# Helper functions para integração com Qwen3VLGenerator


def auto_configure_device(device: str = "auto") -> str:
    """
    Auto-configurar device baseado em hardware disponível.

    Args:
        device: Device solicitado ('auto', 'cpu', 'cuda')

    Returns:
        Device resolvido ('cpu' ou 'cuda')
    """
    if device != "auto":
        return device

    # Auto-detect
    config = configure_gpu_inference()

    if config["backend"] == "cuda":
        logger.info("[GPU] Auto-detect: GPU disponível, usando CUDA")
        return "cuda"
    else:
        logger.info("[GPU] Auto-detect: GPU não disponível, usando CPU")
        return "cpu"


def get_optimal_dll_path() -> str:
    """
    Obter caminho para DLL ótima baseada em hardware.

    Returns:
        Caminho para DLL recomendada
    """
    if not GPU_DETECTOR_AVAILABLE:
        return ""

    detector = get_gpu_detector()
    config = detector.get_backend_config()

    return config.dll_path


__all__ = [
    "print_gpu_status",
    "get_gpu_backend_config",
    "configure_gpu_inference",
    "load_cuda_dll",
    "setup_cuda_dll_signatures",
    "get_gpu_memory_info",
    "can_use_gpu_for_inference",
    "auto_configure_device",
    "get_optimal_dll_path",
]
