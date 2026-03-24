"""
Wrapper para TMA Emulation.

Interface Python para emulação de TMA (Tensor Memory Accelerator) para
arquiteturas que não suportam TMA nativo (Pascal sm_61).

TMA fornece operações async de carga/descarga entre memória global e
shared memory, essenciais para pipelines de memória eficientes.

Usage:
    from inference_pio.plugins.flash_attention import TmaEmulator

    tma = TmaEmulator()
    tma.init()
    
    # Load async: Global → Shared Memory
    ret = tma.load_async(gmem_ptr, smem_ptr, tile_m=64, tile_n=64, elem_size=16)

Autor: Inference PIO Team
Data: 2026-03-16
"""

import ctypes
import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

MODULE_DIR = Path(__file__).parent
BUILD_DIR = MODULE_DIR / "build"


def _load_dll(name: str) -> Optional[ctypes.CDLL]:
    """
    Carregar DLL pelo nome.

    Args:
        name: Nome da DLL (sem extensão)

    Returns:
        DLL carregada ou None se não encontrada
    """
    dll_path = BUILD_DIR / f"{name}.dll"
    if dll_path.exists():
        try:
            dll = ctypes.CDLL(str(dll_path))
            logger.debug(f"DLL carregada: {dll_path}")
            return dll
        except OSError as e:
            logger.warning(f"Falha ao carregar DLL {dll_path}: {e}")
            return None
    logger.debug(f"DLL não encontrada: {dll_path}")
    return None


class TmaEmulator:
    """
    TMA Emulator para arquitetura Pascal (sm_61).

    Emula operações TMA (Tensor Memory Accelerator) que estão disponíveis
    apenas em arquiteturas mais recentes (Hopper+). Esta emulação permite
    que código escrito para Hopper funcione em Pascal com performance
    razoável.

    Operações suportadas:
    - tma_load_async: Carga async Global → Shared Memory
    - tma_store_async: Descarga async Shared → Global Memory (futuro)

    Attributes:
        dll: DLL carregada do TMA emulator
    """

    def __init__(self):
        """Inicializar TMA Emulator."""
        self.dll = _load_dll("tma_emulation")

        if self.dll is None:
            logger.warning("DLL do TMA Emulation não encontrada")
        else:
            logger.info("TMA Emulation DLL carregada")

    def init(self) -> int:
        """
        Inicializar TMA emulator.

        Deve ser chamado antes de usar qualquer operação TMA.

        Returns:
            0 em sucesso, -1 em erro
        """
        if self.dll is None:
            logger.error("TMA Emulation DLL não disponível")
            return -1

        try:
            func = self.dll.tma_emulator_init
            func.argtypes = []
            func.restype = None

            func()
            logger.debug("TMA emulator inicializado")
            return 0

        except AttributeError as e:
            logger.error(f"Função tma_emulator_init não encontrada: {e}")
            return -1
        except Exception as e:
            logger.error(f"Erro ao inicializar TMA emulator: {e}")
            return -1

    def load_async(
        self,
        gmem_ptr: int,
        smem_ptr: int,
        tile_m: int,
        tile_n: int,
        elem_size: int
    ) -> int:
        """
        Load async: Global Memory → Shared Memory.

        Opera de forma assíncrona, permitindo overlap com computação.

        Args:
            gmem_ptr: Ponteiro para memória global (origem)
            smem_ptr: Ponteiro para shared memory (destino)
            tile_m: Dimensão M do tile
            tile_n: Dimensão N do tile
            elem_size: Tamanho do elemento em bytes (16=fp16, 32=fp32)

        Returns:
            0 em sucesso, -1 em erro
        """
        if self.dll is None:
            logger.error("TMA Emulation DLL não disponível")
            return -1

        try:
            func = self.dll.tma_load_async
            func.argtypes = [
                ctypes.c_void_p,  # gmem_ptr
                ctypes.c_void_p,  # smem_ptr
                ctypes.c_int,     # tile_m
                ctypes.c_int,     # tile_n
                ctypes.c_int,     # elem_size
            ]
            func.restype = ctypes.c_int

            result = func(gmem_ptr, smem_ptr, tile_m, tile_n, elem_size)

            if result != 0:
                logger.error(f"TMA load_async falhou com código {result}")

            return result

        except AttributeError as e:
            logger.error(f"Função tma_load_async não encontrada: {e}")
            return -1
        except Exception as e:
            logger.error(f"Erro ao executar TMA load_async: {e}")
            return -1

    def store_async(
        self,
        smem_ptr: int,
        gmem_ptr: int,
        tile_m: int,
        tile_n: int,
        elem_size: int
    ) -> int:
        """
        Store async: Shared Memory → Global Memory.

        Opera de forma assíncrona, permitindo overlap com computação.

        Args:
            smem_ptr: Ponteiro para shared memory (origem)
            gmem_ptr: Ponteiro para memória global (destino)
            tile_m: Dimensão M do tile
            tile_n: Dimensão N do tile
            elem_size: Tamanho do elemento em bytes

        Returns:
            0 em sucesso, -1 em erro
        """
        if self.dll is None:
            logger.error("TMA Emulation DLL não disponível")
            return -1

        try:
            func = self.dll.tma_store_async
            func.argtypes = [
                ctypes.c_void_p,  # smem_ptr
                ctypes.c_void_p,  # gmem_ptr
                ctypes.c_int,     # tile_m
                ctypes.c_int,     # tile_n
                ctypes.c_int,     # elem_size
            ]
            func.restype = ctypes.c_int

            result = func(smem_ptr, gmem_ptr, tile_m, tile_n, elem_size)

            if result != 0:
                logger.error(f"TMA store_async falhou com código {result}")

            return result

        except AttributeError as e:
            logger.error(f"Função tma_store_async não encontrada: {e}")
            return -1
        except Exception as e:
            logger.error(f"Erro ao executar TMA store_async: {e}")
            return -1

    def is_available(self) -> bool:
        """
        Verificar se DLL está disponível.

        Returns:
            True se DLL está carregada
        """
        return self.dll is not None


__all__ = [
    "TmaEmulator",
]
