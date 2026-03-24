"""
Wrapper para WGMMMA Emulation.

Interface Python para emulação de WGMMMA (Warp Group Matrix Multiply-Accumulate)
para arquiteturas que não suportam WGMMMA nativo (Pascal sm_61).

WGMMMA fornece operações de matriz aceleradas por warp group, essenciais
para kernels de atenção eficientes em arquiteturas modernas.

Usage:
    from inference_pio.plugins.flash_attention import WgmmaEmulator

    wgmma = WgmmaEmulator()
    
    # Inicializar com ponteiros e dimensões
    ret = wgmma.init(sA_ptr, sB_ptr, sC_ptr, m=64, n=64, k=64)
    
    # Matrix multiply: D = A @ B + C
    ret = wgmma.mma_sync(a_offset=0, b_offset=0, c_offset=0, d_offset=0)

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


class WgmmaEmulator:
    """
    WGMMMA Emulator para arquitetura Pascal (sm_61).

    Emula operações WGMMMA (Warp Group Matrix Multiply-Accumulate) que
    estão disponíveis apenas em arquiteturas mais recentes (Hopper+).
    Esta emulação permite executar kernels de matriz em Pascal com
    interface compatível com Hopper.

    Operações suportadas:
    - wgmma_init: Inicializar operandos e dimensões
    - wgmma_mma_sync: Executar matrix multiply com sincronização

    Attributes:
        dll: DLL carregada do WGMMMA emulator
    """

    def __init__(self):
        """Inicializar WGMMMA Emulator."""
        self.dll = _load_dll("wgmma_emulation")

        if self.dll is None:
            logger.warning("DLL do WGMMMA Emulation não encontrada")
        else:
            logger.info("WGMMMA Emulation DLL carregada")

    def init(
        self,
        sA_ptr: int,
        sB_ptr: int,
        sC_ptr: int,
        m: int,
        n: int,
        k: int
    ) -> int:
        """
        Inicializar WGMMMA.

        Configura os ponteiros dos operandos em shared memory e as
        dimensões da matriz para operações subsequentes.

        Args:
            sA_ptr: Ponteiro para matriz A em shared memory [m, k]
            sB_ptr: Ponteiro para matriz B em shared memory [k, n]
            sC_ptr: Ponteiro para matriz C em shared memory [m, n]
            m: Dimensão M (linhas de A e C)
            n: Dimensão N (colunas de B e C)
            k: Dimensão K (colunas de A, linhas de B)

        Returns:
            0 em sucesso, -1 em erro
        """
        if self.dll is None:
            logger.error("WGMMMA Emulation DLL não disponível")
            return -1

        try:
            func = self.dll.wgmma_init
            func.argtypes = [
                ctypes.c_void_p,  # sA_ptr
                ctypes.c_void_p,  # sB_ptr
                ctypes.c_void_p,  # sC_ptr
                ctypes.c_int,     # m
                ctypes.c_int,     # n
                ctypes.c_int,     # k
            ]
            func.restype = ctypes.c_int

            result = func(sA_ptr, sB_ptr, sC_ptr, m, n, k)

            if result != 0:
                logger.error(f"WGMMMA init falhou com código {result}")

            return result

        except AttributeError as e:
            logger.error(f"Função wgmma_init não encontrada: {e}")
            return -1
        except Exception as e:
            logger.error(f"Erro ao executar WGMMMA init: {e}")
            return -1

    def mma_sync(
        self,
        a_offset: int,
        b_offset: int,
        c_offset: int,
        d_offset: int
    ) -> int:
        """
        Matrix multiply: D = A @ B + C.

        Executa operação de matriz multiply-acumulate com sincronização
        de warp group. Os offsets especificam a posição dos operandos
        dentro dos buffers de shared memory.

        Args:
            a_offset: Offset em bytes para matriz A dentro do buffer
            b_offset: Offset em bytes para matriz B dentro do buffer
            c_offset: Offset em bytes para matriz C dentro do buffer
            d_offset: Offset em bytes para matriz D (resultado) dentro do buffer

        Returns:
            0 em sucesso, -1 em erro
        """
        if self.dll is None:
            logger.error("WGMMMA Emulation DLL não disponível")
            return -1

        try:
            func = self.dll.wgmma_mma_sync
            func.argtypes = [
                ctypes.c_int,  # a_offset
                ctypes.c_int,  # b_offset
                ctypes.c_int,  # c_offset
                ctypes.c_int,  # d_offset
            ]
            func.restype = ctypes.c_int

            result = func(a_offset, b_offset, c_offset, d_offset)

            if result != 0:
                logger.error(f"WGMMMA mma_sync falhou com código {result}")

            return result

        except AttributeError as e:
            logger.error(f"Função wgmma_mma_sync não encontrada: {e}")
            return -1
        except Exception as e:
            logger.error(f"Erro ao executar WGMMMA mma_sync: {e}")
            return -1

    def is_available(self) -> bool:
        """
        Verificar se DLL está disponível.

        Returns:
            True se DLL está carregada
        """
        return self.dll is not None


__all__ = [
    "WgmmaEmulator",
]
