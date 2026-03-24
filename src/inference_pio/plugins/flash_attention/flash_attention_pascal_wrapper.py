"""
Wrapper Python para Flash Attention Pascal.

Interface Python para as implementações CUDA do Flash Attention otimizadas
para arquitetura Pascal (sm_61). Fornece forward pass com suporte a versão
padrão e otimizada.

Usage:
    from inference_pio.plugins.flash_attention import flash_attention_pascal

    # Forward pass com versão otimizada (default)
    ret = flash_attention_pascal.forward(
        q_ptr, k_ptr, v_ptr, o_ptr,
        batch_size=32, num_heads=8, seq_len=512, head_dim=64,
        scale=0.125, use_optimized=True
    )

    # Forward pass com versão padrão
    ret = flash_attention_pascal.forward(
        q_ptr, k_ptr, v_ptr, o_ptr,
        batch_size=32, num_heads=8, seq_len=512, head_dim=64,
        use_optimized=False
    )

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


class FlashAttentionPascal:
    """
    Flash Attention para arquitetura Pascal (sm_61).

    Fornece forward pass de Flash Attention com duas implementações:
    - Versão padrão: Implementação básica tiled
    - Versão otimizada: Implementação com otimizações específicas para Pascal

    Attributes:
        dll: DLL da versão padrão
        dll_opt: DLL da versão otimizada
    """

    def __init__(self):
        """Inicializar Flash Attention Pascal."""
        self.dll = _load_dll("flash_attention_pascal")
        self.dll_opt = _load_dll("flash_attention_pascal_optimized")

        if self.dll is None and self.dll_opt is None:
            logger.warning("Nenhuma DLL do Flash Attention Pascal encontrada")
        else:
            if self.dll:
                logger.info("Flash Attention Pascal DLL carregada")
            if self.dll_opt:
                logger.info("Flash Attention Pascal Optimized DLL carregada")

    def forward(
        self,
        q_ptr: int,
        k_ptr: int,
        v_ptr: int,
        o_ptr: int,
        batch_size: int,
        num_heads: int,
        seq_len: int,
        head_dim: int,
        scale: float = 0.125,
        use_optimized: bool = True
    ) -> int:
        """
        Forward pass de Flash Attention.

        Args:
            q_ptr: Ponteiro para Query tensor [batch, heads, seq_len, head_dim]
            k_ptr: Ponteiro para Key tensor [batch, heads, seq_len, head_dim]
            v_ptr: Ponteiro para Value tensor [batch, heads, seq_len, head_dim]
            o_ptr: Ponteiro para Output tensor [batch, heads, seq_len, head_dim]
            batch_size: Número de samples no batch
            num_heads: Número de heads
            seq_len: Comprimento da sequência
            head_dim: Dimensão do head
            scale: Scale factor (1/sqrt(head_dim)), default=0.125
            use_optimized: Usar versão otimizada (default=True)

        Returns:
            0 em sucesso, -1 em erro
        """
        dll = self.dll_opt if use_optimized else self.dll

        if dll is None:
            logger.error("DLL do Flash Attention Pascal não disponível")
            return -1

        try:
            # Usar a funcao correta dependendo da DLL
            if use_optimized:
                func = dll.flash_attention_v1_pascal_optimized_forward
            else:
                func = dll.flash_attention_v1_pascal_forward

            func.argtypes = [
                ctypes.POINTER(ctypes.c_float),  # Q
                ctypes.POINTER(ctypes.c_float),  # K
                ctypes.POINTER(ctypes.c_float),  # V
                ctypes.POINTER(ctypes.c_float),  # O
                ctypes.c_int,     # batch_size
                ctypes.c_int,     # num_heads
                ctypes.c_int,     # seq_len
                ctypes.c_int,     # head_dim
                ctypes.c_float,   # scale
            ]
            func.restype = ctypes.c_int

            # Converter ponteiros int para POINTER(c_float)
            q_float = ctypes.cast(q_ptr, ctypes.POINTER(ctypes.c_float))
            k_float = ctypes.cast(k_ptr, ctypes.POINTER(ctypes.c_float))
            v_float = ctypes.cast(v_ptr, ctypes.POINTER(ctypes.c_float))
            o_float = ctypes.cast(o_ptr, ctypes.POINTER(ctypes.c_float))

            result = func(
                q_float, k_float, v_float, o_float,
                batch_size, num_heads, seq_len, head_dim,
                scale
            )

            if result != 0:
                logger.error(f"Flash Attention Pascal forward falhou com código {result}")

            return result

        except AttributeError as e:
            logger.error(f"Função flash_attention_v1_pascal_forward não encontrada: {e}")
            return -1
        except Exception as e:
            logger.error(f"Erro ao executar Flash Attention Pascal forward: {e}")
            return -1

    def is_available(self) -> bool:
        """
        Verificar se alguma DLL está disponível.

        Returns:
            True se pelo menos uma DLL está carregada
        """
        return self.dll is not None or self.dll_opt is not None

    def is_optimized_available(self) -> bool:
        """
        Verificar se DLL otimizada está disponível.

        Returns:
            True se DLL otimizada está carregada
        """
        return self.dll_opt is not None


# Export singleton
flash_attention_pascal = FlashAttentionPascal()


__all__ = [
    "FlashAttentionPascal",
    "flash_attention_pascal",
]
