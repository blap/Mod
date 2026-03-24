"""
Flash Attention - Python Wrapper

Wrapper Python para as implementações CUDA do Flash Attention (FA1, FA2, FA3).
Fornece auto-dispatch baseado na arquitetura GPU e fallback para CPU.

Estrutura:
- FA1: Tiled algorithm básico (sm_61+)
- FA2: Register sharing, loop fusion (sm_75+)
- FA3: Warp specialization (sm_80+)

Plugin Interface:
- FlashAttentionPlugin: Implementa IPlugin para integração com Inference-PIO
- FlashAttentionV2Plugin: Plugin v2 autocontido
- FlashAttentionV3Plugin: Plugin v3 autocontido

Plugin Manager:
- PluginManager: Gerenciador de plugins com auto-detecção
- create_flash_attention_plugin: Factory function

Wrappers:
- FlashAttentionV1Wrapper: Wrapper para FA1
- FlashAttentionV2Wrapper: Wrapper para FA2 (register sharing optimized)
- FlashAttentionV3Wrapper: Wrapper para FA3

Usage:
    # Plugin interface
    from inference_pio.plugins.flash_attention import FlashAttentionPlugin
    plugin = FlashAttentionPlugin()
    plugin.initialize("v2")
    output = plugin.forward(Q, K, V, causal=True)
    plugin.cleanup()

    # Plugins autocontidos v2/v3
    from inference_pio.plugins.flash_attention import FlashAttentionV2Plugin
    plugin = FlashAttentionV2Plugin({"causal": True})
    plugin.load()
    output = plugin.execute((Q, K, V))
    plugin.unload()

    # Plugin Manager (auto-detecção)
    from inference_pio.plugins.flash_attention import PluginManager
    manager = PluginManager()
    plugin = manager.get_best_plugin()
    
    # Factory function
    from inference_pio.plugins.flash_attention import create_flash_attention_plugin
    plugin = create_flash_attention_plugin("v3")

    # Wrappers
    from inference_pio.plugins.flash_attention import FlashAttentionV2Wrapper
    wrapper = FlashAttentionV2Wrapper()
    output = wrapper.forward(Q, K, V, batch_size, num_heads, seq_len, head_dim)

    # API de baixo nível
    from inference_pio.plugins.flash_attention import flash_attention
    O = flash_attention(q_ptr, k_ptr, v_ptr, o_ptr, batch_size, num_heads, seq_len, head_dim, causal=True)

Autor: Inference PIO Team
Data: 2026-03-22
"""

import logging
import os
import ctypes
from typing import Optional, Tuple
from pathlib import Path

logger = logging.getLogger(__name__)

# ============================================================================
# CONFIGURAÇÕES GLOBAIS
# ============================================================================

# Diretório do módulo
MODULE_DIR = Path(__file__).parent
BUILD_DIR = MODULE_DIR / "build"

# Diretório de compilação principal (raiz do projeto)
PROJECT_ROOT = MODULE_DIR.parent.parent.parent.parent
MAIN_BUILD_DIR = PROJECT_ROOT / "build"

def _find_dll(name: str) -> Path:
    """
    Encontrar DLL em múltiplos diretórios de build.

    Procura em:
    1. BUILD_DIR local (módulo flash_attention)
    2. MAIN_BUILD_DIR (raiz do projeto - onde são compiladas)

    Args:
        name: Nome da DLL

    Returns:
        Path da DLL encontrada ou None
    """
    # Tentar BUILD_DIR local primeiro
    local_path = BUILD_DIR / name
    if local_path.exists():
        return local_path

    # Tentar MAIN_BUILD_DIR (compilação principal)
    main_path = MAIN_BUILD_DIR / name
    if main_path.exists():
        return main_path

    return None

# DLLs disponíveis (auto-detect)
DLL_PATHS = {
    "v1": _find_dll("flash_attention_v1.dll"),
    "v2": _find_dll("flash_attention_v2.dll"),
    "v3": _find_dll("flash_attention_v3.dll"),
    "unified": _find_dll("flash_attention_unified.dll"),
    # DLLs integradas com 20 otimizações (procurar em MAIN_BUILD_DIR)
    "v1_integrated": _find_dll("flash_attention_v1_integrated.dll"),
    "v2_integrated": _find_dll("flash_attention_v2_integrated.dll"),
    "v3_integrated": _find_dll("flash_attention_v3_integrated.dll"),
}

# Filtrar None values
DLL_PATHS = {k: v for k, v in DLL_PATHS.items() if v is not None}

# DLL carregada
_loaded_dlls = {}

# ============================================================================
# CARREGAMENTO DE DLLS
# ============================================================================


def _load_dll(version: str = "unified") -> Optional[ctypes.CDLL]:
    """
    Carregar DLL do Flash Attention.

    Args:
        version: Versão da DLL ('v1', 'v2', 'v3', 'unified')

    Returns:
        DLL carregada ou None se não disponível
    """
    if version in _loaded_dlls:
        return _loaded_dlls[version]

    dll_path = DLL_PATHS.get(version)
    if dll_path is None or not dll_path.exists():
        logger.debug(f"Flash Attention {version} DLL não encontrada: {dll_path}")
        return None

    try:
        dll = ctypes.CDLL(str(dll_path))
        _loaded_dlls[version] = dll
        logger.info(f"Flash Attention {version} DLL carregada: {dll_path}")
        return dll
    except OSError as e:
        logger.warning(f"Falha ao carregar Flash Attention {version} DLL: {e}")
        return None


def _get_best_version() -> str:
    """
    Detectar melhor versão baseada na arquitetura GPU.

    Returns:
        Versão recomendada ('v1', 'v2', 'v3')
    """
    # Tentar carregar unified primeiro (tem auto-dispatch interno)
    if _load_dll("unified") is not None:
        return "unified"

    # Fallback para versões específicas
    if _load_dll("v3") is not None:
        return "v3"
    if _load_dll("v2") is not None:
        return "v2"
    if _load_dll("v1") is not None:
        return "v1"

    return None


# ============================================================================
# WRAPPERS CUDA
# ============================================================================


def flash_attention_v1_forward(
    Q: ctypes.c_void_p,
    K: ctypes.c_void_p,
    V: ctypes.c_void_p,
    O: ctypes.c_void_p,
    batch_size: int,
    num_heads: int,
    seq_len: int,
    head_dim: int,
    stream: int = 0,
) -> int:
    """
    Flash Attention V1 forward pass.

    Args:
        Q: Ponteiro para Query tensor [batch, heads, seq_len, head_dim]
        K: Ponteiro para Key tensor [batch, heads, seq_len, head_dim]
        V: Ponteiro para Value tensor [batch, heads, seq_len, head_dim]
        O: Ponteiro para Output tensor [batch, heads, seq_len, head_dim]
        batch_size: Número de samples no batch
        num_heads: Número de heads
        seq_len: Comprimento da sequência
        head_dim: Dimensão do head
        stream: CUDA stream (0 = default)

    Returns:
        0 em sucesso, -1 em erro
    """
    dll = _load_dll("v1")
    if dll is None:
        logger.error("Flash Attention V1 DLL não disponível")
        return -1

    # Configurar função
    func = dll.flash_attention_v1_forward_simple
    func.argtypes = [
        ctypes.c_void_p,  # Q
        ctypes.c_void_p,  # K
        ctypes.c_void_p,  # V
        ctypes.c_void_p,  # O
        ctypes.c_int,     # batch_size
        ctypes.c_int,     # num_heads
        ctypes.c_int,     # seq_len
        ctypes.c_int,     # head_dim
        ctypes.c_void_p,  # stream
    ]
    func.restype = ctypes.c_int

    return func(Q, K, V, O, batch_size, num_heads, seq_len, head_dim, stream)


def flash_attention_v2_forward(
    Q: ctypes.c_void_p,
    K: ctypes.c_void_p,
    V: ctypes.c_void_p,
    O: ctypes.c_void_p,
    batch_size: int,
    num_heads: int,
    seq_len: int,
    head_dim: int,
    causal: bool = False,
    stream: int = 0,
) -> int:
    """
    Flash Attention V2 forward pass.

    Args:
        Q: Ponteiro para Query tensor
        K: Ponteiro para Key tensor
        V: Ponteiro para Value tensor
        O: Ponteiro para Output tensor
        batch_size: Número de samples no batch
        num_heads: Número de heads
        seq_len: Comprimento da sequência
        head_dim: Dimensão do head
        causal: Aplicar máscara causal
        stream: CUDA stream

    Returns:
        0 em sucesso, -1 em erro
    """
    dll = _load_dll("v2")
    if dll is None:
        logger.error("Flash Attention V2 DLL não disponível")
        return -1

    # Configurar função
    func = dll.flash_attention_v2_forward
    func.argtypes = [
        ctypes.c_void_p,  # Q
        ctypes.c_void_p,  # K
        ctypes.c_void_p,  # V
        ctypes.c_void_p,  # O
        ctypes.c_int,     # batch_size
        ctypes.c_int,     # num_heads
        ctypes.c_int,     # seq_len
        ctypes.c_int,     # head_dim
        ctypes.c_bool,    # causal
        ctypes.c_void_p,  # stream
    ]
    func.restype = ctypes.c_int

    return func(Q, K, V, O, batch_size, num_heads, seq_len, head_dim, causal, stream)


def flash_attention_v3_forward(
    Q: ctypes.c_void_p,
    K: ctypes.c_void_p,
    V: ctypes.c_void_p,
    O: ctypes.c_void_p,
    batch_size: int,
    num_heads: int,
    seq_len: int,
    head_dim: int,
    causal: bool = False,
    stream: int = 0,
) -> int:
    """
    Flash Attention V3 forward pass (warp specialization).

    Args:
        Q: Ponteiro para Query tensor
        K: Ponteiro para Key tensor
        V: Ponteiro para Value tensor
        O: Ponteiro para Output tensor
        batch_size: Número de samples no batch
        num_heads: Número de heads
        seq_len: Comprimento da sequência
        head_dim: Dimensão do head
        causal: Aplicar máscara causal
        stream: CUDA stream

    Returns:
        0 em sucesso, -1 em erro
    """
    dll = _load_dll("v3")
    if dll is None:
        logger.error("Flash Attention V3 DLL não disponível")
        return -1

    # Configurar função
    func = dll.flash_attention_v3_forward
    func.argtypes = [
        ctypes.c_void_p,  # Q
        ctypes.c_void_p,  # K
        ctypes.c_void_p,  # V
        ctypes.c_void_p,  # O
        ctypes.c_int,     # batch_size
        ctypes.c_int,     # num_heads
        ctypes.c_int,     # seq_len
        ctypes.c_int,     # head_dim
        ctypes.c_bool,    # causal
        ctypes.c_void_p,  # stream
    ]
    func.restype = ctypes.c_int

    return func(Q, K, V, O, batch_size, num_heads, seq_len, head_dim, causal, stream)


def flash_attention_v3_mqa_forward(
    Q: ctypes.c_void_p,
    K: ctypes.c_void_p,
    V: ctypes.c_void_p,
    O: ctypes.c_void_p,
    batch_size: int,
    num_heads_q: int,
    num_heads_kv: int,
    seq_len: int,
    head_dim: int,
    causal: bool = False,
    stream: int = 0,
) -> int:
    """
    Flash Attention V3 MQA/GQA forward pass.

    Args:
        Q: Ponteiro para Query tensor [batch, heads_q, ...]
        K: Ponteiro para Key tensor [batch, heads_kv, ...]
        V: Ponteiro para Value tensor [batch, heads_kv, ...]
        O: Ponteiro para Output tensor [batch, heads_q, ...]
        batch_size: Número de samples no batch
        num_heads_q: Número de query heads
        num_heads_kv: Número de key/value heads
        seq_len: Comprimento da sequência
        head_dim: Dimensão do head
        causal: Aplicar máscara causal
        stream: CUDA stream

    Returns:
        0 em sucesso, -1 em erro
    """
    dll = _load_dll("v3")
    if dll is None:
        logger.error("Flash Attention V3 DLL não disponível")
        return -1

    # Configurar função
    func = dll.flash_attention_v3_mqa_forward
    func.argtypes = [
        ctypes.c_void_p,  # Q
        ctypes.c_void_p,  # K
        ctypes.c_void_p,  # V
        ctypes.c_void_p,  # O
        ctypes.c_int,     # batch_size
        ctypes.c_int,     # num_heads_q
        ctypes.c_int,     # num_heads_kv
        ctypes.c_int,     # seq_len
        ctypes.c_int,     # head_dim
        ctypes.c_bool,    # causal
        ctypes.c_void_p,  # stream
    ]
    func.restype = ctypes.c_int

    return func(Q, K, V, O, batch_size, num_heads_q, num_heads_kv, seq_len, head_dim, causal, stream)


def flash_attention_unified_forward(
    Q: ctypes.c_void_p,
    K: ctypes.c_void_p,
    V: ctypes.c_void_p,
    O: ctypes.c_void_p,
    batch_size: int,
    num_heads: int,
    seq_len: int,
    head_dim: int,
    causal: bool = False,
    stream: int = 0,
) -> int:
    """
    Flash Attention Unified forward pass (auto-dispatch).

    Seleciona automaticamente a melhor versão baseada na arquitetura GPU.

    Args:
        Q: Ponteiro para Query tensor
        K: Ponteiro para Key tensor
        V: Ponteiro para Value tensor
        O: Ponteiro para Output tensor
        batch_size: Número de samples no batch
        num_heads: Número de heads
        seq_len: Comprimento da sequência
        head_dim: Dimensão do head
        causal: Aplicar máscara causal
        stream: CUDA stream

    Returns:
        0 em sucesso, -1 em erro
    """
    dll = _load_dll("unified")
    if dll is None:
        logger.error("Flash Attention Unified DLL não disponível")
        return -1

    # Configurar função
    func = dll.flash_attention_forward
    func.argtypes = [
        ctypes.c_void_p,  # Q
        ctypes.c_void_p,  # K
        ctypes.c_void_p,  # V
        ctypes.c_void_p,  # O
        ctypes.c_int,     # batch_size
        ctypes.c_int,     # num_heads
        ctypes.c_int,     # seq_len
        ctypes.c_int,     # head_dim
        ctypes.c_bool,    # causal
        ctypes.c_void_p,  # stream
    ]
    func.restype = ctypes.c_int

    return func(Q, K, V, O, batch_size, num_heads, seq_len, head_dim, causal, stream)


# ============================================================================
# API DE ALTO NÍVEL
# ============================================================================


def flash_attention(
    Q: ctypes.c_void_p,
    K: ctypes.c_void_p,
    V: ctypes.c_void_p,
    O: ctypes.c_void_p,
    batch_size: int,
    num_heads: int,
    seq_len: int,
    head_dim: int,
    causal: bool = False,
    version: Optional[str] = None,
    stream: int = 0,
) -> int:
    """
    Flash Attention forward pass com auto-dispatch.

    Args:
        Q: Ponteiro para Query tensor
        K: Ponteiro para Key tensor
        V: Ponteiro para Value tensor
        O: Ponteiro para Output tensor
        batch_size: Número de samples no batch
        num_heads: Número de heads
        seq_len: Comprimento da sequência
        head_dim: Dimensão do head
        causal: Aplicar máscara causal
        version: Versão específica ('v1', 'v2', 'v3', None=auto)
        stream: CUDA stream

    Returns:
        0 em sucesso, -1 em erro
    """
    if version is None:
        # Auto-dispatch
        return flash_attention_unified_forward(
            Q, K, V, O, batch_size, num_heads, seq_len, head_dim, causal, stream
        )
    elif version == "v1":
        return flash_attention_v1_forward(
            Q, K, V, O, batch_size, num_heads, seq_len, head_dim, stream
        )
    elif version == "v2":
        return flash_attention_v2_forward(
            Q, K, V, O, batch_size, num_heads, seq_len, head_dim, causal, stream
        )
    elif version == "v3":
        return flash_attention_v3_forward(
            Q, K, V, O, batch_size, num_heads, seq_len, head_dim, causal, stream
        )
    else:
        logger.error(f"Versão desconhecida: {version}")
        return -1


def get_version_info() -> dict:
    """
    Obter informações sobre versões disponíveis.

    Returns:
        Dicionário com informações de versões
    """
    available = {}
    for version in ["v1", "v2", "v3", "unified"]:
        dll = _load_dll(version)
        available[version] = dll is not None

    best = _get_best_version()

    return {
        "available": available,
        "best": best,
        "dll_dir": str(BUILD_DIR),
    }


# ============================================================================
# BACKWARD PASS WRAPPERS
# ============================================================================


def flash_attention_v1_backward(
    Q: ctypes.c_void_p,
    K: ctypes.c_void_p,
    V: ctypes.c_void_p,
    O: ctypes.c_void_p,
    dO: ctypes.c_void_p,
    dQ: ctypes.c_void_p,
    dK: ctypes.c_void_p,
    dV: ctypes.c_void_p,
    batch_size: int,
    num_heads: int,
    seq_len: int,
    head_dim: int,
    causal: bool = False,
    stream: int = 0,
) -> int:
    """
    Flash Attention V1 backward pass.

    Args:
        Q: Ponteiro para Query tensor
        K: Ponteiro para Key tensor
        V: Ponteiro para Value tensor
        O: Ponteiro para Output tensor (do forward)
        dO: Ponteiro para gradiente de O
        dQ: Ponteiro para gradiente de Q (output)
        dK: Ponteiro para gradiente de K (output)
        dV: Ponteiro para gradiente de V (output)
        batch_size: Número de samples no batch
        num_heads: Número de heads
        seq_len: Comprimento da sequência
        head_dim: Dimensão do head
        causal: Aplicar máscara causal
        stream: CUDA stream

    Returns:
        0 em sucesso, -1 em erro
    """
    dll = _load_dll("v1")
    if dll is None:
        logger.error("Flash Attention V1 DLL não disponível")
        return -1

    # Configurar função
    func = dll.flash_attention_v1_backward
    func.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,  # Q, K, V
        ctypes.c_void_p, ctypes.c_void_p,  # O, dO
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,  # dQ, dK, dV
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,  # batch, heads, seq, dim
        ctypes.c_bool,  # causal
        ctypes.c_void_p,  # stream
    ]
    func.restype = ctypes.c_int

    return func(Q, K, V, O, dO, dQ, dK, dV, batch_size, num_heads, seq_len, head_dim, causal, stream)


def flash_attention_v2_backward(
    Q: ctypes.c_void_p,
    K: ctypes.c_void_p,
    V: ctypes.c_void_p,
    O: ctypes.c_void_p,
    dO: ctypes.c_void_p,
    dQ: ctypes.c_void_p,
    dK: ctypes.c_void_p,
    dV: ctypes.c_void_p,
    batch_size: int,
    num_heads: int,
    seq_len: int,
    head_dim: int,
    causal: bool = False,
    stream: int = 0,
) -> int:
    """
    Flash Attention V2 backward pass.

    Args:
        Q: Ponteiro para Query tensor
        K: Ponteiro para Key tensor
        V: Ponteiro para Value tensor
        O: Ponteiro para Output tensor (do forward)
        dO: Ponteiro para gradiente de O
        dQ: Ponteiro para gradiente de Q (output)
        dK: Ponteiro para gradiente de K (output)
        dV: Ponteiro para gradiente de V (output)
        batch_size: Número de samples no batch
        num_heads: Número de heads
        seq_len: Comprimento da sequência
        head_dim: Dimensão do head
        causal: Aplicar máscara causal
        stream: CUDA stream

    Returns:
        0 em sucesso, -1 em erro
    """
    dll = _load_dll("v2")
    if dll is None:
        logger.error("Flash Attention V2 DLL não disponível")
        return -1

    # Configurar função
    func = dll.flash_attention_v2_backward
    func.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,  # Q, K, V
        ctypes.c_void_p, ctypes.c_void_p,  # O, dO
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,  # dQ, dK, dV
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,  # batch, heads, seq, dim
        ctypes.c_bool,  # causal
        ctypes.c_void_p,  # stream
    ]
    func.restype = ctypes.c_int

    return func(Q, K, V, O, dO, dQ, dK, dV, batch_size, num_heads, seq_len, head_dim, causal, stream)


def flash_attention_v3_backward(
    Q: ctypes.c_void_p,
    K: ctypes.c_void_p,
    V: ctypes.c_void_p,
    O: ctypes.c_void_p,
    dO: ctypes.c_void_p,
    dQ: ctypes.c_void_p,
    dK: ctypes.c_void_p,
    dV: ctypes.c_void_p,
    batch_size: int,
    num_heads: int,
    seq_len: int,
    head_dim: int,
    causal: bool = False,
    stream: int = 0,
) -> int:
    """
    Flash Attention V3 backward pass (warp specialization).

    Args:
        Q: Ponteiro para Query tensor
        K: Ponteiro para Key tensor
        V: Ponteiro para Value tensor
        O: Ponteiro para Output tensor (do forward)
        dO: Ponteiro para gradiente de O
        dQ: Ponteiro para gradiente de Q (output)
        dK: Ponteiro para gradiente de K (output)
        dV: Ponteiro para gradiente de V (output)
        batch_size: Número de samples no batch
        num_heads: Número de heads
        seq_len: Comprimento da sequência
        head_dim: Dimensão do head
        causal: Aplicar máscara causal
        stream: CUDA stream

    Returns:
        0 em sucesso, -1 em erro
    """
    dll = _load_dll("v3")
    if dll is None:
        logger.error("Flash Attention V3 DLL não disponível")
        return -1

    # Configurar função
    func = dll.flash_attention_v3_backward
    func.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,  # Q, K, V
        ctypes.c_void_p, ctypes.c_void_p,  # O, dO
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,  # dQ, dK, dV
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,  # batch, heads, seq, dim
        ctypes.c_bool,  # causal
        ctypes.c_void_p,  # stream
    ]
    func.restype = ctypes.c_int

    return func(Q, K, V, O, dO, dQ, dK, dV, batch_size, num_heads, seq_len, head_dim, causal, stream)


def flash_attention_backward(
    Q: ctypes.c_void_p,
    K: ctypes.c_void_p,
    V: ctypes.c_void_p,
    O: ctypes.c_void_p,
    dO: ctypes.c_void_p,
    dQ: ctypes.c_void_p,
    dK: ctypes.c_void_p,
    dV: ctypes.c_void_p,
    batch_size: int,
    num_heads: int,
    seq_len: int,
    head_dim: int,
    causal: bool = False,
    version: Optional[str] = None,
    stream: int = 0,
) -> int:
    """
    Flash Attention backward pass com auto-dispatch.

    Args:
        Q: Ponteiro para Query tensor
        K: Ponteiro para Key tensor
        V: Ponteiro para Value tensor
        O: Ponteiro para Output tensor (do forward)
        dO: Ponteiro para gradiente de O
        dQ: Ponteiro para gradiente de Q (output)
        dK: Ponteiro para gradiente de K (output)
        dV: Ponteiro para gradiente de V (output)
        batch_size: Número de samples no batch
        num_heads: Número de heads
        seq_len: Comprimento da sequência
        head_dim: Dimensão do head
        causal: Aplicar máscara causal
        version: Versão específica ('v1', 'v2', 'v3', None=auto)
        stream: CUDA stream

    Returns:
        0 em sucesso, -1 em erro
    """
    if version is None:
        # Auto-dispatch: usar melhor versão disponível
        best = _get_best_version()
        if best == "unified":
            # Unified pode não ter backward, fallback para v3
            version = "v3"
        else:
            version = best

    if version == "v1":
        return flash_attention_v1_backward(
            Q, K, V, O, dO, dQ, dK, dV, batch_size, num_heads, seq_len, head_dim, causal, stream
        )
    elif version == "v2":
        return flash_attention_v2_backward(
            Q, K, V, O, dO, dQ, dK, dV, batch_size, num_heads, seq_len, head_dim, causal, stream
        )
    elif version == "v3":
        return flash_attention_v3_backward(
            Q, K, V, O, dO, dQ, dK, dV, batch_size, num_heads, seq_len, head_dim, causal, stream
        )
    else:
        logger.error(f"Versão desconhecida: {version}")
        return -1


# ============================================================================
# INICIALIZAÇÃO
# ============================================================================


def init():
    """
    Inicializar módulo Flash Attention.

    Carrega DLLs e detecta arquitetura GPU.
    """
    logger.info("Inicializando Flash Attention...")

    info = get_version_info()
    logger.info(f"Versões disponíveis: {info['available']}")
    logger.info(f"Melhor versão: {info['best']}")

    if info['best'] is None:
        logger.warning("Nenhuma DLL do Flash Attention encontrada!")
        logger.warning(f"Verifique o diretório: {info['dll_dir']}")
    else:
        logger.info(f"Usando Flash Attention {info['best']}")


# ============================================================================
# EXPORTS
# ============================================================================


__all__ = [
    # ========================================================================
    # PLUGIN (IPlugin interface) - NOVOS PLUGINS AUTOCONTIDOS
    # ========================================================================
    "FlashAttentionPlugin",
    "FlashAttentionV2Plugin",
    "FlashAttentionV3Plugin",
    "IPlugin",

    # ========================================================================
    # PLUGIN MANAGER
    # ========================================================================
    "PluginManager",
    "create_flash_attention_plugin",

    # ========================================================================
    # WRAPPERS (organized subdirectory)
    # ========================================================================
    "FlashAttentionV1Wrapper",
    "FlashAttentionV2Wrapper",
    "FlashAttentionV3Wrapper",

    # ========================================================================
    # INICIALIZAÇÃO
    # ========================================================================
    "init",
    "get_version_info",

    # ========================================================================
    # API DE ALTO NÍVEL - FORWARD
    # ========================================================================
    "flash_attention",
    "flash_attention_forward",

    # ========================================================================
    # API DE ALTO NÍVEL - BACKWARD
    # ========================================================================
    "flash_attention_backward",

    # ========================================================================
    # FORWARD WRAPPERS ESPECÍFICOS
    # ========================================================================
    "flash_attention_v1_forward",
    "flash_attention_v2_forward",
    "flash_attention_v3_forward",
    "flash_attention_v3_mqa_forward",
    "flash_attention_unified_forward",

    # ========================================================================
    # BACKWARD WRAPPERS ESPECÍFICOS
    # ========================================================================
    "flash_attention_v1_backward",
    "flash_attention_v2_backward",
    "flash_attention_v3_backward",

    # ========================================================================
    # FLASH ATTENTION PASCAL (sm_61)
    # ========================================================================
    "flash_attention_pascal",
    "flash_attention_pascal_wrapper",

    # ========================================================================
    # EMULAÇÃO PASCAL (sm_61)
    # ========================================================================
    # TMA Emulation
    "TmaEmulator",
    "tma_emulation_wrapper",

    # WGMMMA Emulation
    "WgmmaEmulator",
    "wgmma_emulation_wrapper",

    # Pipeline Emulation
    "PipelineEmulator",
    "pipeline_emulation_wrapper",
]

# ============================================================================
# PLUGIN IMPORTS
# ============================================================================

from .plugin import FlashAttentionPlugin

# ============================================================================
# NOVOS PLUGINS AUTOCONTIDOS V2/V3
# ============================================================================

from .v2_plugin import FlashAttentionV2Plugin, IPlugin
from .v3_plugin import FlashAttentionV3Plugin
from .plugin_manager import PluginManager, create_flash_attention_plugin

# ============================================================================
# WRAPPERS IMPORTS (organized subdirectory)
# ============================================================================

from .wrappers import (
    FlashAttentionV1Wrapper,
    FlashAttentionV2Wrapper,
    FlashAttentionV3Wrapper,
)

# ============================================================================
# IMPORTS DE WRAPPERS PASCAL
# ============================================================================

from . import flash_attention_pascal_wrapper
from . import tma_emulation_wrapper
from . import wgmma_emulation_wrapper
from . import pipeline_emulation_wrapper

# Emulation wrappers
from .flash_attention_pascal_wrapper import flash_attention_pascal, FlashAttentionPascal
from .tma_emulation_wrapper import TmaEmulator
from .wgmma_emulation_wrapper import WgmmaEmulator
from .pipeline_emulation_wrapper import PipelineEmulator

# Auto-inicializar quando importado
init()
