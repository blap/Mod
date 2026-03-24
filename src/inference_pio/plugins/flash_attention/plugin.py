"""
FlashAttentionPlugin - Plugin de Flash Attention para Inference-PIO

Este plugin implementa a interface IPlugin para fornecer Flash Attention
como um plugin autocontido com suporte a múltiplas versões (FA1, FA2, FA3).

Estrutura:
- plugin.py: Implementação da classe FlashAttentionPlugin (IPlugin)
- wrappers/: Wrappers para diferentes versões (v1, v2, v3)
- kernels/: Kernels CUDA (existente)
- tests/: Testes do plugin

Usage:
    from inference_pio.plugins.flash_attention.plugin import FlashAttentionPlugin
    from inference_pio.plugins.base.interface import IPlugin

    plugin = FlashAttentionPlugin()
    assert isinstance(plugin, IPlugin)

    if plugin.initialize("v3"):
        info = plugin.get_device_info()
        output = plugin.forward(Q, K, V, causal=True)
        plugin.cleanup()

Autor: Inference PIO Team
Data: 2026-03-22
"""

import ctypes
import logging
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from inference_pio.plugins.base.interface import IPlugin

logger = logging.getLogger(__name__)


class FlashAttentionPlugin(IPlugin):
    """
    Plugin de Flash Attention para Inference-PIO.

    Implementa a interface IPlugin para fornecer Flash Attention como um plugin
    autocontido com suporte a múltiplas versões e fallback para CPU.

    Features:
    - Suporte a Flash Attention V1, V2, V3
    - Auto-dispatch baseado na arquitetura GPU
    - Fallback para implementação Python pura
    - Forward e backward pass
    - Suporte a causal masking
    - Zero dependências externas (autocontido)

    Atributos:
        version (str): Versão do Flash Attention
        device_info (dict): Informações do dispositivo
        dll (ctypes.CDLL): DLL carregada
        initialized (bool): Estado de inicialização

    Exemplo:
        >>> plugin = FlashAttentionPlugin()
        >>> if plugin.initialize("v3"):
        ...     output = plugin.forward(Q, K, V, causal=True)
        ...     plugin.cleanup()
    """

    def __init__(self):
        """Inicializa o plugin Flash Attention."""
        self._initialized = False
        self._version: Optional[str] = None
        self._dll: Optional[ctypes.CDLL] = None
        self._device_info: Dict[str, Any] = {}
        self._batch_size: int = 1
        self._num_heads: int = 8
        self._seq_len: int = 128
        self._head_dim: int = 64
        self._scale: float = 1.0 / math.sqrt(self._head_dim)

    def initialize(self, version: str = "auto") -> bool:
        """
        Inicializa o plugin e carrega a DLL apropriada.

        Args:
            version: Versão do Flash Attention ("auto", "v1", "v2", "v3", "v4")

        Returns:
            bool: True se inicialização foi bem-sucedida

        Exemplo:
            >>> plugin = FlashAttentionPlugin()
            >>> if plugin.initialize("v4"):
            ...     print("Plugin inicializado")
        """
        try:
            logger.info(f"Inicializando FlashAttentionPlugin com versão: {version}")

            self._version = version
            self._dll = self._load_dll(version)

            self._device_info = self._detect_device_info()
            self._initialized = True

            logger.info(f"FlashAttentionPlugin inicializado: {self._device_info}")
            return True

        except Exception as e:
            logger.error(f"Falha ao inicializar FlashAttentionPlugin: {e}")
            self._initialized = False
            return False

    def _load_dll(self, version: str) -> Optional[ctypes.CDLL]:
        """
        Carrega DLL do Flash Attention.

        Args:
            version: Versão da DLL

        Returns:
            DLL carregada ou None
        """
        dll_names = self._get_dll_names(version)

        search_paths = [
            Path(__file__).parent,
            Path(__file__).parent / "build",
            Path(__file__).parent.parent.parent.parent / "build",
        ]

        for dll_name in dll_names:
            for base_path in search_paths:
                dll_path = base_path / dll_name
                if dll_path.exists():
                    try:
                        dll = ctypes.CDLL(str(dll_path))
                        self._setup_dll_signatures(dll, version)
                        logger.info(f"DLL carregada: {dll_path}")
                        return dll
                    except OSError as e:
                        logger.warning(f"Falha ao carregar DLL {dll_path}: {e}")

        logger.warning(f"Nenhuma DLL encontrada para versão {version}, usando fallback Python")
        return None

    def _get_dll_names(self, version: str) -> List[str]:
        """
        Obtém nomes possíveis de DLL para uma versão.

        Args:
            version: Versão do Flash Attention

        Returns:
            Lista de nomes de DLL possíveis
        """
        if os.name == "nt":
            ext = ".dll"
        else:
            ext = ".so"

        names_map = {
            "v1": [f"flash_attention_v1{ext}", f"flash_attention_1{ext}"],
            "v2": [f"flash_attention_v2{ext}", f"flash_attention_2{ext}"],
            "v3": [f"flash_attention_v3{ext}", f"flash_attention_3{ext}"],
            "v4": [f"flash_attention_4_real{ext}", f"flash_attention_v4{ext}", f"flash_attention_4{ext}"],
            "auto": [
                f"flash_attention_4_real{ext}",
                f"flash_attention_v4{ext}",
                f"flash_attention_v3{ext}",
                f"flash_attention_v2{ext}",
                f"flash_attention_v1{ext}",
                f"flash_attention_unified{ext}",
            ],
            "pascal": [f"flash_attention_pascal_optimized{ext}", f"flash_attention_pascal{ext}"],
        }

        return names_map.get(version, names_map.get("auto", []))

    def _setup_dll_signatures(self, dll: ctypes.CDLL, version: str) -> None:
        """
        Configura assinaturas das funções da DLL.

        Args:
            dll: DLL carregada
            version: Versão do Flash Attention
        """
        if version in ("v4", "auto"):
            self._setup_v4_signatures(dll)
        elif version == "v3":
            self._setup_v3_signatures(dll)
        elif version == "v2":
            self._setup_v2_signatures(dll)
        elif version == "v1":
            self._setup_v1_signatures(dll)
        elif version == "pascal":
            self._setup_pascal_signatures(dll)

    def _setup_v4_signatures(self, dll: ctypes.CDLL) -> None:
        """Configura assinaturas para V4."""
        try:
            func = dll.flash_attention_v4_real_forward
            func.argtypes = [
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_bool,
                ctypes.c_void_p,
                ctypes.c_void_p,
            ]
            func.restype = ctypes.c_int
        except AttributeError:
            logger.warning("Função flash_attention_v4_real_forward não encontrada")

    def _setup_v3_signatures(self, dll: ctypes.CDLL) -> None:
        """Configura assinaturas para V3."""
        try:
            func = dll.flash_attention_v3_forward
            func.argtypes = [
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_bool,
                ctypes.c_void_p,
            ]
            func.restype = ctypes.c_int
        except AttributeError:
            logger.warning("Função flash_attention_v3_forward não encontrada")

    def _setup_v2_signatures(self, dll: ctypes.CDLL) -> None:
        """Configura assinaturas para V2."""
        try:
            func = dll.flash_attention_v2_forward
            func.argtypes = [
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_bool,
                ctypes.c_void_p,
            ]
            func.restype = ctypes.c_int
        except AttributeError:
            logger.warning("Função flash_attention_v2_forward não encontrada")

    def _setup_v1_signatures(self, dll: ctypes.CDLL) -> None:
        """Configura assinaturas para V1."""
        try:
            func = dll.flash_attention_v1_forward_simple
            func.argtypes = [
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_void_p,
            ]
            func.restype = ctypes.c_int
        except AttributeError:
            logger.warning("Função flash_attention_v1_forward_simple não encontrada")

    def _setup_pascal_signatures(self, dll: ctypes.CDLL) -> None:
        """Configura assinaturas para Pascal."""
        try:
            func = dll.flash_attention_v1_pascal_optimized_forward
            func.argtypes = [
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_float,
            ]
            func.restype = ctypes.c_int
        except AttributeError:
            logger.warning("Função flash_attention_v1_pascal_optimized_forward não encontrada")

    def _detect_device_info(self) -> Dict[str, Any]:
        """
        Detecta informações do dispositivo GPU.

        Returns:
            dict: Informações do dispositivo
        """
        device_info = {
            "device": "cuda" if self._dll is not None else "cpu",
            "version": self._version,
            "has_cuda": self._dll is not None,
            "backend": "CUDA" if self._dll is not None else "Python",
        }

        if self._dll is not None:
            device_info["description"] = f"Flash Attention {self._version} (CUDA)"
            device_info["compute_capability"] = "unknown"
        else:
            device_info["description"] = "Flash Attention (Python fallback)"

        return device_info

    def cleanup(self) -> None:
        """
        Libera recursos e faz limpeza do plugin.

        Este método não deve levantar exceções.

        Exemplo:
            >>> plugin.cleanup()
            >>> plugin = None
        """
        try:
            if self._dll is not None:
                self._dll = None

            self._initialized = False
            self._version = None
            logger.info("FlashAttentionPlugin cleaned up")

        except Exception as e:
            logger.error(f"Erro durante cleanup: {e}")

    def get_device_info(self) -> Dict[str, Any]:
        """
        Retorna informações sobre o dispositivo/hardware.

        Returns:
            dict: Informações do dispositivo com chaves:
                - device: Tipo de dispositivo ("cuda" ou "cpu")
                - version: Versão do Flash Attention
                - has_cuda: Se DLL CUDA está disponível
                - backend: Backend em uso ("CUDA" ou "Python")
                - description: Descrição do dispositivo

        Exemplo:
            >>> info = plugin.get_device_info()
            >>> print(f"Device: {info['device']}")
            Device: cuda
        """
        return self._device_info.copy()

    def forward(
        self,
        Q: List[float],
        K: List[float],
        V: List[float],
        causal: bool = False,
        batch_size: Optional[int] = None,
        num_heads: Optional[int] = None,
        seq_len: Optional[int] = None,
        head_dim: Optional[int] = None,
    ) -> List[float]:
        """
        Executa forward pass do Flash Attention.

        Args:
            Q: Query tensor [batch, heads, seq_len, head_dim] - flattened
            K: Key tensor [batch, heads, seq_len, head_dim] - flattened
            V: Value tensor [batch, heads, seq_len, head_dim] - flattened
            causal: Se True, aplica máscara causal
            batch_size: Tamanho do batch (opcional, auto-detect se None)
            num_heads: Número de heads (opcional, auto-detect se None)
            seq_len: Comprimento da sequência (opcional, auto-detect se None)
            head_dim: Dimensão do head (opcional, auto-detect se None)

        Returns:
            List[float]: Output tensor [batch, heads, seq_len, head_dim] - flattened

        Raises:
            RuntimeError: Se plugin não estiver inicializado
            ValueError: Se dimensões dos tensores forem inválidas

        Exemplo:
            >>> Q, K, V = [0.0] * 65536, [0.0] * 65536, [0.0] * 65536
            >>> output = plugin.forward(Q, K, V, causal=True)
        """
        if not self._initialized:
            raise RuntimeError("Plugin not initialized. Call initialize() first.")

        batch_size = batch_size or self._batch_size
        num_heads = num_heads or self._num_heads
        seq_len = seq_len or self._seq_len
        head_dim = head_dim or self._head_dim

        expected_size = batch_size * num_heads * seq_len * head_dim

        if len(Q) != expected_size:
            raise ValueError(
                f"Q size mismatch: expected {expected_size}, got {len(Q)}. "
                f"Dimensões: batch={batch_size}, heads={num_heads}, seq={seq_len}, dim={head_dim}"
            )
        if len(K) != expected_size:
            raise ValueError(f"K size mismatch: expected {expected_size}, got {len(K)}")
        if len(V) != expected_size:
            raise ValueError(f"V size mismatch: expected {expected_size}, got {len(V)}")

        if self._dll is not None:
            return self._forward_cuda(Q, K, V, causal, batch_size, num_heads, seq_len, head_dim)
        else:
            return self._forward_python(Q, K, V, causal, batch_size, num_heads, seq_len, head_dim)

    def _forward_cuda(
        self,
        Q: List[float],
        K: List[float],
        V: List[float],
        causal: bool,
        batch_size: int,
        num_heads: int,
        seq_len: int,
        head_dim: int,
    ) -> List[float]:
        """
        Forward pass usando DLL CUDA.

        Args:
            Q, K, V: Tensores de entrada
            causal: Flag causal
            batch_size, num_heads, seq_len, head_dim: Dimensões

        Returns:
            Output tensor
        """
        Q_array = (ctypes.c_float * len(Q))(*Q)
        K_array = (ctypes.c_float * len(K))(*K)
        V_array = (ctypes.c_float * len(V))(*V)
        O_array = (ctypes.c_float * len(Q))()

        scale = 1.0 / math.sqrt(head_dim)

        if self._version == "v4":
            result = self._dll.flash_attention_v4_real_forward(
                Q_array, K_array, V_array, O_array,
                batch_size, num_heads, seq_len, head_dim,
                causal, None, None
            )
        elif self._version == "v3":
            result = self._dll.flash_attention_v3_forward(
                Q_array, K_array, V_array, O_array,
                batch_size, num_heads, seq_len, head_dim,
                causal, None
            )
        elif self._version == "v2":
            result = self._dll.flash_attention_v2_forward(
                Q_array, K_array, V_array, O_array,
                batch_size, num_heads, seq_len, head_dim,
                causal, None
            )
        elif self._version == "v1":
            result = self._dll.flash_attention_v1_forward_simple(
                Q_array, K_array, V_array, O_array,
                batch_size, num_heads, seq_len, head_dim,
                None
            )
        elif self._version == "pascal":
            result = self._dll.flash_attention_v1_pascal_optimized_forward(
                Q_array, K_array, V_array, O_array,
                batch_size, num_heads, seq_len, head_dim,
                scale
            )
        else:
            result = -1

        if result != 0:
            logger.warning(f"CUDA forward retornou {result}, usando fallback Python")
            return self._forward_python(Q, K, V, causal, batch_size, num_heads, seq_len, head_dim)

        return list(O_array)

    def _forward_python(
        self,
        Q: List[float],
        K: List[float],
        V: List[float],
        causal: bool,
        batch_size: int,
        num_heads: int,
        seq_len: int,
        head_dim: int,
    ) -> List[float]:
        """
        Forward pass em Python puro (fallback).

        Args:
            Q, K, V: Tensores de entrada
            causal: Flag causal
            batch_size, num_heads, seq_len, head_dim: Dimensões

        Returns:
            Output tensor
        """
        scale = 1.0 / math.sqrt(head_dim)
        total_size = batch_size * num_heads * seq_len * head_dim
        O = [0.0] * total_size

        def idx(b: int, h: int, s: int, d: int) -> int:
            return ((b * num_heads + h) * seq_len + s) * head_dim + d

        for b in range(batch_size):
            for h in range(num_heads):
                base = (b * num_heads + h) * seq_len * head_dim

                scores = [[0.0] * seq_len for _ in range(seq_len)]
                for i in range(seq_len):
                    for j in range(seq_len):
                        s = 0.0
                        for d in range(head_dim):
                            s += Q[base + i * head_dim + d] * K[base + j * head_dim + d]
                        scores[i][j] = s * scale

                if causal:
                    for i in range(seq_len):
                        for j in range(i + 1, seq_len):
                            scores[i][j] = -1e9

                P = [[0.0] * seq_len for _ in range(seq_len)]
                for i in range(seq_len):
                    max_score = max(scores[i])
                    exp_sum = sum(math.exp(scores[i][j] - max_score) for j in range(seq_len))
                    for j in range(seq_len):
                        P[i][j] = math.exp(scores[i][j] - max_score) / (exp_sum + 1e-8)

                for i in range(seq_len):
                    for d in range(head_dim):
                        o_val = 0.0
                        for j in range(seq_len):
                            o_val += P[i][j] * V[base + j * head_dim + d]
                        O[base + i * head_dim + d] = o_val

        return O

    def backward(
        self,
        Q: List[float],
        K: List[float],
        V: List[float],
        O: List[float],
        dO: List[float],
        causal: bool = False,
        batch_size: Optional[int] = None,
        num_heads: Optional[int] = None,
        seq_len: Optional[int] = None,
        head_dim: Optional[int] = None,
    ) -> Tuple[List[float], List[float], List[float]]:
        """
        Executa backward pass do Flash Attention.

        Args:
            Q: Query tensor do forward
            K: Key tensor do forward
            V: Value tensor do forward
            O: Output do forward
            dO: Gradiente de O
            causal: Se True, usa máscara causal
            batch_size, num_heads, seq_len, head_dim: Dimensões

        Returns:
            Tuple[List[float], List[float], List[float]]: dQ, dK, dV

        Raises:
            RuntimeError: Se plugin não estiver inicializado
        """
        if not self._initialized:
            raise RuntimeError("Plugin not initialized. Call initialize() first.")

        batch_size = batch_size or self._batch_size
        num_heads = num_heads or self._num_heads
        seq_len = seq_len or self._seq_len
        head_dim = head_dim or self._head_dim

        return self._backward_python(Q, K, V, O, dO, causal, batch_size, num_heads, seq_len, head_dim)

    def _backward_python(
        self,
        Q: List[float],
        K: List[float],
        V: List[float],
        O: List[float],
        dO: List[float],
        causal: bool,
        batch_size: int,
        num_heads: int,
        seq_len: int,
        head_dim: int,
    ) -> Tuple[List[float], List[float], List[float]]:
        """
        Backward pass em Python puro.

        Args:
            Q, K, V, O: Tensores do forward
            dO: Gradiente de O
            causal: Flag causal
            batch_size, num_heads, seq_len, head_dim: Dimensões

        Returns:
            dQ, dK, dV: Gradientes
        """
        scale = 1.0 / math.sqrt(head_dim)
        total_size = batch_size * num_heads * seq_len * head_dim

        dQ = [0.0] * total_size
        dK = [0.0] * total_size
        dV = [0.0] * total_size

        def idx(b: int, h: int, s: int, d: int) -> int:
            return ((b * num_heads + h) * seq_len + s) * head_dim + d

        for b in range(batch_size):
            for h in range(num_heads):
                base = (b * num_heads + h) * seq_len * head_dim

                scores = [[0.0] * seq_len for _ in range(seq_len)]
                for i in range(seq_len):
                    for j in range(seq_len):
                        s = 0.0
                        for d in range(head_dim):
                            s += Q[base + i * head_dim + d] * K[base + j * head_dim + d]
                        scores[i][j] = s * scale

                if causal:
                    for i in range(seq_len):
                        for j in range(i + 1, seq_len):
                            scores[i][j] = -1e9

                P = [[0.0] * seq_len for _ in range(seq_len)]
                for i in range(seq_len):
                    max_score = max(scores[i])
                    exp_sum = sum(math.exp(scores[i][j] - max_score) for j in range(seq_len))
                    for j in range(seq_len):
                        P[i][j] = math.exp(scores[i][j] - max_score) / (exp_sum + 1e-8)

                dP = [[0.0] * seq_len for _ in range(seq_len)]
                for i in range(seq_len):
                    for j in range(seq_len):
                        for d in range(head_dim):
                            dP[i][j] += dO[base + i * head_dim + d] * V[base + j * head_dim + d]

                d_scores = [[0.0] * seq_len for _ in range(seq_len)]
                for i in range(seq_len):
                    dP_sum = sum(P[i][j] * dP[i][j] for j in range(seq_len))
                    for j in range(seq_len):
                        d_scores[i][j] = P[i][j] * (dP[i][j] - dP_sum)

                if causal:
                    for i in range(seq_len):
                        for j in range(i + 1, seq_len):
                            d_scores[i][j] = 0.0

                for i in range(seq_len):
                    for d in range(head_dim):
                        grad = 0.0
                        for j in range(seq_len):
                            grad += d_scores[i][j] * K[base + j * head_dim + d]
                        dQ[base + i * head_dim + d] = grad * scale

                for j in range(seq_len):
                    for d in range(head_dim):
                        grad = 0.0
                        for i in range(seq_len):
                            grad += d_scores[i][j] * Q[base + i * head_dim + d]
                        dK[base + j * head_dim + d] = grad * scale

                for j in range(seq_len):
                    for d in range(head_dim):
                        grad = 0.0
                        for i in range(seq_len):
                            grad += d_scores[i][j] * Q[base + i * head_dim + d]
                        dV[base + j * head_dim + d] = grad

        return dQ, dK, dV

    def set_dimensions(
        self,
        batch_size: int,
        num_heads: int,
        seq_len: int,
        head_dim: int,
    ) -> None:
        """
        Configura dimensões padrão do plugin.

        Args:
            batch_size: Tamanho do batch
            num_heads: Número de heads
            seq_len: Comprimento da sequência
            head_dim: Dimensão do head

        Raises:
            ValueError: Se alguma dimensão for inválida
        """
        if batch_size <= 0:
            raise ValueError(f"batch_size deve ser positivo, got {batch_size}")
        if num_heads <= 0:
            raise ValueError(f"num_heads deve ser positivo, got {num_heads}")
        if seq_len <= 0:
            raise ValueError(f"seq_len deve ser positivo, got {seq_len}")
        if head_dim <= 0:
            raise ValueError(f"head_dim deve ser positivo, got {head_dim}")

        self._batch_size = batch_size
        self._num_heads = num_heads
        self._seq_len = seq_len
        self._head_dim = head_dim
        self._scale = 1.0 / math.sqrt(head_dim)

    @property
    def is_initialized(self) -> bool:
        """Verifica se plugin está inicializado."""
        return self._initialized

    @property
    def version(self) -> Optional[str]:
        """Obtém versão do Flash Attention."""
        return self._version

    @property
    def has_cuda(self) -> bool:
        """Verifica se DLL CUDA está disponível."""
        return self._dll is not None


__all__ = ["FlashAttentionPlugin"]
