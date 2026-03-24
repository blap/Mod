"""
FlashAttention V3 Plugin - Plugin Autocontido para Inference-PIO

Este plugin implementa FlashAttention v3 com interface IPlugin completa.
Totalmente autocontido, sem dependências de plugins/common/.

Features:
- Interface IPlugin completa (__init__, load, execute, unload)
- Kernels CUDA v3 otimizados (warp specialization, melhor shared memory)
- Suporte a todas arquiteturas (sm_61, sm_70, sm_75, sm_80, sm_86, sm_89)
- Fallback Python puro quando DLL não disponível
- Forward e backward pass
- Causal masking
- MQA/GQA support

Autor: Inference PIO Team
Data: 2026-03-22
"""

import ctypes
import logging
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


class IPlugin:
    """
    Interface base para plugins do Inference-PIO.
    
    Todos os plugins devem implementar esta interface.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Inicializa o plugin com configuração."""
        pass
    
    def load(self) -> bool:
        """
        Carrega o plugin (DLLs, recursos).
        
        Returns:
            bool: True se carregamento foi bem-sucedido
        """
        raise NotImplementedError
    
    def execute(self, input_data: Any) -> Any:
        """
        Executa o plugin com dados de entrada.
        
        Args:
            input_data: Dados de entrada
            
        Returns:
            Dados de saída
        """
        raise NotImplementedError
    
    def unload(self) -> None:
        """Libera recursos do plugin."""
        raise NotImplementedError


class FlashAttentionV3Plugin(IPlugin):
    """
    Plugin FlashAttention v3 com interface IPlugin completa.
    
    Implementação com warp specialization para melhor performance
    em GPUs modernas (sm_80+).
    
    Atributos:
        config (Dict): Configuração do plugin
        _dll (ctypes.CDLL): DLL carregada
        _loaded (bool): Estado de carregamento
        _device_info (Dict): Informações do dispositivo
        
    Exemplo:
        >>> config = {"causal": True, "head_dim": 64}
        >>> plugin = FlashAttentionV3Plugin(config)
        >>> if plugin.load():
        ...     output = plugin.execute((Q, K, V))
        ...     plugin.unload()
    """
    
    SUPPORTED_ARCHITECTURES = [
        "sm_61", "sm_70", "sm_75", "sm_80", "sm_86", "sm_89",
        "sm_90",  # Hopper
    ]
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Inicializa o plugin FlashAttention v3.
        
        Args:
            config: Configuração opcional com chaves:
                - causal: bool (default: False)
                - head_dim: int (default: 64)
                - num_heads: int (default: 8)
                - seq_len: int (default: 128)
                - batch_size: int (default: 1)
                - num_heads_kv: int (default: None, usa num_heads para MHA)
        """
        self.config = config or {}
        self._dll: Optional[ctypes.CDLL] = None
        self._loaded = False
        self._device_info: Dict[str, Any] = {}
        
        self._causal = self.config.get("causal", False)
        self._head_dim = self.config.get("head_dim", 64)
        self._num_heads = self.config.get("num_heads", 8)
        self._num_heads_kv = self.config.get("num_heads_kv", self._num_heads)
        self._seq_len = self.config.get("seq_len", 128)
        self._batch_size = self.config.get("batch_size", 1)
        self._scale = 1.0 / math.sqrt(self._head_dim)
    
    def load(self) -> bool:
        """
        Carrega DLL do FlashAttention v3.
        
        Procura DLL em múltiplos diretórios:
        1. Diretório atual do plugin
        2. Subdiretório build/
        3. Diretório build/ da raiz do projeto
        
        Returns:
            bool: True se DLL foi carregada com sucesso
        """
        if self._loaded:
            logger.debug("FlashAttentionV3Plugin já está carregado")
            return True
        
        dll_names = [
            "flash_attention_v3.dll",
            "flash_attention_3.dll",
            "flash_attention_v3_mqa.dll",
        ]
        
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
                        self._dll = ctypes.CDLL(str(dll_path))
                        self._setup_dll_signatures()
                        self._loaded = True
                        self._device_info = {
                            "device": "cuda",
                            "version": "v3",
                            "backend": "CUDA",
                            "description": f"Flash Attention v3 (CUDA)",
                            "has_cuda": True,
                            "warp_specialization": True,
                        }
                        logger.info(f"FlashAttentionV3Plugin carregado: {dll_path}")
                        return True
                    except OSError as e:
                        logger.warning(f"Falha ao carregar DLL {dll_path}: {e}")
        
        logger.warning("DLL FlashAttention v3 não encontrada, usando fallback Python")
        self._loaded = True
        self._device_info = {
            "device": "cpu",
            "version": "v3",
            "backend": "Python",
            "description": "Flash Attention v3 (Python fallback)",
            "has_cuda": False,
        }
        return True
    
    def _setup_dll_signatures(self) -> None:
        """Configura assinaturas das funções da DLL."""
        if self._dll is None:
            return
        
        try:
            func = self._dll.flash_attention_v3_forward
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
            logger.debug("Assinatura flash_attention_v3_forward configurada")
        except AttributeError:
            logger.warning("Função flash_attention_v3_forward não encontrada na DLL")
        
        try:
            func = self._dll.flash_attention_v3_mqa_forward
            func.argtypes = [
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_bool,
                ctypes.c_void_p,
            ]
            func.restype = ctypes.c_int
            logger.debug("Assinatura flash_attention_v3_mqa_forward configurada")
        except AttributeError:
            logger.debug("Função flash_attention_v3_mqa_forward não disponível")
        
        try:
            func = self._dll.flash_attention_v3_backward
            func.argtypes = [
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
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
            logger.debug("Assinatura flash_attention_v3_backward configurada")
        except AttributeError:
            logger.debug("Função flash_attention_v3_backward não disponível")
    
    def execute(self, input_data: Any) -> Any:
        """
        Executa forward pass do FlashAttention v3.
        
        Args:
            input_data: Tuple ou Dict com:
                - Q: Query tensor [batch, heads, seq_len, head_dim] flattened
                - K: Key tensor [batch, heads_kv, seq_len, head_dim] flattened
                - V: Value tensor [batch, heads_kv, seq_len, head_dim] flattened
                - causal: bool (opcional, override do config)
        
        Returns:
            Any: Output tensor [batch, heads, seq_len, head_dim] flattened
        
        Raises:
            RuntimeError: Se plugin não estiver carregado
            ValueError: Se dimensões dos tensores forem inválidas
        
        Exemplo:
            >>> Q = [0.0] * 65536
            >>> K = [0.0] * 65536
            >>> V = [0.0] * 65536
            >>> output = plugin.execute((Q, K, V))
        """
        if not self._loaded:
            raise RuntimeError("Plugin não carregado. Chame load() primeiro.")
        
        Q, K, V = self._parse_input(input_data)
        causal = self.config.get("causal", self._causal)
        
        expected_size_q = self._batch_size * self._num_heads * self._seq_len * self._head_dim
        expected_size_kv = self._batch_size * self._num_heads_kv * self._seq_len * self._head_dim
        
        if len(Q) != expected_size_q:
            raise ValueError(
                f"Q size mismatch: esperado {expected_size_q}, got {len(Q)}. "
                f"Dimensões: batch={self._batch_size}, heads={self._num_heads}, "
                f"seq={self._seq_len}, dim={self._head_dim}"
            )
        if len(K) != expected_size_kv:
            raise ValueError(
                f"K size mismatch: esperado {expected_size_kv}, got {len(K)}. "
                f"heads_kv={self._num_heads_kv}"
            )
        if len(V) != expected_size_kv:
            raise ValueError(
                f"V size mismatch: esperado {expected_size_kv}, got {len(V)}. "
                f"heads_kv={self._num_heads_kv}"
            )
        
        if self._dll is not None:
            if self._num_heads != self._num_heads_kv:
                return self._execute_mqa_cuda(Q, K, V, causal)
            else:
                return self._execute_cuda(Q, K, V, causal)
        else:
            return self._execute_python(Q, K, V, causal)
    
    def _parse_input(self, input_data: Any) -> Tuple[List[float], List[float], List[float]]:
        """
        Parse de dados de entrada.
        
        Args:
            input_data: Tuple ou Dict com Q, K, V
        
        Returns:
            Tuple com Q, K, V como listas
        """
        if isinstance(input_data, tuple) and len(input_data) == 3:
            return list(input_data[0]), list(input_data[1]), list(input_data[2])
        elif isinstance(input_data, dict):
            return (
                list(input_data.get("Q", [])),
                list(input_data.get("K", [])),
                list(input_data.get("V", [])),
            )
        else:
            raise ValueError(f"Input format não suportado: {type(input_data)}")
    
    def _execute_cuda(
        self,
        Q: List[float],
        K: List[float],
        V: List[float],
        causal: bool,
    ) -> List[float]:
        """
        Executa forward pass MHA usando DLL CUDA.
        
        Args:
            Q, K, V: Tensores de entrada
            causal: Flag causal
        
        Returns:
            Output tensor
        """
        Q_array = (ctypes.c_float * len(Q))(*Q)
        K_array = (ctypes.c_float * len(K))(*K)
        V_array = (ctypes.c_float * len(V))(*V)
        O_array = (ctypes.c_float * len(Q))()
        
        result = self._dll.flash_attention_v3_forward(
            Q_array, K_array, V_array, O_array,
            self._batch_size, self._num_heads, self._seq_len, self._head_dim,
            causal, None
        )
        
        if result != 0:
            logger.warning(f"CUDA forward retornou {result}, usando fallback Python")
            return self._execute_python(Q, K, V, causal)
        
        return list(O_array)
    
    def _execute_mqa_cuda(
        self,
        Q: List[float],
        K: List[float],
        V: List[float],
        causal: bool,
    ) -> List[float]:
        """
        Executa forward pass MQA/GQA usando DLL CUDA.
        
        Args:
            Q, K, V: Tensores de entrada
            causal: Flag causal
        
        Returns:
            Output tensor
        """
        Q_array = (ctypes.c_float * len(Q))(*Q)
        K_array = (ctypes.c_float * len(K))(*K)
        V_array = (ctypes.c_float * len(V))(*V)
        O_array = (ctypes.c_float * len(Q))()
        
        result = self._dll.flash_attention_v3_mqa_forward(
            Q_array, K_array, V_array, O_array,
            self._batch_size, self._num_heads, self._num_heads_kv,
            self._seq_len, self._head_dim,
            causal, None
        )
        
        if result != 0:
            logger.warning(f"CUDA MQA forward retornou {result}, usando fallback Python")
            return self._execute_python(Q, K, V, causal)
        
        return list(O_array)
    
    def _execute_python(
        self,
        Q: List[float],
        K: List[float],
        V: List[float],
        causal: bool,
    ) -> List[float]:
        """
        Executa forward pass em Python puro (fallback).
        
        Suporta MHA, MQA e GQA.
        
        Args:
            Q, K, V: Tensores de entrada
            causal: Flag causal
        
        Returns:
            Output tensor
        """
        scale = self._scale
        total_size = self._batch_size * self._num_heads * self._seq_len * self._head_dim
        O = [0.0] * total_size
        
        is_mqa_gqa = self._num_heads != self._num_heads_kv
        heads_ratio = self._num_heads // self._num_heads_kv if is_mqa_gqa else 1
        
        for b in range(self._batch_size):
            for h in range(self._num_heads):
                base_out = (b * self._num_heads + h) * self._seq_len * self._head_dim
                
                if is_mqa_gqa:
                    h_kv = h // heads_ratio
                    base_kv = (b * self._num_heads_kv + h_kv) * self._seq_len * self._head_dim
                else:
                    base_kv = (b * self._num_heads + h) * self._seq_len * self._head_dim
                
                scores = [[0.0] * self._seq_len for _ in range(self._seq_len)]
                for i in range(self._seq_len):
                    for j in range(self._seq_len):
                        s = 0.0
                        for d in range(self._head_dim):
                            s += Q[base_out + i * self._head_dim + d] * K[base_kv + j * self._head_dim + d]
                        scores[i][j] = s * scale
                
                if causal:
                    for i in range(self._seq_len):
                        for j in range(i + 1, self._seq_len):
                            scores[i][j] = -1e9
                
                P = [[0.0] * self._seq_len for _ in range(self._seq_len)]
                for i in range(self._seq_len):
                    max_score = max(scores[i])
                    exp_sum = sum(math.exp(scores[i][j] - max_score) for j in range(self._seq_len))
                    for j in range(self._seq_len):
                        P[i][j] = math.exp(scores[i][j] - max_score) / (exp_sum + 1e-8)
                
                for i in range(self._seq_len):
                    for d in range(self._head_dim):
                        o_val = 0.0
                        for j in range(self._seq_len):
                            o_val += P[i][j] * V[base_kv + j * self._head_dim + d]
                        O[base_out + i * self._head_dim + d] = o_val
        
        return O
    
    def unload(self) -> None:
        """
        Libera recursos do plugin.
        
        Este método não deve levantar exceções.
        """
        try:
            if self._dll is not None:
                self._dll = None
            
            self._loaded = False
            self._device_info = {}
            logger.info("FlashAttentionV3Plugin unloaded")
        except Exception as e:
            logger.error(f"Erro durante unload: {e}")
    
    def get_device_info(self) -> Dict[str, Any]:
        """
        Retorna informações do dispositivo.
        
        Returns:
            Dict com chaves: device, version, backend, description, has_cuda
        """
        return self._device_info.copy()
    
    def backward(
        self,
        Q: List[float],
        K: List[float],
        V: List[float],
        O: List[float],
        dO: List[float],
    ) -> Tuple[List[float], List[float], List[float]]:
        """
        Executa backward pass.
        
        Args:
            Q: Query tensor do forward
            K: Key tensor do forward
            V: Value tensor do forward
            O: Output do forward
            dO: Gradiente de O
        
        Returns:
            Tuple[dQ, dK, dV]: Gradientes
        """
        if not self._loaded:
            raise RuntimeError("Plugin não carregado. Chame load() primeiro.")
        
        causal = self.config.get("causal", self._causal)
        
        if self._dll is not None:
            return self._backward_cuda(Q, K, V, O, dO, causal)
        else:
            return self._backward_python(Q, K, V, O, dO, causal)
    
    def _backward_cuda(
        self,
        Q: List[float],
        K: List[float],
        V: List[float],
        O: List[float],
        dO: List[float],
        causal: bool,
    ) -> Tuple[List[float], List[float], List[float]]:
        """Backward pass usando CUDA."""
        try:
            Q_array = (ctypes.c_float * len(Q))(*Q)
            K_array = (ctypes.c_float * len(K))(*K)
            V_array = (ctypes.c_float * len(V))(*V)
            O_array = (ctypes.c_float * len(O))(*O)
            dO_array = (ctypes.c_float * len(dO))(*dO)

            tensor_size = len(Q)
            dQ_array = (ctypes.c_float * tensor_size)()
            dK_array = (ctypes.c_float * tensor_size)()
            dV_array = (ctypes.c_float * tensor_size)()

            result = self._dll.flash_attention_v3_backward(
                Q_array, K_array, V_array, O_array, dO_array,
                dQ_array, dK_array, dV_array,
                self._batch_size, self._num_heads, self._seq_len, self._head_dim,
                causal, None
            )

            if result != 0:
                logger.warning(f"CUDA backward retornou {result}, usando fallback Python")
                return self._backward_python(Q, K, V, O, dO, causal)

            return (list(dQ_array), list(dK_array), list(dV_array))
        except AttributeError:
            logger.warning("Função flash_attention_v3_backward não disponível, usando fallback Python")
            return self._backward_python(Q, K, V, O, dO, causal)
        except Exception as e:
            logger.warning(f"Erro no CUDA backward: {e}, usando fallback Python")
            return self._backward_python(Q, K, V, O, dO, causal)
    
    def _backward_python(
        self,
        Q: List[float],
        K: List[float],
        V: List[float],
        O: List[float],
        dO: List[float],
        causal: bool,
    ) -> Tuple[List[float], List[float], List[float]]:
        """Backward pass em Python puro."""
        scale = self._scale
        total_size = self._batch_size * self._num_heads * self._seq_len * self._head_dim
        
        dQ = [0.0] * total_size
        dK = [0.0] * total_size
        dV = [0.0] * total_size
        
        is_mqa_gqa = self._num_heads != self._num_heads_kv
        heads_ratio = self._num_heads // self._num_heads_kv if is_mqa_gqa else 1
        
        for b in range(self._batch_size):
            for h in range(self._num_heads):
                base_out = (b * self._num_heads + h) * self._seq_len * self._head_dim
                
                if is_mqa_gqa:
                    h_kv = h // heads_ratio
                    base_kv = (b * self._num_heads_kv + h_kv) * self._seq_len * self._head_dim
                else:
                    base_kv = (b * self._num_heads + h) * self._seq_len * self._head_dim
                
                scores = [[0.0] * self._seq_len for _ in range(self._seq_len)]
                for i in range(self._seq_len):
                    for j in range(self._seq_len):
                        s = 0.0
                        for d in range(self._head_dim):
                            s += Q[base_out + i * self._head_dim + d] * K[base_kv + j * self._head_dim + d]
                        scores[i][j] = s * scale
                
                if causal:
                    for i in range(self._seq_len):
                        for j in range(i + 1, self._seq_len):
                            scores[i][j] = -1e9
                
                P = [[0.0] * self._seq_len for _ in range(self._seq_len)]
                for i in range(self._seq_len):
                    max_score = max(scores[i])
                    exp_sum = sum(math.exp(scores[i][j] - max_score) for j in range(self._seq_len))
                    for j in range(self._seq_len):
                        P[i][j] = math.exp(scores[i][j] - max_score) / (exp_sum + 1e-8)
                
                dP = [[0.0] * self._seq_len for _ in range(self._seq_len)]
                for i in range(self._seq_len):
                    for j in range(self._seq_len):
                        for d in range(self._head_dim):
                            dP[i][j] += dO[base_out + i * self._head_dim + d] * V[base_kv + j * self._head_dim + d]
                
                d_scores = [[0.0] * self._seq_len for _ in range(self._seq_len)]
                for i in range(self._seq_len):
                    dP_sum = sum(P[i][j] * dP[i][j] for j in range(self._seq_len))
                    for j in range(self._seq_len):
                        d_scores[i][j] = P[i][j] * (dP[i][j] - dP_sum)
                
                if causal:
                    for i in range(self._seq_len):
                        for j in range(i + 1, self._seq_len):
                            d_scores[i][j] = 0.0
                
                for i in range(self._seq_len):
                    for d in range(self._head_dim):
                        grad = 0.0
                        for j in range(self._seq_len):
                            grad += d_scores[i][j] * K[base_kv + j * self._head_dim + d]
                        dQ[base_out + i * self._head_dim + d] = grad * scale
                
                for j in range(self._seq_len):
                    for d in range(self._head_dim):
                        grad = 0.0
                        for i in range(self._seq_len):
                            grad += d_scores[i][j] * Q[base_out + i * self._head_dim + d]
                        dK[base_kv + j * self._head_dim + d] = grad * scale
                
                for j in range(self._seq_len):
                    for d in range(self._head_dim):
                        grad = 0.0
                        for i in range(self._seq_len):
                            grad += d_scores[i][j] * Q[base_out + i * self._head_dim + d]
                        dV[base_kv + j * self._head_dim + d] = grad
        
        return (dQ, dK, dV)
    
    @property
    def is_loaded(self) -> bool:
        """Verifica se plugin está carregado."""
        return self._loaded
    
    @property
    def has_cuda(self) -> bool:
        """Verifica se DLL CUDA está disponível."""
        return self._dll is not None


__all__ = ["IPlugin", "FlashAttentionV3Plugin"]
