"""
SpeculativeDecoder - Python Wrapper com ctypes.

Wrapper para DLL C++ SpeculativeDecoder com interface Pythonica.

Features:
- Carregamento automático da DLL
- Interface orientada a objetos
- Tratamento de erros robusto
- Type hints completos

Usage:
    from inference_pio.plugins.speculative_decode.speculative_decoder_wrapper import SpeculativeDecoder
    
    # Criar decoder
    decoder = SpeculativeDecoder(k=5, vocab_size=151936)
    
    # Especular tokens
    draft_tokens = decoder.speculate(logits, num_positions)
    
    # Verificar tokens
    accepted = decoder.verify(draft_tokens, target_logits)
    
    # Cleanup
    del decoder
"""

import ctypes
import logging
import os
from pathlib import Path
from typing import List, Optional, Tuple

logger = logging.getLogger(__name__)


class SpeculativeDecoderError(Exception):
    """Exceção para erros do SpeculativeDecoder."""
    pass


class SpeculativeDecoder:
    """
    Speculative Decoder com backend C++.
    
    Implementa speculative decoding com draft-verify para aceleração
    de geração de texto.
    
    Attributes:
        k: Número de tokens especulativos
        vocab_size: Tamanho do vocabulário
        lib: Handle da DLL carregada
        handle: Handle do decoder C++
    
    Example:
        >>> decoder = SpeculativeDecoder(k=5, vocab_size=151936)
        >>> draft_tokens = decoder.speculate(logits, 5)
        >>> accepted = decoder.verify(draft_tokens, target_logits)
        >>> print(f"Accepted {accepted}/{len(draft_tokens)} tokens")
    """
    
    def __init__(self, k: int = 5, vocab_size: int = 151936):
        """
        Inicializar SpeculativeDecoder.
        
        Args:
            k: Número de tokens especulativos (default: 5)
            vocab_size: Tamanho do vocabulário (default: 151936 para Qwen3-VL)
        
        Raises:
            SpeculativeDecoderError: Se falhar ao carregar DLL ou criar decoder
        """
        self.k = k
        self.vocab_size = vocab_size
        self.lib: Optional[ctypes.CDLL] = None
        self.handle: Optional[ctypes.c_void_p] = None
        
        # Carregar DLL
        self._load_library()
        
        # Criar decoder
        self._create_decoder()
        
        logger.info(f"SpeculativeDecoder initialized with k={k}, vocab_size={vocab_size}")
    
    def _load_library(self) -> None:
        """
        Carregar DLL do SpeculativeDecoder.
        
        Raises:
            SpeculativeDecoderError: Se DLL não for encontrada ou falhar ao carregar
        """
        # Determinar nome da DLL
        if os.name == "nt":
            lib_name = "speculative_decoder.dll"
        else:
            lib_name = "libspeculative_decoder.so"
        
        # Tentar múltiplos paths
        lib_paths = [
            Path(__file__).parent / lib_name,
            Path(__file__).parent.parent / "common" / lib_name,
            Path(__file__).parent.parent.parent / "common" / lib_name,
            lib_name,  # System path
        ]
        
        for lib_path in lib_paths:
            lib_path_str = str(lib_path) if isinstance(lib_path, Path) else lib_path
            
            if os.path.exists(lib_path_str):
                try:
                    self.lib = ctypes.CDLL(lib_path_str)
                    self._setup_signatures()
                    logger.debug(f"Loaded SpeculativeDecoder DLL from {lib_path_str}")
                    return
                except OSError as e:
                    logger.warning(f"Failed to load {lib_path_str}: {e}")
                    continue
        
        # Se chegou aqui, nenhuma DLL foi encontrada
        raise SpeculativeDecoderError(
            f"\n{'=' * 70}\n"
            f"=== SPECULATIVE DECODER ERROR - DLL NÃO ENCONTRADA          ===\n"
            f"{'=' * 70}\n"
            f"\n"
            f"Required DLL not found: {lib_name}\n"
            f"\n"
            f"Expected paths:\n"
            f"  {chr(10).join('  ' + str(p) for p in lib_paths)}\n"
            f"\n"
            f"How to resolve:\n"
            f"  1. Build DLL: python build.py\n"
            f"  2. Ensure DLL is in plugin directory\n"
            f"  3. Check build logs for errors\n"
            f"\n"
            f"{'=' * 70}\n"
        )
    
    def _setup_signatures(self) -> None:
        """Configurar assinaturas das funções C++."""
        if self.lib is None:
            raise SpeculativeDecoderError("DLL not loaded")
        
        # speculative_decoder_create
        self.lib.speculative_decoder_create.argtypes = [
            ctypes.c_int,  # k
            ctypes.c_int,  # vocab_size
        ]
        self.lib.speculative_decoder_create.restype = ctypes.c_void_p
        
        # speculative_decoder_destroy
        self.lib.speculative_decoder_destroy.argtypes = [
            ctypes.c_void_p,  # handle
        ]
        self.lib.speculative_decoder_destroy.restype = None
        
        # speculative_decoder_speculate
        self.lib.speculative_decoder_speculate.argtypes = [
            ctypes.c_void_p,  # handle
            ctypes.POINTER(ctypes.c_float),  # input_logits
            ctypes.c_int,  # input_len
            ctypes.POINTER(ctypes.c_int),  # draft_tokens
            ctypes.POINTER(ctypes.c_int),  # draft_count
        ]
        self.lib.speculative_decoder_speculate.restype = ctypes.c_bool
        
        # speculative_decoder_speculate_sampled
        self.lib.speculative_decoder_speculate_sampled.argtypes = [
            ctypes.c_void_p,  # handle
            ctypes.POINTER(ctypes.c_float),  # input_logits
            ctypes.c_int,  # input_len
            ctypes.c_float,  # temperature
            ctypes.POINTER(ctypes.c_int),  # draft_tokens
            ctypes.POINTER(ctypes.c_int),  # draft_count
        ]
        self.lib.speculative_decoder_speculate_sampled.restype = ctypes.c_bool
        
        # speculative_decoder_verify
        self.lib.speculative_decoder_verify.argtypes = [
            ctypes.c_void_p,  # handle
            ctypes.POINTER(ctypes.c_int),  # draft_tokens
            ctypes.c_int,  # draft_count
            ctypes.POINTER(ctypes.c_float),  # target_logits
            ctypes.POINTER(ctypes.c_int),  # accepted_count
        ]
        self.lib.speculative_decoder_verify.restype = ctypes.c_int
        
        # speculative_decoder_verify_explicit
        self.lib.speculative_decoder_verify_explicit.argtypes = [
            ctypes.c_void_p,  # handle
            ctypes.POINTER(ctypes.c_int),  # draft_tokens
            ctypes.c_int,  # draft_count
            ctypes.POINTER(ctypes.c_float),  # target_probs
            ctypes.POINTER(ctypes.c_float),  # draft_probs
            ctypes.POINTER(ctypes.c_int),  # accepted_count
        ]
        self.lib.speculative_decoder_verify_explicit.restype = ctypes.c_int
        
        # speculative_decoder_estimate_speedup
        self.lib.speculative_decoder_estimate_speedup.argtypes = [
            ctypes.c_void_p,  # handle
            ctypes.POINTER(ctypes.c_int),  # accepted_counts
            ctypes.c_int,  # num_sequences
            ctypes.c_float,  # draft_cost
        ]
        self.lib.speculative_decoder_estimate_speedup.restype = ctypes.c_float
        
        # speculative_decoder_get_k
        self.lib.speculative_decoder_get_k.argtypes = [
            ctypes.c_void_p,  # handle
        ]
        self.lib.speculative_decoder_get_k.restype = ctypes.c_int
        
        # speculative_decoder_get_vocab_size
        self.lib.speculative_decoder_get_vocab_size.argtypes = [
            ctypes.c_void_p,  # handle
        ]
        self.lib.speculative_decoder_get_vocab_size.restype = ctypes.c_int
        
        # speculative_decoder_get_version
        self.lib.speculative_decoder_get_version.argtypes = []
        self.lib.speculative_decoder_get_version.restype = ctypes.c_char_p
    
    def _create_decoder(self) -> None:
        """
        Criar decoder C++.
        
        Raises:
            SpeculativeDecoderError: Se falhar ao criar decoder
        """
        if self.lib is None:
            raise SpeculativeDecoderError("DLL not loaded")
        
        self.handle = self.lib.speculative_decoder_create(self.k, self.vocab_size)
        
        if self.handle is None or self.handle == 0:
            raise SpeculativeDecoderError("Failed to create SpeculativeDecoder handle")
    
    def speculate(
        self,
        input_logits: List[float],
        input_len: Optional[int] = None
    ) -> List[int]:
        """
        Especular k tokens baseado em input logits.
        
        Args:
            input_logits: Input logits flattened [input_len, vocab_size]
            input_len: Número de posições (default: self.k)
        
        Returns:
            Draft tokens [input_len]
        
        Raises:
            SpeculativeDecoderError: Se falhar na especulação
        """
        if self.handle is None:
            raise SpeculativeDecoderError("Decoder not initialized")
        
        if input_len is None:
            input_len = self.k
        
        # Validate input
        expected_size = input_len * self.vocab_size
        if len(input_logits) != expected_size:
            raise SpeculativeDecoderError(
                f"Invalid logits size: expected {expected_size}, got {len(input_logits)}"
            )
        
        # Allocate output arrays
        draft_tokens = (ctypes.c_int * input_len)()
        draft_count = ctypes.c_int()
        
        # Convert input to ctypes array
        logits_array = (ctypes.c_float * len(input_logits))(*input_logits)
        
        # Call C++ function
        success = self.lib.speculative_decoder_speculate(
            self.handle,
            logits_array,
            input_len,
            draft_tokens,
            ctypes.byref(draft_count)
        )
        
        if not success:
            raise SpeculativeDecoderError("speculative_decoder_speculate failed")
        
        return list(draft_tokens[:draft_count.value])
    
    def speculate_sampled(
        self,
        input_logits: List[float],
        input_len: Optional[int] = None,
        temperature: float = 1.0
    ) -> List[int]:
        """
        Especular k tokens com sampling.
        
        Args:
            input_logits: Input logits flattened [input_len, vocab_size]
            input_len: Número de posições (default: self.k)
            temperature: Temperature para sampling
        
        Returns:
            Draft tokens [input_len]
        
        Raises:
            SpeculativeDecoderError: Se falhar na especulação
        """
        if self.handle is None:
            raise SpeculativeDecoderError("Decoder not initialized")
        
        if input_len is None:
            input_len = self.k
        
        # Validate input
        expected_size = input_len * self.vocab_size
        if len(input_logits) != expected_size:
            raise SpeculativeDecoderError(
                f"Invalid logits size: expected {expected_size}, got {len(input_logits)}"
            )
        
        # Allocate output arrays
        draft_tokens = (ctypes.c_int * input_len)()
        draft_count = ctypes.c_int()
        
        # Convert input to ctypes array
        logits_array = (ctypes.c_float * len(input_logits))(*input_logits)
        
        # Call C++ function
        success = self.lib.speculative_decoder_speculate_sampled(
            self.handle,
            logits_array,
            input_len,
            temperature,
            draft_tokens,
            ctypes.byref(draft_count)
        )
        
        if not success:
            raise SpeculativeDecoderError("speculative_decoder_speculate_sampled failed")
        
        return list(draft_tokens[:draft_count.value])
    
    def verify(
        self,
        draft_tokens: List[int],
        target_logits: List[float]
    ) -> int:
        """
        Verificar tokens especulados contra target model.
        
        Args:
            draft_tokens: Draft tokens [draft_count]
            target_logits: Target logits flattened [draft_count, vocab_size]
        
        Returns:
            Número de tokens aceitos
        
        Raises:
            SpeculativeDecoderError: Se falhar na verificação
        """
        if self.handle is None:
            raise SpeculativeDecoderError("Decoder not initialized")
        
        draft_count = len(draft_tokens)
        
        # Validate target_logits size
        expected_size = draft_count * self.vocab_size
        if len(target_logits) != expected_size:
            raise SpeculativeDecoderError(
                f"Invalid target_logits size: expected {expected_size}, got {len(target_logits)}"
            )
        
        # Allocate output array
        accepted_count = ctypes.c_int()
        
        # Convert inputs to ctypes arrays
        tokens_array = (ctypes.c_int * draft_count)(*draft_tokens)
        logits_array = (ctypes.c_float * len(target_logits))(*target_logits)
        
        # Call C++ function
        result = self.lib.speculative_decoder_verify(
            self.handle,
            tokens_array,
            draft_count,
            logits_array,
            ctypes.byref(accepted_count)
        )
        
        if result < 0:
            raise SpeculativeDecoderError("speculative_decoder_verify failed")
        
        return accepted_count.value
    
    def verify_explicit(
        self,
        draft_tokens: List[int],
        target_probs: List[float],
        draft_probs: List[float]
    ) -> int:
        """
        Verificar tokens com probabilidades explícitas.
        
        Args:
            draft_tokens: Draft tokens [draft_count]
            target_probs: Target probabilities [draft_count, vocab_size]
            draft_probs: Draft probabilities [draft_count, vocab_size]
        
        Returns:
            Número de tokens aceitos
        
        Raises:
            SpeculativeDecoderError: Se falhar na verificação
        """
        if self.handle is None:
            raise SpeculativeDecoderError("Decoder not initialized")
        
        draft_count = len(draft_tokens)
        
        # Validate sizes
        expected_size = draft_count * self.vocab_size
        if len(target_probs) != expected_size or len(draft_probs) != expected_size:
            raise SpeculativeDecoderError(
                f"Invalid probs size: expected {expected_size}"
            )
        
        # Allocate output array
        accepted_count = ctypes.c_int()
        
        # Convert inputs to ctypes arrays
        tokens_array = (ctypes.c_int * draft_count)(*draft_tokens)
        target_array = (ctypes.c_float * len(target_probs))(*target_probs)
        draft_array = (ctypes.c_float * len(draft_probs))(*draft_probs)
        
        # Call C++ function
        result = self.lib.speculative_decoder_verify_explicit(
            self.handle,
            tokens_array,
            draft_count,
            target_array,
            draft_array,
            ctypes.byref(accepted_count)
        )
        
        if result < 0:
            raise SpeculativeDecoderError("speculative_decoder_verify_explicit failed")
        
        return accepted_count.value
    
    def estimate_speedup(
        self,
        accepted_counts: List[int],
        draft_cost: float = 0.2
    ) -> float:
        """
        Estimar speedup do speculative decoding.
        
        Args:
            accepted_counts: Número de tokens aceitos por sequência
            draft_cost: Custo do draft generation (relative to target)
        
        Returns:
            Speedup estimado
        """
        if self.handle is None:
            raise SpeculativeDecoderError("Decoder not initialized")
        
        if not accepted_counts:
            return 1.0
        
        # Convert to ctypes array
        counts_array = (ctypes.c_int * len(accepted_counts))(*accepted_counts)
        
        # Call C++ function
        speedup = self.lib.speculative_decoder_estimate_speedup(
            self.handle,
            counts_array,
            len(accepted_counts),
            draft_cost
        )
        
        return speedup
    
    def get_k(self) -> int:
        """Obter k (número de tokens especulativos)."""
        if self.handle is None:
            return self.k
        
        return self.lib.speculative_decoder_get_k(self.handle)
    
    def get_vocab_size(self) -> int:
        """Obter vocab_size."""
        if self.handle is None:
            return self.vocab_size
        
        return self.lib.speculative_decoder_get_vocab_size(self.handle)
    
    @staticmethod
    def get_version() -> str:
        """Obter versão da DLL."""
        # Tentar carregar DLL temporariamente
        if os.name == "nt":
            lib_name = "speculative_decoder.dll"
        else:
            lib_name = "libspeculative_decoder.so"
        
        lib_path = Path(__file__).parent / lib_name
        
        if not lib_path.exists():
            return "Unknown"
        
        try:
            lib = ctypes.CDLL(str(lib_path))
            lib.speculative_decoder_get_version.argtypes = []
            lib.speculative_decoder_get_version.restype = ctypes.c_char_p
            version = lib.speculative_decoder_get_version()
            return version.decode("utf-8") if version else "Unknown"
        except Exception:
            return "Unknown"
    
    def __del__(self):
        """Destructor - liberar decoder C++."""
        if self.handle is not None and self.lib is not None:
            try:
                self.lib.speculative_decoder_destroy(self.handle)
            except Exception:
                pass  # Ignore errors during destruction


__all__ = [
    "SpeculativeDecoder",
    "SpeculativeDecoderError",
]
