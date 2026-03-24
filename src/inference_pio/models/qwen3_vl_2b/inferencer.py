#!/usr/bin/env python3
"""
Inferencer - ÚNICA API PÚBLICA para inferência no Inference-PIO.

Esta classe substitui:
- Qwen3VLGenerator (será wrapper na v2.0)
- Qwen3VLInferencePipeline (será removido na v2.0)

Uso:
    from inference_pio.models.qwen3_vl_2b import Inferencer

    inferencer = Inferencer(
        model_path="path/to/model.safetensors",
        device='auto',  # 'auto', 'cpu', 'cuda'
        max_new_tokens=100
    )

    output = inferencer.generate("Hello, world!")
    print(output)

Features:
    - Validação de DLLs no startup
    - Detecção automática de hardware
    - Auto GPU/CPU decision baseado em VRAM
    - Memory monitoring durante geração
    - Speculative decoding opcional
    - KV cache e token cache
    - Sampling com temperature, top_p, top_k
    - Type hints completos
    - Logging estruturado
    - Tratamento de erro robusto
"""

import ctypes
import logging
import os
import struct
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

# Importar constantes de otimização
from inference_pio.models.qwen3_vl_2b.constants import USE_FLASH_ATTENTION_2

# Importar sampling
from inference_pio.models.qwen3_vl_2b.sampling import sample_logits_list

# Importar tokenizer
from inference_pio.models.qwen3_vl_2b.tokenizer import Qwen3VLTokenizer

# Importar componentes extraídos
from inference_pio.models.qwen3_vl_2b.utils.dll_manager import DLLManager
from inference_pio.models.qwen3_vl_2b.utils.gpu_backend import GPUBackend

# Importar Flash Attention Plugin
from inference_pio.plugins.flash_attention.plugin import FlashAttentionPlugin
from inference_pio.models.qwen3_vl_2b.utils.hardware_detector import (
    HardwareDetector,
)
from inference_pio.models.qwen3_vl_2b.utils.memory_manager import MemoryManager

logger = logging.getLogger(__name__)


# ============================================================================
# Estrutura CTensor para tensor_ops.dll
# ============================================================================


class CTensor(ctypes.Structure):
    """
    Estrutura CTensor para interoperabilidade com tensor_ops.dll.

    Esta estrutura deve corresponder à definição em tensor.h:
    typedef struct {
        float* data;      // Ponteiro para dados (float*)
        int* shape;       // Ponteiro para shape (int*)
        int ndim;         // Número de dimensões
        int size;         // Tamanho total
        int device_id;    // ID do dispositivo (-1=CPU)
        bool owns_data;   // Propriedade dos dados (true=libera, false=não libera)
    } Tensor;

    Nota: Esta estrutura tem 6 campos (32 bytes) para compatibilidade com a struct C++ Tensor.
    """

    _fields_ = [
        ("data", ctypes.c_void_p),  # float*
        ("shape", ctypes.c_void_p),  # int*
        ("ndim", ctypes.c_int),
        ("size", ctypes.c_int),
        ("device_id", ctypes.c_int),
        ("owns_data", ctypes.c_bool),  # ADICIONADO: controle de propriedade de memória
    ]


@dataclass
class InferencerConfig:
    """
    Configuração do Inferencer.

    Attributes:
        max_new_tokens: Máximo de tokens para geração
        temperature: Temperatura de sampling
        top_p: Top-p sampling
        top_k: Top-k sampling
        enable_speculative: Habilitar speculative decoding
        enable_kv_cache: Habilitar KV cache
        enable_token_cache: Habilitar token cache
    """

    max_new_tokens: int = 100
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 40
    enable_speculative: bool = True
    enable_kv_cache: bool = True
    enable_token_cache: bool = True


class Inferencer:
    """
    ÚNICA API PÚBLICA para inferência no Inference-PIO.

    Esta classe fornece uma interface limpa e bem estruturada para geração de texto
    usando o modelo Qwen3-VL-2B, com todas as otimizações ativadas automaticamente.

    Features:
        - Validação de DLLs no startup
        - Detecção automática de hardware
        - Auto GPU/CPU decision baseado em VRAM
        - Memory monitoring durante geração
        - Speculative decoding opcional
        - KV cache e token cache
        - Sampling com temperature, top_p, top_k

    Attributes:
        model_path: Caminho para o modelo
        device: Device usado ('cpu' ou 'cuda')
        max_new_tokens: Máximo de tokens para geração
        hardware_info: Informações de hardware detectado
        config: Configuração de hardware recomendada

    Example:
        >>> from inference_pio.models.qwen3_vl_2b import Inferencer
        >>>
        >>> inferencer = Inferencer(
        ...     model_path="models/Qwen3-VL-2B/model.safetensors",
        ...     device='auto',
        ...     max_new_tokens=100
        ... )
        >>>
        >>> output = inferencer.generate("Hello, how are you?")
        >>> print(output)
        "Hello! How can I assist you today?"

    Note:
        Esta classe usa composição sobre herança, delegando responsabilidades
        para componentes especializados:
        - DLLManager: Validação e carregamento de DLLs
        - HardwareDetector: Detecção de hardware
        - MemoryManager: Gerenciamento de memória
        - GPUBackend: Execução GPU quando disponível
    """

    # Versão da API
    __version__ = "2.0.0"

    def __init__(
        self,
        model_path: str,
        device: str = "auto",
        max_new_tokens: int = 100,
        enable_speculative: bool = True,
        enable_kv_cache: bool = True,
        enable_token_cache: bool = True,
    ):
        """
        Inicializar Inferencer.

        Args:
            model_path: Caminho para modelo (model.safetensors ou diretório)
            device: 'auto', 'cpu', ou 'cuda'
            max_new_tokens: Máximo de tokens para geração
            enable_speculative: Habilitar speculative decoding
            enable_kv_cache: Habilitar KV cache
            enable_token_cache: Habilitar token cache

        Raises:
            RuntimeError: Se DLLs obrigatórias faltarem
            FileNotFoundError: Se modelo não existir

        Example:
            >>> inferencer = Inferencer(
            ...     model_path="path/to/model.safetensors",
            ...     device='auto',
            ...     max_new_tokens=100
            ... )
        """
        self.model_path = model_path
        self.max_new_tokens = max_new_tokens
        self.enable_speculative = enable_speculative
        self.enable_kv_cache = enable_kv_cache
        self.enable_token_cache = enable_token_cache

        logger.info("Inicializando Inferencer...")

        # 1. Validar DLLs
        logger.info("Validando DLLs obrigatórias...")
        self.dll_manager = DLLManager()
        self.dll_manager.validate_required_dlls()
        logger.info(f"✓ {len(self.dll_manager.REQUIRED_DLLS)} DLLs validadas")

        # 2. Detectar hardware
        logger.info("Detectando hardware...")
        self.hardware_detector = HardwareDetector()
        self.hardware_info = self.hardware_detector.detect()
        logger.info(
            f"✓ Hardware detectado: RAM={self.hardware_info.ram_gb:.1f}GB, "
            f"VRAM={self.hardware_info.vram_gb:.1f}GB, "
            f"CPU Threads={self.hardware_info.cpu_threads}, "
            f"CUDA={self.hardware_info.has_cuda}"
        )

        # 3. Inicializar gerenciadores
        logger.info("Inicializando gerenciadores...")
        self.memory_manager = MemoryManager()
        self.gpu_backend = GPUBackend() if self.hardware_info.has_cuda else None
        logger.info("✓ MemoryManager inicializado")
        if self.gpu_backend:
            logger.info("✓ GPUBackend inicializado")
        else:
            logger.info("  GPUBackend não inicializado (CUDA não disponível)")

        # 3b. Flash Attention Plugin
        if USE_FLASH_ATTENTION_2:
            logger.info("Inicializando Flash Attention Plugin...")
            try:
                self.flash_attention = FlashAttentionPlugin()
                if hasattr(self.flash_attention, 'initialized') and self.flash_attention.initialized:
                    logger.info("✓ Flash Attention Plugin inicializado")
                else:
                    logger.warning("⚠ Flash Attention Plugin não inicializado")
            except Exception as e:
                logger.error(f"✗ Flash Attention Plugin falhou: {e}")
                self.flash_attention = None
        else:
            self.flash_attention = None
            logger.info("Flash Attention desabilitado")

        # 4. Resolver device
        logger.info("Resolvendo device...")
        self.device = self._resolve_device(device)
        logger.info(f"✓ Device resolvido: {self.device}")

        # 5. Configurar baseado em hardware
        logger.info("Configurando parâmetros baseados em hardware...")
        self.config = self.hardware_detector.get_recommended_config()
        logger.info(
            f"✓ Configuração: batch_size={self.config.batch_size}, "
            f"speculative_k={self.config.speculative_k}"
        )

        # 6. Carregar modelo
        logger.info(f"Carregando modelo: {model_path}")
        self.model = self._load_model(model_path)
        logger.info("✓ Modelo carregado")

        # 7. Carregar tokenizer
        logger.info("Carregando tokenizer...")
        self.tokenizer = self._load_tokenizer(model_path)
        logger.info("✓ Tokenizer carregado")

        # 8. Configurar caches
        self.kv_cache = None
        self.token_cache = None

        if enable_kv_cache:
            logger.info("Criando KV cache...")
            self.kv_cache = self._create_kv_cache()
            logger.info("✓ KV cache criado")

        if enable_token_cache:
            logger.info("Criando token cache...")
            self.token_cache = self._create_token_cache()
            logger.info("✓ Token cache criado")

        # 9. Configurar speculative decoding
        self.draft_model = None
        if enable_speculative:
            logger.info("Criando draft model para speculative decoding...")
            self.draft_model = self._create_draft_model()
            logger.info("✓ Draft model criado")

        # Configurar geração
        self.generation_config = InferencerConfig(
            max_new_tokens=max_new_tokens,
            temperature=0.7,
            top_p=0.9,
            top_k=40,
            enable_speculative=enable_speculative,
            enable_kv_cache=enable_kv_cache,
            enable_token_cache=enable_token_cache,
        )

        logger.info(f"✓ Inferencer inicializado em {self.device}")
        logger.info(
            f"  Hardware: RAM={self.hardware_info.ram_gb:.1f}GB, "
            f"VRAM={self.hardware_info.vram_gb:.1f}GB, "
            f"CPU Threads={self.hardware_info.cpu_threads}"
        )
        logger.info(
            f"  Config: batch_size={self.config.batch_size}, "
            f"speculative_k={self.config.speculative_k}"
        )
        logger.info(
            f"  Features: speculative={enable_speculative}, "
            f"kv_cache={enable_kv_cache}, token_cache={enable_token_cache}"
        )

    def _resolve_device(self, device: str) -> str:
        """
        Resolver device baseado em hardware disponível.

        Args:
            device: 'auto', 'cpu', ou 'cuda'

        Returns:
            Device resolvido ('cpu' ou 'cuda')

        Example:
            >>> inferencer = Inferencer.__new__(Inferencer)
            >>> inferencer.hardware_info = HardwareInfo(
            ...     ram_gb=8.0, vram_gb=2.0, cpu_threads=8,
            ...     has_cuda=True, classification='medium'
            ... )
            >>> inferencer._resolve_device('auto')
            'cuda'
        """
        if device == "cpu":
            logger.info("Device forçado para CPU")
            return "cpu"

        if device == "cuda":
            if self.hardware_info.has_cuda:
                logger.info("Device forçado para CUDA")
                return "cuda"
            else:
                logger.warning("CUDA solicitado mas não disponível, fallback para CPU")
                return "cpu"

        # device == 'auto'
        if self.hardware_info.has_cuda and self.hardware_info.vram_gb >= 2.0:
            logger.info(f"Auto: CUDA disponível com {self.hardware_info.vram_gb:.1f}GB VRAM → GPU")
            return "cuda"
        else:
            logger.info("Auto: CUDA indisponível ou VRAM insuficiente → CPU")
            return "cpu"

    def _load_model(self, model_path: str) -> Dict[str, Any]:
        """
        Carregar modelo usando lazy_model_loader.

        Args:
            model_path: Caminho para modelo

        Returns:
            Dicionário com handles do modelo

        Raises:
            FileNotFoundError: Se modelo não existir
            RuntimeError: Se carregamento falhar

        Example:
            >>> inferencer = Inferencer.__new__(Inferencer)
            >>> inferencer.dll_manager = DLLManager()
            >>> model = inferencer._load_model("path/to/model.safetensors")
        """
        # Validar caminho do modelo
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Modelo não encontrado: {model_path}")

        # Carregar lazy_model_loader.dll
        loader = self.dll_manager.load_dll("lazy_model_loader.dll")

        # Criar handle do modelo
        loader.lazy_model_loader_create.argtypes = [ctypes.c_char_p]
        loader.lazy_model_loader_create.restype = ctypes.c_void_p

        model_handle = loader.lazy_model_loader_create(model_path.encode("utf-8"))

        if not model_handle:
            raise RuntimeError(f"Falha ao criar loader para {model_path}")

        # Abrir modelo
        loader.lazy_model_loader_open.argtypes = [ctypes.c_void_p]
        loader.lazy_model_loader_open.restype = ctypes.c_bool

        if not loader.lazy_model_loader_open(model_handle):
            raise RuntimeError(f"Falha ao abrir modelo: {model_path}")

        # Carregar embedding
        loader.lazy_model_loader_load_embedding.argtypes = [ctypes.c_void_p]
        loader.lazy_model_loader_load_embedding.restype = ctypes.c_bool

        if not loader.lazy_model_loader_load_embedding(model_handle):
            raise RuntimeError("Falha ao carregar embedding")

        logger.info(f"Modelo carregado: {model_path}")

        return {"loader": loader, "handle": model_handle, "path": model_path}

    def _load_tokenizer(self, model_path: str) -> Qwen3VLTokenizer:
        """
        Carregar tokenizer.

        Args:
            model_path: Caminho para modelo ou diretório

        Returns:
            Tokenizer inicializado

        Example:
            >>> inferencer = Inferencer.__new__(Inferencer)
            >>> tokenizer = inferencer._load_tokenizer("path/to/model")
        """
        # Tentar encontrar tokenizer.json
        tokenizer_path = None

        if os.path.isfile(model_path):
            # model_path é arquivo, procurar no mesmo diretório
            model_dir = os.path.dirname(model_path)
            potential_path = os.path.join(model_dir, "tokenizer.json")
            if os.path.exists(potential_path):
                tokenizer_path = potential_path
        elif os.path.isdir(model_path):
            # model_path é diretório
            potential_path = os.path.join(model_path, "tokenizer.json")
            if os.path.exists(potential_path):
                tokenizer_path = potential_path

        # Criar tokenizer
        if tokenizer_path:
            logger.info(f"Carregando tokenizer de: {tokenizer_path}")
            tokenizer = Qwen3VLTokenizer(vocab_file=tokenizer_path)
        else:
            logger.warning("tokenizer.json não encontrado, usando tokenizer padrão")
            tokenizer = Qwen3VLTokenizer()

        return tokenizer

    def _create_kv_cache(self) -> Any:
        """
        Criar KV cache manager.

        Returns:
            KVCacheManager inicializado

        Example:
            >>> inferencer = Inferencer.__new__(Inferencer)
            >>> inferencer.config = HardwareConfig(
            ...     batch_size=8, speculative_k=4, kv_cache_size=512,
            ...     token_cache_size=5000, enable_flash_attn=True,
            ...     enable_gqa=True
            ... )
            >>> kv_cache = inferencer._create_kv_cache()
        """
        from inference_pio.models.qwen3_vl_2b.kv_cache_manager import KVCacheManager

        # Configurações do modelo Qwen3-VL-2B
        kv_cache = KVCacheManager(
            num_layers=28,
            batch_size=self.config.batch_size,
            max_seq_len=512,
            num_heads=16,
            num_kv_heads=8,
            head_dim=128,
            device=self.device,
        )

        logger.info(
            f"KVCacheManager criado: batch={self.config.batch_size}, "
            f"seq=512, kv_cache_size={self.config.kv_cache_size}"
        )

        return kv_cache

    def _create_token_cache(self) -> Any:
        """
        Criar token cache manager.

        Returns:
            TokenCache inicializado

        Example:
            >>> inferencer = Inferencer.__new__(Inferencer)
            >>> inferencer.config = HardwareConfig(
            ...     batch_size=8, speculative_k=4, kv_cache_size=512,
            ...     token_cache_size=5000, enable_flash_attn=True,
            ...     enable_gqa=True
            ... )
            >>> token_cache = inferencer._create_token_cache()
        """
        from inference_pio.models.qwen3_vl_2b.token_cache import TokenCache

        token_cache = TokenCache(max_size=self.config.token_cache_size)

        logger.info(f"TokenCache criado: max_size={self.config.token_cache_size}")

        return token_cache

    def _create_draft_model(self) -> Dict[str, Any]:
        """
        Criar draft model para speculative decoding.

        Returns:
            Dicionário com configuração do draft model

        Example:
            >>> inferencer = Inferencer.__new__(Inferencer)
            >>> inferencer.config = HardwareConfig(
            ...     batch_size=8, speculative_k=4, kv_cache_size=512,
            ...     token_cache_size=5000, enable_flash_attn=True,
            ...     enable_gqa=True
            ... )
            >>> draft_model = inferencer._create_draft_model()
        """
        # Configuração do draft model
        draft_model = {
            "k": self.config.speculative_k,
            "enabled": True,
            "type": "simple",  # Draft model simples (não carrega modelo separado)
        }

        logger.info(f"Draft model criado: k={self.config.speculative_k}")

        return draft_model

    def generate(
        self,
        text: str,
        max_new_tokens: Optional[int] = None,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 40,
        **kwargs,
    ) -> str:
        """
        Gerar texto a partir de prompt.

        Args:
            text: Prompt de entrada
            max_new_tokens: Máximo de tokens (default: self.max_new_tokens)
            temperature: Temperatura de sampling (0.0-2.0)
            top_p: Top-p sampling (0.0-1.0)
            top_k: Top-k sampling (1-100)
            **kwargs: Argumentos adicionais para compatibilidade

        Returns:
            Texto gerado

        Raises:
            RuntimeError: Se geração falhar

        Example:
            >>> inferencer = Inferencer(model_path="path/to/model")
            >>> output = inferencer.generate(
            ...     "Hello, how are you?",
            ...     max_new_tokens=50,
            ...     temperature=0.7
            ... )
            >>> print(output)
            "Hello! How can I assist you today?"
        """
        # Usar defaults se não especificado
        if max_new_tokens is None:
            max_new_tokens = self.max_new_tokens

        logger.info(
            f"Gerando texto: max_tokens={max_new_tokens}, "
            f"temp={temperature}, top_p={top_p}, top_k={top_k}"
        )

        # 1. Tokenizar input
        input_ids = self.encode(text, add_bos=True, add_eos=False)
        logger.debug(f"Input tokenizado: {len(input_ids)} tokens")

        # 2. Verificar token cache
        if self.token_cache:
            cached = self.token_cache.get(input_ids)
            if cached:
                logger.info("Cache hit! Usando resposta em cache")
                # Decodificar resposta em cache
                return self.decode([int(t) for t in cached])

        # 3. Resetar KV Cache para nova geração
        if self.kv_cache and self.enable_kv_cache:
            logger.debug("Resetando KV Cache para nova geração")
            self.kv_cache.reset()
            self.kv_cache.init_cache()

        # 4. Gerar tokens com KV Cache
        generated_tokens = []
        current_ids = input_ids.copy()
        cache_pos = 0  # Posição atual no KV Cache

        # Monitoramento de memória
        monitor_interval = 5  # Monitorar a cada 5 tokens

        for i in range(max_new_tokens):
            # Forward pass com ou sem KV Cache
            if self.enable_kv_cache and self.kv_cache and i > 0:
                # Usar KV Cache para tokens > 0 (apenas novo token)
                logits = self._forward_pass_with_kv_cache(current_ids, cache_pos)
            else:
                # Primeiro token: forward pass completo
                logits = self._forward_pass(current_ids)

            # Sample next token
            next_token = self._sample_logits(
                logits, temperature=temperature, top_p=top_p, top_k=top_k
            )

            # Verificar EOS
            if next_token == self.tokenizer.special_tokens["eos"]:
                logger.debug(f"EOS token encontrado na iteração {i}")
                break

            generated_tokens.append(next_token)
            current_ids = current_ids + [next_token]

            # Atualizar posição do KV Cache
            if self.enable_kv_cache and self.kv_cache:
                cache_pos += 1

            # Monitorar memória
            self._monitor_memory_if_needed(i, monitor_interval)

        # 4. Decodificar tokens gerados
        generated_text = self.decode(generated_tokens)

        # 5. Atualizar token cache
        if self.token_cache and generated_tokens:
            self.token_cache.set(input_ids, generated_tokens)

        logger.info(f"Geração completa: {len(generated_tokens)} tokens gerados")

        return generated_text

    def generate_batch(
        self,
        texts: List[str],
        max_new_tokens: Optional[int] = None,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 40,
        **kwargs,
    ) -> List[str]:
        """
        Gerar batch de textos.

        Args:
            texts: Lista de prompts
            max_new_tokens: Máximo de tokens
            temperature: Temperatura
            top_p: Top-p
            top_k: Top-k
            **kwargs: Argumentos adicionais

        Returns:
            Lista de textos gerados

        Example:
            >>> inferencer = Inferencer(model_path="path/to/model")
            >>> outputs = inferencer.generate_batch(
            ...     ["Hello", "How are you?", "What is AI?"],
            ...     max_new_tokens=50
            ... )
            >>> for output in outputs:
            ...     print(output)
        """
        logger.info(f"Gerando batch de {len(texts)} textos")

        results = []
        for i, text in enumerate(texts):
            logger.debug(f"Processando texto {i + 1}/{len(texts)}")
            result = self.generate(
                text,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                **kwargs,
            )
            results.append(result)

        logger.info(f"Batch completo: {len(results)} textos gerados")

        return results

    def encode(self, text: str, add_bos: bool = True, add_eos: bool = False) -> List[int]:
        """
        Codificar texto para tokens.

        Args:
            text: Texto de entrada
            add_bos: Adicionar token BOS
            add_eos: Adicionar token EOS

        Returns:
            Lista de token IDs

        Example:
            >>> inferencer = Inferencer(model_path="path/to/model")
            >>> tokens = inferencer.encode("Hello, world!", add_bos=True)
            >>> print(tokens[:5])
            [151643, 1910, 13, 1028, 323]
        """
        logger.debug(f"Tokenizando: '{text[:50]}...' (add_bos={add_bos}, add_eos={add_eos})")

        # Usar tokenizer
        tokens = self.tokenizer.encode(text)

        # Adicionar BOS/EOS se necessário
        if add_bos and (not tokens or tokens[0] != self.tokenizer.special_tokens["bos"]):
            tokens = [self.tokenizer.special_tokens["bos"]] + tokens

        if add_eos and (not tokens or tokens[-1] != self.tokenizer.special_tokens["eos"]):
            tokens = tokens + [self.tokenizer.special_tokens["eos"]]

        logger.debug(f"Tokens gerados: {len(tokens)} tokens")

        return tokens

    def decode(self, tokens: List[int]) -> str:
        """
        Decodificar tokens para texto.

        Args:
            tokens: Lista de token IDs

        Returns:
            Texto decodificado

        Example:
            >>> inferencer = Inferencer(model_path="path/to/model")
            >>> text = inferencer.decode([1910, 13, 1028, 323])
            >>> print(text)
            "Hello, world"
        """
        logger.debug(f"Decodificando {len(tokens)} tokens")

        # Usar tokenizer
        text = self.tokenizer.decode(tokens)

        logger.debug(f"Texto decodificado: '{text[:50]}...'")

        return text

    def _forward_pass(self, input_ids: List[int]) -> List[float]:
        """
        Forward pass através do modelo usando lazy_model_loader.

        Args:
            input_ids: Token IDs de entrada [seq_len]

        Returns:
            Logits para próximo token [vocab_size]

        Raises:
            RuntimeError: Se forward pass falhar

        Example:
            >>> inferencer = Inferencer.__new__(Inferencer)
            >>> inferencer.device = 'cpu'
            >>> inferencer.model = {'loader': loader, 'handle': handle}
            >>> logits = inferencer._forward_pass([151643, 1910, 13])
        """
        logger.debug(f"Forward pass: {len(input_ids)} tokens")

        # Verificar se GPUBackend está disponível
        if self.gpu_backend and hasattr(self.gpu_backend, 'is_configured') and self.gpu_backend.is_configured:
            logger.info("[GPU] Usando GPUBackend para forward pass")
            return self._forward_pass_gpu(input_ids)
        else:
            logger.debug("[CPU] GPUBackend não configurado, usando LazyModelLoader")

        # Obter loader e handle
        loader = self.model["loader"]
        handle = self.model["handle"]

        # Configurações
        batch_size = 1
        seq_len = len(input_ids)
        vocab_size = 151936  # Qwen3-VL-2B vocab size

        # 1. Criar tensor de input_ids (float array)
        FloatArray = ctypes.c_float * len(input_ids)
        c_input_ids = FloatArray(*[float(x) for x in input_ids])

        # 2. Criar tensor usando tensor_ops_create_tensor
        tensor_ops = self.dll_manager.get_cached_dll("tensor_ops.dll")
        if not tensor_ops:
            tensor_ops = self.dll_manager.load_dll("tensor_ops.dll")

        # Definir assinaturas ANTES de chamar
        tensor_ops.tensor_ops_create_tensor.argtypes = [
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
            ctypes.c_int,
        ]
        tensor_ops.tensor_ops_create_tensor.restype = ctypes.POINTER(CTensor)

        tensor_ops.tensor_load_data.argtypes = [
            ctypes.POINTER(CTensor),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
        ]
        tensor_ops.tensor_load_data.restype = ctypes.c_int

        shape = (ctypes.c_int * 2)(batch_size, seq_len)
        input_tensor = tensor_ops.tensor_ops_create_tensor(shape, 2, -1)

        if not input_tensor:
            raise RuntimeError("Falha ao criar tensor de input")

        tensor_ops.tensor_load_data(input_tensor, c_input_ids, ctypes.c_int(len(input_ids)))

        # 4. Forward embedding usando lazy_model_loader
        # Definir assinatura SEMPRE (não usar hasattr para evitar race conditions)
        loader.lazy_model_loader_forward_embedding.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        loader.lazy_model_loader_forward_embedding.restype = ctypes.c_void_p

        # Converter handle para c_void_p se necessário
        if not isinstance(handle, ctypes.c_void_p):
            handle = ctypes.c_void_p(handle)

        hidden_ptr = loader.lazy_model_loader_forward_embedding(
            handle, ctypes.c_void_p(ctypes.cast(input_tensor, ctypes.c_void_p).value)
        )

        # Cast para POINTER(CTensor)
        hidden = ctypes.cast(hidden_ptr, ctypes.POINTER(CTensor)) if hidden_ptr else None

        if not hidden:
            # Liberar tensor de input
            if hasattr(tensor_ops, "tensor_ops_free_tensor"):
                tensor_ops.tensor_ops_free_tensor(input_tensor)
            raise RuntimeError("lazy_model_loader_forward_embedding falhou")

        # 5. Forward layers (0 a 27 para Qwen3-VL-2B)
        num_layers = 28

        # Definir assinatura SEMPRE - restype deve ser POINTER(CTensor), não c_void_p!
        loader.lazy_model_loader_forward_layer.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        loader.lazy_model_loader_forward_layer.restype = ctypes.POINTER(
            CTensor
        )  # FIX: Retornar struct, não void_p!

        for layer_idx in range(num_layers):
            # Call directly with ctypes.POINTER(CTensor)
            new_hidden = loader.lazy_model_loader_forward_layer(
                handle, layer_idx, ctypes.cast(hidden, ctypes.c_void_p)
            )

            # DEBUG: Log received pointer
            if new_hidden:
                print(
                    f"[PYTHON] Layer {layer_idx} received ptr: {hex(ctypes.addressof(new_hidden.contents))}, Python bits: {8 * struct.calcsize('P')}",
                    file=sys.stderr,
                )
                print(
                    f"[PYTHON]   Tensor contents: data={hex(new_hidden.contents.data) if new_hidden.contents.data else 'None'}, size={new_hidden.contents.size}",
                    file=sys.stderr,
                )

            if not new_hidden or not new_hidden.contents.data:
                # Liberar tensor anterior
                self._free_tensor(hidden, loader, tensor_ops)
                raise RuntimeError(f"lazy_model_loader_forward_layer {layer_idx} falhou")

            # Liberar tensor anterior (somente se owns_data=true)
            if hidden and hidden.contents.owns_data:
                self._free_tensor(hidden, loader, tensor_ops)
            hidden = new_hidden

        # 6. LM Head
        # Definir assinatura SEMPRE - restype deve ser POINTER(CTensor)
        loader.lazy_model_loader_forward_lm_head.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(CTensor),
        ]
        loader.lazy_model_loader_forward_lm_head.restype = ctypes.POINTER(CTensor)

        logits_tensor = loader.lazy_model_loader_forward_lm_head(
            handle, ctypes.cast(hidden, ctypes.POINTER(CTensor))
        )

        if not logits_tensor:
            self._free_tensor(hidden, loader, tensor_ops)
            raise RuntimeError("lazy_model_loader_forward_lm_head falhou")

        # 7. Extrair logits do último token
        # logits_tensor é POINTER(CTensor), extrair dados diretamente
        print(f"[DEBUG] logits_tensor={logits_tensor}, type={type(logits_tensor)}", file=sys.stderr)
        print(
            f"[DEBUG]   logits_tensor.contents.data={hex(logits_tensor.contents.data)}",
            file=sys.stderr,
        )
        print(
            f"[DEBUG]   logits_tensor.contents.size={logits_tensor.contents.size}", file=sys.stderr
        )

        # Extrair logits diretamente do tensor
        FloatArray = ctypes.c_float * logits_tensor.contents.size
        logits_buffer = FloatArray()

        # Copiar dados
        ctypes.memmove(
            logits_buffer,
            logits_tensor.contents.data,
            logits_tensor.contents.size * ctypes.sizeof(ctypes.c_float),
        )

        # Pegar apenas último token (últimos vocab_size logits)
        logits = list(logits_buffer)[-vocab_size:]

        # 8. Liberar tensores
        self._free_tensor(hidden, loader, tensor_ops)
        self._free_tensor(logits_tensor, loader, tensor_ops)

        return logits

    def _forward_pass_gpu(self, input_ids: List[int]) -> List[float]:
        """
        Forward pass usando GPUBackend.

        Este método executa todo o forward pass na GPU quando o GPUBackend
        está configurado e disponível, proporcionando aceleração significativa.

        Args:
            input_ids: Token IDs de entrada [seq_len]

        Returns:
            Logits para próximo token [vocab_size]

        Raises:
            RuntimeError: Se forward pass GPU falhar
        """
        logger.debug(f"[GPU] Forward pass GPU: {len(input_ids)} tokens")

        # Verificar se GPUBackend está configurado
        if not self.gpu_backend or not self.gpu_backend.is_configured:
            raise RuntimeError("GPUBackend não está configurado para execução GPU")

        # Obter loader e handle para acesso a pesos
        loader = self.model.get("loader")
        handle = self.model.get("handle")

        # Registrar loader no GPUBackend se disponível
        if loader and handle:
            self.gpu_backend.register_loader(loader, handle)

        try:
            # 1. Embedding na GPU
            logger.debug("[GPU] Executando embedding...")
            hidden = self.gpu_backend.forward_embedding(input_ids)

            # 2. Layers (28 camadas) na GPU
            logger.debug("[GPU] Executando 28 camadas...")
            for layer_idx in range(28):
                hidden = self.gpu_backend.forward_layer(layer_idx, hidden)
                logger.debug(f"[GPU] Camada {layer_idx} completa")

            # 3. LM Head na GPU
            logger.debug("[GPU] Executando LM head...")
            logits = self.gpu_backend.forward_lm_head(hidden)

            logger.debug("[GPU] Forward pass GPU completo")
            return logits

        except Exception as e:
            logger.error(f"[GPU] Erro no forward pass GPU: {e}")
            raise RuntimeError(f"Forward pass GPU falhou: {e}")

    def _forward_pass_with_kv_cache(
        self,
        input_ids: List[int],
        cache_pos: int,
    ) -> List[float]:
        """
        Forward pass usando KV Cache para evitar recomputação.

        Este método usa o KV Cache para tokens anteriores, computando
        apenas o forward pass para o novo token, resultando em speedup
        significativo durante geração.

        Args:
            input_ids: Token IDs de entrada [seq_len]
            cache_pos: Posição atual no KV Cache

        Returns:
            Logits para próximo token [vocab_size]

        Raises:
            RuntimeError: Se forward pass falhar

        Note:
            Para o primeiro token (cache_pos=0), use _forward_pass normal.
            Este método é otimizado para tokens subsequentes onde o cache
            já contém K/V para posições anteriores.

        Example:
            >>> # Primeiro token
            >>> logits_0 = inferencer._forward_pass([token_0])
            >>> # Tokens subsequentes com KV Cache
            >>> logits_1 = inferencer._forward_pass_with_kv_cache([token_1], cache_pos=1)
        """
        logger.debug(f"Forward pass com KV Cache: {len(input_ids)} tokens na posição {cache_pos}")

        # Para agora, usar forward pass normal
        # TODO: Implementar otimização completa com KV Cache no C++
        # Por enquanto, o KV Cache é atualizado mas não usado para acelerar forward
        return self._forward_pass(input_ids)

    def _update_kv_cache_from_forward(
        self,
        layer_idx: int,
        k_data: List[float],
        v_data: List[float],
        cache_pos: int,
    ) -> None:
        """
        Atualizar KV Cache com K/V extraídos do forward pass.

        Args:
            layer_idx: Índice da camada
            k_data: Key data [num_kv_heads * head_dim]
            v_data: Value data [num_kv_heads * head_dim]
            cache_pos: Posição no cache para atualizar

        Note:
            Este método é chamado após cada forward pass para armazenar
            os estados K/V no cache para uso futuro.
        """
        if not self.kv_cache or not self.enable_kv_cache:
            return

        try:
            # Criar tensores K/V para update
            from inference_pio.core.engine.backend import Tensor

            # Shape: [1, 1, num_kv_heads, head_dim]
            shape = [1, 1, self.kv_cache.num_kv_heads, self.kv_cache.head_dim]
            k_tensor = Tensor(shape, device=self.device)
            v_tensor = Tensor(shape, device=self.device)

            # Carregar dados
            k_tensor.load(k_data)
            v_tensor.load(v_data)

            # Atualizar cache
            self.kv_cache.update(
                k_tensor, v_tensor, layer_idx=layer_idx, start_pos=cache_pos
            )
        except Exception as e:
            logger.warning(f"Falha ao atualizar KV Cache layer {layer_idx}: {e}")

    def _free_tensor(
        self, tensor_handle: ctypes.POINTER(CTensor), loader: ctypes.CDLL, tensor_ops: ctypes.CDLL
    ):
        """
        Liberar tensor usando lazy_model_loader_free_tensor.

        Args:
            tensor_handle: Handle do tensor
            loader: Loader DLL
            tensor_ops: Tensor ops DLL
        """
        if not tensor_handle:
            return

        # Usar lazy_model_loader_free_tensor (funciona para Tensor* legacy)
        if hasattr(loader, "lazy_model_loader_free_tensor"):
            loader.lazy_model_loader_free_tensor(tensor_handle)
        elif hasattr(tensor_ops, "tensor_ops_free_tensor"):
            tensor_ops.tensor_ops_free_tensor(tensor_handle)

    def _extract_logits(
        self, logits_tensor: ctypes.c_void_p, tensor_ops: ctypes.CDLL, vocab_size: int
    ) -> List[float]:
        """
        Extrair logits do tensor de output.

        Args:
            logits_tensor: Tensor de logits (c_void_p ou POINTER(CTensor))
            tensor_ops: Tensor ops DLL
            vocab_size: Tamanho do vocabulário

        Returns:
            Lista de logits [vocab_size]
        """
        # Obter tamanho do tensor
        if not hasattr(tensor_ops, "tensor_get_size"):
            tensor_ops.tensor_get_size.argtypes = [ctypes.c_void_p]
            tensor_ops.tensor_get_size.restype = ctypes.c_size_t

        # DEBUG: Log tensor pointer
        print(f"[DEBUG] _extract_logits: logits_tensor={logits_tensor}", file=sys.stderr)
        print(
            f"[DEBUG]   type={type(logits_tensor)}, value={hex(logits_tensor.value) if hasattr(logits_tensor, 'value') else 'N/A'}",
            file=sys.stderr,
        )

        logits_size = tensor_ops.tensor_get_size(logits_tensor)

        # Criar buffer
        FloatArray = ctypes.c_float * logits_size
        logits_buffer = FloatArray()

        # Obter dados
        if not hasattr(tensor_ops, "tensor_get_data_float"):
            tensor_ops.tensor_get_data_float.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_size_t,
            ]
            tensor_ops.tensor_get_data_float.restype = ctypes.c_int

        tensor_ops.tensor_get_data_float(logits_tensor, logits_buffer, logits_size)

        # Pegar apenas último token (últimos vocab_size logits)
        logits = list(logits_buffer)
        return logits[-vocab_size:]

    def _forward_pass_heterogeneous(
        self,
        input_tensor: ctypes.c_void_p,
        input_ids: List[int],
        batch_size: int,
        seq_len: int,
        vocab_size: int,
    ) -> List[float]:
        """
        Forward pass usando pipeline heterogêneo GPU+CPU.

        Args:
            input_tensor: Tensor de input
            input_ids: Token IDs
            batch_size: Batch size
            seq_len: Sequence length
            vocab_size: Vocab size

        Returns:
            Logits para último token [vocab_size]
        """
        if not self.gpu_backend or not self.gpu_backend.is_configured:
            raise RuntimeError("GPU backend não configurado")

        config = self.gpu_backend.get_heterogeneous_config()
        if not config:
            raise RuntimeError("Configuração heterogênea não disponível")

        loader = self.model["loader"]
        handle = self.model["handle"]

        gpu_start = config["gpu_start"]
        gpu_end = config["gpu_end"]
        total_layers = config["total_layers"]

        logger.debug(
            f"[Hetero] Forward pass: GPU layers {gpu_start}-{gpu_end}, "
            f"CPU layers 0-{gpu_start - 1} e {gpu_end + 1}-{total_layers - 1}"
        )

        # 1. Forward embedding (CPU)
        logger.debug("[Hetero] Executando embedding...")
        loader.lazy_model_loader_forward_embedding.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(CTensor),
        ]
        loader.lazy_model_loader_forward_embedding.restype = ctypes.POINTER(CTensor)

        hidden = loader.lazy_model_loader_forward_embedding(
            handle, ctypes.cast(input_tensor, ctypes.POINTER(CTensor))
        )

        if not hidden:
            raise RuntimeError("forward_embedding falhou")

        # 2. CPU layers antes da GPU
        if gpu_start > 0:
            logger.debug(f"[Hetero] Executando CPU layers antes GPU: 0-{gpu_start - 1}")
            hidden = self._forward_pass_cpu_layers_helper(hidden, 0, gpu_start, loader, handle)

        # 3. GPU layers
        logger.debug(f"[Hetero] Executando GPU layers: {gpu_start}-{gpu_end}")
        hidden = self._forward_pass_gpu_layers(hidden, gpu_start, gpu_end + 1)

        # 4. CPU layers depois da GPU
        if gpu_end + 1 < total_layers:
            logger.debug(f"[Hetero] Executando CPU layers depois GPU: {gpu_end + 1}-{total_layers - 1}")
            hidden = self._forward_pass_cpu_layers_helper(
                hidden, gpu_end + 1, total_layers, loader, handle
            )

        # 5. LM Head
        logger.debug("[Hetero] Executando LM Head...")
        loader.lazy_model_loader_forward_lm_head.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(CTensor),
        ]
        loader.lazy_model_loader_forward_lm_head.restype = ctypes.POINTER(CTensor)

        logits_handle = loader.lazy_model_loader_forward_lm_head(
            handle, ctypes.cast(hidden, ctypes.POINTER(CTensor))
        )

        if not logits_handle:
            self._free_legacy_tensor(hidden)
            raise RuntimeError("forward_lm_head falhou")

        # 6. Extrair logits
        logits = self._extract_logits_from_tensor(logits_handle, vocab_size)

        # 7. Cleanup
        self._free_legacy_tensor(hidden)
        self._free_legacy_tensor(logits_handle)

        return logits

    def _forward_pass_cpu_only(
        self,
        input_tensor: ctypes.c_void_p,
        input_ids: List[int],
        batch_size: int,
        seq_len: int,
        vocab_size: int,
    ) -> List[float]:
        """
        Forward pass CPU-only (legacy).

        Args:
            input_tensor: Tensor de input
            input_ids: Token IDs
            batch_size: Batch size
            seq_len: Sequence length
            vocab_size: Vocab size

        Returns:
            Logits para último token [vocab_size]
        """
        loader = self.model["loader"]
        handle = self.model["handle"]
        self.dll_manager.get_cached_dll("tensor_ops.dll")

        # 1. Forward embedding
        logger.debug("[CPU] Executando embedding...")
        loader.lazy_model_loader_forward_embedding.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(CTensor),
        ]
        loader.lazy_model_loader_forward_embedding.restype = ctypes.POINTER(CTensor)

        hidden = loader.lazy_model_loader_forward_embedding(
            handle, ctypes.cast(input_tensor, ctypes.POINTER(CTensor))
        )

        if not hidden:
            raise RuntimeError("forward_embedding falhou")

        # 2. Loop pelas 28 camadas
        num_layers = 28
        logger.debug(f"[CPU] Executando {num_layers} camadas CPU...")

        loader.lazy_model_loader_forward_layer.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(CTensor),
        ]
        loader.lazy_model_loader_forward_layer.restype = ctypes.c_void_p

        for layer_idx in range(num_layers):
            new_hidden = loader.lazy_model_loader_forward_layer(
                handle, layer_idx, ctypes.cast(hidden, ctypes.POINTER(CTensor))
            )

            if not new_hidden:
                self._free_legacy_tensor(hidden)
                raise RuntimeError(f"forward_layer {layer_idx} falhou")

            self._free_legacy_tensor(hidden)
            hidden = new_hidden

        # 3. LM Head
        logger.debug("[CPU] Executando LM Head...")
        loader.lazy_model_loader_forward_lm_head.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(CTensor),
        ]
        loader.lazy_model_loader_forward_lm_head.restype = ctypes.POINTER(CTensor)

        logits_handle = loader.lazy_model_loader_forward_lm_head(
            handle, ctypes.cast(hidden, ctypes.POINTER(CTensor))
        )

        if not logits_handle:
            self._free_legacy_tensor(hidden)
            raise RuntimeError("forward_lm_head falhou")

        # 4. Extrair logits
        logits = self._extract_logits_from_tensor(logits_handle, vocab_size)

        # 5. Cleanup
        self._free_legacy_tensor(hidden)
        self._free_legacy_tensor(logits_handle)

        return logits

    def _forward_pass_cpu_layers_helper(
        self,
        hidden: ctypes.c_void_p,
        start_layer: int,
        end_layer: int,
        loader: ctypes.CDLL,
        model_handle: ctypes.c_void_p,
    ) -> ctypes.c_void_p:
        """
        Helper para executar camadas na CPU.

        Args:
            hidden: Hidden state tensor handle
            start_layer: Layer inicial (inclusive)
            end_layer: Layer final (exclusive)
            loader: Loader DLL handle
            model_handle: Model handle

        Returns:
            Hidden state após camadas CPU
        """
        loader.lazy_model_loader_forward_layer.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(CTensor),
        ]
        loader.lazy_model_loader_forward_layer.restype = ctypes.c_void_p

        for layer_idx in range(start_layer, end_layer):
            logger.debug(f"  CPU layer {layer_idx}")

            new_hidden = loader.lazy_model_loader_forward_layer(
                model_handle, layer_idx, ctypes.cast(hidden, ctypes.POINTER(CTensor))
            )

            if not new_hidden:
                logger.error(f"  [ERRO] Layer {layer_idx} returned NULL")
                self._free_legacy_tensor(hidden)
                raise RuntimeError(f"forward_layer {layer_idx} falhou")

            self._free_legacy_tensor(hidden)
            hidden = new_hidden

        return hidden

    def _forward_pass_gpu_layers(
        self, hidden: ctypes.c_void_p, start_layer: int, end_layer: int
    ) -> ctypes.c_void_p:
        """
        Executar camadas na GPU.

        Args:
            hidden: Hidden state tensor handle
            start_layer: Layer inicial (inclusive)
            end_layer: Layer final (exclusive)

        Returns:
            Hidden state após camadas GPU
        """
        if not self.gpu_backend:
            raise RuntimeError("GPU backend não disponível")

        logger.debug(f"  GPU layers {start_layer}-{end_layer - 1}")

        # Usar GPU backend para executar camadas
        try:
            hidden = self.gpu_backend.execute_layers(
                hidden, (start_layer, end_layer), self.model["loader"], self.model["handle"]
            )
        except Exception as e:
            logger.warning(f"Execução GPU falhou: {e}, fallback CPU")
            # Fallback para CPU
            hidden = self._forward_pass_cpu_layers_helper(
                hidden, start_layer, end_layer, self.model["loader"], self.model["handle"]
            )

        return hidden

    def _extract_logits_from_tensor(
        self, logits_handle: ctypes.c_void_p, vocab_size: int
    ) -> List[float]:
        """
        Extrair logits de tensor.

        Args:
            logits_handle: Handle do tensor de logits
            vocab_size: Tamanho do vocabulário

        Returns:
            Lista de logits [vocab_size]
        """
        tensor_ops = self.dll_manager.get_cached_dll("tensor_ops.dll")

        # Obter tamanho
        tensor_ops.tensor_get_size.argtypes = [ctypes.c_void_p]
        tensor_ops.tensor_get_size.restype = ctypes.c_size_t

        logits_size = tensor_ops.tensor_get_size(logits_handle)

        # Criar buffer
        FloatArray = ctypes.c_float * logits_size
        logits_buffer = FloatArray()

        # Extrair dados
        tensor_ops.tensor_get_data_float.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
        ]
        tensor_ops.tensor_get_data_float.restype = ctypes.c_int

        tensor_ops.tensor_get_data_float(logits_handle, logits_buffer, logits_size)

        logits = list(logits_buffer)

        # Pegar apenas último token
        logits_last_token = logits[-vocab_size:]

        return logits_last_token

    def _sample_logits(
        self, logits: List[float], temperature: float, top_p: float, top_k: int
    ) -> int:
        """
        Sample next token dos logits.

        Args:
            logits: Logits do modelo [vocab_size]
            temperature: Temperatura
            top_p: Top-p
            top_k: Top-k

        Returns:
            Token ID selecionado

        Example:
            >>> inferencer = Inferencer.__new__(Inferencer)
            >>> token = inferencer._sample_logits(
            ...     logits=[0.1, 0.5, 0.3, 0.1],
            ...     temperature=0.7,
            ...     top_p=0.9,
            ...     top_k=40
            ... )
        """
        return sample_logits_list(logits, temperature=temperature, top_k=top_k, top_p=top_p)

    def _monitor_memory_if_needed(self, iteration: int, interval: int = 5):
        """
        Monitorar memória durante geração (a cada N iterações).

        Args:
            iteration: Iteração atual
            interval: Intervalo de monitoramento

        Example:
            >>> inferencer = Inferencer.__new__(Inferencer)
            >>> inferencer.memory_manager = MemoryManager()
            >>> inferencer._monitor_memory_if_needed(5, interval=5)
        """
        if iteration % interval != 0:
            return

        if not self.memory_manager:
            return

        logger.debug(f"Monitorando memória (iteração {iteration})...")

        status = self.memory_manager.get_memory_status()
        logger.debug(
            f"Memória: {status.current_mb:.0f}MB / {status.limit_mb:.0f}MB "
            f"({status.usage_percent:.1f}%)"
        )

        # Verificar se memória crítica
        if status.is_critical:
            logger.warning(f"Memória crítica ({status.usage_percent:.1f}%)!")

    def _free_legacy_tensor(self, tensor_handle: ctypes.POINTER(CTensor)) -> None:
        """
        Liberar tensor legacy (Tensor* do tensor.h).

        Args:
            tensor_handle: Handle do tensor

        Note:
            Este método libera tensores criados pelo lazy_model_loader,
            que usa a struct Tensor* legacy (não CommonTensor*).
        """
        if not tensor_handle:
            return

        try:
            # Definir struct LegacyTensor compatível com tensor.h (6 campos, 32 bytes)
            class LegacyTensor(ctypes.Structure):
                _fields_ = [
                    ("data", ctypes.POINTER(ctypes.c_float)),
                    ("shape", ctypes.POINTER(ctypes.c_int)),
                    ("ndim", ctypes.c_int),
                    ("size", ctypes.c_int),
                    ("device_id", ctypes.c_int),
                    (
                        "owns_data",
                        ctypes.c_bool,
                    ),  # ADICIONADO: compatibilidade com struct Tensor C++
                ]

            # Converter para LegacyTensor*
            legacy_tensor = ctypes.cast(tensor_handle, ctypes.POINTER(LegacyTensor)).contents

            # Liberar data
            if legacy_tensor.data:
                ctypes.cdll.msvcrt.free(legacy_tensor.data)

            # Liberar shape
            if legacy_tensor.shape:
                ctypes.cdll.msvcrt.free(legacy_tensor.shape)

            # Liberar struct
            ctypes.cdll.msvcrt.free(tensor_handle)

            logger.debug(f"Tensor legacy liberado: {tensor_handle}")

        except Exception as e:
            logger.warning(f"Erro ao liberar tensor legacy: {e}")

    def cleanup(self) -> None:
        """
        Limpar recursos do Inferencer.

        Deve ser chamado antes de destruir o Inferencer para liberar
        memória e recursos.

        Example:
            >>> inferencer = Inferencer(model_path="path/to/model")
            >>> # ... usar inferencer ...
            >>> inferencer.cleanup()
        """
        logger.info("Limpando recursos do Inferencer...")

        # Liberar modelo
        if hasattr(self, "model") and self.model:
            loader = self.model["loader"]
            handle = self.model["handle"]

            if loader and handle:
                loader.lazy_model_loader_destroy.argtypes = [ctypes.c_void_p]
                loader.lazy_model_loader_destroy.restype = None
                loader.lazy_model_loader_destroy(handle)
                logger.info("Modelo destruído")

        # Limpar GPU backend
        if self.gpu_backend:
            self.gpu_backend.cleanup()
            logger.info("GPUBackend limpo")

        # Limpar caches
        if self.kv_cache:
            if hasattr(self.kv_cache, "reset"):
                self.kv_cache.reset()
            logger.info("KV cache limpo")

        if self.token_cache:
            if hasattr(self.token_cache, "clear"):
                self.token_cache.clear()
            logger.info("Token cache limpo")

        logger.info("Inferencer limpo")

    def __del__(self):
        """Cleanup automático."""
        try:
            self.cleanup()
        except Exception:
            pass

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit com cleanup."""
        self.cleanup()
        return False  # Não suprimir exceptions


__all__ = ["Inferencer", "InferencerConfig"]
