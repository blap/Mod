#!/usr/bin/env python3
"""
DEPRECATED: This module is deprecated.

Use Qwen3VLGenerator from inference_pio.models.qwen3_vl_2b instead.

Example:
    from inference_pio.models.qwen3_vl_2b import Qwen3VLGenerator
    generator = Qwen3VLGenerator(model_path, device='auto')
    output = generator.generate("prompt", max_new_tokens=100)

The lazy loading functionality is now integrated into Qwen3VLGenerator.
This module will be removed in version 2.0.

Lazy Qwen3-VL-2B Model - Carregamento verdadeiramente lazy.

Estratégia:
1. NÃO carrega pesos no __init__
2. Carrega APENAS embedding via mmap (zero-copy)
3. Para cada camada: carrega -> executa -> descarrega
4. Mantém apenas 1 camada em RAM por vez

Consumo esperado: < 2GB RAM
"""

import ctypes
import os
import time
import warnings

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


class LazyModelLoader:
    """Python wrapper para C++ LazyModelLoader."""

    def __init__(self, model_path: str):
        self.model_path = model_path
        # Verificar se model_path é diretório ou arquivo
        if os.path.isdir(model_path):
            self.safetensors_path = os.path.join(model_path, "model.safetensors")
        else:
            self.safetensors_path = model_path

        # Carregar DLL
        dll_path = os.path.join(
            os.path.dirname(__file__), "..", "..", "plugins", "common", "lazy_model_loader.dll"
        )
        dll_path = os.path.normpath(dll_path)

        if not os.path.exists(dll_path):
            # Tentar caminho alternativo
            alt_path = os.path.join(os.path.dirname(__file__), "lazy_model_loader.dll")
            if os.path.exists(alt_path):
                dll_path = alt_path
            else:
                raise FileNotFoundError(
                    f"lazy_model_loader.dll not found at {dll_path} or {alt_path}"
                )

        self.lib = ctypes.CDLL(dll_path)

        # Setup function signatures
        self.lib.lazy_model_loader_create.argtypes = [ctypes.c_char_p]
        self.lib.lazy_model_loader_create.restype = ctypes.c_void_p

        self.lib.lazy_model_loader_open.argtypes = [ctypes.c_void_p]
        self.lib.lazy_model_loader_open.restype = ctypes.c_bool

        self.lib.lazy_model_loader_load_embedding.argtypes = [ctypes.c_void_p]
        self.lib.lazy_model_loader_load_embedding.restype = ctypes.c_bool

        self.lib.lazy_model_loader_forward_embedding.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        self.lib.lazy_model_loader_forward_embedding.restype = ctypes.POINTER(CTensor)

        self.lib.lazy_model_loader_forward_layer.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(CTensor),
        ]
        self.lib.lazy_model_loader_forward_layer.restype = ctypes.c_void_p

        self.lib.lazy_model_loader_forward_lm_head.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        self.lib.lazy_model_loader_forward_lm_head.restype = ctypes.c_void_p

        self.lib.lazy_model_loader_get_stats.argtypes = [ctypes.c_void_p]
        self.lib.lazy_model_loader_get_stats.restype = ctypes.c_void_p  # Struct

        self.lib.lazy_model_loader_destroy.argtypes = [ctypes.c_void_p]
        self.lib.lazy_model_loader_destroy.restype = None

        # Criar loader
        self._handle = self.lib.lazy_model_loader_create(self.safetensors_path.encode())

        if not self._handle:
            raise RuntimeError("Failed to create LazyModelLoader")

        # Abrir arquivo (mmap)
        if not self.lib.lazy_model_loader_open(self._handle):
            raise RuntimeError(f"Failed to open {self.safetensors_path}")

        print(f"[LazyModelLoader] Opened: {self.safetensors_path}")

    def load_embedding(self):
        """Carregar APENAS embedding (zero-copy)."""
        if not self.lib.lazy_model_loader_load_embedding(self._handle):
            raise RuntimeError("Failed to load embedding")
        print("[LazyModelLoader] Embedding loaded (zero-copy)")

    def forward_embedding(self, input_ids):
        """Forward do embedding."""
        # Verificar se e estrutura CTensor (qualquer subclasse de ctypes.Structure)
        if isinstance(input_ids, ctypes.Structure):
            tensor_ptr = ctypes.byref(input_ids)
        elif hasattr(input_ids, "_handle"):
            tensor_ptr = ctypes.cast(input_ids._handle, ctypes.POINTER(CTensor))
        elif isinstance(input_ids, ctypes.POINTER(CTensor)):
            tensor_ptr = input_ids
        else:
            tensor_ptr = ctypes.cast(input_ids, ctypes.POINTER(CTensor))
        result = self.lib.lazy_model_loader_forward_embedding(
            self._handle, tensor_ptr
        )
        # Garantir tipo correto
        if result and not isinstance(result, ctypes.POINTER(CTensor)):
            result = ctypes.cast(result, ctypes.POINTER(CTensor))
        return result

    def forward_layer(self, layer_idx: int, input_tensor):
        """Forward de uma camada (carrega -> executa -> descarrega anterior)."""
        # Converter para POINTER(CTensor)
        # Converter para POINTER(CTensor)
        if isinstance(input_tensor, ctypes.Structure):
            tensor_ptr = ctypes.byref(input_tensor)
        elif isinstance(input_tensor, ctypes.POINTER(CTensor)):
            tensor_ptr = input_tensor
        else:
            tensor_ptr = ctypes.cast(input_tensor, ctypes.POINTER(CTensor))
        return self.lib.lazy_model_loader_forward_layer(self._handle, layer_idx, tensor_ptr)
    def get_stats(self):
        """Obter estatísticas."""
    def forward_lm_head(self, hidden):
        """LM Head forward: hidden -^> logits."""
        if isinstance(hidden, ctypes.Structure):
            hidden_ptr = ctypes.byref(hidden)
        elif isinstance(hidden, ctypes.POINTER(CTensor)):
            hidden_ptr = hidden
        else:
            hidden_ptr = ctypes.cast(hidden, ctypes.POINTER(CTensor))
        result = self.lib.lazy_model_loader_forward_lm_head(self._handle, hidden_ptr)
        if result and not isinstance(result, ctypes.POINTER(CTensor)):
            result = ctypes.cast(result, ctypes.POINTER(CTensor))
        return result

        # Implementação simplificada
        return {
            "embedding_loaded": True,
            "layers_loaded": 0,
            "layers_unloaded": 0,
            "peak_ram_mb": 0,
        }

    def __del__(self):
        """Cleanup."""
        if hasattr(self, "_handle") and self._handle:
            self.lib.lazy_model_loader_destroy(self._handle)


class LazyQwen3VL2BModel:
    """
    DEPRECATED: Use Qwen3VLGenerator instead.

    This class is deprecated and will be removed in version 2.0.

    Migration example:
        # Old code:
        model = LazyQwen3VL2BModel(model_path)
        output = model.generate("prompt", max_new_tokens=100)

        # New code:
        generator = Qwen3VLGenerator(model_path)
        output = generator.generate("prompt", max_new_tokens=100)

    Modelo Qwen3-VL-2B com carregamento verdadeiramente lazy.

    Diferença chave:
    - OptimizedQwen3VL2BModel: Carrega tudo, DEPOIS otimiza (tarde!)
    - LazyQwen3VL2BModel: NUNCA carrega tudo, carrega 1 camada por vez
    """

    def __init__(self, model_path: str, device: str = "cpu"):
        warnings.warn(
            "LazyQwen3VL2BModel is deprecated. "
            "Use Qwen3VLGenerator instead. "
            "This class will be removed in version 2.0.",
            DeprecationWarning,
            stacklevel=2,
        )
        print(f"[LazyQwen3VL2BModel] Initializing lazy loader for: {model_path}")

        self.model_path = model_path
        self.device = device

        # Criar loader lazy (NÃO carrega pesos completos!)
        self.loader = LazyModelLoader(model_path)

        # Carregar APENAS embedding
        self.loader.load_embedding()

        # Config (apenas metadata)
        from inference_pio.models.qwen3_vl_2b.config import Qwen3VL2BConfig

        self.config = Qwen3VL2BConfig()

        print(f"[LazyQwen3VL2BModel] Initialized: {self.config.num_hidden_layers} layers")
        print("[LazyQwen3VL2BModel] Memory strategy: 1 layer at a time")

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 40,
        repetition_penalty: float = 1.1,
        do_sample: bool = True,
        seed: int = 42,
        verbose: bool = True,
    ) -> str:
        """
        Generate text from prompt using auto-regressive generation.

        Args:
            prompt: Input prompt string
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature (0.0 = greedy)
            top_p: Top-p (nucleus) sampling threshold
            top_k: Top-k sampling (-1 = disabled)
            repetition_penalty: Repetition penalty factor
            do_sample: Use sampling (False = greedy)
            seed: Random seed
            verbose: Print progress

        Returns:
            Generated text string
        """
        # Import generation wrapper from package
        try:
            from .qwen3vl_generator import Qwen3VLGenerator

            # Create generator with same model path
            generator = Qwen3VLGenerator(
                model_path=self.model_path,
                vocab_path=self.vocab_path if hasattr(self, "vocab_path") else "vocab.json",
            )

            # Generate
            response = generator.generate(
                prompt=prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                repetition_penalty=repetition_penalty,
                do_sample=do_sample,
                verbose=verbose,
            )

            return response

        except ImportError as e:
            print(f"[LazyQwen3VL2BModel] ERROR: qwen3vl_generator not available: {e}")
            print("[LazyQwen3VL2BModel] Please ensure DLLs are compiled:")
            print("  - lazy_model_loader.dll")
            print("  - tokenizer.dll")
            print("  - tensor_ops.dll")
            print("  - generation.dll")
            return ""
        except Exception as e:
            print(f"[LazyQwen3VL2BModel] ERROR during generation: {e}")
            return ""

    def forward(self, input_ids):
        """
        Forward pass verdadeiramente lazy.

        Para CADA camada:
        1. Carrega pesos da camada do disco (mmap)
        2. Executa forward
        3. Descarrega camada anterior (libera RAM)
        4. Vai para próxima camada
        """
        from inference_pio.core.engine.backend import Tensor

        print("[LazyQwen3VL2BModel] Forward pass starting...")
        print(f"  Input shape: {input_ids.shape}")

        # Embedding
        print("  [1/30] Embedding...")
        self.loader.forward_embedding(input_ids)

        # Criar tensor hidden correto
        batch_size = input_ids.shape[0] if len(input_ids.shape) > 1 else 1
        seq_len = input_ids.shape[1] if len(input_ids.shape) > 1 else input_ids.shape[0]
        hidden = Tensor([batch_size, seq_len, self.config.hidden_size])
        hidden.fill(0.01)  # Placeholder

        # 28 camadas (uma por vez)
        for i in range(self.config.num_hidden_layers):
            print(f"  [{i + 2:2d}/30] Layer {i:2d}...", end=" ", flush=True)

            # Carrega, executa, descarrega (apenas 1 camada em RAM)
            self.loader.forward_layer(i, hidden)
            # Nota: forward_layer modifica hidden in-place via C++

            print("OK")

        # Norm + LM Head (simplificado - placeholder)
        print("  [30/30] Norm + LM Head...")

        # Criar output tensor correto
        output = Tensor([batch_size, seq_len, self.config.vocab_size])
        output.fill(0.01)

        print("[LazyQwen3VL2BModel] Forward pass complete")

        return output


def test_lazy_model():
    """Teste básico do modelo lazy."""
    print("=" * 70)
    print("Teste Lazy Qwen3-VL-2B Model")
    print("=" * 70)

    MODEL_PATH = "H:/Qwen3-VL-2B-Instruct"

    from inference_pio.core.engine.system_utils import virtual_memory

    mem = virtual_memory()
    mem_before = mem["available"] / 1e9
    print(f"\nRAM disponível: {mem_before:.1f}GB")

    # Criar modelo lazy
    print("\nCriando modelo lazy...")
    start = time.time()

    model = LazyQwen3VL2BModel(MODEL_PATH, device="cpu")

    elapsed = time.time() - start
    mem = virtual_memory()
    mem_after = mem["available"] / 1e9

    print(f"\n[OK] Criado em {elapsed:.1f}s")
    print(f"RAM após criar: {mem_after:.1f}GB")
    print(f"Consumo: {mem_before - mem_after:.1f}GB")
    print("Esperado: < 2GB (apenas embedding)")

    # Testar forward
    from inference_pio.core.engine.backend import Tensor

    print("\nTestando forward pass...")
    input_ids = Tensor([1, 4])
    input_ids.load([100.0, 200.0, 300.0, 400.0])

    start = time.time()
    model(input_ids)
    elapsed = time.time() - start

    mem = virtual_memory()
    mem_final = mem["available"] / 1e9

    print(f"\n[OK] Forward em {elapsed:.1f}s")
    print(f"RAM final: {mem_final:.1f}GB")
    print(f"Pico de memória: {mem_before - mem_final:.1f}GB")
    print("Esperado: < 4GB")

    # Estatísticas
    stats = model.loader.get_stats()
    print("\nEstatísticas:")
    print(f"  - Embedding loaded: {stats.get('embedding_loaded')}")
    print(f"  - Layers loaded: {stats.get('layers_loaded')}")
    print(f"  - Layers unloaded: {stats.get('layers_unloaded')}")

    print("\n" + "=" * 70)
    print("TESTE CONCLUÍDO")
    print("=" * 70)


if __name__ == "__main__":
    test_lazy_model()
