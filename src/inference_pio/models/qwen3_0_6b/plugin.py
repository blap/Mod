"""
Qwen3-0.6B Plugin Implementation

Implementacao autocontida - NAO importa de common/ ou plugins/*
Importa apenas de:
- core/engine/backend.py (Tensor, Module)
- plugins/base/interface.py (IModelPlugin - via injecao de dependencia)
- model.py, config.py (modulos internos)
"""

import logging
from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from inference_pio.core.engine.backend import HAS_CPU, HAS_CUDA, Module, Tensor

try:
    from inference_pio.plugins.base.interface import IModelPlugin, IPlugin
    from inference_pio.plugins.base.interface import PluginMetadata, PluginType
    HAS_INTERFACE = True
except ImportError:
    HAS_INTERFACE = False
    IModelPlugin = object
    IPlugin = object
    
    class PluginMetadata:
        def __init__(self, **kwargs):
            for k, v in kwargs.items():
                setattr(self, k, v)
    
    class PluginType:
        MODEL_COMPONENT = "model_component"

from inference_pio.models.qwen3_0_6b.config import Qwen3_0_6BConfig
from inference_pio.models.qwen3_0_6b.model import Qwen3_0_6BModel, create_qwen3_0_6b_model
from inference_pio.models.qwen3_0_6b.utils.tokenizer import Qwen3Tokenizer

logger = logging.getLogger(__name__)

DeviceType = Literal["auto", "cuda", "cpu", "opencl:intel", "opencl:amd"]


class Qwen3_0_6BPlugin(IModelPlugin if HAS_INTERFACE else Module):
    """Plugin do Modelo Qwen3-0.6B - Autocontido."""
    
    def __init__(self):
        """Inicializa o plugin."""
        if HAS_INTERFACE:
            metadata = PluginMetadata(
                name="Qwen3-0.6B",
                version="1.0.0",
                author="Alibaba Cloud",
                description="Qwen3-0.6B small language model - autocontained",
                plugin_type=PluginType.MODEL_COMPONENT,
                dependencies=[],
                compatibility={"python_version": ">=3.8", "min_memory_gb": 2.0},
                created_at=datetime.now(),
                updated_at=datetime.now(),
                model_architecture="Qwen3 Transformer",
                model_size="0.6B",
                required_memory_gb=2.0,
                supported_modalities=["text"],
                license="MIT",
                tags=["language-model", "qwen", "0.6b", "autocontained"],
                model_family="Qwen",
                num_parameters=600000000,
            )
            IModelPlugin.__init__(self, metadata)
        else:
            Module.__init__(self)
        
        self._config: Optional[Qwen3_0_6BConfig] = None
        self._model: Optional[Qwen3_0_6BModel] = None
        self._tokenizer: Optional[Qwen3Tokenizer] = None
        self.device: str = "cpu"
        self._initialized = False
    
    def initialize(self, device: DeviceType = "auto", 
                   config: Optional[Qwen3_0_6BConfig] = None,
                   **kwargs) -> bool:
        """Inicializa o plugin."""
        try:
            if device == "auto":
                device = self._detect_device()
            
            self.device = device
            logger.info(f"Initializing Qwen3-0.6B Plugin on device: {device}")
            
            if config:
                self._config = config
            else:
                self._config = Qwen3_0_6BConfig()
            
            self._model = create_qwen3_0_6b_model(
                config=self._config,
                device=device,
                skip_init=False
            )
            
            self._tokenizer = self._model.tokenizer
            self._initialized = True
            logger.info("Qwen3-0.6B Plugin initialized successfully")
            return True
            
        except Exception as e:
            logger.error(f"Initialization failed: {e}")
            return False
    
    def cleanup(self) -> None:
        """Libera recursos do plugin."""
        self._model = None
        self._tokenizer = None
        self._initialized = False
        logger.info("Qwen3-0.6B Plugin cleaned up")
    
    def get_device_info(self) -> Dict[str, Any]:
        """Obtem informacoes do dispositivo."""
        return {
            "device": self.device,
            "has_cpu": HAS_CPU,
            "has_cuda": HAS_CUDA,
            "model_device": self.device,
        }
    
    def infer(self, data: Any) -> Any:
        """Executa inferencia."""
        if not self._initialized:
            raise RuntimeError("Plugin not initialized")
        
        if isinstance(data, str):
            return self.generate_text(data)
        elif isinstance(data, list):
            return self._infer_tokens(data)
        elif isinstance(data, Tensor):
            return self._infer_tensor(data)
        else:
            raise ValueError(f"Unsupported input type: {type(data)}")
    
    def _infer_tokens(self, tokens: List[int]) -> Tensor:
        """Inferencia de tokens."""
        if not self._model:
            raise RuntimeError("Model not loaded")
        
        input_tensor = Tensor([1, len(tokens)], device=self.device)
        input_tensor.load([float(t) for t in tokens])
        
        logits, _ = self._model(input_tensor)
        return logits
    
    def _infer_tensor(self, input_tensor: Tensor) -> Tensor:
        """Inferencia de tensor."""
        if not self._model:
            raise RuntimeError("Model not loaded")
        
        logits, _ = self._model(input_tensor)
        return logits
    
    def generate_text(self, prompt: str, max_tokens: int = 50,
                      temperature: float = 1.0, do_sample: bool = False,
                      **kwargs) -> str:
        """Gera texto a partir de prompt."""
        if not self._initialized:
            raise RuntimeError("Plugin not initialized")
        
        tokens = self.tokenize(prompt)
        
        input_tensor = Tensor([1, len(tokens)], device=self.device)
        input_tensor.load([float(t) for t in tokens])
        
        if self._model:
            output = self._model.generate(
                input_tensor,
                max_new_tokens=max_tokens,
                temperature=temperature,
                do_sample=do_sample
            )
            
            output_tokens = output.to_list()
            if isinstance(output_tokens[0], list):
                output_tokens = output_tokens[0]
            
            return self.detokenize([int(t) for t in output_tokens])
        
        return ""
    
    def load_model(self, config: Dict[str, Any]) -> None:
        """Carrega modelo com configuracao."""
        if "hidden_size" in config:
            self._config = Qwen3_0_6BConfig.from_dict(config)
        
        if not self._initialized:
            self.initialize(device=self.device, config=self._config)
    
    def tokenize(self, text: str, **kwargs) -> List[int]:
        """Tokeniza texto."""
        if not self._tokenizer:
            return [151643] + [hash(w) % 10000 + 1000 for w in text.split()] + [151644]
        
        return self._tokenizer.tokenize(text, add_special_tokens=True)
    
    def detokenize(self, tokens: List[int], **kwargs) -> str:
        """Detokeniza tokens."""
        if not self._tokenizer:
            return f"Generated {len(tokens)} tokens"
        
        return self._tokenizer.detokenize(tokens, skip_special_tokens=True)
    
    def get_model_info(self) -> Dict[str, Any]:
        """Obtem informacoes do modelo."""
        return {
            "name": "Qwen3-0.6B",
            "architecture": "Qwen3 Transformer",
            "parameters": 600000000,
            "hidden_size": self._config.hidden_size if self._config else 1024,
            "num_attention_heads": self._config.num_attention_heads if self._config else 16,
            "num_key_value_heads": self._config.num_key_value_heads if self._config else 8,
            "num_hidden_layers": self._config.num_hidden_layers if self._config else 28,
            "head_dim": self._config.head_dim if self._config else 128,
            "vocab_size": self._config.vocab_size if self._config else 151936,
            "autocontained": True,
        }
    
    def _detect_device(self) -> str:
        """Detecta melhor dispositivo disponivel."""
        if HAS_CUDA:
            return "cuda"
        elif HAS_CPU:
            return "cpu"
        else:
            return "cpu"
    
    @property
    def is_initialized(self) -> bool:
        """Verifica se plugin esta inicializado."""
        return self._initialized
    
    @property
    def config(self) -> Optional[Qwen3_0_6BConfig]:
        """Obtem configuracao."""
        return self._config
    
    @property
    def model(self) -> Optional[Qwen3_0_6BModel]:
        """Obtem modelo."""
        return self._model
    
    @property
    def tokenizer(self) -> Optional[Qwen3Tokenizer]:
        """Obtem tokenizer."""
        return self._tokenizer


def create_qwen3_0_6b_plugin() -> Qwen3_0_6BPlugin:
    """Factory function para criar plugin."""
    return Qwen3_0_6BPlugin()
