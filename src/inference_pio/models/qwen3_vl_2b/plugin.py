"""
DEPRECATED: This module is deprecated.

Use Qwen3VLGenerator from inference_pio.models.qwen3_vl_2b instead.

Example:
    from inference_pio.models.qwen3_vl_2b import Qwen3VLGenerator
    generator = Qwen3VLGenerator(model_path)
    output = generator.generate("prompt")

This class will be removed in version 2.0.

Logging Configuration:
    Set log level via environment variable:
    - QWEN3VL_LOG_LEVEL=DEBUG (detailed debug info)
    - QWEN3VL_LOG_LEVEL=INFO (general info)
    - QWEN3VL_LOG_LEVEL=WARNING (default, warnings and errors)
    - QWEN3VL_LOG_LEVEL=ERROR (errors only)
"""

import logging
import os
import warnings
from typing import Any, List

from ...plugins.base.interface import IModelPlugin
from ...core.engine.backend import Tensor
from .config import Qwen3VL2BConfig, create_qwen3_vl_2b_config
from .model import Qwen3VL2BModel

# Configure logging level from environment variable
_log_level = os.getenv("QWEN3VL_LOG_LEVEL", "WARNING").upper()
logger = logging.getLogger(__name__)
logger.setLevel(getattr(logging, _log_level, logging.WARNING))


class Qwen3VL2BPlugin(IModelPlugin):
    """DEPRECATED: Use Qwen3VLGenerator instead.

    This class is deprecated and will be removed in version 2.0.

    Migration example:
        # Old code:
        from inference_pio.models.qwen3_vl_2b.plugin import Qwen3VL2BPlugin
        plugin = Qwen3VL2BPlugin()
        plugin.initialize(model_path="path/to/model")
        result = plugin.generate_text("prompt")

        # New code:
        from inference_pio.models.qwen3_vl_2b import Qwen3VLGenerator
        generator = Qwen3VLGenerator("path/to/model")
        result = generator.generate("prompt")
    """

    def __init__(self):
        warnings.warn(
            "Qwen3VL2BPlugin is deprecated. "
            "Use Qwen3VLGenerator instead. "
            "This class will be removed in version 2.0.",
            DeprecationWarning,
            stacklevel=2,
        )
        super().__init__()
        self._model = None
        self._config = Qwen3VL2BConfig()
        self.tokenizer = None
        self.batch_manager = None
        
        # Metadata for plugin information
        class Metadata:
            name = "Qwen3-VL-2B"
            version = "1.0.0"
            description = "Qwen3-VL-2B multimodal model plugin"
        
        self.metadata = Metadata()

    def initialize(self, **kwargs) -> bool:
        # Separate kwargs into text_config attributes and direct attributes
        text_attrs = {
            "hidden_size",
            "intermediate_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "vocab_size",
            "rms_norm_eps",
            "rope_theta",
            "max_position_embeddings",
            "hidden_act",
            "attention_bias",
            "attention_dropout",
            "initializer_range",
            "use_cache",
            "dtype",
            "bos_token_id",
            "eos_token_id",
            "rope_scaling",
        }

        direct_attrs = {
            "model_path",
            "model_name",
            "architectures",
            "model_type",
            "transformers_version",
            "image_token_id",
            "video_token_id",
            "vision_start_token_id",
            "vision_end_token_id",
            "tie_word_embeddings",
            "deepstack_layers",
            "deepstack_visual_indexes",
            "use_flash_attention_2",
            "enable_flash_attention_2",
            "enable_disk_offloading",
            "enable_continuous_nas",
            "enable_async_multimodal",
            "backend",
            "device",
        }

        text_kwargs = {}
        direct_kwargs = {}

        for k, v in kwargs.items():
            if k in text_attrs:
                text_kwargs[k] = v
            elif k in direct_attrs:
                direct_kwargs[k] = v

        # Create new config with overrides
        if text_kwargs or direct_kwargs:
            self._config = create_qwen3_vl_2b_config(**text_kwargs, **direct_kwargs)

        # Standardize Tokenizer Loading (skip if model_path not available)
        model_path = getattr(self._config, "model_path", None)
        self.tokenizer = None
        skip_weight_init = True
        skip_vision = True
        if model_path and os.path.exists(model_path):
            try:
                from .utils.tokenizer import load_custom_tokenizer

                self.tokenizer = load_custom_tokenizer(model_path)
                skip_weight_init = False
                skip_vision = False
            except (FileNotFoundError, OSError, ImportError) as e:
                logger.warning(f"Tokenizer loading skipped: {type(e).__name__}: {e}")

        self.load_model(skip_weight_init=skip_weight_init, skip_vision=skip_vision)

        from .utils.batch_manager import BatchManager

        self.batch_manager = BatchManager(self._model)

        return True

    def load_model(self, config=None, skip_weight_init: bool = False, skip_vision: bool = False):
        if config:
            self._config = config
        self._model = Qwen3VL2BModel(
            self._config, skip_weight_init=skip_weight_init, skip_vision=skip_vision
        )
        return self._model

    def infer(self, data: Any) -> Any:
        if isinstance(data, str):
            return self.generate_text(data)
        if isinstance(data, tuple) and len(data) == 2:
            return self._model.generate(data[0], pixel_values=data[1])
        if isinstance(data, Tensor):
            return self._model.generate(data)
        return None

    def tokenize(self, text: str, **kwargs) -> List[float]:
        """
        Tokenize input text to list of floats.

        Args:
            text: Input text to tokenize
            **kwargs: Additional arguments

        Returns:
            List of token IDs as floats, or fallback [1.0] * 5 on errorr
        """
        tokenizer = getattr(self, "tokenizer", None)
        if not tokenizer and self._model:
            tokenizer = getattr(self._model, "tokenizer", getattr(self._model, "_tokenizer", None))

        if tokenizer:
            try:
                if hasattr(tokenizer, "encode"):
                    encoded = tokenizer.encode(text)
                    return [float(x) for x in encoded]
            except (AttributeError, TypeError, ValueError) as e:
                logger.warning(f"Tokenization errorr: {type(e).__name__}: {e}")
            except (RuntimeError, OSError) as e:
                logger.error(f"Tokenization runtime errorr: {type(e).__name__}: {e}")
        return [1.0] * 5

    def detokenize(self, token_ids: List[int], **kwargs) -> str:
        """
        Detokenize list of token IDs to text.

        Args:
            token_ids: List of token IDs to decode
            **kwargs: Additional arguments

        Returns:
            Decoded text, or fallback message on errorr
        """
        tokenizer = getattr(self, "tokenizer", None)
        if not tokenizer and self._model:
            tokenizer = getattr(self._model, "tokenizer", getattr(self._model, "_tokenizer", None))

        if tokenizer:
            try:
                if hasattr(tokenizer, "decode"):
                    return tokenizer.decode(token_ids)
            except (AttributeError, TypeError, ValueError) as e:
                logger.warning(f"Detokenization errorr: {type(e).__name__}: {e}")
            except (RuntimeError, OSError) as e:
                logger.error(f"Detokenization runtime errorr: {type(e).__name__}: {e}")
        return f"Generated {len(token_ids)} tokens"

    def infer_batch(self, requests: List[Any]) -> List[Any]:
        """
        Run inference on batch of requests.

        Args:
            requests: List of input prompts

        Returns:
            List of generated responses
        """
        results: List[Any] = []
        if not self.batch_manager:
            return super().infer_batch(requests)

        start_id = 3000
        req_ids: List[int] = []
        for i, prompt in enumerate(requests):
            ids = self.tokenize(prompt)
            rid = start_id + i
            self.batch_manager.add_request(rid, ids)
            req_ids.append(rid)

        for _ in req_ids:
            out_tensor = self.batch_manager.step()
            if out_tensor:
                try:
                    token_list = [int(x) for x in out_tensor.to_list()]
                    res = self.detokenize(token_list)
                    results.append(res)
                except (ValueError, TypeError) as e:
                    logger.error(f"Batch decoding errorr: {type(e).__name__}: {e}")
                    results.append("Errorr decoding")
                except (RuntimeError, OSError) as e:
                    logger.error(f"Batch runtime errorr: {type(e).__name__}: {e}")
                    results.append("Errorr decoding")
            else:
                results.append("Errorr in batch processing")
        return results

    def generate_text(self, prompt: str, max_new_tokens: int = 512, **kwargs) -> str:
        """
        Generate text from prompt.

        Args:
            prompt: Input prompt
            max_new_tokens: Maximum tokens to generate (default: 512)
            **kwargs: Additional generation arguments

        Returns:
            Generated text, or errorr message on failure
        """
        if not self._model:
            self.load_model()

        try:
            ids = self.tokenize(prompt)
            input_tensor = Tensor([1, len(ids)])
            input_tensor.load(ids)

            output = self._model.generate(input_tensor, max_new_tokens=max_new_tokens)
            return self.detokenize([int(x) for x in output.to_list()])
        except (ValueError, TypeError) as e:
            logger.error(f"Generation input errorr: {type(e).__name__}: {e}")
            return "Errorr during generation: invalid input"
        except (RuntimeError, OSError) as e:
            logger.error(f"Generation runtime errorr: {type(e).__name__}: {e}")
            return "Errorr during generation: runtime errorr"
        except MemoryError as e:
            logger.error(f"Generation memory errorr: {type(e).__name__}: {e}")
            return "Errorr during generation: out of memory"

    def cleanup(self) -> bool:
        """
        Cleanup model resources.

        Returns:
            True if cleanup successful
        """
        self._model = None
        return True

    def get_device_info(self) -> dict:
        """
        Get device information.

        Returns:
            dict: Device information including device type and model config
        """
        return {
            "device": getattr(self._config, "device", "cpu"),
            "backend": getattr(self._config, "backend", "cpu"),
            "model_initialized": self._model is not None,
        }


def create_qwen3vl2b_plugin() -> Qwen3VL2BPlugin:
    """
    Factory function to create Qwen3VL2BPlugin instance.

    DEPRECATED: Use Qwen3VLGenerator instead.

    Returns:
        New Qwen3VL2BPlugin instance (deprecated)
    """
    warnings.warn(
        "create_qwen3vl2b_plugin is deprecated. "
        "Use Qwen3VLGenerator instead. "
        "This function will be removed in version 2.0.",
        DeprecationWarning,
        stacklevel=2,
    )
    return Qwen3VL2BPlugin()


__all__ = ["Qwen3VL2BPlugin", "create_qwen3vl2b_plugin"]
