#!/usr/bin/env python3
"""
Qwen3VLInferencePipeline - Wrapper DEPRECATED para Inferencer.

DEPRECATED: Esta classe será removida na versão 2.0.
Use Inferencer diretamente.

Exemplo de migração:
    # Código antigo:
    pipeline = Qwen3VLInferencePipeline(
        model_path="model.safetensors",
        vocab_path="vocab.json",
        mode='standard'
    )
    output = pipeline("Hello", max_new_tokens=100)

    # Novo código:
    from inference_pio.models.qwen3_vl_2b import Inferencer
    inferencer = Inferencer(model_path)
    output = inferencer.generate("Hello", max_new_tokens=100)
"""

import warnings
from typing import List, Union

# Importar Inferencer
from .inferencer import Inferencer


class Qwen3VLInferencePipeline:
    """
    DEPRECATED: Usar Inferencer.

    Esta classe é um wrapper fino para Inferencer e será removida na versão 2.0.

    Migration example:
        # Old code:
        pipeline = Qwen3VLInferencePipeline(
            model_path="model.safetensors",
            vocab_path="vocab.json",
            mode='standard',
            device='cpu',
            max_batch_size=16
        )
        result = pipeline("prompt", max_new_tokens=100)

        # New code:
        from inference_pio.models.qwen3_vl_2b import Inferencer
        inferencer = Inferencer(model_path, device='cpu')
        result = inferencer.generate("prompt", max_new_tokens=100)

    Unified inference pipeline for Qwen3-VL-2B.

    Supports multiple modes:
    - 'standard': Full model in memory (fastest)
    - 'lazy': Lazy loading with mmap (low memory)
    - 'batched': Continuous batching (multiple requests)
    - 'adaptive': Auto GPU/CPU decision based on resources

    Args:
        model_path: Path to model.safetensors
        vocab_path: Path to vocab.json (ignored, kept for compatibility)
        mode: Inference mode ('standard', 'lazy', 'batched', 'adaptive') - ignored
        device: Device to run on ('cpu', 'cuda', 'auto')
        max_batch_size: Max batch size for batched mode - ignored
        **kwargs: Additional arguments for model
    """

    def __init__(
        self,
        model_path: str,
        vocab_path: str = None,
        mode: str = "standard",
        device: str = "auto",
        max_batch_size: int = 16,
        **kwargs,
    ):
        """
        Inicializar Qwen3VLInferencePipeline (wrapper para Inferencer).

        Args:
            model_path: Path to model.safetensors
            vocab_path: Path to vocab.json (ignored, kept for compatibility)
            mode: Inference mode (ignored, kept for compatibility)
            device: Device to run on ('cpu', 'cuda', 'auto')
            max_batch_size: Max batch size (ignored, kept for compatibility)
            **kwargs: Additional arguments for model
        """
        # Emitir warning de depreciação
        warnings.warn(
            "Qwen3VLInferencePipeline is deprecated. "
            "Use Inferencer from inference_pio.models.qwen3_vl_2b instead. "
            "This class will be removed in version 2.0.",
            DeprecationWarning,
            stacklevel=2,
        )

        # Extrair max_new_tokens dos kwargs se presente
        max_new_tokens = kwargs.get("max_new_tokens", 100)

        # Delegar para Inferencer
        # Nota: vocab_path, mode, max_batch_size são ignorados pois Inferencer
        # gerencia automaticamente tokenizer e batching
        self._inferencer = Inferencer(
            model_path=model_path, device=device, max_new_tokens=max_new_tokens
        )

        # Armazenar parâmetros para compatibilidade
        self.mode = mode
        self.model_path = model_path
        self.vocab_path = vocab_path
        self.max_batch_size = max_batch_size

    def __call__(
        self,
        text: Union[str, List[str]],
        max_new_tokens: int = 100,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 40,
        **kwargs,
    ) -> Union[str, List[str]]:
        """
        Generate text from input text.

        Args:
            text: Input text (string or list of strings)
            max_new_tokens: Max tokens to generate
            temperature: Sampling temperature
            top_p: Top-p sampling
            top_k: Top-k sampling
            **kwargs: Additional generation arguments

        Returns:
            Generated text (string or list of strings)
        """
        if isinstance(text, list):
            # Batch generation
            return self._generate_batch(text, max_new_tokens, temperature, top_p, top_k, **kwargs)
        else:
            # Single generation
            return self._generate_single(text, max_new_tokens, temperature, top_p, top_k, **kwargs)

    def _generate_single(
        self, text: str, max_new_tokens: int, temperature: float, top_p: float, top_k: int, **kwargs
    ) -> str:
        """Generate text for single input."""
        return self._inferencer.generate(
            text,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            **kwargs,
        )

    def _generate_batch(
        self,
        texts: List[str],
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
        **kwargs,
    ) -> List[str]:
        """Generate text for batch of inputs."""
        return self._inferencer.generate_batch(
            texts,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            **kwargs,
        )

    def generate(self, text: str, max_new_tokens: int = 100, **kwargs) -> str:
        """
        Alias for __call__ for explicit generation.

        Args:
            text: Input text
            max_new_tokens: Max tokens to generate
            **kwargs: Additional generation arguments

        Returns:
            Generated text
        """
        return self._inferencer.generate(text, max_new_tokens=max_new_tokens, **kwargs)

    def generate_batch(self, texts: List[str], max_new_tokens: int = 100, **kwargs) -> List[str]:
        """
        Generate text for batch of inputs.

        Args:
            texts: List of input texts
            max_new_tokens: Max tokens to generate
            **kwargs: Additional generation arguments

        Returns:
            List of generated texts
        """
        return self._inferencer.generate_batch(texts, max_new_tokens=max_new_tokens, **kwargs)

    def encode(self, text: str, add_bos: bool = True, add_eos: bool = False) -> List[int]:
        """
        Encode text to token IDs.

        Args:
            text: Input text
            add_bos: Add BOS token
            add_eos: Add EOS token

        Returns:
            List of token IDs
        """
        return self._inferencer.encode(text, add_bos=add_bos, add_eos=add_eos)

    def decode(self, tokens: List[int]) -> str:
        """
        Decode token IDs to text.

        Args:
            tokens: List of token IDs

        Returns:
            Decoded text
        """
        return self._inferencer.decode(tokens)

    def __getattr__(self, name):
        """
        Delegate unknown attributes to _inferencer.

        This ensures full compatibility with existing code that
        may access internal attributes of Qwen3VLInferencePipeline.

        Args:
            name: Attribute name

        Returns:
            Attribute from _inferencer

        Raises:
            AttributeError: If attribute does not exist
        """
        return getattr(self._inferencer, name)

    def __repr__(self) -> str:
        """String representation of the object."""
        return (
            f"Qwen3VLInferencePipeline(\n"
            f"  mode='{self.mode}',\n"
            f"  model_path='{self.model_path}',\n"
            f"  vocab_path='{self.vocab_path}',\n"
            f"  DEPRECATED: Use Inferencer directly\n"
            f")"
        )


__all__ = ["Qwen3VLInferencePipeline"]
