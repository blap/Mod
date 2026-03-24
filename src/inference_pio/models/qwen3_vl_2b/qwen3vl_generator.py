#!/usr/bin/env python3
"""
Qwen3VLGenerator - Wrapper DEPRECATED para Inferencer.

DEPRECATED: Esta classe será removida na versão 2.0.
Use Inferencer diretamente.

Exemplo de migração:
    # Código antigo:
    generator = Qwen3VLGenerator("path/to/model")
    output = generator.generate("Hello", max_new_tokens=100)

    # Novo código:
    from inference_pio.models.qwen3_vl_2b import Inferencer
    inferencer = Inferencer("path/to/model")
    output = inferencer.generate("Hello", max_new_tokens=100)
"""

import warnings
from dataclasses import dataclass
from typing import List, Optional

# Importar Inferencer
from .inferencer import Inferencer


@dataclass
class GenerationConfig:
    """
    Configuração de geração (mantida para compatibilidade).

    DEPRECATED: Use InferencerConfig instead.

    Attributes:
        max_new_tokens: Máximo de tokens para geração (default: 512)
        temperature: Temperatura de sampling (default: 0.7)
        top_p: Top-p sampling (default: 0.9)
        top_k: Top-k sampling (default: 40)
        repetition_penalty: Penalidade de repetição (default: 1.1)
        do_sample: Usar sampling (default: True)
        seed: Seed para reproducibilidade (default: 42)
        add_bos: Adicionar token BOS (default: True)
        add_eos: Adicionar token EOS (default: False)
    """

    max_new_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 40
    repetition_penalty: float = 1.1
    do_sample: bool = True
    seed: int = 42
    add_bos: bool = True
    add_eos: bool = False


class Qwen3VLGenerator:
    """
    DEPRECATED: Usar Inferencer.

    Esta classe é um wrapper fino para Inferencer e será removida na versão 2.0.

    Migration example:
        # Old code:
        generator = Qwen3VLGenerator(model_path, device='auto', max_new_tokens=100)
        output = generator.generate("Hello", max_new_tokens=50)

        # New code:
        from inference_pio.models.qwen3_vl_2b import Inferencer
        inferencer = Inferencer(model_path, device='auto', max_new_tokens=100)
        output = inferencer.generate("Hello", max_new_tokens=50)

    Args:
        model_path: Caminho para o modelo (model.safetensors ou diretório)
        device: 'auto', 'cpu', ou 'cuda' (default: 'auto')
        max_new_tokens: Padrão para geração (default: 100)

    Raises:
        RuntimeError: Se DLLs obrigatórias faltarem
        FileNotFoundError: Se modelo não existir
    """

    def __init__(self, model_path: str, device: str = "auto", max_new_tokens: int = 100):
        """
        Inicializar Qwen3VLGenerator (wrapper para Inferencer).

        Args:
            model_path: Caminho para o modelo
            device: 'auto', 'cpu', ou 'cuda'
            max_new_tokens: Padrão para geração

        Raises:
            RuntimeError: Se DLLs obrigatórias faltarem
            FileNotFoundError: Se modelo não existir
        """
        # Emitir warning de depreciação
        warnings.warn(
            "Qwen3VLGenerator is deprecated. Use Inferencer from inference_pio.models.qwen3_vl_2b instead. "
            "This class will be removed in version 2.0.",
            DeprecationWarning,
            stacklevel=2,
        )

        # Delegar para Inferencer
        self._inferencer = Inferencer(
            model_path=model_path, device=device, max_new_tokens=max_new_tokens
        )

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
            temperature: Temperatura de sampling
            top_p: Top-p sampling
            top_k: Top-k sampling
            **kwargs: Argumentos adicionais

        Returns:
            Texto gerado
        """
        return self._inferencer.generate(
            text,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            **kwargs,
        )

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
        Gerar texto para múltiplos prompts em batch.

        Args:
            texts: Lista de prompts
            max_new_tokens: Máximo de tokens
            temperature: Temperatura
            top_p: Top-p
            top_k: Top-k
            **kwargs: Argumentos adicionais

        Returns:
            Lista de textos gerados
        """
        return self._inferencer.generate_batch(
            texts,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            **kwargs,
        )

    def encode(self, text: str, add_bos: bool = True, add_eos: bool = False) -> List[int]:
        """
        Codificar texto para token IDs.

        Args:
            text: Texto de entrada
            add_bos: Adicionar token BOS
            add_eos: Adicionar token EOS

        Returns:
            Lista de token IDs
        """
        return self._inferencer.encode(text, add_bos=add_bos, add_eos=add_eos)

    def decode(self, tokens: List[int]) -> str:
        """
        Decodificar token IDs para texto.

        Args:
            tokens: Lista de token IDs

        Returns:
            Texto decodificado
        """
        return self._inferencer.decode(tokens)

    def __getattr__(self, name):
        """
        Delegar atributos desconhecidos para _inferencer.

        Isso garante compatibilidade total com código existente que
        possa acessar atributos internos do Qwen3VLGenerator.

        Args:
            name: Nome do atributo

        Returns:
            Atributo do _inferencer

        Raises:
            AttributeError: Se atributo não existir
        """
        return getattr(self._inferencer, name)

    def __repr__(self) -> str:
        """Representação string do objeto."""
        return (
            f"Qwen3VLGenerator(\n"
            f"  model_path='{self._inferencer.model_path}',\n"
            f"  device='{self._inferencer.device}',\n"
            f"  max_new_tokens={self._inferencer.max_new_tokens},\n"
            f"  DEPRECATED: Use Inferencer directly\n"
            f")"
        )


# Manter __all__ para compatibilidade
__all__ = ["Qwen3VLGenerator"]
