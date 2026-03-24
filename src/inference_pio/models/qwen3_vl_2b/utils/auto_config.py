#!/usr/bin/env python3
"""
AutoConfig - Auto-configuração de otimizações baseada em hardware.

Uso:
    from inference_pio.models.qwen3_vl_2b.utils.auto_config import AutoConfig

    config = AutoConfig.configure_for_hardware()
    inferencer = Inferencer(model_path="...", config=config)
"""

import logging
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class InferencerConfig:
    """
    Configuração completa do Inferencer com todas otimizações.

    Attributes:
        # Geração
        max_new_tokens: Máximo de tokens para geração
        temperature: Temperatura de sampling
        top_p: Top-p sampling
        top_k: Top-k sampling

        # Otimizações
        use_flash_attention: Habilitar FlashAttention
        use_cpp_ops: Habilitar C++ operations
        use_kv_cache: Habilitar KV cache
        use_token_cache: Habilitar token cache
        use_speculative_decoding: Habilitar speculative decoding
        use_continuous_batching: Habilitar continuous batching

        # Hardware
        max_batch_size: Batch size máximo
        speculative_k: Tokens especulativos por passo
        kv_cache_size: Tamanho do KV cache (seq_len)
        token_cache_size: Tamanho do token cache (entries)

        # GPU
        gpu_layers: Camadas na GPU (0 = todas CPU)
        cpu_layers: Camadas na CPU (0 = todas GPU)

        # Memory Monitoring
        monitor_memory: Habilitar monitoramento de memória durante geração
        memory_monitor_interval: Intervalo de monitoramento em tokens
    """

    # Geração
    max_new_tokens: int = 100
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 40

    # Otimizações
    use_flash_attention: bool = True
    use_cpp_ops: bool = True
    use_kv_cache: bool = True
    use_token_cache: bool = True
    use_speculative_decoding: bool = False
    use_continuous_batching: bool = True

    # Hardware
    max_batch_size: int = 8
    speculative_k: int = 4
    kv_cache_size: int = 512
    token_cache_size: int = 5000

    # GPU
    gpu_layers: int = 28
    cpu_layers: int = 0

    # Memory Monitoring
    monitor_memory: bool = True
    memory_monitor_interval: int = 5


class AutoConfig:
    """Auto-configuração baseada em hardware."""

    @staticmethod
    def _detect_hardware() -> dict:
        """Detectar hardware disponível."""
        hardware = {
            'cuda_available': False,
            'flash_attention_available': False,
            'vram_mb': 0,
            'ram_gb': 0,
            'cpu_count': 0,
        }

        try:
            from inference_pio.plugins.cuda.plugin import CUDAPlugin
            cuda = CUDAPlugin()
            if cuda.initialize():
                info = cuda.get_device_info()
                hardware['cuda_available'] = True
                hardware['vram_mb'] = info.get('vram_mb', 0)
        except Exception:
            pass

        try:
            from inference_pio.plugins.flash_attention.plugin import FlashAttentionPlugin
            fa = FlashAttentionPlugin()
            if fa.initialize():
                hardware['flash_attention_available'] = True
        except Exception:
            pass

        try:
            import psutil
            hardware['ram_gb'] = psutil.virtual_memory().total / (1024 ** 3)
        except Exception:
            hardware['ram_gb'] = 8

        try:
            import os
            hardware['cpu_count'] = os.cpu_count() or 4
        except Exception:
            hardware['cpu_count'] = 4

        return hardware

    @staticmethod
    def configure_for_hardware() -> InferencerConfig:
        """
        Auto-configurar otimizações baseado em hardware.

        Returns:
            InferencerConfig configurado para hardware atual
        """
        hardware = AutoConfig._detect_hardware()

        config = InferencerConfig()

        config.use_flash_attention = hardware['flash_attention_available']

        config.use_cpp_ops = True

        config.use_kv_cache = True
        config.use_token_cache = True

        config.use_speculative_decoding = False

        config.use_continuous_batching = hardware['ram_gb'] >= 4

        if hardware['cuda_available']:
            vram = hardware['vram_mb']

            if vram < 2048:
                config.max_batch_size = 1
                config.speculative_k = 2
                config.kv_cache_size = 256
                config.gpu_layers = 12
                config.cpu_layers = 16
                logger.info(f"Configurado para GPU low-end ({vram}MB VRAM)")

            elif vram < 4096:
                config.max_batch_size = 4
                config.speculative_k = 4
                config.kv_cache_size = 512
                config.gpu_layers = 20
                config.cpu_layers = 8
                logger.info(f"Configurado para GPU mid-range ({vram}MB VRAM)")

            else:
                config.max_batch_size = 16
                config.speculative_k = 6
                config.kv_cache_size = 1024
                config.gpu_layers = 28
                config.cpu_layers = 0
                logger.info(f"Configurado para GPU high-end ({vram}MB VRAM)")
        else:
            config.max_batch_size = 4
            config.speculative_k = 2
            config.gpu_layers = 0
            config.cpu_layers = 28
            logger.info("Configurado para CPU only")

        logger.info(f"AutoConfig: FA={config.use_flash_attention}, "
                   f"CPP={config.use_cpp_ops}, KV={config.use_kv_cache}, "
                   f"TC={config.use_token_cache}")

        return config

    @staticmethod
    def configure_for_low_end() -> InferencerConfig:
        """Configuração conservadora para hardware <4GB."""
        config = InferencerConfig(
            max_new_tokens=50,
            max_batch_size=1,
            speculative_k=2,
            kv_cache_size=256,
            token_cache_size=1000,
            use_flash_attention=False,
            use_speculative_decoding=False,
            use_continuous_batching=False,
            gpu_layers=0,
            cpu_layers=28,
        )
        logger.info("Configuração low-end aplicada")
        return config

    @staticmethod
    def configure_for_high_end() -> InferencerConfig:
        """Configuração agressiva para hardware 8GB+."""
        config = InferencerConfig(
            max_new_tokens=200,
            max_batch_size=16,
            speculative_k=6,
            kv_cache_size=1024,
            token_cache_size=10000,
            use_flash_attention=True,
            use_cpp_ops=True,
            use_kv_cache=True,
            use_token_cache=True,
            use_speculative_decoding=True,
            use_continuous_batching=True,
            gpu_layers=28,
            cpu_layers=0,
        )
        logger.info("Configuração high-end aplicada")
        return config
