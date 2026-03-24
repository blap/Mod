"""
Testes para Wrappers Python - Flash Attention Pascal

Testa os wrappers Python para as DLLs de Flash Attention e emulação
para arquitetura Pascal (sm_61).
"""

import pytest
import sys
from pathlib import Path

# Adicionar src ao path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from inference_pio.plugins.flash_attention import (
    flash_attention_pascal,
    FlashAttentionPascal,
    TmaEmulator,
    WgmmaEmulator,
    PipelineEmulator,
)


class TestFlashAttentionPascalWrapper:
    """Testes para FlashAttentionPascal."""

    def test_import(self):
        """Testar import do wrapper."""
        assert flash_attention_pascal is not None

    def test_class_instantiation(self):
        """Testar instanciação da classe."""
        fa = FlashAttentionPascal()
        assert isinstance(fa, FlashAttentionPascal)

    def test_is_available(self):
        """Testar método is_available."""
        result = flash_attention_pascal.is_available()
        assert isinstance(result, bool)

    def test_is_optimized_available(self):
        """Testar método is_optimized_available."""
        result = flash_attention_pascal.is_optimized_available()
        assert isinstance(result, bool)

    def test_forward_signature(self):
        """Testar assinatura do método forward."""
        # Testar que o método existe e tem os parâmetros corretos
        import inspect
        sig = inspect.signature(flash_attention_pascal.forward)
        params = list(sig.parameters.keys())

        expected_params = [
            "q_ptr", "k_ptr", "v_ptr", "o_ptr",
            "batch_size", "num_heads", "seq_len", "head_dim",
            "scale", "use_optimized"
        ]

        assert params == expected_params

    def test_forward_returns_int_when_dll_not_available(self):
        """Testar que forward retorna -1 quando DLL não disponível."""
        # Com ponteiros nulos, deve retornar -1
        result = flash_attention_pascal.forward(
            q_ptr=0, k_ptr=0, v_ptr=0, o_ptr=0,
            batch_size=32, num_heads=8, seq_len=512, head_dim=64,
            scale=0.125, use_optimized=True
        )
        assert result == -1


class TestTmaEmulatorWrapper:
    """Testes para TmaEmulator."""

    def test_import(self):
        """Testar import do wrapper."""
        assert TmaEmulator is not None

    def test_class_instantiation(self):
        """Testar instanciação da classe."""
        tma = TmaEmulator()
        assert isinstance(tma, TmaEmulator)

    def test_is_available(self):
        """Testar método is_available."""
        tma = TmaEmulator()
        result = tma.is_available()
        assert isinstance(result, bool)

    def test_init_method_exists(self):
        """Testar que método init existe."""
        tma = TmaEmulator()
        assert hasattr(tma, "init")
        assert callable(tma.init)

    def test_load_async_method_exists(self):
        """Testar que método load_async existe."""
        tma = TmaEmulator()
        assert hasattr(tma, "load_async")
        assert callable(tma.load_async)

    def test_store_async_method_exists(self):
        """Testar que método store_async existe."""
        tma = TmaEmulator()
        assert hasattr(tma, "store_async")
        assert callable(tma.store_async)

    def test_load_async_returns_int_when_dll_not_available(self):
        """Testar que load_async retorna -1 quando DLL não disponível."""
        tma = TmaEmulator()
        result = tma.load_async(
            gmem_ptr=0, smem_ptr=0,
            tile_m=64, tile_n=64, elem_size=16
        )
        assert result == -1


class TestWgmmaEmulatorWrapper:
    """Testes para WgmmaEmulator."""

    def test_import(self):
        """Testar import do wrapper."""
        assert WgmmaEmulator is not None

    def test_class_instantiation(self):
        """Testar instanciação da classe."""
        wgmma = WgmmaEmulator()
        assert isinstance(wgmma, WgmmaEmulator)

    def test_is_available(self):
        """Testar método is_available."""
        wgmma = WgmmaEmulator()
        result = wgmma.is_available()
        assert isinstance(result, bool)

    def test_init_method_exists(self):
        """Testar que método init existe."""
        wgmma = WgmmaEmulator()
        assert hasattr(wgmma, "init")
        assert callable(wgmma.init)

    def test_mma_sync_method_exists(self):
        """Testar que método mma_sync existe."""
        wgmma = WgmmaEmulator()
        assert hasattr(wgmma, "mma_sync")
        assert callable(wgmma.mma_sync)

    def test_init_returns_int_when_dll_not_available(self):
        """Testar que init retorna -1 quando DLL não disponível."""
        wgmma = WgmmaEmulator()
        result = wgmma.init(
            sA_ptr=0, sB_ptr=0, sC_ptr=0,
            m=64, n=64, k=64
        )
        assert result == -1

    def test_mma_sync_returns_int_when_dll_not_available(self):
        """Testar que mma_sync retorna -1 quando DLL não disponível."""
        wgmma = WgmmaEmulator()
        result = wgmma.mma_sync(
            a_offset=0, b_offset=0, c_offset=0, d_offset=0
        )
        assert result == -1


class TestPipelineEmulatorWrapper:
    """Testes para PipelineEmulator."""

    def test_import(self):
        """Testar import do wrapper."""
        assert PipelineEmulator is not None

    def test_class_instantiation(self):
        """Testar instanciação da classe."""
        pipeline = PipelineEmulator()
        assert isinstance(pipeline, PipelineEmulator)

    def test_class_instantiation_with_num_stages(self):
        """Testar instanciação com número de estágios."""
        pipeline = PipelineEmulator(num_stages=4)
        assert pipeline.num_stages == 4

    def test_is_available(self):
        """Testar método is_available."""
        pipeline = PipelineEmulator()
        result = pipeline.is_available()
        assert isinstance(result, bool)

    def test_init_method_exists(self):
        """Testar que método init existe."""
        pipeline = PipelineEmulator()
        assert hasattr(pipeline, "init")
        assert callable(pipeline.init)

    def test_producer_acquire_method_exists(self):
        """Testar que método producer_acquire existe."""
        pipeline = PipelineEmulator()
        assert hasattr(pipeline, "producer_acquire")
        assert callable(pipeline.producer_acquire)

    def test_producer_commit_method_exists(self):
        """Testar que método producer_commit existe."""
        pipeline = PipelineEmulator()
        assert hasattr(pipeline, "producer_commit")
        assert callable(pipeline.producer_commit)

    def test_consumer_wait_method_exists(self):
        """Testar que método consumer_wait existe."""
        pipeline = PipelineEmulator()
        assert hasattr(pipeline, "consumer_wait")
        assert callable(pipeline.consumer_wait)

    def test_consumer_release_method_exists(self):
        """Testar que método consumer_release existe."""
        pipeline = PipelineEmulator()
        assert hasattr(pipeline, "consumer_release")
        assert callable(pipeline.consumer_release)

    def test_init_returns_int_when_dll_not_available(self):
        """Testar que init retorna -1 quando DLL não disponível."""
        pipeline = PipelineEmulator()
        result = pipeline.init()
        assert result == -1

    def test_producer_acquire_returns_int_when_dll_not_available(self):
        """Testar que producer_acquire retorna -1 quando DLL não disponível."""
        pipeline = PipelineEmulator()
        result = pipeline.producer_acquire()
        assert result == -1

    def test_producer_commit_returns_int_when_dll_not_available(self):
        """Testar que producer_commit retorna -1 quando DLL não disponível."""
        pipeline = PipelineEmulator()
        result = pipeline.producer_commit()
        assert result == -1

    def test_consumer_wait_returns_int_when_dll_not_available(self):
        """Testar que consumer_wait retorna -1 quando DLL não disponível."""
        pipeline = PipelineEmulator()
        result = pipeline.consumer_wait(stage=0)
        assert result == -1

    def test_consumer_release_returns_int_when_dll_not_available(self):
        """Testar que consumer_release retorna -1 quando DLL não disponível."""
        pipeline = PipelineEmulator()
        result = pipeline.consumer_release(stage=0)
        assert result == -1


class TestModuleExports:
    """Testar exports do módulo."""

    def test_flash_attention_pascal_wrapper_export(self):
        """Testar export do flash_attention_pascal_wrapper."""
        from inference_pio.plugins.flash_attention import flash_attention_pascal_wrapper
        assert flash_attention_pascal_wrapper is not None

    def test_tma_emulation_wrapper_export(self):
        """Testar export do tma_emulation_wrapper."""
        from inference_pio.plugins.flash_attention import tma_emulation_wrapper
        assert tma_emulation_wrapper is not None

    def test_wgmma_emulation_wrapper_export(self):
        """Testar export do wgmma_emulation_wrapper."""
        from inference_pio.plugins.flash_attention import wgmma_emulation_wrapper
        assert wgmma_emulation_wrapper is not None

    def test_pipeline_emulation_wrapper_export(self):
        """Testar export do pipeline_emulation_wrapper."""
        from inference_pio.plugins.flash_attention import pipeline_emulation_wrapper
        assert pipeline_emulation_wrapper is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
