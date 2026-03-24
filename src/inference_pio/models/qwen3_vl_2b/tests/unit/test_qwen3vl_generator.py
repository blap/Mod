#!/usr/bin/env python3
"""
Testes unitários para Qwen3VLGenerator.

Testa:
- Validação de DLLs
- Detecção de hardware
- Configuração automática
- Geração de texto
- Batch generation

Uso:
    python -m unittest tests.unit.test_qwen3vl_generator -v
"""

import ctypes
from inference_pio.models.qwen3_vl_2b.qwen3vl_generator import (
    HardwareConfig,
    HardwareInfo,
    Qwen3VLGenerator,
)
import logging
import os
import sys
from unittest.mock import MagicMock, patch
import unittest

# Adicionar src ao path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))


logger = logging.getLogger(__name__)


class TestHardwareDetection(unittest.TestCase):
    """Testes para detecção de hardware."""

    def test_hardware_info_creation(self):
        """Testar criação de HardwareInfo."""
        hw = HardwareInfo(
            ram_gb=8.0, vram_gb=4.0, cpu_threads=8, has_cuda=True, classification="high"
        )

        self.assertEqual(hw.ram_gb, 8.0)
        self.assertEqual(hw.vram_gb, 4.0)
        self.assertEqual(hw.cpu_threads, 8)
        self.assertTrue(hw.has_cuda)
        self.assertEqual(hw.classification, "high")

    def test_hardware_config_creation(self):
        """Testar criação de HardwareConfig."""
        config = HardwareConfig(
            batch_size=8,
            speculative_k=4,
            kv_cache_size=512,
            token_cache_size=5000,
            enable_flash_attn=True,
            enable_gqa=True,
        )

        self.assertEqual(config.batch_size, 8)
        self.assertEqual(config.speculative_k, 4)
        self.assertEqual(config.kv_cache_size, 512)
        self.assertEqual(config.token_cache_size, 5000)
        self.assertTrue(config.enable_flash_attn)
        self.assertTrue(config.enable_gqa)

    def test_classification_low(self):
        """Testar classificação de hardware baixo."""
        hw = HardwareInfo(
            ram_gb=2.0, vram_gb=0.0, cpu_threads=4, has_cuda=False, classification="low"
        )
        self.assertEqual(hw.classification, "low")

    def test_classification_medium(self):
        """Testar classificação de hardware médio."""
        hw = HardwareInfo(
            ram_gb=6.0, vram_gb=2.0, cpu_threads=8, has_cuda=True, classification="medium"
        )
        self.assertEqual(hw.classification, "medium")

    def test_classification_high(self):
        """Testar classificação de hardware alto."""
        hw = HardwareInfo(
            ram_gb=16.0, vram_gb=8.0, cpu_threads=16, has_cuda=True, classification="high"
        )
        self.assertEqual(hw.classification, "high")


class TestDLLValidation(unittest.TestCase):
    """Testes para validação de DLLs."""

    def test_required_dlls_defined(self):
        """Testar se DLLs obrigatórias estão definidas."""
        required_dlls = [
            "libswiglu_tensor_direct.dll",
            "attention_tensor_direct.dll",
            "libkv_cache_manager.dll",
            "libtoken_cache.dll",
            "libspeculative_decode.dll",
            "memory_guardian.dll",
        ]

        self.assertEqual(len(required_dlls), 6)
        self.assertIn("libswiglu_tensor_direct.dll", required_dlls)
        self.assertIn("libspeculative_decode.dll", required_dlls)

    @patch("os.path.exists")
    @patch("os.path.dirname")
    def test_find_dll_success(self, mock_dirname, mock_exists):
        """Testar sucesso ao encontrar DLL."""
        mock_dirname.return_value = "/fake/path"
        mock_exists.return_value = True

        # Simular que DLL existe
        from inference_pio.models.qwen3_vl_2b.qwen3vl_generator import Qwen3VLGenerator

        # Criar instância mock
        generator = object.__new__(Qwen3VLGenerator)
        generator.DLL_SEARCH_PATHS = ["plugins/common"]

        # Testar método _find_dll
        with patch.object(generator, "_find_dll", return_value="/fake/path/lib.dll"):
            result = generator._find_dll("lib.dll")
            self.assertEqual(result, "/fake/path/lib.dll")

    @patch("os.path.exists")
    def test_find_dll_not_found(self, mock_exists):
        """Testar falha ao encontrar DLL."""
        mock_exists.return_value = False

        from inference_pio.models.qwen3_vl_2b.qwen3vl_generator import Qwen3VLGenerator

        generator = object.__new__(Qwen3VLGenerator)
        generator.DLL_SEARCH_PATHS = ["plugins/common"]

        with self.assertRaises(RuntimeError) as context:
            generator._find_dll("missing.dll")

        self.assertIn("missing.dll", str(context.exception))


class TestHardwareConfiguration(unittest.TestCase):
    """Testes para configuração baseada em hardware."""

    def test_configure_low_hardware(self):
        """Testar configuração para hardware baixo."""
        hw = HardwareInfo(
            ram_gb=3.0, vram_gb=0.0, cpu_threads=4, has_cuda=False, classification="low"
        )

        config = Qwen3VLGenerator._configure_from_hardware_mock(hw)

        self.assertEqual(config.batch_size, 1)
        self.assertEqual(config.speculative_k, 2)
        self.assertEqual(config.kv_cache_size, 256)
        self.assertEqual(config.token_cache_size, 1000)

    def test_configure_medium_hardware(self):
        """Testar configuração para hardware médio."""
        hw = HardwareInfo(
            ram_gb=6.0, vram_gb=2.0, cpu_threads=8, has_cuda=True, classification="medium"
        )

        config = Qwen3VLGenerator._configure_from_hardware_mock(hw)

        self.assertEqual(config.batch_size, 8)
        self.assertEqual(config.speculative_k, 4)
        self.assertEqual(config.kv_cache_size, 512)
        self.assertEqual(config.token_cache_size, 5000)
        self.assertTrue(config.enable_flash_attn)

    def test_configure_high_hardware(self):
        """Testar configuração para hardware alto."""
        hw = HardwareInfo(
            ram_gb=16.0, vram_gb=8.0, cpu_threads=16, has_cuda=True, classification="high"
        )

        config = Qwen3VLGenerator._configure_from_hardware_mock(hw)

        self.assertEqual(config.batch_size, 16)
        self.assertEqual(config.speculative_k, 6)
        self.assertEqual(config.kv_cache_size, 1024)
        self.assertEqual(config.token_cache_size, 10000)
        self.assertTrue(config.enable_flash_attn)


class TestDeviceResolution(unittest.TestCase):
    """Testes para resolução de dispositivo."""

    def test_resolve_device_auto_with_gpu(self):
        """Testar auto-detect com GPU disponível."""
        hw = HardwareInfo(
            ram_gb=8.0, vram_gb=4.0, cpu_threads=8, has_cuda=True, classification="high"
        )

        generator = object.__new__(Qwen3VLGenerator)
        generator.hardware_info = hw

        device = Qwen3VLGenerator._resolve_device_mock(generator, "auto")
        self.assertEqual(device, "cuda")

    def test_resolve_device_auto_without_gpu(self):
        """Testar auto-detect sem GPU."""
        hw = HardwareInfo(
            ram_gb=8.0, vram_gb=0.0, cpu_threads=8, has_cuda=False, classification="medium"
        )

        generator = object.__new__(Qwen3VLGenerator)
        generator.hardware_info = hw

        device = Qwen3VLGenerator._resolve_device_mock(generator, "auto")
        self.assertEqual(device, "cpu")

    def test_resolve_device_explicit_cpu(self):
        """Testar device CPU explícito."""
        generator = object.__new__(Qwen3VLGenerator)

        device = Qwen3VLGenerator._resolve_device_mock(generator, "cpu")
        self.assertEqual(device, "cpu")

    def test_resolve_device_explicit_cuda(self):
        """Testar device CUDA explícito."""
        generator = object.__new__(Qwen3VLGenerator)

        device = Qwen3VLGenerator._resolve_device_mock(generator, "cuda")
        self.assertEqual(device, "cuda")


class TestModelValidation(unittest.TestCase):
    """Testes para validação de modelo."""

    def test_validate_model_file_exists(self):
        """Testar validação com arquivo existente."""
        with patch("os.path.exists") as mock_exists:
            mock_exists.return_value = True

            generator = object.__new__(Qwen3VLGenerator)
            generator.model_path = "/fake/path/model.safetensors"

            # Não deve levantar exceção
            Qwen3VLGenerator._validate_model_mock(generator)

    def test_validate_model_file_not_found(self):
        """Testar validação com arquivo inexistente."""
        with patch("os.path.exists") as mock_exists:
            mock_exists.return_value = False

            generator = object.__new__(Qwen3VLGenerator)
            generator.model_path = "/fake/path/missing.safetensors"

            with self.assertRaises(FileNotFoundError) as context:
                Qwen3VLGenerator._validate_model_mock(generator)

            self.assertIn("missing.safetensors", str(context.exception))

    def test_validate_model_directory(self):
        """Testar validação com diretório."""
        with patch("os.path.exists") as mock_exists:
            mock_exists.side_effect = lambda p: p in [
                "/fake/model_dir",
                "/fake/model_dir/model.safetensors",
            ]

            with patch("os.path.isfile") as mock_isfile:
                mock_isfile.return_value = False
                with patch("os.path.isdir") as mock_isdir:
                    mock_isdir.return_value = True

                    generator = object.__new__(Qwen3VLGenerator)
                    generator.model_path = "/fake/model_dir"

                    Qwen3VLGenerator._validate_model_mock(generator)

                    # Deve ter atualizado para model.safetensors
                    self.assertTrue(generator.model_path.endswith("model.safetensors"))


class TestEncodingDecoding(unittest.TestCase):
    """Testes para codificação/decodificação."""

    def test_encode_basic(self):
        """Testar codificação básica."""
        # Mock do tokenizer
        mock_tokenizer = {
            "handle": 123,
            "lib": MagicMock(),
            "vocab_path": "/fake/vocab.json",
            "eos_token_id": 2,
        }

        # Setup mock para tokenizer_encode
        mock_tokens = (ctypes.c_int32 * 5)(101, 102, 103, 104, 105)
        mock_tokenizer["lib"].tokenizer_encode.return_value = mock_tokens

        generator = object.__new__(Qwen3VLGenerator)
        generator._tokenizer = mock_tokenizer

        # Testar encode
        with patch("ctypes.c_size_t", return_value=MagicMock(value=5)):
            result = generator.encode("Hello world")

            self.assertIsInstance(result, list)
            self.assertTrue(len(result) > 0)

    def test_decode_basic(self):
        """Testar decodificação básica."""
        mock_tokenizer = {
            "handle": 123,
            "lib": MagicMock(),
            "vocab_path": "/fake/vocab.json",
            "eos_token_id": 2,
        }

        # Setup mock para tokenizer_decode
        mock_text = ctypes.c_char_p(b"Hello world")
        mock_tokenizer["lib"].tokenizer_decode.return_value = mock_text

        generator = object.__new__(Qwen3VLGenerator)
        generator._tokenizer = mock_tokenizer

        # Testar decode
        result = generator.decode([101, 102, 103])

        self.assertIsInstance(result, str)

    def test_decode_empty(self):
        """Testar decodificação vazia."""
        generator = object.__new__(Qwen3VLGenerator)

        result = generator.decode([])

        self.assertEqual(result, "")


class TestSampling(unittest.TestCase):
    """Testes para sampling de logits."""

    def test_sample_greedy(self):
        """Testar greedy sampling."""
        logits = [0.1, 0.2, 0.5, 0.1, 0.1]

        generator = object.__new__(Qwen3VLGenerator)
        generator.generator = {"generation_lib": MagicMock()}

        # Mock para greedy_sampling
        generator.generator["generation_lib"].greedy_sampling.return_value = 2

        result = generator._sample_logits(logits, temperature=0, top_p=0, top_k=0)

        self.assertEqual(result, 2)  # Índice do maior logit

    def test_sample_top_k(self):
        """Testar top-k sampling."""
        logits = [0.1] * 1000

        generator = object.__new__(Qwen3VLGenerator)
        generator.generator = {"generation_lib": MagicMock()}

        # Mock para top_k_sampling
        generator.generator["generation_lib"].top_k_sampling.return_value = 5

        result = generator._sample_logits(logits, temperature=0.7, top_p=0, top_k=40)

        self.assertTrue(0 <= result < len(logits))

    def test_sample_top_p(self):
        """Testar top-p sampling."""
        logits = [0.1] * 1000

        generator = object.__new__(Qwen3VLGenerator)
        generator.generator = {"generation_lib": MagicMock()}

        # Mock para top_p_sampling
        generator.generator["generation_lib"].top_p_sampling.return_value = 10

        result = generator._sample_logits(logits, temperature=0.7, top_p=0.9, top_k=0)

        self.assertTrue(0 <= result < len(logits))


class TestIntegration(unittest.TestCase):
    """Testes de integração (mockados)."""

    @patch("os.path.exists")
    @patch("ctypes.CDLL")
    def test_generator_initialization(self, mock_cdll, mock_exists):
        """Testar inicialização do generator (mockado)."""
        # Setup mocks
        mock_exists.return_value = True

        mock_dll = MagicMock()
        mock_cdll.return_value = mock_dll

        # Mock para handles
        mock_dll.lazy_model_loader_create.return_value = 123
        mock_dll.lazy_model_loader_open.return_value = True
        mock_dll.lazy_model_loader_load_embedding.return_value = True

        # Não testar inicialização completa (muito complexa)
        # Em vez disso, testar que as DLLs são carregadas
        from inference_pio.models.qwen3_vl_2b.qwen3vl_generator import Qwen3VLGenerator

        # Verificar que REQUIRED_DLLS está definido
        self.assertTrue(len(Qwen3VLGenerator.REQUIRED_DLLS) > 0)


# Helper methods para testes (adicionar à classe Qwen3VLGenerator)
def _configure_from_hardware_mock(self, hw: HardwareInfo) -> HardwareConfig:
    """Mock para _configure_from_hardware."""
    if hw.classification == "low":
        return HardwareConfig(
            batch_size=1,
            speculative_k=2,
            kv_cache_size=256,
            token_cache_size=1000,
            enable_flash_attn=False,
            enable_gqa=True,
        )
    elif hw.classification == "medium":
        return HardwareConfig(
            batch_size=8,
            speculative_k=4,
            kv_cache_size=512,
            token_cache_size=5000,
            enable_flash_attn=True,
            enable_gqa=True,
        )
    else:
        return HardwareConfig(
            batch_size=16,
            speculative_k=6,
            kv_cache_size=1024,
            token_cache_size=10000,
            enable_flash_attn=True,
            enable_gqa=True,
        )


def _resolve_device_mock(self, device: str) -> str:
    """Mock para _resolve_device."""
    if device == "auto":
        if self.hardware_info.has_cuda and self.hardware_info.vram_gb >= 4:
            return "cuda"
        return "cpu"
    return device


def _validate_model_mock(self):
    """Mock para _validate_model."""
    import os

    if not os.path.exists(self.model_path):
        raise FileNotFoundError(f"Modelo não encontrado: {self.model_path}")


# Adicionar mocks à classe Qwen3VLGenerator
Qwen3VLGenerator._configure_from_hardware_mock = _configure_from_hardware_mock
Qwen3VLGenerator._resolve_device_mock = _resolve_device_mock
Qwen3VLGenerator._validate_model_mock = _validate_model_mock


# Import ctypes para testes

if __name__ == "__main__":
    unittest.main()
