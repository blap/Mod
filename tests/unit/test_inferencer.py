#!/usr/bin/env python3
"""
Testes unitários para a classe Inferencer.

Estes testes validam o comportamento da classe Inferencer de forma isolada,
usando mocks quando necessário para testar cada componente individualmente.

Usage:
    python -m unittest tests.unit.test_inferencer -v
"""

import unittest
from unittest.mock import Mock, patch, MagicMock, call
import ctypes
import sys
import os

# Adicionar src ao path para imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))

from inference_pio.models.qwen3_vl_2b.inferencer import Inferencer, InferencerConfig
from inference_pio.models.qwen3_vl_2b.utils.hardware_detector import HardwareInfo, HardwareConfig
from inference_pio.models.qwen3_vl_2b.utils.dll_manager import DLLManager
from inference_pio.models.qwen3_vl_2b.utils.memory_manager import MemoryManager


class TestInferencerInit(unittest.TestCase):
    """Testes para inicialização do Inferencer."""

    @patch('inference_pio.models.qwen3_vl_2b.inferencer.DLLManager')
    @patch('inference_pio.models.qwen3_vl_2b.inferencer.HardwareDetector')
    @patch('inference_pio.models.qwen3_vl_2b.inferencer.MemoryManager')
    @patch('inference_pio.models.qwen3_vl_2b.inferencer.GPUBackend')
    @patch('inference_pio.models.qwen3_vl_2b.inferencer.Qwen3VLTokenizer')
    def test_init_validates_dlls(
        self, mock_tokenizer_cls, mock_gpu_backend_cls, mock_memory_cls, mock_hardware_cls, mock_dll_cls
    ):
        """Testar que __init__ valida DLLs obrigatórias."""
        # Setup mocks
        mock_dll_manager = Mock(spec=DLLManager)
        mock_dll_manager.REQUIRED_DLLS = ['test.dll']
        mock_dll_cls.return_value = mock_dll_manager

        mock_hardware_detector = Mock()
        mock_hardware_detector.detect.return_value = HardwareInfo(
            ram_gb=8.0,
            vram_gb=0.0,
            cpu_threads=8,
            has_cuda=False,
            classification='medium'
        )
        mock_hardware_detector.get_recommended_config.return_value = HardwareConfig(
            batch_size=8,
            speculative_k=4,
            kv_cache_size=512,
            token_cache_size=5000,
            enable_flash_attn=True,
            enable_gqa=True
        )
        mock_hardware_cls.return_value = mock_hardware_detector

        mock_memory_manager = Mock(spec=MemoryManager)
        mock_memory_cls.return_value = mock_memory_manager

        mock_tokenizer = Mock()
        mock_tokenizer_cls.return_value = mock_tokenizer

        # Criar Inferencer (com model_path mockado)
        with patch.object(Inferencer, '_load_model', return_value={'loader': Mock(), 'handle': Mock()}):
            with patch.object(Inferencer, '_load_tokenizer', return_value=mock_tokenizer):
                inferencer = Inferencer(
                    model_path="path/to/model.safetensors",
                    device='cpu'
                )

        # Verificar que DLLManager foi instanciado
        mock_dll_cls.assert_called_once()

        # Verificar que validate_required_dlls foi chamado
        mock_dll_manager.validate_required_dlls.assert_called_once()

    @patch('inference_pio.models.qwen3_vl_2b.inferencer.DLLManager')
    @patch('inference_pio.models.qwen3_vl_2b.inferencer.HardwareDetector')
    @patch('inference_pio.models.qwen3_vl_2b.inferencer.MemoryManager')
    @patch('inference_pio.models.qwen3_vl_2b.inferencer.GPUBackend')
    @patch('inference_pio.models.qwen3_vl_2b.inferencer.Qwen3VLTokenizer')
    def test_init_detects_hardware(
        self, mock_tokenizer_cls, mock_gpu_backend_cls, mock_memory_cls, mock_hardware_cls, mock_dll_cls
    ):
        """Testar que __init__ detecta hardware."""
        # Setup mocks
        mock_dll_manager = Mock(spec=DLLManager)
        mock_dll_manager.REQUIRED_DLLS = ['test.dll']
        mock_dll_cls.return_value = mock_dll_manager

        mock_hardware_detector = Mock()
        mock_hardware_detector.detect.return_value = HardwareInfo(
            ram_gb=16.0,
            vram_gb=4.0,
            cpu_threads=16,
            has_cuda=True,
            classification='high'
        )
        mock_hardware_detector.get_recommended_config.return_value = HardwareConfig(
            batch_size=16,
            speculative_k=6,
            kv_cache_size=1024,
            token_cache_size=10000,
            enable_flash_attn=True,
            enable_gqa=True
        )
        mock_hardware_cls.return_value = mock_hardware_detector

        mock_memory_manager = Mock(spec=MemoryManager)
        mock_memory_cls.return_value = mock_memory_manager

        mock_tokenizer = Mock()
        mock_tokenizer_cls.return_value = mock_tokenizer

        # Criar Inferencer
        with patch.object(Inferencer, '_load_model', return_value={'loader': Mock(), 'handle': Mock()}):
            with patch.object(Inferencer, '_load_tokenizer', return_value=mock_tokenizer):
                inferencer = Inferencer(
                    model_path="path/to/model.safetensors",
                    device='auto'
                )

        # Verificar que HardwareDetector foi instanciado
        mock_hardware_cls.assert_called_once()

        # Verificar que detect() foi chamado
        mock_hardware_detector.detect.assert_called_once()

        # Verificar que hardware_info foi armazenado
        self.assertEqual(inferencer.hardware_info.ram_gb, 16.0)
        self.assertEqual(inferencer.hardware_info.vram_gb, 4.0)
        self.assertTrue(inferencer.hardware_info.has_cuda)

    @patch('inference_pio.models.qwen3_vl_2b.inferencer.DLLManager')
    @patch('inference_pio.models.qwen3_vl_2b.inferencer.HardwareDetector')
    @patch('inference_pio.models.qwen3_vl_2b.inferencer.MemoryManager')
    @patch('inference_pio.models.qwen3_vl_2b.inferencer.GPUBackend')
    @patch('inference_pio.models.qwen3_vl_2b.inferencer.Qwen3VLTokenizer')
    def test_init_resolves_device_auto(
        self, mock_tokenizer_cls, mock_gpu_backend_cls, mock_memory_cls, mock_hardware_cls, mock_dll_cls
    ):
        """Testar que _resolve_device funciona com 'auto'."""
        # Setup mocks
        mock_dll_manager = Mock(spec=DLLManager)
        mock_dll_manager.REQUIRED_DLLS = ['test.dll']
        mock_dll_cls.return_value = mock_dll_manager

        mock_hardware_detector = Mock()
        mock_hardware_detector.detect.return_value = HardwareInfo(
            ram_gb=8.0,
            vram_gb=2.0,
            cpu_threads=8,
            has_cuda=True,
            classification='medium'
        )
        mock_hardware_detector.get_recommended_config.return_value = HardwareConfig(
            batch_size=8,
            speculative_k=4,
            kv_cache_size=512,
            token_cache_size=5000,
            enable_flash_attn=True,
            enable_gqa=True
        )
        mock_hardware_cls.return_value = mock_hardware_detector

        mock_memory_manager = Mock(spec=MemoryManager)
        mock_memory_cls.return_value = mock_memory_manager

        mock_tokenizer = Mock()
        mock_tokenizer_cls.return_value = mock_tokenizer

        # Criar Inferencer com device='auto' e CUDA disponível
        with patch.object(Inferencer, '_load_model', return_value={'loader': Mock(), 'handle': Mock()}):
            with patch.object(Inferencer, '_load_tokenizer', return_value=mock_tokenizer):
                inferencer = Inferencer(
                    model_path="path/to/model.safetensors",
                    device='auto'
                )

        # Verificar que device foi resolvido para 'cuda' (tem CUDA e VRAM >= 2GB)
        self.assertEqual(inferencer.device, 'cuda')

    @patch('inference_pio.models.qwen3_vl_2b.inferencer.DLLManager')
    @patch('inference_pio.models.qwen3_vl_2b.inferencer.HardwareDetector')
    @patch('inference_pio.models.qwen3_vl_2b.inferencer.MemoryManager')
    @patch('inference_pio.models.qwen3_vl_2b.inferencer.GPUBackend')
    @patch('inference_pio.models.qwen3_vl_2b.inferencer.Qwen3VLTokenizer')
    def test_init_resolves_device_cpu(
        self, mock_tokenizer_cls, mock_gpu_backend_cls, mock_memory_cls, mock_hardware_cls, mock_dll_cls
    ):
        """Testar que _resolve_device funciona com 'cpu'."""
        # Setup mocks
        mock_dll_manager = Mock(spec=DLLManager)
        mock_dll_manager.REQUIRED_DLLS = ['test.dll']
        mock_dll_cls.return_value = mock_dll_manager

        mock_hardware_detector = Mock()
        mock_hardware_detector.detect.return_value = HardwareInfo(
            ram_gb=8.0,
            vram_gb=2.0,
            cpu_threads=8,
            has_cuda=True,
            classification='medium'
        )
        mock_hardware_detector.get_recommended_config.return_value = HardwareConfig(
            batch_size=8,
            speculative_k=4,
            kv_cache_size=512,
            token_cache_size=5000,
            enable_flash_attn=True,
            enable_gqa=True
        )
        mock_hardware_cls.return_value = mock_hardware_detector

        mock_memory_manager = Mock(spec=MemoryManager)
        mock_memory_cls.return_value = mock_memory_manager

        mock_tokenizer = Mock()
        mock_tokenizer_cls.return_value = mock_tokenizer

        # Criar Inferencer com device='cpu' (forçar CPU mesmo com CUDA)
        with patch.object(Inferencer, '_load_model', return_value={'loader': Mock(), 'handle': Mock()}):
            with patch.object(Inferencer, '_load_tokenizer', return_value=mock_tokenizer):
                inferencer = Inferencer(
                    model_path="path/to/model.safetensors",
                    device='cpu'
                )

        # Verificar que device foi resolvido para 'cpu'
        self.assertEqual(inferencer.device, 'cpu')

    @patch('inference_pio.models.qwen3_vl_2b.inferencer.DLLManager')
    @patch('inference_pio.models.qwen3_vl_2b.inferencer.HardwareDetector')
    @patch('inference_pio.models.qwen3_vl_2b.inferencer.MemoryManager')
    @patch('inference_pio.models.qwen3_vl_2b.inferencer.GPUBackend')
    @patch('inference_pio.models.qwen3_vl_2b.inferencer.Qwen3VLTokenizer')
    def test_init_resolves_device_cuda(
        self, mock_tokenizer_cls, mock_gpu_backend_cls, mock_memory_cls, mock_hardware_cls, mock_dll_cls
    ):
        """Testar que _resolve_device funciona com 'cuda'."""
        # Setup mocks
        mock_dll_manager = Mock(spec=DLLManager)
        mock_dll_manager.REQUIRED_DLLS = ['test.dll']
        mock_dll_cls.return_value = mock_dll_manager

        mock_hardware_detector = Mock()
        mock_hardware_detector.detect.return_value = HardwareInfo(
            ram_gb=8.0,
            vram_gb=2.0,
            cpu_threads=8,
            has_cuda=True,
            classification='medium'
        )
        mock_hardware_detector.get_recommended_config.return_value = HardwareConfig(
            batch_size=8,
            speculative_k=4,
            kv_cache_size=512,
            token_cache_size=5000,
            enable_flash_attn=True,
            enable_gqa=True
        )
        mock_hardware_cls.return_value = mock_hardware_detector

        mock_memory_manager = Mock(spec=MemoryManager)
        mock_memory_cls.return_value = mock_memory_manager

        mock_tokenizer = Mock()
        mock_tokenizer_cls.return_value = mock_tokenizer

        # Criar Inferencer com device='cuda'
        with patch.object(Inferencer, '_load_model', return_value={'loader': Mock(), 'handle': Mock()}):
            with patch.object(Inferencer, '_load_tokenizer', return_value=mock_tokenizer):
                inferencer = Inferencer(
                    model_path="path/to/model.safetensors",
                    device='cuda'
                )

        # Verificar que device foi resolvido para 'cuda'
        self.assertEqual(inferencer.device, 'cuda')

    @patch('inference_pio.models.qwen3_vl_2b.inferencer.DLLManager')
    @patch('inference_pio.models.qwen3_vl_2b.inferencer.HardwareDetector')
    @patch('inference_pio.models.qwen3_vl_2b.inferencer.MemoryManager')
    @patch('inference_pio.models.qwen3_vl_2b.inferencer.GPUBackend')
    @patch('inference_pio.models.qwen3_vl_2b.inferencer.Qwen3VLTokenizer')
    def test_init_creates_model(
        self, mock_tokenizer_cls, mock_gpu_backend_cls, mock_memory_cls, mock_hardware_cls, mock_dll_cls
    ):
        """Testar que __init__ cria modelo."""
        # Setup mocks
        mock_dll_manager = Mock(spec=DLLManager)
        mock_dll_manager.REQUIRED_DLLS = ['test.dll']
        mock_dll_cls.return_value = mock_dll_manager

        mock_hardware_detector = Mock()
        mock_hardware_detector.detect.return_value = HardwareInfo(
            ram_gb=8.0,
            vram_gb=0.0,
            cpu_threads=8,
            has_cuda=False,
            classification='medium'
        )
        mock_hardware_detector.get_recommended_config.return_value = HardwareConfig(
            batch_size=8,
            speculative_k=4,
            kv_cache_size=512,
            token_cache_size=5000,
            enable_flash_attn=True,
            enable_gqa=True
        )
        mock_hardware_cls.return_value = mock_hardware_detector

        mock_memory_manager = Mock(spec=MemoryManager)
        mock_memory_cls.return_value = mock_memory_manager

        mock_tokenizer = Mock()
        mock_tokenizer_cls.return_value = mock_tokenizer

        # Mock para _load_model
        mock_model = {'loader': Mock(), 'handle': Mock(), 'path': 'path/to/model'}

        # Criar Inferencer
        with patch.object(Inferencer, '_load_model', return_value=mock_model) as mock_load_model:
            with patch.object(Inferencer, '_load_tokenizer', return_value=mock_tokenizer):
                inferencer = Inferencer(
                    model_path="path/to/model.safetensors",
                    device='cpu'
                )

        # Verificar que _load_model foi chamado com o path correto
        mock_load_model.assert_called_once_with("path/to/model.safetensors")

        # Verificar que modelo foi armazenado
        self.assertEqual(inferencer.model, mock_model)

    @patch('inference_pio.models.qwen3_vl_2b.inferencer.DLLManager')
    @patch('inference_pio.models.qwen3_vl_2b.inferencer.HardwareDetector')
    @patch('inference_pio.models.qwen3_vl_2b.inferencer.MemoryManager')
    @patch('inference_pio.models.qwen3_vl_2b.inferencer.GPUBackend')
    @patch('inference_pio.models.qwen3_vl_2b.inferencer.Qwen3VLTokenizer')
    def test_init_creates_tokenizer(
        self, mock_tokenizer_cls, mock_gpu_backend_cls, mock_memory_cls, mock_hardware_cls, mock_dll_cls
    ):
        """Testar que __init__ cria tokenizer."""
        # Setup mocks
        mock_dll_manager = Mock(spec=DLLManager)
        mock_dll_manager.REQUIRED_DLLS = ['test.dll']
        mock_dll_cls.return_value = mock_dll_manager

        mock_hardware_detector = Mock()
        mock_hardware_detector.detect.return_value = HardwareInfo(
            ram_gb=8.0,
            vram_gb=0.0,
            cpu_threads=8,
            has_cuda=False,
            classification='medium'
        )
        mock_hardware_detector.get_recommended_config.return_value = HardwareConfig(
            batch_size=8,
            speculative_k=4,
            kv_cache_size=512,
            token_cache_size=5000,
            enable_flash_attn=True,
            enable_gqa=True
        )
        mock_hardware_cls.return_value = mock_hardware_detector

        mock_memory_manager = Mock(spec=MemoryManager)
        mock_memory_cls.return_value = mock_memory_manager

        mock_tokenizer = Mock()
        mock_tokenizer_cls.return_value = mock_tokenizer

        # Mock para _load_tokenizer
        with patch.object(Inferencer, '_load_model', return_value={'loader': Mock(), 'handle': Mock()}):
            with patch.object(Inferencer, '_load_tokenizer', return_value=mock_tokenizer) as mock_load_tokenizer:
                inferencer = Inferencer(
                    model_path="path/to/model.safetensors",
                    device='cpu'
                )

        # Verificar que _load_tokenizer foi chamado
        mock_load_tokenizer.assert_called_once_with("path/to/model.safetensors")

        # Verificar que tokenizer foi armazenado
        self.assertEqual(inferencer.tokenizer, mock_tokenizer)


class TestInferencerMethods(unittest.TestCase):
    """Testes para métodos do Inferencer."""

    def setUp(self):
        """Setup para cada teste."""
        # Criar Inferencer mockado
        self.inferencer = Inferencer.__new__(Inferencer)
        self.inferencer.model_path = "path/to/model"
        self.inferencer.max_new_tokens = 100
        self.inferencer.enable_speculative = True
        self.inferencer.enable_kv_cache = True
        self.inferencer.enable_token_cache = True
        self.inferencer.device = 'cpu'

        # Mock hardware_info
        self.inferencer.hardware_info = HardwareInfo(
            ram_gb=8.0,
            vram_gb=0.0,
            cpu_threads=8,
            has_cuda=False,
            classification='medium'
        )

        # Mock config
        self.inferencer.config = HardwareConfig(
            batch_size=8,
            speculative_k=4,
            kv_cache_size=512,
            token_cache_size=5000,
            enable_flash_attn=True,
            enable_gqa=True
        )

        # Mock model
        self.inferencer.model = {'loader': Mock(), 'handle': Mock(), 'path': 'path/to/model'}

        # Mock tokenizer
        self.inferencer.tokenizer = Mock()
        self.inferencer.tokenizer.special_tokens = {
            'bos': 151643,
            'eos': 151645,
            'pad': 151646,
            'unk': 151647
        }
        self.inferencer.tokenizer.encode.return_value = [151643, 1910, 13, 1028, 323]
        self.inferencer.tokenizer.decode.return_value = "Hello, world!"

        # Mock memory_manager
        self.inferencer.memory_manager = Mock(spec=MemoryManager)

        # Mock dll_manager
        self.inferencer.dll_manager = Mock(spec=DLLManager)

        # Mock caches
        self.inferencer.kv_cache = Mock()
        self.inferencer.token_cache = Mock()
        self.inferencer.draft_model = {'k': 4, 'enabled': True}

    @patch('inference_pio.models.qwen3_vl_2b.inferencer.sample_logits_list')
    def test_generate_calls_forward_and_sample(self, mock_sample):
        """Testar que generate() chama forward pass e sample."""
        # Setup
        mock_sample.return_value = 1910  # Token de exemplo

        # Configurar token_cache para retornar None (cache miss)
        self.inferencer.token_cache.get.return_value = None

        # Configurar memory_manager.get_memory_status para retornar mock válido
        mock_status = Mock()
        mock_status.current_mb = 500.0
        mock_status.limit_mb = 1500.0
        mock_status.usage_percent = 33.3
        mock_status.is_critical = False
        self.inferencer.memory_manager.get_memory_status.return_value = mock_status

        with patch.object(self.inferencer, '_forward_pass', return_value=[0.1] * 151936) as mock_forward:
            with patch.object(self.inferencer, 'encode', return_value=[151643, 1910, 13]) as mock_encode:
                with patch.object(self.inferencer, 'decode', return_value="test") as mock_decode:
                    result = self.inferencer.generate(
                        "Hello",
                        max_new_tokens=5,
                        temperature=0.7,
                        top_p=0.9,
                        top_k=40
                    )

        # Verificar que encode foi chamado
        mock_encode.assert_called()

        # Verificar que _forward_pass foi chamado pelo menos uma vez
        self.assertTrue(mock_forward.called)

        # Verificar que _sample_logits foi chamado (via sample_logits_list)
        mock_sample.assert_called()

    def test_encode_calls_tokenizer(self):
        """Testar que encode() chama tokenizer."""
        # Setup
        self.inferencer.tokenizer.encode.return_value = [151643, 1910, 13, 1028, 323]

        # Chamar encode
        result = self.inferencer.encode("Hello, world!", add_bos=True, add_eos=False)

        # Verificar que tokenizer.encode foi chamado
        self.inferencer.tokenizer.encode.assert_called_once_with("Hello, world!")

        # Verificar que BOS foi adicionado
        self.assertEqual(result[0], 151643)

    def test_decode_calls_tokenizer(self):
        """Testar que decode() chama tokenizer."""
        # Setup
        self.inferencer.tokenizer.decode.return_value = "Hello, world!"

        # Chamar decode
        result = self.inferencer.decode([1910, 13, 1028, 323])

        # Verificar que tokenizer.decode foi chamado
        self.inferencer.tokenizer.decode.assert_called_once_with([1910, 13, 1028, 323])

        # Verificar resultado
        self.assertEqual(result, "Hello, world!")

    @patch('inference_pio.models.qwen3_vl_2b.inferencer.sample_logits_list')
    def test_generate_batch_processes_all_texts(self, mock_sample):
        """Testar que generate_batch() processa todos os textos."""
        # Setup
        mock_sample.return_value = 1910

        with patch.object(self.inferencer, '_forward_pass', return_value=[0.1] * 151936):
            with patch.object(self.inferencer, 'generate', side_effect=["out1", "out2", "out3"]) as mock_generate:
                result = self.inferencer.generate_batch(
                    ["text1", "text2", "text3"],
                    max_new_tokens=5
                )

        # Verificar que generate foi chamado 3 vezes
        self.assertEqual(mock_generate.call_count, 3)

        # Verificar resultado
        self.assertEqual(result, ["out1", "out2", "out3"])

    def test_monitor_memory_if_needed(self):
        """Testar que _monitor_memory_if_needed() monitora memória."""
        # Setup
        mock_status = Mock()
        mock_status.current_mb = 500.0
        mock_status.limit_mb = 1500.0
        mock_status.usage_percent = 33.3
        mock_status.is_critical = False

        self.inferencer.memory_manager.get_memory_status.return_value = mock_status

        # Chamar monitoramento (iteração 5, intervalo 5)
        self.inferencer._monitor_memory_if_needed(5, interval=5)

        # Verificar que get_memory_status foi chamado
        self.inferencer.memory_manager.get_memory_status.assert_called_once()

        # Chamar monitoramento (iteração 3, intervalo 5 - não deve monitorar)
        self.inferencer.memory_manager.reset_mock()
        self.inferencer._monitor_memory_if_needed(3, interval=5)

        # Verificar que get_memory_status NÃO foi chamado
        self.inferencer.memory_manager.get_memory_status.assert_not_called()


class TestInferencerConfig(unittest.TestCase):
    """Testes para InferencerConfig."""

    def test_config_default_values(self):
        """Testar valores default da config."""
        config = InferencerConfig()

        self.assertEqual(config.max_new_tokens, 100)
        self.assertEqual(config.temperature, 0.7)
        self.assertEqual(config.top_p, 0.9)
        self.assertEqual(config.top_k, 40)
        self.assertTrue(config.enable_speculative)
        self.assertTrue(config.enable_kv_cache)
        self.assertTrue(config.enable_token_cache)

    def test_config_custom_values(self):
        """Testar valores customizados da config."""
        config = InferencerConfig(
            max_new_tokens=200,
            temperature=0.9,
            top_p=0.95,
            top_k=50,
            enable_speculative=False,
            enable_kv_cache=False,
            enable_token_cache=False
        )

        self.assertEqual(config.max_new_tokens, 200)
        self.assertEqual(config.temperature, 0.9)
        self.assertEqual(config.top_p, 0.95)
        self.assertEqual(config.top_k, 50)
        self.assertFalse(config.enable_speculative)
        self.assertFalse(config.enable_kv_cache)
        self.assertFalse(config.enable_token_cache)


if __name__ == '__main__':
    unittest.main()
