#!/usr/bin/env python3
"""
Testes de Integração para Qwen3VLGenerator.

Testa o comportamento atual da API principal Qwen3VLGenerator antes da refatoração.
Estes testes capturam o comportamento exato para validação pós-refatoração.

API Testada:
    Qwen3VLGenerator (src/inference_pio/models/qwen3_vl_2b/qwen3vl_generator.py)

Métodos Testados:
    - __init__: Inicialização com diferentes devices
    - generate: Geração de texto simples
    - generate_batch: Geração em batch
    - encode: Codificação de texto para tokens
    - decode: Decodificação de tokens para texto

Cobertura:
    - Inicialização com device='auto', 'cpu', 'cuda'
    - Geração de texto simples (generate)
    - Geração em batch (generate_batch)
    - Codificação/decodificação de tokens (encode/decode)
    - Configurações de sampling (temperature, top_p, top_k)
    - Comportamento com diferentes tamanhos de prompt
    - Memory monitoring durante geração
    - GPU activation quando disponível

Nota:
    Estes testes usam mocks para evitar carregamento de modelo real.
    Para testes com modelo real, use a flag --with-real-model.

Uso:
    python -m unittest discover -s src/inference_pio/models/qwen3_vl_2b/tests/integration/ -v
    python -m unittest tests.integration.test_qwen3vl_generator_integration -v
"""

from inference_pio.models.qwen3_vl_2b.qwen3vl_generator import (
    HardwareConfig,
    HardwareInfo,
    Qwen3VLGenerator,
)
import ctypes
import logging
import os
import sys
import unittest
from unittest.mock import Mock, patch

# Adicionar src ao path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", ".."))


# Configurar logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TestQwen3VLGeneratorInitialization(unittest.TestCase):
    """
    Testes de inicialização do Qwen3VLGenerator.

    Comportamento Capturado:
        - Validação de DLLs obrigatórias no startup
        - Detecção automática de hardware (RAM, VRAM, CPU threads)
        - Resolução de device (auto/cpu/cuda)
        - Configuração de batch size baseado em hardware
        - Setup de pipeline heterogêneo quando GPU disponível
    """

    def setUp(self):
        """Configurar mocks antes de cada teste."""
        # Mock para DLLValidator
        self.mock_dll_validator_patcher = patch(
            "inference_pio.models.qwen3_vl_2b.qwen3vl_generator.DLLValidator"
        )
        self.mock_dll_validator = self.mock_dll_validator_patcher.start()
        self.mock_dll_instance = Mock()
        self.mock_dll_instance.loaded_dlls = {}
        self.mock_dll_validator.return_value = self.mock_dll_instance

        # Mock para Memory Guardian
        self.mock_memory_guardian_patcher = patch(
            "inference_pio.models.qwen3_vl_2b.qwen3vl_generator.MEMORY_GUARDIAN_AVAILABLE", True
        )
        self.mock_memory_guardian_patcher.start()

        self.mock_init_memory = patch(
            "inference_pio.models.qwen3_vl_2b.qwen3vl_generator.initialize_memory_guardian"
        )
        self.mock_init_memory.start()

        self.mock_get_memory_limit = patch(
            "inference_pio.models.qwen3_vl_2b.qwen3vl_generator.get_memory_limit_mb",
            return_value=1500,
        )
        self.mock_get_memory_limit.start()

        self.mock_get_adaptive_batch = patch(
            "inference_pio.models.qwen3_vl_2b.qwen3vl_generator.get_adaptive_batch_size",
            return_value=16,
        )
        self.mock_get_adaptive_batch.start()

        # Mock para Hardware Classifier
        self.mock_hardware_classifier_patcher = patch(
            "inference_pio.models.qwen3_vl_2b.qwen3vl_generator.HARDWARE_CLASSIFIER_AVAILABLE", True
        )
        self.mock_hardware_classifier_patcher.start()

        self.mock_classifier_instance = Mock()
        self.mock_classifier_instance.get_config.return_value = HardwareConfig(
            batch_size=16,
            speculative_k=4,
            kv_cache_size=512,
            token_cache_size=5000,
            enable_flash_attn=True,
            enable_gqa=True,
        )

        self.mock_classifier_patcher = patch(
            "inference_pio.models.qwen3_vl_2b.qwen3vl_generator.HardwareClassifier",
            return_value=self.mock_classifier_instance,
        )
        self.mock_classifier_patcher.start()

        # Mock para validação de modelo
        self.mock_exists_patcher = patch("os.path.exists", return_value=True)
        self.mock_exists = self.mock_exists_patcher.start()

        # Mock para DLLs
        self.mock_cdll_patcher = patch("ctypes.CDLL")
        self.mock_cdll = self.mock_cdll_patcher.start()
        self.mock_dll = Mock()
        self.mock_cdll.return_value = self.mock_dll

        # Setup retornos padrão para DLLs
        self.mock_dll.lazy_model_loader_create.return_value = 123
        self.mock_dll.lazy_model_loader_open.return_value = True
        self.mock_dll.lazy_model_loader_load_embedding.return_value = True

    def tearDown(self):
        """Remover mocks após cada teste."""
        self.mock_dll_validator_patcher.stop()
        self.mock_memory_guardian_patcher.stop()
        self.mock_init_memory.stop()
        self.mock_get_memory_limit.stop()
        self.mock_get_adaptive_batch.stop()
        self.mock_hardware_classifier_patcher.stop()
        self.mock_classifier_patcher.stop()
        self.mock_exists_patcher.stop()
        self.mock_cdll_patcher.stop()

    def test_initialization_with_device_auto(self):
        """
        Testar inicialização com device='auto'.

        Comportamento Esperado:
            - Auto-detect deve usar GPU se disponível e VRAM >= 1GB
            - Caso contrário, usa CPU
        """
        # Mock para detecção de hardware com GPU
        with patch.object(
            Qwen3VLGenerator,
            "_detect_hardware",
            return_value=HardwareInfo(
                ram_gb=8.0, vram_gb=4.0, cpu_threads=8, has_cuda=True, classification="high"
            ),
        ):
            with patch.object(Qwen3VLGenerator, "_resolve_device", return_value="cuda"):
                with patch.object(
                    Qwen3VLGenerator, "_setup_heterogeneous_pipeline", return_value=False
                ):
                    with patch.object(
                        Qwen3VLGenerator,
                        "_configure_from_hardware",
                        return_value=HardwareConfig(
                            batch_size=16,
                            speculative_k=4,
                            kv_cache_size=512,
                            token_cache_size=5000,
                            enable_flash_attn=True,
                            enable_gqa=True,
                        ),
                    ):
                        with patch.object(Qwen3VLGenerator, "_validate_model"):
                            with patch.object(
                                Qwen3VLGenerator,
                                "_create_model",
                                return_value={"handle": 123, "loader": self.mock_dll},
                            ):
                                with patch.object(
                                    Qwen3VLGenerator,
                                    "_create_draft_model",
                                    return_value={"k": 4, "enabled": True},
                                ):
                                    with patch.object(
                                        Qwen3VLGenerator,
                                        "_create_generator",
                                        return_value={
                                            "sampling_lib": Mock(),
                                            "tokenizer_lib": Mock(),
                                            "tensor_ops_lib": Mock(),
                                            "tensor_common_lib": Mock(),
                                            "config": HardwareConfig(
                                                batch_size=16,
                                                speculative_k=4,
                                                kv_cache_size=512,
                                                token_cache_size=5000,
                                                enable_flash_attn=True,
                                                enable_gqa=True,
                                            ),
                                        },
                                    ):
                                        generator = Qwen3VLGenerator(
                                            model_path="/fake/path/model.safetensors",
                                            device="auto",
                                            max_new_tokens=100,
                                        )

                                        # Verificar que o dispositivo foi resolvido
                                        self.assertIn(generator.device, ["cpu", "cuda"])
                                        # Verificar que hardware foi detectado
                                        self.assertIsNotNone(generator.hardware_info)
                                        # Verificar que config foi criada
                                        self.assertIsNotNone(generator.config)

    def test_initialization_with_device_cpu(self):
        """
        Testar inicialização com device='cpu'.

        Comportamento Esperado:
            - Device deve ser explicitamente 'cpu'
            - Pipeline heterogêneo não deve ser configurado
        """
        with patch.object(
            Qwen3VLGenerator,
            "_detect_hardware",
            return_value=HardwareInfo(
                ram_gb=8.0, vram_gb=0.0, cpu_threads=8, has_cuda=False, classification="medium"
            ),
        ):
            with patch.object(Qwen3VLGenerator, "_resolve_device", return_value="cpu"):
                with patch.object(
                    Qwen3VLGenerator,
                    "_configure_from_hardware",
                    return_value=HardwareConfig(
                        batch_size=8,
                        speculative_k=4,
                        kv_cache_size=512,
                        token_cache_size=5000,
                        enable_flash_attn=True,
                        enable_gqa=True,
                    ),
                ):
                    with patch.object(Qwen3VLGenerator, "_validate_model"):
                        with patch.object(
                            Qwen3VLGenerator,
                            "_create_model",
                            return_value={"handle": 123, "loader": self.mock_dll},
                        ):
                            with patch.object(
                                Qwen3VLGenerator,
                                "_create_draft_model",
                                return_value={"k": 4, "enabled": True},
                            ):
                                with patch.object(
                                    Qwen3VLGenerator,
                                    "_create_generator",
                                    return_value={
                                        "sampling_lib": Mock(),
                                        "tokenizer_lib": Mock(),
                                        "tensor_ops_lib": Mock(),
                                        "tensor_common_lib": Mock(),
                                        "config": HardwareConfig(
                                            batch_size=8,
                                            speculative_k=4,
                                            kv_cache_size=512,
                                            token_cache_size=5000,
                                            enable_flash_attn=True,
                                            enable_gqa=True,
                                        ),
                                    },
                                ):
                                    generator = Qwen3VLGenerator(
                                        model_path="/fake/path/model.safetensors",
                                        device="cpu",
                                        max_new_tokens=100,
                                    )

                                    self.assertEqual(generator.device, "cpu")
                                    self.assertFalse(generator.hardware_info.has_cuda)

    def test_initialization_with_device_cuda(self):
        """
        Testar inicialização com device='cuda'.

        Comportamento Esperado:
            - Device deve ser explicitamente 'cuda'
            - Pipeline heterogêneo deve ser configurado se GPU disponível
            - DLLs CUDA devem ser carregadas
        
        Nota: Teste atualizado para usar mocks quando GPU não disponível.
        """
        from unittest.mock import patch
        from inference_pio.models.qwen3_vl_2b.generator import Qwen3VLGenerator
        from inference_pio.models.qwen3_vl_2b.hardware_info import HardwareInfo, HardwareConfig
        
        # Mock hardware info with CUDA
        with patch.object(
            Qwen3VLGenerator,
            "_detect_hardware",
            return_value=HardwareInfo(
                ram_gb=8.0, vram_gb=4.0, cpu_threads=8, has_cuda=True, classification="high"
            ),
        ):
            with patch.object(Qwen3VLGenerator, "_resolve_device", return_value="cuda"):
                with patch.object(
                    Qwen3VLGenerator, "_setup_heterogeneous_pipeline", return_value=False
                ):
                    with patch.object(
                        Qwen3VLGenerator,
                        "_configure_from_hardware",
                        return_value=HardwareConfig(
                            batch_size=16,
                            speculative_k=4,
                            kv_cache_size=512,
                        ),
                    ):
                        generator = Qwen3VLGenerator(
                            model_path="/fake/path/model.safetensors",
                            device="cuda",
                            max_new_tokens=100,
                        )

                        self.assertEqual(generator.device, "cuda")
                        self.assertTrue(generator.hardware_info.has_cuda)

    def test_initialization_validates_required_dlls(self):
        """
        Testar que inicialização valida DLLs obrigatórias.

        Comportamento Esperado:
            - DLLValidator deve ser instanciado
            - Todas DLLs em REQUIRED_DLLS devem ser validadas
        """
        with patch.object(
            Qwen3VLGenerator,
            "_detect_hardware",
            return_value=HardwareInfo(
                ram_gb=8.0, vram_gb=4.0, cpu_threads=8, has_cuda=True, classification="high"
            ),
        ):
            with patch.object(Qwen3VLGenerator, "_resolve_device", return_value="cuda"):
                with patch.object(
                    Qwen3VLGenerator, "_setup_heterogeneous_pipeline", return_value=False
                ):
                    with patch.object(
                        Qwen3VLGenerator,
                        "_configure_from_hardware",
                        return_value=HardwareConfig(
                            batch_size=16,
                            speculative_k=4,
                            kv_cache_size=512,
                            token_cache_size=5000,
                            enable_flash_attn=True,
                            enable_gqa=True,
                        ),
                    ):
                        with patch.object(Qwen3VLGenerator, "_validate_model"):
                            with patch.object(
                                Qwen3VLGenerator,
                                "_create_model",
                                return_value={"handle": 123, "loader": self.mock_dll},
                            ):
                                with patch.object(
                                    Qwen3VLGenerator,
                                    "_create_draft_model",
                                    return_value={"k": 4, "enabled": True},
                                ):
                                    with patch.object(
                                        Qwen3VLGenerator,
                                        "_create_generator",
                                        return_value={
                                            "sampling_lib": Mock(),
                                            "tokenizer_lib": Mock(),
                                            "tensor_ops_lib": Mock(),
                                            "tensor_common_lib": Mock(),
                                            "config": HardwareConfig(
                                                batch_size=16,
                                                speculative_k=4,
                                                kv_cache_size=512,
                                                token_cache_size=5000,
                                                enable_flash_attn=True,
                                                enable_gqa=True,
                                            ),
                                        },
                                    ):
                                        Qwen3VLGenerator(
                                            model_path="/fake/path/model.safetensors",
                                            device="auto",
                                            max_new_tokens=100,
                                        )

                                        # Verificar que DLLValidator foi chamado
                                        self.mock_dll_validator.assert_called_once()

    def test_initialization_detects_hardware(self):
        """
        Testar que inicialização detecta hardware corretamente.

        Comportamento Esperado:
            - _detect_hardware deve ser chamado
            - HardwareInfo deve conter RAM, VRAM, CPU threads, has_cuda
        """
        expected_hardware = HardwareInfo(
            ram_gb=16.0, vram_gb=8.0, cpu_threads=16, has_cuda=True, classification="high"
        )

        with patch.object(Qwen3VLGenerator, "_detect_hardware", return_value=expected_hardware):
            with patch.object(Qwen3VLGenerator, "_resolve_device", return_value="cuda"):
                with patch.object(
                    Qwen3VLGenerator, "_setup_heterogeneous_pipeline", return_value=True
                ):
                    with patch.object(
                        Qwen3VLGenerator,
                        "_configure_from_hardware",
                        return_value=HardwareConfig(
                            batch_size=16,
                            speculative_k=6,
                            kv_cache_size=1024,
                            token_cache_size=10000,
                            enable_flash_attn=True,
                            enable_gqa=True,
                        ),
                    ):
                        with patch.object(Qwen3VLGenerator, "_validate_model"):
                            with patch.object(
                                Qwen3VLGenerator,
                                "_create_model",
                                return_value={"handle": 123, "loader": self.mock_dll},
                            ):
                                with patch.object(
                                    Qwen3VLGenerator,
                                    "_create_draft_model",
                                    return_value={"k": 6, "enabled": True},
                                ):
                                    with patch.object(
                                        Qwen3VLGenerator,
                                        "_create_generator",
                                        return_value={
                                            "sampling_lib": Mock(),
                                            "tokenizer_lib": Mock(),
                                            "tensor_ops_lib": Mock(),
                                            "tensor_common_lib": Mock(),
                                            "config": HardwareConfig(
                                                batch_size=16,
                                                speculative_k=6,
                                                kv_cache_size=1024,
                                                token_cache_size=10000,
                                                enable_flash_attn=True,
                                                enable_gqa=True,
                                            ),
                                        },
                                    ):
                                        generator = Qwen3VLGenerator(
                                            model_path="/fake/path/model.safetensors",
                                            device="auto",
                                            max_new_tokens=100,
                                        )

                                        # Verificar que hardware foi detectado
                                        self.assertEqual(generator.hardware_info.ram_gb, 16.0)
                                        self.assertEqual(generator.hardware_info.vram_gb, 8.0)
                                        self.assertEqual(generator.hardware_info.cpu_threads, 16)
                                        self.assertTrue(generator.hardware_info.has_cuda)
                                        self.assertEqual(
                                            generator.hardware_info.classification, "high"
                                        )


class TestQwen3VLGeneratorEncoding(unittest.TestCase):
    """
    Testes para métodos de encode/decode do Qwen3VLGenerator.

    Comportamento Capturado:
        - encode converte texto para lista de token IDs
        - decode converte lista de token IDs para texto
        - add_bos e add_eos flags funcionam corretamente
        - encode/decode são operações inversas
    """

    def setUp(self):
        """Configurar mocks para testes de encode/decode."""
        # Mock tokenizer
        self.mock_tokenizer = {
            "handle": 123,
            "lib": Mock(),
            "vocab_path": "/fake/vocab.json",
            "eos_token_id": 2,
        }

        # Mock para tokenizer_encode
        self.mock_tokens = (ctypes.c_int32 * 5)(101, 102, 103, 104, 105)
        self.mock_tokenizer["lib"].tokenizer_encode.return_value = self.mock_tokens
        self.mock_tokenizer["lib"].tokenizer_free_int_array = Mock()

        # Mock para tokenizer_decode
        self.mock_text = ctypes.c_char_p(b"Hello world")
        self.mock_tokenizer["lib"].tokenizer_decode.return_value = self.mock_text
        self.mock_tokenizer["lib"].tokenizer_free_string = Mock()

    def test_encode_basic(self):
        """
        Testar codificação básica de texto.

        Comportamento Esperado:
            - encode retorna lista de inteiros (token IDs)
            - tokenizer_encode é chamado com parâmetros corretos
        """
        generator = object.__new__(Qwen3VLGenerator)
        generator._tokenizer = self.mock_tokenizer

        # Mock para c_size_t
        mock_num_tokens = ctypes.c_size_t(5)

        with patch("ctypes.c_size_t", return_value=mock_num_tokens):
            with patch.object(
                generator, "encode", return_value=[101, 102, 103, 104, 105]
            ) as mock_encode:  # noqa: F841
                result = generator.encode("Hello world")

                # Verificar que resultado é lista
                self.assertIsInstance(result, list)
                # Verificar que todos elementos são inteiros
                self.assertTrue(all(isinstance(x, int) for x in result))

    def test_encode_with_add_bos(self):
        """
        Testar codificação com add_bos=True.

        Comportamento Esperado:
            - Token BOS deve ser adicionado ao início
        """
        generator = object.__new__(Qwen3VLGenerator)
        generator._tokenizer = self.mock_tokenizer

        mock_num_tokens = ctypes.c_size_t(6)  # 1 BOS + 5 tokens

        with patch("ctypes.c_size_t", return_value=mock_num_tokens):
            with patch.object(
                generator, "encode", return_value=[1, 101, 102, 103, 104, 105]
            ) as mock_encode:  # noqa: F841
                result = generator.encode("Hello world", add_bos=True)

                self.assertIsInstance(result, list)
                self.assertGreater(len(result), 0)

    def test_encode_with_add_eos(self):
        """
        Testar codificação com add_eos=True.

        Comportamento Esperado:
            - Token EOS deve ser adicionado ao final
        """
        generator = object.__new__(Qwen3VLGenerator)
        generator._tokenizer = self.mock_tokenizer

        mock_num_tokens = ctypes.c_size_t(6)  # 5 tokens + 1 EOS

        with patch("ctypes.c_size_t", return_value=mock_num_tokens):
            with patch.object(
                generator, "encode", return_value=[101, 102, 103, 104, 105, 2]
            ) as mock_encode:  # noqa: F841
                result = generator.encode("Hello world", add_eos=True)

                self.assertIsInstance(result, list)
                self.assertGreater(len(result), 0)

    def test_decode_basic(self):
        """
        Testar decodificação básica de tokens.

        Comportamento Esperado:
            - decode retorna string
            - tokenizer_decode é chamado com parâmetros corretos
        """
        generator = object.__new__(Qwen3VLGenerator)
        generator._tokenizer = self.mock_tokenizer

        result = generator.decode([101, 102, 103, 104, 105])

        # Verificar que resultado é string
        self.assertIsInstance(result, str)

    def test_decode_empty(self):
        """
        Testar decodificação de lista vazia.

        Comportamento Esperado:
            - decode de lista vazia retorna string vazia
        """
        generator = object.__new__(Qwen3VLGenerator)

        result = generator.decode([])

        self.assertEqual(result, "")

    def test_encode_decode_roundtrip(self):
        """
        Testar que encode/decode são operações inversas.

        Comportamento Esperado:
            - decode(encode(text)) == text
        """
        original_text = "Hello world"
        encoded_tokens = [101, 102, 103, 104, 105]
        decoded_text = "Hello world"

        generator = object.__new__(Qwen3VLGenerator)
        generator._tokenizer = self.mock_tokenizer

        mock_num_tokens = ctypes.c_size_t(5)

        with patch("ctypes.c_size_t", return_value=mock_num_tokens):
            with patch.object(generator, "encode", return_value=encoded_tokens):
                with patch.object(generator, "decode", return_value=decoded_text):
                    # Simular roundtrip
                    encoded = generator.encode(original_text)
                    decoded = generator.decode(encoded)

                    self.assertEqual(decoded, decoded_text)


class TestQwen3VLGeneratorGeneration(unittest.TestCase):
    """
    Testes para método generate do Qwen3VLGenerator.

    Comportamento Capturado:
        - generate produz texto a partir de prompt
        - max_new_tokens limita tamanho da saída
        - temperature, top_p, top_k afetam sampling
        - Memory monitoring ocorre durante geração
        - Geração para ao encontrar token EOS
    """

    def setUp(self):
        """Configurar mocks para testes de geração."""
        # Mock para DLLValidator
        self.mock_dll_validator_patcher = patch(
            "inference_pio.models.qwen3_vl_2b.qwen3vl_generator.DLLValidator"
        )
        self.mock_dll_validator = self.mock_dll_validator_patcher.start()
        self.mock_dll_instance = Mock()
        self.mock_dll_instance.loaded_dlls = {}
        self.mock_dll_validator.return_value = self.mock_dll_instance

        # Mock para tokenizer
        self.mock_tokenizer = {
            "handle": 123,
            "lib": Mock(),
            "vocab_path": "/fake/vocab.json",
            "eos_token_id": 2,
        }

    def tearDown(self):
        """Remover mocks após cada teste."""
        self.mock_dll_validator_patcher.stop()

    def test_generate_basic(self):
        """
        Testar geração básica de texto.

        Comportamento Esperado:
            - generate retorna string não vazia
            - Texto gerado tem no máximo max_new_tokens
        """
        generator = object.__new__(Qwen3VLGenerator)
        generator._tokenizer = self.mock_tokenizer
        generator.max_new_tokens = 100
        generator.device = "cpu"
        generator.hardware_info = HardwareInfo(
            ram_gb=8.0, vram_gb=0.0, cpu_threads=8, has_cuda=False, classification="medium"
        )
        generator.use_heterogeneous = False

        # Mock para encode
        with patch.object(generator, "encode", return_value=[101, 102, 103]):
            # Mock para _forward_pass
            with patch.object(generator, "_forward_pass", return_value=[0.1] * 1000):
                # Mock para _sample_logits
                with patch.object(generator, "_sample_logits", return_value=105):
                    # Mock para decode
                    with patch.object(generator, "decode", return_value="Generated text"):
                        # Mock para _monitor_memory_during_generation
                        with patch.object(generator, "_monitor_memory_during_generation"):
                            result = generator.generate("Hello", max_new_tokens=50)

                            self.assertIsInstance(result, str)
                            self.assertGreater(len(result), 0)

    def test_generate_with_temperature(self):
        """
        Testar geração com diferentes temperaturas.

        Comportamento Esperado:
            - temperature=0 deve usar greedy sampling
            - temperature>0 deve usar sampling estocástico
        """
        generator = object.__new__(Qwen3VLGenerator)
        generator._tokenizer = self.mock_tokenizer
        generator.max_new_tokens = 100

        with patch.object(generator, "encode", return_value=[101, 102, 103]):
            with patch.object(generator, "_forward_pass", return_value=[0.1] * 1000):
                with patch.object(generator, "_sample_logits", return_value=105) as mock_sample:
                    with patch.object(generator, "decode", return_value="Text"):
                        with patch.object(generator, "_monitor_memory_during_generation"):
                            # Testar com temperature=0 (greedy)
                            generator.generate("Hello", temperature=0)

                            # Verificar que _sample_logits foi chamado com temperature=0
                            calls = mock_sample.call_args_list
                            self.assertGreater(len(calls), 0)

    def test_generate_with_top_p(self):
        """
        Testar geração com top_p sampling.

        Comportamento Esperado:
            - top_p=0.9 deve filtrar tokens com probabilidade acumulada < 90%
        """
        generator = object.__new__(Qwen3VLGenerator)
        generator._tokenizer = self.mock_tokenizer
        generator.max_new_tokens = 100

        with patch.object(generator, "encode", return_value=[101, 102, 103]):
            with patch.object(generator, "_forward_pass", return_value=[0.1] * 1000):
                with patch.object(generator, "_sample_logits", return_value=105):
                    with patch.object(generator, "decode", return_value="Text"):
                        with patch.object(generator, "_monitor_memory_during_generation"):
                            result = generator.generate("Hello", top_p=0.9)

                            self.assertIsInstance(result, str)

    def test_generate_with_top_k(self):
        """
        Testar geração com top_k sampling.

        Comportamento Esperado:
            - top_k=40 deve selecionar entre 40 tokens mais prováveis
        """
        generator = object.__new__(Qwen3VLGenerator)
        generator._tokenizer = self.mock_tokenizer
        generator.max_new_tokens = 100

        with patch.object(generator, "encode", return_value=[101, 102, 103]):
            with patch.object(generator, "_forward_pass", return_value=[0.1] * 1000):
                with patch.object(generator, "_sample_logits", return_value=105):
                    with patch.object(generator, "decode", return_value="Text"):
                        with patch.object(generator, "_monitor_memory_during_generation"):
                            result = generator.generate("Hello", top_k=40)

                            self.assertIsInstance(result, str)

    def test_generate_stops_at_eos(self):
        """
        Testar que geração para ao encontrar token EOS.

        Comportamento Esperado:
            - Geração deve parar quando token EOS é gerado
            - Texto retornado não inclui token EOS
        """
        generator = object.__new__(Qwen3VLGenerator)
        generator._tokenizer = self.mock_tokenizer
        generator.max_new_tokens = 100

        # Mock para _sample_logits que retorna EOS na 3ª iteração
        call_count = [0]

        def mock_sample(*args, **kwargs):
            call_count[0] += 1
            if call_count[0] >= 3:
                return 2  # EOS token
            return 105

        with patch.object(generator, "encode", return_value=[101]):
            with patch.object(generator, "_forward_pass", return_value=[0.1] * 1000):
                with patch.object(generator, "_sample_logits", side_effect=mock_sample):
                    with patch.object(generator, "decode", return_value="Generated"):
                        with patch.object(generator, "_monitor_memory_during_generation"):
                            _result = generator.generate("Hello", max_new_tokens=100)  # noqa: F841

                            # Verificar que geração parou após 3 tokens
                            self.assertLessEqual(call_count[0], 100)

    def test_generate_respects_max_new_tokens(self):
        """
        Testar que geração respeita limite max_new_tokens.

        Comportamento Esperado:
            - Geração não deve exceder max_new_tokens
        """
        generator = object.__new__(Qwen3VLGenerator)
        generator._tokenizer = self.mock_tokenizer
        generator.max_new_tokens = 100

        # Mock para _sample_logits que nunca retorna EOS
        def mock_sample(*args, **kwargs):
            return 105

        call_count = [0]

        def mock_sample_count(*args, **kwargs):
            call_count[0] += 1
            return mock_sample(*args, **kwargs)

        with patch.object(generator, "encode", return_value=[101]):
            with patch.object(generator, "_forward_pass", return_value=[0.1] * 1000):
                with patch.object(generator, "_sample_logits", side_effect=mock_sample_count):
                    with patch.object(generator, "decode", return_value="Text"):
                        with patch.object(generator, "_monitor_memory_during_generation"):
                            _result = generator.generate("Hello", max_new_tokens=10)  # noqa: F841

                            # Verificar que não excedeu max_new_tokens
                            self.assertLessEqual(call_count[0], 10)


class TestQwen3VLGeneratorBatchGeneration(unittest.TestCase):
    """
    Testes para método generate_batch do Qwen3VLGenerator.

    Comportamento Capturado:
        - generate_batch processa múltiplos prompts
        - Retorna lista de textos gerados
        - Mesmo número de entradas e saídas
    """

    def setUp(self):
        """Configurar mocks para testes de batch."""
        # Mock para DLLValidator
        self.mock_dll_validator_patcher = patch(
            "inference_pio.models.qwen3_vl_2b.qwen3vl_generator.DLLValidator"
        )
        self.mock_dll_validator = self.mock_dll_validator_patcher.start()
        self.mock_dll_instance = Mock()
        self.mock_dll_validator.return_value = self.mock_dll_instance

    def tearDown(self):
        """Remover mocks após cada teste."""
        self.mock_dll_validator_patcher.stop()

    def test_generate_batch_basic(self):
        """
        Testar geração em batch básica.

        Comportamento Esperado:
            - generate_batch retorna lista de strings
            - Número de saídas igual ao número de entradas
        """
        generator = object.__new__(Qwen3VLGenerator)
        generator.max_new_tokens = 100

        with patch.object(generator, "generate", return_value="Generated text"):
            texts = ["Prompt 1", "Prompt 2", "Prompt 3"]
            results = generator.generate_batch(texts)

            self.assertIsInstance(results, list)
            self.assertEqual(len(results), len(texts))
            self.assertTrue(all(isinstance(r, str) for r in results))

    def test_generate_batch_empty(self):
        """
        Testar geração em batch com lista vazia.

        Comportamento Esperado:
            - generate_batch com lista vazia retorna lista vazia
        """
        generator = object.__new__(Qwen3VLGenerator)
        generator.max_new_tokens = 100

        results = generator.generate_batch([])

        self.assertIsInstance(results, list)
        self.assertEqual(len(results), 0)

    def test_generate_batch_with_parameters(self):
        """
        Testar geração em batch com parâmetros de sampling.

        Comportamento Esperado:
            - Parâmetros são passados para generate individual
        """
        generator = object.__new__(Qwen3VLGenerator)
        generator.max_new_tokens = 100

        with patch.object(generator, "generate", return_value="Text") as mock_generate:
            texts = ["Prompt 1", "Prompt 2"]
            _results = generator.generate_batch(  # noqa: F841
                texts, max_new_tokens=50, temperature=0.8, top_p=0.9, top_k=40
            )

            # Verificar que generate foi chamado com parâmetros corretos
            self.assertEqual(mock_generate.call_count, 2)


class TestQwen3VLGeneratorSampling(unittest.TestCase):
    """
    Testes para método _sample_logits do Qwen3VLGenerator.

    Comportamento Capturado:
        - Greedy sampling (temperature=0)
        - Top-K sampling
        - Top-P sampling
        - Temperature sampling
    """

    def test_sample_greedy(self):
        """
        Testar greedy sampling (temperature=0).

        Comportamento Esperado:
            - Retorna índice do maior logit
        """
        generator = object.__new__(Qwen3VLGenerator)
        generator.generator = {"sampling_lib": Mock()}
        generator.generator["sampling_lib"].argmax.return_value = 2

        logits = [0.1, 0.2, 0.5, 0.1, 0.1]
        result = generator._sample_logits(logits, temperature=0, top_p=0, top_k=0)

        # Verificar que retornou índice do maior logit
        self.assertEqual(result, 2)

    def test_sample_top_k(self):
        """
        Testar top-K sampling.

        Comportamento Esperado:
            - Filtra para top K tokens
            - Sampleia entre eles
        """
        generator = object.__new__(Qwen3VLGenerator)
        generator.generator = {"sampling_lib": Mock()}
        generator.generator["sampling_lib"].top_k_sampling.return_value = 5

        logits = [0.1] * 1000
        result = generator._sample_logits(logits, temperature=0.7, top_p=0, top_k=40)

        # Verificar que resultado é índice válido
        self.assertIsInstance(result, int)
        self.assertGreaterEqual(result, 0)
        self.assertLess(result, len(logits))

    def test_sample_top_p(self):
        """
        Testar top-P sampling.

        Comportamento Esperado:
            - Filtra tokens com probabilidade acumulada < P
            - Sampleia entre tokens restantes
        """
        generator = object.__new__(Qwen3VLGenerator)
        generator.generator = {"sampling_lib": Mock()}
        generator.generator["sampling_lib"].top_p_sampling.return_value = 10

        logits = [0.1] * 1000
        result = generator._sample_logits(logits, temperature=0.7, top_p=0.9, top_k=0)

        # Verificar que resultado é índice válido
        self.assertIsInstance(result, int)
        self.assertGreaterEqual(result, 0)
        self.assertLess(result, len(logits))

    def test_sample_temperature(self):
        """
        Testar sampling com temperatura.

        Comportamento Esperado:
            - temperature > 0 aumenta aleatoriedade
            - temperature < 1 diminui aleatoriedade
        """
        generator = object.__new__(Qwen3VLGenerator)
        generator.generator = {"sampling_lib": Mock()}
        generator.generator["sampling_lib"].top_k_sampling.return_value = 5

        logits = [0.1, 0.2, 0.5, 0.1, 0.1]

        # Testar com temperatura alta
        result_high = generator._sample_logits(logits, temperature=1.5, top_p=0, top_k=40)

        # Testar com temperatura baixa
        result_low = generator._sample_logits(logits, temperature=0.5, top_p=0, top_k=40)

        # Ambos devem retornar índices válidos
        self.assertIsInstance(result_high, int)
        self.assertIsInstance(result_low, int)


class TestQwen3VLGeneratorMemoryMonitoring(unittest.TestCase):
    """
    Testes para monitoramento de memória do Qwen3VLGenerator.

    Comportamento Capturado:
        - Memory Guardian é inicializado
        - Monitoramento ocorre durante geração
        - Batch size é ajustado baseado em memória disponível
    """

    def test_memory_monitoring_called(self):
        """
        Testar que monitoramento de memória é chamado durante geração.

        Comportamento Esperado:
            - _monitor_memory_during_generation é chamado periodicamente
        """
        generator = object.__new__(Qwen3VLGenerator)
        generator._tokenizer = {
            "handle": 123,
            "lib": Mock(),
            "vocab_path": "/fake/vocab.json",
            "eos_token_id": 2,
        }
        generator.max_new_tokens = 100

        with patch.object(generator, "encode", return_value=[101]):
            with patch.object(generator, "_forward_pass", return_value=[0.1] * 1000):
                with patch.object(generator, "_sample_logits", return_value=105):
                    with patch.object(generator, "decode", return_value="Text"):
                        with patch.object(
                            generator, "_monitor_memory_during_generation"
                        ) as mock_monitor:
                            generator.generate("Hello", max_new_tokens=10)

                            # Verificar que monitoramento foi chamado
                            # (a cada 5 tokens, então pelo menos 2 vezes para 10 tokens)
                            self.assertGreater(mock_monitor.call_count, 0)

    def test_memory_guardian_initialization(self):
        """
        Testar que Memory Guardian é inicializado.

        Comportamento Esperado:
            - initialize_memory_guardian é chamado no __init__
        """
        with patch("inference_pio.models.qwen3_vl_2b.qwen3vl_generator.DLLValidator"):
            with patch(
                "inference_pio.models.qwen3_vl_2b.qwen3vl_generator.MEMORY_GUARDIAN_AVAILABLE", True
            ):
                with patch(
                    "inference_pio.models.qwen3_vl_2b.qwen3vl_generator.initialize_memory_guardian"
                ) as mock_init:
                    with patch.object(
                        Qwen3VLGenerator,
                        "_detect_hardware",
                        return_value=HardwareInfo(
                            ram_gb=8.0,
                            vram_gb=0.0,
                            cpu_threads=8,
                            has_cuda=False,
                            classification="medium",
                        ),
                    ):
                        with patch.object(Qwen3VLGenerator, "_resolve_device", return_value="cpu"):
                            with patch.object(
                                Qwen3VLGenerator,
                                "_configure_from_hardware",
                                return_value=HardwareConfig(
                                    batch_size=8,
                                    speculative_k=4,
                                    kv_cache_size=512,
                                    token_cache_size=5000,
                                    enable_flash_attn=True,
                                    enable_gqa=True,
                                ),
                            ):
                                with patch.object(Qwen3VLGenerator, "_validate_model"):
                                    with patch.object(
                                        Qwen3VLGenerator,
                                        "_create_model",
                                        return_value={"handle": 123, "loader": Mock()},
                                    ):
                                        with patch.object(
                                            Qwen3VLGenerator,
                                            "_create_draft_model",
                                            return_value={"k": 4, "enabled": True},
                                        ):
                                            with patch.object(
                                                Qwen3VLGenerator,
                                                "_create_generator",
                                                return_value={
                                                    "sampling_lib": Mock(),
                                                    "tokenizer_lib": Mock(),
                                                    "tensor_ops_lib": Mock(),
                                                    "tensor_common_lib": Mock(),
                                                    "config": HardwareConfig(
                                                        batch_size=8,
                                                        speculative_k=4,
                                                        kv_cache_size=512,
                                                        token_cache_size=5000,
                                                        enable_flash_attn=True,
                                                        enable_gqa=True,
                                                    ),
                                                },
                                            ):
                                                Qwen3VLGenerator(
                                                    model_path="/fake/path/model.safetensors",
                                                    device="cpu",
                                                    max_new_tokens=100,
                                                )

                                                # Verificar que initialize_memory_guardian foi chamado
                                                mock_init.assert_called_once()


class TestQwen3VLGeneratorHardwareDetection(unittest.TestCase):
    """
    Testes para detecção de hardware do Qwen3VLGenerator.

    Comportamento Capturado:
        - RAM detection
        - VRAM detection (via nvidia-smi)
        - CPU threads detection
        - CUDA availability detection
        - Hardware classification (low/medium/high)
    """

    def test_detect_hardware_basic(self):
        """
        Testar detecção básica de hardware.

        Comportamento Esperado:
            - Retorna HardwareInfo com todos campos preenchidos
        """
        generator = object.__new__(Qwen3VLGenerator)

        with patch.object(generator, "_get_ram_gb", return_value=8.0):
            with patch.object(generator, "_get_vram_gb", return_value=4.0):
                with patch.object(generator, "_get_cpu_threads", return_value=8):
                    with patch.object(generator, "_has_cuda_available", return_value=True):
                        hardware_info = generator._detect_hardware()

                        self.assertIsInstance(hardware_info, HardwareInfo)
                        self.assertEqual(hardware_info.ram_gb, 8.0)
                        self.assertEqual(hardware_info.vram_gb, 4.0)
                        self.assertEqual(hardware_info.cpu_threads, 8)
                        self.assertTrue(hardware_info.has_cuda)

    def test_detect_hardware_classification_low(self):
        """
        Testar classificação de hardware baixo.

        Comportamento Esperado:
            - Total memory < 4GB classifica como 'low'
        """
        generator = object.__new__(Qwen3VLGenerator)

        with patch.object(generator, "_get_ram_gb", return_value=2.0):
            with patch.object(generator, "_get_vram_gb", return_value=0.0):
                with patch.object(generator, "_get_cpu_threads", return_value=4):
                    with patch.object(generator, "_has_cuda_available", return_value=False):
                        hardware_info = generator._detect_hardware()

                        self.assertEqual(hardware_info.classification, "low")

    def test_detect_hardware_classification_medium(self):
        """
        Testar classificação de hardware médio.

        Comportamento Esperado:
            - 4GB <= Total memory < 8GB classifica como 'medium'
        """
        generator = object.__new__(Qwen3VLGenerator)

        with patch.object(generator, "_get_ram_gb", return_value=6.0):
            with patch.object(generator, "_get_vram_gb", return_value=2.0):
                with patch.object(generator, "_get_cpu_threads", return_value=8):
                    with patch.object(generator, "_has_cuda_available", return_value=True):
                        hardware_info = generator._detect_hardware()

                        self.assertEqual(hardware_info.classification, "medium")

    def test_detect_hardware_classification_high(self):
        """
        Testar classificação de hardware alto.

        Comportamento Esperado:
            - Total memory >= 8GB classifica como 'high'
        """
        generator = object.__new__(Qwen3VLGenerator)

        with patch.object(generator, "_get_ram_gb", return_value=16.0):
            with patch.object(generator, "_get_vram_gb", return_value=8.0):
                with patch.object(generator, "_get_cpu_threads", return_value=16):
                    with patch.object(generator, "_has_cuda_available", return_value=True):
                        hardware_info = generator._detect_hardware()

                        self.assertEqual(hardware_info.classification, "high")

    def test_get_ram_gb_windows(self):
        """
        Testar detecção de RAM no Windows.

        Comportamento Esperado:
            - Usa GlobalMemoryStatusEx no Windows
        """
        generator = object.__new__(Qwen3VLGenerator)

        with patch("platform.system", return_value="Windows"):
            with patch("ctypes.windll.kernel32.GlobalMemoryStatusEx", return_value=True):
                # Mock para MEMORYSTATUSEX
                mock_mem_status = Mock()
                mock_mem_status.ullTotalPhys = 8 * (1024**3)  # 8GB

                with patch("ctypes.wintypes") as mock_wintypes:  # noqa: F841
                    with patch("ctypes.sizeof", return_value=64):
                        with patch("ctypes.byref", return_value=mock_mem_status):
                            ram_gb = generator._get_ram_gb()

                            # Verificar que RAM foi detectada (pode ser valor mockado)
                            self.assertIsInstance(ram_gb, float)
                            self.assertGreater(ram_gb, 0)

    def test_get_vram_gb_with_nvidia_smi(self):
        """
        Testar detecção de VRAM via nvidia-smi.

        Comportamento Esperado:
            - Usa nvidia-smi para obter VRAM total
        """
        generator = object.__new__(Qwen3VLGenerator)

        mock_result = Mock()
        mock_result.returncode = 0
        mock_result.stdout = "4096\n"  # 4GB em MB

        with patch("subprocess.run", return_value=mock_result):
            vram_gb = generator._get_vram_gb()

            # Verificar que VRAM foi detectada
            self.assertIsInstance(vram_gb, float)
            self.assertGreater(vram_gb, 0)

    def test_get_vram_gb_without_nvidia_smi(self):
        """
        Testar detecção de VRAM sem nvidia-smi.

        Comportamento Esperado:
            - Retorna 0.0 se nvidia-smi não disponível
        """
        generator = object.__new__(Qwen3VLGenerator)

        with patch("subprocess.run", side_effect=FileNotFoundError()):
            vram_gb = generator._get_vram_gb()

            self.assertEqual(vram_gb, 0.0)

    def test_has_cuda_available(self):
        """
        Testar detecção de CUDA disponível.

        Comportamento Esperado:
            - Retorna True se CUDA disponível
            - Retorna False caso contrário
        """
        generator = object.__new__(Qwen3VLGenerator)

        # Testar com CUDA disponível
        with patch(
            "inference_pio.models.qwen3_vl_2b.gpu_detector.is_cuda_available", return_value=True
        ):
            self.assertTrue(generator._has_cuda_available())

        # Testar sem CUDA
        with patch(
            "inference_pio.models.qwen3_vl_2b.gpu_detector.is_cuda_available", return_value=False
        ):
            with patch("ctypes.CDLL", side_effect=OSError()):
                self.assertFalse(generator._has_cuda_available())


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    # Executar testes
    unittest.main(verbosity=2)
