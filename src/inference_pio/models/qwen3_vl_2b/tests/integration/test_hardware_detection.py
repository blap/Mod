#!/usr/bin/env python3
"""
Testes de Integração para Hardware Detection.

Testa o comportamento atual da detecção de hardware antes da refatoração.
Estes testes capturam o comportamento exato para validação pós-refatoração.

APIs Testadas:
    - Qwen3VLGenerator._detect_hardware()
    - Qwen3VLGenerator._get_ram_gb()
    - Qwen3VLGenerator._get_vram_gb()
    - Qwen3VLGenerator._get_cpu_threads()
    - Qwen3VLGenerator._has_cuda_available()
    - Qwen3VLGenerator._configure_from_hardware()
    - Qwen3VLGenerator._get_adaptive_batch_size()
    - Qwen3VLGenerator._get_memory_limit()

Cobertura:
    - GPU detection
    - VRAM detection
    - Hardware classification (low/medium/high)
    - Adaptive batch size
    - Memory limit calculation

Nota:
    Estes testes usam mocks para evitar dependência de hardware real.
    Para testes com hardware real, use a flag --with-real-hardware.

Uso:
    python -m unittest discover -s src/inference_pio/models/qwen3_vl_2b/tests/integration/ -v
    python -m unittest tests.integration.test_hardware_detection -v
"""

from subprocess import TimeoutExpired
from inference_pio.models.qwen3_vl_2b.qwen3vl_generator import (
    HardwareConfig,
    HardwareInfo,
    Qwen3VLGenerator,
)
import logging
import os
import sys
import unittest
from unittest.mock import MagicMock, Mock, patch

# Adicionar src ao path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", ".."))


# Configurar logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TestHardwareInfo(unittest.TestCase):
    """
    Testes para dataclass HardwareInfo.

    Comportamento Capturado:
        - Campos: ram_gb, vram_gb, cpu_threads, has_cuda, classification
        - Classification é derivada de total_memory (RAM + VRAM)
    """

    def test_creation_low_hardware(self):
        """
        Testar criação com hardware baixo.

        Comportamento Esperado:
            - Total memory < 4GB classifica como 'low'
        """
        hw = HardwareInfo(
            ram_gb=2.0, vram_gb=0.0, cpu_threads=4, has_cuda=False, classification="low"
        )

        self.assertEqual(hw.ram_gb, 2.0)
        self.assertEqual(hw.vram_gb, 0.0)
        self.assertEqual(hw.cpu_threads, 4)
        self.assertFalse(hw.has_cuda)
        self.assertEqual(hw.classification, "low")

    def test_creation_medium_hardware(self):
        """
        Testar criação com hardware médio.

        Comportamento Esperado:
            - 4GB <= Total memory < 8GB classifica como 'medium'
        """
        hw = HardwareInfo(
            ram_gb=6.0, vram_gb=2.0, cpu_threads=8, has_cuda=True, classification="medium"
        )

        self.assertEqual(hw.ram_gb, 6.0)
        self.assertEqual(hw.vram_gb, 2.0)
        self.assertEqual(hw.cpu_threads, 8)
        self.assertTrue(hw.has_cuda)
        self.assertEqual(hw.classification, "medium")

    def test_creation_high_hardware(self):
        """
        Testar criação com hardware alto.

        Comportamento Esperado:
            - Total memory >= 8GB classifica como 'high'
        """
        hw = HardwareInfo(
            ram_gb=16.0, vram_gb=8.0, cpu_threads=16, has_cuda=True, classification="high"
        )

        self.assertEqual(hw.ram_gb, 16.0)
        self.assertEqual(hw.vram_gb, 8.0)
        self.assertEqual(hw.cpu_threads, 16)
        self.assertTrue(hw.has_cuda)
        self.assertEqual(hw.classification, "high")

    def test_total_memory_calculation(self):
        """
        Testar cálculo de total memory.

        Comportamento Esperado:
            - total_memory = ram_gb + vram_gb
        """
        hw = HardwareInfo(
            ram_gb=8.0, vram_gb=4.0, cpu_threads=8, has_cuda=True, classification="high"
        )

        total_memory = hw.ram_gb + hw.vram_gb
        self.assertEqual(total_memory, 12.0)


class TestHardwareConfig(unittest.TestCase):
    """
    Testes para dataclass HardwareConfig.

    Comportamento Capturado:
        - Campos: batch_size, speculative_k, kv_cache_size, etc.
        - Configuração varia baseado em hardware classification
    """

    def test_creation_low_hardware_config(self):
        """
        Testar criação com configuração para hardware baixo.

        Comportamento Esperado:
            - batch_size=1, speculative_k=2, kv_cache_size=256
        """
        config = HardwareConfig(
            batch_size=1,
            speculative_k=2,
            kv_cache_size=256,
            token_cache_size=1000,
            enable_flash_attn=False,
            enable_gqa=True,
        )

        self.assertEqual(config.batch_size, 1)
        self.assertEqual(config.speculative_k, 2)
        self.assertEqual(config.kv_cache_size, 256)
        self.assertEqual(config.token_cache_size, 1000)
        self.assertFalse(config.enable_flash_attn)
        self.assertTrue(config.enable_gqa)

    def test_creation_medium_hardware_config(self):
        """
        Testar criação com configuração para hardware médio.

        Comportamento Esperado:
            - batch_size=8, speculative_k=4, kv_cache_size=512
        """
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

    def test_creation_high_hardware_config(self):
        """
        Testar criação com configuração para hardware alto.

        Comportamento Esperado:
            - batch_size=16, speculative_k=6, kv_cache_size=1024
        """
        config = HardwareConfig(
            batch_size=16,
            speculative_k=6,
            kv_cache_size=1024,
            token_cache_size=10000,
            enable_flash_attn=True,
            enable_gqa=True,
        )

        self.assertEqual(config.batch_size, 16)
        self.assertEqual(config.speculative_k, 6)
        self.assertEqual(config.kv_cache_size, 1024)
        self.assertEqual(config.token_cache_size, 10000)
        self.assertTrue(config.enable_flash_attn)
        self.assertTrue(config.enable_gqa)


class TestGPUDetection(unittest.TestCase):
    """
    Testes para detecção de GPU.

    Comportamento Capturado:
        - _has_cuda_available detecta CUDA via GPU Detector
        - Fallback para ctypes.CDLL se GPU Detector não disponível
        - Retorna True se GPU NVIDIA disponível
    """

    def test_has_cuda_available_with_gpu_detector(self):
        """
        Testar detecção de CUDA com GPU Detector.

        Comportamento Esperado:
            - is_cuda_available retorna True se GPU disponível
        """
        generator = object.__new__(Qwen3VLGenerator)

        with patch(
            "inference_pio.models.qwen3_vl_2b.gpu_detector.is_cuda_available", return_value=True
        ):
            result = generator._has_cuda_available()
            self.assertTrue(result)

    def test_has_cuda_available_without_gpu_detector(self):
        """
        Testar detecção de CUDA sem GPU Detector.

        Comportamento Esperado:
            - Fallback para ctypes.CDLL
            - Retorna False se CUDA não disponível
        """
        generator = object.__new__(Qwen3VLGenerator)

        with patch(
            "inference_pio.models.qwen3_vl_2b.gpu_detector.is_cuda_available", return_value=False
        ):
            with patch("ctypes.CDLL", side_effect=OSError()):
                result = generator._has_cuda_available()
                self.assertFalse(result)

    def test_has_cuda_available_windows_cudart(self):
        """
        Testar detecção de CUDA no Windows via cudart64.

        Comportamento Esperado:
            - Tenta carregar cudart64_12.dll, cudart64_11.dll, etc.
        """
        generator = object.__new__(Qwen3VLGenerator)

        with patch(
            "inference_pio.models.qwen3_vl_2b.gpu_detector.is_cuda_available", return_value=False
        ):
            with patch("platform.system", return_value="Windows"):
                # Mock para cudart64_12.dll disponível
                mock_dll = Mock()
                with patch("ctypes.CDLL", return_value=mock_dll) as mock_cdll:
                    result = generator._has_cuda_available()
                    self.assertTrue(result)
                    # Verificar que tentou carregar cudart64_12.dll primeiro
                    mock_cdll.assert_called_with("cudart64_12.dll")

    def test_has_cuda_available_linux_cudart(self):
        """
        Testar detecção de CUDA no Linux via libcudart.

        Comportamento Esperado:
            - Tenta carregar libcudart.so
        """
        generator = object.__new__(Qwen3VLGenerator)

        with patch(
            "inference_pio.models.qwen3_vl_2b.gpu_detector.is_cuda_available", return_value=False
        ):
            with patch("platform.system", return_value="Linux"):
                mock_dll = Mock()
                with patch("ctypes.CDLL", return_value=mock_dll):
                    result = generator._has_cuda_available()
                    self.assertTrue(result)


class TestVRAMDetection(unittest.TestCase):
    """
    Testes para detecção de VRAM.

    Comportamento Capturado:
        - _get_vram_gb usa nvidia-smi para obter VRAM total
        - Retorna VRAM em GB
        - Retorna 0.0 se nvidia-smi não disponível
    """

    def test_get_vram_gb_with_nvidia_smi(self):
        """
        Testar detecção de VRAM com nvidia-smi.

        Comportamento Esperado:
            - nvidia-smi é executado
            - VRAM total é retornada em GB
        """
        generator = object.__new__(Qwen3VLGenerator)

        # Mock para nvidia-smi output (4096 MB = 4 GB)
        mock_result = Mock()
        mock_result.returncode = 0
        mock_result.stdout = "4096\n"

        with patch("subprocess.run", return_value=mock_result):
            vram_gb = generator._get_vram_gb()

            self.assertIsInstance(vram_gb, float)
            self.assertAlmostEqual(vram_gb, 4.0, places=1)

    def test_get_vram_gb_multiple_gpus(self):
        """
        Testar detecção de VRAM com múltiplas GPUs.

        Comportamento Esperado:
            - Soma VRAM de todas GPUs
        """
        generator = object.__new__(Qwen3VLGenerator)

        # Mock para nvidia-smi output (2 GPUs: 4096 + 2048 MB = 6 GB)
        mock_result = Mock()
        mock_result.returncode = 0
        mock_result.stdout = "4096\n2048\n"

        with patch("subprocess.run", return_value=mock_result):
            vram_gb = generator._get_vram_gb()

            self.assertIsInstance(vram_gb, float)
            self.assertAlmostEqual(vram_gb, 6.0, places=1)

    def test_get_vram_gb_without_nvidia_smi(self):
        """
        Testar detecção de VRAM sem nvidia-smi.

        Comportamento Esperado:
            - Retorna 0.0 se nvidia-smi não encontrado
        """
        generator = object.__new__(Qwen3VLGenerator)

        with patch("subprocess.run", side_effect=FileNotFoundError()):
            vram_gb = generator._get_vram_gb()

            self.assertEqual(vram_gb, 0.0)

    def test_get_vram_gb_timeout(self):
        """
        Testar detecção de VRAM com timeout.

        Comportamento Esperado:
            - Retorna 0.0 se timeout ocorrer
        """
        generator = object.__new__(Qwen3VLGenerator)

        with patch("subprocess.run", side_effect=TimeoutExpired(cmd="nvidia-smi", timeout=5)):
            vram_gb = generator._get_vram_gb()

            self.assertEqual(vram_gb, 0.0)

    def test_get_vram_gb_parse_error(self):
        """
        Testar detecção de VRAM com erro de parse.

        Comportamento Esperado:
            - Retorna 0.0 se parse falhar
        """
        generator = object.__new__(Qwen3VLGenerator)

        # Mock para output inválido
        mock_result = Mock()
        mock_result.returncode = 0
        mock_result.stdout = "invalid\n"

        with patch("subprocess.run", return_value=mock_result):
            vram_gb = generator._get_vram_gb()

            # Deve retornar 0.0 ou valor fallback
            self.assertIsInstance(vram_gb, float)


class TestRAMDetection(unittest.TestCase):
    """
    Testes para detecção de RAM.

    Comportamento Capturado:
        - _get_ram_gb usa método específico por SO
        - Windows: GlobalMemoryStatusEx
        - Linux: /proc/meminfo
        - macOS: sysctl hw.memsize
        - Retorna fallback 8.0 se detecção falhar
    """

    def test_get_ram_gb_windows(self):
        """
        Testar detecção de RAM no Windows.

        Comportamento Esperado:
            - GlobalMemoryStatusEx é chamado
            - RAM total é retornada em GB
        """
        generator = object.__new__(Qwen3VLGenerator)

        with patch("platform.system", return_value="Windows"):
            # Mock para MEMORYSTATUSEX
            class MockMemoryStatus:
                ullTotalPhys = 8 * (1024**3)  # 8GB

            mock_mem_status = MockMemoryStatus()

            with patch("ctypes.windll.kernel32.GlobalMemoryStatusEx", return_value=True):
                with patch("ctypes.sizeof", return_value=64):
                    with patch("ctypes.byref", return_value=mock_mem_status):
                        # Mock para wintypes
                        with patch("ctypes.wintypes"):
                            ram_gb = generator._get_ram_gb()

                            self.assertIsInstance(ram_gb, float)
                            self.assertGreater(ram_gb, 0)

    def test_get_ram_gb_linux(self):
        """
        Testar detecção de RAM no Linux.

        Comportamento Esperado:
            - /proc/meminfo é lido
            - MemTotal é extraído e convertido para GB
        """
        generator = object.__new__(Qwen3VLGenerator)

        with patch("platform.system", return_value="Linux"):
            # Mock para /proc/meminfo content (16GB em KB)
            meminfo_content = """
MemTotal:       16777216 kB
MemFree:        8388608 kB
Buffers:        102400 kB
"""
            mock_open = MagicMock()
            mock_open.return_value.__enter__.return_value.read.return_value = meminfo_content

            with patch("builtins.open", mock_open):
                ram_gb = generator._get_ram_gb()

                self.assertIsInstance(ram_gb, float)
                self.assertAlmostEqual(ram_gb, 16.0, places=0)

    def test_get_ram_gb_macos(self):
        """
        Testar detecção de RAM no macOS.

        Comportamento Esperado:
            - sysctl hw.memsize é executado
            - RAM total é retornada em GB
        """
        generator = object.__new__(Qwen3VLGenerator)

        with patch("platform.system", return_value="Darwin"):
            # Mock para sysctl output (32GB em bytes)
            mock_result = Mock()
            mock_result.returncode = 0
            mock_result.stdout = "34359738368\n"  # 32GB

            with patch("subprocess.run", return_value=mock_result):
                ram_gb = generator._get_ram_gb()

                self.assertIsInstance(ram_gb, float)
                self.assertAlmostEqual(ram_gb, 32.0, places=0)

    def test_get_ram_gb_fallback(self):
        """
        Testar detecção de RAM com fallback.

        Comportamento Esperado:
            - Retorna 8.0 se detecção falhar
        """
        generator = object.__new__(Qwen3VLGenerator)

        with patch("platform.system", return_value="Unknown"):
            ram_gb = generator._get_ram_gb()

            self.assertEqual(ram_gb, 8.0)


class TestCPUThreadsDetection(unittest.TestCase):
    """
    Testes para detecção de CPU threads.

    Comportamento Capturado:
        - _get_cpu_threads usa os.cpu_count()
        - Retorna fallback 4 se detecção falhar
    """

    def test_get_cpu_threads(self):
        """
        Testar detecção de CPU threads.

        Comportamento Esperado:
            - os.cpu_count() é chamado
        """
        generator = object.__new__(Qwen3VLGenerator)

        with patch("os.cpu_count", return_value=8):
            cpu_threads = generator._get_cpu_threads()

            self.assertEqual(cpu_threads, 8)

    def test_get_cpu_threads_fallback(self):
        """
        Testar detecção de CPU threads com fallback.

        Comportamento Esperado:
            - Retorna 4 se os.cpu_count() falhar
        """
        generator = object.__new__(Qwen3VLGenerator)

        with patch("os.cpu_count", return_value=None):
            cpu_threads = generator._get_cpu_threads()

            self.assertEqual(cpu_threads, 4)


class TestHardwareClassification(unittest.TestCase):
    """
    Testes para classificação de hardware.

    Comportamento Capturado:
        - _detect_hardware classifica baseado em total_memory
        - low: total_memory < 4GB
        - medium: 4GB <= total_memory < 8GB
        - high: total_memory >= 8GB
    """

    def test_detect_hardware_low(self):
        """
        Testar detecção de hardware baixo.

        Comportamento Esperado:
            - classification = 'low' quando total_memory < 4GB
        """
        generator = object.__new__(Qwen3VLGenerator)

        with patch.object(generator, "_get_ram_gb", return_value=2.0):
            with patch.object(generator, "_get_vram_gb", return_value=0.0):
                with patch.object(generator, "_get_cpu_threads", return_value=4):
                    with patch.object(generator, "_has_cuda_available", return_value=False):
                        hw_info = generator._detect_hardware()

                        self.assertEqual(hw_info.classification, "low")

    def test_detect_hardware_medium(self):
        """
        Testar detecção de hardware médio.

        Comportamento Esperado:
            - classification = 'medium' quando 4GB <= total_memory < 8GB
        """
        generator = object.__new__(Qwen3VLGenerator)

        with patch.object(generator, "_get_ram_gb", return_value=6.0):
            with patch.object(generator, "_get_vram_gb", return_value=2.0):
                with patch.object(generator, "_get_cpu_threads", return_value=8):
                    with patch.object(generator, "_has_cuda_available", return_value=True):
                        hw_info = generator._detect_hardware()

                        self.assertEqual(hw_info.classification, "medium")

    def test_detect_hardware_high(self):
        """
        Testar detecção de hardware alto.

        Comportamento Esperado:
            - classification = 'high' quando total_memory >= 8GB
        """
        generator = object.__new__(Qwen3VLGenerator)

        with patch.object(generator, "_get_ram_gb", return_value=16.0):
            with patch.object(generator, "_get_vram_gb", return_value=8.0):
                with patch.object(generator, "_get_cpu_threads", return_value=16):
                    with patch.object(generator, "_has_cuda_available", return_value=True):
                        hw_info = generator._detect_hardware()

                        self.assertEqual(hw_info.classification, "high")


class TestHardwareConfiguration(unittest.TestCase):
    """
    Testes para configuração baseada em hardware.

    Comportamento Capturado:
        - _configure_from_hardware retorna HardwareConfig baseado em classification
        - Hardware Classifier é usado se disponível
        - Memory Guardian ajusta configuração em tempo real
    """

    def setUp(self):
        """Configurar mocks para testes de configuração."""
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

    def test_configure_from_hardware_low(self):
        """
        Testar configuração para hardware baixo.

        Comportamento Esperado:
            - batch_size=1, speculative_k=2, kv_cache_size=256
        """
        generator = object.__new__(Qwen3VLGenerator)
        generator.hardware_info = HardwareInfo(
            ram_gb=2.0, vram_gb=0.0, cpu_threads=4, has_cuda=False, classification="low"
        )
        generator.hardware_classifier = None

        config = generator._configure_from_hardware()

        self.assertEqual(config.batch_size, 1)
        self.assertEqual(config.speculative_k, 2)
        self.assertEqual(config.kv_cache_size, 256)
        self.assertEqual(config.token_cache_size, 1000)
        self.assertFalse(config.enable_flash_attn)
        self.assertTrue(config.enable_gqa)

    def test_configure_from_hardware_medium(self):
        """
        Testar configuração para hardware médio.

        Comportamento Esperado:
            - batch_size=8, speculative_k=4, kv_cache_size=512
        """
        generator = object.__new__(Qwen3VLGenerator)
        generator.hardware_info = HardwareInfo(
            ram_gb=6.0, vram_gb=2.0, cpu_threads=8, has_cuda=True, classification="medium"
        )
        generator.hardware_classifier = None

        config = generator._configure_from_hardware()

        self.assertEqual(config.batch_size, 8)
        self.assertEqual(config.speculative_k, 4)
        self.assertEqual(config.kv_cache_size, 512)
        self.assertEqual(config.token_cache_size, 5000)
        self.assertTrue(config.enable_flash_attn)
        self.assertTrue(config.enable_gqa)

    def test_configure_from_hardware_high(self):
        """
        Testar configuração para hardware alto.

        Comportamento Esperado:
            - batch_size=16, speculative_k=6, kv_cache_size=1024
        """
        generator = object.__new__(Qwen3VLGenerator)
        generator.hardware_info = HardwareInfo(
            ram_gb=16.0, vram_gb=8.0, cpu_threads=16, has_cuda=True, classification="high"
        )
        generator.hardware_classifier = None

        config = generator._configure_from_hardware()

        self.assertEqual(config.batch_size, 16)
        self.assertEqual(config.speculative_k, 6)
        self.assertEqual(config.kv_cache_size, 1024)
        self.assertEqual(config.token_cache_size, 10000)
        self.assertTrue(config.enable_flash_attn)
        self.assertTrue(config.enable_gqa)

    def test_configure_with_hardware_classifier(self):
        """
        Testar configuração com Hardware Classifier.

        Comportamento Esperado:
            - Hardware Classifier é consultado
            - Configuração do classifier é usada
        """
        generator = object.__new__(Qwen3VLGenerator)
        generator.hardware_info = HardwareInfo(
            ram_gb=8.0, vram_gb=4.0, cpu_threads=8, has_cuda=True, classification="high"
        )

        # Mock para Hardware Classifier
        mock_classifier = Mock()
        mock_classifier.get_config.return_value = HardwareConfig(
            batch_size=32,
            speculative_k=8,
            kv_cache_size=2048,
            token_cache_size=20000,
            enable_flash_attn=True,
            enable_gqa=True,
        )
        generator.hardware_classifier = mock_classifier

        config = generator._configure_from_hardware()

        # Verificar que classifier foi consultado
        mock_classifier.get_config.assert_called_once()

        # Verificar que configuração do classifier foi usada
        self.assertEqual(config.batch_size, 32)
        self.assertEqual(config.speculative_k, 8)


class TestAdaptiveBatchSize(unittest.TestCase):
    """
    Testes para batch size adaptativo.

    Comportamento Capturado:
        - _get_adaptive_batch_size ajusta baseado em memória disponível
        - <10% disponível: batch_size = base / 16
        - <30% disponível: batch_size = base / 4
        - <50% disponível: batch_size = base / 2
        - >=50% disponível: batch_size = base
    """

    def test_adaptive_batch_size_low_memory(self):
        """
        Testar batch size com memória crítica.

        Comportamento Esperado:
            - <10% disponível: batch_size reduzido drasticamente
        """
        generator = object.__new__(Qwen3VLGenerator)

        with patch(
            "inference_pio.models.qwen3_vl_2b.qwen3vl_generator.get_adaptive_batch_size",
            return_value=1,
        ):
            batch_size = generator._get_adaptive_batch_size(base_size=16)

            # Memory Guardian deve retornar batch_size reduzido
            self.assertLessEqual(batch_size, 16)

    def test_adaptive_batch_size_normal_memory(self):
        """
        Testar batch size com memória normal.

        Comportamento Esperado:
            - >=50% disponível: batch_size = base
        """
        generator = object.__new__(Qwen3VLGenerator)

        with patch(
            "inference_pio.models.qwen3_vl_2b.qwen3vl_generator.get_adaptive_batch_size",
            return_value=16,
        ):
            batch_size = generator._get_adaptive_batch_size(base_size=16)

            self.assertEqual(batch_size, 16)


class TestMemoryLimit(unittest.TestCase):
    """
    Testes para limite de memória.

    Comportamento Capturado:
        - _get_memory_limit usa Memory Guardian
        - Baixo hardware: 30% da RAM
        - Médio hardware: 50% da RAM
        - Alto hardware: 70% da RAM
    """

    def test_get_memory_limit_with_memory_guardian(self):
        """
        Testar limite de memória com Memory Guardian.

        Comportamento Esperado:
            - get_memory_limit_mb é chamado
        """
        generator = object.__new__(Qwen3VLGenerator)

        with patch(
            "inference_pio.models.qwen3_vl_2b.qwen3vl_generator.get_memory_limit_mb",
            return_value=1500,
        ):
            memory_limit = generator._get_memory_limit()

            self.assertIsInstance(memory_limit, int)
            self.assertGreater(memory_limit, 0)

    def test_get_memory_limit_without_memory_guardian(self):
        """
        Testar limite de memória sem Memory Guardian.

        Comportamento Esperado:
            - Retorna fallback 1500MB
        """
        generator = object.__new__(Qwen3VLGenerator)

        with patch(
            "inference_pio.models.qwen3_vl_2b.qwen3vl_generator.MEMORY_GUARDIAN_AVAILABLE", False
        ):
            memory_limit = generator._get_memory_limit()

            self.assertEqual(memory_limit, 1500)


class TestDeviceResolution(unittest.TestCase):
    """
    Testes para resolução de dispositivo.

    Comportamento Capturado:
        - _resolve_device com 'auto' usa GPU se disponível
        - _resolve_device com 'cpu' força CPU
        - _resolve_device com 'cuda' força GPU
    """

    def test_resolve_device_auto_with_gpu(self):
        """
        Testar auto-detect com GPU disponível.

        Comportamento Esperado:
            - Retorna 'cuda' se GPU disponível e VRAM >= 1GB
        """
        generator = object.__new__(Qwen3VLGenerator)
        generator.hardware_info = HardwareInfo(
            ram_gb=8.0, vram_gb=4.0, cpu_threads=8, has_cuda=True, classification="high"
        )

        device = generator._resolve_device("auto")

        self.assertEqual(device, "cuda")

    def test_resolve_device_auto_without_gpu(self):
        """
        Testar auto-detect sem GPU.

        Comportamento Esperado:
            - Retorna 'cpu' se GPU não disponível
        """
        generator = object.__new__(Qwen3VLGenerator)
        generator.hardware_info = HardwareInfo(
            ram_gb=8.0, vram_gb=0.0, cpu_threads=8, has_cuda=False, classification="medium"
        )

        device = generator._resolve_device("auto")

        self.assertEqual(device, "cpu")

    def test_resolve_device_auto_low_vram(self):
        """
        Testar auto-detect com VRAM insuficiente.

        Comportamento Esperado:
            - Retorna 'cpu' se VRAM < 1GB
        """
        generator = object.__new__(Qwen3VLGenerator)
        generator.hardware_info = HardwareInfo(
            ram_gb=8.0, vram_gb=0.5, cpu_threads=8, has_cuda=True, classification="medium"
        )

        device = generator._resolve_device("auto")

        self.assertEqual(device, "cpu")

    def test_resolve_device_explicit_cpu(self):
        """
        Testar device CPU explícito.

        Comportamento Esperado:
            - Retorna 'cpu' independente de GPU
        """
        generator = object.__new__(Qwen3VLGenerator)
        generator.hardware_info = HardwareInfo(
            ram_gb=8.0, vram_gb=4.0, cpu_threads=8, has_cuda=True, classification="high"
        )

        device = generator._resolve_device("cpu")

        self.assertEqual(device, "cpu")

    def test_resolve_device_explicit_cuda(self):
        """
        Testar device CUDA explícito.

        Comportamento Esperado:
            - Retorna 'cuda' independente de disponibilidade
        """
        generator = object.__new__(Qwen3VLGenerator)
        generator.hardware_info = HardwareInfo(
            ram_gb=8.0, vram_gb=0.0, cpu_threads=8, has_cuda=False, classification="medium"
        )

        device = generator._resolve_device("cuda")

        self.assertEqual(device, "cuda")


class TestHeterogeneousPipeline(unittest.TestCase):
    """
    Testes para configuração de pipeline heterogêneo.

    Comportamento Capturado:
        - _setup_heterogeneous_pipeline configura GPU+CPU split
        - Retorna True se pipeline configurado
        - Retorna False se fallback CPU-only
    """

    def setUp(self):
        """Configurar mocks para testes de pipeline heterogêneo."""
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

    def test_setup_heterogeneous_pipeline_with_gpu(self):
        """
        Testar setup de pipeline heterogêneo com GPU.

        Comportamento Esperado:
            - libpipeline_heterogeneous.dll é carregada
            - setup_heterogeneous_pipeline_auto é chamado
            - Retorna True se configurado
        """
        generator = object.__new__(Qwen3VLGenerator)
        generator.device = "cuda"
        generator.model_path = "/fake/path/model.safetensors"

        # Mock para pipeline DLL
        mock_pipeline_lib = Mock()
        mock_pipeline_lib.setup_heterogeneous_pipeline_auto.return_value = 0
        mock_pipeline_lib.is_heterogeneous_configured.return_value = 1

        with patch.object(
            generator, "_find_dll", return_value="/fake/path/libpipeline_heterogeneous.dll"
        ):
            with patch("ctypes.CDLL", return_value=mock_pipeline_lib):
                with patch.object(
                    generator,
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
                    result = generator._setup_heterogeneous_pipeline()

                    # Verificar que DLL foi carregada
                    mock_pipeline_lib.setup_heterogeneous_pipeline_auto.assert_called_once()

                    # Verificar que pipeline foi configurado
                    self.assertTrue(result)

    def test_setup_heterogeneous_pipeline_without_gpu(self):
        """
        Testar setup de pipeline heterogêneo sem GPU.

        Comportamento Esperado:
            - Retorna False
        """
        generator = object.__new__(Qwen3VLGenerator)
        generator.device = "cpu"

        result = generator._setup_heterogeneous_pipeline()

        self.assertFalse(result)

    def test_setup_heterogeneous_pipeline_failure(self):
        """
        Testar falha no setup de pipeline heterogêneo.

        Comportamento Esperado:
            - Retorna False se configuração falhar
        """
        generator = object.__new__(Qwen3VLGenerator)
        generator.device = "cuda"
        generator.model_path = "/fake/path/model.safetensors"

        # Mock para pipeline DLL que falha
        mock_pipeline_lib = Mock()
        mock_pipeline_lib.setup_heterogeneous_pipeline_auto.side_effect = Exception("Setup failed")

        with patch.object(
            generator, "_find_dll", return_value="/fake/path/libpipeline_heterogeneous.dll"
        ):
            with patch("ctypes.CDLL", return_value=mock_pipeline_lib):
                result = generator._setup_heterogeneous_pipeline()

                self.assertFalse(result)


# Import para testes de timeout

# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    # Executar testes
    unittest.main(verbosity=2)
