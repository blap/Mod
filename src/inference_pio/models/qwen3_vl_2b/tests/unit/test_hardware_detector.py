#!/usr/bin/env python3
"""
Testes unitários para HardwareDetector.

Testa a lógica de detecção de hardware e configuração recomendada.
"""

from inference_pio.models.qwen3_vl_2b.utils.hardware_detector import (
    HardwareConfig,
    HardwareDetector,
    HardwareInfo,
)
import os
import sys
import unittest
from unittest.mock import MagicMock, mock_open, patch

# Adicionar path para imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


class TestHardwareInfo(unittest.TestCase):
    """Testes para dataclass HardwareInfo."""

    def test_create_hardware_info(self):
        """Testar criação de HardwareInfo."""
        info = HardwareInfo(
            ram_gb=8.0, vram_gb=2.0, cpu_threads=8, has_cuda=True, classification="medium"
        )

        self.assertEqual(info.ram_gb, 8.0)
        self.assertEqual(info.vram_gb, 2.0)
        self.assertEqual(info.cpu_threads, 8)
        self.assertTrue(info.has_cuda)
        self.assertEqual(info.classification, "medium")


class TestHardwareConfig(unittest.TestCase):
    """Testes para dataclass HardwareConfig."""

    def test_create_hardware_config(self):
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


class TestHardwareDetectorDetect(unittest.TestCase):
    """Testes para método detect()."""

    def setUp(self):
        """Configurar testes."""
        self.detector = HardwareDetector()

    @patch.object(HardwareDetector, "_get_ram_gb", return_value=8.0)
    @patch.object(HardwareDetector, "_get_vram_gb", return_value=2.0)
    @patch.object(HardwareDetector, "_get_cpu_threads", return_value=8)
    @patch.object(HardwareDetector, "_has_cuda_available", return_value=True)
    def test_detect_returns_hardware_info(self, mock_cuda, mock_threads, mock_vram, mock_ram):
        """Testar que detect() retorna HardwareInfo com valores corretos."""
        info = self.detector.detect()

        # Verificar tipo de retorno
        self.assertIsInstance(info, HardwareInfo)

        # Verificar valores
        self.assertEqual(info.ram_gb, 8.0)
        self.assertEqual(info.vram_gb, 2.0)
        self.assertEqual(info.cpu_threads, 8)
        self.assertTrue(info.has_cuda)

        # Verificar chamadas
        mock_ram.assert_called_once()
        mock_vram.assert_called_once()
        mock_threads.assert_called_once()
        mock_cuda.assert_called_once()

    @patch.object(HardwareDetector, "_get_ram_gb", return_value=2.0)
    @patch.object(HardwareDetector, "_get_vram_gb", return_value=0.0)
    @patch.object(HardwareDetector, "_get_cpu_threads", return_value=4)
    @patch.object(HardwareDetector, "_has_cuda_available", return_value=False)
    def test_detect_classification_low(self, mock_cuda, mock_threads, mock_vram, mock_ram):
        """Testar classificação 'low' (< 4GB total)."""
        info = self.detector.detect()

        self.assertEqual(info.classification, "low")
        # 2.0 + 0.0 = 2.0 < 4

    @patch.object(HardwareDetector, "_get_ram_gb", return_value=6.0)
    @patch.object(HardwareDetector, "_get_vram_gb", return_value=1.0)
    @patch.object(HardwareDetector, "_get_cpu_threads", return_value=6)
    @patch.object(HardwareDetector, "_has_cuda_available", return_value=True)
    def test_detect_classification_medium(self, mock_cuda, mock_threads, mock_vram, mock_ram):
        """Testar classificação 'medium' (4-8GB total)."""
        info = self.detector.detect()

        self.assertEqual(info.classification, "medium")
        # 6.0 + 1.0 = 7.0, 4 <= 7.0 < 8

    @patch.object(HardwareDetector, "_get_ram_gb", return_value=16.0)
    @patch.object(HardwareDetector, "_get_vram_gb", return_value=8.0)
    @patch.object(HardwareDetector, "_get_cpu_threads", return_value=16)
    @patch.object(HardwareDetector, "_has_cuda_available", return_value=True)
    def test_detect_classification_high(self, mock_cuda, mock_threads, mock_vram, mock_ram):
        """Testar classificação 'high' (>= 8GB total)."""
        info = self.detector.detect()

        self.assertEqual(info.classification, "high")
        # 16.0 + 8.0 = 24.0 >= 8


class TestHardwareDetectorGetRecommendedConfig(unittest.TestCase):
    """Testes para método get_recommended_config()."""

    def setUp(self):
        """Configurar testes."""
        self.detector = HardwareDetector()

    @patch.object(HardwareDetector, "detect")
    def test_get_recommended_config_low_hardware(self, mock_detect):
        """Testar configuração para hardware 'low'."""
        # Mock para retornar hardware low
        mock_detect.return_value = HardwareInfo(
            ram_gb=2.0, vram_gb=0.0, cpu_threads=4, has_cuda=False, classification="low"
        )

        config = self.detector.get_recommended_config()

        self.assertIsInstance(config, HardwareConfig)
        self.assertEqual(config.batch_size, 1)
        self.assertEqual(config.speculative_k, 2)
        self.assertEqual(config.kv_cache_size, 256)
        self.assertEqual(config.token_cache_size, 1000)
        self.assertFalse(config.enable_flash_attn)
        self.assertTrue(config.enable_gqa)

    @patch.object(HardwareDetector, "detect")
    def test_get_recommended_config_medium_hardware(self, mock_detect):
        """Testar configuração para hardware 'medium'."""
        # Mock para retornar hardware medium
        mock_detect.return_value = HardwareInfo(
            ram_gb=6.0, vram_gb=1.0, cpu_threads=6, has_cuda=True, classification="medium"
        )

        config = self.detector.get_recommended_config()

        self.assertIsInstance(config, HardwareConfig)
        self.assertEqual(config.batch_size, 8)
        self.assertEqual(config.speculative_k, 4)
        self.assertEqual(config.kv_cache_size, 512)
        self.assertEqual(config.token_cache_size, 5000)
        self.assertTrue(config.enable_flash_attn)
        self.assertTrue(config.enable_gqa)

    @patch.object(HardwareDetector, "detect")
    def test_get_recommended_config_high_hardware(self, mock_detect):
        """Testar configuração para hardware 'high'."""
        # Mock para retornar hardware high
        mock_detect.return_value = HardwareInfo(
            ram_gb=16.0, vram_gb=8.0, cpu_threads=16, has_cuda=True, classification="high"
        )

        config = self.detector.get_recommended_config()

        self.assertIsInstance(config, HardwareConfig)
        self.assertEqual(config.batch_size, 16)
        self.assertEqual(config.speculative_k, 6)
        self.assertEqual(config.kv_cache_size, 1024)
        self.assertEqual(config.token_cache_size, 10000)
        self.assertTrue(config.enable_flash_attn)
        self.assertTrue(config.enable_gqa)


class TestGetRamGb(unittest.TestCase):
    """Testes para método _get_ram_gb()."""

    def setUp(self):
        """Configurar testes."""
        self.detector = HardwareDetector()

    @patch("platform.system", return_value="Windows")
    @patch("ctypes.windll.kernel32.GlobalMemoryStatusEx")
    def test_get_ram_gb_windows(self, mock_global_mem, mock_system):
        """Testar detecção de RAM no Windows."""
        # Mock do MEMORYSTATUSEX
        import ctypes.wintypes

        class MockMemoryStatus(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.wintypes.DWORD),
                ("dwMemoryLoad", ctypes.wintypes.DWORD),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        mock_status = MockMemoryStatus()
        mock_status.ullTotalPhys = 8 * (1024**3)  # 8 GB em bytes

        # Configurar mock para preencher a struct
        def fill_status(ref):
            ref.contents.ullTotalPhys = 8 * (1024**3)
            return True

        mock_global_mem.side_effect = fill_status

        ram_gb = self.detector._get_ram_gb()

        self.assertAlmostEqual(ram_gb, 8.0, places=1)
        mock_system.assert_called_once()
        mock_global_mem.assert_called_once()

    @patch("platform.system", return_value="Linux")
    @patch("builtins.open", new_callable=mock_open, read_data="MemTotal:       16384000 kB")
    def test_get_ram_gb_linux(self, mock_file, mock_system):
        """Testar detecção de RAM no Linux."""
        ram_gb = self.detector._get_ram_gb()

        # 16384000 KB = 16384000 / (1024 * 1024) = 15.625 GB
        expected_gb = 16384000 / (1024 * 1024)
        self.assertAlmostEqual(ram_gb, expected_gb, places=2)
        mock_system.assert_called_once()
        mock_file.assert_called_once_with("/proc/meminfo", "r")

    @patch("platform.system", return_value="Darwin")
    @patch("subprocess.run")
    def test_get_ram_gb_macos(self, mock_subprocess, mock_system):
        """Testar detecção de RAM no macOS."""
        # Mock para sysctl -n hw.memsize
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout.strip.return_value = "17179869184"  # 16 GB em bytes
        mock_subprocess.return_value = mock_result

        ram_gb = self.detector._get_ram_gb()

        self.assertAlmostEqual(ram_gb, 16.0, places=1)
        mock_system.assert_called_once()
        mock_subprocess.assert_called_once()

    @patch("platform.system", return_value="Windows")
    @patch("ctypes.windll.kernel32.GlobalMemoryStatusEx", return_value=False)
    def test_get_ram_gb_windows_fallback(self, mock_global_mem, mock_system):
        """Testar fallback de RAM no Windows quando detecção falha."""
        ram_gb = self.detector._get_ram_gb()

        self.assertEqual(ram_gb, 8.0)  # Fallback
        mock_system.assert_called_once()
        mock_global_mem.assert_called_once()

    @patch("platform.system", return_value="Unknown")
    def test_get_ram_gb_unknown_os(self, mock_system):
        """Testar fallback para OS desconhecido."""
        ram_gb = self.detector._get_ram_gb()

        self.assertEqual(ram_gb, 8.0)  # Fallback
        mock_system.assert_called_once()


class TestGetVramGb(unittest.TestCase):
    """Testes para método _get_vram_gb()."""

    def setUp(self):
        """Configurar testes."""
        self.detector = HardwareDetector()

    @patch("platform.system", return_value="Windows")
    @patch("subprocess.run")
    def test_get_vram_gb_with_nvidia_smi(self, mock_subprocess, mock_system):
        """Testar detecção de VRAM com nvidia-smi disponível."""
        # Mock para nvidia-smi retornando 2048 MB
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout.strip.return_value = "2048"
        mock_subprocess.return_value = mock_result

        vram_gb = self.detector._get_vram_gb()

        self.assertAlmostEqual(vram_gb, 2.0, places=2)
        mock_system.assert_called_once()
        mock_subprocess.assert_called_once()

    @patch("platform.system", return_value="Windows")
    @patch("subprocess.run")
    def test_get_vram_gb_multiple_gpus(self, mock_subprocess, mock_system):
        """Testar detecção de VRAM com múltiplas GPUs."""
        # Mock para nvidia-smi retornando múltiplas GPUs
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout.strip.return_value = "2048\n4096"  # 2GB + 4GB
        mock_subprocess.return_value = mock_result

        vram_gb = self.detector._get_vram_gb()

        # 2048 + 4096 = 6144 MB = 6.0 GB
        self.assertAlmostEqual(vram_gb, 6.0, places=2)

    @patch("platform.system", return_value="Windows")
    @patch("subprocess.run", side_effect=FileNotFoundError)
    def test_get_vram_gb_without_nvidia_smi(self, mock_subprocess, mock_system):
        """Testar fallback quando nvidia-smi não encontrado."""
        vram_gb = self.detector._get_vram_gb()

        self.assertEqual(vram_gb, 0.0)
        mock_system.assert_called_once()
        mock_subprocess.assert_called_once()

    @patch("platform.system", return_value="Windows")
    @patch("subprocess.run")
    def test_get_vram_gb_timeout(self, mock_subprocess, mock_system):
        """Testar fallback quando nvidia-smi timeout."""
        import subprocess

        mock_subprocess.side_effect = subprocess.TimeoutExpired(cmd="nvidia-smi", timeout=5)

        vram_gb = self.detector._get_vram_gb()

        self.assertEqual(vram_gb, 0.0)
        mock_system.assert_called_once()
        mock_subprocess.assert_called_once()

    @patch("platform.system", return_value="Linux")
    @patch("subprocess.run")
    def test_get_vram_gb_linux(self, mock_subprocess, mock_system):
        """Testar detecção de VRAM no Linux."""
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout.strip.return_value = "4096"
        mock_subprocess.return_value = mock_result

        vram_gb = self.detector._get_vram_gb()

        self.assertAlmostEqual(vram_gb, 4.0, places=2)


class TestGetCpuThreads(unittest.TestCase):
    """Testes para método _get_cpu_threads()."""

    def setUp(self):
        """Configurar testes."""
        self.detector = HardwareDetector()

    @patch("os.cpu_count", return_value=8)
    def test_get_cpu_threads(self, mock_cpu_count):
        """Testar detecção de threads CPU."""
        threads = self.detector._get_cpu_threads()

        self.assertEqual(threads, 8)
        mock_cpu_count.assert_called_once()

    @patch("os.cpu_count", return_value=None)
    def test_get_cpu_threads_none_return(self, mock_cpu_count):
        """Testar fallback quando cpu_count retorna None."""
        threads = self.detector._get_cpu_threads()

        self.assertEqual(threads, 4)  # Fallback

    @patch("os.cpu_count", side_effect=Exception)
    def test_get_cpu_threads_exception(self, mock_cpu_count):
        """Testar fallback quando exceção ocorre."""
        threads = self.detector._get_cpu_threads()

        self.assertEqual(threads, 4)  # Fallback


class TestHasCudaAvailable(unittest.TestCase):
    """Testes para método _has_cuda_available()."""

    def setUp(self):
        """Configurar testes."""
        self.detector = HardwareDetector()

    @patch("inference_pio.models.qwen3_vl_2b.gpu_detector.is_cuda_available", return_value=True)
    def test_has_cuda_available_with_gpu_detector(self, mock_gpu_detector):
        """Testar detecção de CUDA via gpu_detector."""
        has_cuda = self.detector._has_cuda_available()

        self.assertTrue(has_cuda)
        mock_gpu_detector.assert_called_once()

    @patch(
        "inference_pio.models.qwen3_vl_2b.gpu_detector.is_cuda_available", side_effect=ImportError
    )
    @patch("platform.system", return_value="Windows")
    @patch("ctypes.CDLL")
    def test_has_cuda_available_with_cuda_dll(self, mock_cdll, mock_system, mock_gpu_detector):
        """Testar detecção de CUDA via DLL."""
        # Mock para carregamento bem-sucedido da DLL
        mock_cdll.return_value = MagicMock()

        has_cuda = self.detector._has_cuda_available()

        self.assertTrue(has_cuda)
        mock_gpu_detector.assert_called_once()
        mock_system.assert_called_once()
        mock_cdll.assert_called()

    @patch(
        "inference_pio.models.qwen3_vl_2b.gpu_detector.is_cuda_available", side_effect=ImportError
    )
    @patch("platform.system", return_value="Windows")
    @patch("ctypes.CDLL", side_effect=OSError)
    def test_has_cuda_available_without_cuda(self, mock_cdll, mock_system, mock_gpu_detector):
        """Testar quando CUDA não disponível."""
        has_cuda = self.detector._has_cuda_available()

        self.assertFalse(has_cuda)
        mock_gpu_detector.assert_called_once()
        mock_system.assert_called_once()

    @patch(
        "inference_pio.models.qwen3_vl_2b.gpu_detector.is_cuda_available", side_effect=ImportError
    )
    @patch("platform.system", return_value="Linux")
    @patch("ctypes.CDLL", side_effect=OSError)
    def test_has_cuda_available_linux_without_cuda(self, mock_cdll, mock_system, mock_gpu_detector):
        """Testar detecção de CUDA no Linux sem CUDA."""
        has_cuda = self.detector._has_cuda_available()

        self.assertFalse(has_cuda)
        mock_gpu_detector.assert_called_once()
        # platform.system() é chamado no início do método e no fallback
        self.assertGreaterEqual(mock_system.call_count, 1)


class TestIntegration(unittest.TestCase):
    """Testes de integração para HardwareDetector."""

    def test_full_detection_flow(self):
        """Testar fluxo completo de detecção."""
        detector = HardwareDetector()

        # Detectar hardware
        info = detector.detect()

        # Verificar que info foi populado
        self.assertIsInstance(info, HardwareInfo)
        self.assertGreater(info.ram_gb, 0)
        self.assertGreaterEqual(info.vram_gb, 0)
        self.assertGreater(info.cpu_threads, 0)
        self.assertIn(info.classification, ["low", "medium", "high"])

        # Obter configuração
        config = detector.get_recommended_config()

        # Verificar que config foi populado
        self.assertIsInstance(config, HardwareConfig)
        self.assertGreater(config.batch_size, 0)
        self.assertGreater(config.speculative_k, 0)
        self.assertGreater(config.kv_cache_size, 0)
        self.assertGreater(config.token_cache_size, 0)

    @patch.object(HardwareDetector, "_get_ram_gb", return_value=4.0)
    @patch.object(HardwareDetector, "_get_vram_gb", return_value=4.0)
    @patch.object(HardwareDetector, "_get_cpu_threads", return_value=8)
    @patch.object(HardwareDetector, "_has_cuda_available", return_value=True)
    def test_config_matches_classification(self, mock_cuda, mock_threads, mock_vram, mock_ram):
        """Testar que configuração corresponde à classificação."""
        detector = HardwareDetector()
        info = detector.detect()
        config = detector.get_recommended_config()

        # 4.0 + 4.0 = 8.0 -> 'high'
        self.assertEqual(info.classification, "high")

        # Config deve ser para hardware high
        self.assertEqual(config.batch_size, 16)
        self.assertEqual(config.speculative_k, 6)
        self.assertTrue(config.enable_flash_attn)
        self.assertTrue(config.enable_gqa)


if __name__ == "__main__":
    unittest.main()
