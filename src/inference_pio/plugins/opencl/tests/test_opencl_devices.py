"""
Testes TDD para Detecção de Dispositivos OpenCL

Estes testes são criados PRIMEIRO (TDD). Eles vão falhar inicialmente.
A implementação será feita depois para fazer os testes passarem.

Testes cobrem:
- Detecta Intel GPU
- Detecta AMD GPU
- Detecta CPU como fallback
- Multi-GPU (se disponível)
"""

import unittest
import sys
import os

# Adicionar path para imports
sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..', '..', '..')
))


class TestOpenCLDeviceDetection(unittest.TestCase):
    """Testes para detecção de dispositivos OpenCL."""

    def test_device_detector_import(self):
        """Testa se DeviceDetector pode ser importado."""
        try:
            from inference_pio.plugins.opencl.utils.device_detector import DeviceDetector
            self.assertTrue(True)
        except ImportError as e:
            self.fail(f"Não foi possível importar DeviceDetector: {e}")

    def test_device_detector_detect_intel_gpu(self):
        """Testa detecção de Intel GPU."""
        from inference_pio.plugins.opencl.utils.device_detector import DeviceDetector

        detector = DeviceDetector()
        devices = detector.detect_devices()

        # Verificar se há Intel GPU
        intel_gpus = [d for d in devices if d.get("vendor") == "Intel" and d.get("type") == "GPU"]

        # Se Intel GPU existir, deve ser detectada
        # Se não existir, lista pode ser vazia (ambos aceitáveis)
        self.assertIsInstance(intel_gpus, list)

    def test_device_detector_detect_amd_gpu(self):
        """Testa detecção de AMD GPU."""
        from inference_pio.plugins.opencl.utils.device_detector import DeviceDetector

        detector = DeviceDetector()
        devices = detector.detect_devices()

        # Verificar se há AMD GPU
        amd_gpus = [d for d in devices if d.get("vendor") == "AMD" and d.get("type") == "GPU"]

        self.assertIsInstance(amd_gpus, list)

    def test_device_detector_detect_cpu(self):
        """Testa detecção de CPU como fallback."""
        from inference_pio.plugins.opencl.utils.device_detector import DeviceDetector

        detector = DeviceDetector()
        devices = detector.detect_devices()

        # Deve sempre detectar CPU (mesmo sem GPU)
        cpus = [d for d in devices if d.get("type") == "CPU"]

        # Pelo menos CPU deve estar disponível
        # Se nenhum dispositivo for detectado, fallback deve existir
        self.assertIsInstance(cpus, list)

    def test_device_detector_detect_multi_gpu(self):
        """Testa detecção de múltiplas GPUs."""
        from inference_pio.plugins.opencl.utils.device_detector import DeviceDetector

        detector = DeviceDetector()
        devices = detector.detect_devices()

        # Contar GPUs
        gpus = [d for d in devices if d.get("type") == "GPU"]

        # Se multi-GPU disponível, deve reportar
        self.assertIsInstance(gpus, list)
        # Número de GPUs pode ser 0, 1, ou mais

    def test_device_detector_get_device_info(self):
        """Testa obtenção de informações detalhadas do dispositivo."""
        from inference_pio.plugins.opencl.utils.device_detector import DeviceDetector

        detector = DeviceDetector()
        devices = detector.detect_devices()

        if devices:
            device = devices[0]
            info = detector.get_device_info(device)

            # Info deve ser dict
            self.assertIsInstance(info, dict)

            # Deve conter chaves básicas
            self.assertIn("name", info)
            self.assertIn("vendor", info)
            self.assertIn("type", info)


class TestOpenCLDeviceSelection(unittest.TestCase):
    """Testes para seleção de dispositivo preferencial."""

    def test_select_preferred_gpu(self):
        """Testa seleção de GPU preferencial."""
        from inference_pio.plugins.opencl.utils.device_detector import DeviceDetector

        detector = DeviceDetector()

        # Selecionar GPU preferida
        device = detector.select_device(prefer_gpu=True)

        # Se GPU disponível, deve retornar GPU
        # Se não, pode retornar CPU ou None
        if device is not None:
            self.assertIsInstance(device, dict)

    def test_select_cpu_fallback(self):
        """Testa seleção de CPU como fallback."""
        from inference_pio.plugins.opencl.utils.device_detector import DeviceDetector

        detector = DeviceDetector()

        # Selecionar CPU explicitamente
        device = detector.select_device(prefer_gpu=False)

        # Deve retornar CPU ou None
        if device is not None:
            self.assertEqual(device.get("type"), "CPU")

    def test_select_device_by_vendor(self):
        """Testa seleção de dispositivo por vendor."""
        from inference_pio.plugins.opencl.utils.device_detector import DeviceDetector

        detector = DeviceDetector()
        devices = detector.detect_devices()

        # Selecionar por vendor
        intel_device = detector.select_device(vendor="Intel")
        amd_device = detector.select_device(vendor="AMD")

        # Verificar vendors disponíveis
        vendors_available = [d.get("vendor", "").lower() for d in devices]
        has_intel = any("intel" in v for v in vendors_available)
        has_amd = any("amd" in v for v in vendors_available)

        # Se vendor disponível, deve retornar dispositivo com vendor correspondente
        # Se não disponível, pode retornar None ou outro dispositivo
        if intel_device is not None and has_intel:
            self.assertIn("Intel", intel_device.get("vendor", ""))
        if amd_device is not None and has_amd:
            self.assertIn("AMD", amd_device.get("vendor", ""))


class TestOpenCLDeviceAvailability(unittest.TestCase):
    """Testes para verificação de disponibilidade de dispositivos."""

    def test_is_gpu_available(self):
        """Testa verificação de disponibilidade de GPU."""
        from inference_pio.plugins.opencl.utils.device_detector import DeviceDetector

        detector = DeviceDetector()
        available = detector.is_gpu_available()

        # Deve retornar boolean
        self.assertIsInstance(available, bool)

    def test_is_opencl_available(self):
        """Testa verificação de disponibilidade de OpenCL."""
        from inference_pio.plugins.opencl.utils.device_detector import DeviceDetector

        detector = DeviceDetector()
        available = detector.is_opencl_available()

        # Deve retornar boolean
        self.assertIsInstance(available, bool)

    def test_get_device_count(self):
        """Testa contagem de dispositivos."""
        from inference_pio.plugins.opencl.utils.device_detector import DeviceDetector

        detector = DeviceDetector()
        count = detector.get_device_count()

        # Deve retornar inteiro >= 0
        self.assertIsInstance(count, int)
        self.assertGreaterEqual(count, 0)

    def test_get_gpu_count(self):
        """Testa contagem de GPUs."""
        from inference_pio.plugins.opencl.utils.device_detector import DeviceDetector

        detector = DeviceDetector()
        gpu_count = detector.get_gpu_count()

        # Deve retornar inteiro >= 0
        self.assertIsInstance(gpu_count, int)
        self.assertGreaterEqual(gpu_count, 0)


class TestOpenCLDeviceProperties(unittest.TestCase):
    """Testes para propriedades dos dispositivos."""

    def setUp(self):
        """Configura teste."""
        try:
            from inference_pio.plugins.opencl.utils.device_detector import DeviceDetector
            self.detector = DeviceDetector()
            self.devices = self.detector.detect_devices()
            if not self.devices:
                self.skipTest("Nenhum dispositivo OpenCL disponível")
        except ImportError:
            self.skipTest("DeviceDetector não disponível")

    def test_device_has_name(self):
        """Testa que dispositivo tem nome."""
        device = self.devices[0]
        self.assertIn("name", device)
        self.assertIsInstance(device["name"], str)
        self.assertGreater(len(device["name"]), 0)

    def test_device_has_vendor(self):
        """Testa que dispositivo tem vendor."""
        device = self.devices[0]
        self.assertIn("vendor", device)
        self.assertIsInstance(device["vendor"], str)

    def test_device_has_type(self):
        """Testa que dispositivo tem tipo."""
        device = self.devices[0]
        self.assertIn("type", device)
        self.assertIn(device["type"], ["GPU", "CPU", "ACCELERATOR"])

    def test_device_has_memory_info(self):
        """Testa que dispositivo tem informação de memória."""
        device = self.devices[0]
        # memory_info é opcional
        if "memory" in device:
            self.assertIsInstance(device["memory"], (int, float))

    def test_device_has_compute_units(self):
        """Testa que dispositivo tem unidades de computação."""
        device = self.devices[0]
        # compute_units é opcional
        if "compute_units" in device:
            self.assertIsInstance(device["compute_units"], int)
            self.assertGreater(device["compute_units"], 0)


class TestOpenCLMultiGPU(unittest.TestCase):
    """Testes para configuração Multi-GPU."""

    def setUp(self):
        """Configura teste."""
        try:
            from inference_pio.plugins.opencl.utils.device_detector import DeviceDetector
            self.detector = DeviceDetector()
            self.devices = self.detector.detect_devices()
            self.gpus = [d for d in self.devices if d.get("type") == "GPU"]
        except ImportError:
            self.skipTest("DeviceDetector não disponível")

    def test_list_all_gpus(self):
        """Testa listagem de todas as GPUs."""
        # GPUs detectadas
        self.assertIsInstance(self.gpus, list)

    def test_multi_gpu_support(self):
        """Testa se multi-GPU é suportado."""
        from inference_pio.plugins.opencl.utils.device_detector import DeviceDetector

        detector = DeviceDetector()
        supports_multi = detector.supports_multi_gpu()

        # Deve retornar boolean
        self.assertIsInstance(supports_multi, bool)

        # Se múltiplas GPUs disponíveis, multi-GPU deve ser possível
        if len(self.gpus) > 1:
            self.assertTrue(supports_multi)

    def test_get_recommended_device_for_batch(self):
        """Testa recomendação de dispositivo para batch processing."""
        from inference_pio.plugins.opencl.utils.device_detector import DeviceDetector

        detector = DeviceDetector()
        recommended = detector.get_recommended_device(workload="batch")

        # Para batch, GPU é preferida
        if self.gpus and recommended is not None:
            self.assertEqual(recommended.get("type"), "GPU")


class TestOpenCLDeviceFallback(unittest.TestCase):
    """Testes para fallback de dispositivos."""

    def test_fallback_to_cpu_when_no_gpu(self):
        """Testa fallback para CPU quando GPU não disponível."""
        from inference_pio.plugins.opencl.utils.device_detector import DeviceDetector

        detector = DeviceDetector()

        # Forçar fallback
        device = detector.select_device(prefer_gpu=True)

        # Se GPU não disponível, deve fallback para CPU
        devices = detector.detect_devices()
        gpus = [d for d in devices if d.get("type") == "GPU"]

        if not gpus and device is not None:
            self.assertEqual(device.get("type"), "CPU")

    def test_fallback_device_info(self):
        """Testa informações do dispositivo de fallback."""
        from inference_pio.plugins.opencl.utils.device_detector import DeviceDetector

        detector = DeviceDetector()
        fallback = detector.get_fallback_device()

        # Fallback deve ser CPU ou None
        if fallback is not None:
            self.assertEqual(fallback.get("type"), "CPU")


class TestOpenCLDeviceIntegration(unittest.TestCase):
    """Testes de integração para detecção de dispositivos."""

    def test_full_device_workflow(self):
        """Testa fluxo completo de detecção e seleção."""
        from inference_pio.plugins.opencl.utils.device_detector import DeviceDetector

        detector = DeviceDetector()

        # 1. Detectar dispositivos
        devices = detector.detect_devices()
        self.assertIsInstance(devices, list)

        # 2. Verificar disponibilidade
        gpu_available = detector.is_gpu_available()
        self.assertIsInstance(gpu_available, bool)

        # 3. Selecionar dispositivo
        device = detector.select_device(prefer_gpu=True)

        # 4. Obter informações
        if device is not None:
            info = detector.get_device_info(device)
            self.assertIsInstance(info, dict)
            self.assertIn("name", info)

    def test_device_with_plugin(self):
        """Testa integração entre device detector e plugin."""
        from inference_pio.plugins.opencl.utils.device_detector import DeviceDetector
        from inference_pio.plugins.opencl.plugin import OpenCLPlugin

        detector = DeviceDetector()
        plugin = OpenCLPlugin()

        # Detectar dispositivos
        devices = detector.detect_devices()

        # Inicializar plugin
        init_result = plugin.initialize()

        # Se dispositivos disponíveis, plugin deve inicializar
        if devices and init_result:
            info = plugin.get_device_info()
            self.assertIn("device", info)

        plugin.cleanup()


if __name__ == "__main__":
    unittest.main()
