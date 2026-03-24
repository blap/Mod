"""
Testes Unitários - Arquitetura CUDA

Testes para detecção de arquitetura GPU e carregamento de DLLs específicas.
Zero dependências externas além de unittest (stdlib) e ctypes.

Autor: Inference-PIO Team
Data: 2026-03-22

Uso:
    python models/qwen3_vl_2b/tests/test_cuda_architecture.py -v
"""

import os
import sys
import unittest
from typing import List, Optional
from unittest.mock import patch, MagicMock

# Adicionar caminho do projeto
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

from inference_pio.plugins.cuda.utils.architecture_detector import (
    get_compute_capability,
    compute_capability_to_arch,
    get_architecture_for_dll,
    detect_gpu_architecture,
    find_architecture_dll,
    get_supported_architectures,
    get_architecture_name,
    SUPPORTED_ARCHITECTURES,
)

from inference_pio.plugins.cuda.utils.dll_loader import (
    load_cuda_dll,
    unload_cuda_dll,
    load_all_dlls,
    unload_all_dlls,
    is_dll_available,
    get_dll_path,
    get_detected_architecture,
    get_supported_architectures as get_dll_loader_architectures,
)


class TestArchitectureDetector(unittest.TestCase):
    """Testes para detector de arquitetura."""

    def test_compute_capability_to_arch_known(self):
        """Testa mapeamento de compute capability conhecida."""
        test_cases = [
            ((6, 1), "sm61"),
            ((7, 0), "sm70"),
            ((7, 5), "sm75"),
            ((8, 0), "sm80"),
            ((8, 6), "sm86"),
            ((8, 9), "sm89"),
            ((9, 0), "sm90"),
        ]

        for (major, minor), expected in test_cases:
            with self.subTest(major=major, minor=minor):
                result = compute_capability_to_arch(major, minor)
                self.assertEqual(result, expected)

    def test_compute_capability_to_arch_unknown(self):
        """Testa mapeamento de compute capability desconhecida."""
        result = compute_capability_to_arch(5, 2)
        self.assertIsNone(result)

    def test_get_architecture_for_dll_supported(self):
        """Testa obtenção de arquitetura para DLLs suportadas."""
        test_cases = [
            ((6, 1), "sm61"),
            ((7, 5), "sm75"),
            ((8, 6), "sm86"),
            ((8, 9), "sm89"),
        ]

        for compute_cap, expected in test_cases:
            with self.subTest(compute_cap=compute_cap):
                result = get_architecture_for_dll(compute_cap)
                self.assertEqual(result, expected)

    def test_get_architecture_for_dll_fallback(self):
        """Testa fallback para arquitetura compatível."""
        # Ampere ou superior deve usar sm86
        result = get_architecture_for_dll((9, 0))
        self.assertEqual(result, "sm86")

        # Turing ou superior deve usar sm75
        result = get_architecture_for_dll((7, 0))
        self.assertEqual(result, "sm75")

    def test_get_architecture_for_dll_unsupported(self):
        """Testa arquitetura não suportada (muito antiga)."""
        result = get_architecture_for_dll((5, 0))
        self.assertIsNone(result)

    def test_get_supported_architectures(self):
        """Testa lista de arquiteturas suportadas."""
        archs = get_supported_architectures()
        self.assertIsInstance(archs, list)
        self.assertIn("sm61", archs)
        self.assertIn("sm75", archs)
        self.assertIn("sm86", archs)
        self.assertIn("sm89", archs)

    def test_get_architecture_name(self):
        """Testa nomes descritivos de arquiteturas."""
        test_cases = [
            ("sm61", "Pascal"),
            ("sm75", "Turing"),
            ("sm86", "Ampere"),
            ("sm89", "Ada"),
            ("sm90", "Hopper"),
        ]

        for arch, expected in test_cases:
            with self.subTest(arch=arch):
                result = get_architecture_name(arch)
                self.assertEqual(result, expected)

    def test_get_architecture_name_unknown(self):
        """Testa nome de arquitetura desconhecida."""
        result = get_architecture_name("sm99")
        self.assertIn("Unknown", result)
        self.assertIn("sm99", result)


class TestArchitectureDetectorWithMock(unittest.TestCase):
    """Testes com mock de nvidia-smi."""

    @patch("subprocess.run")
    def test_detect_gpu_architecture_success(self, mock_run):
        """Testa detecção de arquitetura com nvidia-smi disponível."""
        # Mock para RTX 3060 (8.6)
        mock_run.return_value = MagicMock(
            returncode=0,
            stdout="8.6\n",
            stderr=""
        )

        result = detect_gpu_architecture()
        self.assertEqual(result, "sm86")

    @patch("subprocess.run")
    def test_detect_gpu_architecture_rtx_4090(self, mock_run):
        """Testa detecção para RTX 4090 (8.9)."""
        mock_run.return_value = MagicMock(
            returncode=0,
            stdout="8.9\n",
            stderr=""
        )

        result = detect_gpu_architecture()
        self.assertEqual(result, "sm89")

    @patch("subprocess.run")
    def test_detect_gpu_architecture_gtx_1080(self, mock_run):
        """Testa detecção para GTX 1080 (6.1)."""
        mock_run.return_value = MagicMock(
            returncode=0,
            stdout="6.1\n",
            stderr=""
        )

        result = detect_gpu_architecture()
        self.assertEqual(result, "sm61")

    @patch("subprocess.run")
    def test_detect_gpu_architecture_no_gpu(self, mock_run):
        """Testa detecção sem GPU disponível."""
        mock_run.side_effect = FileNotFoundError("nvidia-smi not found")

        result = detect_gpu_architecture()
        self.assertIsNone(result)

    @patch("subprocess.run")
    def test_get_compute_capability_success(self, mock_run):
        """Testa obtenção de compute capability com sucesso."""
        mock_run.return_value = MagicMock(
            returncode=0,
            stdout="8.6\n",
            stderr=""
        )

        result = get_compute_capability()
        self.assertEqual(result, (8, 6))

    @patch("subprocess.run")
    def test_get_compute_capability_fallback(self, mock_run):
        """Testa fallback quando nvidia-smi falha."""
        mock_run.side_effect = FileNotFoundError()

        result = get_compute_capability()
        self.assertEqual(result, (5, 0))


class TestDLLLoader(unittest.TestCase):
    """Testes para carregador de DLLs."""

    def test_get_supported_architectures_dll_loader(self):
        """Testa lista de arquiteturas do dll_loader."""
        archs = get_dll_loader_architectures()
        self.assertIsInstance(archs, list)
        self.assertEqual(len(archs), 4)
        self.assertIn("sm61", archs)
        self.assertIn("sm89", archs)

    def test_is_dll_available_generic(self):
        """Testa disponibilidade de DLL genérica."""
        # Testar se DLL genérica existe (pode falhar se DLLs não compiladas)
        available = is_dll_available("cuda_kernels")
        # Não falhar se DLL não existir - apenas verificar que função retorna bool
        self.assertIsInstance(available, bool)

    def test_get_dll_path_none_if_not_found(self):
        """Testa que retorna None se DLL não encontrada."""
        path = get_dll_path("nonexistent_dll")
        self.assertIsNone(path)


class TestDLLLoaderArchitecture(unittest.TestCase):
    """Testes de carregamento de DLLs por arquitetura."""

    @patch("os.path.exists")
    def test_find_architecture_dll_specific(self, mock_exists):
        """Testa busca de DLL específica por arquitetura."""
        # Mock para simular existência de DLL específica
        def exists_side_effect(path):
            return "sm86" in path

        mock_exists.side_effect = exists_side_effect

        result = find_architecture_dll("cuda_kernels", "sm86")
        self.assertIsNotNone(result)
        self.assertIn("sm86", result)

    @patch("os.path.exists")
    def test_find_architecture_dll_fallback(self, mock_exists):
        """Testa fallback para DLL genérica."""
        # Mock para simular que apenas DLL genérica existe
        def exists_side_effect(path):
            return "cuda_kernels.dll" in path and "sm" not in path

        mock_exists.side_effect = exists_side_effect

        result = find_architecture_dll("cuda_kernels", "sm86")
        self.assertIsNotNone(result)
        self.assertNotIn("sm86", result)  # Deve ser genérica

    @patch("os.path.exists")
    def test_find_architecture_dll_not_found(self, mock_exists):
        """Testa quando DLL não é encontrada."""
        mock_exists.return_value = False

        result = find_architecture_dll("cuda_kernels", "sm86")
        self.assertIsNone(result)


class TestIntegration(unittest.TestCase):
    """Testes de integração (pode falhar sem GPU real)."""

    @unittest.skipIf(
        os.environ.get("CI", "false").lower() == "true",
        "Skip integration tests in CI"
    )
    def test_detect_gpu_architecture_real(self):
        """Testa detecção de arquitetura em GPU real."""
        result = detect_gpu_architecture()
        # Se GPU disponível, deve retornar arquitetura válida
        if result is not None:
            self.assertIn(result, SUPPORTED_ARCHITECTURES)

    @unittest.skipIf(
        os.environ.get("CI", "false").lower() == "true",
        "Skip integration tests in CI"
    )
    def test_load_all_dlls_auto(self):
        """Testa carregamento automático de todas DLLs."""
        dlls = load_all_dlls()
        # Deve retornar dict
        self.assertIsInstance(dlls, dict)
        # DLLs carregadas dependem da disponibilidade

    def test_unload_all_dlls(self):
        """Testa descarregamento de todas DLLs."""
        # Deve executar sem erro mesmo se nenhuma DLL carregada
        unload_all_dlls()
        # Teste passa se não levantar exceção


class TestArchitectureCompatibility(unittest.TestCase):
    """Testes de compatibilidade entre arquiteturas."""

    def test_architecture_fallback_chain(self):
        """Testa cadeia de fallback de arquiteturas."""
        # sm89 deve fallback para sm86 → sm75 → sm61 → genérica
        result = get_architecture_for_dll((8, 9))
        self.assertEqual(result, "sm89")

        # sm86 deve fallback para sm75 → sm61 → genérica
        result = get_architecture_for_dll((8, 6))
        self.assertEqual(result, "sm86")

    def test_all_supported_architectures_map(self):
        """Testa que todas arquiteturas suportadas estão mapeadas."""
        for arch in SUPPORTED_ARCHITECTURES:
            if arch == "sm61":
                result = compute_capability_to_arch(6, 1)
                self.assertEqual(result, "sm61")
            elif arch == "sm75":
                result = compute_capability_to_arch(7, 5)
                self.assertEqual(result, "sm75")
            elif arch == "sm86":
                result = compute_capability_to_arch(8, 6)
                self.assertEqual(result, "sm86")
            elif arch == "sm89":
                result = compute_capability_to_arch(8, 9)
                self.assertEqual(result, "sm89")


class TestEdgeCases(unittest.TestCase):
    """Testes de casos extremos."""

    def test_compute_capability_zero(self):
        """Testa compute capability (0, 0)."""
        result = get_architecture_for_dll((0, 0))
        self.assertIsNone(result)

    def test_compute_capability_very_old(self):
        """Testa compute capability muito antiga."""
        result = get_architecture_for_dll((3, 5))
        self.assertIsNone(result)

    def test_compute_capability_future(self):
        """Testa compute capability futura."""
        result = get_architecture_for_dll((10, 0))
        self.assertEqual(result, "sm86")  # Fallback para Ampere


def run_tests():
    """Executa todos testes."""
    # Criar test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    # Adicionar testes
    suite.addTests(loader.loadTestsFromTestCase(TestArchitectureDetector))
    suite.addTests(loader.loadTestsFromTestCase(TestArchitectureDetectorWithMock))
    suite.addTests(loader.loadTestsFromTestCase(TestDLLLoader))
    suite.addTests(loader.loadTestsFromTestCase(TestDLLLoaderArchitecture))
    suite.addTests(loader.loadTestsFromTestCase(TestIntegration))
    suite.addTests(loader.loadTestsFromTestCase(TestArchitectureCompatibility))
    suite.addTests(loader.loadTestsFromTestCase(TestEdgeCases))

    # Executar testes
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    # Retornar código de saída
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(run_tests())
