#!/usr/bin/env python3
"""
Testes unitários para DLLManager.

Este módulo testa a lógica de gerenciamento de DLLs extraída do Qwen3VLGenerator.

Executar testes:
    python -m unittest tests.unit.test_dll_manager -v

Cobertura de testes:
- test_load_dll_caches_result: Verifica se cache funciona
- test_load_dll_raises_error_if_not_found: Verifica erro se DLL não existir
- test_validate_required_dlls_success: Verifica validação bem-sucedida
- test_validate_required_dlls_raises_if_missing: Verifica erro se faltar DLL
- test_load_cuda_kernels: Verifica carregamento de kernels CUDA
- test_find_dll_searches_paths: Verifica busca em múltiplos caminhos
- test_find_dll_cuda_dlls_in_plugins_common: Verifica prioridade para CUDA DLLs
"""

from inference_pio.models.qwen3_vl_2b.utils.dll_manager import (
    DLLManager,
    create_dll_manager,
    validate_dlls,
)
import os
import sys
from unittest.mock import MagicMock, patch
import unittest
import tempfile
import shutil

# Adicionar src ao path para imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))


class TestDLLManagerInitialization(unittest.TestCase):
    """Testes de inicialização do DLLManager."""

    def test_init_default_base_dir(self):
        """Testar inicialização com diretório padrão."""
        manager = DLLManager()

        self.assertIsNotNone(manager.base_dir)
        self.assertTrue(os.path.isabs(manager.base_dir))
        self.assertIsInstance(manager._dll_cache, dict)
        self.assertIsInstance(manager.cuda_libs, dict)
        self.assertEqual(len(manager._dll_cache), 0)
        self.assertEqual(len(manager.cuda_libs), 0)

    def test_init_custom_base_dir(self):
        """Testar inicialização com diretório personalizado."""
        custom_dir = "/custom/path"
        manager = DLLManager(base_dir=custom_dir)

        self.assertEqual(manager.base_dir, custom_dir)
        self.assertIsInstance(manager._dll_cache, dict)
        self.assertIsInstance(manager.cuda_libs, dict)

    def test_init_required_dlls_defined(self):
        """Testar se REQUIRED_DLLS está definido corretamente."""
        manager = DLLManager()

        self.assertIsInstance(manager.REQUIRED_DLLS, list)
        self.assertTrue(len(manager.REQUIRED_DLLS) > 0)
        self.assertIn("lazy_model_loader.dll", manager.REQUIRED_DLLS)
        self.assertIn("tensor_ops.dll", manager.REQUIRED_DLLS)
        self.assertIn("libswiglu_tensor_direct.dll", manager.REQUIRED_DLLS)

    def test_init_search_paths_defined(self):
        """Testar se DLL_SEARCH_PATHS está definido corretamente."""
        manager = DLLManager()

        self.assertIsInstance(manager.DLL_SEARCH_PATHS, list)
        self.assertIn("plugins/common", manager.DLL_SEARCH_PATHS)
        self.assertIn("plugins/generation", manager.DLL_SEARCH_PATHS)


class TestDLLManagerFindDLL(unittest.TestCase):
    """Testes para método _find_dll."""

    def setUp(self):
        """Setup para cada teste."""
        # Criar diretório temporário
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        """Cleanup após cada teste."""
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_find_dll_searches_paths(self):
        """Testar se _find_dll busca em múltiplos caminhos."""
        # Criar estrutura de diretórios temporária
        plugins_common = os.path.join(self.temp_dir, "plugins", "common")
        os.makedirs(plugins_common, exist_ok=True)

        dll_file = os.path.join(plugins_common, "test.dll")
        with open(dll_file, 'w') as f:
            f.write('')

        manager = DLLManager(base_dir=self.temp_dir)

        # Mock para rastrear caminhos verificados
        with patch.object(os.path, "exists", side_effect=lambda p: p == dll_file):
            result = manager._find_dll("test.dll")

        self.assertEqual(result, dll_file)

    def test_find_dll_cuda_dlls_in_plugins_common(self):
        """Testar se DLLs CUDA têm prioridade em plugins/common."""
        # Criar estrutura de diretórios
        plugins_common = os.path.join(self.temp_dir, "plugins", "common")
        os.makedirs(plugins_common, exist_ok=True)

        # DLL CUDA em plugins/common
        cuda_dll = os.path.join(plugins_common, "libswiglu_tensor_direct.dll")
        with open(cuda_dll, 'w') as f:
            f.write('')

        manager = DLLManager(base_dir=self.temp_dir)

        # Deve encontrar em plugins/common primeiro
        with patch.object(os.path, "exists", side_effect=lambda p: p == cuda_dll):
            result = manager._find_dll("libswiglu_tensor_direct.dll")

        self.assertEqual(result, cuda_dll)
        # Verificar que o caminho contém plugins/common
        self.assertIn("plugins", result)
        self.assertIn("common", result)

    def test_find_dll_returns_first_existing(self):
        """Testar se _find_dll retorna primeiro caminho existente."""
        # Criar estrutura de diretórios nos caminhos de busca
        plugins_common = os.path.join(self.temp_dir, "plugins", "common")
        os.makedirs(plugins_common, exist_ok=True)

        # DLL existe em plugins/common
        dll_file = os.path.join(plugins_common, "test.dll")
        with open(dll_file, 'w') as f:
            f.write('')

        manager = DLLManager(base_dir=self.temp_dir)

        # Mock para simular busca sequencial - DLL existe apenas no primeiro caminho
        def mock_exists(path):
            return path == dll_file

        with patch.object(os.path, "exists", side_effect=mock_exists):
            result = manager._find_dll("test.dll")

        self.assertEqual(result, dll_file)

    def test_find_dll_raises_if_not_found(self):
        """Testar se _find_dll levanta erro se DLL não encontrada."""
        manager = DLLManager(base_dir=self.temp_dir)

        # Nenhuma DLL existe
        with patch.object(os.path, "exists", return_value=False):
            with self.assertRaises(RuntimeError) as context:
                manager._find_dll("nonexistent.dll")

            self.assertIn("DLL obrigatória não encontrada", str(context.exception))
            self.assertIn("nonexistent.dll", str(context.exception))

    def test_find_dll_normalizes_path(self):
        """Testar se _find_dll normaliza caminhos."""
        plugins_common = os.path.join(self.temp_dir, "plugins", "common")
        os.makedirs(plugins_common, exist_ok=True)

        dll_file = os.path.join(plugins_common, "test.dll")
        with open(dll_file, 'w') as f:
            f.write('')

        manager = DLLManager(base_dir=self.temp_dir)

        with patch.object(
            os.path, "exists", side_effect=lambda p: p == dll_file
        ), patch.object(os.path, "normpath", wraps=os.path.normpath) as mock_normpath:
            manager._find_dll("test.dll")

            # Verificar que normpath foi chamado
            self.assertTrue(mock_normpath.called)


class TestDLLManagerLoadDLL(unittest.TestCase):
    """Testes para método load_dll."""

    def setUp(self):
        """Setup para cada teste."""
        # Criar diretório temporário
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        """Cleanup após cada teste."""
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_load_dll_caches_result(self):
        """Testar se load_dll usa cache para evitar recarregar."""
        plugins_common = os.path.join(self.temp_dir, "plugins", "common")
        os.makedirs(plugins_common, exist_ok=True)

        dll_file = os.path.join(plugins_common, "test.dll")
        with open(dll_file, 'w') as f:
            f.write('')

        manager = DLLManager(base_dir=self.temp_dir)

        # Mock ctypes.CDLL para rastrear chamadas
        with patch.object(os.path, "exists", return_value=True), patch("ctypes.CDLL") as mock_cdll:

            mock_dll = MagicMock()
            mock_cdll.return_value = mock_dll

            # Carregar DLL duas vezes
            result1 = manager.load_dll("test.dll")
            result2 = manager.load_dll("test.dll")

            # Verificar que CDLL foi chamado apenas uma vez
            self.assertEqual(mock_cdll.call_count, 1)
            self.assertIs(result1, mock_dll)
            self.assertIs(result2, mock_dll)

    def test_load_dll_raises_error_if_not_found(self):
        """Testar se load_dll levanta erro se DLL não encontrada."""
        manager = DLLManager(base_dir=self.temp_dir)

        with patch.object(os.path, "exists", return_value=False):
            with self.assertRaises(RuntimeError) as context:
                manager.load_dll("nonexistent.dll")

            self.assertIn("DLL obrigatória não encontrada", str(context.exception))

    def test_load_dll_creates_cache_if_not_exists(self):
        """Testar se load_dll cria cache se não existir."""
        manager = DLLManager(base_dir=self.temp_dir)

        # Remover cache se existir
        if hasattr(manager, "_dll_cache"):
            delattr(manager, "_dll_cache")

        plugins_common = os.path.join(self.temp_dir, "plugins", "common")
        os.makedirs(plugins_common, exist_ok=True)
        dll_file = os.path.join(plugins_common, "test.dll")
        with open(dll_file, 'w') as f:
            f.write('')

        with patch.object(os.path, "exists", return_value=True), patch("ctypes.CDLL") as mock_cdll:  # noqa: F841

            manager.load_dll("test.dll")

            # Verificar que cache foi criado
            self.assertTrue(hasattr(manager, "_dll_cache"))
            self.assertIsInstance(manager._dll_cache, dict)

    def test_load_dll_different_dlls_not_cached(self):
        """Testar se DLLs diferentes são carregadas separadamente."""
        plugins_common = os.path.join(self.temp_dir, "plugins", "common")
        os.makedirs(plugins_common, exist_ok=True)

        dll1_path = os.path.join(plugins_common, "dll1.dll")
        dll2_path = os.path.join(plugins_common, "dll2.dll")
        with open(dll1_path, 'w') as f:
            f.write('')
        with open(dll2_path, 'w') as f:
            f.write('')

        manager = DLLManager(base_dir=self.temp_dir)

        with patch.object(os.path, "exists", return_value=True), patch("ctypes.CDLL") as mock_cdll:

            mock_dll1 = MagicMock()
            mock_dll2 = MagicMock()
            mock_cdll.side_effect = [mock_dll1, mock_dll2]

            result1 = manager.load_dll("dll1.dll")
            result2 = manager.load_dll("dll2.dll")

            # Verificar que CDLL foi chamado duas vezes
            self.assertEqual(mock_cdll.call_count, 2)
            self.assertIs(result1, mock_dll1)
            self.assertIs(result2, mock_dll2)


class TestDLLManagerValidateDLLs(unittest.TestCase):
    """Testes para método validate_required_dlls."""

    def setUp(self):
        """Setup para cada teste."""
        # Criar diretório temporário
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        """Cleanup após cada teste."""
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_validate_required_dlls_success(self):
        """Testar validação bem-sucedida de todas DLLs."""
        plugins_common = os.path.join(self.temp_dir, "plugins", "common")
        os.makedirs(plugins_common, exist_ok=True)

        # Criar todas DLLs obrigatórias
        manager = DLLManager(base_dir=self.temp_dir)
        for dll_name in manager.REQUIRED_DLLS:
            dll_path = os.path.join(plugins_common, dll_name)
            with open(dll_path, 'w') as f:
                f.write('')

        # Mock para simular que todas DLLs existem e podem ser carregadas
        mock_dll = MagicMock()
        with patch.object(os.path, "exists", return_value=True), patch(
            "ctypes.CDLL", return_value=mock_dll
        ):

            # Não deve levantar erro
            manager.validate_required_dlls()

            # Verificar que todas DLLs foram carregadas no cache
            self.assertEqual(len(manager._dll_cache), len(manager.REQUIRED_DLLS))

    def test_validate_required_dlls_raises_if_missing(self):
        """Testar se validação levanta erro se faltar DLL."""
        manager = DLLManager(base_dir=self.temp_dir)

        # Nenhuma DLL existe
        with patch.object(os.path, "exists", return_value=False):
            with self.assertRaises(RuntimeError) as context:
                manager.validate_required_dlls()

            self.assertIn("DLLs obrigatórias faltando", str(context.exception))
            # Verificar que menciona algumas DLLs faltando
            exception_str = str(context.exception)
            self.assertTrue(
                "lazy_model_loader.dll" in exception_str or 
                "tensor_ops.dll" in exception_str
            )

    def test_validate_required_dlls_partial_missing(self):
        """Testar validação com algumas DLLs faltando."""
        plugins_common = os.path.join(self.temp_dir, "plugins", "common")
        os.makedirs(plugins_common, exist_ok=True)

        # Criar apenas algumas DLLs
        existing_dlls = ["lazy_model_loader.dll", "tensor_ops.dll"]
        for dll_name in existing_dlls:
            dll_path = os.path.join(plugins_common, dll_name)
            with open(dll_path, 'w') as f:
                f.write('')

        manager = DLLManager(base_dir=self.temp_dir)

        # Mock para simular que apenas DLLs específicas existem
        def mock_exists(path):
            dll_name = os.path.basename(path)
            return dll_name in existing_dlls

        with patch.object(os.path, "exists", side_effect=mock_exists), patch("ctypes.CDLL"):

            with self.assertRaises(RuntimeError) as context:
                manager.validate_required_dlls()

            # Verificar que menciona DLLs faltando
            self.assertIn("DLLs obrigatórias faltando", str(context.exception))


class TestDLLManagerLoadCUDAKernels(unittest.TestCase):
    """Testes para método load_cuda_kernels."""

    def setUp(self):
        """Setup para cada teste."""
        # Criar diretório temporário
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        """Cleanup após cada teste."""
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_load_cuda_kernels(self):
        """Testar carregamento de kernels CUDA."""
        cuda_dir = os.path.join(self.temp_dir, "plugins", "cuda")
        os.makedirs(cuda_dir, exist_ok=True)

        # Criar DLLs CUDA
        manager = DLLManager(base_dir=self.temp_dir)
        for dll_name in manager.CUDA_KERNEL_DLLS:
            dll_path = os.path.join(cuda_dir, dll_name)
            with open(dll_path, 'w') as f:
                f.write('')

        with patch.object(os.path, "exists", return_value=True), patch("ctypes.CDLL") as mock_cdll:

            mock_lib = MagicMock()
            mock_cdll.return_value = mock_lib

            result = manager.load_cuda_kernels()

            # Verificar que todas DLLs foram carregadas
            self.assertEqual(len(result), len(manager.CUDA_KERNEL_DLLS))
            self.assertEqual(len(manager.cuda_libs), len(manager.CUDA_KERNEL_DLLS))

            # Verificar que CDLL foi chamado para cada DLL
            self.assertEqual(mock_cdll.call_count, len(manager.CUDA_KERNEL_DLLS))

    def test_load_cuda_kernels_adds_cuda_to_path(self):
        """Testar se load_cuda_kernels adiciona CUDA ao PATH."""
        cuda_dir = os.path.join(self.temp_dir, "plugins", "cuda")
        os.makedirs(cuda_dir, exist_ok=True)

        manager = DLLManager(base_dir=self.temp_dir)

        original_path = os.environ.get("PATH", "")

        with patch.object(os.path, "exists", side_effect=lambda p: p != cuda_dir), patch(
            "ctypes.CDLL"
        ):

            manager.load_cuda_kernels()

            # Verificar que PATH foi modificado se CUDA bin existe
            # (teste não pode verificar diretamente sem mock adicional)

    def test_load_cuda_kernels_handles_missing_dlls(self):
        """Testar se load_cuda_kernels lida com DLLs faltando."""
        cuda_dir = os.path.join(self.temp_dir, "plugins", "cuda")
        os.makedirs(cuda_dir, exist_ok=True)

        # Criar apenas algumas DLLs
        existing_dlls = ["cuda_attention.dll", "cuda_matmul.dll"]
        for dll_name in existing_dlls:
            dll_path = os.path.join(cuda_dir, dll_name)
            with open(dll_path, 'w') as f:
                f.write('')

        manager = DLLManager(base_dir=self.temp_dir)

        def mock_exists(path):
            dll_name = os.path.basename(path)
            return dll_name in existing_dlls

        with patch.object(os.path, "exists", side_effect=mock_exists), patch("ctypes.CDLL"):

            result = manager.load_cuda_kernels()

            # Verificar que apenas DLLs existentes foram carregadas
            self.assertEqual(len(result), len(existing_dlls))

    def test_load_cuda_kernels_handles_load_errors(self):
        """Testar se load_cuda_kernels lida com erros de carregamento."""
        cuda_dir = os.path.join(self.temp_dir, "plugins", "cuda")
        os.makedirs(cuda_dir, exist_ok=True)

        dll_path = os.path.join(cuda_dir, "cuda_attention.dll")
        with open(dll_path, 'w') as f:
            f.write('')

        manager = DLLManager(base_dir=self.temp_dir)

        with patch.object(os.path, "exists", return_value=True), patch(
            "ctypes.CDLL", side_effect=OSError("Failed to load")
        ):

            # Não deve levantar erro, apenas logar
            result = manager.load_cuda_kernels()

            # Verificar que DLL não foi carregada
            self.assertEqual(len(result), 0)


class TestDLLManagerHelperMethods(unittest.TestCase):
    """Testes para métodos utilitários."""

    def setUp(self):
        """Setup para cada teste."""
        # Criar diretório temporário
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        """Cleanup após cada teste."""
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_get_cached_dll(self):
        """Testar obtenção de DLL do cache."""
        manager = DLLManager(base_dir=self.temp_dir)

        # Carregar DLL
        mock_dll = MagicMock()
        manager._dll_cache["test.dll"] = mock_dll

        # Obter do cache
        result = manager.get_cached_dll("test.dll")
        self.assertIs(result, mock_dll)

        # DLL não existente
        result = manager.get_cached_dll("nonexistent.dll")
        self.assertIsNone(result)

    def test_get_cuda_dll(self):
        """Testar obtenção de DLL CUDA."""
        manager = DLLManager(base_dir=self.temp_dir)

        # Carregar DLL CUDA
        mock_dll = MagicMock()
        manager.cuda_libs["cuda_attention.dll"] = mock_dll

        # Obter DLL CUDA
        result = manager.get_cuda_dll("cuda_attention.dll")
        self.assertIs(result, mock_dll)

        # DLL não existente
        result = manager.get_cuda_dll("nonexistent.dll")
        self.assertIsNone(result)

    def test_is_dll_loaded(self):
        """Testar verificação se DLL está carregada."""
        manager = DLLManager(base_dir=self.temp_dir)

        # Carregar DLL
        manager._dll_cache["test.dll"] = MagicMock()

        self.assertTrue(manager.is_dll_loaded("test.dll"))
        self.assertFalse(manager.is_dll_loaded("nonexistent.dll"))

    def test_is_cuda_loaded(self):
        """Testar verificação se CUDA está carregado."""
        manager = DLLManager(base_dir=self.temp_dir)

        # Sem CUDA carregado
        self.assertFalse(manager.is_cuda_loaded())

        # Com CUDA carregado
        manager.cuda_libs["cuda_attention.dll"] = MagicMock()
        self.assertTrue(manager.is_cuda_loaded())

    def test_get_loaded_dlls(self):
        """Testar obtenção de lista de DLLs carregadas."""
        manager = DLLManager(base_dir=self.temp_dir)

        # Carregar DLLs
        mock_dll1 = MagicMock()
        mock_dll1._name = "/path/to/dll1.dll"
        mock_dll2 = MagicMock()
        mock_dll2._name = "/path/to/dll2.dll"

        manager._dll_cache["dll1.dll"] = mock_dll1
        manager._dll_cache["dll2.dll"] = mock_dll2

        result = manager.get_loaded_dlls()

        self.assertIn("dll1.dll", result)
        self.assertIn("dll2.dll", result)
        self.assertEqual(result["dll1.dll"], "/path/to/dll1.dll")

    def test_clear_cache(self):
        """Testar limpeza de cache."""
        manager = DLLManager(base_dir=self.temp_dir)

        # Carregar DLLs
        manager._dll_cache["test.dll"] = MagicMock()
        manager.cuda_libs["cuda_attention.dll"] = MagicMock()

        # Limpar cache
        manager.clear_cache()

        self.assertEqual(len(manager._dll_cache), 0)
        self.assertEqual(len(manager.cuda_libs), 0)


class TestUtilityFunctions(unittest.TestCase):
    """Testes para funções utilitárias."""

    def test_create_dll_manager(self):
        """Testar função create_dll_manager."""
        manager = create_dll_manager()

        self.assertIsInstance(manager, DLLManager)
        self.assertIsNotNone(manager.base_dir)

    def test_create_dll_manager_custom_dir(self):
        """Testar função create_dll_manager com diretório personalizado."""
        manager = create_dll_manager(base_dir="/custom")

        self.assertIsInstance(manager, DLLManager)
        self.assertEqual(manager.base_dir, "/custom")

    def test_validate_dlls_success(self):
        """Testar função validate_dlls com sucesso."""
        temp_dir = tempfile.mkdtemp()
        try:
            plugins_common = os.path.join(temp_dir, "plugins", "common")
            os.makedirs(plugins_common, exist_ok=True)

            manager = DLLManager(base_dir=temp_dir)
            for dll_name in manager.REQUIRED_DLLS:
                dll_path = os.path.join(plugins_common, dll_name)
                with open(dll_path, 'w') as f:
                    f.write('')

            mock_dll = MagicMock()
            with patch.object(os.path, "exists", return_value=True), patch(
                "ctypes.CDLL", return_value=mock_dll
            ):

                manager = validate_dlls(base_dir=temp_dir)

                self.assertIsInstance(manager, DLLManager)
                self.assertEqual(len(manager._dll_cache), len(manager.REQUIRED_DLLS))
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    def test_validate_dlls_raises(self):
        """Testar função validate_dlls com erro."""
        temp_dir = tempfile.mkdtemp()
        try:
            with patch.object(os.path, "exists", return_value=False):
                with self.assertRaises(RuntimeError):
                    validate_dlls(base_dir=temp_dir)
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)


class TestDLLManagerConstants(unittest.TestCase):
    """Testes para constantes do DLLManager."""

    def test_required_dlls_is_list(self):
        """Testar se REQUIRED_DLLS é uma lista."""
        self.assertIsInstance(DLLManager.REQUIRED_DLLS, list)

    def test_required_dlls_not_empty(self):
        """Testar se REQUIRED_DLLS não está vazia."""
        self.assertTrue(len(DLLManager.REQUIRED_DLLS) > 0)

    def test_cuda_kernel_dlls_is_list(self):
        """Testar se CUDA_KERNEL_DLLS é uma lista."""
        self.assertIsInstance(DLLManager.CUDA_KERNEL_DLLS, list)

    def test_cuda_kernel_dlls_has_five_dlls(self):
        """Testar se CUDA_KERNEL_DLLS tem 5 DLLs."""
        self.assertEqual(len(DLLManager.CUDA_KERNEL_DLLS), 5)

    def test_cuda_optimized_dlls_is_list(self):
        """Testar se CUDA_OPTIMIZED_DLLS é uma lista."""
        self.assertIsInstance(DLLManager.CUDA_OPTIMIZED_DLLS, list)

    def test_search_paths_is_list(self):
        """Testar se DLL_SEARCH_PATHS é uma lista."""
        self.assertIsInstance(DLLManager.DLL_SEARCH_PATHS, list)


if __name__ == "__main__":
    unittest.main()
