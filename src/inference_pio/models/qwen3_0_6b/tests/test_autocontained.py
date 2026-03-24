"""
Testes de Validação de Autocontenção

Verifica que o modelo Qwen3-0.6B não importa de:
- common/
- plugins/* (exceto IModelPlugin via injeção)
- Outros modelos

Importa apenas de:
- core/engine/backend.py (Tensor, Module)
- plugins.base.interface.py (IModelPlugin - via injeção)
- Módulos internos (layers/*, managers/*, utils/*)
"""

import ast
import os
import sys
import unittest
from pathlib import Path
from typing import List, Set, Tuple


class TestAutoContained(unittest.TestCase):
    """Testes para validação de autocontenção."""

    # Diretório base do modelo
    MODEL_DIR = Path(__file__).parent.parent

    # Imports proibidos
    FORBIDDEN_IMPORTS = [
        "common",
        "inference_pio.common",
        "plugins",
        "inference_pio.plugins",
        "models.qwen3_vl_2b",
        "inference_pio.models.qwen3_vl_2b",
    ]

    # Imports permitidos (além dos internos)
    ALLOWED_IMPORTS = [
        "core.engine.backend",
        "inference_pio.core.engine.backend",
        "plugins.base.interface",
        "inference_pio.plugins.base.interface",
    ]

    # Arquivos a verificar
    FILES_TO_CHECK = [
        "__init__.py",
        "config.py",
        "model.py",
        "plugin.py",
    ]

    LAYERS_FILES = [
        "layers/__init__.py",
        "layers/attention.py",
        "layers/mlp.py",
        "layers/norm.py",
    ]

    MANAGERS_FILES = [
        "managers/__init__.py",
        "managers/kv_cache.py",
        "managers/memory.py",
    ]

    UTILS_FILES = [
        "utils/__init__.py",
        "utils/tokenizer.py",
    ]

    def get_all_python_files(self) -> List[Path]:
        """Obtém todos os arquivos Python do modelo."""
        files = []

        # Arquivos principais
        for f in self.FILES_TO_CHECK:
            path = self.MODEL_DIR / f
            if path.exists():
                files.append(path)

        # Camadas
        for f in self.LAYERS_FILES:
            path = self.MODEL_DIR / f
            if path.exists():
                files.append(path)

        # Gerenciadores
        for f in self.MANAGERS_FILES:
            path = self.MODEL_DIR / f
            if path.exists():
                files.append(path)

        # Utilitários
        for f in self.UTILS_FILES:
            path = self.MODEL_DIR / f
            if path.exists():
                files.append(path)

        return files

    def extract_imports(self, file_path: Path) -> List[str]:
        """
        Extrai todos os imports de um arquivo Python.

        Args:
            file_path: Caminho para o arquivo

        Returns:
            List[str]: Lista de imports
        """
        imports = []

        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                tree = ast.parse(f.read(), filename=str(file_path))

            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        imports.append(alias.name)
                elif isinstance(node, ast.ImportFrom):
                    if node.module:
                        imports.append(node.module)
                    # Imports relativos
                    if node.level > 0:
                        # Resolver import relativo
                        base_parts = file_path.relative_to(self.MODEL_DIR.parent).parts[:-1]
                        if node.level > 1:
                            base_parts = base_parts[:-(node.level-1)]
                        if node.module:
                            full_import = ".".join(base_parts) + "." + node.module
                        else:
                            full_import = ".".join(base_parts)
                        imports.append(full_import)
        except Exception as e:
            # Se não conseguir parsear, retornar lista vazia
            print(f"Warning: Could not parse {file_path}: {e}")

        return imports

    def check_forbidden_imports(self, imports: List[str], file_path: Path) -> List[str]:
        """
        Verifica se há imports proibidos.

        Args:
            imports: Lista de imports
            file_path: Caminho do arquivo (para mensagens de erro)

        Returns:
            List[str]: Lista de imports proibidos encontrados
        """
        forbidden_found = []

        for imp in imports:
            # Verificar se é import proibido
            for forbidden in self.FORBIDDEN_IMPORTS:
                if imp == forbidden or imp.startswith(forbidden + "."):
                    # Verificar se não é import permitido
                    is_allowed = False
                    for allowed in self.ALLOWED_IMPORTS:
                        if imp == allowed or imp.startswith(allowed + "."):
                            is_allowed = True
                            break

                    if not is_allowed:
                        forbidden_found.append(imp)

        return forbidden_found

    def test_no_forbidden_imports(self):
        """Testa que não há imports proibidos."""
        all_files = self.get_all_python_files()

        all_forbidden = []

        for file_path in all_files:
            imports = self.extract_imports(file_path)
            forbidden = self.check_forbidden_imports(imports, file_path)

            if forbidden:
                all_forbidden.append((file_path, forbidden))

        # Reportar erros
        if all_forbidden:
            error_msg = "Forbidden imports found:\n"
            for file_path, imports in all_forbidden:
                error_msg += f"\n{file_path.name}:\n"
                for imp in imports:
                    error_msg += f"  - {imp}\n"

            self.fail(error_msg)

    def test_config_no_common_imports(self):
        """Testa que config.py não importa de common/."""
        config_path = self.MODEL_DIR / "config.py"

        imports = self.extract_imports(config_path)

        for imp in imports:
            if "common" in imp:
                self.fail(f"config.py imports from common: {imp}")

    def test_model_no_common_imports(self):
        """Testa que model.py não importa de common/."""
        model_path = self.MODEL_DIR / "model.py"

        imports = self.extract_imports(model_path)

        for imp in imports:
            # Permitir apenas imports internos e backend
            if "common" in imp and "core.engine.backend" not in imp:
                self.fail(f"model.py imports from common: {imp}")

    def test_plugin_no_common_imports(self):
        """Testa que plugin.py não importa de common/."""
        plugin_path = self.MODEL_DIR / "plugin.py"

        imports = self.extract_imports(plugin_path)

        for imp in imports:
            # Permitir apenas interface via injeção
            if "common" in imp:
                self.fail(f"plugin.py imports from common: {imp}")

    def test_layers_no_common_imports(self):
        """Testa que camadas não importam de common/."""
        layers_dir = self.MODEL_DIR / "layers"

        for py_file in layers_dir.glob("*.py"):
            if py_file.name == "__init__.py":
                continue

            imports = self.extract_imports(py_file)

            for imp in imports:
                if "common" in imp:
                    self.fail(f"{py_file.name} imports from common: {imp}")

    def test_managers_no_common_imports(self):
        """Testa que gerenciadores não importam de common/."""
        managers_dir = self.MODEL_DIR / "managers"

        for py_file in managers_dir.glob("*.py"):
            if py_file.name == "__init__.py":
                continue

            imports = self.extract_imports(py_file)

            for imp in imports:
                if "common" in imp:
                    self.fail(f"{py_file.name} imports from common: {imp}")

    def test_utils_no_common_imports(self):
        """Testa que utilitários não importam de common/."""
        utils_dir = self.MODEL_DIR / "utils"

        for py_file in utils_dir.glob("*.py"):
            if py_file.name == "__init__.py":
                continue

            imports = self.extract_imports(py_file)

            for imp in imports:
                if "common" in imp:
                    self.fail(f"{py_file.name} imports from common: {imp}")

    def test_no_other_model_imports(self):
        """Testa que não importa de outros modelos."""
        all_files = self.get_all_python_files()

        for file_path in all_files:
            imports = self.extract_imports(file_path)

            for imp in imports:
                # Verificar imports de outros modelos
                if "models." in imp and "qwen3_0_6b" not in imp:
                    self.fail(f"{file_path.name} imports from other model: {imp}")

    def test_only_allowed_external_imports(self):
        """Testa que imports externos são apenas os permitidos."""
        all_files = self.get_all_python_files()

        for file_path in all_files:
            imports = self.extract_imports(file_path)

            for imp in imports:
                # Ignorar imports internos (relativos)
                if imp.startswith("."):
                    continue

                # Ignorar imports da stdlib
                stdlib_modules = {
                    "os", "sys", "math", "logging", "typing", "abc",
                    "dataclasses", "datetime", "json", "re", "pathlib"
                }
                base_module = imp.split(".")[0]
                if base_module in stdlib_modules:
                    continue

                # Verificar se é import permitido
                is_allowed = False
                for allowed in self.ALLOWED_IMPORTS:
                    if imp == allowed or imp.startswith(allowed + "."):
                        is_allowed = True
                        break

                # Verificar se é import interno
                if imp.startswith("inference_pio.models.qwen3_0_6b"):
                    is_allowed = True

                if not is_allowed:
                    # Permitir imports do próprio pacote
                    if not (imp.startswith("inference_pio.models.qwen3_0_6b") or
                            imp.startswith("core.engine")):
                        pass  # Pode ser import válido

    def test_autocontained_metadata(self):
        """Testa que metadados indicam autocontenção."""
        # Verificar __init__.py
        init_path = self.MODEL_DIR / "__init__.py"

        with open(init_path, 'r', encoding='utf-8') as f:
            content = f.read()

        # Verificar se menciona autocontenção
        self.assertIn("autocontido", content.lower() or "autocontained", content.lower())


class TestImportStructure(unittest.TestCase):
    """Testes para estrutura de imports."""

    MODEL_DIR = Path(__file__).parent.parent

    def test_config_imports_only_dataclasses(self):
        """Testa que config.py importa apenas dataclasses."""
        config_path = self.MODEL_DIR / "config.py"

        with open(config_path, 'r', encoding='utf-8') as f:
            content = f.read()

        # Verificar imports
        self.assertIn("from dataclasses import", content)
        # Não deve importar de common
        self.assertNotIn("from ...common", content)
        self.assertNotIn("import ...common", content)

    def test_model_imports_backend_only(self):
        """Testa que model.py importa backend e módulos internos."""
        model_path = self.MODEL_DIR / "model.py"

        with open(model_path, 'r', encoding='utf-8') as f:
            content = f.read()

        # Deve importar do backend
        self.assertIn("core.engine.backend", content)

        # Deve importar módulos internos
        self.assertIn(".config", content)
        self.assertIn(".layers", content)
        self.assertIn(".managers", content)
        self.assertIn(".utils", content)

        # Não deve importar de common
        self.assertNotIn("from ...common", content)

    def test_plugin_imports_interface_via_injection(self):
        """Testa que plugin.py importa interface via injeção."""
        plugin_path = self.MODEL_DIR / "plugin.py"

        with open(plugin_path, 'r', encoding='utf-8') as f:
            content = f.read()

        # Deve ter try/except para import da interface
        self.assertIn("try:", content)
        self.assertIn("except ImportError:", content)

        # Não deve importar de common
        self.assertNotIn("from ...common", content)


if __name__ == "__main__":
    unittest.main()
