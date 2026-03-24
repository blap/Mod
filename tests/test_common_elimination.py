"""
Testes de validação para eliminação do diretório common/

Este módulo verifica:
1. Zero imports de common/ em todo código
2. Todos plugins funcionam sem common/
3. Todos modelos funcionam sem common/
4. Integração entre plugins e modelos funciona
"""

import ast
import os
import sys
import unittest
from pathlib import Path
from typing import List, Tuple

# Adicionar src ao path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


class TestCommonElimination(unittest.TestCase):
    """Testes para validar eliminação completa do diretório common/"""

    def get_python_files(self, directory: Path) -> List[Path]:
        """Obter todos os arquivos Python em um diretório recursivamente"""
        py_files = []
        for root, _, files in os.walk(directory):
            # Ignorar __pycache__ e diretórios ocultos
            if "__pycache__" in root or ".git" in root:
                continue
            for file in files:
                if file.endswith(".py"):
                    py_files.append(Path(root) / file)
        return py_files

    def check_imports(self, file_path: Path) -> List[Tuple[int, str]]:
        """
        Verificar se um arquivo tem imports de inference_pio.common/

        Returns:
            Lista de tuplas (linha, import_violation)
        """
        violations = []
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()

            # Verificar imports usando AST
            try:
                tree = ast.parse(content)
                for node in ast.walk(tree):
                    if isinstance(node, ast.ImportFrom):
                        if node.module:
                            # Verificar apenas inference_pio.common.* (não plugins.common)
                            if node.module.startswith("inference_pio.common."):
                                violations.append((node.lineno, f"from {node.module} import ..."))
                    elif isinstance(node, ast.Import):
                        for alias in node.names:
                            if alias.name.startswith("inference_pio.common."):
                                violations.append((node.lineno, f"import {alias.name}"))
            except SyntaxError:
                # Fallback para verificação por regex se AST falhar
                import re

                lines = content.split("\n")
                for i, line in enumerate(lines, 1):
                    if re.search(r"from\s+inference_pio\.common\.", line):
                        violations.append((i, line.strip()))
                    elif re.search(r"import\s+inference_pio\.common\.", line):
                        violations.append((i, line.strip()))

        except Exception as e:
            print(f"Erro ao processar {file_path}: {e}")

        return violations

    def test_zero_common_imports_in_src(self):
        """Teste principal: Zero imports de inference_pio.common/ em src/inference_pio/"""
        src_dir = Path(__file__).parent.parent / "src" / "inference_pio"
        all_violations = {}

        for py_file in self.get_python_files(src_dir):
            # Ignorar arquivos dentro do próprio diretório common/ (já eliminado)
            rel_path = str(py_file.relative_to(src_dir))
            if rel_path.startswith("common" + os.sep) or rel_path == "common":
                continue

            violations = self.check_imports(py_file)
            if violations:
                all_violations[str(py_file)] = violations

        if all_violations:
            error_msg = "Imports de inference_pio.common/ encontrados:\n\n"
            for file_path, violations in all_violations.items():
                error_msg += f"\n{file_path}:\n"
                for line_no, import_stmt in violations:
                    error_msg += f"  Linha {line_no}: {import_stmt}\n"

            self.fail(error_msg)

    def test_plugins_function_without_common(self):
        """Testar que todos os plugins funcionam sem common/"""
        # Este teste valida que os plugins podem ser importados
        plugins_to_test = [
            "inference_pio.plugins.cpu.plugin",
            "inference_pio.plugins.cuda.plugin",
        ]

        for plugin_module in plugins_to_test:
            try:
                __import__(plugin_module)
            except ImportError as e:
                if "common" in str(e):
                    self.fail(f"Plugin {plugin_module} falha devido a dependência de common/: {e}")

    def test_models_function_without_common(self):
        """Testar que todos os modelos funcionam sem common/"""
        # Este teste valida que os modelos podem ser importados
        models_to_test = [
            "inference_pio.models.qwen3_vl_2b.model",
            "inference_pio.models.qwen3_0_6b.model",
        ]

        for model_module in models_to_test:
            try:
                __import__(model_module)
            except ImportError as e:
                if "common" in str(e):
                    self.fail(f"Modelo {model_module} falha devido a dependência de common/: {e}")

    def test_common_directory_does_not_exist(self):
        """Testar que o diretório common/ não existe mais"""
        src_dir = Path(__file__).parent.parent / "src" / "inference_pio"
        common_dir = src_dir / "common"
        self.assertFalse(common_dir.exists(), f"Diretório {common_dir} ainda existe")

    def test_plugin_imports_are_valid(self):
        """Testar que plugins não importam de inference_pio.common/"""
        plugins_dir = Path(__file__).parent.parent / "src" / "inference_pio" / "plugins"
        
        for py_file in self.get_python_files(plugins_dir):
            violations = self.check_imports(py_file)
            if violations:
                error_msg = f"Plugin {py_file} tem imports de common/:\n"
                for line_no, import_stmt in violations:
                    error_msg += f"  Linha {line_no}: {import_stmt}\n"
                self.fail(error_msg)

    def test_model_imports_are_valid(self):
        """Testar que modelos não importam de inference_pio.common/"""
        models_dir = Path(__file__).parent.parent / "src" / "inference_pio" / "models"
        
        for py_file in self.get_python_files(models_dir):
            violations = self.check_imports(py_file)
            if violations:
                error_msg = f"Modelo {py_file} tem imports de common/:\n"
                for line_no, import_stmt in violations:
                    error_msg += f"  Linha {line_no}: {import_stmt}\n"
                self.fail(error_msg)


if __name__ == "__main__":
    unittest.main()
