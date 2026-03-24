#!/usr/bin/env python3
"""
DLL Validator - Validação rigorosa de DLLs obrigatórias.

Este módulo fornece validação completa de todas as DLLs obrigatórias
no startup da aplicação, com mensagens de erro claras e acionáveis.

Uso:
    from inference_pio.plugins.common.dll_validator import DLLValidator

    # Validar no startup (levanta erro se alguma DLL faltar)
    DLLValidator()

    # Ou verificar sem levantar erro
    validator = DLLValidator(raise_on_error=False)
    if not validator.is_valid:
        print(validator.get_report())
"""

import ctypes
import logging
import os
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


class DLLValidator:
    """
    Validador rigoroso de DLLs obrigatórias.

    Verifica:
    1. Se o arquivo da DLL existe
    2. Se a DLL pode ser carregada
    3. Se as funções exportadas estão presentes

    Raises:
        RuntimeError: Se alguma DLL faltar ou não carregar (se raise_on_error=True)
    """

    # DLLs obrigatórias (nomes canônicos)
    REQUIRED_DLLS = [
        "libswiglu_tensor_direct.dll",
        "attention_tensor_direct.dll",
        "libkv_cache_manager.dll",
        "libtoken_cache.dll",
        "libspeculative_decode.dll",
        "memory_guardian.dll",
    ]

    # Mapeamento de nomes alternativos para nomes canônicos
    DLL_ALIASES = {
        "libattention_tensor_direct.dll": "attention_tensor_direct.dll",
    }

    # Mapeamento inverso: canônico -> alternativas para busca
    DLL_SEARCH_ALIASES = {
        "attention_tensor_direct.dll": ["libattention_tensor_direct.dll"],
    }

    # Prefixos comuns que podem aparecer em DLLs
    DLL_PREFIXES = ["lib", ""]

    # Funções obrigatórias por DLL
    REQUIRED_FUNCTIONS = {
        "libswiglu_tensor_direct.dll": ["qwen3_swiglu_mlp_forward_tensor"],
        "attention_tensor_direct.dll": ["attention_tensor_direct"],
        "libkv_cache_manager.dll": ["kv_cache_allocate"],
        "libtoken_cache.dll": ["rolling_hash"],
        "libspeculative_decode.dll": ["generate_draft_tokens"],
        "memory_guardian.dll": ["get_process_memory_mb"],
    }

    # Caminhos de busca para DLLs
    DLL_SEARCH_PATHS = [
        "plugins/common",
        "plugins/generation",
        "core/engine",
        "core/model_loader",
    ]

    def __init__(self, dll_dir: Optional[str] = None, raise_on_error: bool = True):
        """
        Validar todas DLLs no startup.

        Args:
            dll_dir: Diretório das DLLs (default: plugins/common)
            raise_on_error: Se True, levanta erro se alguma DLL falhar

        Raises:
            RuntimeError: Se alguma DLL faltar ou não carregar (se raise_on_error=True)
        """
        self.dll_dir = dll_dir or self._get_default_dll_dir()
        self.raise_on_error = raise_on_error

        # Resultados da validação
        self.missing: List[str] = []
        self.failed_load: List[Tuple[str, str]] = []  # (dll_name, error_message)
        self.failed_functions: List[Tuple[str, str, str]] = []  # (dll_name, function, error)
        self.loaded_dlls: Dict[str, ctypes.CDLL] = {}
        self.dll_paths: Dict[str, str] = {}

        # Validar todas DLLs
        self._validate_all()

    @property
    def is_valid(self) -> bool:
        """Verificar se todas DLLs passaram na validação."""
        return not (self.missing or self.failed_load or self.failed_functions)

    def _get_default_dll_dir(self) -> str:
        """
        Obter diretório padrão das DLLs.

        Returns:
            Caminho absoluto para o diretório das DLLs
        """
        # Tentar múltiplas localizações
        base_dirs = []

        # 1. Diretório do módulo atual
        try:
            module_dir = os.path.dirname(os.path.abspath(__file__))
            base_dirs.append(module_dir)
        except (NameError, OSError):
            pass

        # 2. Diretório do pacote inference_pio
        try:
            import inference_pio

            package_dir = os.path.dirname(os.path.abspath(inference_pio.__file__))
            base_dirs.append(os.path.join(package_dir, "plugins", "common"))
        except (ImportError, AttributeError):
            pass

        # 3. Diretório de trabalho atual
        base_dirs.append(os.getcwd())

        # 4. Scripts directory (para o script check_dlls.py)
        try:
            script_dir = os.path.dirname(os.path.abspath(__file__))
            project_root = os.path.abspath(os.path.join(script_dir, "..", "..", "..", ".."))
            base_dirs.append(
                os.path.join(project_root, "src", "inference_pio", "plugins", "common")
            )
        except (NameError, OSError):
            pass

        # Usar o primeiro diretório que existe
        for base_dir in base_dirs:
            if os.path.isdir(base_dir):
                return base_dir

        # Fallback: diretório atual
        return os.getcwd()

    def _find_dll(self, dll_name: str) -> str:
        """
        Encontrar DLL no sistema de arquivos.

        Tenta:
        1. Nome exato da DLL
        2. Aliases definidos em DLL_SEARCH_ALIASES
        3. Variações com prefixos (lib, sem prefixo)

        Args:
            dll_name: Nome da DLL

        Returns:
            Caminho completo para a DLL

        Raises:
            FileNotFoundError: Se DLL não encontrada
        """
        search_paths = []

        # 1. Diretório configurado
        search_paths.append(os.path.join(self.dll_dir, dll_name))

        # 2. Caminhos relativos ao diretório da DLL
        for search_path in self.DLL_SEARCH_PATHS:
            search_paths.append(os.path.join(self.dll_dir, "..", "..", search_path, dll_name))

        # 3. Diretório atual
        search_paths.append(os.path.join(os.getcwd(), dll_name))

        # 4. Apenas nome (PATH do sistema)
        search_paths.append(dll_name)

        # Tentar cada localização com nome exato
        for path in search_paths:
            normalized = os.path.normpath(path)
            if os.path.exists(normalized):
                logger.debug(f"  DLL encontrada: {normalized}")
                return normalized

        # 5. Tentar aliases se definidos
        if dll_name in self.DLL_SEARCH_ALIASES:
            for alias in self.DLL_SEARCH_ALIASES[dll_name]:
                alias_paths = [
                    os.path.join(self.dll_dir, alias),
                    os.path.join(os.getcwd(), alias),
                    alias,
                ]
                for path in alias_paths:
                    normalized = os.path.normpath(path)
                    if os.path.exists(normalized):
                        logger.debug(f"  DLL encontrada (alias '{alias}'): {normalized}")
                        return normalized

        # 6. Tentar variações com prefixos
        for prefix in self.DLL_PREFIXES:
            if dll_name.startswith("lib") and prefix == "":
                continue
            if not dll_name.startswith("lib") and prefix == "lib":
                pass

            variant_name = f"{prefix}{dll_name}" if prefix else dll_name
            if variant_name == dll_name:
                continue

            variant_paths = [
                os.path.join(self.dll_dir, variant_name),
                os.path.join(os.getcwd(), variant_name),
                variant_name,
            ]
            for path in variant_paths:
                normalized = os.path.normpath(path)
                if os.path.exists(normalized):
                    logger.debug(f"  DLL encontrada (variante '{variant_name}'): {normalized}")
                    return normalized

        raise FileNotFoundError(
            f"DLL não encontrada: {dll_name}\n"
            f"Procurei em:\n" + "\n".join(f"  - {p}" for p in search_paths)
        )

    def _normalize_dll_name(self, dll_name: str) -> str:
        """
        Normalizar nome de DLL (resolver aliases).

        Args:
            dll_name: Nome original da DLL

        Returns:
            Nome canônico da DLL
        """
        return self.DLL_ALIASES.get(dll_name, dll_name)

    def _validate_all(self):
        """Validar todas DLLs e levantar erro se alguma falhar."""
        # Rastrear DLLs canônicas já validadas
        validated_canonical = set()

        for dll_name in self.REQUIRED_DLLS:
            canonical_name = self._normalize_dll_name(dll_name)

            # Pular se já validada (para aliases)
            if canonical_name in validated_canonical:
                continue

            validated_canonical.add(canonical_name)
            self._validate_dll(dll_name, canonical_name)

        # Se alguma falhou e raise_on_error=True, levantar erro
        if self.raise_on_error and not self.is_valid:
            self._raise_error()

    def _validate_dll(self, dll_name: str, canonical_name: Optional[str] = None):
        """
        Validar uma DLL específica.

        1. Verificar se arquivo existe
        2. Verificar se pode carregar
        3. Verificar funções exportadas

        Args:
            dll_name: Nome da DLL para buscar
            canonical_name: Nome canônico para rastreamento (default: dll_name)
        """
        if canonical_name is None:
            canonical_name = dll_name

        # 1. Verificar se arquivo existe
        dll_path = None

        # Tentar primeiro o nome original
        try:
            dll_path = self._find_dll(dll_name)
        except FileNotFoundError:
            # Se falhar e for um alias, tentar o nome canônico
            if dll_name != canonical_name:
                try:
                    dll_path = self._find_dll(canonical_name)
                except FileNotFoundError:
                    self.missing.append(canonical_name)
                    logger.debug(f"  ✗ {canonical_name}: Arquivo não encontrado")
                    return
            else:
                self.missing.append(canonical_name)
                logger.debug(f"  ✗ {canonical_name}: Arquivo não encontrado")
                return

        # Armazenar caminho
        self.dll_paths[canonical_name] = dll_path

        # 2. Verificar se pode carregar
        try:
            dll_handle = ctypes.CDLL(dll_path)
            self.loaded_dlls[canonical_name] = dll_handle
            logger.debug(f"  ✓ {canonical_name}: Carregada com sucesso")
        except OSError as e:
            error_msg = str(e)
            self.failed_load.append((canonical_name, error_msg))
            logger.debug(f"  ✗ {canonical_name}: Falha ao carregar - {error_msg}")
            return

        # 3. Verificar funções exportadas (se aplicável)
        if canonical_name in self.REQUIRED_FUNCTIONS:
            functions = self.REQUIRED_FUNCTIONS[canonical_name]
            for func_name in functions:
                try:
                    func = getattr(dll_handle, func_name, None)
                    if func is None:
                        self.failed_functions.append(
                            (canonical_name, func_name, "Função não encontrada nas exportações")
                        )
                        logger.debug(f"  ✗ {canonical_name}: Função '{func_name}' não encontrada")
                except Exception as e:
                    self.failed_functions.append((canonical_name, func_name, str(e)))
                    logger.debug(f"  ✗ {canonical_name}: Erro ao verificar '{func_name}' - {e}")

    def _raise_error(self):
        """
        Levantar erro claro com instruções de como resolver.

        Raises:
            RuntimeError: Erro detalhado com todas as falhas
        """
        error_parts = []

        # Cabeçalho
        error_parts.append("=" * 60)
        error_parts.append("DLL VALIDATION FAILED")
        error_parts.append("=" * 60)
        error_parts.append("")

        # Resumo
        total_dlls = len(self.REQUIRED_DLLS)
        failed_count = len(self.missing) + len(self.failed_load) + len(self.failed_functions)
        error_parts.append(f"ERROR: {failed_count} DLL(s) failed validation out of {total_dlls}")
        error_parts.append("")

        # DLLs faltando
        if self.missing:
            error_parts.append("Missing files:")
            for dll in self.missing:
                error_parts.append(f"  - {dll}")
            error_parts.append("")

        # Falha ao carregar
        if self.failed_load:
            error_parts.append("Failed to load:")
            for dll_name, error_msg in self.failed_load:
                error_parts.append(f"  - {dll_name} ({error_msg})")
            error_parts.append("")

        # Funções faltando
        if self.failed_functions:
            error_parts.append("Missing functions:")
            for dll_name, func_name, error_msg in self.failed_functions:
                error_parts.append(f"  - {dll_name}: {func_name} ({error_msg})")
            error_parts.append("")

        # Instruções de como resolver
        error_parts.append("How to resolve:")
        error_parts.append("  1. Build missing DLLs: python scripts/build_dlls.py")
        error_parts.append("  2. Ensure all DLLs are in: " + self.dll_dir)
        error_parts.append("  3. Check that C++ build completed successfully")
        error_parts.append("  4. Verify Visual C++ Redistributable is installed")
        error_parts.append("")

        # Caminho verificado
        error_parts.append(f"Checked directory: {self.dll_dir}")
        error_parts.append("=" * 60)

        error_message = "\n".join(error_parts)
        logger.error(error_message)
        raise RuntimeError(error_message)

    def get_report(self) -> str:
        """
        Gerar relatório detalhado da validação.

        Returns:
            String formatada com status de todas DLLs
        """
        report_parts = []

        # Cabeçalho
        report_parts.append("=" * 60)
        report_parts.append("DLL VALIDATION REPORT")
        report_parts.append("=" * 60)
        report_parts.append(f"Checking required DLLs in: {self.dll_dir}")
        report_parts.append("")

        # Obter lista de DLLs canônicas únicas
        canonical_dlls = []
        seen = set()
        for dll_name in self.REQUIRED_DLLS:
            canonical = self._normalize_dll_name(dll_name)
            if canonical not in seen:
                canonical_dlls.append(canonical)
                seen.add(canonical)

        # Status de cada DLL canônica
        for dll_name in canonical_dlls:
            if dll_name in self.missing:
                report_parts.append(f"[FAIL] {dll_name} - File not found")
            elif dll_name in [item[0] for item in self.failed_load]:
                error_msg = next(item[1] for item in self.failed_load if item[0] == dll_name)
                report_parts.append(f"[FAIL] {dll_name} - Failed to load: {error_msg}")
            elif dll_name in [(item[0], item[1]) for item in self.failed_functions]:
                funcs = [item[2] for item in self.failed_functions if item[0] == dll_name]
                report_parts.append(f"[FAIL] {dll_name} - Missing functions: {', '.join(funcs)}")
            else:
                report_parts.append(f"[OK] {dll_name}")

        report_parts.append("")

        # Resumo
        success_count = (
            len(canonical_dlls) - len(self.missing) - len(set(item[0] for item in self.failed_load))
        )
        total = len(canonical_dlls)

        if self.is_valid:
            report_parts.append(f"All {success_count}/{total} DLLs found and loaded successfully!")
        else:
            report_parts.append(f"ERROR: {total - success_count} DLL(s) failed validation")

            if self.missing:
                report_parts.append("")
                report_parts.append("Missing files:")
                for dll in self.missing:
                    report_parts.append(f"  - {dll}")

            if self.failed_load:
                report_parts.append("")
                report_parts.append("Failed to load:")
                for dll_name, error_msg in self.failed_load:
                    report_parts.append(f"  - {dll_name} ({error_msg})")

            if self.failed_functions:
                report_parts.append("")
                report_parts.append("Missing functions:")
                for dll_name, func_name, error_msg in self.failed_functions:
                    report_parts.append(f"  - {dll_name}: {func_name} ({error_msg})")

            report_parts.append("")
            report_parts.append("How to resolve:")
            report_parts.append("  1. Build missing DLLs: python scripts/build_dlls.py")
            report_parts.append("  2. Ensure all DLLs are in: " + self.dll_dir)
            report_parts.append("  3. Check that C++ build completed successfully")

        report_parts.append("=" * 60)

        return "\n".join(report_parts)

    def get_loaded_dll(self, dll_name: str) -> Optional[ctypes.CDLL]:
        """
        Obter handle de uma DLL carregada.

        Args:
            dll_name: Nome da DLL

        Returns:
            Handle da DLL ou None se não carregada
        """
        return self.loaded_dlls.get(dll_name)

    def get_dll_path(self, dll_name: str) -> Optional[str]:
        """
        Obter caminho de uma DLL.

        Args:
            dll_name: Nome da DLL

        Returns:
            Caminho da DLL ou None se não encontrada
        """
        return self.dll_paths.get(dll_name)


def validate_dlls(dll_dir: Optional[str] = None, raise_on_error: bool = True) -> DLLValidator:
    """
    Função utilitária para validar DLLs.

    Args:
        dll_dir: Diretório das DLLs (default: plugins/common)
        raise_on_error: Se True, levanta erro se alguma DLL falhar

    Returns:
        DLLValidator com resultados da validação

    Raises:
        RuntimeError: Se alguma DLL faltar (se raise_on_error=True)
    """
    return DLLValidator(dll_dir=dll_dir, raise_on_error=raise_on_error)
