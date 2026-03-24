#!/usr/bin/env python3
"""
DLLManager - Gerenciador especializado de DLLs para inferência.

Este módulo extrai a lógica de gerenciamento de DLLs do Qwen3VLGenerator
para um componente reutilizável e testável.

Uso:
    from inference_pio.models.qwen3_vl_2b.utils.dll_manager import DLLManager

    # Criar gerenciador
    manager = DLLManager(base_dir="path/to/package")

    # Validar DLLs obrigatórias (levanta erro se faltar)
    manager.validate_required_dlls()

    # Carregar DLL com cache
    dll = manager.load_dll('lazy_model_loader.dll')

    # Carregar kernels CUDA
    cuda_libs = manager.load_cuda_kernels()
"""

import ctypes
import logging
import os
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


class DLLManager:
    """
    Gerenciador de DLLs para inferência.

    Responsabilidades:
    - Encontrar DLLs no sistema de arquivos
    - Validar DLLs obrigatórias
    - Carregar DLLs com cache
    - Carregar kernels CUDA otimizados

    Attributes:
        base_dir: Diretório base para busca de DLLs
        REQUIRED_DLLS: Lista de DLLs obrigatórias
        DLL_SEARCH_PATHS: Caminhos de busca relativos

    Example:
        >>> manager = DLLManager()
        >>> manager.validate_required_dlls()
        >>> dll = manager.load_dll('lazy_model_loader.dll')
        >>> cuda_libs = manager.load_cuda_kernels()
    """

    # DLLs obrigatórias para inferência
    REQUIRED_DLLS: List[str] = [
        # Essenciais para forward pass
        "lazy_model_loader.dll",
        "tensor_ops.dll",
        "tensor_common.dll",  # CommonTensor unificado
        "sampling_ops.dll",
        "tokenizer.dll",
        # Otimizações C++
        "libswiglu_tensor_direct.dll",
        "attention_tensor_direct.dll",
        "libkv_cache_manager.dll",
        "libtoken_cache.dll",
        "libspeculative_decode.dll",
        "memory_guardian.dll",
        # Dependências da lazy_model_loader.dll (devem ser carregadas primeiro)
        "libgqa.dll",
        "libswiglu_mlp.dll",
        "liblm_head_matmul_tensor.dll",
        # Tensores C++ otimizados (NOVOS)
        "cpp_tensor_ops_optimized.dll",  # RMSNorm + Softmax otimizados
    ]

    # Mapeamento de nomes de DLL para caminhos de busca (RELATIVOS ao base_dir)
    DLL_SEARCH_PATHS: List[str] = [
        ".",  # Diretório base (plugins/common)
        "../generation",  # plugins/generation
        "../../core/engine",  # core/engine
        "../../core/model_loader",  # core/model_loader
        "../../../build",  # build/ na raiz do projeto
    ]

    # DLLs CUDA otimizadas (estão em plugins/common/ sem sufixo _sm61)
    CUDA_OPTIMIZED_DLLS: List[str] = [
        "libgqa.dll",
        "libswiglu_tensor_direct.dll",
        "libattention_tensor_direct.dll",
        "liblm_head_matmul_tensor.dll",
        "libpipeline_heterogeneous.dll",
        # DLLs em plugins/common/ diretamente
        "lazy_model_loader.dll",
        "tensor_ops.dll",
        "tensor_common.dll",
        "sampling_ops.dll",
        "tokenizer.dll",
        "memory_guardian.dll",
    ]

    # DLLs de kernels CUDA (5 DLLs compiladas)
    CUDA_KERNEL_DLLS: List[str] = [
        "cuda_attention.dll",
        "cuda_matmul.dll",
        "cuda_softmax.dll",
        "cuda_norm.dll",
        "cuda_kernels.dll",
    ]

    def __init__(self, base_dir: Optional[str] = None):
        """
        Inicializar gerenciador de DLLs.

        Args:
            base_dir: Diretório base para busca (default: diretório do módulo)

        Example:
            >>> manager = DLLManager()  # Usa diretório do módulo
            >>> manager = DLLManager("/path/to/package")  # Usa caminho específico
        """
        self.base_dir = base_dir or self._get_default_base_dir()
        self._dll_cache: Dict[str, ctypes.CDLL] = {}
        self.cuda_libs: Dict[str, ctypes.CDLL] = {}

        logger.info(f"DLLManager inicializado com base_dir: {self.base_dir}")

    def _get_default_base_dir(self) -> str:
        """
        Obter diretório base padrão.

        Returns:
            Caminho absoluto para o diretório do módulo
        """
        try:
            # Diretório do módulo atual (utils/)
            module_dir = os.path.dirname(os.path.abspath(__file__))
            # Voltar dois níveis: utils -> qwen3_vl_2b -> models
            models_dir = os.path.abspath(os.path.join(module_dir, "..", ".."))
            # Caminho para plugins/common
            plugins_common = os.path.join(models_dir, "..", "plugins", "common")
            plugins_common = os.path.normpath(plugins_common)

            # Verificar se existe, senão fallback para diretório atual
            if os.path.exists(plugins_common):
                logger.info(f"DLL base_dir: {plugins_common}")
                return plugins_common
            else:
                logger.warning(
                    f"plugins/common não encontrado em {plugins_common}, usando módulo dir"
                )
                return os.path.join(models_dir, "plugins", "common")
        except (NameError, OSError) as e:
            # Fallback: diretório atual
            logger.warning(f"Erro ao obter base_dir: {e}, usando cwd")
            return os.getcwd()

    def _find_dll(self, dll_name: str) -> str:
        """
        Encontrar DLL no sistema de arquivos.

        DLLs CUDA otimizadas estão em plugins/common/ sem sufixo _sm61.
        cpp_tensor_ops_optimized.dll está em build/ na raiz.

        Estratégia de busca:
        1. Caminhos relativos a partir do base_dir
        2. Caminho absoluto para build/ na raiz
        3. Diretório atual
        4. PATH do sistema

        Args:
            dll_name: Nome da DLL (ex: 'libgqa.dll')

        Returns:
            Caminho completo para a DLL

        Raises:
            RuntimeError: Se DLL não encontrada

        Example:
            >>> manager._find_dll('lazy_model_loader.dll')
            '/path/to/plugins/common/lazy_model_loader.dll'
        """
        # Diretório base
        base_dir = self.base_dir

        # Construir lista de caminhos de busca
        search_paths = []

        # 1. Caminhos relativos
        for search_path in self.DLL_SEARCH_PATHS:
            full_path = os.path.normpath(os.path.join(base_dir, search_path, dll_name))
            search_paths.append(full_path)

        # 2. Caminho absoluto para build/ na raiz do projeto
        project_root = os.path.abspath(os.path.join(base_dir, "..", "..", "..", ".."))
        build_path = os.path.join(project_root, "build", dll_name)
        search_paths.append(build_path)

        # 3. Diretório atual
        search_paths.append(os.path.join(base_dir, dll_name))
        search_paths.append(dll_name)

        # Procurar DLL
        for path in search_paths:
            normalized = os.path.normpath(path)
            if os.path.exists(normalized):
                logger.info(f"  ✓ DLL encontrada: {dll_name} em {normalized}")
                return normalized

        # DLL não encontrada - levantar erro detalhado
        raise RuntimeError(
            f"DLL obrigatória não encontrada: {dll_name}\n"
            f"Procurei em:\n" + "\n".join(f"  - {p}" for p in search_paths)
        )

    def validate_required_dlls(self) -> None:
        """
        Validar todas DLLs obrigatórias.

        Verifica se todas DLLs em REQUIRED_DLLS existem e podem ser carregadas.
        Carrega cada DLL no cache para uso posterior.

        DLLs de dependência (libgqa, libswiglu_mlp, liblm_head_matmul_tensor)
        devem ser carregadas antes da lazy_model_loader.dll.

        Raises:
            RuntimeError: Se alguma DLL faltar ou não carregar

        Example:
            >>> manager = DLLManager()
            >>> manager.validate_required_dlls()  # Levanta erro se faltar
        """
        logger.info("Validando DLLs obrigatórias...")
        missing_dlls = []

        # Carregar dependências primeiro (antes de lazy_model_loader.dll)
        dependency_dlls = [
            "libgqa.dll",
            "libswiglu_mlp.dll",
            "liblm_head_matmul_tensor.dll",
        ]

        for dll_name in dependency_dlls:
            try:
                dll_path = self._find_dll(dll_name)
                # Carregar DLL no cache
                self._dll_cache[dll_name] = ctypes.CDLL(dll_path)
                logger.info(f"  ✓ {dll_name}: {dll_path}")
            except (RuntimeError, OSError) as e:
                missing_dlls.append(dll_name)
                logger.error(f"  ✗ {dll_name}: NÃO ENCONTRADA")
                logger.error(f"    Erro: {e}")

        # Carregar demais DLLs
        for dll_name in self.REQUIRED_DLLS:
            # Pular dependências já carregadas
            if dll_name in dependency_dlls:
                continue
            try:
                dll_path = self._find_dll(dll_name)
                # Carregar DLL no cache
                self._dll_cache[dll_name] = ctypes.CDLL(dll_path)
                logger.info(f"  ✓ {dll_name}: {dll_path}")
            except (RuntimeError, OSError) as e:
                missing_dlls.append(dll_name)
                logger.error(f"  ✗ {dll_name}: NÃO ENCONTRADA")
                logger.error(f"    Erro: {e}")

        if missing_dlls:
            raise RuntimeError(
                f"DLLs obrigatórias faltando: {', '.join(missing_dlls)}\n"
                f"Sem estas DLLs, as otimizações C++ não funcionarão.\n"
                f"Verifique se o build foi completado corretamente."
            )

        logger.info(f"✓ Todas {len(self.REQUIRED_DLLS)} DLLs validadas com sucesso")

    def load_dll(self, name: str) -> ctypes.CDLL:
        """
        Carregar DLL com cache.

        Usa cache interno para evitar recarregar a mesma DLL múltiplas vezes.

        Args:
            name: Nome da DLL para carregar

        Returns:
            Handle da DLL carregada

        Raises:
            RuntimeError: Se DLL não encontrada ou não carregar

        Example:
            >>> manager = DLLManager()
            >>> dll = manager.load_dll('lazy_model_loader.dll')
            >>> dll2 = manager.load_dll('lazy_model_loader.dll')  # Usa cache
        """
        # Inicializar cache se necessário
        if not hasattr(self, "_dll_cache"):
            self._dll_cache = {}

        # Verificar cache
        if name not in self._dll_cache:
            dll_path = self._find_dll(name)
            self._dll_cache[name] = ctypes.CDLL(dll_path)
            logger.debug(f"  DLL carregada: {name} de {dll_path}")
        else:
            logger.debug(f"  DLL do cache: {name}")

        return self._dll_cache[name]

    def load_cuda_kernels(self) -> Dict[str, ctypes.CDLL]:
        """
        Carregar DLLs de kernels CUDA.

        Carrega as 5 DLLs compiladas:
        - cuda_attention.dll: GQA Attention na GPU
        - cuda_matmul.dll: Matrix multiplication na GPU
        - cuda_softmax.dll: Softmax na GPU
        - cuda_norm.dll: RMS Norm na GPU
        - cuda_kernels.dll: Kernels unificados (LM Head, Embedding)

        Returns:
            Dicionário com handles das DLLs carregadas

        Note:
            Adiciona CUDA bin ao PATH para carregar cudart64.dll
            Busca DLLs em múltiplos caminhos:
            1. models/qwen3_vl_2b/build/ (prioritário)
            2. plugins/cuda/build/
            3. plugins/cuda/
            4. PATH do sistema
        """
        logger.info("[CUDA] Buscando kernels CUDA...")

        # Diretório base do módulo
        module_dir = os.path.dirname(os.path.abspath(__file__))

        # Construir múltiplos caminhos de busca para DLLs CUDA
        # Estratégia: buscar em todos os locais possíveis
        possible_base_dirs = [
            # 1. models/qwen3_vl_2b/build/ (prioritário - onde DLLs foram compiladas)
            os.path.abspath(os.path.join(module_dir, "..", "..", "build")),
            # 2. plugins/cuda/build/
            os.path.abspath(os.path.join(module_dir, "..", "..", "..", "plugins", "cuda", "build")),
            # 3. plugins/cuda/
            os.path.abspath(os.path.join(module_dir, "..", "..", "..", "plugins", "cuda")),
            # 4. Diretório atual
            os.getcwd(),
        ]

        # Adicionar CUDA bin ao PATH e dll_directory para carregar cudart64.dll
        cuda_bin = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin"
        if os.path.exists(cuda_bin):
            if hasattr(os, "add_dll_directory"):
                try:
                    os.add_dll_directory(cuda_bin)
                    logger.info(f"  Adicionado CUDA bin ao dll_directory: {cuda_bin}")
                except Exception as e:
                    logger.warning(f"  Erro ao adicionar dll_directory: {e}")
            if cuda_bin not in os.environ.get("PATH", ""):
                os.environ["PATH"] = cuda_bin + ";" + os.environ.get("PATH", "")
                logger.info(f"  Adicionado CUDA bin ao PATH: {cuda_bin}")

        # Carregar DLLs
        for dll_name in self.CUDA_KERNEL_DLLS:
            dll_loaded = False

            # Tentar múltiplos caminhos
            for base_dir in possible_base_dirs:
                dll_path = os.path.join(base_dir, dll_name)
                dll_path = os.path.normpath(dll_path)

                if os.path.exists(dll_path):
                    try:
                        lib = ctypes.CDLL(dll_path)
                        self.cuda_libs[dll_name] = lib
                        logger.info(f"  [CUDA] Loaded {dll_name} de {dll_path}")
                        dll_loaded = True
                        break  # DLL encontrada e carregada, parar busca
                    except Exception as e:
                        logger.error(f"  [CUDA] Failed to load {dll_name} de {dll_path}: {e}")

            # Se não encontrou em nenhum caminho, tentar PATH do sistema
            if not dll_loaded:
                try:
                    lib = ctypes.CDLL(dll_name)
                    self.cuda_libs[dll_name] = lib
                    logger.info(f"  [CUDA] Loaded {dll_name} do PATH do sistema")
                    dll_loaded = True
                except Exception as e:
                    logger.warning(f"  [CUDA] DLL not found: {dll_name} ({e})")

        logger.info(f"  [CUDA] {len(self.cuda_libs)}/{len(self.CUDA_KERNEL_DLLS)} DLLs carregadas")
        return self.cuda_libs

    def get_cached_dll(self, name: str) -> Optional[ctypes.CDLL]:
        """
        Obter DLL do cache sem carregar.

        Args:
            name: Nome da DLL

        Returns:
            Handle da DLL ou None se não estiver no cache

        Example:
            >>> manager.load_dll('test.dll')
            >>> dll = manager.get_cached_dll('test.dll')  # Retorna do cache
            >>> dll2 = manager.get_cached_dll('nonexistent.dll')  # Retorna None
        """
        return self._dll_cache.get(name)

    def get_cuda_dll(self, name: str) -> Optional[ctypes.CDLL]:
        """
        Obter DLL CUDA carregada.

        Args:
            name: Nome da DLL CUDA

        Returns:
            Handle da DLL ou None se não carregada

        Example:
            >>> manager.load_cuda_kernels()
            >>> attn_lib = manager.get_cuda_dll('cuda_attention.dll')
        """
        return self.cuda_libs.get(name)

    def is_dll_loaded(self, name: str) -> bool:
        """
        Verificar se DLL está carregada.

        Args:
            name: Nome da DLL

        Returns:
            True se DLL está no cache

        Example:
            >>> manager.load_dll('test.dll')
            >>> manager.is_dll_loaded('test.dll')
            True
        """
        return name in self._dll_cache

    def is_cuda_loaded(self) -> bool:
        """
        Verificar se kernels CUDA estão carregados.

        Returns:
            True se alguma DLL CUDA está carregada
        """
        return len(self.cuda_libs) > 0

    def get_loaded_dlls(self) -> Dict[str, str]:
        """
        Obter lista de DLLs carregadas com seus caminhos.

        Returns:
            Dicionário {nome_dll: caminho}

        Example:
            >>> manager.load_dll('test.dll')
            >>> manager.get_loaded_dlls()
            {'test.dll': '/path/to/test.dll'}
        """
        result = {}
        for name, dll in self._dll_cache.items():
            # Tentar obter caminho da DLL
            try:
                if hasattr(dll, "_name"):
                    result[name] = dll._name
                else:
                    result[name] = "unknown"
            except Exception:
                result[name] = "unknown"
        return result

    def clear_cache(self) -> None:
        """
        Limpar cache de DLLs.

        Note:
            DLLs carregadas não são descarregadas (limitação do ctypes).
            Apenas o cache interno é limpo.
        """
        logger.info("Limpando cache de DLLs...")
        self._dll_cache.clear()
        self.cuda_libs.clear()


# Funções utilitárias de conveniência


def create_dll_manager(base_dir: Optional[str] = None) -> DLLManager:
    """
    Criar instância de DLLManager.

    Args:
        base_dir: Diretório base para busca (opcional)

    Returns:
        Instância de DLLManager

    Example:
        >>> manager = create_dll_manager()
    """
    return DLLManager(base_dir=base_dir)


def validate_dlls(base_dir: Optional[str] = None) -> DLLManager:
    """
    Validar DLLs obrigatórias.

    Args:
        base_dir: Diretório base para busca (opcional)

    Returns:
        DLLManager com DLLs validadas

    Raises:
        RuntimeError: Se alguma DLL faltar

    Example:
        >>> manager = validate_dlls()  # Levanta erro se faltar
    """
    manager = DLLManager(base_dir=base_dir)
    manager.validate_required_dlls()
    return manager


__all__ = [
    "DLLManager",
    "create_dll_manager",
    "validate_dlls",
]

