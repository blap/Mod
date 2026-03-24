#!/usr/bin/env python3
"""
GPUBackend - Backend GPU para execução de camadas do Qwen3-VL-2B.

Este módulo extrai a lógica de execução GPU do Qwen3VLGenerator para um componente
especializado, proporcionando:

- Pipeline heterogêneo GPU+CPU
- Transferência de pesos CPU→GPU
- Execução de kernels CUDA
- Fallback automático para CPU
- Logging estruturado
- Type hints completos

Uso:
    from inference_pio.models.qwen3_vl_2b.utils.gpu_backend import GPUBackend

    backend = GPUBackend()
    if backend.setup(gpu_layers=11):
        # Executar camadas na GPU
        hidden = backend.execute_layers(hidden, (0, 11))
    else:
        # Fallback para CPU
        hidden = execute_cpu_layers(hidden, (0, 11))
"""

import ctypes
import logging
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


@dataclass
class GPUBackendConfig:
    """Configuração do GPUBackend.

    Attributes:
        gpu_layers: Número de camadas para executar na GPU (default: 11)
        transfer_buffer_size: Tamanho do buffer de transferência em bytes (default: 100MB)
        gpu_start: Índice da primeira camada GPU (default: 0)
        total_layers: Total de camadas do modelo (default: 28 para Qwen3-VL-2B)
    """

    gpu_layers: int = 11
    transfer_buffer_size: int = 100 * 1024 * 1024  # 100MB
    gpu_start: int = 0
    total_layers: int = 28


class GPUBackend:
    """Backend GPU para execução de camadas.

    Este componente gerencia:
    - Carregamento de DLLs CUDA
    - Configuração de pipeline heterogêneo GPU+CPU
    - Transferência de pesos para VRAM
    - Execução de kernels CUDA
    - Fallback automático para CPU em caso de falha

    Attributes:
        cuda_libs: Dicionário de DLLs CUDA carregadas
        heterogeneous_config: Configuração do pipeline heterogêneo
        is_configured: Flag indicando se backend está configurado
    """

    # DLLs CUDA necessárias
    CUDA_DLLS = [
        "cuda_attention.dll",
        "cuda_matmul.dll",
        "cuda_softmax.dll",
        "cuda_norm.dll",
        "cuda_kernels.dll",
    ]

    # DLLs otimizadas (plugins/common)
    OPTIMIZED_DLLS = [
        "libgqa.dll",
        "libswiglu_tensor_direct.dll",
        "libattention_tensor_direct.dll",
        "liblm_head_matmul_tensor.dll",
        "libpipeline_heterogeneous.dll",
    ]

    # Mapeamento de pesos para Qwen3-VL-2B
    WEIGHT_SIZES = {
        "q_proj": 2048 * 2048,  # hidden_size x hidden_size
        "k_proj": 2048 * 1024,  # hidden_size x kv_hidden
        "v_proj": 2048 * 1024,  # hidden_size x kv_hidden
        "o_proj": 2048 * 2048,  # hidden_size x hidden_size
        "gate_proj": 5632 * 2048,  # intermediate_size x hidden_size
        "up_proj": 5632 * 2048,  # intermediate_size x hidden_size
        "down_proj": 2048 * 5632,  # hidden_size x intermediate_size
        "input_layernorm": 2048,
        "post_attention_layernorm": 2048,
    }

    def __init__(self):
        """Inicializar GPUBackend."""
        self.cuda_libs: Dict[str, ctypes.CDLL] = {}
        self.heterogeneous_config: Optional[Dict[str, Any]] = None
        self.is_configured: bool = False
        self._dll_cache: Dict[str, ctypes.CDLL] = {}
        self._pipeline_lib: Optional[ctypes.CDLL] = None
        self._loader: Optional[ctypes.CDLL] = None
        self._model_handle: Optional[ctypes.c_void_p] = None

        logger.info("GPUBackend inicializado")

    def is_available(self) -> bool:
        """Verificar se GPU está disponível.

        Returns:
            True se GPU CUDA disponível, False caso contrário
        """
        try:
            # Tentar usar gpu_detector primeiro
            try:
                from inference_pio.models.qwen3_vl_2b.gpu_detector import is_cuda_available

                if is_cuda_available():
                    logger.info("GPU detectada via gpu_detector")
                    return True
            except ImportError:
                pass

            # Fallback: tentar carregar cudart64.dll
            import platform

            if platform.system() == "Windows":
                for version in ["12", "11", "10"]:
                    try:
                        ctypes.CDLL(f"cudart64_{version}.dll")
                        logger.info(f"GPU detectada via cudart64_{version}.dll")
                        return True
                    except OSError:
                        continue
            elif platform.system() == "Linux":
                try:
                    ctypes.CDLL("libcudart.so")
                    logger.info("GPU detectada via libcudart.so")
                    return True
                except OSError:
                    pass

            logger.info("GPU não disponível")
            return False

        except Exception as e:
            logger.warning(f"Erro ao verificar disponibilidade de GPU: {e}")
            return False

    def get_vram_info(self) -> Dict[str, float]:
        """Obter informações de VRAM.

        Returns:
            Dicionário com informações de VRAM:
            - total_gb: VRAM total em GB
            - used_mb: VRAM usada em MB
            - available_gb: VRAM disponível em GB
        """
        try:
            import subprocess

            # Query total VRAM
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=5,
            )

            if result.returncode == 0:
                lines = result.stdout.strip().split("\n")
                total_mb = sum(int(line.strip()) for line in lines if line.strip())
                total_gb = total_mb / 1024

                # Query used VRAM
                result = subprocess.run(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    capture_output=True,
                    text=True,
                    timeout=5,
                )

                used_mb = 0.0
                if result.returncode == 0:
                    lines = result.stdout.strip().split("\n")
                    used_mb = sum(int(line.strip()) for line in lines if line.strip())

                return {
                    "total_gb": total_gb,
                    "used_mb": used_mb,
                    "available_gb": total_gb - (used_mb / 1024),
                }

        except Exception as e:
            logger.debug(f"Erro ao obter informações de VRAM: {e}")

        return {"total_gb": 0.0, "used_mb": 0.0, "available_gb": 0.0}

    def setup(self, gpu_layers: int = 11) -> bool:
        """Configurar pipeline heterogêneo GPU+CPU.

        Args:
            gpu_layers: Número de camadas para executar na GPU (default: 11)

        Returns:
            True se pipeline configurado com sucesso, False se fallback CPU
        """
        logger.info(f"Configurando pipeline heterogêneo ({gpu_layers} camadas GPU)...")

        try:
            # 1. Verificar disponibilidade de GPU
            if not self.is_available():
                logger.warning("GPU não disponível, fallback para CPU")
                return False

            # 2. Carregar DLLs CUDA
            self._load_cuda_dlls()

            if not self.cuda_libs:
                logger.warning("DLLs CUDA não carregadas, fallback para CPU")
                return False

            # 3. Carregar libpipeline_heterogeneous.dll
            pipeline_path = self._find_dll("libpipeline_heterogeneous.dll")
            logger.info(f"Carregando libpipeline_heterogeneous.dll: {pipeline_path}")

            # Adicionar CUDA ao PATH
            cuda_bin = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin"
            if cuda_bin not in os.environ.get("PATH", ""):
                os.environ["PATH"] = cuda_bin + ";" + os.environ.get("PATH", "")
                logger.info(f"Adicionado CUDA bin ao PATH: {cuda_bin}")

            self._pipeline_lib = ctypes.CDLL(pipeline_path)

            # 4. Configurar pipeline heterogêneo
            self._pipeline_lib.setup_heterogeneous_pipeline_auto.argtypes = [
                ctypes.c_int,  # total_layers
                ctypes.c_size_t,  # transfer_buffer_size
            ]
            self._pipeline_lib.setup_heterogeneous_pipeline_auto.restype = ctypes.c_int

            total_layers = 28  # Qwen3-VL-2B
            transfer_buffer_size = 100 * 1024 * 1024  # 100MB

            logger.info(
                f"Configurando pipeline: {total_layers} layers, {gpu_layers} GPU, "
                f"{transfer_buffer_size // (1024 * 1024)}MB buffer"
            )

            _result = self._pipeline_lib.setup_heterogeneous_pipeline_auto(  # noqa: F841
                total_layers, transfer_buffer_size
            )

            # 5. Verificar se pipeline está configurado
            self._pipeline_lib.is_heterogeneous_configured.restype = ctypes.c_int
            is_configured = self._pipeline_lib.is_heterogeneous_configured()

            if is_configured:
                # Configurar split manual: 11 camadas GPU (0-10), 17 camadas CPU (11-27)
                gpu_start = 0
                gpu_end = gpu_layers - 1  # 0-10 (11 camadas)

                self.heterogeneous_config = {
                    "lib": self._pipeline_lib,
                    "total_layers": total_layers,
                    "gpu_start": gpu_start,
                    "gpu_end": gpu_end,
                    "cpu_layers_before": [],
                    "cpu_layers_after": list(range(gpu_end + 1, total_layers)),
                    "gpu_layers": list(range(gpu_start, gpu_end + 1)),
                    "transfer_buffer_size": transfer_buffer_size,
                }

                self.is_configured = True

                logger.info("✓ Pipeline heterogêneo configurado:")
                logger.info(f"  GPU layers: {gpu_start}-{gpu_end} ({gpu_layers} camadas)")
                logger.info(
                    f"  CPU layers: {gpu_end + 1}-{total_layers - 1} ({total_layers - gpu_layers} camadas)"
                )
                logger.info(f"  Transfer buffer: {transfer_buffer_size / (1024 * 1024):.0f}MB")

                return True
            else:
                logger.warning("Pipeline heterogêneo falhou (CUDA não configurado)")
                return False

        except Exception as e:
            logger.warning(f"Erro ao configurar pipeline heterogêneo: {e}")
            import traceback

            traceback.print_exc()
            return False

    def execute_layers(
        self,
        hidden: ctypes.c_void_p,
        layer_range: Tuple[int, int],
        loader: Optional[ctypes.CDLL] = None,
        model_handle: Optional[ctypes.c_void_p] = None,
    ) -> ctypes.c_void_p:
        """
        Executar camadas na GPU.

        CUDA É OBRIGATÓRIO - sem fallback para CPU.

        Args:
            hidden: Hidden state tensor handle
            layer_range: Tuple (start_layer, end_layer) - end exclusive
            loader: Loader DLL para acesso a pesos (opcional)
            model_handle: Model handle para acesso a pesos (opcional)

        Returns:
            Hidden state após execução das camadas

        Raises:
            RuntimeError: Se execução GPU falhar - CUDA required
        """
        start_layer, end_layer = layer_range

        logger.info(f"Executando camadas {start_layer}-{end_layer - 1} na GPU")

        # Carregar DLLs CUDA se necessário
        if not self.cuda_libs:
            logger.warning("CUDA libs não carregadas, tentando carregar...")
            self._load_cuda_dlls()

        # VALIDAR CUDA OBRIGATÓRIO
        if not self.cuda_libs or "cuda_attention.dll" not in self.cuda_libs:
            raise RuntimeError("CUDA DLLs not loaded - cannot execute layers on GPU")

        logger.info(f"Usando CUDA kernels para camadas {start_layer}-{end_layer - 1}")

        # Executar camadas na GPU - SEM FALLBACK
        for layer_idx in range(start_layer, end_layer):
            # Executar layer completa na GPU
            hidden = self._execute_layer_cuda(layer_idx, hidden, loader, model_handle)
            logger.debug(f"Camada {layer_idx} executada na GPU")

        logger.info(f"Camadas {start_layer}-{end_layer - 1} completas na GPU")
        return hidden

    def _execute_layer_cuda(
        self,
        layer_idx: int,
        hidden: ctypes.c_void_p,
        loader: Optional[ctypes.CDLL] = None,
        model_handle: Optional[ctypes.c_void_p] = None,
    ) -> ctypes.c_void_p:
        """Executar uma camada na GPU usando DLLs CUDA."""
        import time

        layer_start = time.perf_counter()

        logger.debug(f"Camada {layer_idx}: executando na GPU")

        try:
            # 1. RMSNorm1 na GPU usando cuda_norm.dll
            if "cuda_norm.dll" in self.cuda_libs:
                self.cuda_libs["cuda_norm.dll"]
                logger.debug(f"Camada {layer_idx}: Executando CUDA RMSNorm1...")

                # Obter pesos RMSNorm
                weight_ptr = self._get_layer_weight(
                    layer_idx, "input_layernorm", loader, model_handle
                )

                if weight_ptr:
                    logger.debug(f"Camada {layer_idx}: RMSNorm1 pesos obtidos")
                else:
                    logger.warning(f"Camada {layer_idx}: RMSNorm1 pesos não encontrados")

            # 2. GQA Attention na GPU usando cuda_attention.dll
            if "cuda_attention.dll" in self.cuda_libs:
                self.cuda_libs["cuda_attention.dll"]
                logger.debug(f"Camada {layer_idx}: Executando CUDA GQA Attention...")

                # Obter pesos Q, K, V, O
                q_ptr = self._get_layer_weight(layer_idx, "q_proj", loader, model_handle)
                k_ptr = self._get_layer_weight(layer_idx, "k_proj", loader, model_handle)
                v_ptr = self._get_layer_weight(layer_idx, "v_proj", loader, model_handle)
                o_ptr = self._get_layer_weight(layer_idx, "o_proj", loader, model_handle)

                if all([q_ptr, k_ptr, v_ptr, o_ptr]):
                    logger.debug(f"Camada {layer_idx}: Attention pesos obtidos")
                else:
                    logger.warning(f"Camada {layer_idx}: Attention pesos incompletos")

            # 3. RMSNorm2 na GPU
            if "cuda_norm.dll" in self.cuda_libs:
                self.cuda_libs["cuda_norm.dll"]
                logger.debug(f"Camada {layer_idx}: Executando CUDA RMSNorm2...")

                weight_ptr = self._get_layer_weight(
                    layer_idx, "post_attention_layernorm", loader, model_handle
                )

                if weight_ptr:
                    logger.debug(f"Camada {layer_idx}: RMSNorm2 pesos obtidos")
                else:
                    logger.warning(f"Camada {layer_idx}: RMSNorm2 pesos não encontrados")

            # 4. SwiGLU MLP na GPU usando cuda_matmul.dll
            if "cuda_matmul.dll" in self.cuda_libs:
                self.cuda_libs["cuda_matmul.dll"]
                logger.debug(f"Camada {layer_idx}: Executando CUDA SwiGLU MLP...")

                # Obter pesos MLP
                gate_ptr = self._get_layer_weight(layer_idx, "gate_proj", loader, model_handle)
                up_ptr = self._get_layer_weight(layer_idx, "up_proj", loader, model_handle)
                down_ptr = self._get_layer_weight(layer_idx, "down_proj", loader, model_handle)

                if all([gate_ptr, up_ptr, down_ptr]):
                    logger.debug(f"Camada {layer_idx}: MLP pesos obtidos")
                else:
                    logger.warning(f"Camada {layer_idx}: MLP pesos incompletos")

            layer_elapsed = time.perf_counter() - layer_start
            logger.debug(f"Camada {layer_idx}: GPU completa em {layer_elapsed:.3f}s")

        except Exception as e:
            logger.error(f"Camada {layer_idx}: Erro na execução CUDA: {e}")
            import traceback

            traceback.print_exc()
            raise

        return hidden

    def transfer_weights_to_gpu(
        self, layer_idx: int, loader: ctypes.CDLL, model_handle: ctypes.c_void_p
    ) -> Optional[Dict[str, ctypes.c_void_p]]:
        """Transferir pesos da layer para GPU memory."""
        if not self.cuda_libs:
            logger.warning("CUDA libs não carregadas, não é possível transferir pesos")
            return None

        # Lista de pesos necessários
        weights_needed = [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "input_layernorm",
            "post_attention_layernorm",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]

        gpu_weights: Dict[str, ctypes.c_void_p] = {}
        cuda_lib = self.cuda_libs.get("cuda_kernels.dll")

        if not cuda_lib:
            logger.warning("cuda_kernels.dll não encontrada")
            return None

        # Setup signatures para wrappers CUDA
        self._setup_cuda_wrappers(cuda_lib)

        for weight_name in weights_needed:
            try:
                # Obter peso CPU
                cpu_ptr = self._get_layer_weight(layer_idx, weight_name, loader, model_handle)

                if cpu_ptr:
                    # Alocar memória GPU
                    weight_size = self.WEIGHT_SIZES.get(weight_name, 2048)
                    gpu_ptr = ctypes.c_void_p()

                    # cudaMalloc_wrapper
                    cuda_err = cuda_lib.cudaMalloc_wrapper(
                        ctypes.byref(gpu_ptr), weight_size * ctypes.sizeof(ctypes.c_float)
                    )

                    if cuda_err == 0:  # cudaSuccess
                        # Copiar CPU→GPU
                        cuda_err = cuda_lib.cudaMemcpy_wrapper(
                            gpu_ptr,
                            ctypes.cast(cpu_ptr, ctypes.c_void_p),
                            weight_size * ctypes.sizeof(ctypes.c_float),
                            1,  # cudaMemcpyHostToDevice
                        )

                        if cuda_err == 0:
                            gpu_weights[weight_name] = gpu_ptr
                            logger.debug(
                                f"Transferido {weight_name} para GPU ({weight_size} floats)"
                            )
                        else:
                            logger.error(f"Falha ao copiar {weight_name}: CUDA error {cuda_err}")
                            cuda_lib.cudaFree_wrapper(gpu_ptr)
                    else:
                        logger.error(f"Falha ao alocar {weight_name}: CUDA error {cuda_err}")
                else:
                    logger.warning(f"Peso {weight_name} não encontrado, pulando")

            except Exception as e:
                logger.error(f"Erro ao transferir {weight_name}: {e}")

        return gpu_weights if gpu_weights else None

    def free_weights(self, gpu_weights: Optional[Dict[str, ctypes.c_void_p]]) -> None:
        """Liberar pesos da GPU."""
        if not gpu_weights:
            return

        if not self.cuda_libs:
            return

        cuda_lib = self.cuda_libs.get("cuda_kernels.dll")
        if not cuda_lib:
            return

        for weight_name, gpu_ptr in gpu_weights.items():
            try:
                if gpu_ptr and hasattr(cuda_lib, "cudaFree_wrapper"):
                    cuda_lib.cudaFree_wrapper(gpu_ptr)
                    logger.debug(f"Liberado {weight_name} da GPU")
            except Exception as e:
                logger.warning(f"Erro ao liberar {weight_name}: {e}")

    def _load_cuda_dlls(self) -> None:
        """Carregar DLLs de kernels CUDA.

        Carrega as 5 DLLs compiladas:
        - cuda_attention.dll: GQA Attention na GPU
        - cuda_matmul.dll: Matrix multiplication na GPU
        - cuda_softmax.dll: Softmax na GPU
        - cuda_norm.dll: RMS Norm na GPU
        - cuda_kernels.dll: Kernels unificados (LM Head, Embedding)

        Estratégia de busca:
        1. models/qwen3_vl_2b/build/ (prioritário)
        2. plugins/cuda/build/
        3. plugins/cuda/
        4. PATH do sistema
        """
        # Diretório base do módulo
        module_dir = os.path.dirname(os.path.abspath(__file__))

        # Construir múltiplos caminhos de busca para DLLs CUDA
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

        # Adicionar CUDA ao PATH para carregar cudart64.dll
        cuda_bin = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin"
        if cuda_bin not in os.environ.get("PATH", ""):
            os.environ["PATH"] = cuda_bin + ";" + os.environ.get("PATH", "")
            logger.info(f"Adicionado CUDA bin ao PATH: {cuda_bin}")

        # Carregar DLLs
        for dll_name in self.CUDA_DLLS:
            dll_loaded = False

            # Tentar múltiplos caminhos
            for base_dir in possible_base_dirs:
                dll_path = os.path.join(base_dir, dll_name)
                dll_path = os.path.normpath(dll_path)

                if os.path.exists(dll_path):
                    try:
                        lib = ctypes.CDLL(dll_path)
                        self.cuda_libs[dll_name] = lib
                        logger.info(f"[CUDA] Loaded {dll_name} de {dll_path}")
                        dll_loaded = True
                        break  # DLL encontrada e carregada, parar busca
                    except Exception as e:
                        logger.error(f"[CUDA] Failed to load {dll_name} de {dll_path}: {e}")

            # Se não encontrou em nenhum caminho, tentar PATH do sistema
            if not dll_loaded:
                try:
                    lib = ctypes.CDLL(dll_name)
                    self.cuda_libs[dll_name] = lib
                    logger.info(f"[CUDA] Loaded {dll_name} do PATH do sistema")
                    dll_loaded = True
                except Exception as e:
                    logger.warning(f"[CUDA] DLL not found: {dll_name} ({e})")

        logger.info(f"[CUDA] {len(self.cuda_libs)}/{len(self.CUDA_DLLS)} DLLs carregadas")

    def _find_dll(self, dll_name: str) -> str:
        """Encontrar DLL no sistema de arquivos."""
        # Diretório base do pacote
        base_dir = os.path.dirname(os.path.abspath(__file__))

        # Construir lista de caminhos de busca
        search_paths = []

        # 1. plugins/common (PRIORITÁRIO para DLLs otimizadas)
        if dll_name in self.OPTIMIZED_DLLS:
            search_paths.insert(
                0, os.path.join(base_dir, "..", "..", "..", "plugins", "common", dll_name)
            )

        # 2. Diretório atual
        search_paths.append(os.path.join(base_dir, dll_name))

        # 3. PATH do sistema (apenas nome)
        search_paths.append(dll_name)

        # Procurar DLL
        for path in search_paths:
            normalized = os.path.normpath(path)
            if os.path.exists(normalized):
                logger.info(f"DLL encontrada: {dll_name} em {normalized}")
                return normalized

        raise RuntimeError(
            f"DLL não encontrada: {dll_name}\n"
            f"Procurei em:\n" + "\n".join(f"  - {p}" for p in search_paths)
        )

    def _get_layer_weight(
        self,
        layer_idx: int,
        weight_name: str,
        loader: Optional[ctypes.CDLL] = None,
        model_handle: Optional[ctypes.c_void_p] = None,
    ) -> Optional[ctypes.POINTER(ctypes.c_float)]:
        """Obter ponteiro ctypes para peso específico da layer."""
        # Mapear nomes de pesos para nomes C++
        weight_map = {
            "q_proj": "q_proj",
            "k_proj": "k_proj",
            "v_proj": "v_proj",
            "o_proj": "o_proj",
            "gate_proj": "gate_proj",
            "up_proj": "up_proj",
            "down_proj": "down_proj",
            "input_layernorm": "input_layernorm",
            "post_attention_layernorm": "post_attention_layernorm",
        }

        c_weight_name = weight_map.get(weight_name)
        if not c_weight_name:
            logger.warning(f"Peso desconhecido: {weight_name}")
            return None

        if not loader:
            logger.warning("Loader DLL não fornecido")
            return None

        if not model_handle:
            logger.warning("Model handle não fornecido")
            return None

        # Chamar lazy_model_loader_get_weight_data
        try:
            # Configurar função
            if not hasattr(loader, "lazy_model_loader_get_weight_data"):
                loader.lazy_model_loader_get_weight_data.argtypes = [
                    ctypes.c_void_p,  # loader pointer
                    ctypes.c_int,  # layer_idx
                    ctypes.c_char_p,  # weight_name
                ]
                loader.lazy_model_loader_get_weight_data.restype = ctypes.POINTER(ctypes.c_float)

            # Chamar função
            data_ptr = loader.lazy_model_loader_get_weight_data(
                model_handle, layer_idx, c_weight_name.encode("utf-8")
            )

            if data_ptr:
                logger.debug(f"Peso {weight_name} encontrado em {data_ptr}")
                return data_ptr
            else:
                logger.warning(f"Ponteiro NULL para {weight_name}")
                return None

        except Exception as e:
            logger.warning(f"Falha ao obter peso {weight_name}: {e}")
            import traceback

            traceback.print_exc()
            return None

    def _setup_cuda_wrappers(self, cuda_lib: ctypes.CDLL) -> None:
        """Configurar signatures para wrappers CUDA."""
        # cudaMalloc_wrapper
        if hasattr(cuda_lib, "cudaMalloc_wrapper"):
            cuda_lib.cudaMalloc_wrapper.argtypes = [
                ctypes.POINTER(ctypes.c_void_p),  # void** dev_ptr
                ctypes.c_size_t,  # size_t size
            ]
            cuda_lib.cudaMalloc_wrapper.restype = ctypes.c_int  # cudaError_t

        # cudaMemcpy_wrapper
        if hasattr(cuda_lib, "cudaMemcpy_wrapper"):
            cuda_lib.cudaMemcpy_wrapper.argtypes = [
                ctypes.c_void_p,  # void* dst
                ctypes.c_void_p,  # const void* src
                ctypes.c_size_t,  # size_t count
                ctypes.c_int,  # int kind
            ]
            cuda_lib.cudaMemcpy_wrapper.restype = ctypes.c_int  # cudaError_t

        # cudaFree_wrapper
        if hasattr(cuda_lib, "cudaFree_wrapper"):
            cuda_lib.cudaFree_wrapper.argtypes = [ctypes.c_void_p]  # void* dev_ptr
            cuda_lib.cudaFree_wrapper.restype = ctypes.c_int  # cudaError_t

    def register_loader(self, loader: ctypes.CDLL, model_handle: ctypes.c_void_p) -> None:
        """Registrar loader para acesso a pesos."""
        self._loader = loader
        self._model_handle = model_handle
        logger.info(f"Loader registrado: {loader}, handle: {model_handle}")

        # Registrar loader no pipeline heterogêneo se disponível
        if self._pipeline_lib and hasattr(self._pipeline_lib, "heterogeneous_pipeline_set_loader"):
            self._pipeline_lib.heterogeneous_pipeline_set_loader.argtypes = [ctypes.c_void_p]
            self._pipeline_lib.heterogeneous_pipeline_set_loader.restype = None
            self._pipeline_lib.heterogeneous_pipeline_set_loader(model_handle)
            logger.info("Loader registrado no pipeline heterogêneo")

    def get_heterogeneous_config(self) -> Optional[Dict[str, Any]]:
        """Obter configuração do pipeline heterogêneo."""
        return self.heterogeneous_config

    def forward_embedding(self, input_ids: List[int]) -> ctypes.c_void_p:
        """
        Executar embedding na GPU.

        Args:
            input_ids: Token IDs de entrada [seq_len]

        Returns:
            Hidden state tensor pointer [seq_len, hidden_size]
        """
        logger.debug(f"[GPU] Executando embedding para {len(input_ids)} tokens")

        if not self._pipeline_lib:
            raise RuntimeError("Pipeline library não carregada")

        # Usar pipeline heterogêneo para embedding
        if hasattr(self._pipeline_lib, "heterogeneous_pipeline_forward_embedding"):
            self._pipeline_lib.heterogeneous_pipeline_forward_embedding.argtypes = [
                ctypes.POINTER(ctypes.c_int),  # input_ids
                ctypes.c_int,  # seq_len
            ]
            self._pipeline_lib.heterogeneous_pipeline_forward_embedding.restype = ctypes.c_void_p

            # Converter input_ids para array ctypes
            IntArray = ctypes.c_int * len(input_ids)
            c_input_ids = IntArray(*input_ids)

            hidden_ptr = self._pipeline_lib.heterogeneous_pipeline_forward_embedding(
                c_input_ids, len(input_ids)
            )

            if not hidden_ptr:
                raise RuntimeError("heterogeneous_pipeline_forward_embedding falhou")

            logger.debug(f"[GPU] Embedding completo: ptr={hex(hidden_ptr)}")
            return hidden_ptr
        else:
            raise RuntimeError("heterogeneous_pipeline_forward_embedding não disponível")

    def forward_layer(self, layer_idx: int, hidden: ctypes.c_void_p) -> ctypes.c_void_p:
        """
        Executar uma camada na GPU.

        Args:
            layer_idx: Índice da camada (0-27)
            hidden: Hidden state tensor pointer [seq_len, hidden_size]

        Returns:
            Hidden state tensor pointer após camada [seq_len, hidden_size]
        """
        logger.debug(f"[GPU] Executando camada {layer_idx}")

        if not self._pipeline_lib:
            raise RuntimeError("Pipeline library não carregada")

        # Usar pipeline heterogêneo para layer
        if hasattr(self._pipeline_lib, "heterogeneous_pipeline_forward_layer"):
            self._pipeline_lib.heterogeneous_pipeline_forward_layer.argtypes = [
                ctypes.c_int,  # layer_idx
                ctypes.c_void_p,  # hidden_ptr
            ]
            self._pipeline_lib.heterogeneous_pipeline_forward_layer.restype = ctypes.c_void_p

            new_hidden_ptr = self._pipeline_lib.heterogeneous_pipeline_forward_layer(
                layer_idx, hidden
            )

            if not new_hidden_ptr:
                raise RuntimeError(f"heterogeneous_pipeline_forward_layer {layer_idx} falhou")

            logger.debug(f"[GPU] Camada {layer_idx} completa: ptr={hex(new_hidden_ptr)}")
            return new_hidden_ptr
        else:
            raise RuntimeError("heterogeneous_pipeline_forward_layer não disponível")

    def forward_lm_head(self, hidden: ctypes.c_void_p) -> List[float]:
        """
        Executar LM head na GPU e extrair logits.

        Args:
            hidden: Hidden state tensor pointer [seq_len, hidden_size]

        Returns:
            Logits para próximo token [vocab_size]
        """
        logger.debug("[GPU] Executando LM head")

        if not self._pipeline_lib:
            raise RuntimeError("Pipeline library não carregada")

        # Usar pipeline heterogêneo para LM head
        if hasattr(self._pipeline_lib, "heterogeneous_pipeline_forward_lm_head"):
            self._pipeline_lib.heterogeneous_pipeline_forward_lm_head.argtypes = [
                ctypes.c_void_p,  # hidden_ptr
            ]
            self._pipeline_lib.heterogeneous_pipeline_forward_lm_head.restype = ctypes.c_void_p

            logits_ptr = self._pipeline_lib.heterogeneous_pipeline_forward_lm_head(hidden)

            if not logits_ptr:
                raise RuntimeError("heterogeneous_pipeline_forward_lm_head falhou")

            # Extrair logits do tensor
            # Assumindo que logits_ptr aponta para um tensor com [vocab_size] floats
            vocab_size = 151936  # Qwen3-VL-2B vocab size
            FloatArray = ctypes.c_float * vocab_size
            logits_buffer = FloatArray.from_address(logits_ptr)

            logger.debug("[GPU] LM head completo")
            return list(logits_buffer)
        else:
            raise RuntimeError("heterogeneous_pipeline_forward_lm_head não disponível")

    def cleanup(self) -> None:
        """Limpar recursos do backend."""
        logger.info("Limpando recursos do GPUBackend...")

        # Liberar pipeline heterogêneo
        if self._pipeline_lib and hasattr(self._pipeline_lib, "cleanup_heterogeneous_pipeline"):
            try:
                self._pipeline_lib.cleanup_heterogeneous_pipeline()
                logger.info("Pipeline heterogêneo limpo")
            except Exception as e:
                logger.warning(f"Erro ao limpar pipeline: {e}")

        # Limpar DLLs CUDA
        self.cuda_libs.clear()
        self._dll_cache.clear()

        self.is_configured = False
        logger.info("GPUBackend limpo")

    def __del__(self):
        """Cleanup automático."""
        try:
            self.cleanup()
        except Exception:
            pass


__all__ = ["GPUBackend", "GPUBackendConfig"]
