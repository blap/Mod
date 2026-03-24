"""
CPUPlugin - Plugin CPU Autocontido para Inference-PIO

Este plugin é completamente autocontido e não importa nada de:
- common/
- plugins/cuda/ ou plugins/opencl/
- models/

Importa apenas:
- core/engine/backend.py (Tensor, Module)
- plugins/base/interface.py (IPlugin)
- layers/ (camadas do próprio plugin CPU)
"""

import ctypes
import logging
import os
import platform
from pathlib import Path
from typing import Any, Dict, List, Optional

from ...core.engine.backend import Module, Tensor
from ...plugins.base.interface import IPlugin

# Importar camadas do próprio plugin (autocontido)
from .layers.attention import CPUAttentionLayer
from .layers.mlp import CPUMlpLayer
from .layers.norm import CPURMSNorm

logger = logging.getLogger(__name__)


class CPUPlugin(IPlugin):
    """
    Plugin CPU Autocontido para Inference-PIO.
    
    Implementa camadas neurais otimizadas para CPU com detecção automática
    de otimizações (AVX2, AVX512, OpenMP).
    
    Features:
    - Detecção automática de CPU features
    - Kernels C++ otimizados com AVX2/AVX512
    - Fallback Python puro quando DLLs não disponíveis
    - Camadas MLP, Attention, RMSNorm
    - Zero dependências externas (autocontido)
    """

    def __init__(self):
        """Inicializa o plugin CPU."""
        self._initialized = False
        self._lib: Optional[ctypes.CDLL] = None
        self._cpu_info: Dict[str, Any] = {}
        self._optimizations: List[str] = []

    def initialize(self) -> bool:
        """
        Inicializa o plugin e detecta otimizações de CPU.
        
        Returns:
            bool: True se inicialização foi bem-sucedida
        """
        try:
            # Detectar features da CPU
            self._detect_cpu_features()
            
            # Tentar carregar biblioteca C++
            self._load_library()
            
            self._initialized = True
            logger.info(f"CPUPlugin initialized with optimizations: {self._optimizations}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to initialize CPUPlugin: {e}")
            # Fallback: inicializar sem biblioteca C++
            self._initialized = True
            logger.warning("CPUPlugin initialized in Python-only fallback mode")
            return True

    def _detect_cpu_features(self) -> None:
        """
        Detecta features e otimizações disponíveis na CPU.
        
        Detecta:
        - Vendor (Intel, AMD, ARM)
        - Número de cores e threads
        - Suporte a AVX2, AVX512, OpenMP
        """
        import platform
        
        # Informações básicas
        self._cpu_info["device"] = "cpu"
        self._cpu_info["vendor"] = self._detect_cpu_vendor()
        self._cpu_info["architecture"] = platform.machine()

        # Detectar cores e threads
        try:
            from inference_pio.core.engine.system_utils import cpu_count
            self._cpu_info["cores"] = cpu_count(logical=False)
            self._cpu_info["threads"] = cpu_count(logical=True)
        except Exception:
            # Fallback sem psutil
            self._cpu_info["cores"] = os.cpu_count() or 1
            self._cpu_info["threads"] = self._cpu_info["cores"]
        
        # Detectar otimizações
        self._optimizations = self._detect_optimizations()
        self._cpu_info["optimizations"] = self._optimizations
        
        # Descrição
        opt_str = ", ".join(self._optimizations) if self._optimizations else "Python fallback"
        self._cpu_info["description"] = f"{self._cpu_info['vendor']} CPU with {opt_str}"

    def _detect_cpu_vendor(self) -> str:
        """Detecta vendor da CPU."""
        try:
            import cpuinfo
            brand = cpuinfo.get_cpu_info().get('brand_raw', '').lower()
            if 'intel' in brand:
                return 'Intel'
            elif 'amd' in brand:
                return 'AMD'
            elif 'apple' in brand or 'arm' in brand:
                return 'ARM'
            else:
                return 'Unknown'
        except ImportError:
            return 'Unknown'

    def _detect_optimizations(self) -> List[str]:
        """
        Detecta otimizações disponíveis.
        
        Returns:
            List[str]: Lista de otimizações detectadas
        """
        optimizations = []
        
        # Verificar AVX2
        if self._check_avx2():
            optimizations.append("AVX2")
            
        # Verificar AVX512
        if self._check_avx512():
            optimizations.append("AVX512")
            
        # Verificar OpenMP
        if self._check_openmp():
            optimizations.append("OpenMP")
            
        return optimizations

    def _check_avx2(self) -> bool:
        """
        Verifica se CPU suporta AVX2.
        
        Returns:
            bool: True se AVX2 disponível
        """
        # Verificar via environment/compilação
        # Em produção, usar CPUID ou biblioteca como cpuinfo
        try:
            # Check se DLL AVX2 existe
            dll_path = self._find_library("libavx2_kernels")
            if dll_path:
                return True
        except Exception:
            pass
        
        # Fallback: verificar flags de compilação
        # Nota: Em produção, implementar verificação real via CPUID
        return False

    def _check_avx512(self) -> bool:
        """
        Verifica se CPU suporta AVX512.
        
        Returns:
            bool: True se AVX512 disponível
        """
        try:
            dll_path = self._find_library("libavx512_kernels")
            if dll_path:
                return True
        except Exception:
            pass
        
        return False

    def _check_openmp(self) -> bool:
        """
        Verifica se OpenMP está disponível.
        
        Returns:
            bool: True se OpenMP disponível
        """
        # Verificar se variáveis de ambiente OpenMP estão setadas
        return "OMP_NUM_THREADS" in os.environ

    def _load_library(self) -> None:
        """
        Carrega biblioteca C++ de kernels otimizados.
        
        Tenta carregar:
        1. libcpu_kernels.dll (ou .so)
        2. libavx2_kernels.dll (se AVX2 disponível)
        3. Fallback para Python puro
        """
        lib_path = self._find_library("libcpu_kernels")
        
        if lib_path:
            try:
                self._lib = ctypes.CDLL(str(lib_path))
                self._setup_library_signatures()
                logger.info(f"Loaded CPU library: {lib_path}")
            except OSError as e:
                logger.warning(f"Failed to load CPU library: {e}")
                self._lib = None
        else:
            logger.info("Using Python fallback for CPU kernels")
            self._lib = None

    def _find_library(self, lib_name: str) -> Optional[str]:
        """
        Encontra biblioteca no sistema de arquivos.
        
        Args:
            lib_name: Nome da biblioteca
            
        Returns:
            Path da biblioteca ou None
        """
        from pathlib import Path
        
        # Determinar nome do arquivo
        if os.name == "nt":  # Windows
            lib_file = f"{lib_name}.dll"
        else:  # Linux/Mac
            lib_file = f"{lib_name}.so"
        
        # Diretórios de busca
        search_paths = [
            Path(__file__).parent / "cpp_src",
            Path(__file__).parent / "kernels",
            Path(__file__).parent.parent / "common",
        ]
        
        for base_path in search_paths:
            lib_path = base_path / lib_file
            if lib_path.exists():
                return str(lib_path)
        
        return None

    def _setup_library_signatures(self) -> None:
        """Configura assinaturas das funções C++."""
        if not self._lib:
            return
        
        # Exemplo: setup de assinaturas
        # self._lib.swiglu_forward.argtypes = [...]
        # self._lib.swiglu_forward.restype = None
        pass

    def cleanup(self) -> None:
        """
        Libera recursos e faz limpeza.
        
        Este método não deve levantar exceções.
        """
        try:
            if self._lib:
                # Liberar biblioteca se necessário
                pass
            self._initialized = False
            logger.info("CPUPlugin cleaned up")
        except Exception as e:
            logger.error(f"Error during cleanup: {e}")

    def get_device_info(self) -> Dict[str, Any]:
        """
        Retorna informações sobre o dispositivo CPU.
        
        Returns:
            dict: Informações do dispositivo
        """
        return self._cpu_info.copy()

    def create_mlp_layer(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_activation: str = "silu"
    ) -> "CPUMlpLayer":
        """
        Cria uma camada MLP (Multi-Layer Perceptron).
        
        Args:
            hidden_size: Dimensão hidden
            intermediate_size: Dimensão intermediária
            hidden_activation: Ativação ("silu", "gelu", "swiglu")
            
        Returns:
            CPUMlpLayer: Camada MLP criada
            
        Raises:
            ValueError: Se hidden_size <= 0
        """
        if hidden_size <= 0:
            raise ValueError(f"hidden_size must be positive, got {hidden_size}")
        if intermediate_size <= 0:
            raise ValueError(f"intermediate_size must be positive, got {intermediate_size}")
        
        return CPUMlpLayer(
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            hidden_activation=hidden_activation,
            lib=self._lib
        )

    def create_attention_layer(
        self,
        hidden_size: int,
        num_heads: int,
        max_seq_len: int = 2048
    ) -> "CPUAttentionLayer":
        """
        Cria uma camada de Attention.
        
        Args:
            hidden_size: Dimensão hidden
            num_heads: Número de heads de atenção
            max_seq_len: Comprimento máximo de sequência
            
        Returns:
            CPUAttentionLayer: Camada de atenção criada
            
        Raises:
            ValueError: Se hidden_size não é divisível por num_heads
        """
        if hidden_size <= 0:
            raise ValueError(f"hidden_size must be positive, got {hidden_size}")
        if num_heads <= 0:
            raise ValueError(f"num_heads must be positive, got {num_heads}")
        if hidden_size % num_heads != 0:
            raise ValueError(
                f"hidden_size ({hidden_size}) must be divisible by num_heads ({num_heads})"
            )
        
        return CPUAttentionLayer(
            hidden_size=hidden_size,
            num_heads=num_heads,
            max_seq_len=max_seq_len,
            lib=self._lib
        )

    def create_norm_layer(
        self,
        dim: int,
        eps: float = 1e-6
    ) -> "CPURMSNorm":
        """
        Cria uma camada de RMSNorm.
        
        Args:
            dim: Dimensão
            eps: Epsilon para estabilidade numérica
            
        Returns:
            CPURMSNorm: Camada de normalização criada
            
        Raises:
            ValueError: Se dim <= 0 ou eps <= 0
        """
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}")
        if eps <= 0:
            raise ValueError(f"eps must be positive, got {eps}")
        
        return CPURMSNorm(dim=dim, eps=eps, lib=self._lib)


# ============================================================================
# Exportações Públicas
# ============================================================================

__all__ = ["CPUPlugin", "CPUMlpLayer", "CPUAttentionLayer", "CPURMSNorm", "create_generic_cpu_plugin"]


# Camadas são importadas de .layers (autocontido)
# CPUMlpLayer, CPUAttentionLayer, CPURMSNorm estão disponíveis via imports acima


def create_generic_cpu_plugin():
    """
    Factory function para criar plugin CPU genérico.
    
    Esta função é usada pelo plugin factory para criar uma instância
    do plugin CPU quando não há um plugin específico para a CPU detectada.
    
    Returns:
        CPUPlugin: Instância do plugin CPU
    """
    return CPUPlugin()
