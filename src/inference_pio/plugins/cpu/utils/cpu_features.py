"""
CPU Features - Detecção de Features de CPU

Detecta capacidades da CPU para otimizações:
- AVX2
- AVX512
- OpenMP
- Número de cores/threads
"""

import logging
import os
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class CPUFeatures:
    """
    Detector de features de CPU.
    
    Detecta:
    - Vendor (Intel, AMD, ARM)
    - Arquitetura
    - Número de cores e threads
    - Suporte a instruções vetoriais (AVX2, AVX512)
    - Disponibilidade de OpenMP
    """

    def __init__(self):
        """Inicializa detector de CPU."""
        self._info: Dict[str, Any] = {}
        self._optimizations: List[str] = []
        self._detect()

    def _detect(self) -> None:
        """Detecta todas as features da CPU."""
        self._detect_basic_info()
        self._detect_optimizations()

    def _detect_basic_info(self) -> None:
        """Detecta informações básicas da CPU."""
        import platform
        
        self._info["device"] = "cpu"
        self._info["vendor"] = self._detect_vendor()
        self._info["architecture"] = platform.machine()

        # Detectar cores e threads
        try:
            from inference_pio.core.engine.system_utils import cpu_count
            self._info["cores"] = cpu_count(logical=False)
            self._info["threads"] = cpu_count(logical=True)
        except Exception:
            # Fallback sem psutil
            cores = os.cpu_count() or 1
            self._info["cores"] = cores
            self._info["threads"] = cores

    def _detect_vendor(self) -> str:
        """
        Detecta vendor da CPU.
        
        Returns:
            str: Vendor ("Intel", "AMD", "ARM", "Unknown")
        """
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
        except Exception as e:
            logger.warning(f"Failed to detect CPU vendor: {e}")
            return 'Unknown'

    def _detect_optimizations(self) -> None:
        """Detecta otimizações disponíveis."""
        self._optimizations = []
        
        if self._check_avx2():
            self._optimizations.append("AVX2")
            
        if self._check_avx512():
            self._optimizations.append("AVX512")
            
        if self._check_openmp():
            self._optimizations.append("OpenMP")
        
        # Adicionar ao info
        self._info["optimizations"] = self._optimizations
        
        # Criar descrição
        opt_str = ", ".join(self._optimizations) if self._optimizations else "Python fallback"
        self._info["description"] = f"{self._info['vendor']} CPU with {opt_str}"

    def _check_avx2(self) -> bool:
        """
        Verifica se CPU suporta AVX2.
        
        Returns:
            bool: True se AVX2 disponível
        """
        # Verificar via environment
        # Em produção, usar CPUID
        try:
            # Check se há flags de AVX2 em /proc/cpuinfo (Linux)
            if os.name != "nt":  # Linux/Mac
                try:
                    with open("/proc/cpuinfo", "r") as f:
                        cpuinfo_content = f.read()
                        if "avx2" in cpuinfo_content:
                            return True
                except Exception:
                    pass
            
            # Windows: verificar via biblioteca ou fallback
            # Por enquanto, retornar False (usará Python fallback)
            return False
            
        except Exception as e:
            logger.warning(f"Failed to check AVX2: {e}")
            return False

    def _check_avx512(self) -> bool:
        """
        Verifica se CPU suporta AVX512.
        
        Returns:
            bool: True se AVX512 disponível
        """
        try:
            if os.name != "nt":  # Linux/Mac
                try:
                    with open("/proc/cpuinfo", "r") as f:
                        cpuinfo_content = f.read()
                        if "avx512" in cpuinfo_content.lower():
                            return True
                except Exception:
                    pass
            
            return False
            
        except Exception as e:
            logger.warning(f"Failed to check AVX512: {e}")
            return False

    def _check_openmp(self) -> bool:
        """
        Verifica se OpenMP está disponível.
        
        Returns:
            bool: True se OpenMP disponível
        """
        # Verificar variáveis de ambiente
        return "OMP_NUM_THREADS" in os.environ

    def get_info(self) -> Dict[str, Any]:
        """
        Retorna informações da CPU.
        
        Returns:
            Dict[str, Any]: Informações da CPU
        """
        return self._info.copy()

    def get_optimizations(self) -> List[str]:
        """
        Retorna lista de otimizações disponíveis.
        
        Returns:
            List[str]: Lista de otimizações
        """
        return self._optimizations.copy()

    def has_avx2(self) -> bool:
        """
        Verifica se tem AVX2.
        
        Returns:
            bool: True se AVX2 disponível
        """
        return "AVX2" in self._optimizations

    def has_avx512(self) -> bool:
        """
        Verifica se tem AVX512.
        
        Returns:
            bool: True se AVX512 disponível
        """
        return "AVX512" in self._optimizations

    def has_openmp(self) -> bool:
        """
        Verifica se tem OpenMP.
        
        Returns:
            bool: True se OpenMP disponível
        """
        return "OpenMP" in self._optimizations


# Singleton para reutilizar detecção
_instance: Optional[CPUFeatures] = None


def get_cpu_features() -> CPUFeatures:
    """
    Retorna singleton de CPUFeatures.
    
    Returns:
        CPUFeatures: Instância singleton
    """
    global _instance
    if _instance is None:
        _instance = CPUFeatures()
    return _instance


__all__ = ["CPUFeatures", "get_cpu_features"]
