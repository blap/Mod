"""
Plugin Manager para FlashAttention

Gerenciador de plugins FlashAttention com:
- Detecção automática de versão disponível
- Seleção de melhor versão (v3 > v2 > fallback)
- Cache de plugins carregados
- Auto-detecção de arquitetura GPU

Autor: Inference PIO Team
Data: 2026-03-22
"""

import ctypes
import logging
import os
import platform
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


class PluginManager:
    """
    Gerenciador de plugins FlashAttention.
    
    Features:
    - Detecção automática de arquitetura GPU
    - Seleção de melhor versão disponível (v3 > v2 > fallback)
    - Cache de plugins carregados
    - Fallback para Python quando CUDA não disponível
    
    Exemplo:
        >>> manager = PluginManager()
        >>> plugin = manager.get_best_plugin()
        >>> if plugin.load():
        ...     output = plugin.execute((Q, K, V))
        ...     plugin.unload()
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Inicializa o Plugin Manager.
        
        Args:
            config: Configuração opcional para plugins
        """
        self.config = config or {}
        self._plugin_cache: Dict[str, Any] = {}
        self._detected_arch: Optional[str] = None
        self._available_versions: List[str] = []
        
        self._detect_architecture()
        self._detect_available_versions()
    
    def _detect_architecture(self) -> None:
        """
        Detecta arquitetura GPU CUDA.
        
        Tenta detectar via:
        1. Variáveis de ambiente CUDA
        2. nvidia-smi (se disponível)
        3. Fallback para arquitetura genérica
        """
        arch_env = os.environ.get("CUDA_ARCHITECTURES", "")
        
        if arch_env:
            archs = arch_env.split(";")
            if archs:
                self._detected_arch = f"sm_{archs[0]}"
                logger.info(f"Arquitetura detectada via env: {self._detected_arch}")
                return
        
        try:
            import subprocess
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=5
            )
            if result.returncode == 0:
                compute_cap = result.stdout.strip().replace(".", "")
                self._detected_arch = f"sm_{compute_cap}"
                logger.info(f"Arquitetura detectada via nvidia-smi: {self._detected_arch}")
                return
        except Exception:
            pass
        
        self._detected_arch = "sm_75"
        logger.info(f"Arquitetura default: {self._detected_arch}")
    
    def _detect_available_versions(self) -> None:
        """Detecta versões de FlashAttention disponíveis."""
        dll_names = {
            "v3": ["flash_attention_v3.dll", "flash_attention_3.dll"],
            "v2": ["flash_attention_v2.dll", "flash_attention_2.dll"],
        }
        
        search_paths = [
            Path(__file__).parent,
            Path(__file__).parent / "build",
            Path(__file__).parent.parent.parent.parent / "build",
        ]
        
        for version, names in dll_names.items():
            for dll_name in names:
                for base_path in search_paths:
                    dll_path = base_path / dll_name
                    if dll_path.exists():
                        if version not in self._available_versions:
                            self._available_versions.append(version)
                            logger.debug(f"Versão {version} disponível: {dll_path}")
                        break
        
        logger.info(f"Versões disponíveis: {self._available_versions}")
    
    def get_best_plugin(self) -> Any:
        """
        Obtém melhor plugin disponível.
        
        Prioridade: v3 > v2 > fallback Python
        
        Returns:
            Plugin FlashAttention (v3, v2, ou fallback)
        """
        if "v3" in self._available_versions:
            return self._get_or_create_plugin("v3")
        elif "v2" in self._available_versions:
            return self._get_or_create_plugin("v2")
        else:
            logger.info("Nenhuma DLL encontrada, usando fallback Python")
            return self._get_or_create_plugin("v2")
    
    def get_plugin(self, version: str) -> Any:
        """
        Obtém plugin de versão específica.
        
        Args:
            version: Versão desejada ("v2", "v3")
        
        Returns:
            Plugin da versão especificada
        
        Raises:
            ValueError: Se versão não suportada
        """
        if version not in ("v2", "v3"):
            raise ValueError(f"Versão não suportada: {version}. Use 'v2' ou 'v3'.")
        
        return self._get_or_create_plugin(version)
    
    def _get_or_create_plugin(self, version: str) -> Any:
        """
        Obtém ou cria plugin do cache.
        
        Args:
            version: Versão do plugin
        
        Returns:
            Plugin da versão especificada
        """
        if version in self._plugin_cache:
            logger.debug(f"Plugin {version} obtido do cache")
            return self._plugin_cache[version]
        
        if version == "v3":
            from .v3_plugin import FlashAttentionV3Plugin
            plugin = FlashAttentionV3Plugin(self.config)
        elif version == "v2":
            from .v2_plugin import FlashAttentionV2Plugin
            plugin = FlashAttentionV2Plugin(self.config)
        else:
            raise ValueError(f"Versão desconhecida: {version}")
        
        self._plugin_cache[version] = plugin
        logger.debug(f"Plugin {version} criado e cacheado")
        
        return plugin
    
    def get_device_info(self) -> Dict[str, Any]:
        """
        Obtém informações do dispositivo.
        
        Returns:
            Dict com informações: architecture, available_versions, has_cuda
        """
        plugin = self.get_best_plugin()
        plugin_info = plugin.get_device_info() if plugin.is_loaded else {}
        
        return {
            "architecture": self._detected_arch,
            "available_versions": self._available_versions,
            "has_cuda": len(self._available_versions) > 0,
            "platform": platform.system(),
            "plugin_info": plugin_info,
        }
    
    def clear_cache(self) -> None:
        """Limpa cache de plugins e faz unload."""
        for version, plugin in list(self._plugin_cache.items()):
            try:
                plugin.unload()
            except Exception as e:
                logger.error(f"Erro ao unload plugin {version}: {e}")
        
        self._plugin_cache.clear()
        logger.info("Plugin cache cleared")
    
    def is_version_available(self, version: str) -> bool:
        """
        Verifica se versão está disponível.
        
        Args:
            version: Versão para verificar
        
        Returns:
            bool: True se versão está disponível
        """
        return version in self._available_versions
    
    def get_supported_architectures(self, version: str) -> List[str]:
        """
        Obtém arquiteturas suportadas por uma versão.
        
        Args:
            version: Versão do plugin
        
        Returns:
            Lista de arquiteturas suportadas
        """
        plugin = self.get_plugin(version)
        return getattr(plugin, "SUPPORTED_ARCHITECTURES", [])
    
    def __enter__(self) -> "PluginManager":
        """Context manager entry."""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Context manager exit - limpa cache."""
        self.clear_cache()


def create_flash_attention_plugin(
    version: Optional[str] = None,
    config: Optional[Dict[str, Any]] = None,
) -> Any:
    """
    Factory function para criar plugin FlashAttention.
    
    Args:
        version: Versão específica ("v2", "v3", None=auto)
        config: Configuração do plugin
    
    Returns:
        Plugin FlashAttention
    
    Exemplo:
        >>> plugin = create_flash_attention_plugin("v3")
        >>> plugin.load()
    """
    manager = PluginManager(config or {})
    
    if version is None:
        return manager.get_best_plugin()
    else:
        return manager.get_plugin(version)


__all__ = ["PluginManager", "create_flash_attention_plugin"]
