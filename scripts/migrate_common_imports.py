"""
Script para migrar imports de common/ para novos locais

Este script atualiza automaticamente todos os imports que referenciam
o diretório common/ para os novos locais apropriados.
"""

import os
import re
from pathlib import Path

# Mapeamento de imports de common/ para novos locais
IMPORT_MAPPINGS = {
    # Hardware analyzer
    "from ..common.hardware.hardware_analyzer import": "from ..plugins.base.hardware_analyzer import",
    "from ...common.hardware.hardware_analyzer import": "from ...plugins.base.hardware_analyzer import",
    "from inference_pio.common.hardware.hardware_analyzer import": "from inference_pio.plugins.base.hardware_analyzer import",
    
    # Interfaces
    "from ..common.interfaces.improved_base_plugin_interface import": "from ..plugins.base.interface import",
    "from ...common.interfaces.improved_base_plugin_interface import": "from ...plugins.base.interface import",
    "from inference_pio.common.interfaces.improved_base_plugin_interface import": "from inference_pio.plugins.base.interface import",
    
    # Security
    "from ..common.security.security_manager import": "from ..plugins.base.security_manager import",
    "from ...common.security.security_manager import": "from ...plugins.base.security_manager import",
    "from inference_pio.common.security.security_manager import": "from inference_pio.plugins.base.security_manager import",
    
    # Config
    "from inference_pio.common.config.model_config_base import": "from inference_pio.models.qwen3_vl_2b.config_base import",
    
    # Utils - lib_loader (cada plugin tem o seu)
    "from ...common.utils.lib_loader import": "from ..utils.lib_loader import",
    "from ....common.utils.lib_loader import": "from ....utils.lib_loader import",
    
    # Custom components - tokenizer
    "from ...common.custom_components.tokenizer import": "from ..utils.tokenizer import",
    "from inference_pio.models.qwen3_vl_2b import tokenizer_helpers": "from inference_pio.models.qwen3_vl_2b import tokenizer_helpers",  # Manter
    
    # Managers
    "from ...common.managers.batch_manager import": "from ..utils.batch_manager import",
    
    # Processing
    "from ...common.processing.prompt_utils import": "from ..processing.prompt_utils import",
    
    # Testing
    "from inference_pio.common.testing import": "from inference_pio.tests import",
}

# Plugins common wrappers - manter em plugins/common/
PLUGINS_COMMON_PATTERNS = [
    "from inference_pio.plugins.common",
    "from ...plugins.common",
    "from ..plugins.common",
]


def migrate_file(file_path: Path) -> bool:
    """
    Migrar imports em um arquivo.
    
    Returns:
        True se o arquivo foi modificado, False caso contrário
    """
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()
        
        original_content = content
        modified = False
        
        # Aplicar mapeamentos
        for old_import, new_import in IMPORT_MAPPINGS.items():
            if old_import in content:
                content = content.replace(old_import, new_import)
                modified = True
                print(f"  ✓ {file_path.name}: {old_import} -> {new_import}")
        
        # Escrever de volta se modificado
        if modified:
            with open(file_path, "w", encoding="utf-8") as f:
                f.write(content)
        
        return modified
    
    except Exception as e:
        print(f"  ✗ Erro ao processar {file_path}: {e}")
        return False


def migrate_all(root_dir: Path):
    """Migrar todos os arquivos Python em um diretório."""
    modified_count = 0
    processed_count = 0
    
    for py_file in root_dir.rglob("*.py"):
        # Ignorar __pycache__ e diretórios ocultos
        if "__pycache__" in str(py_file) or ".git" in str(py_file):
            continue
        
        # Ignorar o próprio diretório common/ (será eliminado)
        if "common" in str(py_file) and "inference_pio\\common" in str(py_file):
            continue
        
        processed_count += 1
        
        if migrate_file(py_file):
            modified_count += 1
    
    print(f"\n{'='*60}")
    print(f"Migração concluída!")
    print(f"Arquivos processados: {processed_count}")
    print(f"Arquivos modificados: {modified_count}")
    print(f"{'='*60}")


if __name__ == "__main__":
    # Diretório raiz do projeto
    root = Path(__file__).parent / "src" / "inference_pio"
    
    print(f"Migrando imports de common/ em {root}")
    print(f"{'='*60}\n")
    
    migrate_all(root)
