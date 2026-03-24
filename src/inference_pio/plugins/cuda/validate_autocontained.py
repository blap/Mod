"""
Validador de Autocontenção do Plugin CUDA

Verifica se o plugin CUDA tem zero imports proibidos:
- common/
- models/
- plugins/cpu/
- plugins/opencl/
- plugins/amd/
- plugins/intel/

Imports permitidos:
- core/engine/backend.py
- plugins/base/interface.py
- plugins/base/gpu_interface.py
- Python stdlib
- Próprio plugin (plugins.cuda.*)
"""

import os
import re
import sys
from pathlib import Path
from typing import List, Tuple


# Imports proibidos
FORBIDDEN_IMPORTS = [
    r"from\s+.*common\s+import",
    r"import\s+.*common",
    r"from\s+.*models\s+import",
    r"import\s+.*models",
    r"from\s+.*plugins\.cpu\s+import",
    r"import\s+.*plugins\.cpu",
    r"from\s+.*plugins\.opencl\s+import",
    r"import\s+.*plugins\.opencl",
    r"from\s+.*plugins\.amd\s+import",
    r"import\s+.*plugins\.amd",
    r"from\s+.*plugins\.intel\s+import",
    r"import\s+.*plugins\.intel",
]

# Imports permitidos (além de stdlib e próprio plugin)
ALLOWED_IMPORTS = [
    r"from\s+.*core\.engine\.backend",
    r"import\s+.*core\.engine\.backend",
    r"from\s+.*plugins\.base\.interface",
    r"import\s+.*plugins\.base\.interface",
    r"from\s+.*plugins\.base\.gpu_interface",
    r"import\s+.*plugins\.base\.gpu_interface",
]


def find_python_files(directory: str) -> List[str]:
    """Encontra todos arquivos Python em um diretório."""
    py_files = []
    for root, dirs, files in os.walk(directory):
        # Ignorar diretórios de teste e __pycache__
        if "__pycache__" in root or "test" in root:
            continue
        
        for file in files:
            if file.endswith(".py"):
                py_files.append(os.path.join(root, file))
    
    return py_files


def check_file(file_path: str) -> Tuple[bool, List[str]]:
    """
    Verifica se arquivo tem imports proibidos.
    
    Returns:
        Tuple[bool, List[str]]: (passou, lista de violações)
    """
    violations = []
    
    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read()
    
    # Verificar imports proibidos
    for pattern in FORBIDDEN_IMPORTS:
        matches = re.finditer(pattern, content, re.MULTILINE)
        for match in matches:
            line_num = content[:match.start()].count("\n") + 1
            violations.append(f"  Linha {line_num}: {match.group()}")
    
    return (len(violations) == 0, violations)


def validate_cuda_plugin(cuda_dir: str) -> bool:
    """
    Valida autocontenção do plugin CUDA.
    
    Args:
        cuda_dir: Diretório do plugin CUDA
    
    Returns:
        bool: True se todos arquivos passaram
    """
    print("=" * 60)
    print("Validador de Autocontenção do Plugin CUDA")
    print("=" * 60)
    print()
    
    # Encontrar todos arquivos Python
    py_files = find_python_files(cuda_dir)
    
    print(f"Arquivos Python encontrados: {len(py_files)}")
    print()
    
    # Verificar cada arquivo
    all_passed = True
    for file_path in py_files:
        passed, violations = check_file(file_path)
        
        if not passed:
            all_passed = False
            print(f"❌ {file_path}")
            for v in violations:
                print(v)
            print()
    
    # Resumo
    print("=" * 60)
    if all_passed:
        print("✅ SUCESSO: Zero imports proibidos encontrados!")
        print("Plugin CUDA está autocontido.")
    else:
        print("❌ FALHA: Imports proibidos encontrados!")
        print("Corrija os violations acima.")
    print("=" * 60)
    
    return all_passed


if __name__ == "__main__":
    # Diretório do plugin CUDA
    cuda_dir = os.path.dirname(os.path.abspath(__file__))
    
    success = validate_cuda_plugin(cuda_dir)
    sys.exit(0 if success else 1)
