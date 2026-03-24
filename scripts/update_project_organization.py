#!/usr/bin/env python3
"""Script de Updatesção de Imports e Referências - Nova Organização"""

import os
import re
from pathlib import Path

ROOT = Path(__file__).parent.parent

def update_python_imports():
    """Updatesr imports Python em todo o projeto"""
    print("\n" + "=" * 60)
    print("ATUALIZANDO IMPORTS PYTHON")
    print("=" * 60)
    
    # Padrões de substituição
    replacements = [
        # Imports de plugins
        (r'from inference_pio\.plugins\.common\.cuda_async_prefetch_fixed',
         'from inference_pio.plugins.common.cuda_async_prefetch'),
        (r'from inference_pio\.plugins\.common\.activations_unified',
         'from inference_pio.plugins.common.activations'),
        (r'from inference_pio\.plugins\.common\.cpp_tensor_ops_c_wrapper',
         'from inference_pio.plugins.common.cpp_tensor_c_wrapper'),
        (r'from inference_pio\.plugins\.common\.cpp_fused_ops_wrapper',
         'from inference_pio.plugins.common.cpp_fused_wrapper'),
        (r'from inference_pio\.core\.model_loader\.ultra_fast_loader',
         'from inference_pio.core.model_loader.fast_weight_loader'),
        (r'from inference_pio\.plugins\.opencl\.opencl_ultra',
         'from inference_pio.plugins.opencl.opencl_backend'),
        (r'from inference_pio\.plugins\.opencl\.opencl_advanced',
         'from inference_pio.plugins.opencl.opencl_kernels'),
        
        # Imports de testes movidos
        (r'from src\.inference_pio\.plugins',
         'from inference_pio.plugins'),
        (r'from src\.inference_pio\.models',
         'from inference_pio.models'),
        (r'from src\.inference_pio\.core',
         'from inference_pio.core'),
    ]
    
    # Buscar arquivos Python
    python_files = list(ROOT.rglob("*.py"))
    
    total_changes = 0
    for file_path in python_files:
        # Pular diretórios que não devem ser modificados
        if any(part in str(file_path) for part in ['__pycache__', '.git', 'build', 'venv', '.venv']):
            continue
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            original = content
            changes = 0
            
            for old_pattern, new_pattern in replacements:
                if re.search(old_pattern, content):
                    content = re.sub(old_pattern, new_pattern, content)
                    changes += 1
            
            if changes > 0:
                with open(file_path, 'w', encoding='utf-8') as f:
                    f.write(content)
                print(f"   -> {file_path.relative_to(ROOT)}: {changes} imports updatesdos")
                total_changes += changes
                
        except Exception as e:
            print(f"    [ERROR] {file_path}: {e}")
    
    print(f"\n   [OK] {total_changes} imports updatesdos em {len(python_files)} arquivos")

def update_cpp_includes():
    """Updatesr includes C++ em todo o projeto"""
    print("\n" + "=" * 60)
    print("ATUALIZANDO INCLUDES C++")
    print("=" * 60)
    
    # Padrões de substituição
    replacements = [
        (r'#include "cpu_errorr\.h"', '#include "errorrs.h"'),
        (r'#include "cuda_errorr\.h"', '#include "errorrs.h"'),
        (r'#include ".*native_src/', '#include "native_src/'),
        (r'#include ".*native_src/', '#include "native_src/'),
    ]
    
    # Buscar arquivos C++
    cpp_files = list(ROOT.rglob("*.cpp")) + list(ROOT.rglob("*.h")) + list(ROOT.rglob("*.cu"))
    
    total_changes = 0
    for file_path in cpp_files:
        # Pular diretórios que não devem ser modificados
        if any(part in str(file_path) for part in ['__pycache__', '.git', 'build', 'venv', '.venv', 'backup', '.bak']):
            continue
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            original = content
            changes = 0
            
            for old_pattern, new_pattern in replacements:
                if re.search(old_pattern, content):
                    content = re.sub(old_pattern, new_pattern, content)
                    changes += 1
            
            if changes > 0:
                with open(file_path, 'w', encoding='utf-8') as f:
                    f.write(content)
                print(f"   -> {file_path.relative_to(ROOT)}: {changes} includes updatesdos")
                total_changes += changes
                
        except Exception as e:
            print(f"    [ERROR] {file_path}: {e}")
    
    print(f"\n   [OK] {total_changes} includes updatesdos em {len(cpp_files)} arquivos")

def update_cmake():
    """Updatesr CMakeLists.txt"""
    print("\n" + "=" * 60)
    print("ATUALIZANDO CMakeLists.txt")
    print("=" * 60)
    
    cmake_file = ROOT / "CMakeLists.txt"
    
    if not cmake_file.exists():
        print(f"    [SKIP] {cmake_file.name} não existe")
        return
    
    with open(cmake_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    changes = 0
    
    # Updatesr referências a native_src e native_src
    if 'native_src' in content or 'native_src' in content:
        content = content.replace('/native_src/', '/native_src/')
        content = content.replace('/native_src/', '/native_src/')
        changes += 1
        print(f"   -> Referências a native_src/native_src updatesdas para native_src")
    
    # Addsr errorrs.h se required
    if 'cpu_errorr.h' in content or 'cuda_errorr.h' in content:
        print(f"    [WARN] Checksr referências a cpu_errorr.h/cuda_errorr.h")
    
    if changes > 0:
        with open(cmake_file, 'w', encoding='utf-8') as f:
            f.write(content)
        print(f"   [OK] CMakeLists.txt updatesdo")
    else:
        print(f"   [OK] CMakeLists.txt já está updatesdo")

def update_readme():
    """Updatesr README.md com nova estrutura"""
    print("\n" + "=" * 60)
    print("ATUALIZANDO README.md")
    print("=" * 60)
    
    readme_file = ROOT / "README.md"
    
    if not readme_file.exists():
        print(f"    [SKIP] {readme_file.name} não existe")
        return
    
    with open(readme_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Addsr seção sobre estrutura
    new_section = """
## Estrutura do Projeto

```
Mod/
├── src/inference_pio/   # Código fonte main
│   ├── common/          # Utilitários compartilhados
│   ├── core/            # Engine main
│   ├── models/          # Implementações de modelos
│   └── plugins/         # Plugins C++/CUDA
│       ├── common/      # Código nativo compartilhado
│       ├── cpu/         # Plugins CPU
│       ├── cuda/        # Plugins CUDA
│       └── opencl/      # Plugins OpenCL
├── tests/               # Todos os testes
│   ├── core/
│   ├── models/
│   └── plugins/
├── benchmarks/          # Benchmarks de performance
├── scripts/             # Scripts utilitários
├── build/               # Arquivos compilados
│   ├── bin/            # DLLs/SOs
│   ├── lib/            # LIBs/a
│   └── obj/            # OBJs/o
└── docs/               # Documentação
```

## Scripts de Automação

O projeto inclui scripts para automação de tarefas:

```bash
# Consolidar diretórios e binários
python scripts/consolidate_dirs.py

# Padronizar nomes
python scripts/standardize_names.py

# Correções manuais
python scripts/fix_manual_corrections.py
```
"""
    
    if "## Estrutura do Projeto" not in content:
        content += new_section
        with open(readme_file, 'w', encoding='utf-8') as f:
            f.write(content)
        print(f"   [OK] README.md updatesdo com nova estrutura")
    else:
        print(f"   [OK] README.md já possui seção de estrutura")

def create_gitignore():
    """Createsr/updatesr .gitignore"""
    print("\n" + "=" * 60)
    print("ATUALIZANDO .gitignore")
    print("=" * 60)
    
    gitignore_file = ROOT / ".gitignore"
    
    # Conteúdo base
    gitignore_content = """# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
build/
develop-eggs/
dist/
downloads/
eggs/
.eggs/
lib/
lib64/
parts/
sdist/
var/
wheels/
*.egg-info/
.installed.cfg
*.egg

# Virtual environments
venv/
.venv/
ENV/
env/

# IDEs
.idea/
.vscode/
*.swp
*.swo
*~

# Testes
.pytest_cache/
.coverage
htmlcov/
.tox/
.nox/

# Build artifacts
build/
*.o
*.obj
*.dll
*.lib
*.exp
*.so
*.dylib

# Logs
*.log

# OS
.DS_Store
Thumbs.db
"""
    
    if gitignore_file.exists():
        with open(gitignore_file, 'r', encoding='utf-8') as f:
            existing = f.read()
        
        # Addsr apenas se não existir
        if 'build/' not in existing:
            with open(gitignore_file, 'a', encoding='utf-8') as f:
                f.write("\n# Build artifacts\nbuild/\n*.o\n*.obj\n*.dll\n*.lib\n*.exp\n*.so\n*.dylib\n")
            print(f"   [OK] .gitignore updatesdo com build artifacts")
        else:
            print(f"   [OK] .gitignore já inclui build artifacts")
    else:
        with open(gitignore_file, 'w', encoding='utf-8') as f:
            f.write(gitignore_content)
        print(f"   [OK] .gitignore createsdo")

def main():
    print("=" * 60)
    print("ATUALIZAÇÃO DO PROJETO - NOVA ORGANIZAÇÃO")
    print("=" * 60)
    
    # 1. Updatesr imports Python
    update_python_imports()
    
    # 2. Updatesr includes C++
    update_cpp_includes()
    
    # 3. Updatesr CMakeLists.txt
    update_cmake()
    
    # 4. Updatesr README.md
    update_readme()
    
    # 5. Updatesr .gitignore
    create_gitignore()
    
    print("\n" + "=" * 60)
    print("[OK] ATUALIZAÇÃO CONCLUÍDA")
    print("=" * 60)
    print("\nPróximos passos:")
    print("  1. Checksr testes: pytest tests/ -v")
    print("  2. Checksr build: python scripts/consolidate_dirs.py")
    print("  3. Commitar mudanças: git add . && git commit -m 'refactor: padronizar organização do projeto'")
    print("=" * 60)

if __name__ == "__main__":
    main()
