#!/usr/bin/env python3
"""
Script de Eliminação Final do Diretório common/

Execução:
    python scripts/eliminar_common_final.py

Ou:
    python C:\Users\Admin\Documents\GitHub\Mod\eliminar_common_final.py
"""

import shutil
from pathlib import Path
import subprocess
import os

base = Path(r"C:\Users\Admin\Documents\GitHub\Mod")
src_dir = base / "src" / "inference_pio"
common_dir = src_dir / "common"

os.chdir(base)

print("=" * 70)
print("ELIMINACAO FINAL DO DIRETORIO common/")
print("=" * 70)

# 1. Copiar prompt_utils.py completo
print("\n[1] Copiando prompt_utils.py...")
src_prompt = common_dir / "processing" / "prompt_utils.py"
dst_prompt = src_dir / "models" / "qwen3_0_6b" / "utils" / "prompt_utils.py"

if src_prompt.exists():
    dst_prompt.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_prompt, dst_prompt)
    with open(dst_prompt, "r", encoding="utf-8") as f:
        lines = f.readlines()
    print(f"    OK: {len(lines)} linhas copiadas")
else:
    print(f"    ERRO: {src_prompt} nao existe")

# 2. Eliminar common/
print("\n[2] Eliminando common/...")
if common_dir.exists():
    try:
        shutil.rmtree(common_dir)
        print(f"    OK: common/ eliminado")
    except Exception as e:
        print(f"    ERRO: {e}")
        print("    Tente executar como administrador ou fechar arquivos em uso")
else:
    print("    common/ ja eliminado")

# 3. Restaurar e atualizar benchmark_inference.py
print("\n[3] Restaurando benchmark_inference.py...")
result = subprocess.run(
    ["git", "show", "HEAD:src/inference_pio/models/qwen3_0_6b/benchmarks/benchmark_inference.py"],
    capture_output=True,
    text=True,
    encoding="utf-8"
)

if result.returncode == 0:
    content = result.stdout
    old = "from src.inference_pio.common.processing.prompt_utils import"
    new = "from ..utils.prompt_utils import"
    content = content.replace(old, new)
    
    benchmark_file = src_dir / "models" / "qwen3_0_6b" / "benchmarks" / "benchmark_inference.py"
    with open(benchmark_file, "w", encoding="utf-8") as f:
        f.write(content)
    
    with open(benchmark_file, "r", encoding="utf-8") as f:
        lines = f.readlines()
    print(f"    OK: {len(lines)} linhas")
else:
    print(f"    ERRO: {result.stderr}")

# 4. Verificar common/
print("\n[4] Verificando common/...")
print(f"    common/ existe: {common_dir.exists()}")

# 5. Verificar imports
print("\n[5] Verificando imports de common/...")
violations = []
for py in src_dir.rglob("*.py"):
    if "__pycache__" in str(py):
        continue
    rel = str(py.relative_to(src_dir))
    if rel.startswith("common"):
        continue
    try:
        with open(py, "r", encoding="utf-8") as f:
            c = f.read()
        if "from inference_pio.common" in c or "from ...common" in c:
            for i, line in enumerate(c.split("\n"), 1):
                if ("from inference_pio.common" in line or "from ...common" in line) and "plugins.common" not in line:
                    violations.append((rel, i, line.strip()))
    except:
        pass

if violations:
    print(f"    AVISO: {len(violations)} imports encontrados")
    for f, l, c in violations[:10]:
        print(f"      {f}:{l}: {c}")
else:
    print("    OK: Zero imports de common/")

print("\n" + "=" * 70)
if not common_dir.exists() and not violations:
    print("SUCESSO: common/ eliminado com sucesso!")
else:
    print("ATENCAO: Verifique os avisos acima")
print("=" * 70)
