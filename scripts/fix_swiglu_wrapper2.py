#!/usr/bin/env python
"""
Backup e correcao do swiglu_mlp_wrapper.py
"""

import shutil
import os

# Backup
src = 'src/inference_pio/plugins/common/swiglu_mlp_wrapper.py'
backup = src + '.bak'
shutil.copy(src, backup)
print(f"Backup criado: {backup}")

# Ler conteudo original
with open(src, 'r', encoding='utf-8') as f:
    lines = f.readlines()

# Encontrar e substituir linhas problematicas
new_lines = []
skip_until_def = False
for i, line in enumerate(lines):
    # Pular configuracoes de argtypes problematicas
    if 'lib.fused_swiglu_mlp_with_layernorm.argtypes' in line:
        # Substituir por verificacao segura
        new_lines.append('    fused_func = getattr(lib, "fused_swiglu_mlp_with_layernorm", None)\n')
        new_lines.append('    if fused_func is None:\n')
        new_lines.append('        fused_func = getattr(lib, "fuifd_swiglu_mlp_with_layernorm", None)  # Typo\n')
        new_lines.append('    if fused_func:\n')
        new_lines.append('        fused_func.argtypes = [\n')
        skip_until_def = True
    elif skip_until_def and 'lib.fused_swiglu_mlp_with_layernorm.restype' in line:
        new_lines.append('        ]\n')
        new_lines.append('        fused_func.restype = None\n')
        skip_until_def = False
    elif skip_until_def and line.strip().startswith(']') or line.strip().startswith('lib.'):
        skip_until_def = False
        new_lines.append(line)
    elif skip_until_def:
        continue  # Pular linha
    else:
        new_lines.append(line)

# Escrever arquivo corrigido
with open(src, 'w', encoding='utf-8') as f:
    f.writelines(new_lines)

print(f"Arquivo corrigido: {src}")
print("Linhas processadas:", len(lines))
