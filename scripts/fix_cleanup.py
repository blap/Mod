#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script para limpar código residual do lazy_model_loader.cpp
"""

import re

with open(r'C:\Users\Admin\Documents\GitHub\Mod\src\inference_pio\plugins\common\lazy_model_loader.cpp', 'r', encoding='utf-8') as f:
    content = f.read()

# Padrão para encontrar o código residual após o fechamento da nova função
# Procurar por "}  \n\n    // LM head (tied with embedding)" até "/* ============ PUBLIC API"
pattern = r'\}\n\s*\n\s*// LM head \(tied with embedding\).*?/\* =+\s*\n\s*\* PUBLIC API'

# Substituir apenas pelo fechamento correto
replacement = '''}

/* ============================================================================
 * PUBLIC API'''

content = re.sub(pattern, replacement, content, flags=re.DOTALL)

with open(r'C:\Users\Admin\Documents\GitHub\Mod\src\inference_pio\plugins\common\lazy_model_loader.cpp', 'w', encoding='utf-8') as f:
    f.write(content)

print("Limpeza concluida")

# Verificar se ainda há código residual
if '// LM head (tied with embedding)' in content:
    print("AVISO: Ainda ha codigo residual")
else:
    print("OK: Codigo residual removido")
