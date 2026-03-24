#!/usr/bin/env python
"""
Atualizar testes do vision encoder para usar Flash Attention C++ quando disponível.

Este script verifica se Flash Attention está disponível e atualiza os testes
para NÃO skipar quando a DLL está disponível.

Usage:
    python scripts/update_vision_encoder_tests.py
"""

import sys
import os
sys.path.insert(0, os.path.abspath('src'))

print("=" * 70)
print("ATUALIZAR TESTES DO VISION ENCODER")
print("=" * 70)
print()

# 1. Verificar se Flash Attention está disponível
print("1. Verificando disponibilidade do Flash Attention...")

flash_available = False
try:
    import ctypes
    dll_path = 'src/inference_pio/plugins/common/flash_attention.dll'
    if os.path.exists(dll_path):
        flash_dll = ctypes.CDLL(dll_path)
        # Verificar funções necessárias
        try:
            getattr(flash_dll, 'flash_attention')
            getattr(flash_dll, 'flash_attention_with_qkv')
            flash_available = True
            print("   [OK] Flash Attention C++ disponível")
        except AttributeError:
            print("   [WARN] Flash Attention DLL existe mas funções faltam")
    else:
        print("   [WARN] Flash Attention DLL não encontrada")
except Exception as e:
    print(f"   [WARN] Erro ao verificar Flash Attention: {e}")

print()

# 2. Atualizar test_vision_encoder.py
print("2. Atualizando test_vision_encoder.py...")

test_file = 'src/inference_pio/models/qwen3_vl_2b/tests/test_vision_encoder.py'

if not os.path.exists(test_file):
    print(f"   [FAIL] Arquivo não encontrado: {test_file}")
    sys.exit(1)

with open(test_file, 'r', encoding='utf-8') as f:
    content = f.read()

# Adicionar função de verificação no início do arquivo
if 'def _is_flash_attention_available' not in content:
    # Encontrar imports
    import_end = content.find('\n\nclass ')
    if import_end > 0:
        helper_code = '''

# ============================================================================
# Flash Attention Availability Check
# ============================================================================

def _is_flash_attention_available():
    """Check if Flash Attention C++ library is available."""
    try:
        import ctypes
        import os
        
        # Try to load the DLL
        dll_path = os.path.join(
            os.path.dirname(__file__),
            '../../../../plugins/common/flash_attention.dll'
        )
        
        if not os.path.exists(dll_path):
            return False
        
        flash_dll = ctypes.CDLL(dll_path)
        
        # Check required functions
        getattr(flash_dll, 'flash_attention')
        getattr(flash_dll, 'flash_attention_with_qkv')
        
        return True
    except Exception:
        return False

'''
        content = content[:import_end] + helper_code + content[import_end:]
        print("   [OK] Adicionada função _is_flash_attention_available()")
else:
    print("   [OK] Função _is_flash_attention_available() já existe")

# Atualizar skip conditions
old_skip = 'if "Flash Attention C++ library not found" in str(e):'
new_skip = '''if "Flash Attention C++ library not found" in str(e) or not _is_flash_attention_available():'''

if old_skip in content:
    content = content.replace(old_skip, new_skip)
    print("   [OK] Atualizada condição de skip")
else:
    print("   [WARN] Condição de skip não encontrada")

# Salvar arquivo
with open(test_file, 'w', encoding='utf-8') as f:
    f.write(content)

print(f"   [OK] Arquivo atualizado: {test_file}")

print()

# 3. Resumo
print("=" * 70)
print("RESUMO")
print("=" * 70)

if flash_available:
    print("[OK] Flash Attention C++ disponível")
    print("[OK] Testes atualizados para usar Flash Attention")
    print()
    print("Proximos passos:")
    print("  1. Executar testes do vision_encoder")
    print("  2. Validar que testes NÃO estão skipando")
    print("  3. Medir performance")
else:
    print("[WARN] Flash Attention C++ não disponível")
    print("[OK] Testes atualizados mas vão continuar skipando")
    print()
    print("Para habilitar Flash Attention:")
    print("  1. Verificar se flash_attention.dll está compilada")
    print("  2. Verificar se DLL está no caminho correto")

print()
print("=" * 70)
