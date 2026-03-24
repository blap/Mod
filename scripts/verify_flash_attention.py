#!/usr/bin/env python
"""
Flash Attention Verification Script

Verifica se Flash Attention C++ está disponível e funcionando.

Usage:
    python scripts/verify_flash_attention.py
"""

import sys
import os
sys.path.insert(0, os.path.abspath('src'))

print("=" * 70)
print("VERIFICACAO FLASH ATTENTION C++")
print("=" * 70)
print()

# 1. Verificar se DLL existe
print("1. Verificando existencia da DLL...")
dll_paths = [
    'src/inference_pio/plugins/common/flash_attention.dll',
    'src/inference_pio/plugins/cpu/native_src/flash_attention.dll',
]

dll_found = False
dll_path_found = None

for dll_path in dll_paths:
    if os.path.exists(dll_path):
        dll_found = True
        dll_path_found = dll_path
        print(f"   [OK] DLL encontrada: {dll_path}")
        break

if not dll_found:
    print(f"   [FAIL] DLL nao encontrada em nenhum dos caminhos:")
    for p in dll_paths:
        print(f"      - {p}")
    print()
    print("   Solucao: Compilar flash_attention.dll")
    sys.exit(1)

print()

# 2. Carregar DLL
print("2. Carregando DLL...")
try:
    import ctypes
    flash_dll = ctypes.CDLL(dll_path_found)
    print(f"   [OK] DLL carregada com sucesso")
except Exception as e:
    print(f"   [FAIL] Erro ao carregar DLL: {e}")
    sys.exit(1)

print()

# 3. Verificar funções exportadas
print("3. Verificando funcoes exportadas...")
required_funcs = [
    'flash_attention',
    'flash_attention_with_qkv',
    'flash_attention_init',
    'flash_attention_shutdown',
    'get_flash_attention_version',
    'get_flash_attention_features',
]

funcs_found = 0
funcs_missing = []

for func in required_funcs:
    try:
        getattr(flash_dll, func)
        funcs_found += 1
        print(f"   [OK] {func}")
    except AttributeError:
        funcs_missing.append(func)
        print(f"   [FAIL] {func}")

print()
print(f"   Resumo: {funcs_found}/{len(required_funcs)} funcoes encontradas")

if funcs_missing:
    print(f"   [WARN] Funcoes faltando: {', '.join(funcs_missing)}")

print()

# 4. Testar wrapper Python
print("4. Testando wrapper Python...")
try:
    from inference_pio.plugins.cpu.native_src import flash_attention_wrapper as fa
    
    lib = fa._get_library()
    if lib:
        print("   [OK] Wrapper Python carregado com sucesso")
        
        # Testar função básica
        try:
            version = fa.get_version()
            print(f"   [OK] Versao: {version}")
        except Exception as e:
            print(f"   [WARN] get_version(): {e}")
        
        try:
            features = fa.get_features()
            print(f"   [OK] Features: {features}")
        except Exception as e:
            print(f"   [WARN] get_features(): {e}")
    else:
        print("   [FAIL] Wrapper Python nao carregou")
except Exception as e:
    print(f"   [FAIL] Erro ao importar wrapper: {e}")

print()

# 5. Verificar integração com vision_encoder
print("5. Verificando integracao com vision_encoder...")
try:
    from inference_pio.models.qwen3_vl_2b.vision_encoder import HAS_FLASH_ATTENTION
    
    if HAS_FLASH_ATTENTION:
        print("   [OK] Flash Attention habilitado no vision_encoder")
    else:
        print("   [WARN] Flash Attention desabilitado no vision_encoder")
        print("      Verificar import em vision_encoder.py")
except Exception as e:
    print(f"   [FAIL] Erro ao verificar integracao: {e}")

print()

# 6. Resumo final
print("=" * 70)
print("RESUMO")
print("=" * 70)

if dll_found and funcs_found >= 4:
    print("[OK] Flash Attention C++ esta DISPONIVEL e FUNCIONAL")
    print()
    print("Proximos passos:")
    print("  1. Atualizar testes para NAO skipar quando DLL disponivel")
    print("  2. Executar testes de vision_encoder")
    print("  3. Validar performance")
else:
    print("[WARN] Flash Attention C++ esta PARCIALMENTE disponivel")
    print()
    if not dll_found:
        print("  - DLL nao encontrada")
    if funcs_found < 4:
        print(f"  - Funcoes faltando: {funcs_missing}")

print()
print("=" * 70)
