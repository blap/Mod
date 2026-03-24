#!/usr/bin/env python3
"""
Script de Atualização de Testes - Converte imports de plugins.common para estrutura autocontida.

Este script:
1. Substitui imports de plugins.common por imports de plugins autocontidos (cpu/cuda)
2. Remove imports de pytest (converte para unittest)
3. Remove imports de numpy/torch
4. Atualiza referências de FlashAttention v4 para v1/v2/v3

Usage:
    python atualizar_tests.py
"""

import re
from pathlib import Path
from typing import Dict, List, Tuple


# Mapeamento de imports: plugins.common -> plugins autocontidos
IMPORT_MAPPINGS = {
    # Memory wrappers -> core.engine.memory_guard
    'inference_pio.plugins.common.memory_manager_wrapper': 'inference_pio.core.engine.memory_guard',
    'inference_pio.plugins.common.memory_guardian_wrapper': 'inference_pio.core.engine.memory_guard',
    
    # Hardware config -> core.engine.resource_manager (já importa de plugins.common.hardware_config_wrapper)
    # Manter em plugins.common por enquanto - é um utilitário compartilhado
    
    # CPP loaders -> plugins.cpu.cpp_loader_wrappers (mover para cpu)
    'inference_pio.plugins.common.cpp_loader_wrappers': 'inference_pio.plugins.cpu.cpp_loader_wrappers',
    
    # Vision patch merge -> models.qwen3_vl_2b.vision_encoder (mover para dentro do modelo)
    'inference_pio.plugins.common.vision_patch_merge_wrapper': 'inference_pio.models.qwen3_vl_2b.vision_encoder',
    
    # Hardware config -> manter em plugins.common (utilitário compartilhado)
    # 'inference_pio.plugins.common.hardware_config_wrapper': 'inference_pio.plugins.cpu.hardware_config_wrapper',
}

# Imports para remover (pytest, numpy, torch)
FORBIDDEN_IMPORTS = [
    r'^import pytest\s*$',
    r'^from pytest import .+$',
    r'^import numpy\s*$',
    r'^from numpy import .+$',
    r'^import torch\s*$',
    r'^from torch import .+$',
]

# Substituições de FlashAttention
FLASH_ATTENTION_MAPPINGS = {
    'FlashAttentionV4Wrapper': 'FlashAttentionV2Wrapper',
    'flash_attention_v4': 'flash_attention_v2',
    'v4_wrapper': 'v2_wrapper',
}


def update_file(file_path: Path, dry_run: bool = False) -> Tuple[int, List[str]]:
    """
    Atualizar um arquivo de teste.
    
    Args:
        file_path: Path do arquivo
        dry_run: Se True, apenas simula sem escrever
        
    Returns:
        Tupla (número de mudanças, lista de descrições)
    """
    try:
        content = file_path.read_text(encoding='utf-8')
        original_content = content
        changes = []
        
        # 1. Substituir imports de plugins.common
        for old_module, new_module in IMPORT_MAPPINGS.items():
            old_pattern = f'from {old_module} import'
            new_pattern = f'from {new_module} import'
            
            if old_pattern in content:
                content = content.replace(old_pattern, new_pattern)
                changes.append(f'Import {old_module} -> {new_module}')
            
            # Também substituir imports simples
            old_import = f'import {old_module}'
            new_import = f'import {new_module}'
            if old_import in content:
                content = content.replace(old_import, new_import)
                changes.append(f'Import {old_import} -> {new_import}')
        
        # 2. Remover imports proibidos (pytest, numpy, torch)
        for pattern in FORBIDDEN_IMPORTS:
            matches = re.findall(pattern, content, re.MULTILINE)
            if matches:
                content = re.sub(pattern, '', content, flags=re.MULTILINE)
                changes.append(f'Removido: {matches[0][:50]}')
        
        # 3. Substituir referências FlashAttention v4
        for old, new in FLASH_ATTENTION_MAPPINGS.items():
            if old in content:
                content = content.replace(old, new)
                changes.append(f'FlashAttention {old} -> {new}')
        
        # 4. Converter pytest.raises para unittest assertRaises
        # Padrão: with pytest.raises(Exception, match="pattern"):
        pytest_raises = re.findall(r'with pytest\.raises\(([^)]+)\):', content)
        if pytest_raises:
            changes.append(f'pytest.raises detectado ({len(pytest_raises)} ocorrências) - converter manualmente')
        
        # 5. Converter @pytest.fixture para métodos setUp
        if '@pytest.fixture' in content:
            changes.append('@pytest.fixture detectado - converter manualmente para setUp')
        
        # Escrever arquivo se não for dry_run e houver mudanças
        if not dry_run and changes:
            file_path.write_text(content, encoding='utf-8')
        
        return len(changes), changes
    
    except Exception as e:
        return 0, [f'Erro: {e}']


def main():
    """Executar atualização em todos os arquivos de teste."""
    print("=" * 70)
    print("ATUALIZADOR DE TESTES - plugins.common -> plugins autocontidos")
    print("=" * 70)
    
    # Diretório raiz dos testes
    test_dirs = [
        Path(__file__).parent / 'src' / 'inference_pio' / 'models' / 'qwen3_vl_2b' / 'tests',
        Path(__file__).parent / 'tests',
    ]
    
    total_changes = 0
    files_updated = 0
    
    for test_dir in test_dirs:
        if not test_dir.exists():
            print(f"\n⚠️  Diretório não encontrado: {test_dir}")
            continue
        
        print(f"\n📁 Processando: {test_dir}")
        print("-" * 70)
        
        # Encontrar todos os arquivos de teste
        test_files = list(test_dir.rglob('test_*.py'))
        
        for test_file in test_files:
            # Ignorar diretórios build, __pycache__
            if any(part in str(test_file) for part in ['build/', '__pycache__', '.pytest_cache']):
                continue
            
            changes_count, changes = update_file(test_file, dry_run=True)
            
            if changes_count > 0:
                files_updated += 1
                total_changes += changes_count
                print(f"\n📝 {test_file.relative_to(test_dir)}")
                for change in changes[:5]:  # Mostrar apenas primeiras 5 mudanças
                    print(f"   - {change}")
                if len(changes) > 5:
                    print(f"   ... e mais {len(changes) - 5} mudanças")
    
    print("\n" + "=" * 70)
    print(f"📊 Resumo:")
    print(f"   Arquivos atualizados: {files_updated}")
    print(f"   Total de mudanças: {total_changes}")
    print("=" * 70)
    
    if files_updated > 0:
        print("\n⚠️  DRY RUN - Nenhuma alteração foi gravada.")
        print("   Execute novamente sem --dry-run para aplicar mudanças.")
    
    return 0


if __name__ == '__main__':
    exit(main())
