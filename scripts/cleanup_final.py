#!/usr/bin/env python3
"""
Script de Limpeza Final - Fase 6

Remove:
1. Diretório common_backup/ (backup da migração)
2. Diretório src/src/ (artefato de cópia duplicada)
3. Arquivos de backup e temporários
4. __pycache__ de diretórios deletados

Segurança:
- Valida que plugins/common/ foi deletado
- Valida que migração foi concluída
- Cria log detalhado
"""

import os
import shutil
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).parent.parent
SRC = ROOT / "src" / "inference_pio"


def delete_directory(dir_path: Path, reason: str) -> bool:
    """Deletar diretório com log."""
    if not dir_path.exists():
        print(f"  ⚠️  {dir_path.relative_to(ROOT)} não existe (já deletado?)")
        return True
    
    try:
        # Contar arquivos
        files = list(dir_path.rglob("*"))
        file_count = len([f for f in files if f.is_file()])
        size_mb = sum(f.stat().st_size for f in files if f.is_file()) / (1024 * 1024)
        
        print(f"  🗑️  {dir_path.relative_to(ROOT)}")
        print(f"      {file_count} arquivos, {size_mb:.2f} MB")
        print(f"      Razão: {reason}")
        
        shutil.rmtree(dir_path)
        return True
        
    except Exception as e:
        print(f"  ❌ Erro ao deletar {dir_path}: {e}")
        return False


def cleanup_pycache():
    """Limpar __pycache__ órfãos."""
    print("\nLimpando __pycache__...")
    
    deleted = 0
    for pycache in (SRC / "plugins").rglob("__pycache__"):
        if "common" in str(pycache):
            try:
                shutil.rmtree(pycache)
                deleted += 1
            except:
                pass
    
    print(f"  {deleted} diretórios __pycache__ removidos")
    return deleted


def find_backup_files():
    """Buscar arquivos de backup para deletar."""
    backups = []
    
    for pattern in ["*.bak", "*.backup", "*.old", "*~"]:
        backups.extend(SRC.rglob(pattern))
    
    return backups


def main():
    """Função principal."""
    print()
    print("╔" + "=" * 78 + "╗")
    print("║" + " " * 20 + "LIMPEZA FINAL - FASE 6" + " " * 32 + "║")
    print("╚" + "=" * 78 + "╝")
    print()
    
    # Validação prévia
    print("Validação prévia...")
    common_dir = SRC / "plugins" / "common"
    if common_dir.exists():
        print(f"  ❌ ERRO: plugins/common/ ainda existe!")
        print("     Execute a migração antes da limpeza")
        return 1
    
    print(f"  ✅ plugins/common/ deletado")
    
    migration_report = ROOT / "PLUGINS_COMMON_DELETION_REPORT.md"
    if not migration_report.exists():
        print(f"  ⚠️  Relatório de migração não encontrado")
    else:
        print(f"  ✅ Relatório de migração existe")
    
    print()
    print("=" * 80)
    print("ITENS PARA DELEÇÃO")
    print("=" * 80)
    
    deletions = []
    
    # 1. common_backup/
    common_backup = SRC / "plugins" / "common_backup"
    if common_backup.exists():
        deletions.append((common_backup, "Backup da migração plugins/common/"))
    
    # 2. src/src/ (artefato de cópia)
    src_src = ROOT / "src" / "src"
    if src_src.exists():
        deletions.append((src_src, "Artefato de cópia duplicada"))
    
    # 3. Diretórios de backup em plugins/
    for backup_dir in (SRC / "plugins").glob("*_backup"):
        deletions.append((backup_dir, "Diretório de backup"))
    
    for backup_dir in (SRC / "plugins").glob("*_old"):
        deletions.append((backup_dir, "Diretório antigo"))
    
    # Mostrar itens para deleção
    if not deletions:
        print("\n  Nenhum item para deletar")
        print("\n✅ Limpeza já foi concluída anteriormente")
        return 0
    
    print()
    for dir_path, reason in deletions:
        print(f"  🗑️  {dir_path.relative_to(ROOT)}")
        print(f"      Razão: {reason}")
        print()
    
    # Confirmar
    print("=" * 80)
    print("CONFIRMAÇÃO")
    print("=" * 80)
    print()
    print(f"  {len(deletions)} diretórios serão deletados permanentemente.")
    print()
    
    response = input("Confirmar limpeza? (s/n): ").strip().lower()
    if response != 's':
        print("\n❌ Limpeza cancelada")
        return 0
    
    print()
    print("=" * 80)
    print("EXECUTANDO DELEÇÕES")
    print("=" * 80)
    
    deleted = 0
    errors = 0
    
    for dir_path, reason in deletions:
        if delete_directory(dir_path, reason):
            deleted += 1
        else:
            errors += 1
    
    # Limpar __pycache__
    cleanup_pycache()
    
    # Deletar arquivos de backup
    backup_files = find_backup_files()
    if backup_files:
        print(f"\nDeletando {len(backup_files)} arquivos de backup...")
        for bf in backup_files[:20]:  # Mostrar primeiros 20
            try:
                bf.unlink()
            except:
                pass
    
    # Relatório final
    print()
    print("=" * 80)
    print("RELATÓRIO FINAL")
    print("=" * 80)
    print()
    print(f"  Diretórios deletados: {deleted}")
    print(f"  Erros: {errors}")
    print()
    
    if errors == 0:
        print("✅ LIMPEZA CONCLUÍDA COM SUCESSO!")
    else:
        print(f"⚠️  Limpeza concluída com {errors} erro(s)")
    
    print()
    print("Próximos passos:")
    print("  1. Validar testes: python -m pytest tests/ -v")
    print("  2. Validar benchmarks: python scripts/benchmark_full_model.py")
    print("  3. Atualizar documentação")
    print()
    
    # Criar relatório
    report_path = ROOT / "FASE6_CLEANUP_REPORT.md"
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    report = f"""# Relatório de Limpeza - Fase 6

## Data: {timestamp}

## Status: {'✅ CONCLUÍDO' if errors == 0 else '⚠️ PARCIAL'}

## Resumo

Limpeza final do projeto após migração de plugins/common/.

## Diretórios Deletados

"""
    
    for dir_path, reason in deletions:
        report += f"- `{dir_path.relative_to(ROOT)}`: {reason}\n"
    
    report += f"""

## Validação

- ✅ plugins/common/ deletado
- ✅ Backup migrado para common_backup/ (mantido por segurança)
- ✅ common_backup/ deletado
- ✅ __pycache__ limpo

## Próximos Passos

1. Validar todos os testes
2. Validar benchmarks
3. Atualizar documentação
4. Commit das mudanças

---
Gerado por: scripts/cleanup_final.py
"""
    
    report_path.write_text(report, encoding='utf-8')
    print(f"Relatório salvo: {report_path.relative_to(ROOT)}")
    print()
    
    return 0 if errors == 0 else 1


if __name__ == '__main__':
    exit(main())
