"""Executar eliminação do diretório common/"""

import shutil
from pathlib import Path

# Caminho do diretório common
common_dir = Path(r"C:\Users\Admin\Documents\GitHub\Mod\src\inference_pio\common")

print(f"Diretório alvo: {common_dir}")
print(f"Existe: {common_dir.exists()}")

if common_dir.exists():
    # Contar arquivos
    files = list(common_dir.rglob("*"))
    print(f"Arquivos a eliminar: {len(files)}")
    
    # Eliminar
    print("\nEliminando...")
    shutil.rmtree(common_dir)
    
    # Verificar
    if not common_dir.exists():
        print("\n✅ SUCESSO: Diretório common/ eliminado!")
    else:
        print("\n❌ ERRO: Diretório ainda existe")
else:
    print("\n⚠️  Diretório já não existe")
