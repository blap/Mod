#!/usr/bin/env python3
"""
Script de Migração Final - plugins/common/

Este script migra todos os módulos de plugins/common/ para seus novos destinos
e atualiza todos os imports no código fonte.

Estratégia de Migração:
1. Wrappers de operações C++ → models/qwen3_vl_2b/
2. Wrappers de infraestrutura → core/engine/
3. Wrappers de tokenizer → models/qwen3_vl_2b/
4. Atualizar todos os imports
5. Validar zero imports restantes
6. Deletar plugins/common/
"""

import os
import re
import shutil
from pathlib import Path

# Raiz do projeto
ROOT = Path(__file__).parent.parent
SRC = ROOT / "src" / "inference_pio"

# Mapeamento de migração de arquivos
# Origem (em plugins/common/) → Destino
FILE_MIGRATIONS = {
    # === Wrappers de Operações C++ para Qwen3-VL-2B ===
    "gqa.py": "models/qwen3_vl_2b/ops/gqa.py",
    "deepstack.py": "models/qwen3_vl_2b/ops/deepstack.py",
    "mrope.py": "models/qwen3_vl_2b/ops/mrope.py",
    "small_matmul.py": "models/qwen3_vl_2b/ops/small_matmul.py",
    "sampling_ops.py": "models/qwen3_vl_2b/ops/sampling_ops.py",
    "rms_norm.py": "models/qwen3_vl_2b/ops/rms_norm.py",
    "swiglu_tensor_direct_wrapper.py": "models/qwen3_vl_2b/ops/swiglu.py",
    "position_embed.py": "models/qwen3_vl_2b/ops/position_embed.py",
    "tensor_permute.py": "models/qwen3_vl_2b/ops/tensor_permute.py",
    "tensor_slice.py": "models/qwen3_vl_2b/ops/tensor_slice.py",
    "attention_tensor_direct_wrapper.py": "models/qwen3_vl_2b/ops/attention_tensor.py",
    "activations.py": "models/qwen3_vl_2b/ops/activations.py",
    "bf16_converter.py": "models/qwen3_vl_2b/ops/bf16_converter.py",
    "bilinear_interp.py": "models/qwen3_vl_2b/ops/bilinear_interp.py",
    "byte_conversion.py": "models/qwen3_vl_2b/ops/byte_conversion.py",
    "config_loader.py": "models/qwen3_vl_2b/ops/config_loader.py",
    "lm_head_matmul.py": "models/qwen3_vl_2b/ops/lm_head_matmul.py",
    "merger_mlp_wrapper.py": "models/qwen3_vl_2b/ops/merger_mlp.py",
    "softmax_cpp.py": "models/qwen3_vl_2b/ops/softmax.py",
    "temperature_scaling.py": "models/qwen3_vl_2b/ops/temperature_scaling.py",
    "weight_layout_opt_wrapper.py": "models/qwen3_vl_2b/ops/weight_layout_opt.py",
    "vision_patch_merge_wrapper.py": "models/qwen3_vl_2b/vision/patch_merge.py",
    "adaptive_vision_tokens_wrapper.py": "models/qwen3_vl_2b/vision/adaptive_tokens.py",
    
    # === Wrappers de Infraestrutura para Core ===
    "hardware_config_wrapper.py": "core/engine/hardware_config.py",
    "memory_manager_wrapper.py": "core/engine/memory_manager.py",
    "memory_guardian_wrapper.py": "core/engine/memory_guardian.py",
    "memory_guard.py": "core/engine/memory_guard_cpp.py",
    "batch_scheduler_wrapper.py": "core/engine/batch_scheduler.py",
    "pipeline_parallel_wrapper.py": "core/engine/pipeline_parallel.py",
    "pipeline_heterogeneous_wrapper.py": "core/engine/pipeline_heterogeneous.py",
    "heterogeneous_autoconfig.py": "core/engine/heterogeneous_autoconfig.py",
    "kv_cache_prefix_wrapper.py": "core/engine/kv_cache_prefix.py",
    "early_exit_wrapper.py": "core/engine/early_exit.py",
    "cpp_array_ops_wrapper.py": "core/engine/cpp_array_ops.py",
    "cpp_linalg_wrapper.py": "core/engine/cpp_linalg.py",
    "cpp_fused_wrapper.py": "core/engine/cpp_fused.py",
    "cpp_optimizations_wrapper.py": "core/engine/cpp_optimizations.py",
    "cpp_loader_wrappers.py": "core/engine/cpp_loader_wrappers.py",
    "cpp_backend.py": "core/engine/cpp_backend.py",
    "dll_validator.py": "core/engine/dll_validator.py",
    "async_prefetcher.cpp": "core/engine/native/async_prefetcher.cpp",
    "cuda_async_prefetch.py": "core/engine/cuda_async_prefetch.py",
    
    # === Wrappers de Tokenizer para Qwen3-VL-2B ===
    "cpp_tokenizer_wrapper.py": "models/qwen3_vl_2b/tokenizer_cpp.py",
    "libtokenizer_wrapper.py": "models/qwen3_vl_2b/tokenizer_lib.py",
    "tokenizer_helpers.py": "models/qwen3_vl_2b/tokenizer_helpers.py",
    
    # === Wrappers de Cache para Qwen3-VL-2B ===
    "kv_cache_manager_wrapper.py": "models/qwen3_vl_2b/managers/kv_cache_manager.py",
    "token_cache_wrapper.py": "models/qwen3_vl_2b/managers/token_cache.py",
    "speculative_decode_wrapper.py": "models/qwen3_vl_2b/utils/speculative_decode.py",
    
    # === Utilitários ===
    "hardware_classifier.py": "core/engine/hardware_classifier.py",
    "cpp_tensor_c_wrapper.py": "core/engine/cpp_tensor_wrapper.py",
}

# Mapeamento de imports
# (padrão antigo, padrão novo, destino_módulo)
IMPORT_MAPPINGS = [
    # Operações C++ → models/qwen3_vl_2b.ops
    (r"from inference_pio\.plugins\.common import gqa", 
     "from inference_pio.models.qwen3_vl_2b.ops import gqa", "ops"),
    (r"from inference_pio\.plugins\.common import deepstack", 
     "from inference_pio.models.qwen3_vl_2b.ops import deepstack", "ops"),
    (r"from inference_pio\.plugins\.common import mrope", 
     "from inference_pio.models.qwen3_vl_2b.ops import mrope", "ops"),
    (r"from inference_pio\.plugins\.common import small_matmul", 
     "from inference_pio.models.qwen3_vl_2b.ops import small_matmul", "ops"),
    (r"from inference_pio\.plugins\.common import sampling_ops", 
     "from inference_pio.models.qwen3_vl_2b.ops import sampling_ops", "ops"),
    (r"from inference_pio\.plugins\.common import rms_norm", 
     "from inference_pio.models.qwen3_vl_2b.ops import rms_norm", "ops"),
    (r"from inference_pio\.plugins\.common import position_embed", 
     "from inference_pio.models.qwen3_vl_2b.ops import position_embed", "ops"),
    (r"from inference_pio\.plugins\.common import tensor_permute", 
     "from inference_pio.models.qwen3_vl_2b.ops import tensor_permute", "ops"),
    (r"from inference_pio\.plugins\.common import tensor_slice", 
     "from inference_pio.models.qwen3_vl_2b.ops import tensor_slice", "ops"),
    (r"from inference_pio\.plugins\.common import activations", 
     "from inference_pio.models.qwen3_vl_2b.ops import activations", "ops"),
    (r"from inference_pio\.plugins\.common import bf16_converter", 
     "from inference_pio.models.qwen3_vl_2b.ops import bf16_converter", "ops"),
    (r"from inference_pio\.plugins\.common import bilinear_interp", 
     "from inference_pio.models.qwen3_vl_2b.ops import bilinear_interp", "ops"),
    (r"from inference_pio\.plugins\.common import byte_conversion", 
     "from inference_pio.models.qwen3_vl_2b.ops import byte_conversion", "ops"),
    (r"from inference_pio\.plugins\.common import config_loader", 
     "from inference_pio.models.qwen3_vl_2b.ops import config_loader", "ops"),
    (r"from inference_pio\.plugins\.common import lm_head_matmul", 
     "from inference_pio.models.qwen3_vl_2b.ops import lm_head_matmul", "ops"),
    (r"from inference_pio\.plugins\.common import merger_mlp", 
     "from inference_pio.models.qwen3_vl_2b.ops import merger_mlp", "ops"),
    (r"from inference_pio\.plugins\.common import softmax_cpp", 
     "from inference_pio.models.qwen3_vl_2b.ops import softmax", "ops"),
    (r"from inference_pio\.plugins\.common import temperature_scaling", 
     "from inference_pio.models.qwen3_vl_2b.ops import temperature_scaling", "ops"),
    
    # Infraestrutura → core.engine
    (r"from inference_pio\.plugins\.common\.hardware_config_wrapper import", 
     "from inference_pio.core.engine.hardware_config import", "core"),
    (r"from inference_pio\.plugins\.common\.memory_manager_wrapper import", 
     "from inference_pio.core.engine.memory_manager import", "core"),
    (r"from inference_pio\.plugins\.common\.memory_guardian_wrapper import", 
     "from inference_pio.core.engine.memory_guardian import", "core"),
    (r"from inference_pio\.plugins\.common\.batch_scheduler_wrapper import", 
     "from inference_pio.core.engine.batch_scheduler import", "core"),
    (r"from inference_pio\.plugins\.common\.pipeline_parallel_wrapper import", 
     "from inference_pio.core.engine.pipeline_parallel import", "core"),
    (r"from inference_pio\.plugins\.common\.pipeline_heterogeneous_wrapper import", 
     "from inference_pio.core.engine.pipeline_heterogeneous import", "core"),
    (r"from inference_pio\.plugins\.common\.heterogeneous_autoconfig import", 
     "from inference_pio.core.engine.heterogeneous_autoconfig import", "core"),
    (r"from inference_pio\.plugins\.common\.kv_cache_prefix_wrapper import", 
     "from inference_pio.core.engine.kv_cache_prefix import", "core"),
    (r"from inference_pio\.plugins\.common\.early_exit_wrapper import", 
     "from inference_pio.core.engine.early_exit import", "core"),
    (r"from inference_pio\.plugins\.common\.cpp_array_ops_wrapper import", 
     "from inference_pio.core.engine.cpp_array_ops import", "core"),
    (r"from inference_pio\.plugins\.common\.cpp_linalg_wrapper import", 
     "from inference_pio.core.engine.cpp_linalg import", "core"),
    (r"from inference_pio\.plugins\.common\.cpp_fused_wrapper import", 
     "from inference_pio.core.engine.cpp_fused import", "core"),
    (r"from inference_pio\.plugins\.common\.cpp_optimizations_wrapper import", 
     "from inference_pio.core.engine.cpp_optimizations import", "core"),
    (r"from inference_pio\.plugins\.common\.cpp_loader_wrappers import", 
     "from inference_pio.core.engine.cpp_loader_wrappers import", "core"),
    (r"from inference_pio\.plugins\.common\.cpp_backend import", 
     "from inference_pio.core.engine.cpp_backend import", "core"),
    (r"from inference_pio\.plugins\.common\.dll_validator import", 
     "from inference_pio.core.engine.dll_validator import", "core"),
    (r"from inference_pio\.plugins\.common\.hardware_classifier import", 
     "from inference_pio.core.engine.hardware_classifier import", "core"),
    
    # Tokenizer → models/qwen3_vl_2b
    (r"from inference_pio\.plugins\.common\.cpp_tokenizer_wrapper import", 
     "from inference_pio.models.qwen3_vl_2b.tokenizer_cpp import", "tokenizer"),
    (r"from inference_pio\.plugins\.common\.libtokenizer_wrapper import", 
     "from inference_pio.models.qwen3_vl_2b.tokenizer_lib import", "tokenizer"),
    (r"from inference_pio\.plugins\.common import tokenizer_helpers", 
     "from inference_pio.models.qwen3_vl_2b import tokenizer_helpers", "tokenizer"),
    
    # Cache → models/qwen3_vl_2b.managers
    (r"from inference_pio\.plugins\.common\.kv_cache_manager_wrapper import", 
     "from inference_pio.models.qwen3_vl_2b.managers.kv_cache_manager import", "managers"),
    (r"from inference_pio\.plugins\.common\.token_cache_wrapper import", 
     "from inference_pio.models.qwen3_vl_2b.managers.token_cache import", "managers"),
    (r"from inference_pio\.plugins\.common\.speculative_decode_wrapper import", 
     "from inference_pio.models.qwen3_vl_2b.utils.speculative_decode import", "utils"),
    
    # Vision → models/qwen3_vl_2b.vision
    (r"from inference_pio\.plugins\.common\.vision_patch_merge_wrapper import", 
     "from inference_pio.models.qwen3_vl_2b.vision.patch_merge import", "vision"),
    (r"from inference_pio\.plugins\.common\.adaptive_vision_tokens_wrapper import", 
     "from inference_pio.models.qwen3_vl_2b.vision.adaptive_tokens import", "vision"),
    
    # Auto-referências dentro de plugins/common (para serem atualizadas para o novo local)
    (r"from inference_pio\.plugins\.common import gqa", 
     "from . import gqa", "self"),  # Será tratado especialmente
]


def copy_files():
    """Copiar arquivos de plugins/common/ para novos destinos."""
    common_dir = SRC / "plugins" / "common"
    
    print("=" * 70)
    print("FASE 1: Copiando arquivos para novos destinos")
    print("=" * 70)
    
    copied = 0
    errors = 0
    
    for src_file, dest_rel in FILE_MIGRATIONS.items():
        src_path = common_dir / src_file
        dest_path = SRC.parent / dest_rel
        
        if not src_path.exists():
            print(f"⚠️  {src_file} não encontrado (pulando)")
            continue
        
        # Criar diretório de destino se necessário
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        
        try:
            shutil.copy2(src_path, dest_path)
            print(f"✓ {src_file} → {dest_rel}")
            copied += 1
        except Exception as e:
            print(f"✗ Erro ao copiar {src_file}: {e}")
            errors += 1
    
    print()
    print(f"Resumo: {copied} arquivos copiados, {errors} erros")
    return copied, errors


def migrate_imports_in_file(file_path: Path, dry_run: bool = False) -> int:
    """
    Migrar imports em um arquivo.
    
    Returns:
        Número de imports migrados
    """
    try:
        content = file_path.read_text(encoding='utf-8')
        original = content
        count = 0
        
        for old_pattern, new_import, category in IMPORT_MAPPINGS:
            if re.search(old_pattern, content):
                content = re.sub(old_pattern, new_import, content)
                count += 1
        
        if count > 0 and not dry_run:
            file_path.write_text(content, encoding='utf-8')
        
        return count
        
    except Exception as e:
        print(f"  Erro ao processar {file_path}: {e}")
        return 0


def migrate_all_imports():
    """Migrar todos os imports no código fonte."""
    print()
    print("=" * 70)
    print("FASE 2: Migrando imports no código fonte")
    print("=" * 70)
    
    # Diretórios para processar
    dirs_to_scan = [
        SRC / "models",
        SRC / "core",
        SRC / "plugins",
        ROOT / "tests",
        ROOT / "scripts",
    ]
    
    total_migrations = 0
    files_modified = 0
    
    for scan_dir in dirs_to_scan:
        if not scan_dir.exists():
            continue
            
        for py_file in scan_dir.rglob("*.py"):
            # Ignorar __pycache__ e diretórios build
            if "__pycache__" in str(py_file) or "build" in str(py_file):
                continue
            
            # Ignorar o próprio plugins/common durante migração
            if "plugins/common" in str(py_file):
                continue
            
            migrations = migrate_imports_in_file(py_file)
            if migrations > 0:
                files_modified += 1
                total_migrations += migrations
                print(f"✓ {py_file.relative_to(ROOT)}: {migrations} imports")
    
    print()
    print(f"Resumo: {files_modified} arquivos modificados, {total_migrations} imports migrados")
    return files_modified, total_migrations


def create_init_files():
    """Criar arquivos __init__.py nos novos diretórios."""
    print()
    print("=" * 70)
    print("FASE 3: Criando arquivos __init__.py")
    print("=" * 70)
    
    init_files = {
        "models/qwen3_vl_2b/ops/__init__.py": """\"\"\"Operações C++ otimizadas para Qwen3-VL-2B.\"\"\"
# Imports serão adicionados conforme migração
""",
        "models/qwen3_vl_2b/vision/__init__.py": """\"\"\"Componentes de visão para Qwen3-VL-2B.\"\"\"
# Imports serão adicionados conforme migração
""",
        "core/engine/__init__.py": """\"\"\"Engine core do sistema.\"\"\"
# Imports serão adicionados conforme migração
""",
    }
    
    for rel_path, content in init_files.items():
        init_path = SRC.parent / rel_path
        if not init_path.exists():
            init_path.parent.mkdir(parents=True, exist_ok=True)
            init_path.write_text(content, encoding='utf-8')
            print(f"✓ Criado {rel_path}")
        else:
            print(f"✓ {rel_path} já existe")
    
    return len(init_files)


def verify_migration():
    """Verificar se a migração foi bem-sucedida."""
    print()
    print("=" * 70)
    print("FASE 4: Verificando migração")
    print("=" * 70)
    
    # Executar script de verificação
    verify_script = ROOT / "scripts" / "verify_common_imports.py"
    if verify_script.exists():
        os.system(f'python "{verify_script}"')
    else:
        print("⚠️  Script de verificação não encontrado")


def delete_common_dir():
    """Deletar diretório plugins/common/ após migração."""
    print()
    print("=" * 70)
    print("FASE 5: Deletando plugins/common/")
    print("=" * 70)
    
    common_dir = SRC / "plugins" / "common"
    
    if not common_dir.exists():
        print("✓ plugins/common/ já foi deletado")
        return
    
    # Verificar se há imports restantes
    verify_script = ROOT / "scripts" / "verify_common_imports.py"
    if verify_script.exists():
        result = os.system(f'python "{verify_script}" > nul 2>&1')
        if result != 0:
            print("❌ ERRO: Ainda existem imports de plugins/common/")
            print("   Execute a migração de imports antes de deletar")
            return
    
    # Deletar diretório
    try:
        shutil.rmtree(common_dir)
        print(f"✓ {common_dir.relative_to(ROOT)} deletado com sucesso")
    except Exception as e:
        print(f"✗ Erro ao deletar {common_dir}: {e}")


def main():
    """Função principal."""
    print()
    print("╔" + "=" * 68 + "╗")
    print("║" + " " * 15 + "MIGRAÇÃO FINAL - plugins/common/" + " " * 21 + "║")
    print("╚" + "=" * 68 + "╝")
    print()
    
    # Confirmar com usuário
    print("⚠️  ATENÇÃO: Esta operação irá:")
    print("   1. Copiar arquivos de plugins/common/ para novos destinos")
    print("   2. Atualizar todos os imports no código fonte")
    print("   3. Deletar o diretório plugins/common/")
    print()
    print("   Certifique-se de ter feito backup ou commit antes de continuar.")
    print()
    
    response = input("Continuar com a migração? (s/n): ").strip().lower()
    if response != 's':
        print("❌ Migração cancelada")
        return 1
    
    print()
    
    # Executar migração
    copy_files()
    migrate_all_imports()
    create_init_files()
    verify_migration()
    delete_common_dir()
    
    print()
    print("=" * 70)
    print("MIGRAÇÃO CONCLUÍDA!")
    print("=" * 70)
    print()
    print("Próximos passos:")
    print("1. Validar que todos os testes passam")
    print("2. Atualizar documentação")
    print("3. Fazer commit das mudanças")
    print()
    
    return 0


if __name__ == '__main__':
    exit(main())
