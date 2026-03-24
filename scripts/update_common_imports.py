#!/usr/bin/env python3
"""
Script de Atualização de Imports - plugins/common/ → novos destinos

Este script atualiza todos os imports no código fonte para usar
os novos locais dos módulos migrados.
"""

import os
import re
from pathlib import Path

# Raiz do projeto
ROOT = Path(__file__).parent.parent
SRC = ROOT / "src" / "inference_pio"

# Mapeamento de imports: (padrão_regex, substituição)
IMPORT_MAPPINGS = [
    # === INFRAESTRUTURA: plugins/common.* → core.engine.* ===
    (r"from inference_pio\.plugins\.common\.hardware_config_wrapper import",
     "from inference_pio.core.engine.hardware_config_wrapper import"),
    
    (r"from inference_pio\.plugins\.common\.memory_manager_wrapper import",
     "from inference_pio.core.engine.memory_manager_wrapper import"),
    
    (r"from inference_pio\.plugins\.common\.memory_guardian_wrapper import",
     "from inference_pio.core.engine.memory_guardian_wrapper import"),
    
    (r"from inference_pio\.plugins\.common\.memory_guard import",
     "from inference_pio.core.engine.memory_guard import"),
    
    (r"from inference_pio\.plugins\.common\.batch_scheduler_wrapper import",
     "from inference_pio.core.engine.batch_scheduler_wrapper import"),
    
    (r"from inference_pio\.plugins\.common\.pipeline_parallel_wrapper import",
     "from inference_pio.core.engine.pipeline_parallel_wrapper import"),
    
    (r"from inference_pio\.plugins\.common\.pipeline_heterogeneous_wrapper import",
     "from inference_pio.core.engine.pipeline_heterogeneous_wrapper import"),
    
    (r"from inference_pio\.plugins\.common\.heterogeneous_autoconfig import",
     "from inference_pio.core.engine.heterogeneous_autoconfig import"),
    
    (r"from inference_pio\.plugins\.common\.kv_cache_prefix_wrapper import",
     "from inference_pio.core.engine.kv_cache_prefix_wrapper import"),
    
    (r"from inference_pio\.plugins\.common\.early_exit_wrapper import",
     "from inference_pio.core.engine.early_exit_wrapper import"),
    
    (r"from inference_pio\.plugins\.common\.cpp_array_ops_wrapper import",
     "from inference_pio.core.engine.cpp_array_ops_wrapper import"),
    
    (r"from inference_pio\.plugins\.common\.cpp_linalg_wrapper import",
     "from inference_pio.core.engine.cpp_linalg_wrapper import"),
    
    (r"from inference_pio\.plugins\.common\.cpp_fused_wrapper import",
     "from inference_pio.core.engine.cpp_fused_wrapper import"),
    
    (r"from inference_pio\.plugins\.common\.cpp_optimizations_wrapper import",
     "from inference_pio.core.engine.cpp_optimizations_wrapper import"),
    
    (r"from inference_pio\.plugins\.common\.cpp_loader_wrappers import",
     "from inference_pio.core.engine.cpp_loader_wrappers import"),
    
    (r"from inference_pio\.plugins\.common\.cpp_backend import",
     "from inference_pio.core.engine.cpp_backend import"),
    
    (r"from inference_pio\.plugins\.common\.dll_validator import",
     "from inference_pio.core.engine.dll_validator import"),
    
    (r"from inference_pio\.plugins\.common\.hardware_classifier import",
     "from inference_pio.core.engine.hardware_classifier import"),
    
    (r"from inference_pio\.plugins\.common\.cuda_async_prefetch import",
     "from inference_pio.core.engine.cuda_async_prefetch import"),
    
    # === OPERAÇÕES: plugins/common → models.qwen3_vl_2b.ops ===
    # Import genérico: from inference_pio.plugins.common import X, Y, Z
    (r"from inference_pio\.plugins\.common import \s*activations",
     "from inference_pio.models.qwen3_vl_2b.ops import activations"),
    
    (r"from inference_pio\.plugins\.common import \s*bilinear_interp",
     "from inference_pio.models.qwen3_vl_2b.ops import bilinear_interp"),
    
    (r"from inference_pio\.plugins\.common import \s*deepstack",
     "from inference_pio.models.qwen3_vl_2b.ops import deepstack"),
    
    (r"from inference_pio\.plugins\.common import \s*gqa",
     "from inference_pio.models.qwen3_vl_2b.ops import gqa"),
    
    (r"from inference_pio\.plugins\.common import \s*lm_head_matmul",
     "from inference_pio.models.qwen3_vl_2b.ops import lm_head_matmul"),
    
    (r"from inference_pio\.plugins\.common import \s*rms_norm",
     "from inference_pio.models.qwen3_vl_2b.ops import rms_norm"),
    
    (r"from inference_pio\.plugins\.common import \s*sampling_ops",
     "from inference_pio.models.qwen3_vl_2b.ops import sampling_ops"),
    
    (r"from inference_pio\.plugins\.common import \s*small_matmul",
     "from inference_pio.models.qwen3_vl_2b.ops import small_matmul"),
    
    (r"from inference_pio\.plugins\.common import \s*softmax_cpp",
     "from inference_pio.models.qwen3_vl_2b.ops import softmax_cpp"),
    
    (r"from inference_pio\.plugins\.common import \s*tensor_permute",
     "from inference_pio.models.qwen3_vl_2b.ops import tensor_permute"),
    
    (r"from inference_pio\.plugins\.common import gqa\b",
     "from inference_pio.models.qwen3_vl_2b.ops import gqa"),
    
    (r"from inference_pio\.plugins\.common import deepstack\b",
     "from inference_pio.models.qwen3_vl_2b.ops import deepstack"),
    
    (r"from inference_pio\.plugins\.common import mrope\b",
     "from inference_pio.models.qwen3_vl_2b.ops import mrope"),
    
    (r"from inference_pio\.plugins\.common import small_matmul\b",
     "from inference_pio.models.qwen3_vl_2b.ops import small_matmul"),
    
    (r"from inference_pio\.plugins\.common import sampling_ops\b",
     "from inference_pio.models.qwen3_vl_2b.ops import sampling_ops"),
    
    (r"from inference_pio\.plugins\.common import rms_norm\b",
     "from inference_pio.models.qwen3_vl_2b.ops import rms_norm"),
    
    (r"from inference_pio\.plugins\.common import position_embed\b",
     "from inference_pio.models.qwen3_vl_2b.ops import position_embed"),
    
    (r"from inference_pio\.plugins\.common import tensor_permute\b",
     "from inference_pio.models.qwen3_vl_2b.ops import tensor_permute"),
    
    (r"from inference_pio\.plugins\.common import tensor_slice\b",
     "from inference_pio.models.qwen3_vl_2b.ops import tensor_slice"),
    
    (r"from inference_pio\.plugins\.common import activations\b",
     "from inference_pio.models.qwen3_vl_2b.ops import activations"),
    
    (r"from inference_pio\.plugins\.common import bf16_converter\b",
     "from inference_pio.models.qwen3_vl_2b.ops import bf16_converter"),
    
    (r"from inference_pio\.plugins\.common import bilinear_interp\b",
     "from inference_pio.models.qwen3_vl_2b.ops import bilinear_interp"),
    
    (r"from inference_pio\.plugins\.common import byte_conversion\b",
     "from inference_pio.models.qwen3_vl_2b.ops import byte_conversion"),
    
    (r"from inference_pio\.plugins\.common import config_loader\b",
     "from inference_pio.models.qwen3_vl_2b.ops import config_loader"),
    
    (r"from inference_pio\.plugins\.common import lm_head_matmul\b",
     "from inference_pio.models.qwen3_vl_2b.ops import lm_head_matmul"),
    
    (r"from inference_pio\.plugins\.common import merger_mlp\b",
     "from inference_pio.models.qwen3_vl_2b.ops import merger_mlp_wrapper"),
    
    (r"from inference_pio\.plugins\.common import softmax_cpp\b",
     "from inference_pio.models.qwen3_vl_2b.ops import softmax_cpp"),
    
    (r"from inference_pio\.plugins\.common import temperature_scaling\b",
     "from inference_pio.models.qwen3_vl_2b.ops import temperature_scaling"),
    
    (r"from inference_pio\.plugins\.common import attention_tensor_direct\b",
     "from inference_pio.models.qwen3_vl_2b.ops import attention_tensor_direct"),
    
    # === VISION: plugins/common.* → models.qwen3_vl_2b.vision.* ===
    (r"from inference_pio\.plugins\.common\.vision_patch_merge_wrapper import",
     "from inference_pio.models.qwen3_vl_2b.vision.patch_merge import"),
    
    (r"from inference_pio\.plugins\.common\.adaptive_vision_tokens_wrapper import",
     "from inference_pio.models.qwen3_vl_2b.vision.adaptive_tokens import"),
    
    # === TOKENIZER: plugins/common.* → models.qwen3_vl_2b.* ===
    (r"from inference_pio\.plugins\.common\.cpp_tokenizer_wrapper import",
     "from inference_pio.models.qwen3_vl_2b.tokenizer_cpp import"),
    
    (r"from inference_pio\.plugins\.common\.libtokenizer_wrapper import",
     "from inference_pio.models.qwen3_vl_2b.tokenizer_lib import"),
    
    (r"from inference_pio\.plugins\.common import tokenizer_helpers",
     "from inference_pio.models.qwen3_vl_2b import tokenizer_helpers"),
    
    # === MANAGERS: plugins/common.* → models.qwen3_vl_2b.managers.* ===
    (r"from inference_pio\.plugins\.common\.kv_cache_manager_wrapper import",
     "from inference_pio.models.qwen3_vl_2b.managers.kv_cache_manager import"),
    
    (r"from inference_pio\.plugins\.common\.token_cache_wrapper import",
     "from inference_pio.models.qwen3_vl_2b.managers.token_cache import"),
    
    # === UTILS: plugins/common.* → models.qwen3_vl_2b.utils.* ===
    (r"from inference_pio\.plugins\.common\.speculative_decode_wrapper import",
     "from inference_pio.models.qwen3_vl_2b.utils.speculative_decode import"),
    
    # === Auto-referências em plugins/common/ (serão atualizadas para imports relativos) ===
    # Estes imports são de arquivos dentro do próprio plugins/common/
    # Após migração, eles devem importar do novo local
    (r"import inference_pio\.plugins\.common as common_pkg",
     "# # import inference_pio.plugins.common as common_pkg  # MIGRADO  # MIGRADO"),
]


def migrate_file(file_path: Path, dry_run: bool = False) -> tuple[int, list[str]]:
    """
    Migrar imports em um arquivo.
    
    Returns:
        (número_de_migracoes, lista_de_imports_migrados)
    """
    try:
        content = file_path.read_text(encoding='utf-8')
        original = content
        migrations = []
        
        for old_pattern, new_import in IMPORT_MAPPINGS:
            if re.search(old_pattern, content):
                # Contar ocorrências
                matches = re.findall(old_pattern, content)
                if matches:
                    content = re.sub(old_pattern, new_import, content)
                    migrations.append(f"{old_pattern} → {new_import}")
        
        if content != original and not dry_run:
            file_path.write_text(content, encoding='utf-8')
        
        return len(migrations), migrations
        
    except Exception as e:
        print(f"  Erro ao processar {file_path}: {e}")
        return 0, []


def migrate_all_imports():
    """Migrar todos os imports no código fonte."""
    print("=" * 70)
    print("ATUALIZAÇÃO DE IMPORTS - plugins/common/ → novos destinos")
    print("=" * 70)
    
    # Diretórios para processar
    dirs_to_scan = [
        ROOT / "src",
        ROOT / "tests",
        ROOT / "scripts",
        ROOT / "models",
    ]
    
    total_migrations = 0
    files_modified = 0
    file_details = []
    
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
            
            migrations, details = migrate_file(py_file)
            if migrations > 0:
                files_modified += 1
                total_migrations += migrations
                file_details.append((py_file.relative_to(ROOT), migrations))
    
    # Ordenar por número de migrations (desc)
    file_details.sort(key=lambda x: x[1], reverse=True)
    
    print()
    print("Arquivos modificados:")
    print("-" * 70)
    for file_path, count in file_details[:50]:  # Mostrar top 50
        print(f"  {file_path}: {count} imports")
    
    if len(file_details) > 50:
        print(f"  ... e mais {len(file_details) - 50} arquivos")
    
    print()
    print("=" * 70)
    print(f"RESUMO: {files_modified} arquivos modificados, {total_migrations} imports migrados")
    print("=" * 70)
    
    return files_modified, total_migrations


def main():
    """Função principal."""
    print()
    
    # Executar migração
    files_modified, total_migrations = migrate_all_imports()
    
    print()
    if files_modified > 0:
        print("✅ Migração de imports CONCLUÍDA!")
        print()
        print("Próximos passos:")
        print("  1. Executar script verify_common_imports.py para validar")
        print("  2. Se zero imports restantes, deletar plugins/common/")
        print("  3. Rodar testes para validar")
    else:
        print("⚠️  Nenhum import foi migrado.")
        print("   Verifique se os imports já estão atualizados.")
    
    print()
    
    return 0


if __name__ == '__main__':
    exit(main())
