#!/usr/bin/env python3
"""
Script de Migração em Lote - plugins/common/ → core/engine/ e models/qwen3_vl_2b/

Este script copia arquivos de plugins/common/ para seus novos destinos
sem ainda deletar o diretório original (segurança).
"""

import os
import shutil
from pathlib import Path

# Raiz do projeto
ROOT = Path(__file__).parent.parent
SRC = ROOT / "src" / "inference_pio"

# Arquivos de INFRAESTRUTURA → core/engine/
INFRA_FILES = [
    "hardware_config_wrapper.py",
    "memory_manager_wrapper.py",
    "memory_guardian_wrapper.py",
    "memory_guard.py",
    "batch_scheduler_wrapper.py",
    "pipeline_parallel_wrapper.py",
    "pipeline_heterogeneous_wrapper.py",
    "heterogeneous_autoconfig.py",
    "kv_cache_prefix_wrapper.py",
    "early_exit_wrapper.py",
    "cpp_array_ops_wrapper.py",
    "cpp_linalg_wrapper.py",
    "cpp_fused_wrapper.py",
    "cpp_optimizations_wrapper.py",
    "cpp_loader_wrappers.py",
    "cpp_backend.py",
    "dll_validator.py",
    "hardware_classifier.py",
    "cuda_async_prefetch.py",
]

# Arquivos de OPERAÇÕES → models/qwen3_vl_2b/ops/
OPS_FILES = [
    "gqa.py",
    "deepstack.py",
    "mrope.py",
    "small_matmul.py",
    "sampling_ops.py",
    "rms_norm.py",
    "position_embed.py",
    "tensor_permute.py",
    "tensor_slice.py",
    "activations.py",
    "bf16_converter.py",
    "bilinear_interp.py",
    "byte_conversion.py",
    "config_loader.py",
    "lm_head_matmul.py",
    "merger_mlp_wrapper.py",
    "softmax_cpp.py",
    "temperature_scaling.py",
    "weight_layout_opt_wrapper.py",
    "attention_tensor_direct_wrapper.py",
    "swiglu_tensor_direct_wrapper.py",
]

# Arquivos de VISION → models/qwen3_vl_2b/vision/
VISION_FILES = [
    "vision_patch_merge_wrapper.py",
    "adaptive_vision_tokens_wrapper.py",
]

# Arquivos de TOKENIZER → models/qwen3_vl_2b/
TOKENIZER_FILES = [
    "cpp_tokenizer_wrapper.py",
    "libtokenizer_wrapper.py",
    "tokenizer_helpers.py",
]

# Arquivos de MANAGERS → models/qwen3_vl_2b/managers/
MANAGERS_FILES = [
    "kv_cache_manager_wrapper.py",
    "token_cache_wrapper.py",
]

# Arquivos de UTILS → models/qwen3_vl_2b/utils/
UTILS_FILES = [
    "speculative_decode_wrapper.py",
]


def copy_file_group(files, dest_dir, desc):
    """Copiar grupo de arquivos para diretório de destino."""
    common_dir = SRC / "plugins" / "common"
    dest_base = SRC.parent / dest_dir
    
    print(f"\n{desc} → {dest_dir}")
    print("-" * 60)
    
    copied = 0
    skipped = 0
    
    for filename in files:
        src_path = common_dir / filename
        if not src_path.exists():
            print(f"  ⚠️  {filename} não encontrado")
            skipped += 1
            continue
        
        dest_path = dest_base / filename
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        
        try:
            shutil.copy2(src_path, dest_path)
            print(f"  ✓ {filename}")
            copied += 1
        except Exception as e:
            print(f"  ✗ Erro: {e}")
    
    return copied, skipped


def main():
    """Executar migração em lote."""
    print("=" * 70)
    print("MIGRAÇÃO EM LOTE - plugins/common/")
    print("=" * 70)
    
    total_copied = 0
    total_skipped = 0
    
    # Copiar cada grupo
    c, s = copy_file_group(INFRA_FILES, "src/inference_pio/core/engine", "INFRAESTRUTURA")
    total_copied += c
    total_skipped += s
    
    c, s = copy_file_group(OPS_FILES, "src/inference_pio/models/qwen3_vl_2b/ops", "OPERACÕES")
    total_copied += c
    total_skipped += s
    
    c, s = copy_file_group(VISION_FILES, "src/inference_pio/models/qwen3_vl_2b/vision", "VISION")
    total_copied += c
    total_skipped += s
    
    c, s = copy_file_group(TOKENIZER_FILES, "src/inference_pio/models/qwen3_vl_2b", "TOKENIZER")
    total_copied += c
    total_skipped += s
    
    c, s = copy_file_group(MANAGERS_FILES, "src/inference_pio/models/qwen3_vl_2b/managers", "MANAGERS")
    total_copied += c
    total_skipped += s
    
    c, s = copy_file_group(UTILS_FILES, "src/inference_pio/models/qwen3_vl_2b/utils", "UTILS")
    total_copied += c
    total_skipped += s
    
    print()
    print("=" * 70)
    print(f"RESUMO: {total_copied} arquivos copiados, {total_skipped} pulados")
    print("=" * 70)
    print()
    print("NOTA: Os arquivos foram COPIADOS, não MOVIDOS.")
    print("      O diretório plugins/common/ ainda existe como backup.")
    print()
    print("Próximo passo: Atualizar imports no código fonte")
    print()
    
    return 0


if __name__ == '__main__':
    exit(main())
