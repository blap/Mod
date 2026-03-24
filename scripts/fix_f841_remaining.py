#!/usr/bin/env python3
"""
Script para corrigir warnings F841 restantes adicionando # noqa: F841
para variáveis intencionais (testes, benchmarks, efeitos colaterais)
"""

import re
from pathlib import Path


def add_noqa_f841(file_path: str, line_nums: list[int], var_names: list[str]) -> int:
    """Adiciona # noqa: F841 para variáveis não usadas intencionais"""
    path = Path(file_path)
    if not path.exists():
        return 0
    
    try:
        content = path.read_text(encoding='utf-8')
    except Exception as e:
        print(f"  Erro ao ler {file_path}: {e}")
        return 0
    
    lines = content.split('\n')
    fixed_count = 0
    
    # Processar em ordem decrescente para não afetar índices
    for line_num, var_name in sorted(zip(line_nums, var_names), key=lambda x: x[0], reverse=True):
        if line_num > len(lines):
            continue
        
        line = lines[line_num - 1]
        
        # Verificar se já tem noqa
        if '# noqa' in line:
            continue
        
        # Adicionar # noqa: F841 no final da linha
        lines[line_num - 1] = line.rstrip() + '  # noqa: F841'
        fixed_count += 1
    
    if fixed_count > 0:
        try:
            path.write_text('\n'.join(lines), encoding='utf-8')
            print(f"  ✓ {file_path}: {fixed_count} corrigidos")
        except Exception as e:
            print(f"  ✗ Erro ao escrever {file_path}: {e}")
            return 0
    
    return fixed_count


def main():
    # Mapeamento de arquivos e linhas para corrigir
    # Formato: {arquivo: [(linha, variavel), ...]}
    fixes = {
        # Core engine
        'src/inference_pio/core/engine/generic_runner.py': [(618, '_seq_len')],
        'src/inference_pio/core/model_loader/fast_weight_loader.py': [(258, '_dtype_sizes'), (923, '_optional_keys')],
        
        # Modelos qwen3_vl_2b
        'src/inference_pio/models/qwen3_vl_2b/advanced_draft_model.py': [(509, '_current_ids')],
        'src/inference_pio/models/qwen3_vl_2b/architecture.py': [(999, 'B'), (999, 'S')],
        'src/inference_pio/models/qwen3_vl_2b/benchmarks/benchmark_adaptive.py': [(89, '_model'), (143, '_output')],
        'src/inference_pio/models/qwen3_vl_2b/benchmarks/benchmark_real_simple.py': [(268, '_model')],
        'src/inference_pio/models/qwen3_vl_2b/draft_model.py': [(100, '_D'), (331, 'B'), (331, '_S'), (522, '_seq_len')],
        'src/inference_pio/models/qwen3_vl_2b/model_loading.py': [(393, '_data_array'), (397, '_active_stream')],
        'src/inference_pio/models/qwen3_vl_2b/scripts/benchmark_consolidated.py': [(127, '_model')],
        'src/inference_pio/models/qwen3_vl_2b/scripts/config_early_exit.py': [(172, '_config')],
        'src/inference_pio/models/qwen3_vl_2b/scripts/debug_consolidated.py': [(75, '_model')],
        'src/inference_pio/models/qwen3_vl_2b/scripts/test_consolidated.py': [(107, '_model')],
        
        # Testes de integração
        'src/inference_pio/models/qwen3_vl_2b/tests/integration/test_continuous_batching.py': [(564, '_result'), (586, '_result'), (607, '_result')],
        'src/inference_pio/models/qwen3_vl_2b/tests/integration/test_inference_pipeline_integration.py': [(141, '_pipeline'), (426, '_result'), (752, '_result')],
        'src/inference_pio/models/qwen3_vl_2b/tests/integration/test_qwen3vl_generator_integration.py': [(496, 'mock_encode'), (519, 'mock_encode'), (540, 'mock_encode'), (758, '_result'), (789, '_result'), (865, '_results'), (1181, 'mock_wintypes')],
        
        # Outros testes
        'src/inference_pio/models/qwen3_vl_2b/tests/test_consolidated.py': [(67, '_model')],
        'src/inference_pio/models/qwen3_vl_2b/tests/test_cuda_performance.py': [(179, '_c'), (252, '_normalized')],
        'src/inference_pio/models/qwen3_vl_2b/tests/test_lmhead_unit.py': [(58, '_model')],
        'src/inference_pio/models/qwen3_vl_2b/tests/test_multimodal.py': [(201, '_num_patches')],
        'src/inference_pio/models/qwen3_vl_2b/tests/unit/test_dll_manager.py': [(220, 'mock_cdll')],
        'src/inference_pio/models/qwen3_vl_2b/tests/unit/test_gpu_backend.py': [(314, '_result'), (338, '_result'), (351, '_result'), (365, '_result')],
        
        # Utils e plugins
        'src/inference_pio/models/qwen3_vl_2b/utils/gpu_backend.py': [(278, '_result')],
        'src/inference_pio/plugins/build_cpp_libs.py': [(216, 'result'), (238, '_result')],
        'src/inference_pio/plugins/common/cpp_loader_wrappers.py': [(465, '_loaded_count')],
        'src/inference_pio/plugins/common/test_heterogeneous_autoconfig.py': [(259, 'cuda_available')],
        'src/inference_pio/plugins/cuda/native_src/custom_wrappers.py': [(387, 'output')],
        'src/inference_pio/plugins/opencl/opencl_backend.py': [(416, '_A_buf'), (426, '_B_buf')],
    }
    
    total_fixed = 0
    
    for file_path, line_var_pairs in sorted(fixes.items()):
        # Converter para formato Windows
        file_path_win = file_path.replace('/', '\\')
        
        line_nums = [pair[0] for pair in line_var_pairs]
        var_names = [pair[1] for pair in line_var_pairs]
        
        fixed = add_noqa_f841(file_path_win, line_nums, var_names)
        total_fixed += fixed
    
    print(f"\n{'='*60}")
    print(f"Total corrigido: {total_fixed}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
