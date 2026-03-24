# Auditoria de Arquivos na Raiz do Projeto

> **⚠️ OBSOLETO:** Esta auditoria foi realizada antes da limpeza de testes e benchmarks legados.
> Muitos dos arquivos listados foram removidos ou arquivados em 2026-03-08.
> Para o relatório de limpeza completo, consulte `CLEANUP_REPORT.md`.
>
> **Status:** ❌ Desatualizado em 2026-03-08

**Data:** 7 de março de 2026  
**Objetivo:** Classificar e organizar todos os arquivos na raiz do projeto

---

## Relatório de Classificação

| Arquivo | Categoria | Ação | Justificativa |
|---------|-----------|------|---------------|
| `.flake8` | ESSENCIAL | Manter | Configuração linting Python |
| `.gitattributes` | ESSENCIAL | Manter | Configuração Git |
| `.gitignore` | ESSENCIAL | Manter | Configuração Git - arquivos ignorados |
| `.pre-commit-config.yaml` | ESSENCIAL | Manter | Configuração pre-commit hooks |
| `CMakeLists.txt` | ESSENCIAL | Manter | Build system principal |
| `README.md` | ESSENCIAL | Manter | README principal do projeto |
| `requirements.txt` | ESSENCIAL | Manter | Dependências Python |
| `pyproject.toml` | ESSENCIAL | Manter | Configuração do projeto Python |
| `setup.py` | ESSENCIAL | Manter | Script de setup/installation |
| `build_cpp.bat` | ESSENCIAL | Manter | Script de build principal (Windows) |
| `build_cpp.sh` | ESSENCIAL | Manter | Script de build principal (Unix) |
| `qwen3vl_generator.py` | MOVER PARA `src/` | **APAGAR** (já existe em `src/`) | Duplicata - já existe em `src/inference_pio/models/qwen3_vl_2b/` |
| `generation_wrapper.py` | MOVER PARA `src/` | **APAGAR** (já existe em `src/`) | Duplicata - já existe em `src/inference_pio/models/qwen3_vl_2b/` |
| `add_cmake_libs.py` | MOVER PARA `scripts/` | Mover | Script utilitário de build |
| `add_includes.py` | MOVER PARA `scripts/` | Mover | Script utilitário de build |
| `apply_debug_patch.py` | MOVER PARA `scripts/` | Mover | Script de patch |
| `apply_optimizations.py` | MOVER PARA `scripts/` | Mover | Script de aplicação de otimizações |
| `apply_patch.py` | MOVER PARA `scripts/` | Mover | Script de patch |
| `patch.py` | MOVER PARA `scripts/` | Mover | Script de patch |
| `write_constants.py` | MOVER PARA `scripts/` | Mover | Script utilitário |
| `create_test.py` | MOVER PARA `scripts/` | Mover | Script de criação de testes |
| `fix_cleanup.py` | MOVER PARA `scripts/` | Mover | Script de fix/cleanup |
| `fix_cleanup_residual.ps1` | MOVER PARA `scripts/` | Mover | Script de fix (PowerShell) |
| `fix_cleanup_v2.ps1` | MOVER PARA `scripts/` | Mover | Script de fix (PowerShell) |
| `fix_find_tensor_offset.ps1` | MOVER PARA `scripts/` | Mover | Script de fix (PowerShell) |
| `fix_find_tensor_offset_regex.ps1` | MOVER PARA `scripts/` | Mover | Script de fix (PowerShell) |
| `fix_free_intermediate_tensor.ps1` | MOVER PARA `scripts/` | Mover | Script de fix (PowerShell) |
| `fix_gqa_reshape.ps1` | MOVER PARA `scripts/` | Mover | Script de fix (PowerShell) |
| `fix_head_dim.ps1` | MOVER PARA `scripts/` | Mover | Script de fix (PowerShell) |
| `fix_json_parser.ps1` | MOVER PARA `scripts/` | Mover | Script de fix (PowerShell) |
| `fix_load_layer_weights.ps1` | MOVER PARA `scripts/` | Mover | Script de fix (PowerShell) |
| `fix_rmsnorm2_logs.ps1` | MOVER PARA `scripts/` | Mover | Script de fix (PowerShell) |
| `build_cuda_129_fixes.bat` | MOVER PARA `scripts/` | Mover | Script de build secundário |
| `build_cuda_optimizations.bat` | MOVER PARA `scripts/` | Mover | Script de build secundário |
| `build_cuda_sm61.bat` | MOVER PARA `scripts/` | Mover | Script de build secundário |
| `build_fixes.bat` | MOVER PARA `scripts/` | Mover | Script de build secundário |
| `build_lazy_model_loader.bat` | MOVER PARA `scripts/` | Mover | Script de build secundário |
| `build_windows.bat` | MOVER PARA `scripts/` | Mover | Script de build secundário |
| `build_windows.ps1` | MOVER PARA `scripts/` | Mover | Script de build (PowerShell) |
| `start.bat` | MOVER PARA `scripts/` | Mover | Script de inicialização |
| `start.sh` | MOVER PARA `scripts/` | Mover | Script de inicialização |
| `API_UNIFICADA_QWEN3VL.md` | MOVER PARA `docs/` | Mover | Documentação de API |
| `AUDITORIA_INTEGRACAO_INFERENCIA.md` | MOVER PARA `docs/` | Mover | Relatório de auditoria |
| `BENCHMARK_OPTIMIZATIONS.md` | MOVER PARA `docs/` | Mover | Documentação de benchmark |
| `BENCHMARK_QWEN3VL_2B_SM61.md` | MOVER PARA `docs/` | Mover | Documentação de benchmark |
| `BENCHMARK_REAL_QWEN3VL_2B.md` | MOVER PARA `docs/` | Mover | Documentação de benchmark |
| `BUILD_WINDOWS.md` | MOVER PARA `docs/` | Mover | Documentação de build |
| `DEBUG_O_PROJECTION_REPORT.md` | MOVER PARA `docs/` | Mover | Relatório de debug |
| `IMPLEMENTACAO_COMPLETA_LAZY.md` | MOVER PARA `docs/` | Mover | Documentação de implementação |
| `IMPLEMENTACAO_OTIMIZACOES.md` | MOVER PARA `docs/` | Mover | Documentação de implementação |
| `INTEGRACAO_CONCLUIDA.md` | MOVER PARA `docs/` | Mover | Documentação de integração |
| `INTEGRACAO_LAZY_MODEL_LOADER.md` | MOVER PARA `docs/` | Mover | Documentação de integração |
| `INTEGRATION_REPORT.md` | MOVER PARA `docs/` | Mover | Relatório de integração |
| `LAZY_LOADING_SUCCESS.md` | MOVER PARA `docs/` | Mover | Documentação de feature |
| `README_FINAL_QWEN3VL_2B.md` | MOVER PARA `docs/` | Mover | README secundário |
| `README_OTIMIZACOES.md` | MOVER PARA `docs/` | Mover | README secundário |
| `README_TOKENIZER_GENERATION.md` | MOVER PARA `docs/` | Mover | README secundário |
| `RELATORIO_FINAL_BENCHMARK.md` | MOVER PARA `docs/` | Mover | Relatório final |
| `RELATORIO_FINAL_BUILD.md` | MOVER PARA `docs/` | Mover | Relatório final |
| `RELATORIO_FINAL_COMPLETO.md` | MOVER PARA `docs/` | Mover | Relatório final |
| `RELATORIO_FINAL_CUDA_SM61.md` | MOVER PARA `docs/` | Mover | Relatório final |
| `RELATORIO_FINAL_IMPLEMENTACAO.md` | MOVER PARA `docs/` | Mover | Relatório final |
| `RELATORIO_FINAL_QWEN3VL_2B.md` | MOVER PARA `docs/` | Mover | Relatório final |
| `RELATORIO_FINAL_TAREFAS_QWEN3VL_2B.md` | MOVER PARA `docs/` | Mover | Relatório final |
| `ROOT_CAUSE_ANALYSIS.md` | MOVER PARA `docs/` | Mover | Relatório de análise |
| `STATUS_FINAL_DEBUG.md` | MOVER PARA `docs/` | Mover | Relatório de status |
| `STATUS_FINAL_IMPLEMENTACAO.md` | MOVER PARA `docs/` | Mover | Relatório de status |
| `STATUS_FINAL_QWEN3VL_2B.md` | MOVER PARA `docs/` | Mover | Relatório de status |
| `STATUS_FINAL_REAL.md` | MOVER PARA `docs/` | Mover | Relatório de status |
| `STATUS_FINAL.md` | MOVER PARA `docs/` | Mover | Relatório de status |
| `STATUS_REAL_FINAL.md` | MOVER PARA `docs/` | Mover | Relatório de status |
| `TESTE_QWEN3VL_REAL_README.md` | MOVER PARA `docs/` | Mover | README secundário |
| `benchmark_cpu_vs_cuda.py` | MOVER PARA `benchmarks/` | Mover | Script de benchmark |
| `benchmark_cuda_comparison.py` | MOVER PARA `benchmarks/` | Mover | Script de benchmark |
| `benchmark_cuda_results.json` | MOVER PARA `benchmarks/` | Mover | Resultados de benchmark |
| `benchmark_optimizations_results.json` | MOVER PARA `benchmarks/` | Mover | Resultados de benchmark |
| `benchmark_optimizations.py` | MOVER PARA `benchmarks/` | Mover | Script de benchmark |
| `benchmark_otimizacoes_output.txt` | MOVER PARA `benchmarks/` | Mover | Output de benchmark |
| `benchmark_otimizacoes_resultados.json` | MOVER PARA `benchmarks/` | Mover | Resultados de benchmark |
| `benchmark_qwen3vl_components.json` | MOVER PARA `benchmarks/` | Mover | Resultados de benchmark |
| `benchmark_qwen3vl_components.py` | MOVER PARA `benchmarks/` | Mover | Script de benchmark |
| `benchmark_qwen3vl_real.py` | MOVER PARA `benchmarks/` | Mover | Script de benchmark |
| `benchmark_qwen3vl_results.json` | MOVER PARA `benchmarks/` | Mover | Resultados de benchmark |
| `benchmark_qwen3vl.py` | MOVER PARA `benchmarks/` | Mover | Script de benchmark |
| `benchmark_real_generation_results.json` | MOVER PARA `benchmarks/` | Mover | Resultados de benchmark |
| `benchmark_real_generation.py` | MOVER PARA `benchmarks/` | Mover | Script de benchmark |
| `benchmark_real_results.json` | MOVER PARA `benchmarks/` | Mover | Resultados de benchmark |
| `benchmark_results_opencl_kernels.json` | MOVER PARA `benchmarks/` | Mover | Resultados de benchmark |
| `production_validation.py` | MOVER PARA `tests/` | Mover | Script de validação |
| `quick_test_model.py` | MOVER PARA `tests/` | Mover | Script de teste |
| `test_create_tensor.py` | MOVER PARA `tests/` | Mover | Script de teste |
| `test_final_completo_28layers.py` | MOVER PARA `tests/` | Mover | Script de teste |
| `test_final_completo.py` | MOVER PARA `tests/` | Mover | Script de teste |
| `test_final_integration.py` | MOVER PARA `tests/` | Mover | Script de teste |
| `test_final_real.py` | MOVER PARA `tests/` | Mover | Script de teste |
| `test_gpu_mx330.py` | MOVER PARA `tests/` | Mover | Script de teste |
| `test_gqa_seq_len_1.py` | MOVER PARA `tests/` | Mover | Script de teste |
| `test_gqa_unit.py` | MOVER PARA `tests/` | Mover | Script de teste |
| `test_hibrido_leve.py` | MOVER PARA `tests/` | Mover | Script de teste |
| `test_hibrido_mx330.py` | MOVER PARA `tests/` | Mover | Script de teste |
| `test_incremental_real.py` | MOVER PARA `tests/` | Mover | Script de teste |
| `test_integration.py` | MOVER PARA `tests/` | Mover | Script de teste |
| `test_layerwise_real_model.py` | MOVER PARA `tests/` | Mover | Script de teste |
| `test_lazy_e2e.py` | MOVER PARA `tests/` | Mover | Script de teste |
| `test_lazy_final.py` | MOVER PARA `tests/` | Mover | Script de teste |
| `test_lazy_model_loader_integration.py` | MOVER PARA `tests/` | Mover | Script de teste |
| `test_lmhead_unit.py` | MOVER PARA `tests/` | Mover | Script de teste |
| `test_modelo_real_completo.py` | MOVER PARA `tests/` | Mover | Script de teste |
| `test_modelo_real_final.py` | MOVER PARA `tests/` | Mover | Script de teste |
| `test_modelo_real.py` | MOVER PARA `tests/` | Mover | Script de teste |
| `test_optimizations_cpp.py` | MOVER PARA `tests/` | Mover | Script de teste |
| `test_optimizations_integration.py` | MOVER PARA `tests/` | Mover | Script de teste |
| `test_otimizado_mx330.py` | MOVER PARA `tests/` | Mover | Script de teste |
| `test_qwen3vl_complete.py` | MOVER PARA `tests/` | Mover | Script de teste |
| `test_qwen3vl_final.py` | MOVER PARA `tests/` | Mover | Script de teste |
| `test_qwen3vl_inference.py` | MOVER PARA `tests/` | Mover | Script de teste |
| `test_qwen3vl_lightweight.py` | MOVER PARA `tests/` | Mover | Script de teste |
| `test_qwen3vl_minimal.py` | MOVER PARA `tests/` | Mover | Script de teste |
| `test_qwen3vl_quick.py` | MOVER PARA `tests/` | Mover | Script de teste |
| `test_qwen3vl_real.py` | MOVER PARA `tests/` | Mover | Script de teste |
| `test_qwen3vl_safe.py` | MOVER PARA `tests/` | Mover | Script de teste |
| `test_qwen3vl_simple.py` | MOVER PARA `tests/` | Mover | Script de teste |
| `test_qwen3vl_validation.py` | MOVER PARA `tests/` | Mover | Script de teste |
| `test_real_inference.py` | MOVER PARA `tests/` | Mover | Script de teste |
| `test_real_model_load.py` | MOVER PARA `tests/` | Mover | Script de teste |
| `test_simples_otimizado.py` | MOVER PARA `tests/` | Mover | Script de teste |
| `test_swiglu_unit.py` | MOVER PARA `tests/` | Mover | Script de teste |
| `test_tensor_methods.py` | MOVER PARA `tests/` | Mover | Script de teste |
| `test_tokenizer_generation.py` | MOVER PARA `tests/` | Mover | Script de teste |
| `verify_implementation.py` | MOVER PARA `tests/` | Mover | Script de verificação |
| `conv2d_custom.cu` | MOVER PARA `src/` | Mover | Código CUDA do package |
| `cuda_async_prefetch.cu` | MOVER PARA `src/` | Mover | Código CUDA do package |
| `cuda_attention.cu` | MOVER PARA `src/` | Mover | Código CUDA do package |
| `cuda_fused_kernels.cu` | MOVER PARA `src/` | Mover | Código CUDA do package |
| `cuda_matmul.cu` | MOVER PARA `src/` | Mover | Código CUDA do package |
| `cuda_multi_stream_pipeline.cu` | MOVER PARA `src/` | Mover | Código CUDA do package |
| `cuda_norm.cu` | MOVER PARA `src/` | Mover | Código CUDA do package |
| `cuda_softmax.cu` | MOVER PARA `src/` | Mover | Código CUDA do package |
| `cuda_stream_manager.cu` | MOVER PARA `src/` | Mover | Código CUDA do package |
| `flash_attention_unified.cu` | MOVER PARA `src/` | Mover | Código CUDA do package |
| `flash_attention_v3.cu` | MOVER PARA `src/` | Mover | Código CUDA do package |
| `flash_attention.cu` | MOVER PARA `src/` | Mover | Código CUDA do package |
| `new_cuda_kernels.cu` | MOVER PARA `src/` | Mover | Código CUDA do package |
| `normalization_custom.cu` | MOVER PARA `src/` | Mover | Código CUDA do package |
| `tensor_ops_cuda.cu` | MOVER PARA `src/` | Mover | Código CUDA do package |
| `test_cuda.cu` | MOVER PARA `tests/` | Mover | Teste CUDA |
| `tiled_matmul_custom.cu` | MOVER PARA `src/` | Mover | Código CUDA do package |
| `conv2d_custom.obj` | APAGAR | Apagar | Arquivo compilado temporário |
| `conv2d.obj` | APAGAR | Apagar | Arquivo compilado temporário |
| `cuda_async_prefetch.obj` | APAGAR | Apagar | Arquivo compilado temporário |
| `cuda_fused_kernels.obj` | APAGAR | Apagar | Arquivo compilado temporário |
| `cuda_multi_stream_pipeline.obj` | APAGAR | Apagar | Arquivo compilado temporário |
| `cuda_stream_manager.obj` | APAGAR | Apagar | Arquivo compilado temporário |
| `flash_attention.obj` | APAGAR | Apagar | Arquivo compilado temporário |
| `build_error.txt` | APAGAR | Apagar | Log de erro temporário |
| `build_output.txt` | APAGAR | Apagar | Log de build temporário |
| `debug_1_layer.log` | APAGAR | Apagar | Log de debug temporário |
| `debug_completo.log` | APAGAR | Apagar | Log de debug temporário |
| `debug_componentes.log` | APAGAR | Apagar | Log de debug temporário |
| `debug_final.log` | APAGAR | Apagar | Log de debug temporário |
| `debug_forward_pass.log` | APAGAR | Apagar | Log de debug temporário |
| `debug_imports_especificos.log` | APAGAR | Apagar | Log de debug temporário |
| `debug_layer_init.log` | APAGAR | Apagar | Log de debug temporário |
| `debug_log.txt` | APAGAR | Apagar | Log de debug temporário |
| `debug_model.log` | APAGAR | Apagar | Log de debug temporário |
| `debug_rotary.log` | APAGAR | Apagar | Log de debug temporário |
| `debug_use_fused.log` | APAGAR | Apagar | Log de debug temporário |
| `profile_layers.log` | APAGAR | Apagar | Log de profiling temporário |
| `test_output_debug.txt` | APAGAR | Apagar | Output de teste temporário |
| `test_real_output.txt` | APAGAR | Apagar | Output de teste temporário |
| `teste_cpp_fallback_output.txt` | APAGAR | Apagar | Output de teste temporário |
| `teste_rope_cache_28_layers.log` | APAGAR | Apagar | Log de teste temporário |
| `teste_skip_init.log` | APAGAR | Apagar | Log de teste temporário |
| `teste_swiglu_result.log` | APAGAR | Apagar | Log de teste temporário |
| `teste_wrapper_result.log` | APAGAR | Apagar | Log de teste temporário |
| `t.py` | APAGAR | Apagar | Arquivo temporário |
| `early_exit_config.json` | APAGAR | Apagar | Configuração temporária de teste |

---

## Resumo por Categoria

| Categoria | Quantidade | Ação |
|-----------|------------|------|
| **ESSENCIAL** | 11 | Manter na raiz |
| **MOVER PARA `src/`** | 17 | Mover para `src/inference_pio/` (CUDA) + 2 para apagar (duplicatas) |
| **MOVER PARA `docs/`** | 33 | Mover para `docs/` |
| **MOVER PARA `tests/`** | 44 | Mover para `tests/` |
| **MOVER PARA `benchmarks/`** | 15 | Mover para `benchmarks/` |
| **MOVER PARA `scripts/`** | 28 | Mover para `scripts/` |
| **APAGAR** | 30 | Apagar (logs, temporários, compilados) |

**Total de arquivos auditados:** 168

---

## Ações Prioritárias

### 1. Apagar arquivos temporários (30 arquivos)
```bash
# Logs de debug
del debug_*.log debug_*.txt *.log
# Arquivos compilados
del *.obj
# Outputs temporários
del build_error.txt build_output.txt test_output_debug.txt test_real_output.txt teste_cpp_fallback_output.txt
# Arquivo temporário
del t.py early_exit_config.json
```

### 2. Mover duplicatas para apagar (2 arquivos)
```bash
# Já existem em src/inference_pio/models/qwen3_vl_2b/
del qwen3vl_generator.py generation_wrapper.py
```

### 3. Mover para `docs/` (33 arquivos)
- Todos `RELATORIO_*.md` (7 arquivos)
- Todos `STATUS_*.md` (6 arquivos)
- Todos `IMPLEMENTACAO_*.md` (2 arquivos)
- Todos `INTEGRACAO_*.md` (2 arquivos)
- Todos `README_*.md` (3 arquivos)
- Outros documentos (13 arquivos)

### 4. Mover para `tests/` (44 arquivos)
- Todos `test_*.py` (40 arquivos)
- `verify_implementation.py`
- `production_validation.py`
- `quick_test_model.py`
- `test_cuda.cu`

### 5. Mover para `benchmarks/` (15 arquivos)
- Todos `benchmark_*.py` (9 arquivos)
- Todos `benchmark_*.json` (5 arquivos)
- `benchmark_otimizacoes_output.txt`

### 6. Mover para `scripts/` (28 arquivos)
- Scripts `build_*.bat` (6 arquivos)
- Scripts `build_*.ps1` (1 arquivo)
- Scripts `fix_*.ps1` (9 arquivos)
- Scripts `fix_*.py` (1 arquivo)
- Scripts `apply_*.py` (3 arquivos)
- Scripts `patch.py`, `add_*.py`, `write_constants.py`, `create_test.py`
- Scripts `start.bat`, `start.sh`

### 7. Mover para `src/` (15 arquivos CUDA)
- Todos `*.cu` (exceto `test_cuda.cu` que vai para `tests/`)

---

## Estrutura Final Sugerida

```
Mod/
├── .flake8
├── .gitattributes
├── .gitignore
├── .pre-commit-config.yaml
├── CMakeLists.txt
├── README.md
├── requirements.txt
├── pyproject.toml
├── setup.py
├── build_cpp.bat
├── build_cpp.sh
├── src/
│   └── inference_pio/
│       ├── models/
│       │   └── qwen3_vl_2b/
│       │       ├── qwen3vl_generator.py (já existe)
│       │       └── generation_wrapper.py (já existe)
│       └── cuda/              (novo - kernels CUDA)
│           ├── conv2d_custom.cu
│           ├── cuda_async_prefetch.cu
│           └── ...
├── docs/                      (33 arquivos de documentação)
├── tests/                     (44 arquivos de teste)
├── benchmarks/                (15 arquivos de benchmark)
└── scripts/                   (28 scripts utilitários)
```

---

## Notas Importantes

1. **Duplicatas identificadas:** `qwen3vl_generator.py` e `generation_wrapper.py` já existem em `src/inference_pio/models/qwen3_vl_2b/` - devem ser apagados da raiz.

2. **Arquivos compilados:** Todos os `.obj` são artefatos de build e devem ser apagados (são regenerados pelo CMake).

3. **Logs de debug:** Todos os logs `debug_*.log`, `*.log` e `*.txt` de output são temporários e devem ser apagados.

4. **Arquivo temporário:** `t.py` é claramente um arquivo de teste temporário e deve ser apagado.

5. **READMEs múltiplos:** Manter apenas `README.md` principal na raiz. Todos os outros `README_*.md` devem ir para `docs/`.

---

## Próximos Passos

1. Executar limpeza de arquivos temporários e compilados
2. Mover arquivos para diretórios apropriados
3. Atualizar imports/referências nos arquivos movidos
4. Verificar se todos os testes ainda funcionam após a reorganização
5. Atualizar documentação com a nova estrutura
