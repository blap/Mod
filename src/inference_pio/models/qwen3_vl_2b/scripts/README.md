# Qwen3-VL-2B Scripts

Esta pasta contém todos os scripts específicos do modelo **Qwen3-VL-2B**, incluindo:

## Categorias de Scripts

### Configuração
- `config_qwen3vl.py` - Configurar otimizações baseado em hardware
- `config_early_exit.py` - Configurar early exit para inferência rápida

### Testes/Validação
- `teste_rapido.py` - Teste rápido com 4 camadas
- `teste_simples.py` - Teste simples de forward pass
- `teste_1_camada_cpp.py` - Teste de 1 camada com CPP
- `teste_4_layers.py` - Teste com 4 camadas
- `teste_attention_isolado.py` - Teste isolado de atenção
- `teste_batch_layers.py` - Teste de batch em camadas
- `teste_com_log.py` - Teste com logging
- `teste_cpp_available.py` - Verifica disponibilidade de CPP
- `teste_cpp_fallback.py` - Teste de fallback CPP
- `teste_dll_debug.py` - Debug de DLL
- `teste_dll_debug_completo.py` - Debug completo de DLL
- `teste_dll_debug_real.py` - Debug real de DLL
- `teste_dll_swiglu.py` - Teste de SwiGLU DLL
- `teste_producao_28camadas.py` - Teste de produção com 28 camadas
- `teste_rope_cache_28_layers.py` - Teste de RoPE cache
- `teste_skip_init.py` - Teste com inicialização skip
- `teste_swiglu_cpp.py` - Teste de SwiGLU CPP
- `teste_swiglu_log.py` - Teste de SwiGLU com log
- `teste_tensor_direct_wrapper.py` - Teste de tensor direto
- `teste_wrapper_simples.py` - Teste de wrapper simples

### Debug
- `debug_1_layer.py` - Debug de 1 camada
- `debug_attention_isolada.py` - Debug de atenção isolada
- `debug_attention_simples.py` - Debug simples de atenção
- `debug_completo.py` - Debug completo
- `debug_completo_use_fused.py` - Debug completo com fused
- `debug_componentes.py` - Debug de componentes
- `debug_criacao_modelo.py` - Debug de criação do modelo
- `debug_final.py` - Debug final
- `debug_forward_completo.py` - Debug completo de forward
- `debug_forward_pass.py` - Debug de forward pass
- `debug_imports_especificos.py` - Debug de imports
- `debug_layer_init.py` - Debug de inicialização de camada
- `debug_lm_head.py` - Debug do LM head
- `debug_loop_camadas.py` - Debug de loop de camadas
- `debug_minimalista.py` - Debug minimalista
- `debug_model.py` - Debug do modelo
- `debug_rotary.py` - Debug de rotary embeddings
- `debug_travamento.py` - Debug de travamento
- `debug_travamento_capture.py` - Debug de captura de travamento
- `debug_use_fused.py` - Debug com fused ops

### Benchmarks
- `benchmark_completo.py` - Benchmark completo
- `benchmark_completo_otimizado.py` - Benchmark otimizado
- `benchmark_completo_real.py` - Benchmark real
- `benchmark_heterogeneous.py` - Benchmark heterogêneo
- `benchmark_heterogeneous_real.py` - Benchmark heterogêneo real
- `benchmark_multigpu.py` - Benchmark multi-GPU
- `benchmark_multigpu_sim.py` - Simulação multi-GPU
- `benchmark_otimizacoes.py` - Benchmark de otimizações
- `benchmark_performance_final.py` - Benchmark de performance final
- `benchmark_rapido.py` - Benchmark rápido
- `benchmark_status.py` - Status de benchmark
- `benchmark_batch_size.py` - Benchmark de batch size
- `benchmark_inferencia_completo.py` - Benchmark completo de inferência

### Utilitários
- `collect_model_data.py` - Coletar dados do modelo
- `generate_with_kv_cache.py` - Gerar com KV cache
- `profile_layers.py` - Profile de camadas
- `setup_dll_paths.py` - Setup de paths de DLL
- `verify_updates.py` - Verificar atualizações

## Uso

Para executar qualquer script:

```bash
python src/inference_pio/models/qwen3_vl_2b/scripts/<nome_do_script>.py
```

## Estrutura de Paths

Os scripts estão localizados em:
```
src/inference_pio/models/qwen3_vl_2b/scripts/
```

Esta estrutura mantém o modelo **100% autocontido**, com todos os scripts específicos do modelo junto com o código do plugin.

## Scripts Gerais (NÃO MOVER)

Scripts gerais de build, fix e validação permanecem em `scripts/` na raiz do projeto:
- `add_cmake_libs.py`
- `add_includes.py`
- `apply_debug_patch.py`
- `apply_optimizations.py`
- `apply_patch.py`
- `auto_configure_hardware.py`
- `check_cpp_module.py`
- `check_opencl.py`
- `consolidate_dirs.py`
- `fix_*.py` (genéricos)
- `build_*.py` (genéricos)
- `run_all_benchmarks.py`
- `run_all_tests.py`
- `validate_files.py`
- `validate_imports.py`
