# Implementation Plan - Fase 5: Migração Qwen3-VL-2B para Autocontido

## 1. 🔍 Analysis & Context

*   **Objective:** Completar migração dos componentes específicos do Qwen3-VL-2B para estrutura autocontida, eliminando dependências de `plugins/common/` e bibliotecas externas.
*   **Affected Files:** 
    - Origem: `src/inference_pio/models/qwen3_vl_2b/architecture.py`, `rotary_embeddings/interleaved_mrope.py`, `vision_patch_merge_wrapper.py`, `speculative_decode_wrapper.py`
    - Destino: `models/qwen3_vl_2b/layers/`, `managers/`, `utils/`, `vision/`
*   **Key Dependencies:** DLLs C++ existentes (`libattention_tensor_direct.dll`, `vision_patch_merge.dll`, `libspeculative_decode.dll`, `swiglu_mlp_wrapper.py`), core backend (`Tensor`, `Module`, `Linear`, `RMSNorm`)
*   **Risks/Unknowns:** 
    - DLLs precisam estar presentes em `plugins/common/` ou serem movidas para `models/qwen3_vl_2b/lib/`
    - Manter compatibilidade com código existente que usa imports antigos
    - Validação end-to-end requer GPU CUDA ou fallback CPU funcional

## 2. 📋 Checklist

- [ ] 1. Criar estrutura de diretórios completa
- [ ] 2. Criar `layers/attention.py` com GQA
- [ ] 3. Criar `layers/mlp.py` com SwiGLU
- [ ] 4. Criar `layers/norm.py` com RMSNorm
- [ ] 5. Criar `layers/mrope.py` (migrar de `rotary_embeddings/interleaved_mrope.py`)
- [ ] 6. Criar `layers/deepstack.py` (migrar de `plugins/common/deepstack.py`)
- [ ] 7. Criar `layers/__init__.py` exportando todos componentes
- [ ] 8. Atualizar `managers/kv_cache.py` imports locais
- [ ] 9. Atualizar `managers/token_cache.py` imports locais
- [ ] 10. Criar `managers/__init__.py`
- [ ] 11. Criar `utils/speculative_decode.py` (migrar de `plugins/common/speculative_decode_wrapper.py`)
- [ ] 12. Atualizar `utils/sampling.py` para usar `core/ops/sampling.py`
- [ ] 13. Criar `utils/__init__.py`
- [ ] 14. Criar `vision/patch_merge.py` (migrar de `plugins/common/vision_patch_merge_wrapper.py`)
- [ ] 15. Atualizar `vision/vision_encoder.py` imports locais
- [ ] 16. Criar `vision/__init__.py`
- [ ] 17. Atualizar `architecture.py` para usar layers locais
- [ ] 18. Atualizar `model.py` imports
- [ ] 19. Atualizar `generator.py` imports
- [ ] 20. Criar testes unitários para layers
- [ ] 21. Criar testes unitários para managers
- [ ] 22. Criar testes unitários para utils
- [ ] 23. Criar testes unitários para vision
- [ ] 24. Validar geração end-to-end
- [ ] 25. Verificar zero imports externos

## 3. 📝 Step-by-Step Implementation Details

### Step 1: Criar Estrutura de Diretórios
*   **Goal:** Criar estrutura completa de pastas
*   **Action:**
    ```
    models/qwen3_vl_2b/
    ├── layers/
    │   ├── __init__.py
    │   ├── attention.py
    │   ├── mlp.py
    │   ├── norm.py
    │   ├── mrope.py
    │   └── deepstack.py
    ├── managers/
    │   ├── __init__.py
    │   ├── kv_cache.py
    │   └── token_cache.py
    ├── utils/
    │   ├── __init__.py
    │   ├── sampling.py
    │   └── speculative_decode.py
    └── vision/
        ├── __init__.py
        ├── patch_merge.py
        └── vision_encoder.py
    ```
*   **Verification:** `list_directory` confirma estrutura criada

### Step 2: Criar `layers/attention.py`
*   **Goal:** Implementar GQA Attention autocontido
*   **Action:**
    - Extrair `Qwen3VLGQAAttention` de `architecture.py`
    - Manter imports do core backend apenas
    - Implementar `_repeat_kv` otimizado com C++
    - Manter suporte a Flash Attention e Attention Tensor Direct
*   **Verification:** Importar sem erros, teste unitário passa

### Step 3: Criar `layers/mlp.py`
*   **Goal:** Implementar SwiGLU MLP autocontido
*   **Action:**
    - Extrair `Qwen3VLSwiGLUMLP` de `architecture.py`
    - Manter integração com `swiglu_mlp_wrapper` C++
    - Fallback Python funcional
*   **Verification:** Teste de forward pass com tensor dummy

### Step 4: Criar `layers/norm.py`
*   **Goal:** Implementar RMSNorm autocontido
*   **Action:**
    - Wrapper simples do `RMSNorm` do backend
    - Manter compatibilidade com fused kernels CUDA
*   **Verification:** Teste de normalização com tensor conhecido

### Step 5: Criar `layers/mrope.py`
*   **Goal:** Migrar InterleavedMRoPE para layers
*   **Action:**
    - Copiar `InterleavedMRoPE` e `Qwen3VLRotaryEmbedding` de `rotary_embeddings/interleaved_mrope.py`
    - Atualizar imports para core backend
    - Manter suporte a C++ mrope DLL
*   **Verification:** Teste de aplicação de RoPE em tensor Q/K

### Step 6: Criar `layers/deepstack.py`
*   **Goal:** Migrar DeepStack para layers
*   **Action:**
    - Investigar `plugins/common/deepstack.py` (ou usar já extraído em `architecture.py`)
    - Implementar `repeat_sequence` e injeção de features
*   **Verification:** Teste de injeção de features vision em text hidden states

### Step 7: Criar `layers/__init__.py`
*   **Goal:** Exportar todos componentes de layers
*   **Action:**
    ```python
    from .attention import Qwen3VLGQAAttention
    from .mlp import Qwen3VLSwiGLUMLP
    from .norm import Qwen3VLRMSNorm
    from .mrope import InterleavedMRoPE, Qwen3VLRotaryEmbedding
    from .deepstack import DeepStackInjection
    ```
*   **Verification:** `from layers import *` funciona

### Step 8-10: Atualizar Managers
*   **Goal:** Managers com imports locais
*   **Action:**
    - Atualizar `kv_cache.py` imports
    - Atualizar `token_cache.py` imports
    - Criar `managers/__init__.py`
*   **Verification:** Importar managers sem erros

### Step 11: Criar `utils/speculative_decode.py`
*   **Goal:** Migrar speculative decode wrapper
*   **Action:**
    - Copiar de `plugins/common/speculative_decode_wrapper.py`
    - Manter carregamento de DLL obrigatório (SEM FALLBACK)
    - Atualizar path da DLL se necessário
*   **Verification:** Funções `generate_draft_tokens` e `verify_draft_tokens` funcionais

### Step 12: Atualizar `utils/sampling.py`
*   **Goal:** Usar `core/ops/sampling.py`
*   **Action:**
    - Investigar `core/ops/sampling.py` existente
    - Atualizar imports para usar funções do core
    - Manter interface compatível
*   **Verification:** `sample_logits` funciona com tensor de logits

### Step 13: Criar `utils/__init__.py`
*   **Goal:** Exportar utils
*   **Action:** Similar a layers/__init__.py
*   **Verification:** Imports funcionam

### Step 14: Criar `vision/patch_merge.py`
*   **Goal:** Migrar vision patch merge wrapper
*   **Action:**
    - Copiar de `plugins/common/vision_patch_merge_wrapper.py`
    - Manter carregamento de DLL
    - Atualizar path se necessário
*   **Verification:** `merge_patches_2x2` funciona com patches dummy

### Step 15: Atualizar `vision/vision_encoder.py`
*   **Goal:** Imports locais para patch_merge
*   **Action:**
    - Atualizar import de `merge_patches_2x2` para `vision.patch_merge`
    - Manter integração com Flash Attention C++
*   **Verification:** Vision encoder processa imagem dummy

### Step 16: Criar `vision/__init__.py`
*   **Goal:** Exportar vision components
*   **Action:** Exportar `SigLIP2VisionEncoder`, `merge_patches_2x2`, etc.
*   **Verification:** Imports funcionam

### Step 17: Atualizar `architecture.py`
*   **Goal:** Usar layers locais ao invés de definições inline
*   **Action:**
    ```python
    from .layers import (
        Qwen3VLGQAAttention,
        Qwen3VLSwiGLUMLP,
        Qwen3VLRMSNorm,
        InterleavedMRoPE,
    )
    ```
    - Remover definições duplicadas (manter apenas `Qwen3VLDecoderLayer` e `Qwen3VLStack`)
*   **Verification:** Architecture importa sem erros, decoder layer funciona

### Step 18-19: Atualizar `model.py` e `generator.py`
*   **Goal:** Imports atualizados
*   **Action:** Atualizar imports para estrutura nova
*   **Verification:** Model e generator instanciam corretamente

### Step 20-23: Criar Testes
*   **Goal:** 100% cobertura de testes
*   **Action:**
    - `tests/test_layers.py`: Testar attention, mlp, norm, mrope, deepstack
    - `tests/test_managers.py`: Testar kv_cache, token_cache
    - `tests/test_utils.py`: Testar sampling, speculative_decode
    - `tests/test_vision.py`: Testar patch_merge, vision_encoder
*   **Verification:** `pytest tests/` passa 100%

### Step 24: Validação End-to-End
*   **Goal:** Geração completa funcional
*   **Action:**
    - Carregar modelo completo
    - Gerar texto com prompt simples
    - Validar output coerente
*   **Verification:** Benchmark `benchmark_qwen3_vl_2b.py` passa

### Step 25: Verificação Final
*   **Goal:** Zero imports externos
*   **Action:**
    - Grep por `from plugins.common` em todo código Qwen3-VL-2B
    - Grep por imports de bibliotecas externas (torch, transformers, etc.)
*   **Verification:** Zero resultados

## 4. 🧪 Testing Strategy

*   **Unit Tests:** 
    - Attention: GQA repeat_kv, forward pass com seq_len=1 e seq_len>1
    - MLP: SwiGLU activation, fused vs fallback
    - Norm: RMSNorm normalização correta
    - MRoPE: Posições 1D, 2D, 3D
    - DeepStack: Injeção de features vision
    - KV Cache: Update/get/reset
    - Sampling: Top-K, Top-P, temperature
    - Patch Merge: 256 → 64 patches
*   **Integration Tests:**
    - Decoder layer completa (attention + mlp + norm)
    - Stack de múltiplas layers
    - Vision encoder + patch merge
    - Modelo completo com geração
*   **Performance Tests:**
    - Benchmark TPS (tokens por segundo)
    - Benchmark TTFT (time to first token)
    - Comparação antes/depois migração

## 5. ✅ Success Criteria

*   [ ] Estrutura de diretórios completa criada
*   [ ] Todos 10 arquivos de componentes migrados
*   [ ] Zero imports de `plugins/common/` em `models/qwen3_vl_2b/`
*   [ ] Zero imports de bibliotecas externas (torch, transformers, etc.)
*   [ ] 100% testes unitários passando
*   [ ] 100% testes de integração passando
*   [ ] Geração end-to-end validada (benchmark passa)
*   [ ] Performance equivalente ou superior à versão anterior
*   [ ] Documentação atualizada (README, QUICKSTART)
