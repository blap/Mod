# Implementation Plan - Plugin CUDA Autocontido TDD

## 1. 🔍 Analysis & Context

*   **Objective:** Criar plugin CUDA completamente autocontido seguindo TDD rigoroso, com zero dependências de `common/`, `models/`, ou outros plugins.
*   **Affected Files:** 
    - Criar: `plugins/cuda/plugin.py`, `plugins/cuda/layers/*`, `plugins/cuda/utils/*`, `plugins/cuda/tests/*`
    - Mover: `plugins/cuda/*.cu` → `plugins/cuda/kernels/*`
    - Mover: `plugins/cuda/native_src/*.py` → `plugins/cuda/utils/*`
    - Mover: `plugins/cuda/*.dll` → `plugins/cuda/lib/`
    - Refatorar: `plugins/cuda/base.py` → `plugins/cuda/plugin.py`
*   **Key Dependencies:** 
    - `core/engine/backend.py` (Tensor, Module, CTensor)
    - `plugins/base/interface.py` (IPlugin)
    - `plugins/base/gpu_interface.py` (GPUHardwareInterface)
    - CUDA Toolkit 11.0+
*   **Risks/Unknowns:**
    - GPU NVIDIA pode não estar disponível no ambiente de teste
    - DLLs podem não compilar sem CUDA Toolkit instalado
    - Kernels CUDA podem requerer ajustes de compute capability
    - Memory leaks podem ser difíceis de detectar

## 2. 📋 Checklist

- [ ] 1. Analisar código CUDA existente e identificar imports proibidos
- [ ] 2. Criar estrutura de diretórios (`layers/`, `kernels/`, `utils/`, `lib/`, `tests/`)
- [ ] 3. Criar testes TDD (`test_cuda_plugin.py`, `test_cuda_kernels.py`, `test_cuda_memory.py`)
- [ ] 4. Rodar testes (devem falhar - esperado no TDD)
- [ ] 5. Implementar `plugin.py` para fazer `test_cuda_plugin.py` passar
- [ ] 6. Mover/refatorar kernels CUDA para `kernels/`
- [ ] 7. Mover/refatorar wrappers para `utils/`
- [ ] 8. Compilar DLLs CUDA
- [ ] 9. Rodar testes novamente (devem passar)
- [ ] 10. Implementar camadas (`layers/mlp.py`, `layers/attention.py`, `layers/norm.py`)
- [ ] 11. Implementar memory manager (`utils/memory_manager.py`)
- [ ] 12. Validar zero imports proibidos
- [ ] 13. Rodar benchmarks de performance
- [ ] 14. Verificar cobertura de testes (>80%)
- [ ] 15. Documentar código e criar README
- [ ] 16. Commit final

## 3. 📝 Step-by-Step Implementation Details

### Step 1: Analisar Código Existente
*   **Goal:** Identificar todo código CUDA existente e imports proibidos
*   **Action:**
    *   Ler `plugins/cuda/base.py` e listar todos os imports
    *   Ler `plugins/cuda/native_src/custom_wrappers.py` e identificar dependências
    *   Ler `plugins/cuda/native_src/cuda_optimizations_wrapper.py` e identificar dependências
    *   Listar todos os arquivos `.cu` e seus exports
    *   Identificar DLLs já compiladas
*   **Verification:** Lista completa de arquivos e imports proibidos

### Step 2: Criar Estrutura de Diretórios
*   **Goal:** Organizar estrutura autocontida
*   **Action:**
    *   Criar `plugins/cuda/layers/` com `__init__.py`
    *   Criar `plugins/cuda/kernels/` com `__init__.py`
    *   Criar `plugins/cuda/utils/` com `__init__.py`
    *   Criar `plugins/cuda/lib/` (vazio, para DLLs)
    *   Criar `plugins/cuda/tests/` com `__init__.py` (já existe)
*   **Verification:** `tree plugins/cuda/` mostra estrutura correta

### Step 3: Criar Testes TDD
*   **Goal:** Criar bateria completa de testes antes da implementação
*   **Action:**
    *   Criar `tests/test_cuda_plugin.py` com testes para:
        - `test_initialize_success` - inicializa com GPU
        - `test_initialize_no_gpu` - fallback CPU quando sem GPU
        - `test_get_device_info` - retorna info correta
        - `test_create_mlp_layer` - cria camada MLP
        - `test_create_attention_layer` - cria camada attention
        - `test_create_norm_layer` - cria camada RMSNorm
        - `test_cleanup` - libera recursos corretamente
        - `test_memory_allocation` - aloca memória GPU
        - `test_memory_free` - libera memória GPU
    
    *   Criar `tests/test_cuda_kernels.py` com testes para:
        - `test_cuda_matmul` - multiplicação correta (comparar com CPU)
        - `test_cuda_matmul_shapes` - shapes corretos
        - `test_cuda_attention` - attention correto
        - `test_cuda_flash_attention` - flash attention = attention normal
        - `test_cuda_rms_norm` - normalização correta
        - `test_cuda_swiglu` - ativação correta
        - `test_cuda_softmax` - softmax correto
        - `test_kernels_edge_cases` - shapes estranhos, valores extremos
    
    *   Criar `tests/test_cuda_memory.py` com testes para:
        - `test_stream_manager_init` - inicializa streams
        - `test_stream_manager_sync` - sincronização funciona
        - `test_memory_pool_alloc` - aloca do pool
        - `test_memory_pool_reuse` - reusa tensors
        - `test_memory_leak` - sem vazamento (alocar/liberar N vezes)
        - `test_async_prefetch` - prefetch assíncrono funciona

*   **Verification:** `pytest plugins/cuda/tests/ -v` roda todos testes (falham - esperado)

### Step 4: Implementar Plugin Base
*   **Goal:** Fazer `test_cuda_plugin.py` passar
*   **Action:**
    *   Criar `plugins/cuda/plugin.py` implementando:
        - `CUDAPlugin` herdando de `GPUHardwareInterface`
        - `__init__()` - inicializa estado
        - `initialize()` - detecta GPU, carrega DLLs
        - `cleanup()` - libera recursos
        - `get_device_info()` - retorna dict com info GPU
        - `allocate()` - aloca memória GPU
        - `free()` - libera memória GPU
        - `memcpy_h2d()` - copia host→device
        - `memcpy_d2h()` - copia device→host
        - `synchronize()` - sincroniza CUDA
        - `matmul()` - chama kernel CUDA
        - `create_mlp_layer()` - factory method
        - `create_attention_layer()` - factory method
        - `create_norm_layer()` - factory method
    
    *   Criar `plugins/cuda/utils/cuda_features.py`:
        - `detect_gpu()` - detecta GPU NVIDIA
        - `get_vram_free()` - retorna VRAM livre em MB
        - `get_compute_capability()` - retorna (major, minor)
        - `is_cuda_available()` - True se CUDA disponível
    
    *   Criar `plugins/cuda/utils/dll_loader.py`:
        - `load_cuda_dll(name)` - carrega DLL pelo nome
        - `unload_cuda_dll(name)` - descarrega DLL
        - `load_all_dlls()` - carrega todas DLLs do plugin

*   **Verification:** `pytest plugins/cuda/tests/test_cuda_plugin.py -v` passa

### Step 5: Mover Kernels CUDA
*   **Goal:** Organizar kernels em diretório autocontido
*   **Action:**
    *   Copiar `cuda_matmul.cu` → `kernels/matmul.cu`
    *   Copiar `cuda_attention.cu` + `flash_attention*.cu` → `kernels/attention.cu` (fundir)
    *   Copiar `cuda_norm.cu` → `kernels/norm.cu`
    *   Copiar `cuda_softmax.cu` → `kernels/softmax.cu`
    *   Copiar `cuda_fused_kernels.cu` → `kernels/swiglu.cu`
    *   Atualizar includes em todos arquivos `.cu` para usar caminhos relativos corretos
    *   Criar `kernels/__init__.py` exportando funções

*   **Verification:** Arquivos `.cu` compilam sem erros de include

### Step 6: Mover Wrappers Python
*   **Goal:** Organizar wrappers em módulo autocontido
*   **Action:**
    *   Copiar `native_src/custom_wrappers.py` → `utils/wrappers.py`
    *   Copiar `native_src/cuda_optimizations_wrapper.py` → `utils/memory_manager.py`
    *   Refatorar imports em todos wrappers para usar caminhos relativos
    *   Remover dependências de `common/` ou outros plugins
    *   Criar `utils/__init__.py` exportando classes principais

*   **Verification:** `from plugins.cuda.utils import *` funciona sem imports proibidos

### Step 7: Compilar DLLs
*   **Goal:** Compilar todos kernels CUDA em DLLs
*   **Action:**
    *   Usar script de build existente ou criar novo `build_cuda_kernels.py`
    *   Compilar `kernels/matmul.cu` → `lib/libcuda_matmul.dll`
    *   Compilar `kernels/attention.cu` → `lib/libcuda_attention.dll`
    *   Compilar `kernels/norm.cu` → `lib/libcuda_norm.dll`
    *   Compilar `kernels/softmax.cu` → `lib/libcuda_softmax.dll`
    *   Compilar `kernels/swiglu.cu` → `lib/libcuda_swiglu.dll`
    *   Compilar `utils/memory_manager.cu` → `lib/libcuda_optimizations.dll`
    *   Validar todas DLLs carregam corretamente

*   **Verification:** DLLs existem em `plugins/cuda/lib/` e carregam sem erro

### Step 8: Implementar Camadas
*   **Goal:** Fazer testes de camadas passarem
*   **Action:**
    *   Criar `layers/mlp.py` com `CUDAMlpLayer`:
        - `__init__(hidden_size, intermediate_size, activation)`
        - `forward(x)` - forward pass usando CUDA kernels
        - `load_weights(weights)` - carregar pesos do modelo
    
    *   Criar `layers/attention.py` com `CUDAAttentionLayer`:
        - `__init__(hidden_size, num_heads, head_dim, use_flash_attention)`
        - `forward(x, mask=None)` - forward pass com flash attention opcional
        - `load_weights(weights)` - carregar pesos QKV, output
    
    *   Criar `layers/norm.py` com `CUDARMSNorm`:
        - `__init__(hidden_size, eps)`
        - `forward(x)` - RMSNorm forward pass
        - `load_weights(weight)` - carregar peso de escala

*   **Verification:** `pytest plugins/cuda/tests/test_cuda_plugin.py::test_create_mlp_layer` passa

### Step 9: Implementar Memory Manager
*   **Goal:** Fazer testes de memória passarem
*   **Action:**
    *   Refatorar `utils/memory_manager.py` com:
        - `CudaStreamManager(num_streams=4)`:
            - `get_stream(idx)` - retorna stream
            - `sync_stream(idx)` - sincroniza stream
            - `sync_all()` - sincroniza todos streams
        - `CudaMemoryPool(max_size_mb=1024)`:
            - `allocate(size_bytes)` - aloca do pool
            - `free(ptr)` - devolve ao pool
            - `get_stats()` - retorna estatísticas de uso
        - `CudaAsyncPrefetch(buffer_size_mb=64)`:
            - `prefetch(data, stream)` - faz prefetch assíncrono
            - `wait()` - espera prefetch completar

*   **Verification:** `pytest plugins/cuda/tests/test_cuda_memory.py -v` passa

### Step 10: Validar Autocontenção
*   **Goal:** Zero imports proibidos
*   **Action:**
    *   Criar script `validate_autocontained.py`:
        - Varre todos arquivos `.py` em `plugins/cuda/`
        - Busca imports de `common/`, `models/`, `plugins/cpu/`, `plugins/opencl/`
        - Reporta violações
    *   Rodar script e corrigir quaisquer violações
    *   Validar apenas imports permitidos:
        - `core.engine.backend`
        - `plugins.base.interface`
        - `plugins.base.gpu_interface`
        - Python stdlib
        - Próprio plugin (`plugins.cuda.*`)

*   **Verification:** Script reporta zero violações

### Step 11: Rodar Benchmarks
*   **Goal:** Validar speedup 2-3x vs CPU
*   **Action:**
    *   Criar `benchmarks/benchmark_cuda_vs_cpu.py`:
        - Benchmark matmul: CPU vs CUDA (vários sizes)
        - Benchmark attention: CPU vs CUDA vs Flash Attention
        - Benchmark RMSNorm: CPU vs CUDA
        - Reportar speedup para cada caso
    *   Rodar benchmarks e coletar resultados
    *   Comparar com meta (2-3x speedup)

*   **Verification:** Benchmarks mostram speedup >= 2x para matrizes grandes

### Step 12: Verificar Cobertura
*   **Goal:** >80% código coberto por testes
*   **Action:**
    *   Rodar `pytest plugins/cuda/tests/ --cov=plugins/cuda --cov-report=html`
    *   Abrir `htmlcov/index.html` e verificar cobertura
    *   Identificar arquivos com cobertura < 80%
    *   Criar testes adicionais para cobrir lacunas
    *   Re-rodar até cobertura >= 80%

*   **Verification:** Cobertura total >= 80%

### Step 13: Documentar
*   **Goal:** Código bem documentado
*   **Action:**
    *   Adicionar docstrings em todas classes e métodos públicos
    *   Adicionar comentários em kernels CUDA críticos
    *   Criar `plugins/cuda/README.md` com:
        - Visão geral do plugin
        - Instalação e build
        - Exemplos de uso
        - API reference
    *   Atualizar `tasks/0002-prd-plugin-cuda-autocontido.md` com status final

*   **Verification:** Documentação completa e clara

## 4. 🧪 Testing Strategy

### Unit Tests
- **Plugin Tests:** Testar inicialização, cleanup, device info, factory methods
- **Kernel Tests:** Testar cada kernel CUDA individualmente (matmul, attention, norm, etc.)
- **Memory Tests:** Testar streams, memory pool, async prefetch
- **Edge Cases:** Shapes estranhos, valores extremos, GPU indisponível

### Integration Tests
- **Layer Tests:** Testar camadas completas (MLP, Attention, Norm)
- **End-to-End:** Testar fluxo completo de inferência com plugin CUDA

### Performance Tests
- **Benchmarks:** Comparar CUDA vs CPU para vários tamanhos de entrada
- **Memory Leaks:** Alocar/liberar N vezes e verificar memória constante
- **Stream Concurrency:** Validar operações assíncronas em streams múltiplos

### Manual Verification
- **GPU Detection:** Validar info GPU correta (VRAM, compute capability)
- **DLL Loading:** Validar todas DLLs carregam sem erro
- **Fallback CPU:** Desabilitar GPU e validar fallback funciona

## 5. ✅ Success Criteria

### Funcionais
- [ ] ✅ `CUDAPlugin.initialize()` detecta GPU e carrega DLLs corretamente
- [ ] ✅ `CUDAPlugin.get_device_info()` retorna informações precisas da GPU
- [ ] ✅ `CUDAPlugin.create_mlp_layer()` cria camada MLP funcional
- [ ] ✅ `CUDAPlugin.create_attention_layer()` cria camada com flash attention
- [ ] ✅ `CUDAPlugin.create_norm_layer()` cria camada RMSNorm funcional
- [ ] ✅ `CUDAPlugin.cleanup()` libera todos recursos GPU
- [ ] ✅ Fallback CPU funciona quando GPU indisponível

### Kernels
- [ ] ✅ `cuda_matmul` produz resultados corretos (erro < 1e-5 vs CPU)
- [ ] ✅ `cuda_attention` produz resultados corretos
- [ ] ✅ `cuda_flash_attention` = `cuda_attention` (resultado idêntico)
- [ ] ✅ `cuda_rms_norm` produz resultados corretos
- [ ] ✅ `cuda_swiglu` produz resultados corretos
- [ ] ✅ `cuda_softmax` produz resultados corretos

### Memory
- [ ] ✅ `CudaStreamManager` gerencia streams corretamente
- [ ] ✅ `CudaMemoryPool` aloca e reusa memória eficientemente
- [ ] ✅ `CudaAsyncPrefetch` funciona assincronamente
- [ ] ✅ Zero vazamentos de memória após N iterações

### Qualidade
- [ ] ✅ 100% testes passando
- [ ] ✅ Cobertura >= 80%
- [ ] ✅ Zero imports de `common/`, `models/`, ou outros plugins
- [ ] ✅ Speedup >= 2x vs CPU para matrizes grandes
- [ ] ✅ Código documentado com docstrings
- [ ] ✅ Logs informativos para debugging

### Build
- [ ] ✅ Todas DLLs compilam sem erro
- [ ] ✅ DLLs carregam corretamente em Windows e Linux
- [ ] ✅ Scripts de build funcionam em ambos plataformas

## 6. 📊 Métricas e Validação

### Validação Automática
```bash
# Rodar todos testes
pytest plugins/cuda/tests/ -v --tb=short

# Verificar cobertura
pytest plugins/cuda/tests/ --cov=plugins/cuda --cov-report=html

# Validar autocontenção
python scripts/validate_cuda_autocontained.py

# Rodar benchmarks
python plugins/cuda/benchmarks/benchmark_cuda_vs_cpu.py
```

### Validação Manual
- Inspecionar `htmlcov/index.html` para cobertura
- Verificar logs de build de DLLs
- Testar em máquina com e sem GPU NVIDIA

## 7. 🔄 Iteração e Correção

### Se Testes Falharem
1. **Identificar causa raiz:** Ler erro detalhadamente
2. **Corrigir imediatamente:** Não prosseguir até teste passar
3. **Re-rodar testes:** Validar correção funcionou
4. **Documentar issue:** Anotar problema e solução no PRD

### Se Performance Insuficiente
1. **Profile kernels:** Usar `nvprof` ou Nsight para identificar bottlenecks
2. **Otimizar iterativamente:** Ajustar block size, shared memory, etc.
3. **Re-benchmark:** Validar melhoria
4. **Documentar otimizações:** Anotar no README

### Se Imports Proibidos Encontrados
1. **Identificar origem:** Qual arquivo está importando
2. **Refatorar:** Mover código ou criar alternativa local
3. **Re-validar:** Rodar script de validação novamente
4. **Prevenir:** Adicionar teste que falha se import proibido existir

## 8. 📝 Notas de Implementação

### Convenções de Código
- Seguir PEP 8 para Python
- Usar type hints em todas funções
- Docstrings no formato Google style
- Logs usando módulo `logging` padrão

### Kernels CUDA
- Usar `extern "C"` para exports C
- Incluir `cuda_runtime.h` e headers necessários
- Usar macros `ATTN_EXPORT`, `MATMUL_EXPORT` para DLL export
- Error checking com `cudaGetLastError()` após cada kernel

### Gerenciamento de Erros
- Try-except em wrappers Python
- Retornar códigos de erro em funções C
- Logar erros com nível apropriado (INFO, WARNING, ERROR)
- Fallback automático quando possível

### Compatibilidade
- Suportar Windows (DLL) e Linux (.so)
- Suportar CUDA 11.0+ (compute capability >= 5.0)
- Fallback Python quando CUDA indisponível
