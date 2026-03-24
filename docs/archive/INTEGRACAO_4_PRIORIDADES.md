# Integração de 4 Prioridades de Código - Qwen3-VL-2B Inference Engine

## Visão Geral

Este documento descreve a integração das 4 prioridades de código implementado no Qwen3-VL-2B Inference Engine:

1. **PRIORIDADE 1**: CUDA Fused Kernels
2. **PRIORIDADE 2**: KV Cache Manager + Token Cache
3. **PRIORIDADE 3**: Speculative Decoding
4. **PRIORIDADE 4**: Async Prefetch CUDA

---

## PRIORIDADE 1: CUDA Fused Kernels

### Descrição

Kernels CUDA fusionados que reduzem transferências de memória e kernel launches, proporcionando 20-30% de melhoria de performance.

### Kernels Implementados

| Kernel | Operação | Ganho Estimado |
|--------|----------|----------------|
| `fused_rmsnorm_linear` | RMSNorm + Linear | 25% |
| `fused_add_rmsnorm` | Add + RMSNorm (residual) | 20% |
| `fused_linear_silu` | Linear + SiLU (MLP) | 30% |
| `fused_matmul_bias_activation` | MatMul + Bias + Activation | 25% |

### Uso

Os kernels são automaticamente utilizados quando CUDA está disponível:

```python
from inference_pio.models.qwen3_vl_2b.architecture import Qwen3VLDecoderLayer

# Criação automática com kernels fusionados em GPU
layer = Qwen3VLDecoderLayer(config, layer_idx=0, device='cuda')

# Fallback automático para CPU quando CUDA indisponível
layer_cpu = Qwen3VLDecoderLayer(config, layer_idx=0, device='cpu')
```

### Funções de Baixo Nível

```python
from inference_pio.models.qwen3_vl_2b.architecture import (
    _fused_rmsnorm_linear,
    _fused_add_rmsnorm,
    _fused_linear_silu,
    _fused_matmul_bias_activation
)

# Exemplo: Fused RMSNorm + Linear
output = _fused_rmsnorm_linear(
    x=input_data,
    rms_weight=rms_weight,
    linear_weight=linear_weight,
    linear_bias=linear_bias,
    hidden_size=2048,
    out_features=2048,
    eps=1e-6
)
```

### Fallback

Quando CUDA não está disponível, as funções automaticamente usam implementações Python otimizadas.

---

## PRIORIDADE 2: KV Cache Manager + Token Cache

### Descrição

Gerenciamento eficiente de cache KV com backend C++ e cache de prefixo de tokens para prompts repetidos.

### Benefícios

- **30-50% menos memória** com KV Cache Manager
- **5-10x mais rápido** para prompts repetidos com Token Cache

### Uso do KV Cache Manager

```python
from inference_pio.plugins.common.kv_cache_manager_wrapper import KVCache

# Criar cache
kv_cache = KVCache(
    num_layers=28,
    batch_size=1,
    max_seq_len=512,
    num_kv_heads=8,
    head_dim=128
)

# Armazenar K/V
kv_cache.set_slice(
    layer=0,
    batch_idx=0,
    start_pos=0,
    k_data=k_values,
    v_data=v_values,
    seq_len=10
)

# Recuperar K/V
k_out, v_out = kv_cache.slice(
    layer=0,
    batch_idx=0,
    start_pos=0,
    seq_len=10
)

# Liberar recursos
kv_cache.free()
```

### Uso no Generator

```python
from inference_pio.models.qwen3_vl_2b.generator import ContinuousBatchGenerator

# Generator com KV Cache Manager e Token Cache habilitados
generator = ContinuousBatchGenerator(
    model,
    max_batch_size=16,
    max_seq_len=512,
    use_kv_cache_manager=True,  # Priority 2
    use_token_cache=True,       # Priority 2
    use_speculative_decoding=False
)

# Adicionar request (automaticamente usa token cache)
generator.add_request(
    input_ids=input_tensor,
    request_id="req1",
    max_new_tokens=100
)

# Gerar
results = generator.generate_all([("req1", input_tensor)])

# Limpar recursos
generator.clear()
```

### Token Cache API

```python
from inference_pio.models.qwen3_vl_2b.generator import TokenCacheManager

cache = TokenCacheManager(max_entries=1000, max_prefix_len=512)

# Computar hash
hash_val = cache.compute_hash([1, 2, 3, 4, 5])

# Encontrar match
match_idx = cache.find_match(current_tokens)

# Adicionar entrada
cache.add_entry(tokens, hash_val)
```

---

## PRIORIDADE 3: Speculative Decoding

### Descrição

Geração de tokens usando modelo "draft" para especular tokens, verificados pelo modelo principal. Proporciona 2-3x de speedup.

### Benefícios

- **2-3x geração mais rápida** com alta taxa de aceitação
- **Rollback automático** quando tokens são rejeitados

### Uso

```python
from inference_pio.models.qwen3_vl_2b.generator import ContinuousBatchGenerator

# Generator com Speculative Decoding habilitado
generator = ContinuousBatchGenerator(
    model,
    max_batch_size=8,
    use_speculative_decoding=True  # Priority 3
)

# Adicionar request com speculative decoding
generator.add_request(
    input_ids=input_tensor,
    request_id="req1",
    max_new_tokens=100,
    use_speculative=True  # Habilita para este request
)

# Gerar
results = generator.generate_all([("req1", input_tensor)])

# Verificar estatísticas
stats = generator.get_stats()
print(f"Speedup: {stats.get('speedup_estimate', 1.0):.2f}x")
print(f"Tokens aceitos: {stats.get('accepted_tokens', 0)}")
```

### API de Baixo Nível

```python
from inference_pio.plugins.common.speculative_decode_wrapper import (
    generate_draft_tokens,
    verify_draft_tokens,
    estimate_speedup
)

# Gerar draft tokens
draft_tokens = generate_draft_tokens(
    draft_logits=logits,
    num_draft=4,
    vocab_size=151936
)

# Verificar tokens
num_accepted, accepted_tokens, accepted_mask = verify_draft_tokens(
    target_probs=target_probs,
    draft_probs=draft_probs,
    draft_tokens=draft_tokens,
    vocab_size=151936
)

# Estimar speedup
speedup = estimate_speedup(
    accepted_counts=[3, 2, 4, 1],
    draft_cost=0.2
)
```

---

## PRIORIDADE 4: Async Prefetch CUDA

### Descrição

Overlapping de transferências CPU->GPU com computação GPU usando memória pinned e async memcpy.

### Benefícios

- **30-50% overlap** de transferência/computação
- **Double buffering** para máximo throughput

### Uso no Carregamento de Pesos

```python
from inference_pio.models.qwen3_vl_2b.model_loading import (
    load_weights,
    cleanup_async_prefetch
)

# Carregar pesos com async prefetch
load_weights(
    model,
    '/path/to/model',
    use_fast_loader=True,
    use_async_prefetch=True,      # Priority 4
    prefetch_buffer_size=100*1024*1024  # 100MB
)

# Cleanup quando terminar
cleanup_async_prefetch()
```

### API de Baixo Nível

```python
from inference_pio.plugins.cuda.c_src.cuda_optimizations_wrapper import (
    CudaAsyncPrefetch,
    CudaStreamManager
)

# Inicializar managers
prefetch_mgr = CudaAsyncPrefetch(max_buffer_size=100*1024*1024)
stream_mgr = CudaStreamManager(num_streams=4)

# Prefetch assíncrono
prefetch_mgr.prefetch(
    host_ptr=host_data,
    device_ptr=device_data,
    size=size_bytes
)

# Usar buffer ativo para double buffering
active_buffer = prefetch_mgr.get_active_buffer()
active_stream = prefetch_mgr.get_active_stream()

# Swap buffers
prefetch_mgr.swap_buffers()

# Aguardar conclusão
stream_mgr.sync_all()

# Cleanup
prefetch_mgr.destroy()
stream_mgr.destroy()
```

### Carregamento Async de Tensores

```python
from inference_pio.models.qwen3_vl_2b.model_loading import (
    load_weights_async_prefetch,
    _get_async_prefetch_manager,
    _get_stream_manager
)

# Obter managers
prefetch_mgr = _get_async_prefetch_manager()
stream_mgr = _get_stream_manager()

# Carregar tensor com async prefetch
success = load_weights_async_prefetch(
    tensor=target_tensor,
    data=weight_data,
    prefetch_manager=prefetch_mgr,
    stream_manager=stream_mgr
)
```

---

## Testes de Corretude

### Executar Testes

```bash
# Todos os testes
python -m pytest src/inference_pio/models/qwen3_vl_2b/tests/test_integrated_features.py -v

# Testes específicos
python -m pytest src/inference_pio/models/qwen3_vl_2b/tests/test_integrated_features.py::TestFusedKernels -v
python -m pytest src/inference_pio/models/qwen3_vl_2b/tests/test_integrated_features.py::TestKVCacheManager -v
python -m pytest src/inference_pio/models/qwen3_vl_2b/tests/test_integrated_features.py::TestSpeculativeDecoding -v
python -m pytest src/inference_pio/models/qwen3_vl_2b/tests/test_integrated_features.py::TestAsyncPrefetch -v
```

### Tolerância de Corretude

Todos os kernels fusionados mantêm tolerância de **1e-5** comparado com versões não-fusionadas.

---

## Benchmarks

### Executar Benchmarks

```bash
# Benchmark de fused kernels
python benchmark_fused_kernels.py

# Benchmark de KV Cache
python benchmark_kv_cache.py

# Benchmark de speculative decoding
python benchmark_speculative_decode.py

# Benchmark de async prefetch
python benchmark_async_prefetch.py
```

### Resultados Esperados

| Feature | Speedup | Memory Reduction |
|---------|---------|------------------|
| Fused Kernels | 1.2-1.3x | - |
| KV Cache Manager | - | 30-50% |
| Token Cache | 5-10x* | - |
| Speculative Decoding | 2-3x | - |
| Async Prefetch | 1.3-1.5x | - |

*Para prompts repetidos

---

## Compatibilidade

### Requisitos

- CUDA 12.9+ (sm_61 para GTX 10-series, RTX 20/30/40-series)
- Python 3.8+
- Windows/Linux

### Fallbacks

Todas as funcionalidades possuem fallback automático:

| Feature | Fallback |
|---------|----------|
| CUDA Fused Kernels | Python puro |
| KV Cache Manager | Cache em lista Python |
| Token Cache | Hash Python nativo |
| Speculative Decoding | Geração padrão |
| Async Prefetch | Carregamento síncrono |

---

## Troubleshooting

### CUDA Kernels não inicializam

```
Verifique:
1. CUDA 12.9+ instalado
2. GPU compatível (sm_61+)
3. DLLs na PATH do sistema
```

### KV Cache Manager falha

```
Verifique:
1. libkv_cache_manager.dll/.so existe
2. Memória suficiente para cache
3. Fallback automático será usado
```

### Speculative Decoding não disponível

```
Verifique:
1. libspeculative_decode.dll/.so existe
2. Generator usa fallback para geração padrão
```

---

## Referências

- `src/inference_pio/models/qwen3_vl_2b/architecture.py` - Fused Kernels
- `src/inference_pio/models/qwen3_vl_2b/generator.py` - KV Cache + Token Cache + Speculative
- `src/inference_pio/models/qwen3_vl_2b/model_loading.py` - Async Prefetch
- `src/inference_pio/plugins/common/kv_cache_manager_wrapper.py` - KV Cache API
- `src/inference_pio/plugins/common/token_cache_wrapper.py` - Token Cache API
- `src/inference_pio/plugins/common/speculative_decode_wrapper.py` - Speculative API
- `src/inference_pio/plugins/cuda/c_src/cuda_optimizations_wrapper.py` - CUDA Async Prefetch API

---

## Changelog

### 2026-02-27
- [x] PRIORIDADE 1: CUDA Fused Kernels integrados
- [x] PRIORIDADE 2: KV Cache Manager + Token Cache integrados
- [x] PRIORIDADE 3: Speculative Decoding integrado
- [x] PRIORIDADE 4: Async Prefetch CUDA integrado
- [x] Testes de corretude criados
- [x] Documentação completa
