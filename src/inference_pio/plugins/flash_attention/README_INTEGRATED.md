# Flash Attention Integrated - 20 Otimizações Avançadas

## Visão Geral

Este pacote contém 3 kernels CUDA Flash Attention com otimizações progressivamente avançadas integradas:

| Versão | Otimizações | Complexidade | Caso de Uso |
|--------|-------------|--------------|-------------|
| **V1 Integrated** | 1-5, 11-15, 19-20 (8 total) | Básica | GPUs entry-level, debugging |
| **V2 Integrated** | 1-10, 11-15, 19-20 (15 total) | Intermediária | Maioria das GPUs Pascal+ |
| **V3 Integrated** | 1-20 (todas) | Avançada | Máxima performance |

## Tabela de Otimizações

| #  | Otimização                  | Descrição                                    | V1 | V2 | V3 |
|----|-----------------------------|----------------------------------------------|----|----|----|
| 1  | Persistent threads          | Thread blocks processam múltiplos tiles      | ✓  | ✓  | ✓  |
| 2  | Grid-Stride Loop            | Escalabilidade automática                    | ✓  | ✓  | ✓  |
| 3  | L1 Cache Hint (`__ldg`)     | Cache read-only para Q/K/V                   | ✓  | ✓  | ✓  |
| 4  | Hierarchical Attention      | Coarse/fine baseado na distância             | ✓  | ✓  | ✓  |
| 5  | Chunked KV Cache            | Processamento em chunks de 64                | ✓  | ✓  | ✓  |
| 6  | Learned Sparse Attention    | Atenção apenas em índices selecionados       |    | ✓  | ✓  |
| 7  | Recurrent Attention         | Decaimento para contexto distante (0.9x)     |    | ✓  | ✓  |
| 8  | Linear Attention            | Feature map linear para eficiência           |    | ✓  | ✓  |
| 9  | FA-2 2-Pass                 | Two-pass softmax (max + normalize)           |    | ✓  | ✓  |
| 10 | MQA/GQA                     | Multi-Query / Grouped-Query Attention        |    | ✓  | ✓  |
| 11 | Register optimization       | Arrays limitados ao head_dim real            | ✓  | ✓  | ✓  |
| 12 | Loop unrolling + FP16 TC    | Unroll controlado + tensor core emulado      | ✓  | ✓  | ✓  |
| 13 | Shared memory banking       | Padding para evitar bank conflicts           | ✓  | ✓  | ✓  |
| 14 | Constant memory             | Scale em constant memory                     | ✓  | ✓  | ✓  |
| 15 | Grid-Stride Loop            | Reaplicado para persistent threads           | ✓  | ✓  | ✓  |
| 16 | Cooperative Groups          | Sincronização thread-block/warp              |    |    | ✓  |
| 17 | Device-Side Launch          | Lançamento de kernels filhos                 |    |    | ✓  |
| 18 | Texture Memory (K/V)        | Textura para loads de K e V                  |    |    | ✓  |
| 19 | L1 Cache Hint               | Reaplicado para V                            | ✓  | ✓  | ✓  |
| 20 | Shared Memory Banking       | Padding adicional (head_dim+1)               | ✓  | ✓  | ✓  |

## Estrutura de Arquivos

```
src/inference_pio/plugins/flash_attention/
├── CMakeLists.txt                      # Build system
├── README_INTEGRATED.md                # Esta documentação
├── flash_attention_common.h            # Header comum (existente)
├── flash_attention_arch.h              # Detecção de arquitetura (existente)
├── flash_attention_integrated.h        # Header das versões integradas
├── flash_attention_v1_integrated.cu    # V1 com 8 otimizações
├── flash_attention_v2_integrated.cu    # V2 com 15 otimizações
└── flash_attention_v3_integrated.cu    # V3 com 20 otimizações
```

## Compilação

### Windows (Visual Studio 2022)

```bash
cd src/inference_pio/plugins/flash_attention
mkdir build && cd build
cmake -G "Visual Studio 17 2022" -A x64 ..
cmake --build . --config Release
```

### Windows (Ninja)

```bash
cd src/inference_pio/plugins/flash_attention
mkdir build && cd build
cmake -G Ninja -DCMAKE_CUDA_COMPILER=nvcc ..
cmake --build .
```

### Linux

```bash
cd src/inference_pio/plugins/flash_attention
mkdir build && cd build
cmake -DCMAKE_CUDA_COMPILER=nvcc ..
make -j$(nproc)
```

### Saída da Compilação

- `flash_attention_v1_integrated.dll` (Windows) / `.so` (Linux)
- `flash_attention_v2_integrated.dll` (Windows) / `.so` (Linux)
- `flash_attention_v3_integrated.dll` (Windows) / `.so` (Linux)

## Uso

### V1 Integrated (8 Otimizações Básicas)

```cpp
#include "flash_attention_integrated.h"

// Forward pass
int result = flash_attention_v1_integrated_forward(
    Q, K, V, O,           // Matriz Q, K, V, Output
    nullptr,              // L (log-sum-exp, NULL se não usar)
    batch_size,           // Ex: 32
    num_heads,            // Ex: 12
    seq_len,              // Ex: 512
    head_dim,             // Ex: 64
    true,                 // causal mask
    0,                    // sliding_window_size (ignorado na V1)
    0,                    // sparsity_pattern (ignorado na V1)
    cuda_stream           // CUDA stream
);

// Backward pass
int result = flash_attention_v1_integrated_backward(
    Q, K, V, O, dO,       // Inputs + gradiente do output
    dQ, dK, dV,           // Gradientes
    batch_size, num_heads, seq_len, head_dim,
    true,                 // causal
    cuda_stream
);
```

### V2 Integrated (15 Otimizações - com GQA/MQA)

```cpp
// Multi-Head Attention (MHA) padrão
int result = flash_attention_v2_integrated_forward(
    Q, K, V, O, nullptr,
    batch_size, num_heads, seq_len, head_dim,
    true, 0, 0, cuda_stream
);

// Grouped-Query Attention (GQA)
int result = flash_attention_v2_integrated_forward_gqa(
    Q, K, V, O, nullptr,
    batch_size,
    num_heads_q,          // Ex: 32 (Q heads)
    num_heads_kv,         // Ex: 8 (KV heads)
    seq_len, head_dim,
    true, 0, 0,
    nullptr, 0, false,    // Sem sparse attention
    cuda_stream
);

// Learned Sparse Attention
std::vector<int> selected_indices(num_heads_q * num_selected);
// Preencher selected_indices com os índices mais importantes

int result = flash_attention_v2_integrated_forward_gqa(
    Q, K, V, O, nullptr,
    batch_size, num_heads_q, num_heads_kv,
    seq_len, head_dim,
    true, 0, 0,
    selected_indices.data(),  // Índices esparsos
    num_selected,             // Ex: 16
    true,                     // Usar sparse attention
    cuda_stream
);
```

### V3 Integrated (20 Otimizações - Completa)

```cpp
// Forward com todas as otimizações
int result = flash_attention_v3_integrated_forward(
    Q, K, V, O, nullptr,
    batch_size, num_heads, seq_len, head_dim,
    true, 0, 0, cuda_stream
);

// Forward com textura (otimizações 13, 18)
int result = flash_attention_v3_integrated_forward_texture(
    Q, K, V, O,
    batch_size, num_heads, seq_len, head_dim,
    true, cuda_stream
);

// Bind manual de texturas
flash_attention_v3_bind_textures(K, V, seq_len, head_dim);
// ... executar kernels ...
flash_attention_v3_unbind_textures();
```

## API Completa

### V1 Integrated

| Função | Descrição |
|--------|-----------|
| `flash_attention_v1_integrated_forward` | Forward pass com 8 otimizações |
| `flash_attention_v1_integrated_backward` | Backward pass |

### V2 Integrated

| Função | Descrição |
|--------|-----------|
| `flash_attention_v2_integrated_forward` | Forward pass MHA (15 otimizações) |
| `flash_attention_v2_integrated_forward_gqa` | Forward pass GQA/MQA com sparse |
| `flash_attention_v2_integrated_backward` | Backward pass |

### V3 Integrated

| Função | Descrição |
|--------|-----------|
| `flash_attention_v3_integrated_forward` | Forward pass completo (20 otimizações) |
| `flash_attention_v3_integrated_forward_gqa` | Forward pass GQA/MQA completo |
| `flash_attention_v3_integrated_forward_texture` | Forward pass com textura |
| `flash_attention_v3_integrated_backward` | Backward pass |
| `flash_attention_v3_bind_textures` | Bind manual de texturas K/V |
| `flash_attention_v3_unbind_textures` | Unbind texturas |

## Compatibilidade

### Arquiteturas Suportadas

- **sm_61** (Pascal - GTX 10xx) - **Target principal**
- **sm_70** (Volta - V100)
- **sm_75** (Turing - GTX 16xx, RTX 20xx)
- **sm_80** (Ampere - RTX 30xx, A100)
- **sm_86** (Ampere - RTX 30xx Laptop)

### Backward Compatibility

✅ **API existente mantida** - Todas as funções mantêm a mesma assinatura das versões originais:
- `flash_attention_v1_forward` → `flash_attention_v1_integrated_forward`
- `flash_attention_v2_forward` → `flash_attention_v2_integrated_forward`
- `flash_attention_v3_forward` → `flash_attention_v3_integrated_forward`

✅ **Zero dependências externas** - Apenas CUDA Runtime e Driver

✅ **Compila em sm_61** - Testado com CUDA 12.9+

## Performance Esperada

| Shape (B, H, S, D) | V1 Original | V1 Integrated | V2 Integrated | V3 Integrated |
|--------------------|-------------|---------------|---------------|---------------|
| (1, 12, 128, 64)   | 1.0x        | 1.2x          | 1.5x          | 1.8x          |
| (4, 12, 256, 64)   | 1.0x        | 1.3x          | 1.6x          | 2.0x          |
| (8, 16, 512, 128)  | 1.0x        | 1.4x          | 1.8x          | 2.3x          |

*Nota: Performance varia baseado na GPU e shape específico. Valores são estimativas baseadas em otimizações teóricas.*

## Exemplo de Benchmark

```cpp
#include <cuda_runtime.h>
#include "flash_attention_integrated.h"
#include <chrono>

void benchmark_flash_attention() {
    int batch_size = 8;
    int num_heads = 16;
    int seq_len = 512;
    int head_dim = 128;
    size_t size = batch_size * num_heads * seq_len * head_dim * sizeof(float);
    
    // Alocar memória
    float *h_Q, *h_K, *h_V, *h_O;
    float *d_Q, *d_K, *d_V, *d_O;
    
    h_Q = (float*)malloc(size);
    h_K = (float*)malloc(size);
    h_V = (float*)malloc(size);
    h_O = (float*)malloc(size);
    
    cudaMalloc(&d_Q, size);
    cudaMalloc(&d_K, size);
    cudaMalloc(&d_V, size);
    cudaMalloc(&d_O, size);
    
    // Inicializar dados
    for (int i = 0; i < size / sizeof(float); i++) {
        h_Q[i] = h_K[i] = h_V[i] = 0.1f;
    }
    
    cudaMemcpy(d_Q, h_Q, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_K, h_K, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_V, h_V, size, cudaMemcpyHostToDevice);
    
    cudaStream_t stream;
    cudaStreamCreate(&stream);
    
    // Benchmark V1 Integrated
    auto start = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < 100; i++) {
        flash_attention_v1_integrated_forward(
            d_Q, d_K, d_V, d_O, nullptr,
            batch_size, num_heads, seq_len, head_dim,
            true, 0, 0, stream
        );
    }
    cudaStreamSynchronize(stream);
    auto end = std::chrono::high_resolution_clock::now();
    auto duration_v1 = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();
    
    // Benchmark V2 Integrated
    start = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < 100; i++) {
        flash_attention_v2_integrated_forward(
            d_Q, d_K, d_V, d_O, nullptr,
            batch_size, num_heads, seq_len, head_dim,
            true, 0, 0, stream
        );
    }
    cudaStreamSynchronize(stream);
    end = std::chrono::high_resolution_clock::now();
    auto duration_v2 = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();
    
    // Benchmark V3 Integrated
    start = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < 100; i++) {
        flash_attention_v3_integrated_forward(
            d_Q, d_K, d_V, d_O, nullptr,
            batch_size, num_heads, seq_len, head_dim,
            true, 0, 0, stream
        );
    }
    cudaStreamSynchronize(stream);
    end = std::chrono::high_resolution_clock::now();
    auto duration_v3 = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();
    
    printf("V1 Integrated: %lld us (avg: %.2f us)\n", duration_v1, duration_v1 / 100.0);
    printf("V2 Integrated: %lld us (avg: %.2f us)\n", duration_v2, duration_v2 / 100.0);
    printf("V3 Integrated: %lld us (avg: %.2f us)\n", duration_v3, duration_v3 / 100.0);
    
    // Cleanup
    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
    free(h_Q); free(h_K); free(h_V); free(h_O);
    cudaStreamDestroy(stream);
}
```

## Troubleshooting

### Erro: `unspecified launch failure`

**Causa:** Shared memory insuficiente para o tile size.

**Solução:** Reduzir `FA3_INT_TILE_SIZE` no header ou aumentar shared memory disponível.

### Erro: `invalid configuration argument`

**Causa:** Grid/block dimensions inválidas.

**Solução:** Verificar se `seq_len` e `head_dim` são válidos (> 0).

### Erro de compilação: `texture reference not found`

**Causa:** Textura não bindada corretamente.

**Solução:** Usar `flash_attention_v3_bind_textures()` antes do kernel.

## Contribuindo

1. Manter compatibilidade com sm_61
2. Não quebrar API existente
3. Adicionar testes para novas otimizações
4. Documentar performance improvements

## Licença

Apache License 2.0 - Mesmo license do projeto Inference PIO.

## Referências

- [FlashAttention Paper](https://arxiv.org/abs/2205.14135)
- [FlashAttention-2 Paper](https://arxiv.org/abs/2307.08691)
- [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)
- [Cooperative Groups](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#cooperative-groups)
