# Flash Attention - Otimizações 16-20 (Sincronização e Memória)

## Visão Geral

Este pacote implementa **5 otimizações avançadas de sincronização e memória** para Flash Attention V1/V2/V3, otimizadas para arquitetura **Pascal (sm_61)**.

## Otimizações Implementadas

### 16. Cooperative Groups - API Moderna de Sincronização

**Conceito:** Usa a API moderna Cooperative Groups do CUDA para sincronização mais flexível e expressiva que `__syncthreads()`.

**Vantagens:**
- Sincronização em nível de thread block, warp, ou grupos customizados
- Melhor controle de barreiras
- Suporte a grid-wide synchronization
- Código mais legível e manutenível

**Implementação:**
```cuda
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

__global__ void flash_attention_cooperative_kernel(...) {
    cg::thread_block g = cg::this_thread_block();
    cg::thread_block_tile<32> tile = cg::tiled_partition<32>(g);
    
    // Sincronização explícita
    cg::sync(g);  // Mais flexível que __syncthreads()
}
```

**API:**
```c
int flash_attention_cooperative_forward(
    const float* Q, const float* K, const float* V, float* O,
    int batch_size, int num_heads, int seq_len, int head_dim,
    bool causal, cudaStream_t stream
);
```

---

### 17. Device-Side Launch - Kernels Lançam Kernels

**Conceito:** Kernels device-side lançam child kernels dinamicamente, permitindo paralelismo fino e melhor utilização da GPU.

**Vantagens:**
- Reduz overhead de launch do host
- Permite paralelismo dinâmico
- Melhor para workloads irregulares
- Reduz sincronização host-device

**Implementação:**
```cuda
__global__ void child_kernel(...) {
    // Processa um batch
}

__global__ void parent_kernel(...) {
    int batch_idx = blockIdx.x;
    // Device-side launch
    child_kernel<<<grid, block>>>(batch_idx, ...);
}
```

**API:**
```c
int flash_attention_device_launch_forward(
    const float* Q, const float* K, const float* V, float* O,
    int batch_size, int num_heads, int seq_len, int head_dim,
    bool causal, cudaStream_t stream
);
```

**Requisitos:**
- Compute capability 3.5+ (suportado em sm_61)
- `-rdc=true` flag de compilação

---

### 18. Peer-to-Peer Memory Copy - GPU-Direct P2P

**Conceito:** Usa GPU-Direct P2P para copiar dados diretamente entre GPUs sem passar pela memória do host.

**Vantagens:**
- Reduz latência de transferência inter-GPU
- Bypass da memória do host
- Melhor para multi-GPU training/inference
- Reduz pressão no PCIe bandwidth

**Implementação:**
```cuda
// Habilita P2P access
cudaDeviceEnablePeerAccess(src_device, 0);

// Copy direto entre GPUs
cudaMemcpyPeerAsync(dst, dst_device, src, src_device, size, stream);
```

**API:**
```c
int flash_attention_p2p_forward(
    const float* Q, const float* K, const float* V, float* O,
    int batch_size, int num_heads, int seq_len, int head_dim,
    bool causal, int src_device, int dst_device, cudaStream_t stream
);
```

**Fallback:** Single-GPU automaticamente se P2P não disponível.

---

### 19. L1 Cache Hint (`__ldg`) - Read-Only Cache

**Conceito:** Usa `__ldg()` intrinsic para dar hint ao compilador que os dados são read-only e devem ser cached em L1/L2.

**Vantagens:**
- Melhor utilização de cache hierarchy
- Reduz traffic de memória global
- Especialmente útil para K/V (read-many)
- Zero overhead de runtime

**Implementação:**
```cuda
__global__ void flash_attention_ldg_kernel(...) {
    for (int kv = 0; kv < seq_len; kv++) {
        // __ldg() dá hint que K é read-only
        float k_val = __ldg(&K[base_offset + kv * head_dim + d]);
        score += Q_vec[d] * k_val;
        
        // __ldg() dá hint que V é read-only
        float v_val = __ldg(&V[base_offset + kv * head_dim + d]);
        O_acc[d] += exp_score * v_val;
    }
}
```

**API:**
```c
int flash_attention_ldg_forward(
    const float* Q, const float* K, const float* V, float* O,
    int batch_size, int num_heads, int seq_len, int head_dim,
    bool causal, cudaStream_t stream
);
```

---

### 20. Shared Memory Banking Otimizado - Padding Anti-Conflicts

**Conceito:** Usa padding estratégico para evitar bank conflicts na shared memory da arquitetura Pascal (32 banks).

**Vantagens:**
- Elimina bank conflicts de 32-way
- Melhor throughput de shared memory
- Especialmente importante para tile sizes múltiplos de 32
- Zero overhead de compute

**Implementação:**
```cuda
__global__ void flash_attention_smem_banked_kernel(...) {
    // Padding para evitar bank conflicts
    int stride = tile_size + 1;  // +1 padding
    
    extern __shared__ float smem[];
    float* Q_tile = smem;
    float* K_tile = Q_tile + tile_size * stride;  // Stride padded
    float* V_tile = K_tile + tile_size * stride;
    float* O_acc = V_tile + tile_size * stride;
    
    // Acesso com stride padded evita conflicts
    Q_tile[ty * stride + tx] = Q[base_offset + ...];
}
```

**API:**
```c
int flash_attention_smem_banked_forward(
    const float* Q, const float* K, const float* V, float* O,
    int batch_size, int num_heads, int seq_len, int head_dim,
    bool causal, cudaStream_t stream
);
```

---

## Build

### Pré-requisitos

- CUDA Toolkit 12.9+
- GPU com compute capability 6.1+ (Pascal ou superior)
- Visual Studio 2019+ (Windows) ou GCC 7+ (Linux)

### Windows

```batch
cd tests\test_flash_attention_all_versions
build_optimizations_16_20.bat
```

### Linux

```bash
cd tests/test_flash_attention_all_versions
nvcc -arch=sm_61 -rdc=true -shared -o libflash_attention_sync_memory.so \
    ../../src/inference_pio/plugins/flash_attention/flash_attention_sync_memory.cu

nvcc -arch=sm_61 -rdc=true -o test_optimizations_16_20 \
    test_optimizations_16_20.cu -L. -lflash_attention_sync_memory

./test_optimizations_16_20
```

### Flags de Compilação

| Flag | Descrição |
|------|-----------|
| `-arch=sm_61` | Arquitetura Pascal |
| `-rdc=true` | Relocatable device code (para device-side launch) |
| `-shared` | Compilar como DLL/shared library |
| `-Xcompiler -MD` | Multi-threaded DLL runtime (Windows) |

---

## Uso

### API Unificada

Use o dispatcher unificado para selecionar a otimização:

```c
int flash_attention_sync_memory_optimized_forward(
    const float* Q, const float* K, const float* V, float* O,
    int batch_size, int num_heads, int seq_len, int head_dim,
    bool causal, int optimization_id,  // 16-20
    cudaStream_t stream
);
```

**IDs de Otimização:**
- `16` - Cooperative Groups
- `17` - Device-Side Launch
- `18` - P2P Memory Copy
- `19` - L1 Cache Hint
- `20` - Shared Memory Banking

### Exemplo

```c
// Inicializa
float *Q, *K, *V, *O;
cudaMalloc(&Q, size);
cudaMalloc(&K, size);
cudaMalloc(&V, size);
cudaMalloc(&O, size);

// Executa com Cooperative Groups
int result = flash_attention_sync_memory_optimized_forward(
    Q, K, V, O,
    batch_size, num_heads, seq_len, head_dim,
    false,  // causal
    16,     // optimization_id
    0       // stream
);

// Verifica erro
if (result != 0) {
    fprintf(stderr, "Erro na execução\n");
}
```

---

## Testes

### Executar Testes Unitários

```batch
build_optimizations_16_20.bat
```

### Estrutura de Testes

| Teste | Descrição |
|-------|-----------|
| `test_cooperative_groups_basic` | Básico Cooperative Groups |
| `test_cooperative_groups_causal` | Causal mask |
| `test_cooperative_groups_large_tile` | Tile grande |
| `test_device_launch_basic` | Básico Device-Side Launch |
| `test_device_launch_multiple_batches` | Múltiplos batches |
| `test_p2p_single_gpu` | Single GPU fallback |
| `test_p2p_null_pointers` | Validação NULL pointers |
| `test_ldg_basic` | Básico L1 Cache Hint |
| `test_ldg_causal` | Causal mask |
| `test_ldg_read_only_cache` | Read-only cache path |
| `test_smem_banked_basic` | Básico Shared Memory Banking |
| `test_smem_banked_padding` | Padding anti-conflicts |
| `test_smem_banked_large_seq` | Sequência longa |
| `test_unified_dispatcher` | Todas otimizações |
| `test_unified_dispatcher_invalid_id` | Validação ID inválido |

### Validação

Os testes comparam a saída de cada otimização com uma referência naive implementada em CPU, usando tolerância de `1e-3` para erro relativo.

---

## Performance

### Guia de Seleção

| Otimização | Melhor Caso | Overhead |
|------------|-------------|----------|
| 16. Cooperative Groups | Código mais limpo | Zero |
| 17. Device-Side Launch | Multi-batch irregular | Baixo |
| 18. P2P Memory Copy | Multi-GPU | Zero (single-GPU) |
| 19. L1 Cache Hint | K/V read-many | Zero |
| 20. Shared Memory Banking | Tile sizes múltiplos de 32 | Zero |

### Recomendações

- **Single-GPU inference:** Use #19 (L1 Cache Hint) + #20 (Shared Memory Banking)
- **Multi-GPU training:** Use #18 (P2P Memory Copy)
- **Workloads irregulares:** Use #17 (Device-Side Launch)
- **Código manutenível:** Use #16 (Cooperative Groups)

---

## Arquitetura

### Estrutura de Arquivos

```
src/inference_pio/plugins/flash_attention/
├── flash_attention_sync_memory.cu    # Implementação
└── flash_attention_common.h          # Header comum

tests/test_flash_attention_all_versions/
├── test_optimizations_16_20.cu       # Testes unitários
├── build_optimizations_16_20.bat     # Script de build
└── README_OPTIMIZATIONS_16_20.md     # Esta documentação
```

### Dependências

- **CUDA Runtime** (`cuda_runtime.h`)
- **CUDA FP16** (`cuda_fp16.h`)
- **Cooperative Groups** (`cooperative_groups.h`)

**Sem dependências externas** (numpy, torch, cuBLAS, etc.)

---

## Troubleshooting

### Erro: `unspecified launch failure`

**Causa:** Shared memory insuficiente.

**Solução:** Reduza `tile_size` nas configurações:
```cuda
#define OPT_CG_TILE_SIZE 8  // Em vez de 16
```

### Erro: `device-side assert triggered`

**Causa:** Device-side launch requer `-rdc=true`.

**Solução:** Adicione flag de compilação:
```bash
nvcc -rdc=true ...
```

### Erro: `peer access cannot be enabled`

**Causa:** Hardware não suporta P2P.

**Solução:** Use fallback single-GPU automaticamente.

---

## Referências

1. [CUDA Cooperative Groups](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#cooperative-groups)
2. [CUDA Dynamic Parallelism](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#dynamic-parallelism)
3. [CUDA GPUDirect P2P](https://docs.nvidia.com/cuda/gpudirect-p2p/index.html)
4. [CUDA PTX ISA - __ldg](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-ldg)
5. [CUDA Shared Memory Banking](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#shared-memory)

---

## Changelog

### v1.0.0 (2026-03-20)
- Implementação inicial das 5 otimizações
- Testes unitários completos
- Documentação completa
- Build scripts para Windows

---

## License

Apache License 2.0 - Inference PIO Team
