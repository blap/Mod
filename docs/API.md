# API Reference - Flash Attention Pascal

Documentação completa da API para Flash Attention Pascal Optimized.

<!-- Source: src/inference_pio/plugins/flash_attention/flash_attention_pascal_optimized.cu, src/inference_pio/plugins/flash_attention/tma_emulation.h, src/inference_pio/plugins/flash_attention/wgmma_emulation.h, src/inference_pio/plugins/flash_attention/pipeline_emulation.h -->

---

## Sumário

- [Flash Attention Pascal](#flash-attention-pascal)
  - [forward()](#forward)
  - [flash_attention_v1_pascal_optimized_forward()](#flash_attention_v1_pascal_optimized_forward)
- [TMA Emulation](#tma-emulation)
  - [TmaEmulator](#tmaemulator)
  - [TmaDescriptor](#tmadescriptor)
- [WGMMMA Emulation](#wgmma-emulation)
  - [WgmmaEmulator](#wgmmaemulator)
- [Pipeline Emulation](#pipeline-emulation)
  - [PipelineEmulator](#pipelineemulator)
- [Utilitários](#utilitários)

---

## Flash Attention Pascal

### `forward()`

Executa Flash Attention forward pass otimizado para Pascal.

#### Python

```python
def forward(
    q_ptr: int,
    k_ptr: int,
    v_ptr: int,
    o_ptr: int,
    batch_size: int,
    num_heads: int,
    seq_len: int,
    head_dim: int,
    scale: float = 0.125,
    use_optimized: bool = True
) -> int
```

**Parâmetros:**

| Nome | Tipo | Descrição |
|------|------|-----------|
| `q_ptr` | `int` | Ponteiro para tensor Q (GPU memory) |
| `k_ptr` | `int` | Ponteiro para tensor K (GPU memory) |
| `v_ptr` | `int` | Ponteiro para tensor V (GPU memory) |
| `o_ptr` | `int` | Ponteiro para tensor O (GPU memory, output) |
| `batch_size` | `int` | Número de samples no batch |
| `num_heads` | `int` | Número de attention heads |
| `seq_len` | `int` | Comprimento da sequência |
| `head_dim` | `int` | Dimensão de cada head |
| `scale` | `float` | Fator de escala (1/sqrt(head_dim)) |
| `use_optimized` | `bool` | Usar versão otimizada (padrão: True) |

**Retorna:**
- `int`: Código de status (0 = sucesso, != 0 = erro)

**Exemplo:**
```python
from inference_pio.plugins.flash_attention import flash_attention_pascal

# Alocar tensores na GPU (usando CUDA runtime)
# ...

# Executar forward pass
status = flash_attention_pascal.forward(
    q_ptr=d_Q,
    k_ptr=d_K,
    v_ptr=d_V,
    o_ptr=d_O,
    batch_size=1,
    num_heads=8,
    seq_len=512,
    head_dim=64,
    scale=1.0 / (64 ** 0.5),
    use_optimized=True
)

if status == 0:
    print("✅ Sucesso!")
else:
    print(f"❌ Erro: {status}")
```

---

### `flash_attention_v1_pascal_optimized_forward()`

Função C++ para forward pass otimizado.

#### C++

```cpp
int flash_attention_v1_pascal_optimized_forward(
    const float* Q,
    const float* K,
    const float* V,
    float* O,
    int batch_size,
    int num_heads,
    int seq_len,
    int head_dim,
    float scale,
    cudaStream_t stream
);
```

**Parâmetros:**

| Nome | Tipo | Descrição |
|------|------|-----------|
| `Q` | `const float*` | Ponteiro para tensor Q [batch, heads, seq_len, head_dim] |
| `K` | `const float*` | Ponteiro para tensor K [batch, heads, seq_len, head_dim] |
| `V` | `const float*` | Ponteiro para tensor V [batch, heads, seq_len, head_dim] |
| `O` | `float*` | Ponteiro para tensor O (output) [batch, heads, seq_len, head_dim] |
| `batch_size` | `int` | Número de samples no batch |
| `num_heads` | `int` | Número de attention heads |
| `seq_len` | `int` | Comprimento da sequência |
| `head_dim` | `int` | Dimensão de cada head |
| `scale` | `float` | Fator de escala (1/sqrt(head_dim)) |
| `stream` | `cudaStream_t` | CUDA stream para execução assíncrona |

**Retorna:**
- `int`: Código de status (0 = sucesso, != 0 = erro)

**Exemplo:**
```cpp
#include "flash_attention_pascal_optimized.cu"

int main() {
    int batch_size = 1;
    int num_heads = 8;
    int seq_len = 512;
    int head_dim = 64;
    float scale = 1.0f / sqrtf(head_dim);
    
    // Alocar tensores na GPU
    float *d_Q, *d_K, *d_V, *d_O;
    size_t size = batch_size * num_heads * seq_len * head_dim * sizeof(float);
    
    cudaMalloc(&d_Q, size);
    cudaMalloc(&d_K, size);
    cudaMalloc(&d_V, size);
    cudaMalloc(&d_O, size);
    
    // Executar forward pass
    int result = flash_attention_v1_pascal_optimized_forward(
        d_Q, d_K, d_V, d_O,
        batch_size, num_heads, seq_len, head_dim,
        scale,
        0  // stream default
    );
    
    if (result == 0) {
        printf("Sucesso!\n");
    }
    
    cudaFree(d_Q);
    cudaFree(d_K);
    cudaFree(d_V);
    cudaFree(d_O);
    
    return 0;
}
```

---

## TMA Emulation

### `TmaEmulator`

Emula Tensor Memory Accelerator (TMA) para GPUs Pascal.

#### Python

```python
class TmaEmulator:
    def __init__(self)
    def init(self) -> None
    def load_async(self, gmem_ptr: int, smem_ptr: int, 
                   tile_m: int, tile_n: int, elem_size: int) -> None
    def store_async(self, gmem_ptr: int, smem_ptr: int,
                    tile_m: int, tile_n: int, elem_size: int) -> None
    def wait_pending(self, copy_id: int) -> None
```

**Métodos:**

#### `__init__()`

Inicializa o emulador TMA.

```python
tma = TmaEmulator()
```

#### `init()`

Inicializa recursos internos do emulador.

```python
tma.init()
```

#### `load_async()`

Copia assíncrona da global memory para shared memory.

**Parâmetros:**

| Nome | Tipo | Descrição |
|------|------|-----------|
| `gmem_ptr` | `int` | Ponteiro na global memory (GPU) |
| `smem_ptr` | `int` | Ponteiro na shared memory |
| `tile_m` | `int` | Tamanho do tile em M |
| `tile_n` | `int` | Tamanho do tile em N |
| `elem_size` | `int` | Tamanho do elemento em bytes (4 para float32) |

**Exemplo:**
```python
# Copiar tile 32x32 da global para shared
tma.load_async(
    gmem_ptr=d_Q,
    smem_ptr=sQ,
    tile_m=32,
    tile_n=32,
    elem_size=4  # float32 = 4 bytes
)
```

#### `store_async()`

Copia assíncrona da shared memory para global memory.

**Parâmetros:**

| Nome | Tipo | Descrição |
|------|------|-----------|
| `gmem_ptr` | `int` | Ponteiro na global memory (GPU) |
| `smem_ptr` | `int` | Ponteiro na shared memory |
| `tile_m` | `int` | Tamanho do tile em M |
| `tile_n` | `int` | Tamanho do tile em N |
| `elem_size` | `int` | Tamanho do elemento em bytes |

**Exemplo:**
```python
# Copiar resultado da shared para global
tma.store_async(
    gmem_ptr=d_O,
    smem_ptr=sO,
    tile_m=32,
    tile_n=32,
    elem_size=4
)
```

#### `wait_pending()`

Aguarda conclusão da cópia assíncrona.

**Parâmetros:**

| Nome | Tipo | Descrição |
|------|------|-----------|
| `copy_id` | `int` | ID da cópia pendente |

**Exemplo:**
```python
# Iniciar cópia
tma.load_async(...)

# Aguardar conclusão
tma.wait_pending(copy_id=0)
```

---

#### C++

```cpp
class TmaEmulator {
public:
    TmaEmulator();
    void init();
    
    void load_async(void* gmem, void* smem, 
                    int tile_m, int tile_n, int elem_size);
    
    void store_async(void* gmem, void* smem,
                     int tile_m, int tile_n, int elem_size);
    
    void wait_pending(int copy_id);
};

struct TmaDescriptor {
    void* gmem_ptr;
    void* smem_ptr;
    int tile_m;
    int tile_n;
    int elem_size;
    int gmem_stride;
    int smem_stride;
};

TmaDescriptor make_tma_copy_desc(
    void* gmem_ptr,
    void* smem_ptr,
    int tile_m,
    int tile_n,
    int elem_size,
    int gmem_stride = 0,
    int smem_stride = 0
);
```

**Exemplo C++:**
```cpp
#include "tma_emulation.h"

__global__ void kernel() {
    extern __shared__ float smem[];
    
    TmaEmulator tma;
    tma.init();
    
    TmaDescriptor desc = make_tma_copy_desc(
        d_Q,           // global memory
        smem,          // shared memory
        32, 32,        // tile_m, tile_n
        sizeof(float)  // elem_size
    );
    
    tma.load_async(desc);
    tma.wait_pending(0);
    
    // ... computar ...
    
    tma.store_async(desc);
}
```

---

### `TmaDescriptor`

Descriptor para operações TMA.

#### C++

```cpp
struct TmaDescriptor {
    void* gmem_ptr;    // Ponteiro global memory
    void* smem_ptr;    // Ponteiro shared memory
    int tile_m;        // Tile size M
    int tile_n;        // Tile size N
    int elem_size;     // Element size (bytes)
    int gmem_stride;   // Stride global memory
    int smem_stride;   // Stride shared memory
};
```

**Função Helper:**
```cpp
TmaDescriptor make_tma_copy_desc(
    void* gmem_ptr,
    void* smem_ptr,
    int tile_m,
    int tile_n,
    int elem_size,
    int gmem_stride = 0,
    int smem_stride = 0
);
```

---

## WGMMMA Emulation

### `WgmmaEmulator`

Emula Warp Gemm Matrix Multiply (WGMMMA) para GPUs Pascal.

#### Python

```python
class WgmmaEmulator:
    def __init__(self)
    def init(self, sA_ptr: int, sB_ptr: int, sC_ptr: int,
             m: int, n: int, k: int) -> None
    def mma_sync(self, a_offset: int, b_offset: int,
                 c_offset: int, d_offset: int) -> None
```

**Métodos:**

#### `__init__()`

Inicializa o emulador WGMMMA.

```python
wgmma = WgmmaEmulator()
```

#### `init()`

Inicializa operandos e dimensões da matriz.

**Parâmetros:**

| Nome | Tipo | Descrição |
|------|------|-----------|
| `sA_ptr` | `int` | Ponteiro para matriz A (shared memory) |
| `sB_ptr` | `int` | Ponteiro para matriz B (shared memory) |
| `sC_ptr` | `int` | Ponteiro para matriz C (shared memory) |
| `m` | `int` | Dimensão M da matriz |
| `n` | `int` | Dimensão N da matriz |
| `k` | `int` | Dimensão K da matriz |

**Exemplo:**
```python
wgmma.init(
    sA_ptr=sA,
    sB_ptr=sB,
    sC_ptr=sC,
    m=64, n=64, k=64
)
```

#### `mma_sync()`

Executa matrix multiply-accumulate: D = A @ B + C

**Parâmetros:**

| Nome | Tipo | Descrição |
|------|------|-----------|
| `a_offset` | `int` | Offset para matriz A |
| `b_offset` | `int` | Offset para matriz B |
| `c_offset` | `int` | Offset para matriz C |
| `d_offset` | `int` | Offset para matriz D (output) |

**Exemplo:**
```python
# D = A @ B + C
wgmma.mma_sync(
    a_offset=0,
    b_offset=0,
    c_offset=0,
    d_offset=0
)
```

---

#### C++

```cpp
class WgmmaEmulator {
public:
    WgmmaEmulator();
    void init(float* sA, float* sB, float* sC,
              int m, int n, int k);
    
    void mma_sync(int a_offset, int b_offset,
                  int c_offset, int d_offset);
};
```

**Exemplo C++:**
```cpp
#include "wgmma_emulation.h"

__global__ void kernel() {
    extern __shared__ float smem[];
    float* sA = smem;
    float* sB = smem + M * K;
    float* sC = smem + M * K + K * N;
    
    WgmmaEmulator wgmma;
    wgmma.init(sA, sB, sC, M, N, K);
    
    // D = A @ B + C
    wgmma.mma_sync(0, 0, 0, 0);
}
```

---

## Pipeline Emulation

### `PipelineEmulator`

Emula pipeline hardware com software pipelining.

#### Python

```python
class PipelineEmulator:
    def __init__(self, num_stages: int = 2)
    def init(self) -> None
    def producer_acquire(self) -> None
    def producer_commit(self) -> None
    def consumer_wait(self, stage: int) -> None
    def consumer_release(self, stage: int) -> None
```

**Métodos:**

#### `__init__()`

Inicializa o emulador de pipeline.

**Parâmetros:**

| Nome | Tipo | Descrição | Padrão |
|------|------|-----------|--------|
| `num_stages` | `int` | Número de stages no pipeline | 2 |

**Exemplo:**
```python
# Double buffering (2 stages)
pipeline = PipelineEmulator(num_stages=2)

# Triple buffering (3 stages)
pipeline = PipelineEmulator(num_stages=3)
```

#### `init()`

Inicializa recursos internos do pipeline.

```python
pipeline.init()
```

#### `producer_acquire()`

Adquire stage para o produtor carregar dados.

**Exemplo:**
```python
pipeline.producer_acquire()
# ... carregar dados da global para shared ...
```

#### `producer_commit()`

Commit dos dados carregados pelo produtor.

**Exemplo:**
```python
# ... após carregar dados ...
pipeline.producer_commit()
```

#### `consumer_wait()`

Aguarda stage estar disponível para o consumidor.

**Parâmetros:**

| Nome | Tipo | Descrição |
|------|------|-----------|
| `stage` | `int` | ID do stage a aguardar |

**Exemplo:**
```python
pipeline.consumer_wait(stage=0)
# ... processar dados ...
```

#### `consumer_release()`

Libera stage após consumo.

**Parâmetros:**

| Nome | Tipo | Descrição |
|------|------|-----------|
| `stage` | `int` | ID do stage a liberar |

**Exemplo:**
```python
# ... após processar dados ...
pipeline.consumer_release(stage=0)
```

---

#### Exemplo Completo de Pipeline

```python
from inference_pio.plugins.flash_attention import (
    TmaEmulator,
    PipelineEmulator
)

# Inicializar
tma = TmaEmulator()
tma.init()

pipeline = PipelineEmulator(num_stages=2)
pipeline.init()

# Pipeline loop
for iter in range(num_iters):
    # Producer: carregar dados
    pipeline.producer_acquire()
    
    tma.load_async(
        gmem_ptr=d_Q[iter],
        smem_ptr=sQ,
        tile_m=32,
        tile_n=32,
        elem_size=4
    )
    tma.wait_pending(0)
    
    pipeline.producer_commit()
    
    # Consumer: computar
    pipeline.consumer_wait(stage=iter % 2)
    
    # ... computação ...
    
    pipeline.consumer_release(stage=iter % 2)
```

---

#### C++

```cpp
template<int NUM_STAGES = 2>
class PipelineEmulator {
public:
    PipelineEmulator();
    void init();
    
    void producer_acquire();
    void producer_commit();
    void consumer_wait(int stage);
    void consumer_release(int stage);
};
```

**Exemplo C++:**
```cpp
#include "pipeline_emulation.h"

__global__ void kernel() {
    PipelineEmulator<2> pipeline;  // Double buffering
    pipeline.init();
    
    for (int iter = 0; iter < num_iters; ++iter) {
        // Producer
        pipeline.producer_acquire();
        // ... load data ...
        pipeline.producer_commit();
        
        // Consumer
        pipeline.consumer_wait(iter % 2);
        // ... compute ...
        pipeline.consumer_release(iter % 2);
    }
}
```

---

## Utilitários

### `get_tile_size_m()`

Retorna tile size M baseado em head_dim.

#### C++

```cpp
__host__ __forceinline__ int get_tile_size_m(int head_dim);
```

**Parâmetros:**

| Nome | Tipo | Descrição |
|------|------|-----------|
| `head_dim` | `int` | Dimensão do head |

**Retorna:**
- `int`: Tile size M (32 para head_dim ≤ 64, 16 para head_dim > 64)

**Exemplo:**
```cpp
int tile_m = get_tile_size_m(64);   // Retorna 32
int tile_m = get_tile_size_m(128);  // Retorna 16
```

---

### `get_tile_size_n()`

Retorna tile size N baseado em head_dim.

#### C++

```cpp
__host__ __forceinline__ int get_tile_size_n(int head_dim);
```

**Parâmetros:**

| Nome | Tipo | Descrição |
|------|------|-----------|
| `head_dim` | `int` | Dimensão do head |

**Retorna:**
- `int`: Tile size N (32 para head_dim ≤ 64, 16 para head_dim > 64)

---

### Constantes

```cpp
// Tile sizes para Pascal (sm_61)
#define SM61_TILE_SIZE_HEAD64   32   // head_dim <= 64
#define SM61_TILE_SIZE_HEAD128  16   // head_dim > 64

// Warp size (fixo)
#define SM61_WARP_SIZE 32

// Warps por block (otimizado)
#define SM61_OPTIMAL_WARPS_PER_BLOCK 8

// Constantes de Flash Attention
#define FA_TILE_SIZE 32
#define FA_WARP_SIZE 32
#define FA_BLOCK_SIZE 256
#define FA_MAX_HEAD_DIM 128
#define FA_NEG_INF -1e20f
#define FA_EPSILON 1e-6f
```

---

## Estrutura de Dados

### `FlashAttentionConfig`

Configuração para Flash Attention.

```cpp
typedef struct {
    int batch_size;           // Número de samples
    int num_heads;            // Número de heads
    int num_heads_kv;         // Para GQA/MQA (0 = MHA)
    int seq_len;              // Comprimento da sequência
    int head_dim;             // Dimensão do head
    bool causal;              // Máscara causal
    float scale;              // 1/sqrt(head_dim)
    FlashAttentionVersion version;
} FlashAttentionConfig;
```

---

## Códigos de Erro

| Código | Significado | Descrição |
|--------|-------------|-----------|
| 0 | SUCESSO | Operação completada com sucesso |
| 1 | CUDA_ERROR | Erro na execução CUDA |
| 2 | INVALID_PARAM | Parâmetro inválido |
| 3 | OUT_OF_MEMORY | Memória GPU insuficiente |
| 4 | SHARED_MEM_LIMIT | Shared memory excede limite |
| 5 | REGISTER_SPILL | Register spilling detectado |

---

## Exemplos de Uso

### Python Completo

```python
import numpy as np
from inference_pio.plugins.flash_attention import flash_attention

# Parâmetros
batch_size = 1
num_heads = 8
seq_len = 512
head_dim = 64

# Criar tensores
q = np.random.randn(batch_size, num_heads, seq_len, head_dim).astype(np.float32)
k = np.random.randn(batch_size, num_heads, seq_len, head_dim).astype(np.float32)
v = np.random.randn(batch_size, num_heads, seq_len, head_dim).astype(np.float32)

# Executar Flash Attention
output = flash_attention(q, k, v, causal=True)

print(f"Output shape: {output.shape}")
```

### C++ Completo

```cpp
#include "flash_attention_pascal_optimized.cu"
#include <cuda_runtime.h>
#include <stdio.h>

int main() {
    int batch = 1, heads = 8, seq = 512, dim = 64;
    float scale = 1.0f / sqrtf(dim);
    
    // Alocar GPU memory
    size_t size = batch * heads * seq * dim * sizeof(float);
    float *dQ, *dK, *dV, *dO;
    cudaMalloc(&dQ, size);
    cudaMalloc(&dK, size);
    cudaMalloc(&dV, size);
    cudaMalloc(&dO, size);
    
    // Executar
    int ret = flash_attention_v1_pascal_optimized_forward(
        dQ, dK, dV, dO, batch, heads, seq, dim, scale, 0
    );
    
    printf("Status: %d\n", ret);
    
    // Limpar
    cudaFree(dQ); cudaFree(dK); cudaFree(dV); cudaFree(dO);
    return 0;
}
```

---

**Versão:** 1.0.0  
**Data:** 2026-03-16  
**License:** Apache License 2.0
