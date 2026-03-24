# Naming Convention Changes - Inference PIO

**Data:** 2026-02-27  
**Autor:** Inference PIO Team  
**Status:** Concluído

## Resumo da Análise

Após análise completa dos arquivos de header e implementação, concluímos que as convenções de naming do projeto **já estão majoritariamente consistentes** com as regras estabelecidas:

### Regras Aplicadas

| Categoria | Convenção | Exemplo |
|-----------|-----------|---------|
| Funções C (ABI externa) | `snake_case` com prefixo | `cpp_tensor_add`, `safetensors_load` |
| Funções C++ internas | `snake_case` | `flash_attention_forward`, `rms_norm_inplace` |
| Classes/Structs | `PascalCase` | `TensorInfo`, `BufferFactory`, `KernelLauncher` |
| Namespaces | `snake_case` | `inference_pio`, `activations`, `tensor_ops` |
| Constantes/Enums | `PascalCase` ou `kConstantStyle` | `MaxBatchSize`, `kDefaultEps` |

## Arquivos Analisados

### Headers Principais

| Arquivo | Status | Observações |
|---------|--------|-------------|
| `tensor.h` | ✅ Consistente | Funções em snake_case, structs em PascalCase |
| `device_abstraction.h` | ✅ Consistente | Classes em PascalCase, namespace snake_case |
| `kernel_launcher.h` | ✅ Consistente | Classes em PascalCase, métodos em snake_case |
| `exports.h` | ✅ Consistente | Macros em UPPER_CASE |
| `raii_utils.h` | ✅ Consistente | Classes em PascalCase, namespace snake_case |
| `cpu_error.h` | ✅ Consistente | Macros em UPPER_CASE, funções em snake_case |
| `cuda_error.h` | ✅ Consistente | Macros em UPPER_CASE, funções em snake_case |

### Implementações

| Arquivo | Status | Observações |
|---------|--------|-------------|
| `small_matmul.cpp` | ✅ Consistente | Funções em snake_case |
| `flash_attention_unified.cpp` | ✅ Consistente | Funções em snake_case, structs em PascalCase |
| `distributed_attention.cpp` | ✅ Consistente | Funções em snake_case, structs em PascalCase |

## Mudanças Realizadas

### Tarefa 10: Sistema de Tile Configuration

**Novos arquivos criados:**
- `tile_config.h` - Header com definições de TileConfig
- `tile_config.cpp` - Implementação do auto-tuning

**Convenções aplicadas:**
- Namespace: `inference_pio::config` (snake_case)
- Struct: `TileConfig` / `TileConfigCpp` (PascalCase)
- Funções: `get_optimal_matmul_tile_size`, `auto_tune`, `from_env` (snake_case)
- Constantes: `default_sm61` (snake_case para função factory)

**Arquivos modificados:**
- `small_matmul.cpp` - Adicionado include de `tile_config.h` e uso de `get_tile_size()`

### Mudanças de Naming Específicas

Nenhuma renomeação foi necessária pois o código já seguia as convenções.

## Padrões Documentados

### Funções Exportadas (C ABI)

```cpp
// Padrão: snake_case com prefixo quando necessário
EXPORT Tensor* create_tensor(int* shape, int ndim, int device_id);
EXPORT void free_tensor(Tensor* t);
EXPORT void small_matmul(const float* A, const float* B, float* C, ...);
EXPORT int flash_attention(const float* Q, const float* K, ...);
```

### Classes C++

```cpp
// Padrão: PascalCase
class Buffer;
class CPUBuffer;
class CUDABuffer;
class KernelLauncher;
class CPULauncher;
class ThreadGuard;
struct TileConfig;
```

### Namespaces

```cpp
// Padrão: snake_case
namespace inference_pio {
namespace config {
namespace raii {
namespace tensor_ops {
```

### Macros e Constantes

```cpp
// Padrão: UPPER_CASE para macros
#define EXPORT __declspec(dllexport)
#define MAX_THREADS 64
#define BLOCK_SIZE_N 128
#define CACHE_LINE_SIZE 64

// Padrão: snake_case para constantes constexpr
constexpr float kDefaultEps = 1e-6f;
constexpr int kMaxBatchSize = 32;
```

## Recomendações Futuras

1. **Manter consistência:** Novas funções devem seguir `snake_case`
2. **Novas classes:** Devem seguir `PascalCase`
3. **Namespaces novos:** Devem seguir `snake_case`
4. **Documentação:** Usar formato Doxygen para todas as APIs públicas

## Conclusão

O código base do Inference PIO já possui convenções de naming bem estabelecidas e consistentes. As únicas adições foram:
- Criação do sistema de tile configuration (`tile_config.h/cpp`)
- Integração do tile config em `small_matmul.cpp`

Nenhuma renomeação quebrando compatibilidade foi necessária.
