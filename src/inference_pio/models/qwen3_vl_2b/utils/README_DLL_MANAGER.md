# DLLManager - Documentação do Componente

## Visão Geral

O `DLLManager` é um componente especializado para gerenciamento de DLLs no Inference-PIO. Ele foi extraído do `Qwen3VLGenerator` durante a FASE 2 de refatoração para centralizar e reutilizar a lógica de gerenciamento de bibliotecas dinâmicas.

## Localização

```
src/inference_pio/models/qwen3_vl_2b/utils/dll_manager.py
```

## Responsabilidades

- **Encontrar DLLs** no sistema de arquivos com estratégia de busca inteligente
- **Validar DLLs** obrigatórias no startup da aplicação
- **Carregar DLLs** com cache para evitar recarregamento
- **Carregar kernels CUDA** otimizados para inferência na GPU

## Uso Básico

### Importação

```python
from inference_pio.models.qwen3_vl_2b.utils import (
    DLLManager,
    create_dll_manager,
    validate_dlls,
)
```

### Validação de DLLs Obrigatórias

```python
# Criar gerenciador e validar DLLs (levanta erro se faltar)
manager = validate_dlls()

# Ou criar e validar separadamente
manager = DLLManager()
manager.validate_required_dlls()  # RuntimeError se faltar DLL
```

### Carregar DLL com Cache

```python
manager = DLLManager()

# Carrega DLL e armazena no cache
dll = manager.load_dll('lazy_model_loader.dll')

# Segunda chamada usa cache (não recarrega)
dll2 = manager.load_dll('lazy_model_loader.dll')
assert dll is dll2  # Mesmo objeto
```

### Carregar Kernels CUDA

```python
manager = DLLManager()

# Carrega 5 DLLs CUDA:
# - cuda_attention.dll
# - cuda_matmul.dll
# - cuda_softmax.dll
# - cuda_norm.dll
# - cuda_kernels.dll
cuda_libs = manager.load_cuda_kernels()

# Acessar DLL específica
attention_lib = manager.get_cuda_dll('cuda_attention.dll')
```

## API Reference

### Classe `DLLManager`

#### Construtor

```python
def __init__(self, base_dir: Optional[str] = None)
```

**Parâmetros:**
- `base_dir`: Diretório base para busca de DLLs (default: diretório do módulo)

**Exemplo:**
```python
manager = DLLManager()  # Usa diretório padrão
manager = DLLManager("/caminho/personalizado")  # Usa caminho específico
```

#### Métodos Públicos

##### `validate_required_dlls() -> None`

Valida todas as DLLs obrigatórias e as carrega no cache.

**Levanta:**
- `RuntimeError`: Se alguma DLL faltar ou não carregar

**Exemplo:**
```python
manager = DLLManager()
manager.validate_required_dlls()  # Levanta erro se faltar
```

##### `load_dll(name: str) -> ctypes.CDLL`

Carrega uma DLL específica com cache.

**Parâmetros:**
- `name`: Nome da DLL (ex: `'lazy_model_loader.dll'`)

**Retorna:**
- `ctypes.CDLL`: Handle da DLL carregada

**Exemplo:**
```python
dll = manager.load_dll('tensor_ops.dll')
```

##### `load_cuda_kernels() -> Dict[str, ctypes.CDLL]`

Carrega todas as 5 DLLs de kernels CUDA.

**Retorna:**
- `Dict[str, ctypes.CDLL]`: Dicionário com handles das DLLs carregadas

**Exemplo:**
```python
cuda_libs = manager.load_cuda_kernels()
```

##### `get_cached_dll(name: str) -> Optional[ctypes.CDLL]`

Obtém DLL do cache sem carregar.

**Parâmetros:**
- `name`: Nome da DLL

**Retorna:**
- `ctypes.CDLL` ou `None` se não estiver no cache

**Exemplo:**
```python
dll = manager.get_cached_dll('tensor_ops.dll')
```

##### `get_cuda_dll(name: str) -> Optional[ctypes.CDLL]`

Obtém DLL CUDA carregada.

**Parâmetros:**
- `name`: Nome da DLL CUDA

**Retorna:**
- `ctypes.CDLL` ou `None` se não carregada

**Exemplo:**
```python
attn_lib = manager.get_cuda_dll('cuda_attention.dll')
```

##### `is_dll_loaded(name: str) -> bool`

Verifica se DLL está carregada no cache.

**Parâmetros:**
- `name`: Nome da DLL

**Retorna:**
- `bool`: `True` se DLL está no cache

**Exemplo:**
```python
if manager.is_dll_loaded('tensor_ops.dll'):
    print("DLL já carregada")
```

##### `is_cuda_loaded() -> bool`

Verifica se kernels CUDA estão carregados.

**Retorna:**
- `bool`: `True` se alguma DLL CUDA está carregada

**Exemplo:**
```python
if manager.is_cuda_loaded():
    print("CUDA disponível")
```

##### `get_loaded_dlls() -> Dict[str, str]`

Obtém lista de DLLs carregadas com seus caminhos.

**Retorna:**
- `Dict[str, str]`: Dicionário {nome_dll: caminho}

**Exemplo:**
```python
loaded = manager.get_loaded_dlls()
for name, path in loaded.items():
    print(f"{name}: {path}")
```

##### `clear_cache() -> None`

Limpa cache de DLLs.

**Nota:** DLLs carregadas não são descarregadas (limitação do ctypes).

**Exemplo:**
```python
manager.clear_cache()
```

#### Métodos Internos

##### `_find_dll(dll_name: str) -> str`

Encontra DLL no sistema de arquivos.

**Estratégia de busca:**
1. DLLs CUDA otimizadas: prioridade em `plugins/common/`
2. Demais DLLs: busca nos caminhos padrão
3. Diretório atual
4. PATH do sistema

**Parâmetros:**
- `dll_name`: Nome da DLL

**Retorna:**
- `str`: Caminho completo para a DLL

**Levanta:**
- `RuntimeError`: Se DLL não encontrada

### Funções Utilitárias

#### `create_dll_manager(base_dir: Optional[str] = None) -> DLLManager`

Cria instância de `DLLManager`.

**Exemplo:**
```python
manager = create_dll_manager()
```

#### `validate_dlls(base_dir: Optional[str] = None) -> DLLManager`

Valida DLLs obrigatórias e retorna gerenciador.

**Levanta:**
- `RuntimeError`: Se alguma DLL faltar

**Exemplo:**
```python
manager = validate_dlls()  # Levanta erro se faltar
```

## Constantes

### `DLLManager.REQUIRED_DLLS`

Lista de 11 DLLs obrigatórias:

```python
REQUIRED_DLLS = [
    # Essenciais para forward pass
    'lazy_model_loader.dll',
    'tensor_ops.dll',
    'tensor_common.dll',
    'sampling_ops.dll',
    'tokenizer.dll',
    # Otimizações C++
    'libswiglu_tensor_direct.dll',
    'attention_tensor_direct.dll',
    'libkv_cache_manager.dll',
    'libtoken_cache.dll',
    'libspeculative_decode.dll',
    'memory_guardian.dll',
]
```

### `DLLManager.CUDA_KERNEL_DLLS`

Lista de 5 DLLs de kernels CUDA:

```python
CUDA_KERNEL_DLLS = [
    'cuda_attention.dll',
    'cuda_matmul.dll',
    'cuda_softmax.dll',
    'cuda_norm.dll',
    'cuda_kernels.dll'
]
```

### `DLLManager.CUDA_OPTIMIZED_DLLS`

Lista de DLLs CUDA otimizadas (em `plugins/common/`):

```python
CUDA_OPTIMIZED_DLLS = [
    'libgqa.dll',
    'libswiglu_tensor_direct.dll',
    'libattention_tensor_direct.dll',
    'liblm_head_matmul_tensor.dll',
    'libpipeline_heterogeneous.dll'
]
```

### `DLLManager.DLL_SEARCH_PATHS`

Caminhos de busca relativos:

```python
DLL_SEARCH_PATHS = [
    'plugins/common',
    'plugins/generation',
    'core/engine',
    'core/model_loader',
]
```

## Estratégia de Busca de DLLs

O `_find_dll()` usa uma estratégia inteligente de busca:

1. **DLLs CUDA otimizadas** (`CUDA_OPTIMIZED_DLLS`):
   - Prioridade máxima em `plugins/common/`
   - Sem sufixo `_sm61` (usar nome canônico)

2. **Demais DLLs**:
   - Busca em todos os `DLL_SEARCH_PATHS`
   - Diretório atual
   - PATH do sistema

3. **Normalização de caminhos**:
   - Usa `os.path.normpath()` para compatibilidade Windows/Linux
   - Caminhos relativos são resolvidos a partir do `base_dir`

## Tratamento de Erros

### DLL Não Encontrada

```python
try:
    manager._find_dll('nonexistent.dll')
except RuntimeError as e:
    print(f"Erro: {e}")
    # Mensagem inclui todos os caminhos verificados
```

### Validação Falhou

```python
try:
    manager.validate_required_dlls()
except RuntimeError as e:
    print(f"DLLs faltando: {e}")
    # Lista todas as DLLs faltando
```

### Erro ao Carregar DLL

```python
try:
    dll = manager.load_dll('corrupted.dll')
except OSError as e:
    print(f"Falha ao carregar: {e}")
```

## Integração com DLLValidator

O `DLLManager` pode ser integrado com `inference_pio.plugins.common.dll_validator.DLLValidator`:

```python
from inference_pio.plugins.common.dll_validator import DLLValidator

# Validar com DLLValidator primeiro
validator = DLLValidator()

# Depois usar DLLManager para carregamento
manager = DLLManager()
manager.validate_required_dlls()
```

## Thread Safety

**Atenção:** `DLLManager` **não é thread-safe** por padrão.

Para uso multi-thread:

```python
import threading

class ThreadSafeDLLManager(DLLManager):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._lock = threading.Lock()
    
    def load_dll(self, name):
        with self._lock:
            return super().load_dll(name)
```

## Performance

### Cache de DLLs

- **Primeiro carregamento**: Carrega DLL do disco (~1-10ms)
- **Chamadas subsequentes**: Retorna do cache (~0.001ms)

### Exemplo de Benchmark

```python
import time

manager = DLLManager()

# Primeiro carregamento
start = time.perf_counter()
dll1 = manager.load_dll('tensor_ops.dll')
first_load = time.perf_counter() - start

# Segundo carregamento (cache)
start = time.perf_counter()
dll2 = manager.load_dll('tensor_ops.dll')
cached_load = time.perf_counter() - start

print(f"Primeiro: {first_load*1000:.2f}ms")
print(f"Cache: {cached_load*1000:.4f}ms")
print(f"Speedup: {first_load/cached_load:.0f}x")
```

## Testes Unitários

Os testes estão em:
```
src/inference_pio/models/qwen3_vl_2b/tests/unit/test_dll_manager.py
```

### Executar Testes

```bash
pytest src/inference_pio/models/qwen3_vl_2b/tests/unit/test_dll_manager.py -v
```

### Cobertura de Testes

- [x] `test_load_dll_caches_result`
- [x] `test_load_dll_raises_error_if_not_found`
- [x] `test_validate_required_dlls_success`
- [x] `test_validate_required_dlls_raises_if_missing`
- [x] `test_load_cuda_kernels`
- [x] `test_find_dll_searches_paths`
- [x] `test_find_dll_cuda_dlls_in_plugins_common`
- [x] Testes de métodos utilitários
- [x] Testes de constantes

## Migração do Qwen3VLGenerator

### Antes (no Qwen3VLGenerator)

```python
class Qwen3VLGenerator:
    def __init__(self, ...):
        self._dll_cache = {}
        self.cuda_libs = {}
    
    def _find_dll(self, dll_name): ...
    def _validate_dlls(self): ...
    def _load_dll(self, dll_name): ...
    def _load_cuda_dlls(self): ...
```

### Depois (com DLLManager)

```python
from inference_pio.models.qwen3_vl_2b.utils import DLLManager

class Qwen3VLGenerator:
    def __init__(self, ...):
        self.dll_manager = DLLManager()
        self.dll_manager.validate_required_dlls()
    
    def load_cuda_kernels(self):
        return self.dll_manager.load_cuda_kernels()
```

## Limitações Conhecidas

1. **Descarregamento de DLLs**: ctypes não suporta descarregar DLLs carregadas
2. **Thread safety**: Não é thread-safe por padrão
3. **Validação de funções**: Não verifica funções exportadas (apenas carregamento)

## Futuras Melhorias

- [ ] Adicionar validação de checksum/versão de DLLs
- [ ] Suporte a hot-reload de DLLs
- [ ] Thread safety nativo
- [ ] Validação de funções exportadas
- [ ] Suporte a plugins de terceiros

## Changelog

### Versão 1.0.0 (2026-03-12)
- Extração inicial do `Qwen3VLGenerator`
- Implementação de cache de DLLs
- Suporte a kernels CUDA
- 36 testes unitários
- Integração com `utils.__init__.py`

## Ver Também

- `inference_pio.plugins.common.dll_validator.DLLValidator`
- `inference_pio.models.qwen3_vl_2b.qwen3vl_generator.Qwen3VLGenerator`
- Documentação ctypes: https://docs.python.org/3/library/ctypes.html
