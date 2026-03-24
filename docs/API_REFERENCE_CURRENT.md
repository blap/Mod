# API Reference - Inference-PIO (Versão Atual)

<!-- Source: src/inference_pio/models/qwen3_vl_2b/qwen3vl_generator.py, src/inference_pio/models/qwen3_vl_2b/inference_pipeline.py, src/inference_pio/models/qwen3_vl_2b/generator.py, src/inference_pio/models/qwen3_vl_2b/__init__.py -->

**Versão:** 1.0.0  
**Data:** 2026-03-12  
**Status:** ✅ Completa - Pré-refatoração

---

## Visão Geral

Este documento descreve **TODAS** as APIs públicas do Inference-PIO para o modelo Qwen3-VL-2B antes da refatoração em 4 fases.

### Propósito

- **Garantir compatibilidade** durante a refatoração
- **Documentar comportamentos** que devem ser preservados
- **Servir como referência** para migração para novas APIs

### Escopo

| Categoria | APIs | Status |
|-----------|------|--------|
| **APIs Públicas (Recomendadas)** | `Qwen3VLGenerator` | ✅ Ativa |
| **APIs Públicas (Deprecated)** | `Qwen3VLInferencePipeline` | ⚠️ Será removida na v2.0 |
| **APIs Internas** | `ContinuousBatchGenerator`, `Qwen3VL2BModel` | 🔒 Uso interno |
| **Classes de Dados** | Dataclasses e tipos auxiliares | 📦 Suporte |

---

## APIs Públicas

### Qwen3VLGenerator (RECOMENDADA)

**Status:** ✅ API Principal e Recomendada  
**Arquivo:** `src/inference_pio/models/qwen3_vl_2b/qwen3vl_generator.py`

#### Classe: Qwen3VLGenerator

**Propósito:** Gerador unificado com todas otimizações ativadas automaticamente.

**Características:**
- Zero configuração manual necessária
- Detecção automática de hardware (CPU/GPU)
- Memory Guardian para proteção dinâmica de memória
- Todas otimizações C++ ativadas por padrão

**Instância:**

```python
from inference_pio.models.qwen3_vl_2b import Qwen3VLGenerator

generator = Qwen3VLGenerator(
    model_path="H:/Qwen3-VL-2B-Instruct/model.safetensors",
    device='auto',  # 'auto', 'cpu', 'cuda'
    max_new_tokens=100
)
```

---

#### Construtor: `__init__()`

```python
def __init__(
    self,
    model_path: str,
    device: str = 'auto',
    max_new_tokens: int = 100
)
```

**Parâmetros:**

| Parâmetro | Tipo | Default | Obrigatório | Descrição |
|-----------|------|---------|-------------|-----------|
| `model_path` | `str` | - | ✅ | Caminho para `model.safetensors` ou diretório contendo o modelo |
| `device` | `str` | `'auto'` | ❌ | Dispositivo de execução: `'auto'` (detecta automaticamente), `'cpu'`, ou `'cuda'` |
| `max_new_tokens` | `int` | `100` | ❌ | Número padrão de tokens para geração |

**Exceções:**

| Exceção | Condição |
|---------|----------|
| `RuntimeError` | DLL obrigatória não encontrada |
| `FileNotFoundError` | Arquivo do modelo não existe |

**Exemplo:**

```python
# Exemplo 1: Caminho para arquivo
generator = Qwen3VLGenerator(
    model_path="H:/Qwen3-VL-2B-Instruct/model.safetensors"
)

# Exemplo 2: Caminho para diretório (procura model.safetensors)
generator = Qwen3VLGenerator(
    model_path="H:/Qwen3-VL-2B-Instruct/"
)

# Exemplo 3: Forçar CPU
generator = Qwen3VLGenerator(
    model_path="H:/Qwen3-VL-2B-Instruct/model.safetensors",
    device='cpu'
)

# Exemplo 4: Forçar GPU
generator = Qwen3VLGenerator(
    model_path="H:/Qwen3-VL-2B-Instruct/model.safetensors",
    device='cuda'
)
```

**Comportamento Importante:**
- Valida **todas** DLLs obrigatórias no startup
- Detecta hardware automaticamente (RAM, VRAM, CPU threads)
- Configura parâmetros baseado em classificação de hardware (low/medium/high)
- Inicializa Memory Guardian para monitoramento dinâmico

---

#### Método: `generate()`

**Propósito:** Gerar texto a partir de um prompt.

```python
def generate(
    self,
    text: str,
    max_new_tokens: Optional[int] = None,
    temperature: float = 0.7,
    top_p: float = 0.9,
    top_k: int = 40,
    **kwargs
) -> str
```

**Parâmetros:**

| Parâmetro | Tipo | Default | Obrigatório | Descrição |
|-----------|------|---------|-------------|-----------|
| `text` | `str` | - | ✅ | Prompt de entrada |
| `max_new_tokens` | `Optional[int]` | `None` | ❌ | Máximo de tokens (usa `self.max_new_tokens` se None) |
| `temperature` | `float` | `0.7` | ❌ | Temperatura de sampling (0.0-2.0). 0.0 = determinístico (greedy), 1.0 = criativo |
| `top_p` | `float` | `0.9` | ❌ | Top-p (nucleus) sampling (0.0-1.0) |
| `top_k` | `int` | `40` | ❌ | Top-k sampling (1-100). 0 = desativado |

**Retorna:**

| Tipo | Descrição |
|------|-----------|
| `str` | Texto gerado |

**Exemplo:**

```python
# Exemplo 1: Geração simples
output = generator.generate("The capital of France is")
print(output)  # " Paris, which is known for..."

# Exemplo 2: Geração com parâmetros customizados
output = generator.generate(
    "Write a haiku about programming",
    max_new_tokens=50,
    temperature=0.9,  # Mais criativo
    top_p=0.95,
    top_k=50
)

# Exemplo 3: Geração determinística (greedy)
output = generator.generate(
    "2 + 2 =",
    temperature=0.0  # Sempre retorna " 4"
)
```

**Comportamento Importante:**
- Monitora memória a cada 5 tokens e ajusta batch size se necessário
- Para automaticamente ao encontrar token EOS
- Loga tokens/segundo durante geração (a cada 10 tokens)

---

#### Método: `generate_batch()`

**Propósito:** Gerar texto para múltiplos prompts em batch.

```python
def generate_batch(
    self,
    texts: List[str],
    max_new_tokens: Optional[int] = None,
    temperature: float = 0.7,
    top_p: float = 0.9,
    top_k: int = 40,
    **kwargs
) -> List[str]
```

**Parâmetros:**

| Parâmetro | Tipo | Default | Obrigatório | Descrição |
|-----------|------|---------|-------------|-----------|
| `texts` | `List[str]` | - | ✅ | Lista de prompts |
| `max_new_tokens` | `Optional[int]` | `None` | ❌ | Máximo de tokens por prompt |
| `temperature` | `float` | `0.7` | ❌ | Temperatura de sampling |
| `top_p` | `float` | `0.9` | ❌ | Top-p sampling |
| `top_k` | `int` | `40` | ❌ | Top-k sampling |

**Retorna:**

| Tipo | Descrição |
|------|-----------|
| `List[str]` | Lista de textos gerados (mesma ordem que `texts`) |

**Exemplo:**

```python
# Exemplo 1: Batch simples
prompts = ["Prompt 1", "Prompt 2", "Prompt 3"]
outputs = generator.generate_batch(prompts, max_new_tokens=50)

for i, (prompt, output) in enumerate(zip(prompts, outputs)):
    print(f"{i+1}. {prompt} -> {output}")

# Exemplo 2: Batch com parâmetros customizados
prompts = ["Story A", "Story B", "Story C"]
outputs = generator.generate_batch(
    prompts,
    max_new_tokens=100,
    temperature=0.8,
    top_p=0.9
)
```

**Comportamento Importante:**
- Processa prompts sequencialmente (implementação atual)
- Usa continuous batching internamente para eficiência
- Batch size máximo determinado pela configuração de hardware

---

#### Método: `encode()`

**Propósito:** Codificar texto para token IDs.

```python
def encode(
    self,
    text: str,
    add_bos: bool = True,
    add_eos: bool = False
) -> List[int]
```

**Parâmetros:**

| Parâmetro | Tipo | Default | Obrigatório | Descrição |
|-----------|------|---------|-------------|-----------|
| `text` | `str` | - | ✅ | Texto para codificar |
| `add_bos` | `bool` | `True` | ❌ | Adicionar token BOS (Beginning of Sequence) |
| `add_eos` | `bool` | `False` | ❌ | Adicionar token EOS (End of Sequence) |

**Retorna:**

| Tipo | Descrição |
|------|-----------|
| `List[int]` | Lista de token IDs |

**Exemplo:**

```python
# Exemplo 1: Encode padrão (com BOS)
tokens = generator.encode("Hello, world!")
print(tokens)  # [151643, 198, 3970, 13, 12935, 30]

# Exemplo 2: Encode sem BOS
tokens = generator.encode("Hello, world!", add_bos=False)

# Exemplo 3: Encode com EOS
tokens = generator.encode("Hello, world!", add_bos=True, add_eos=True)
```

---

#### Método: `decode()`

**Propósito:** Decodificar token IDs para texto.

```python
def decode(
    self,
    tokens: List[int]
) -> str
```

**Parâmetros:**

| Parâmetro | Tipo | Default | Obrigatório | Descrição |
|-----------|------|---------|-------------|-----------|
| `tokens` | `List[int]` | - | ✅ | Lista de token IDs |

**Retorna:**

| Tipo | Descrição |
|------|-----------|
| `str` | Texto decodificado |

**Exemplo:**

```python
# Exemplo 1: Decode simples
tokens = [151643, 198, 3970, 13, 12935, 30]
text = generator.decode(tokens)
print(text)  # "Hello, world!"

# Exemplo 2: Decode de tokens gerados
input_tokens = generator.encode("Hello")
output_tokens = generator.encode(" world")
all_tokens = input_tokens + output_tokens
text = generator.decode(all_tokens)
```

---

#### Atributos Públicos

| Atributo | Tipo | Descrição |
|----------|------|-----------|
| `model_path` | `str` | Caminho para o modelo |
| `max_new_tokens` | `int` | Default de tokens para geração |
| `device` | `str` | Dispositivo em uso ('cpu' ou 'cuda') |
| `hardware_info` | `HardwareInfo` | Informações do hardware detectado |
| `config` | `HardwareConfig` | Configuração baseada em hardware |

**Exemplo:**

```python
print(f"Modelo: {generator.model_path}")
print(f"Device: {generator.device}")
print(f"Hardware: {generator.hardware_info}")
print(f"Config: {generator.config}")

# Acesso detalhado ao hardware
print(f"  RAM: {generator.hardware_info.ram_gb} GB")
print(f"  VRAM: {generator.hardware_info.vram_gb} GB")
print(f"  CPU Threads: {generator.hardware_info.cpu_threads}")
print(f"  Has CUDA: {generator.hardware_info.has_cuda}")
print(f"  Classification: {generator.hardware_info.classification}")
```

---

### Classes de Suporte (Dataclasses)

#### HardwareInfo

**Propósito:** Armazenar informações do hardware detectado.

```python
@dataclass
class HardwareInfo:
    ram_gb: float              # RAM total em GB
    vram_gb: float             # VRAM total em GB
    cpu_threads: int           # Número de threads CPU
    has_cuda: bool             # Se CUDA está disponível
    classification: str        # 'low', 'medium', ou 'high'
```

**Exemplo:**

```python
info = generator.hardware_info
print(f"RAM: {info.ram_gb} GB")
print(f"VRAM: {info.vram_gb} GB")
print(f"Classificação: {info.classification}")
```

---

#### HardwareConfig

**Propósito:** Configuração de parâmetros baseada em hardware.

```python
@dataclass
class HardwareConfig:
    batch_size: int              # Batch size para geração
    speculative_k: int           # Tokens para speculative decoding
    kv_cache_size: int           # Tamanho do KV cache
    token_cache_size: int        # Tamanho do token cache
    enable_flash_attn: bool      # Se Flash Attention está habilitado
    enable_gqa: bool             # Se GQA está habilitado
```

**Exemplo:**

```python
config = generator.config
print(f"Batch Size: {config.batch_size}")
print(f"Speculative K: {config.speculative_k}")
print(f"KV Cache Size: {config.kv_cache_size}")
```

---

#### GenerationConfig

**Propósito:** Configuração de geração.

```python
@dataclass
class GenerationConfig:
    max_new_tokens: int = 512       # Máximo de tokens
    temperature: float = 0.7        # Temperatura
    top_p: float = 0.9              # Top-p
    top_k: int = 40                 # Top-k
    repetition_penalty: float = 1.1 # Penalidade de repetição
    do_sample: bool = True          # Usar sampling
    seed: int = 42                  # Seed para reproducibilidade
    add_bos: bool = True            # Adicionar BOS
    add_eos: bool = False           # Adicionar EOS
```

**Exemplo:**

```python
config = GenerationConfig(
    max_new_tokens=100,
    temperature=0.8,
    top_p=0.9
)
```

---

## APIs Deprecated

### Qwen3VLInferencePipeline (DEPRECATED)

**Status:** ⚠️ Deprecated - Será removida na versão 2.0  
**Arquivo:** `src/inference_pio/models/qwen3_vl_2b/inference_pipeline.py`

**Nota:** Use `Qwen3VLGenerator` em vez desta classe.

#### Classe: Qwen3VLInferencePipeline

**Propósito:** API unificada de inferência (versão antiga).

**Modos Suportados:**
- `'standard'`: Modelo completo em memória (mais rápido)
- `'lazy'`: Lazy loading com mmap (menos memória)
- `'batched'`: Continuous batching
- `'adaptive'`: Decisão automática GPU/CPU

```python
from inference_pio.models.qwen3_vl_2b import Qwen3VLInferencePipeline

pipeline = Qwen3VLInferencePipeline(
    model_path="H:/Qwen3-VL-2B-Instruct/model.safetensors",
    vocab_path="H:/Qwen3-VL-2B-Instruct/vocab.json",
    mode='standard',  # 'standard', 'lazy', 'batched', 'adaptive'
    device='cpu',
    max_batch_size=16
)
```

---

#### Construtor: `__init__()`

```python
def __init__(
    self,
    model_path: str,
    vocab_path: str,
    mode: Literal['standard', 'lazy', 'batched', 'adaptive'] = 'standard',
    device: str = 'cpu',
    max_batch_size: int = 16,
    **kwargs
)
```

**Parâmetros:**

| Parâmetro | Tipo | Default | Descrição |
|-----------|------|---------|-----------|
| `model_path` | `str` | - | Caminho para model.safetensors |
| `vocab_path` | `str` | - | Caminho para vocab.json |
| `mode` | `Literal` | `'standard'` | Modo de inferência |
| `device` | `str` | `'cpu'` | Dispositivo ('cpu' ou 'cuda') |
| `max_batch_size` | `int` | `16` | Batch size máximo |

**Exceções:**

| Exceção | Condição |
|---------|----------|
| `ValueError` | Modo desconhecido |

---

#### Método: `__call__()`

**Propósito:** Gerar texto (callable interface).

```python
def __call__(
    self,
    text: Union[str, List[str]],
    max_new_tokens: int = 100,
    temperature: float = 0.7,
    top_p: float = 0.9,
    top_k: int = 40,
    **kwargs
) -> Union[str, List[str]]
```

**Parâmetros:**

| Parâmetro | Tipo | Default | Descrição |
|-----------|------|---------|-----------|
| `text` | `Union[str, List[str]]` | - | Prompt ou lista de prompts |
| `max_new_tokens` | `int` | `100` | Máximo de tokens |
| `temperature` | `float` | `0.7` | Temperatura |
| `top_p` | `float` | `0.9` | Top-p |
| `top_k` | `int` | `40` | Top-k |

**Retorna:**

| Tipo | Descrição |
|------|-----------|
| `Union[str, List[str]]` | Texto gerado (str se input str, List[str] se input List[str]) |

**Exemplo:**

```python
# Single prompt
output = pipeline("Hello, world!", max_new_tokens=50)

# Batch
outputs = pipeline(["Prompt 1", "Prompt 2"], max_new_tokens=50)
```

---

#### Método: `generate()`

**Propósito:** Alias para `__call__()`.

```python
def generate(
    self,
    text: str,
    max_new_tokens: int = 100,
    **kwargs
) -> str
```

**Exemplo:**

```python
output = pipeline.generate("Hello", max_new_tokens=100)
```

---

## APIs Internas

### ContinuousBatchGenerator

**Status:** 🔒 Uso Interno - Não usar diretamente  
**Arquivo:** `src/inference_pio/models/qwen3_vl_2b/generator.py`

**Nota:** Esta classe é usada internamente pelo `Qwen3VLGenerator`. Use `Qwen3VLGenerator` em vez desta classe.

#### Classe: ContinuousBatchGenerator

**Propósito:** Gerenciador de batch contínuo para geração eficiente.

```python
from inference_pio.models.qwen3_vl_2b.generator import ContinuousBatchGenerator

generator = ContinuousBatchGenerator(
    model=model,  # Instância de Qwen3VL2BModel
    max_batch_size=16,
    max_seq_len=512,
    use_kv_cache_manager=True,
    use_token_cache=True,
    use_speculative_decoding=False
)
```

---

#### Construtor: `__init__()`

```python
def __init__(
    self,
    model: Any,
    max_batch_size: int = 16,
    max_seq_len: int = 512,
    use_kv_cache_manager: bool = True,
    use_token_cache: bool = True,
    use_speculative_decoding: bool = False
)
```

**Parâmetros:**

| Parâmetro | Tipo | Default | Descrição |
|-----------|------|---------|-----------|
| `model` | `Any` | - | Instância do modelo |
| `max_batch_size` | `int` | `16` | Batch size máximo |
| `max_seq_len` | `int` | `512` | Sequence length máximo |
| `use_kv_cache_manager` | `bool` | `True` | Usar KV Cache Manager |
| `use_token_cache` | `bool` | `True` | Usar Token Cache |
| `use_speculative_decoding` | `bool` | `False` | Usar Speculative Decoding |

---

#### Método: `add_request()`

**Propósito:** Adicionar nova requisição de geração.

```python
def add_request(
    self,
    input_ids: Tensor,
    request_id: str,
    max_new_tokens: int = 100,
    temperature: float = 1.0,
    top_k: int = 50,
    top_p: float = 0.9,
    pixel_values: Optional[Tensor] = None,
    image_grid_thw: Optional[Tuple[int, int, int]] = None,
    video_grid_thw: Optional[Tuple[int, int, int]] = None,
    use_speculative: bool = False
) -> bool
```

**Parâmetros:**

| Parâmetro | Tipo | Default | Descrição |
|-----------|------|---------|-----------|
| `input_ids` | `Tensor` | - | Token IDs de entrada |
| `request_id` | `str` | - | Identificador único |
| `max_new_tokens` | `int` | `100` | Máximo de tokens |
| `temperature` | `float` | `1.0` | Temperatura |
| `top_k` | `int` | `50` | Top-k |
| `top_p` | `float` | `0.9` | Top-p |
| `pixel_values` | `Optional[Tensor]` | `None` | Input de visão (opcional) |
| `image_grid_thw` | `Optional[Tuple]` | `None` | Dimensões da imagem |
| `video_grid_thw` | `Optional[Tuple]` | `None` | Dimensões do vídeo |
| `use_speculative` | `bool` | `False` | Usar speculative decoding |

**Retorna:**

| Tipo | Descrição |
|------|-----------|
| `bool` | True se adicionado, False se batch cheio |

---

#### Método: `generate_step()`

**Propósito:** Gerar um token para todas as sequências ativas.

```python
def generate_step(self) -> List[GenerationResult]
```

**Retorna:**

| Tipo | Descrição |
|------|-----------|
| `List[GenerationResult]` | Lista de resultados completados |

---

#### Método: `generate_all()`

**Propósito:** Gerar todas as requisições até completarem.

```python
def generate_all(
    self,
    requests: List[Tuple[str, Tensor]],
    max_new_tokens: int = 100,
    temperature: float = 1.0,
    top_k: int = 50,
    top_p: float = 0.9
) -> List[GenerationResult]
```

**Parâmetros:**

| Parâmetro | Tipo | Default | Descrição |
|-----------|------|---------|-----------|
| `requests` | `List[Tuple[str, Tensor]]` | - | Lista de (request_id, input_ids) |
| `max_new_tokens` | `int` | `100` | Máximo de tokens |
| `temperature` | `float` | `1.0` | Temperatura |
| `top_k` | `int` | `50` | Top-k |
| `top_p` | `float` | `0.9` | Top-p |

**Retorna:**

| Tipo | Descrição |
|------|-----------|
| `List[GenerationResult]` | Lista de resultados |

---

#### Método: `get_stats()`

**Propósito:** Obter estatísticas do generator.

```python
def get_stats(self) -> Dict[str, Any]
```

**Retorna:**

| Tipo | Descrição |
|------|-----------|
| `Dict[str, Any]` | Dicionário com estatísticas |

**Estatísticas:**
- `total_requests`: Total de requisições
- `completed_requests`: Requisições completadas
- `total_tokens_generated`: Total de tokens gerados
- `kv_cache_hits`: Hits no KV cache
- `token_cache_hits`: Hits no token cache

---

#### Método: `clear()`

**Propósito:** Limpar todos os recursos.

```python
def clear(self)
```

**Comportamento:**
- Libera pools do KV Cache Manager
- Limpa token cache
- Limpa sequências ativas e completadas

---

### Classes de Dados Internas

#### GenerationRequest

**Propósito:** Representar uma requisição de geração.

```python
@dataclass
class GenerationRequest:
    request_id: str
    input_ids: Tensor
    output_ids: List[int] = field(default_factory=list)
    kv_cache: Optional[Any] = field(default=None)
    token_cache_hash: Optional[int] = field(default=None)
    is_done: bool = False
    max_new_tokens: int = 100
    temperature: float = 1.0
    top_k: int = 50
    top_p: float = 0.9
    pixels_processed: bool = False
    pixel_values: Optional[Tensor] = None
    image_grid_thw: Optional[Tuple[int, int, int]] = None
    video_grid_thw: Optional[Tuple[int, int, int]] = None
    use_speculative: bool = False
    num_draft_tokens: int = 4
    draft_tokens: List[int] = field(default_factory=list)
```

---

#### GenerationResult

**Propósito:** Representar um resultado de geração completado.

```python
@dataclass
class GenerationResult:
    request_id: str
    output_ids: List[int]
    output_tensor: Tensor
    num_tokens: int
    tokens_accepted: int = 0  # Para speculative decoding
    speedup_factor: float = 1.0  # Para speculative decoding
```

---

#### BatchedGenerationRequest

**Propósito:** Helper para criar requisições em batch.

```python
class BatchedGenerationRequest:
    def __init__(self):
        self.requests: List[Tuple[str, Tensor]] = []

    def add(
        self,
        request_id: str,
        input_ids: Tensor,
        **kwargs
    ):
        """Adicionar requisição ao batch."""
        self.requests.append((request_id, input_ids))
        return self

    def clear(self):
        """Limpar todas requisições."""
        self.requests = []
```

**Exemplo:**

```python
batch = BatchedGenerationRequest()
batch.add("req1", input_ids_1)
batch.add("req2", input_ids_2)

results = generator.generate_all(batch.requests)
```

---

## Estrutura de Dados

### Tensor

**Propósito:** Classe base para tensores.

**Arquivo:** `src/inference_pio/core/engine/backend.py`

```python
from inference_pio.core.engine.backend import Tensor

# Criar tensor
tensor = Tensor([1, 2, 3, 4, 5])

# Criar tensor 2D
tensor_2d = Tensor([[1, 2], [3, 4]])

# Acessar dados
data = tensor.data  # Lista de floats

# Shape
shape = tensor.shape  # [dim0, dim1, ...]

# Slice
sliced = tensor.slice([0, 0], [1, 2])  # [start], [size]
```

---

## Comportamentos Importantes

### 1. Validação de DLLs no Startup

O `Qwen3VLGenerator` valida **todas** as DLLs obrigatórias ao inicializar:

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

**Comportamento:** Se alguma DLL faltar, levanta `RuntimeError` imediatamente.

---

### 2. Detecção Automática de Hardware

O hardware é detectado e classificado automaticamente:

| Classe | RAM+VRAM | Configuração |
|--------|----------|--------------|
| `low` | 2-4GB | batch_size=1, speculative_k=2 |
| `medium` | 4-8GB | batch_size=8, speculative_k=4 |
| `high` | 8GB+ | batch_size=16, speculative_k=6 |

**Comportamento:** A classificação determina todos os parâmetros de performance.

---

### 3. Memory Guardian (Proteção Dinâmica)

Monitoramento de memória em tempo real:

| Uso de Memória | Ação |
|----------------|------|
| >90% do limite | Reduz batch size para 1 (crítico) |
| >70% do limite | Reduz speculative k |
| >50% do limite | Mantém configurações atuais |

**Comportamento:** Ajustes acontecem automaticamente durante geração.

---

### 4. Pipeline Heterogêneo (GPU+CPU)

Quando GPU disponível, usa pipeline heterogêneo:

- **Layers 0-10:** GPU (CUDA kernels)
- **Layers 11-27:** CPU (fallback)

**Comportamento:** Configuração automática baseada em VRAM disponível.

---

### 5. Tokenizer com Fallback

O tokenizer usa `vocab.json` do diretório do modelo:

**Comportamento:**
- Procura `vocab.json` no mesmo diretório que `model.safetensors`
- Se não encontrado, levanta `FileNotFoundError`
- Suporta tokens BOS e EOS

---

## Resumo das APIs

### APIs Públicas (Recomendadas)

| API | Status | Uso |
|-----|--------|-----|
| `Qwen3VLGenerator` | ✅ Ativa | **USE ESTA** para todas as inferências |

### APIs Deprecated

| API | Status | Migração |
|-----|--------|----------|
| `Qwen3VLInferencePipeline` | ⚠️ Deprecated | Use `Qwen3VLGenerator` |

### APIs Internas

| API | Status | Uso |
|-----|--------|-----|
| `ContinuousBatchGenerator` | 🔒 Interna | Uso interno apenas |
| `Qwen3VL2BModel` | 🔒 Interna | Uso interno apenas |
| `GenerationRequest` | 🔒 Interna | Uso interno apenas |
| `GenerationResult` | 🔒 Interna | Uso interno apenas |
| `BatchedGenerationRequest` | 🔒 Interna | Uso interno apenas |

---

## Próximos Passos (Refatoração)

Durante a refatoração em 4 fases:

1. **Preservar** todas as APIs públicas documentadas aqui
2. **Manter** compatibilidade com comportamentos descritos
3. **Atualizar** documentação se algum comportamento mudar
4. **Marcar** APIs deprecated claramente

---

**Documento Criado:** 2026-03-12  
**Última Atualização:** 2026-03-12  
**Próxima Revisão:** Após cada fase da refatoração
