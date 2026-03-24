# Qwen3VLGenerator - Documentação

## Visão Geral

`Qwen3VLGenerator` é a API unificada e simplificada para inferência do modelo Qwen3-VL-2B. Todas as otimizações são ativadas automaticamente, sem necessidade de configuração manual.

## Instalação

Certifique-se de que todas as DLLs obrigatórias estão presentes:

```
libswiglu_tensor_direct.dll
attention_tensor_direct.dll
libkv_cache_manager.dll
libtoken_cache.dll
libspeculative_decode.dll
memory_guardian.dll
```

## Uso Básico

### Importação

```python
from inference_pio.models.qwen3_vl_2b import Qwen3VLGenerator
```

### Inicialização

```python
generator = Qwen3VLGenerator(
    model_path="path/to/model.safetensors",
    device='auto',  # 'auto', 'cpu', ou 'cuda'
    max_new_tokens=100
)
```

### Geração de Texto

```python
# Geração simples
output = generator.generate("Hello, how are you?")

# Geração com parâmetros customizados
output = generator.generate(
    "Explain quantum computing",
    max_new_tokens=200,
    temperature=0.7,
    top_p=0.9,
    top_k=40
)
```

### Geração em Batch

```python
prompts = [
    "The capital of France is",
    "The speed of light is",
    "Python is a",
]

results = generator.generate_batch(
    prompts,
    max_new_tokens=50,
    temperature=0.7
)

for prompt, result in zip(prompts, results):
    print(f"{prompt} → {result}")
```

## API Reference

### `__init__(model_path, device='auto', max_new_tokens=100)`

Inicializa o generator com todas otimizações ativadas.

**Parâmetros:**
- `model_path` (str): Caminho para o modelo (model.safetensors ou diretório)
- `device` (str): Dispositivo para execução ('auto', 'cpu', 'cuda'). Default: 'auto'
- `max_new_tokens` (int): Número máximo de tokens para geração. Default: 100

**Exceções:**
- `RuntimeError`: Se alguma DLL obrigatória faltar
- `FileNotFoundError`: Se o modelo não existir

### `generate(text, max_new_tokens=None, temperature=0.7, top_p=0.9, top_k=40, **kwargs)`

Gera texto a partir de um prompt.

**Parâmetros:**
- `text` (str): Prompt de entrada
- `max_new_tokens` (int, optional): Máximo de tokens. Default: valor do __init__
- `temperature` (float): Temperatura de sampling (0.0-2.0). Default: 0.7
- `top_p` (float): Top-p (nucleus) sampling. Default: 0.9
- `top_k` (int): Top-k sampling. Default: 40
- `**kwargs`: Argumentos adicionais

**Retorna:**
- `str`: Texto gerado

### `generate_batch(texts, max_new_tokens=None, temperature=0.7, top_p=0.9, top_k=40, **kwargs)`

Gera texto para múltiplos prompts em batch.

**Parâmetros:**
- `texts` (List[str]): Lista de prompts
- `max_new_tokens` (int, optional): Máximo de tokens
- `temperature` (float): Temperatura
- `top_p` (float): Top-p
- `top_k` (int): Top-k
- `**kwargs`: Argumentos adicionais

**Retorna:**
- `List[str]`: Lista de textos gerados

### `encode(text, add_bos=True, add_eos=False)`

Codifica texto para token IDs.

**Parâmetros:**
- `text` (str): Texto de entrada
- `add_bos` (bool): Adicionar token BOS. Default: True
- `add_eos` (bool): Adicionar token EOS. Default: False

**Retorna:**
- `List[int]`: Lista de token IDs

### `decode(tokens)`

Decodifica token IDs para texto.

**Parâmetros:**
- `tokens` (List[int]): Lista de token IDs

**Retorna:**
- `str`: Texto decodificado

## Otimizações Automáticas

Todas as seguintes otimizações são ativadas automaticamente:

### 1. C++ MLP (libswiglu_tensor_direct.dll)
- Implementação C++ otimizada para camadas MLP
- Usa instruções AVX2/AVX-512
- Speedup: 1.5-2x

### 2. C++ Attention (attention_tensor_direct.dll)
- Implementação C++ otimizada para atenção
- Flash Attention 2 quando disponível
- Speedup: 2-3x

### 3. KV Cache Manager (libkv_cache_manager.dll)
- Gerencia cache de Key/Value para geração
- Evita recomputação de tokens anteriores
- Speedup: 1.5-2x em geração longa

### 4. Token Cache (libtoken_cache.dll)
- Cache LRU para prompts repetidos
- Ideal para conversas multi-turn
- Speedup: 2-5x para prompts repetidos

### 5. Speculative Decoding (libspeculative_decode.dll)
- Draft model gera k tokens especulativos
- Target model verifica em paralelo
- Speedup: 2-3x dependendo da taxa de aceitação

### 6. Continuous Batching
- Processa múltiplas requisições em batch
- Maximiza utilização de hardware
- Speedup: 3-5x para múltiplos prompts

### 7. Memory Guardian (memory_guardian.dll)
- Monitora uso de memória
- Previne out-of-memory errors
- Gerencia garbage collection

## Detecção Automática de Hardware

O generator detecta automaticamente o hardware e configura os parâmetros:

### Hardware Baixo (2-4GB RAM)
```python
batch_size = 1
speculative_k = 2
kv_cache_size = 256
token_cache_size = 1000
enable_flash_attn = False
```

### Hardware Médio (4-8GB RAM)
```python
batch_size = 8
speculative_k = 4
kv_cache_size = 512
token_cache_size = 5000
enable_flash_attn = True
```

### Hardware Alto (8GB+ RAM)
```python
batch_size = 16
speculative_k = 6
kv_cache_size = 1024
token_cache_size = 10000
enable_flash_attn = True
```

## Tratamento de Erros

### DLLs Faltando

```python
try:
    generator = Qwen3VLGenerator(model_path="path/to/model")
except RuntimeError as e:
    print(f"Erro: DLLs faltando - {e}")
    # Solução: Rebuild das DLLs C++
```

### Modelo Não Encontrado

```python
try:
    generator = Qwen3VLGenerator(model_path="path/invalido")
except FileNotFoundError as e:
    print(f"Erro: Modelo não encontrado - {e}")
    # Solução: Verificar caminho do modelo
```

### Out of Memory

```python
try:
    output = generator.generate(prompt, max_new_tokens=10000)
except MemoryError as e:
    print(f"Erro: Memória insuficiente - {e}")
    # Solução: Reduzir max_new_tokens
```

## Exemplos Completos

### Exemplo 1: Geração Simples

```python
from inference_pio.models.qwen3_vl_2b import Qwen3VLGenerator

generator = Qwen3VLGenerator(
    model_path="H:/Qwen3-VL-2B-Instruct/model.safetensors"
)

response = generator.generate("Hello, how are you?")
print(response)
```

### Exemplo 2: Geração em Batch

```python
from inference_pio.models.qwen3_vl_2b import Qwen3VLGenerator

generator = Qwen3VLGenerator(
    model_path="H:/Qwen3-VL-2B-Instruct/model.safetensors"
)

prompts = [
    "Explain machine learning",
    "What is the capital of Brazil?",
    "Write a haiku about coding",
]

results = generator.generate_batch(prompts, max_new_tokens=100)

for prompt, result in zip(prompts, results):
    print(f"Q: {prompt}")
    print(f"A: {result}\n")
```

### Exemplo 3: Diferentes Temperaturas

```python
from inference_pio.models.qwen3_vl_2b import Qwen3VLGenerator

generator = Qwen3VLGenerator(
    model_path="H:/Qwen3-VL-2B-Instruct/model.safetensors"
)

prompt = "The future of AI is"

for temp in [0.1, 0.5, 0.7, 1.0]:
    output = generator.generate(
        prompt,
        max_new_tokens=50,
        temperature=temp
    )
    print(f"Temperature {temp}: {output[:100]}...")
```

### Exemplo 4: Logging Detalhado

```python
import logging
from inference_pio.models.qwen3_vl_2b import Qwen3VLGenerator

# Configurar logging
logging.basicConfig(level=logging.DEBUG)

generator = Qwen3VLGenerator(
    model_path="H:/Qwen3-VL-2B-Instruct/model.safetensors"
)

# Logging detalhado durante geração
output = generator.generate(
    "Explain quantum computing",
    max_new_tokens=100,
    verbose=True  # Habilita logging detalhado
)
```

## Performance

### Benchmarks Típicos

| Hardware | Tokens/sec | Memory |
|----------|------------|--------|
| CPU (8GB) | 15-25 | 6-8GB |
| GPU (RTX 3060) | 50-80 | 4-6GB |
| GPU (RTX 4090) | 100-150 | 4-6GB |

### Dicas de Otimização

1. **Use GPU quando disponível**: `device='auto'` detecta automaticamente
2. **Ajuste batch_size**: Hardware alto pode usar batch_size=16+
3. **Use speculative decoding**: Ativado por padrão (k=2-6)
4. **Cache para prompts repetidos**: Token Cache ativado automaticamente

## Troubleshooting

### Problema: DLLs não encontradas

**Solução:**
```bash
# Rebuild das DLLs
cd src/inference_pio/plugins/common
mkdir build && cd build
cmake ..
cmake --build . --config Release
```

### Problema: Out of memory

**Solução:**
```python
# Reduzir max_new_tokens
output = generator.generate(prompt, max_new_tokens=50)

# Ou usar device='cpu' se VRAM insuficiente
generator = Qwen3VLGenerator(model_path="...", device='cpu')
```

### Problema: Geração lenta

**Solução:**
```python
# Verificar se GPU está sendo usada
import logging
logging.basicConfig(level=logging.INFO)

generator = Qwen3VLGenerator(model_path="...")
# Logs mostrarão se GPU ou CPU está sendo usada
```

## Comparação com API Antiga

### API Antiga (Múltiplas Classes)

```python
# Múltiplas APIs confusas
from inference_pio.models.qwen3_vl_2b import Qwen3VLInferencePipeline
from inference_pio.models.qwen3_vl_2b import Qwen3VL2BPlugin
from inference_pio.models.qwen3_vl_2b import ContinuousBatchGenerator

# Múltiplos modos opcionais
pipeline = Qwen3VLInferencePipeline(
    model_path="...",
    vocab_path="...",
    mode='standard',  # ou 'lazy', 'batched', 'adaptive'
    device='cpu'
)
```

### Nova API (Única Classe)

```python
# ÚNICA API simples
from inference_pio.models.qwen3_vl_2b import Qwen3VLGenerator

# Todas otimizações ativadas automaticamente
generator = Qwen3VLGenerator(model_path="...")

# Uso simples
output = generator.generate("Hello")
```

## FAQ

**P: Preciso configurar algo manualmente?**
R: Não. Todas otimizações são ativadas automaticamente.

**P: Posso desativar alguma otimização?**
R: Não. O design é "all-in" para simplicidade.

**P: Como funciona o auto-detect de hardware?**
R: O generator detecta RAM, VRAM, CPU threads e CUDA, então configura os parâmetros automaticamente.

**P: Qual a diferença entre Qwen3VLGenerator e Qwen3VLInferencePipeline?**
R: Qwen3VLGenerator é a API simples recomendada. Qwen3VLInferencePipeline é para casos avançados com múltiplos modos.

## Licença

Apache License 2.0

## Suporte

Para issues, bugs ou feature requests, abra um issue no repositório GitHub.
