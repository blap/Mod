# Qwen3VLGenerator - Guia Completo

<!-- Source: src/inference_pio/models/qwen3_vl_2b/qwen3vl_generator.py -->

**Versão:** 1.0.0  
**Data:** 2026-03-09  
**Status:** ✅ Produção

---

## Visão Geral

`Qwen3VLGenerator` é a API unificada e recomendada para inferência com o modelo Qwen3-VL-2B. Todas as otimizações são ativadas automaticamente, proporcionando máxima performance sem configuração manual.

### Por que usar Qwen3VLGenerator?

| Vantagem | Descrição |
|----------|-----------|
| **Simplicidade** | Uma única classe para todas as necessidades de inferência |
| **Otimizações Automáticas** | Todas as otimizações C++ ativadas sem configuração |
| **Detecção de Hardware** | Configura automaticamente baseado em RAM/VRAM |
| **Proteção de Memória** | Memory Guardian ajusta em tempo real |
| **Zero Dependências** | Apenas Python standard library |

---

## Instalação

### Pré-requisitos

1. **Python 3.8+**
2. **Backend C++ compilado**

### Passo 1: Compilar DLLs

```bash
# Navegar para diretório do projeto
cd C:\Users\Admin\Documents\GitHub\Mod

# Compilar todas as DLLs
python scripts/build_all_dlls.py
```

### Passo 2: Validar DLLs

```bash
# Verificar se todas DLLs foram compiladas
python scripts/test_dll_loading.py
```

**DLLs Obrigatórias:**

| DLL | Função |
|-----|--------|
| `libswiglu_tensor_direct.dll` | MLP C++ (2-3x speedup) |
| `attention_tensor_direct.dll` | Attention C++ (2-3x speedup) |
| `libkv_cache_manager.dll` | KV Cache (2-3x speedup) |
| `libtoken_cache.dll` | Token Cache (1.2-1.5x speedup) |
| `libspeculative_decode.dll` | Speculative Decoding (2-3x speedup) |
| `memory_guardian.dll` | Proteção dinâmica de memória |

### Passo 3: Verificar Instalação

```bash
# Teste rápido
python -c "from inference_pio.models.qwen3_vl_2b import Qwen3VLGenerator; print('OK')"
```

---

## Quick Start

### Exemplo Mínimo

```python
from inference_pio.models.qwen3_vl_2b import Qwen3VLGenerator

# Inicializar
generator = Qwen3VLGenerator(
    model_path="H:/Qwen3-VL-2B-Instruct/model.safetensors"
)

# Gerar texto
output = generator.generate("Hello, how are you?", max_new_tokens=100)
print(output)
```

### Exemplo Completo

```python
from inference_pio.models.qwen3_vl_2b import Qwen3VLGenerator

# Inicializar com parâmetros
generator = Qwen3VLGenerator(
    model_path="H:/Qwen3-VL-2B-Instruct/model.safetensors",
    device='auto',  # Auto-detect GPU/CPU
    max_new_tokens=100
)

# Geração com parâmetros customizados
output = generator.generate(
    "Write a story about a robot",
    max_new_tokens=200,
    temperature=0.8,
    top_p=0.9,
    top_k=40
)

print(f"Texto gerado: {output}")
```

---

## API Reference

### Classe: Qwen3VLGenerator

#### Construtor

```python
Qwen3VLGenerator(
    model_path: str,
    device: str = 'auto',
    max_new_tokens: int = 100
)
```

**Parâmetros:**

| Parâmetro | Tipo | Default | Descrição |
|-----------|------|---------|-----------|
| `model_path` | str | - | Caminho para `model.safetensors` ou diretório do modelo |
| `device` | str | `'auto'` | Dispositivo: `'auto'`, `'cpu'`, ou `'cuda'` |
| `max_new_tokens` | int | `100` | Número padrão de tokens para geração |

**Exceções:**

| Exceção | Condição |
|---------|----------|
| `FileNotFoundError` | Modelo não encontrado no caminho especificado |
| `RuntimeError` | DLL obrigatória não encontrada |

**Exemplo:**

```python
# Caminho absoluto para arquivo
generator = Qwen3VLGenerator(
    model_path="H:/Qwen3-VL-2B-Instruct/model.safetensors"
)

# Caminho para diretório (procura model.safetensors automaticamente)
generator = Qwen3VLGenerator(
    model_path="H:/Qwen3-VL-2B-Instruct/"
)

# Forçar CPU
generator = Qwen3VLGenerator(
    model_path="H:/Qwen3-VL-2B-Instruct/model.safetensors",
    device='cpu'
)
```

---

#### Método: generate()

Gera texto a partir de um prompt.

```python
generate(
    text: str,
    max_new_tokens: Optional[int] = None,
    temperature: float = 0.7,
    top_p: float = 0.9,
    top_k: int = 40,
    **kwargs
) -> str
```

**Parâmetros:**

| Parâmetro | Tipo | Default | Descrição |
|-----------|------|---------|-----------|
| `text` | str | - | Prompt de entrada |
| `max_new_tokens` | int | `None` | Máximo de tokens (usa default do construtor se None) |
| `temperature` | float | `0.7` | Temperatura de sampling (0.0 = determinístico, 1.0 = criativo) |
| `top_p` | float | `0.9` | Top-p sampling (nucleus sampling) |
| `top_k` | int | `40` | Top-k sampling (limita escolhas aos k tokens mais prováveis) |

**Retorna:**

| Tipo | Descrição |
|------|-----------|
| `str` | Texto gerado |

**Exemplo:**

```python
# Geração simples
output = generator.generate("The capital of France is")

# Geração com parâmetros
output = generator.generate(
    "Write a haiku about",
    max_new_tokens=50,
    temperature=0.9,  # Mais criativo
    top_p=0.95,
    top_k=50
)

print(output)
```

---

#### Método: generate_batch()

Gera texto para múltiplos prompts em batch.

```python
generate_batch(
    texts: List[str],
    max_new_tokens: Optional[int] = None,
    temperature: float = 0.7,
    top_p: float = 0.9,
    top_k: int = 40,
    **kwargs
) -> List[str]
```

**Parâmetros:**

| Parâmetro | Tipo | Default | Descrição |
|-----------|------|---------|-----------|
| `texts` | List[str] | - | Lista de prompts |
| `max_new_tokens` | int | `None` | Máximo de tokens |
| `temperature` | float | `0.7` | Temperatura |
| `top_p` | float | `0.9` | Top-p |
| `top_k` | int | `40` | Top-k |

**Retorna:**

| Tipo | Descrição |
|------|-----------|
| `List[str]` | Lista de textos gerados |

**Exemplo:**

```python
prompts = [
    "The future of AI is",
    "Once upon a time",
    "In a world where"
]

outputs = generator.generate_batch(prompts, max_new_tokens=50)

for prompt, output in zip(prompts, outputs):
    print(f"Prompt: {prompt}")
    print(f"Output: {output}")
    print("-" * 50)
```

---

#### Método: encode()

Codifica texto para token IDs.

```python
encode(
    text: str,
    add_bos: bool = True,
    add_eos: bool = False
) -> List[int]
```

**Parâmetros:**

| Parâmetro | Tipo | Default | Descrição |
|-----------|------|---------|-----------|
| `text` | str | - | Texto para codificar |
| `add_bos` | bool | `True` | Adicionar token BOS (Beginning of Sequence) |
| `add_eos` | bool | `False` | Adicionar token EOS (End of Sequence) |

**Retorna:**

| Tipo | Descrição |
|------|-----------|
| `List[int]` | Lista de token IDs |

**Exemplo:**

```python
tokens = generator.encode("Hello, world!")
print(f"Token IDs: {tokens}")
```

---

#### Método: decode()

Decodifica token IDs para texto.

```python
decode(tokens: List[int]) -> str
```

**Parâmetros:**

| Parâmetro | Tipo | Default | Descrição |
|-----------|------|---------|-----------|
| `tokens` | List[int] | - | Lista de token IDs |

**Retorna:**

| Tipo | Descrição |
|------|-----------|
| `str` | Texto decodificado |

**Exemplo:**

```python
tokens = [1, 2, 3, 4, 5]
text = generator.decode(tokens)
print(f"Texto: {text}")
```

---

## Configuração Automática de Hardware

O `Qwen3VLGenerator` detecta automaticamente seu hardware e configura os parâmetros para máxima performance.

### Classificação de Hardware

| Classe | RAM+VRAM | Batch Size | Speculative K | KV Cache | Token Cache |
|--------|----------|------------|---------------|----------|-------------|
| **Baixo** | 2-4GB | 1 | 2 | 256 | 1000 |
| **Médio** | 4-8GB | 8 | 4 | 512 | 5000 |
| **Alto** | 8GB+ | 16 | 6 | 1024 | 10000 |

### Exemplo de Detecção

```python
from inference_pio.models.qwen3_vl_2b import Qwen3VLGenerator

generator = Qwen3VLGenerator(model_path="model.safetensors")

# Logs mostram detecção:
# ✓ Qwen3VLGenerator inicializado com sucesso em cuda
#   Hardware: RAM=16.0GB, VRAM=6.0GB, CPU Threads=8
#   Config: batch_size=16, speculative_k=6
#   Memory Guardian: ATIVO (limite=11264MB)
```

### Ajuste Dinâmico (Memory Guardian)

O Memory Guardian monitora memória em tempo real e ajusta:

| Uso de Memória | Ação |
|----------------|------|
| >90% | Reduz batch size para 1 (crítico) |
| >70% | Reduz speculative decoding |
| >50% | Mantém configurações atuais |

---

## Otimizações Incluídas

Todas as otimizações abaixo são ativadas **automaticamente**:

### 1. C++ MLP (2-3x speedup)

Operações de MLP (Multi-Layer Perceptron) implementadas em C++:

```python
# Automático - sem configuração necessária
# Usa libswiglu_tensor_direct.dll
```

### 2. C++ Attention (2-3x speedup)

Operações de atenção implementadas em C++:

```python
# Automático - sem configuração necessária
# Usa attention_tensor_direct.dll
```

### 3. KV Cache Manager (2-3x speedup)

Cache de key-value para geração incremental:

```python
# Automático - configurado baseado em hardware
# Usa libkv_cache_manager.dll
# Tamanho: 256-1024 slots (baseado em hardware)
```

### 4. Token Cache (1.2-1.5x speedup)

Cache de tokens frequentes:

```python
# Automático - configurado baseado em hardware
# Usa libtoken_cache.dll
# Tamanho: 1000-10000 tokens (baseado em hardware)
```

### 5. Speculative Decoding (2-3x speedup)

Geração especulativa com draft model:

```python
# Automático - configurado baseado em hardware
# Usa libspeculative_decode.dll
# K: 2-6 tokens especulativos (baseado em hardware)
```

### 6. Continuous Batching (5x throughput)

Processamento eficiente de múltiplos prompts:

```python
# Automático - habilitado para generate_batch()
# Batch size: 1-16 (baseado em hardware)
```

### 7. Memory Guardian (proteção dinâmica)

Monitoramento e proteção de memória em tempo real:

```python
# Automático - usa memory_guardian.dll
# Ajusta batch size e speculative k dinamicamente
```

---

## Performance Tuning

### Ajustando Temperatura

```python
# Baixa temperatura (0.1-0.3): Mais determinístico
output = generator.generate(
    "The capital of France is",
    temperature=0.1
)
# Resultado: "Paris"

# Temperatura média (0.7): Balanceado
output = generator.generate(
    "Write a story",
    temperature=0.7
)

# Alta temperatura (0.9-1.0): Mais criativo
output = generator.generate(
    "Write a poem",
    temperature=0.9
)
```

### Ajustando Top-K e Top-P

```python
# Top-K baixo (10-20): Mais focado
output = generator.generate(
    "Explain quantum physics",
    top_k=20
)

# Top-K alto (50-100): Mais variado
output = generator.generate(
    "Write a creative story",
    top_k=80
)

# Top-P baixo (0.7-0.8): Mais conservador
output = generator.generate(
    "Factual answer needed",
    top_p=0.8
)

# Top-P alto (0.9-0.95): Mais exploratório
output = generator.generate(
    "Brainstorm ideas",
    top_p=0.95
)
```

### Otimizando para Throughput

```python
# Batch grande para máximo throughput
prompts = [f"Question {i}" for i in range(16)]

outputs = generator.generate_batch(
    prompts,
    max_new_tokens=50,
    temperature=0.7
)
```

### Otimizando para Latência

```python
# Batch pequeno para menor latência
output = generator.generate(
    "Urgent question",
    max_new_tokens=100,
    temperature=0.7
)
```

---

## Troubleshooting

### Erro: DLL não encontrada

**Sintoma:**
```
RuntimeError: Required DLL not found: libkv_cache_manager.dll
```

**Causa:** DLLs não compiladas ou não encontradas no PATH.

**Solução:**

```bash
# 1. Compilar todas as DLLs
python scripts/build_all_dlls.py

# 2. Validar carregamento
python scripts/test_dll_loading.py

# 3. Verificar diretório de build
ls build/bin/  # Linux/Mac
dir build\bin\  # Windows
```

### Erro: Out of memory

**Sintoma:**
```
MemoryError: Memory limit exceeded
```

**Causa:** Memória insuficiente para o batch size atual.

**Solução:**

```python
# 1. Reduzir max_new_tokens
output = generator.generate(
    "Long prompt",
    max_new_tokens=50  # Reduzir de 100 para 50
)

# 2. Reduzir batch size
outputs = generator.generate_batch(
    prompts[:4],  # Usar menos prompts
    max_new_tokens=50
)

# 3. Fechar outros programas
# 4. Usar device='cpu' se VRAM insuficiente
generator = Qwen3VLGenerator(
    model_path="model.safetensors",
    device='cpu'  # Forçar CPU
)
```

### Erro: Modelo não encontrado

**Sintoma:**
```
FileNotFoundError: Modelo não encontrado em: H:/Qwen3-VL-2B-Instruct/model.safetensors
```

**Causa:** Caminho do modelo incorreto.

**Solução:**

```python
# 1. Verificar existência do arquivo
import os
print(os.path.exists("H:/Qwen3-VL-2B-Instruct/model.safetensors"))

# 2. Usar caminho correto
generator = Qwen3VLGenerator(
    model_path="C:/caminho/correto/model.safetensors"
)

# 3. Usar diretório (procura model.safetensors automaticamente)
generator = Qwen3VLGenerator(
    model_path="H:/Qwen3-VL-2B-Instruct/"
)
```

### Erro: Geração lenta

**Sintoma:** Geração < 5 tokens/segundo.

**Causa:** CPU antiga ou configurações subótimas.

**Solução:**

```python
# 1. Usar GPU se disponível
generator = Qwen3VLGenerator(
    model_path="model.safetensors",
    device='cuda'  # Forçar GPU
)

# 2. Reduzir max_new_tokens
output = generator.generate(prompt, max_new_tokens=50)

# 3. Verificar se DLLs estão carregadas
# Logs devem mostrar:
#   ✓ C++ MLP: ATIVADO
#   ✓ C++ Attention: ATIVADO
```

### Erro: Tokenizer não encontrado

**Sintoma:**
```
FileNotFoundError: vocab.json não encontrado
```

**Causa:** Arquivo vocab.json ausente.

**Solução:**

```python
# 1. Verificar diretório do modelo
ls H:/Qwen3-VL-2B-Instruct/vocab.json

# 2. Copiar vocab.json para diretório do modelo
# 3. Usar tokenizer fallback (se disponível)
```

---

## Exemplos Avançados

### Exemplo 1: Geração Iterativa

```python
from inference_pio.models.qwen3_vl_2b import Qwen3VLGenerator

generator = Qwen3VLGenerator(model_path="model.safetensors")

# Geração iterativa (estilo conversacional)
history = []

for i in range(5):
    prompt = f"Continue a história: {' '.join(history)}"
    output = generator.generate(prompt, max_new_tokens=50)
    history.append(output)
    print(f"Iteração {i+1}: {output}")
```

### Exemplo 2: Geração com Validação

```python
def generate_with_validation(generator, prompt, max_retries=3):
    """Gera texto com validação de qualidade."""
    for i in range(max_retries):
        output = generator.generate(
            prompt,
            max_new_tokens=100,
            temperature=0.7 + (i * 0.1)  # Aumenta temperatura a cada retry
        )
        
        # Validação simples
        if len(output) > 10 and not output.isspace():
            return output
    
    raise RuntimeError("Falha ao gerar texto válido")

# Uso
output = generate_with_validation(generator, "Write a story")
```

### Exemplo 3: Benchmark de Performance

```python
import time

def benchmark(generator, prompt, num_runs=5):
    """Benchmark de performance."""
    times = []
    
    for i in range(num_runs):
        start = time.time()
        output = generator.generate(prompt, max_new_tokens=50)
        elapsed = time.time() - start
        
        times.append(elapsed)
        tokens_per_sec = 50 / elapsed
        print(f"Run {i+1}: {tokens_per_sec:.2f} tokens/sec")
    
    avg = sum(times) / len(times)
    print(f"\nMédia: {50/avg:.2f} tokens/sec")

# Uso
benchmark(generator, "The future of AI")
```

### Exemplo 4: Processamento em Lote Grande

```python
def process_large_batch(generator, prompts, batch_size=8):
    """Processa lote grande em chunks."""
    all_outputs = []
    
    for i in range(0, len(prompts), batch_size):
        chunk = prompts[i:i + batch_size]
        print(f"Processando chunk {i//batch_size + 1}...")
        
        outputs = generator.generate_batch(chunk, max_new_tokens=50)
        all_outputs.extend(outputs)
    
    return all_outputs

# Uso
prompts = [f"Prompt {i}" for i in range(100)]
outputs = process_large_batch(generator, prompts, batch_size=8)
```

---

## Migração de APIs Antigas

### De Qwen3VLInferencePipeline

**Antes (DEPRECATED):**
```python
from inference_pio.models.qwen3_vl_2b import Qwen3VLInferencePipeline

pipeline = Qwen3VLInferencePipeline(
    model_path="model.safetensors",
    vocab_path="vocab.json",
    mode='batched'
)
output = pipeline("Hello", max_new_tokens=100)
```

**Depois (RECOMMENDED):**
```python
from inference_pio.models.qwen3_vl_2b import Qwen3VLGenerator

generator = Qwen3VLGenerator(model_path="model.safetensors")
output = generator.generate("Hello", max_new_tokens=100)
```

### De Qwen3VL2BModel

**Antes (DEPRECATED):**
```python
from inference_pio.models.qwen3_vl_2b import Qwen3VL2BModel, Qwen3VL2BConfig

config = Qwen3VL2BConfig()
model = Qwen3VL2BModel(config, device='cpu')
# ... setup manual necessário
```

**Depois (RECOMMENDED):**
```python
from inference_pio.models.qwen3_vl_2b import Qwen3VLGenerator

generator = Qwen3VLGenerator(model_path="model.safetensors")
# Setup automático
```

---

## FAQ

### P: Qual a diferença entre Qwen3VLGenerator e Qwen3VLInferencePipeline?

**R:** `Qwen3VLGenerator` é a nova API unificada com todas otimizações ativadas automaticamente. `Qwen3VLInferencePipeline` está obsoleto e será removido na versão 2.0.

### P: Preciso compilar DLLs manualmente?

**R:** Sim, execute `python scripts/build_all_dlls.py` antes do primeiro uso.

### P: Posso usar sem GPU?

**R:** Sim, o `Qwen3VLGenerator` funciona em CPU. Use `device='cpu'` ou `device='auto'`.

### P: Como salvar outputs para arquivo?

**R:** Use Python padrão:
```python
output = generator.generate("Prompt")
with open("output.txt", "w", encoding="utf-8") as f:
    f.write(output)
```

### P: Suporta processamento multimodal (imagem + texto)?

**R:** A versão atual suporta apenas texto. Processamento multimodal será adicionado em versão futura.

---

## Recursos Adicionais

- [README Principal](../../README.md) - Visão geral do projeto
- [README do Modelo](../src/inference_pio/models/qwen3_vl_2b/README.md) - Detalhes do modelo
- [Exemplos](../../examples/qwen3vl_generator_example.py) - Exemplos de uso

---

**Licença:** MIT License
