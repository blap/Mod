# Tokenizer e Geração Auto-Regressiva - Qwen3-VL-2B

## 📋 Visão Geral

Implementação completa de tokenizer BPE e geração auto-regressiva para o modelo Qwen3-VL-2B.

**Componentes:**
- **Tokenizer C++**: Tokenização BPE de alta performance
- **Generation Engine**: Geração auto-regressiva com sampling
- **Sampling Strategies**: Greedy, Top-K, Top-P, Temperature
- **Python Wrapper**: Interface Python para geração

## 📁 Estrutura de Arquivos

```
src/inference_pio/plugins/
├── common/
│   ├── tokenizer.h              # API C do tokenizer
│   ├── tokenizer.cpp            # Implementação BPE
│   └── ...
├── generation/                   # NOVO: Geração
│   ├── generation.h             # API C de geração
│   ├── generation.cpp           # Auto-regressive generation
│   ├── sampling.h               # Sampling strategies
│   └── sampling.cpp             # Implementação sampling
└── ...

generation_wrapper.py             # Python wrapper
```

## 🚀 Build

### Compilar DLLs

**Windows (MinGW):**
```bash
cd src/inference_pio/plugins/common
g++ -O3 -shared -o libtokenizer.dll tokenizer.cpp -std=c++17

cd ../generation
g++ -O3 -shared -o libgeneration.dll generation.cpp sampling.cpp -std=c++17
g++ -O3 -shared -o libsampling.dll sampling.cpp -std=c++17
```

**Linux:**
```bash
cd src/inference_pio/plugins/common
g++ -O3 -shared -fPIC -o libtokenizer.so tokenizer.cpp -std=c++17

cd ../generation
g++ -O3 -shared -fPIC -o libgeneration.so generation.cpp sampling.cpp -std=c++17
g++ -O3 -shared -fPIC -o libsampling.so sampling.cpp -std=c++17
```

### Pré-requisitos

- C++17 compatible compiler (GCC, Clang, MSVC)
- Vocabulário Qwen3-VL-2B (`vocab.json` ou `vocab.txt`)
- Opcional: Arquivo de merges BPE (`merges.txt`)

## 📖 Uso

### Python (Recomendado)

```python
from generation_wrapper import QwenGeneration

# Inicializar
generator = QwenGeneration(
    model_path="H:/Qwen3-VL-2B-Instruct/model.safetensors",
    vocab_path="vocab.json"
)

# Gerar texto
response = generator.generate(
    prompt="Hello, how are you?",
    max_new_tokens=512,
    temperature=0.7,
    top_p=0.9,
    top_k=40,
    repetition_penalty=1.1
)

print(response)

# Streaming
for char in generator.generate_stream("Tell me a story"):
    print(char, end='', flush=True)

# Estatísticas
stats = generator.get_stats()
print(f"Generated {stats['tokens_generated']} tokens")
print(f"Speed: {stats['tokens_per_sec']:.2f} tokens/sec")
```

### C++ (API Nativa)

```cpp
#include "tokenizer.h"
#include "generation.h"

// Carregar tokenizer
QwenTokenizer* tokenizer = create_tokenizer("vocab.json");

// Criar engine de geração
GenerationEngine* engine = create_generation_engine(model, tokenizer);

// Configurar
GenerationConfig config = get_default_config();
config.max_new_tokens = 512;
config.temperature = 0.7f;
config.top_p = 0.9f;
generation_set_config(engine, config);

// Gerar
size_t output_len;
char* response = generate(engine, "Hello, how are you?", &output_len);

printf("Generated: %s\n", response);

// Cleanup
free_string(response);
destroy_generation_engine(engine);
destroy_tokenizer(tokenizer);
```

### Integração com Lazy Model

```python
from inference_pio.models.qwen3_vl_2b.model_lazy import LazyQwen3VL2BModel

# Carregar modelo lazy
model = LazyQwen3VL2BModel(
    model_path="H:/Qwen3-VL-2B-Instruct",
    device='cpu'
)

# Gerar texto
response = model.generate(
    prompt="Explain what is artificial intelligence",
    max_new_tokens=256,
    temperature=0.7,
    top_p=0.9
)

print(response)
```

## ⚙️ Configurações de Geração

| Parâmetro | Tipo | Default | Descrição |
|-----------|------|---------|-----------|
| `max_new_tokens` | int | 512 | Máximo de tokens a gerar |
| `temperature` | float | 0.7 | Temperatura de sampling (0.0 = greedy) |
| `top_p` | float | 0.9 | Top-p (nucleus) sampling |
| `top_k` | int | 40 | Top-k sampling (-1 = disabled) |
| `repetition_penalty` | float | 1.1 | Penalidade por repetição |
| `do_sample` | bool | True | Usar sampling (False = greedy) |
| `seed` | int | 42 | Seed para RNG |

## 🎯 Sampling Strategies

### Greedy (do_sample=False)
- Seleciona sempre o token com maior logit
- Determinístico
- Útil para tarefas factuais

### Temperature Scaling
- Aplica softmax com temperatura
- Temperatura alta (> 1.0): mais aleatório
- Temperatura baixa (< 1.0): mais conservador

### Top-K Sampling
- Considera apenas K tokens mais prováveis
- Evita tokens de baixa probabilidade
- Bom equilíbrio entre qualidade e diversidade

### Top-P (Nucleus) Sampling
- Considera tokens que somam probabilidade P
- Mais adaptativo que Top-K
- Recomendado para geração criativa

## 📊 Performance Esperada

| Hardware | Tokens/sec | Latência (512 tokens) |
|----------|------------|----------------------|
| CPU (4 cores) | 0.5-2.0 | ~4-15 min |
| CPU (8+ cores, OpenMP) | 2-5 | ~2-4 min |
| GPU (CUDA) | 10-50+ | ~10-60 sec |

**Nota:** Performance varia com seq_len e configurações.

## 🧪 Testes

### Testar Tokenizer

```python
from inference_pio.plugins.common import tokenizer

# Carregar
tok = tokenizer.create_tokenizer(b"vocab.json")

# Encode
tokens = tokenizer.encode(tok, b"Hello world", 1, 1)
print(f"Tokens: {tokens}")

# Decode
text = tokenizer.decode(tok, tokens, 10)
print(f"Text: {text.decode('utf-8')}")

# Cleanup
tokenizer.destroy_tokenizer(tok)
```

### Testar Geração

```python
import pytest
from generation_wrapper import QwenGeneration

def test_generation():
    generator = QwenGeneration(
        model_path="test_model.safetensors",
        vocab_path="test_vocab.json"
    )
    
    response = generator.generate("Test prompt", max_new_tokens=10)
    assert len(response) > 0
    assert isinstance(response, str)

def test_sampling_strategies():
    generator = QwenGeneration(...)
    
    # Greedy
    greedy = generator.generate("Test", do_sample=False)
    
    # Sampling
    sampled = generator.generate("Test", do_sample=True, temperature=1.0)
    
    # Devem ser diferentes
    assert greedy != sampled
```

## 🔧 Troubleshooting

### DLL não carrega

**Erro:** `OSError: [WinError 126] The specified module could not be found`

**Solução:**
1. Verificar se DLLs estão no PATH
2. Copiar DLLs para diretório do script
3. Usar caminho absoluto no `ctypes.CDLL()`

### Tokenizer não carrega vocabulário

**Erro:** `RuntimeError: Failed to load tokenizer`

**Solução:**
1. Verificar formato do arquivo de vocabulário
2. Garantir que há um token por linha
3. Verificar encoding (UTF-8)

### Geração retorna texto vazio

**Causas possíveis:**
1. Tokenizer não inicializado corretamente
2. Modelo não carregado
3. Prompt muito curto

**Solução:**
1. Verificar logs de inicialização
2. Testar tokenizer isoladamente
3. Aumentar `max_new_tokens`

## 📚 Referências

- [Qwen3-VL-2B Model Card](https://huggingface.co/Qwen/Qwen3-VL-2B)
- [BPE Tokenization Paper](https://arxiv.org/abs/1508.07909)
- [Top-P Sampling Paper](https://arxiv.org/abs/1904.09751)

## 📝 License

Apache 2.0

---

**Implementado por:** AI Assistant  
**Data:** 2026-03-07  
**Versão:** 1.0.0
