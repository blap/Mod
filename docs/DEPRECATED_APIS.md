# Deprecated APIs - Inference-PIO

<!-- Source: src/inference_pio/models/qwen3_vl_2b/inference_pipeline.py -->

**Versão:** 1.0.0  
**Data:** 2026-03-12  
**Status:** ⚠️ APIs serão removidas na versão 2.0

---

## Visão Geral

Este documento lista todas as APIs deprecated do Inference-PIO e fornece guias de migração para as novas APIs.

### Timeline de Depreciação

| Versão | Status | Ação |
|--------|--------|------|
| 1.0.0 | ⚠️ Deprecated | APIs marcadas como deprecated |
| 1.x.x | ⚠️ Suportadas | APIs ainda funcionam, mas warnings são exibidos |
| 2.0.0 | ❌ Removidas | APIs serão removidas completamente |

### APIs Deprecated

| API | Status | Substituta |
|-----|--------|------------|
| `Qwen3VLInferencePipeline` | ⚠️ Deprecated | `Qwen3VLGenerator` |
| `Qwen3VL2BModel.generate()` | ⚠️ Deprecated | `Qwen3VLGenerator.generate()` |
| `Qwen3VL2BPlugin` | ⚠️ Deprecated | `Qwen3VLGenerator` |

---

## Qwen3VLInferencePipeline

### Status

⚠️ **DEPRECATED** - Será removido na versão 2.0

**Arquivo:** `src/inference_pio/models/qwen3_vl_2b/inference_pipeline.py`

### Por que foi deprecated?

1. **Complexidade desnecessária:** Múltiplos modos (standard, lazy, batched, adaptive)
2. **Requer vocab_path separado:** Tokenizer deve ser carregado manualmente
3. **Configuração manual:** Usuário precisa escolher modo de inferência
4. **Sem otimizações automáticas:** Otimizações devem ser configuradas manualmente

### Nova API: Qwen3VLGenerator

✅ **RECOMENDADA** - Substitui Qwen3VLInferencePipeline

**Vantagens:**
- ✅ Todas otimizações ativadas automaticamente
- ✅ Tokenizer integrado (não requer vocab_path)
- ✅ Detecção automática de hardware
- ✅ Memory Guardian para proteção dinâmica
- ✅ API mais simples e intuitiva

---

## Guia de Migração

### Migração 1: Uso Básico

#### Código Antigo (DEPRECATED)

```python
from inference_pio.models.qwen3_vl_2b import Qwen3VLInferencePipeline

pipeline = Qwen3VLInferencePipeline(
    model_path="H:/Qwen3-VL-2B-Instruct/model.safetensors",
    vocab_path="H:/Qwen3-VL-2B-Instruct/vocab.json",
    mode='standard'
)

output = pipeline("Hello, world!", max_new_tokens=100)
print(output)
```

#### Código Novo (RECOMENDADO)

```python
from inference_pio.models.qwen3_vl_2b import Qwen3VLGenerator

generator = Qwen3VLGenerator(
    model_path="H:/Qwen3-VL-2B-Instruct/model.safetensors"
    # vocab_path não é mais necessário!
)

output = generator.generate("Hello, world!", max_new_tokens=100)
print(output)
```

**Mudanças:**
- ❌ Remover `vocab_path` (automático)
- ❌ Remover `mode` (automático)
- ✅ `__call__()` → `generate()`

---

### Migração 2: Batch Generation

#### Código Antigo (DEPRECATED)

```python
from inference_pio.models.qwen3_vl_2b import Qwen3VLInferencePipeline

pipeline = Qwen3VLInferencePipeline(
    model_path="model.safetensors",
    vocab_path="vocab.json",
    mode='batched',
    max_batch_size=16
)

# Batch
prompts = ["Prompt 1", "Prompt 2", "Prompt 3"]
outputs = pipeline(prompts, max_new_tokens=50)

# Ou usar método generate
outputs = pipeline.generate("Hello", max_new_tokens=100)
```

#### Código Novo (RECOMENDADO)

```python
from inference_pio.models.qwen3_vl_2b import Qwen3VLGenerator

generator = Qwen3VLGenerator(
    model_path="model.safetensors"
)

# Batch (automático)
prompts = ["Prompt 1", "Prompt 2", "Prompt 3"]
outputs = generator.generate_batch(prompts, max_new_tokens=50)

# Ou usar método generate
output = generator.generate("Hello", max_new_tokens=100)
```

**Mudanças:**
- ✅ `pipeline(prompts)` → `generator.generate_batch(prompts)`
- ✅ `pipeline.generate()` → `generator.generate()`
- ❌ `max_batch_size` não é mais necessário (automático)

---

### Migração 3: Lazy Mode

#### Código Antigo (DEPRECATED)

```python
from inference_pio.models.qwen3_vl_2b import Qwen3VLInferencePipeline

# Lazy mode para baixa memória
pipeline = Qwen3VLInferencePipeline(
    model_path="model.safetensors",
    vocab_path="vocab.json",
    mode='lazy'
)

output = pipeline("Hello", max_new_tokens=100)
```

#### Código Novo (RECOMENDADO)

```python
from inference_pio.models.qwen3_vl_2b import Qwen3VLGenerator

# Memory Guardian gerencia memória automaticamente
generator = Qwen3VLGenerator(
    model_path="model.safetensors"
)

output = generator.generate("Hello", max_new_tokens=100)
```

**Mudanças:**
- ❌ `mode='lazy'` não existe mais
- ✅ Memory Guardian ajusta automaticamente baseado em memória disponível

---

### Migração 4: Adaptive Mode

#### Código Antigo (DEPRECATED)

```python
from inference_pio.models.qwen3_vl_2b import Qwen3VLInferencePipeline

# Adaptive mode (auto GPU/CPU)
pipeline = Qwen3VLInferencePipeline(
    model_path="model.safetensors",
    vocab_path="vocab.json",
    mode='adaptive'
)

output = pipeline("Hello", max_new_tokens=100)
```

#### Código Novo (RECOMENDADO)

```python
from inference_pio.models.qwen3_vl_2b import Qwen3VLGenerator

# device='auto' detecta GPU/CPU automaticamente
generator = Qwen3VLGenerator(
    model_path="model.safetensors",
    device='auto'  # Default
)

output = generator.generate("Hello", max_new_tokens=100)
```

**Mudanças:**
- ✅ `mode='adaptive'` → `device='auto'`
- ✅ Detecção automática mais inteligente com Hardware Classifier

---

## Tabela de Equivalência

### Parâmetros do Construtor

| Qwen3VLInferencePipeline | Qwen3VLGenerator | Notas |
|--------------------------|------------------|-------|
| `model_path` | `model_path` | ✅ Igual |
| `vocab_path` | ❌ Removido | Automático |
| `mode` | ❌ Removido | Automático |
| `device` | `device` | ✅ Igual |
| `max_batch_size` | ❌ Removido | Automático |
| N/A | `max_new_tokens` | ✅ Novo parâmetro |

### Métodos

| Qwen3VLInferencePipeline | Qwen3VLGenerator | Notas |
|--------------------------|------------------|-------|
| `__call__(text)` | `generate(text)` | ✅ Similar |
| `generate(text)` | `generate(text)` | ✅ Igual |
| N/A | `generate_batch(texts)` | ✅ Novo método |
| N/A | `encode(text)` | ✅ Novo método |
| N/A | `decode(tokens)` | ✅ Novo método |

---

## Modos de Inferência (Deprecated)

### Mode: 'standard'

**Descrição:** Modelo completo em memória (~8GB).

**Código Antigo:**
```python
pipeline = Qwen3VLInferencePipeline(
    model_path="model.safetensors",
    vocab_path="vocab.json",
    mode='standard'
)
```

**Equivalente Novo:**
```python
generator = Qwen3VLGenerator(
    model_path="model.safetensors"
)
# Configuração automática baseada em hardware
```

---

### Mode: 'lazy'

**Descrição:** Lazy loading com mmap (< 2GB).

**Código Antigo:**
```python
pipeline = Qwen3VLInferencePipeline(
    model_path="model.safetensors",
    vocab_path="vocab.json",
    mode='lazy'
)
```

**Equivalente Novo:**
```python
generator = Qwen3VLGenerator(
    model_path="model.safetensors"
)
# Memory Guardian gerencia memória automaticamente
# Ajusta batch size e configurações baseado em RAM disponível
```

---

### Mode: 'batched'

**Descrição:** Continuous batching para múltiplas requisições.

**Código Antigo:**
```python
pipeline = Qwen3VLInferencePipeline(
    model_path="model.safetensors",
    vocab_path="vocab.json",
    mode='batched',
    max_batch_size=16
)
```

**Equivalente Novo:**
```python
generator = Qwen3VLGenerator(
    model_path="model.safetensors"
)

# Usar generate_batch()
outputs = generator.generate_batch(prompts, max_new_tokens=50)
# Batch size automático baseado em hardware
```

---

### Mode: 'adaptive'

**Descrição:** Decisão automática GPU/CPU.

**Código Antigo:**
```python
pipeline = Qwen3VLInferencePipeline(
    model_path="model.safetensors",
    vocab_path="vocab.json",
    mode='adaptive'
)
```

**Equivalente Novo:**
```python
generator = Qwen3VLGenerator(
    model_path="model.safetensors",
    device='auto'  # Detecta automaticamente
)
```

---

## Warnings de Depreciação

### Warning no Runtime

Ao usar `Qwen3VLInferencePipeline`, você verá:

```
DeprecationWarning: Qwen3VLInferencePipeline is deprecated. 
Use Qwen3VLGenerator instead. This class will be removed in version 2.0.
```

### Como Silenciar (Temporário)

```python
import warnings

# Silenciar warnings de depreciação (não recomendado)
warnings.filterwarnings("ignore", category=DeprecationWarning)

from inference_pio.models.qwen3_vl_2b import Qwen3VLInferencePipeline
```

**Nota:** Migre para `Qwen3VLGenerator` o quanto antes.

---

## APIs Internas (Não Públicas)

Estas APIs **nunca** foram públicas e não devem ser usadas:

### ContinuousBatchGenerator

**Status:** 🔒 Uso Interno

```python
# NÃO USE - API INTERNA
from inference_pio.models.qwen3_vl_2b.generator import ContinuousBatchGenerator

generator = ContinuousBatchGenerator(model, max_batch_size=16)
```

**Use em vez disso:**
```python
# USE - API PÚBLICA
from inference_pio.models.qwen3_vl_2b import Qwen3VLGenerator

generator = Qwen3VLGenerator(model_path="model.safetensors")
outputs = generator.generate_batch(prompts)
```

---

### Qwen3VL2BModel

**Status:** 🔒 Uso Interno

```python
# NÃO USE - API INTERNA
from inference_pio.models.qwen3_vl_2b import Qwen3VL2BModel, Qwen3VL2BConfig

config = Qwen3VL2BConfig()
model = Qwen3VL2BModel(config, device='cpu')
model.load_weights("model.safetensors")
```

**Use em vez disso:**
```python
# USE - API PÚBLICA
from inference_pio.models.qwen3_vl_2b import Qwen3VLGenerator

generator = Qwen3VLGenerator(model_path="model.safetensors")
```

---

### GenerationRequest / GenerationResult

**Status:** 🔒 Uso Interno

```python
# NÃO USE - API INTERNA
from inference_pio.models.qwen3_vl_2b.generator import GenerationRequest, GenerationResult

request = GenerationRequest(
    request_id="req1",
    input_ids=input_ids
)
```

**Use em vez disso:**
```python
# USE - API PÚBLICA
from inference_pio.models.qwen3_vl_2b import Qwen3VLGenerator

generator = Qwen3VLGenerator(model_path="model.safetensors")
output = generator.generate("Hello")
```

---

## Cronograma de Remoção

### Versão 1.x (Atual)

- ✅ APIs deprecated ainda funcionam
- ⚠️ Warnings são exibidos
- 📢 Documentação de migração disponível

### Versão 2.0 (Futura)

- ❌ APIs deprecated serão removidas
- ❌ Código usando APIs deprecated não funcionará
- ✅ APIs novas serão padrão

### Versão 2.x (Futura)

- ✅ Apenas `Qwen3VLGenerator` e APIs novas
- ✅ Melhor performance e recursos
- ✅ API mais simples e consistente

---

## Checklist de Migração

### Para Desenvolvedores

- [ ] Substituir `Qwen3VLInferencePipeline` por `Qwen3VLGenerator`
- [ ] Remover `vocab_path` dos construtores
- [ ] Remover `mode` dos construtores
- [ ] Substituir `pipeline(text)` por `generator.generate(text)`
- [ ] Substituir `pipeline(prompts)` por `generator.generate_batch(prompts)`
- [ ] Testar funcionalidade após migração
- [ ] Atualizar documentação interna

### Para Projetos

- [ ] Identificar todos usos de APIs deprecated
- [ ] Criar branch de migração
- [ ] Migrar código gradualmente
- [ ] Testar extensivamente
- [ ] Merge para branch principal
- [ ] Remover imports deprecated

---

## Exemplo de Migração Completa

### Projeto Antigo (DEPRECATED)

```python
# imports.py
from inference_pio.models.qwen3_vl_2b import (
    Qwen3VLInferencePipeline,
    Qwen3VL2BModel,
    Qwen3VL2BConfig,
)

# generator.py
class TextGenerator:
    def __init__(self, model_path, vocab_path):
        self.pipeline = Qwen3VLInferencePipeline(
            model_path=model_path,
            vocab_path=vocab_path,
            mode='standard'
        )
    
    def generate(self, prompt, max_tokens=100):
        return self.pipeline(prompt, max_new_tokens=max_tokens)
    
    def generate_batch(self, prompts, max_tokens=100):
        return self.pipeline(prompts, max_new_tokens=max_tokens)

# main.py
from imports import TextGenerator

generator = TextGenerator(
    model_path="H:/Qwen3-VL-2B-Instruct/model.safetensors",
    vocab_path="H:/Qwen3-VL-2B-Instruct/vocab.json"
)

output = generator.generate("Hello", max_tokens=100)
```

### Projeto Novo (RECOMENDADO)

```python
# imports.py
from inference_pio.models.qwen3_vl_2b import Qwen3VLGenerator

# generator.py
class TextGenerator:
    def __init__(self, model_path):
        self.generator = Qwen3VLGenerator(
            model_path=model_path
            # vocab_path não necessário!
        )
    
    def generate(self, prompt, max_tokens=100):
        return self.generator.generate(prompt, max_new_tokens=max_tokens)
    
    def generate_batch(self, prompts, max_tokens=100):
        return self.generator.generate_batch(prompts, max_new_tokens=max_tokens)

# main.py
from imports import TextGenerator

generator = TextGenerator(
    model_path="H:/Qwen3-VL-2B-Instruct/model.safetensors"
    # vocab_path não necessário!
)

output = generator.generate("Hello", max_tokens=100)
```

**Mudanças:**
- ✅ 3 imports → 1 import
- ✅ 2 parâmetros no construtor → 1 parâmetro
- ✅ Código mais limpo e simples

---

## FAQ

### P: Quando as APIs deprecated serão removidas?

**R:** Na versão 2.0. Não há data definida, mas recomenda-se migrar o quanto antes.

### P: Posso usar APIs deprecated em produção?

**R:** Sim, mas não é recomendado. Migre para `Qwen3VLGenerator` para garantir suporte futuro.

### P: As APIs deprecated terão suporte até versão 2.0?

**R:** Sim, bugs serão corrigidos, mas nenhum novo recurso será adicionado.

### P: O que acontece se eu não migrar?

**R:** Na versão 2.0, seu código quebrará. Migre gradualmente para evitar problemas.

### P: A migração é quebrável?

**R:** Não, a nova API é mais simples. Siga o guia de migração acima.

---

## Recursos Adicionais

- [API Reference](./API_REFERENCE_CURRENT.md) - Documentação completa
- [API Examples](./API_EXAMPLES.md) - Exemplos de uso
- [Qwen3VLGenerator Guide](./QWEN3VL_GENERATOR_GUIDE.md) - Guia detalhado

---

**Documento Criado:** 2026-03-12  
**Última Atualização:** 2026-03-12  
**Próxima Revisão:** Versão 2.0
