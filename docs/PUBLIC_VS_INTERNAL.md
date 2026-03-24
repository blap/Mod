# Público vs Interno - Guia de APIs

<!-- Source: src/inference_pio/models/qwen3_vl_2b/__init__.py -->

**Versão:** 1.0.0  
**Data:** 2026-03-12  
**Status:** ✅ Guia Oficial

---

## Visão Geral

Este documento define claramente quais APIs são **públicas** (seguras para uso) e quais são **internas** (não devem ser usadas diretamente).

### Por que esta distinção importa?

| Categoria | Estabilidade | Suporte | Quebras em Refatoração |
|-----------|--------------|---------|------------------------|
| **Pública** | ✅ Garantida | ✅ Oficial | ❌ Não quebra |
| **Interna** | ❌ Sem garantia | ❌ Sem suporte | ✅ Pode quebrar |

---

## Resumo Rápido

### ✅ APIs Públicas (USE)

```python
from inference_pio.models.qwen3_vl_2b import (
    Qwen3VLGenerator,        # API PRINCIPAL - USE ESTA
)

# Uso recomendado
generator = Qwen3VLGenerator(model_path="model.safetensors")
output = generator.generate("Hello")
```

### ⚠️ APIs Deprecated (NÃO USE EM CÓDIGO NOVO)

```python
from inference_pio.models.qwen3_vl_2b import (
    Qwen3VLInferencePipeline,  # DEPRECATED - Será removida na v2.0
)
```

### 🔒 APIs Internas (NUNCA USE)

```python
# NÃO FAÇA ISSO:
from inference_pio.models.qwen3_vl_2b.generator import ContinuousBatchGenerator
from inference_pio.models.qwen3_vl_2b import Qwen3VL2BModel

# Use em vez disso:
from inference_pio.models.qwen3_vl_2b import Qwen3VLGenerator
```

---

## APIs Públicas

### Definição

APIs públicas são:
- ✅ Exportadas em `__init__.py`
- ✅ Documentadas oficialmente
- ✅ Com estabilidade garantida
- ✅ Com suporte oficial
- ✅ Não quebrarão em refatoração (compatibilidade preservada)

### Lista Completa

#### Classes Públicas

| Classe | Propósito | Status |
|--------|-----------|--------|
| `Qwen3VLGenerator` | Gerador unificado | ✅ Recomendada |

#### Dataclasses Públicas

| Classe | Propósito | Status |
|--------|-----------|--------|
| `HardwareInfo` | Informações de hardware | ✅ Suporte |
| `HardwareConfig` | Configuração de hardware | ✅ Suporte |
| `GenerationConfig` | Configuração de geração | ✅ Suporte |

#### Tipos e Constantes

| Nome | Tipo | Propósito |
|------|------|-----------|
| `VOCAB_SIZE` | `int` | Tamanho do vocabulário |
| `HIDDEN_SIZE` | `int` | Hidden size do modelo |
| `INTERMEDIATE_SIZE` | `int` | Intermediate size |
| `NUM_HIDDEN_LAYERS` | `int` | Número de camadas |
| `NUM_ATTENTION_HEADS` | `int` | Número de attention heads |
| `NUM_KEY_VALUE_HEADS` | `int` | Número de KV heads |

#### Funções Públicas

| Função | Propósito |
|--------|-----------|
| `get_tokenizer()` | Obter tokenizer |
| `is_cuda_available()` | Verificar disponibilidade CUDA |
| `configure_gpu_inference()` | Configurar inferência GPU |

---

## APIs Deprecated

### Definição

APIs deprecated são:
- ⚠️ Ainda funcionam na versão atual
- ⚠️ Exibem warnings de depreciação
- ⚠️ Serão removidas na versão 2.0
- ⚠️ Não recebem novos recursos
- ⚠️ Devem ser migradas para APIs novas

### Lista Completa

| API | Substituta | Remoção |
|-----|------------|---------|
| `Qwen3VLInferencePipeline` | `Qwen3VLGenerator` | v2.0 |
| `Qwen3VL2BModel.generate()` | `Qwen3VLGenerator.generate()` | v2.0 |
| `Qwen3VL2BPlugin` | `Qwen3VLGenerator` | v2.0 |

---

## APIs Internas

### Definição

APIs internas são:
- 🔒 **NÃO** exportadas em `__init__.py`
- 🔒 **NÃO** documentadas para uso público
- 🔒 **SEM** garantia de estabilidade
- 🔒 **SEM** suporte oficial
- 🔒 **PODEM** quebrar a qualquer momento

### Como Identificar

APIs internas geralmente:
1. Estão em módulos privados (prefixo `_`)
2. Não estão em `__all__`
3. Têm documentação "Internal use only"
4. São classes de implementação

### Lista Completa

#### Classes Internas

| Classe | Módulo | Propósito | Por que é interna? |
|--------|--------|-----------|-------------------|
| `Qwen3VL2BModel` | `model.py` | Modelo base | Implementação detalhe |
| `LazyQwen3VL2BModel` | `model_lazy.py` | Modelo lazy loading | Implementação detalhe |
| `ContinuousBatchGenerator` | `generator.py` | Batch generator | Usado internamente |
| `Qwen3VLTokenizer` | `tokenizer.py` | Tokenizer | Detalhe de implementação |
| `Qwen3VL2BConfig` | `config.py` | Configuração | Detalhe de implementação |

#### Dataclasses Internas

| Classe | Módulo | Propósito |
|--------|--------|-----------|
| `GenerationRequest` | `generator.py` | Requisição de geração |
| `GenerationResult` | `generator.py` | Resultado de geração |

#### Classes Helper Internas

| Classe | Módulo | Propósito |
|--------|--------|-----------|
| `BatchedGenerationRequest` | `generator.py` | Helper para batch |
| `TokenCacheManager` | `generator.py` | Gerenciador de cache |

---

## Guia de Decisão

### Fluxograma de Decisão

```
Preciso usar uma API do Inference-PIO?
         |
         v
   Está em __init__.py?
         |
    +----+----+
    |         |
   SIM       NÃO
    |         |
    v         v
É Qwen3VL   API INTERNA
Generator?   ❌ NÃO USE
    |
+---+---+
|       |
SIM     NÃO (é deprecated)
|       |
v       v
✅ USE  ⚠️ MIGRE
        para
      Qwen3VL
      Generator
```

### Perguntas para Decisão

#### 1. "Posso usar esta classe?"

**Verifique:**
- [ ] Está em `__init__.py`?
- [ ] Está em `__all__`?
- [ ] Tem documentação pública?

**Se todas SIM:** ✅ Pública, pode usar

**Se alguma NÃO:** 🔒 Interna, não use

---

#### 2. "Esta API vai quebrar na refatoração?"

**Pública:** ❌ Não quebrará (compatibilidade garantida)

**Interna:** ✅ Pode quebrar (sem garantia)

**Deprecated:** ✅ Vai quebrar na v2.0

---

#### 3. "Preciso de uma funcionalidade específica"

**Geração de texto:**
- ✅ Use: `Qwen3VLGenerator.generate()`
- ❌ Não use: `Qwen3VL2BModel.generate()`

**Batch generation:**
- ✅ Use: `Qwen3VLGenerator.generate_batch()`
- ❌ Não use: `ContinuousBatchGenerator`

**Tokenização:**
- ✅ Use: `Qwen3VLGenerator.encode()` / `decode()`
- ❌ Não use: `Qwen3VLTokenizer`

**Configuração:**
- ✅ Use: Parâmetros do `Qwen3VLGenerator`
- ❌ Não use: `Qwen3VL2BConfig` diretamente

---

## Exemplos de Uso Correto

### ✅ Exemplo 1: Geração Simples

```python
# CORRETO: Usando API pública
from inference_pio.models.qwen3_vl_2b import Qwen3VLGenerator

generator = Qwen3VLGenerator(
    model_path="H:/Qwen3-VL-2B-Instruct/model.safetensors"
)

output = generator.generate("Hello, world!")
print(output)
```

---

### ✅ Exemplo 2: Batch Generation

```python
# CORRETO: Usando API pública
from inference_pio.models.qwen3_vl_2b import Qwen3VLGenerator

generator = Qwen3VLGenerator(
    model_path="H:/Qwen3-VL-2B-Instruct/model.safetensors"
)

prompts = ["Prompt 1", "Prompt 2", "Prompt 3"]
outputs = generator.generate_batch(prompts, max_new_tokens=50)

for output in outputs:
    print(output)
```

---

### ✅ Exemplo 3: Encode/Decode

```python
# CORRETO: Usando API pública
from inference_pio.models.qwen3_vl_2b import Qwen3VLGenerator

generator = Qwen3VLGenerator(
    model_path="H:/Qwen3-VL-2B-Instruct/model.safetensors"
)

# Encode
tokens = generator.encode("Hello, world!")
print(f"Tokens: {tokens}")

# Decode
text = generator.decode(tokens)
print(f"Text: {text}")
```

---

### ✅ Exemplo 4: Verificar Hardware

```python
# CORRETO: Usando API pública
from inference_pio.models.qwen3_vl_2b import Qwen3VLGenerator

generator = Qwen3VLGenerator(
    model_path="H:/Qwen3-VL-2B-Instruct/model.safetensors"
)

# Acessar informações públicas
print(f"Device: {generator.device}")
print(f"Hardware: {generator.hardware_info}")
print(f"Config: {generator.config}")
```

---

## Exemplos de Uso Incorreto

### ❌ Exemplo 1: Usando API Interna

```python
# ERRADO: Usando API interna
from inference_pio.models.qwen3_vl_2b import Qwen3VL2BModel, Qwen3VL2BConfig

config = Qwen3VL2BConfig()
model = Qwen3VL2BModel(config, device='cpu')
model.load_weights("model.safetensors")

# Isso pode quebrar a qualquer momento!
```

**Correção:**
```python
# CORRETO: Usando API pública
from inference_pio.models.qwen3_vl_2b import Qwen3VLGenerator

generator = Qwen3VLGenerator(model_path="model.safetensors")
```

---

### ❌ Exemplo 2: Usando ContinuousBatchGenerator

```python
# ERRADO: Usando API interna
from inference_pio.models.qwen3_vl_2b.generator import ContinuousBatchGenerator

generator = ContinuousBatchGenerator(model, max_batch_size=16)
generator.add_request(input_ids, request_id="req1")
results = generator.generate_all(max_new_tokens=100)
```

**Correção:**
```python
# CORRETO: Usando API pública
from inference_pio.models.qwen3_vl_2b import Qwen3VLGenerator

generator = Qwen3VLGenerator(model_path="model.safetensors")
outputs = generator.generate_batch([prompt1, prompt2], max_new_tokens=100)
```

---

### ❌ Exemplo 3: Usando API Deprecated

```python
# ERRADO: Usando API deprecated
from inference_pio.models.qwen3_vl_2b import Qwen3VLInferencePipeline

pipeline = Qwen3VLInferencePipeline(
    model_path="model.safetensors",
    vocab_path="vocab.json",
    mode='standard'
)

output = pipeline("Hello")
```

**Correção:**
```python
# CORRETO: Usando API nova
from inference_pio.models.qwen3_vl_2b import Qwen3VLGenerator

generator = Qwen3VLGenerator(model_path="model.safetensors")
output = generator.generate("Hello")
```

---

### ❌ Exemplo 4: Acessando Atributos Internos

```python
# ERRADO: Acessando atributos internos
from inference_pio.models.qwen3_vl_2b import Qwen3VLGenerator

generator = Qwen3VLGenerator(model_path="model.safetensors")

# NÃO FAÇA ISSO:
model = generator.model  # Acesso direto ao modelo interno
tokenizer = generator._tokenizer  # Atributo privado
config = generator.generator['config']  # Estrutura interna
```

**Correção:**
```python
# CORRETO: Usando atributos públicos
from inference_pio.models.qwen3_vl_2b import Qwen3VLGenerator

generator = Qwen3VLGenerator(model_path="model.safetensors")

# Use apenas atributos públicos documentados:
print(generator.model_path)  # ✅ Público
print(generator.device)  # ✅ Público
print(generator.max_new_tokens)  # ✅ Público
print(generator.hardware_info)  # ✅ Público
print(generator.config)  # ✅ Público
```

---

## Módulo `__init__.py`

### O que está em `__all__`

O arquivo `__init__.py` define explicitamente o que é público:

```python
__all__ = [
    # Unified API (RECOMMENDED)
    'Qwen3VLGenerator',          # ✅ API principal

    # Deprecated APIs
    'Qwen3VLInferencePipeline',  # ⚠️ Deprecated

    # Internal classes (exported for advanced usage)
    'Qwen3VL2BModel',            # 🔒 Interna (exportada por compatibilidade)
    'GenerationConfig',          # ✅ Suporte

    # Configs
    'Qwen3VL2BConfig',           # 🔒 Interna
    'Qwen3VLVisionConfig',       # 🔒 Interna
    'Qwen3VLMergerConfig',       # 🔒 Interna
    'Qwen3VLTextConfig',         # 🔒 Interna

    # Constants
    'VOCAB_SIZE',                # ✅ Público
    'HIDDEN_SIZE',               # ✅ Público
    # ... outras constantes

    # Tokenizer
    'Qwen3VLTokenizer',          # 🔒 Interna
    'get_tokenizer',             # ✅ Pública
    'SPECIAL_TOKENS',            # ✅ Público

    # Core backend types
    'Tensor',                    # ✅ Público (avançado)
    'Module',                    # ✅ Público (avançado)
    # ... outros tipos

    # GPU Support
    'GPUDetector',               # ✅ Público
    'is_cuda_available',         # ✅ Público
    # ... outras funções GPU
]
```

### Regra Geral

**Se está em `__all__`:** Pode usar, mas verifique se não é marcado como interno

**Se NÃO está em `__all__`:** 🔒 Interna, não use

---

## Durante a Refatoração

### Fases da Refatoração

O projeto será refatorado em 4 fases. Este guia ajuda a entender o que pode quebrar:

| Fase | APIs Públicas | APIs Internas |
|------|---------------|---------------|
| **Fase 1** | ✅ Preservadas | 🔧 Podem mudar |
| **Fase 2** | ✅ Preservadas | 🔧 Podem mudar |
| **Fase 3** | ✅ Preservadas | 🔧 Podem mudar |
| **Fase 4** | ✅ Preservadas | 🔧 Podem mudar |

### Compatibilidade Garantida

**APIs Públicas:**
- ✅ Assinaturas de métodos não mudarão
- ✅ Comportamentos documentados serão preservados
- ✅ Tipos de retorno não mudarão
- ✅ Parâmetros obrigatórios não mudarão

**APIs Internas:**
- ❌ Podem mudar sem aviso
- ❌ Podem ser removidas
- ❌ Podem ter comportamento alterado

---

## Checklist para Desenvolvedores

### Antes de Usar uma API

- [ ] A API está em `__init__.py`?
- [ ] A API está em `__all__`?
- [ ] A API tem documentação pública?
- [ ] A API é marcada como "RECOMENDADA"?
- [ ] A API NÃO é marcada como "Internal" ou "Deprecated"?

**Se todas SIM:** ✅ Seguro usar

**Se alguma NÃO:** ⚠️ Verifique com a equipe

---

### Ao Revisar Código

- [ ] Imports são apenas de APIs públicas?
- [ ] Não há uso de APIs deprecated?
- [ ] Não há acesso a atributos privados (prefixo `_`)?
- [ ] Não há import de módulos internos?

**Se algum NÃO:** ⚠️ Solicite correção

---

## FAQ

### P: Posso usar APIs internas se estiver com pressa?

**R:** Não. APIs internas podem quebrar a qualquer momento, causando bugs difíceis de rastrear. Use sempre APIs públicas.

### P: E se a API pública não tiver a funcionalidade que preciso?

**R:** Abra uma issue solicitando a funcionalidade. Não contorne usando APIs internas.

### P: APIs internas são mais performáticas?

**R:** Não necessariamente. `Qwen3VLGenerator` usa internamente as mesmas otimizações.

### P: Como sei se uma API é interna?

**R:** Verifique:
1. Está em `__init__.py`?
2. Tem documentação "Internal use only"?
3. Está em `__all__`?

### P: APIs deprecated vão parar de funcionar imediatamente?

**R:** Não. Elas funcionarão até a versão 2.0, mas exibirão warnings.

---

## Recursos Adicionais

- [API Reference](./API_REFERENCE_CURRENT.md) - Documentação completa
- [API Examples](./API_EXAMPLES.md) - Exemplos de uso
- [Deprecated APIs](./DEPRECATED_APIS.md) - Guia de migração

---

**Documento Criado:** 2026-03-12  
**Última Atualização:** 2026-03-12  
**Próxima Revisão:** Após cada fase da refatoração
