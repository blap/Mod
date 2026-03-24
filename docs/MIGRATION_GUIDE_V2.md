# Guia de Migração v2.0

<!-- Source: src/inference_pio/models/qwen3_vl_2b/inferencer.py, src/inference_pio/models/qwen3_vl_2b/qwen3vl_generator.py -->

## O Que Mudou

### Nova API Principal: Inferencer

A versão 2.0 introduz `Inferencer` como API unificada de inferência.

**Por que mudar?**

- ✅ API mais simples e limpa
- ✅ 50% menos código boilerplate
- ✅ Melhor performance com otimizações automáticas
- ✅ Manutenção simplificada
- ✅ Componentes modulares: HardwareDetector, DLLManager, MemoryManager, GPUBackend
- ✅ Validação automática de DLLs no startup
- ✅ Detecção automática de hardware
- ✅ Auto GPU/CPU decision baseado em VRAM
- ✅ Memory monitoring durante geração
- ✅ Type hints completos
- ✅ Logging estruturado
- ✅ Tratamento de erro robusto

## Migração Rápida

### De Qwen3VLGenerator

**Antes:**
```python
from inference_pio.models.qwen3_vl_2b import Qwen3VLGenerator

generator = Qwen3VLGenerator(
    model_path="path/to/model",
    device='auto',
    max_new_tokens=100
)

output = generator.generate("prompt", max_new_tokens=50)
```

**Depois:**
```python
from inference_pio.models.qwen3_vl_2b import Inferencer

inferencer = Inferencer(
    model_path="path/to/model",
    device='auto',
    max_new_tokens=100
)

output = inferencer.generate("prompt", max_new_tokens=50)
```

**Diferenças:**

| Aspecto | Qwen3VLGenerator | Inferencer |
|---------|------------------|------------|
| Validação de DLLs | Manual | Automática no init |
| Detecção de hardware | Manual | Automática no init |
| Memory monitoring | Não disponível | Automático |
| Type hints | Parciais | Completos |
| Logging | Básico | Estruturado |
| Tratamento de erro | Básico | Robusto com fallback |

### De Qwen3VLInferencePipeline

**Antes:**
```python
from inference_pio.models.qwen3_vl_2b import Qwen3VLInferencePipeline

pipeline = Qwen3VLInferencePipeline(
    model_path="path/to/model",
    vocab_path="path/to/vocab",
    mode='standard'
)

output = pipeline("prompt", max_new_tokens=50)
```

**Depois:**
```python
from inference_pio.models.qwen3_vl_2b import Inferencer

inferencer = Inferencer(model_path="path/to/model")
output = inferencer.generate("prompt", max_new_tokens=50)
```

**Diferenças:**

| Aspecto | Qwen3VLInferencePipeline | Inferencer |
|---------|--------------------------|------------|
| Parâmetro vocab_path | Obrigatório | Automático |
| Parâmetro mode | Obrigatório | Automático |
| Chamada | `pipeline("prompt")` | `inferencer.generate("prompt")` |
| Configuração | Manual | Automática |

## Benefícios da Migração

### 1. Validação Automática de DLLs

**Inferencer** valida todas as DLLs obrigatórias no initialization:

```python
from inference_pio.models.qwen3_vl_2b import Inferencer

# Valida DLLs automaticamente
inferencer = Inferencer(model_path="path/to/model")

# Log de saída:
# ✓ 11 DLLs validadas
```

**Antes:** Validação manual necessária:
```python
from inference_pio.models.qwen3_vl_2b.utils.dll_manager import DLLManager

dll_manager = DLLManager()
dll_manager.validate_required_dlls()  # Manual
```

### 2. Detecção Automática de Hardware

**Inferencer** detecta hardware e configura automaticamente:

```python
from inference_pio.models.qwen3_vl_2b import Inferencer

inferencer = Inferencer(model_path="path/to/model")

# Log de saída:
# ✓ Hardware detectado: RAM=16.0GB, VRAM=4.0GB, CPU Threads=8, CUDA=True
# ✓ Device resolvido: cuda
# ✓ Configuração: batch_size=8, speculative_k=4
```

**Antes:** Detecção manual necessária:
```python
from inference_pio.models.qwen3_vl_2b.utils.hardware_detector import HardwareDetector

detector = HardwareDetector()
hardware_info = detector.detect()  # Manual
config = detector.get_recommended_config()  # Manual
```

### 3. Memory Monitoring

**Inferencer** monitora memória durante geração automaticamente:

```python
from inference_pio.models.qwen3_vl_2b import Inferencer

inferencer = Inferencer(model_path="path/to/model")

# Monitoramento automático a cada 5 tokens
output = inferencer.generate("prompt", max_new_tokens=100)

# Log de saída:
# Monitorando memória (iteração 5)...
# Memória: 2048MB / 8192MB (25.0%)
```

**Antes:** Monitoramento manual necessário:
```python
from inference_pio.models.qwen3_vl_2b.utils.memory_manager import MemoryManager

memory_manager = MemoryManager()
status = memory_manager.get_memory_status()  # Manual
```

### 4. GPU Backend Automático

**Inferencer** configura GPU backend automaticamente se disponível:

```python
from inference_pio.models.qwen3_vl_2b import Inferencer

inferencer = Inferencer(model_path="path/to/model", device='auto')

# Auto-decide GPU vs CPU baseado em VRAM disponível
# Log de saída:
# ✓ GPUBackend inicializado
# ✓ Device resolvido: cuda
```

**Antes:** Configuração manual necessária:
```python
from inference_pio.models.qwen3_vl_2b.utils.gpu_backend import GPUBackend

gpu_backend = GPUBackend()
if gpu_backend.is_configured:
    # Configurar manualmente
    pass
```

### 5. Context Manager Support

**Inferencer** suporta context manager para cleanup automático:

```python
from inference_pio.models.qwen3_vl_2b import Inferencer

with Inferencer(model_path="path/to/model") as inferencer:
    output = inferencer.generate("prompt")
# Cleanup automático no final do bloco
```

**Antes:** Cleanup manual necessário:
```python
generator = Qwen3VLGenerator(model_path="path/to/model")
try:
    output = generator.generate("prompt")
finally:
    generator.cleanup()  # Manual
```

## Exemplos Completos

### Exemplo 1: Geração Simples

```python
from inference_pio.models.qwen3_vl_2b import Inferencer

MODEL_PATH = "H:/Qwen3-VL-2B-Instruct/model.safetensors"

# Inicializar
inferencer = Inferencer(
    model_path=MODEL_PATH,
    device='auto',
    max_new_tokens=100
)

# Gerar texto
output = inferencer.generate("Hello, world!", max_new_tokens=50)
print(output)
```

### Exemplo 2: Geração em Batch

```python
from inference_pio.models.qwen3_vl_2b import Inferencer

inferencer = Inferencer(model_path=MODEL_PATH)

prompts = ["Prompt 1", "Prompt 2", "Prompt 3"]
outputs = inferencer.generate_batch(prompts, max_new_tokens=50)

for i, out in enumerate(outputs):
    print(f"{i}: {out}")
```

### Exemplo 3: Parâmetros Customizados

```python
from inference_pio.models.qwen3_vl_2b import Inferencer

inferencer = Inferencer(model_path=MODEL_PATH)

output = inferencer.generate(
    "Write a haiku",
    max_new_tokens=100,
    temperature=0.8,
    top_p=0.9,
    top_k=40
)
print(output)
```

### Exemplo 4: Encode/Decode

```python
from inference_pio.models.qwen3_vl_2b import Inferencer

inferencer = Inferencer(model_path=MODEL_PATH)

# Encode
tokens = inferencer.encode("Hello, world!", add_bos=True, add_eos=False)
print(f"Tokens: {tokens}")

# Decode
text = inferencer.decode(tokens)
print(f"Texto: {text}")
```

### Exemplo 5: Context Manager

```python
from inference_pio.models.qwen3_vl_2b import Inferencer

with Inferencer(model_path=MODEL_PATH) as inferencer:
    output = inferencer.generate("Hello")
    print(output)
# Cleanup automático
```

## Timeline

| Versão | Status | Ação |
|--------|--------|------|
| **v2.0** | APIs antigas deprecated mas funcionais | Migração recomendada |
| **v2.x** | APIs antigas com warnings | Migração encorajada |
| **v3.0** | APIs antigas removidas | Migração obrigatória |

## Passo a Passo da Migração

### Passo 1: Identificar Uso Atual

Procure por imports e uso das APIs antigas:

```bash
# Procurar uso de Qwen3VLGenerator
grep -r "Qwen3VLGenerator" --include="*.py" .

# Procurar uso de Qwen3VLInferencePipeline
grep -r "Qwen3VLInferencePipeline" --include="*.py" .
```

### Passo 2: Atualizar Imports

**Antes:**
```python
from inference_pio.models.qwen3_vl_2b import Qwen3VLGenerator
```

**Depois:**
```python
from inference_pio.models.qwen3_vl_2b import Inferencer
```

### Passo 3: Atualizar Inicialização

**Antes:**
```python
generator = Qwen3VLGenerator(
    model_path="path/to/model",
    device='auto',
    max_new_tokens=100
)
```

**Depois:**
```python
inferencer = Inferencer(
    model_path="path/to/model",
    device='auto',
    max_new_tokens=100
)
```

### Passo 4: Atualizar Chamadas de Geração

**Antes:**
```python
output = generator.generate("prompt", max_new_tokens=50)
```

**Depois:**
```python
output = inferencer.generate("prompt", max_new_tokens=50)
```

### Passo 5: Testar

Execute testes existentes para validar migração:

```bash
# Testes unitários
python -m unittest discover tests/unit -v

# Testes de integração
python -m unittest discover tests/integration -v
```

### Passo 6: Remover Código Boilerplate

Remova código de validação/detecção manual que agora é automático:

**Antes:**
```python
from inference_pio.models.qwen3_vl_2b import Qwen3VLGenerator
from inference_pio.models.qwen3_vl_2b.utils.dll_manager import DLLManager
from inference_pio.models.qwen3_vl_2b.utils.hardware_detector import HardwareDetector

# Validação manual
dll_manager = DLLManager()
dll_manager.validate_required_dlls()

# Detecção manual
detector = HardwareDetector()
hardware_info = detector.detect()

generator = Qwen3VLGenerator(model_path="path/to/model")
```

**Depois:**
```python
from inference_pio.models.qwen3_vl_2b import Inferencer

# Tudo automático no init
inferencer = Inferencer(model_path="path/to/model")
```

## Compatibilidade

### Python Versions

- ✅ Python 3.8+
- ✅ Python 3.9+
- ✅ Python 3.10+
- ✅ Python 3.11+

### Operating Systems

- ✅ Windows (DLLs compiladas)
- ✅ Linux (.so compiladas)
- ⚠️ macOS (Suporte limitado, em desenvolvimento)

### Hardware

- ✅ CPU (x86_64)
- ✅ NVIDIA GPU (CUDA sm_61+)
- ⚠️ AMD GPU (ROCm, em desenvolvimento)

## Troubleshooting

### Erro: DLL não encontrada

```
RuntimeError: Required DLL not found: libkv_cache_manager.dll
```

**Solução:**
```bash
python scripts/build_all_dlls.py
python scripts/test_dll_loading.py
```

### Erro: Modelo não encontrado

```
FileNotFoundError: Modelo não encontrado: path/to/model
```

**Solução:** Verifique o caminho do modelo:
```python
import os
print(os.path.exists("path/to/model"))  # Deve ser True
```

### Erro: Out of memory

```
MemoryError: Memory limit exceeded
```

**Solução:**
- Fechar outros programas
- Reduzir `max_new_tokens`
- Usar menos prompts em batch
- Usar `device='cpu'` se VRAM insuficiente

### Erro: CUDA não disponível

```
RuntimeError: CUDA not available
```

**Solução:**
- Verificar driver NVIDIA instalado
- Verificar CUDA toolkit instalado
- Usar `device='auto'` para fallback automático para CPU

## FAQ

### P: Preciso mudar meu código agora?

**R:** Não urgentemente. APIs antigas funcionarão até v3.0. Mas migração é recomendada para aproveitar novas features.

### P: Posso usar ambas APIs no mesmo projeto?

**R:** Sim, mas não recomendado. Escolha uma API e padronize.

### P: O que acontece com meu código existente?

**R:** Continuará funcionando. APIs antigas são wrappers em torno da nova implementação.

### P: Como reportar bugs?

**R:** Abra um issue no repositório com:
- Versão do Inferencer
- Código de exemplo
- Log de erro completo

## Recursos Adicionais

- `examples/inferencer_example.py` - Exemplos completos de uso
- `src/inference_pio/models/qwen3_vl_2b/README.md` - Documentação principal
- `docs/API_UNIFICADA.md` - API detalhada
- `docs/BENCHMARKS.md` - Resultados de benchmark

---

**Versão:** 2.0.0  
**Data:** 2026-03-13  
**Status:** APIs antigas deprecated, migração recomendada
