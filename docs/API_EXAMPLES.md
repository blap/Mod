# API Examples - Inference-PIO

<!-- Source: src/inference_pio/models/qwen3_vl_2b/qwen3vl_generator.py -->

**Versão:** 1.0.0  
**Data:** 2026-03-12  
**Status:** ✅ Exemplos Testados

---

## Visão Geral

Este documento contém exemplos completos e executáveis de uso das APIs do Inference-PIO.

**Pré-requisitos:**

```bash
# 1. Compilar DLLs
python scripts/build_all_dlls.py

# 2. Validar instalação
python -c "from inference_pio.models.qwen3_vl_2b import Qwen3VLGenerator; print('OK')"
```

---

## Índice de Exemplos

### Básicos
- [Exemplo 1: Hello World](#exemplo-1-hello-world)
- [Exemplo 2: Configuração Básica](#exemplo-2-configuracao-basica)
- [Exemplo 3: Geração Simples](#exemplo-3-geracao-simples)

### Intermediários
- [Exemplo 4: Parâmetros de Geração](#exemplo-4-parametros-de-geracao)
- [Exemplo 5: Batch Generation](#exemplo-5-batch-generation)
- [Exemplo 6: Encode/Decode](#exemplo-6-encodedecode)

### Avançados
- [Exemplo 7: Geração Iterativa](#exemplo-7-geracao-iterativa)
- [Exemplo 8: Benchmark de Performance](#exemplo-8-benchmark-de-performance)
- [Exemplo 9: Processamento em Lote Grande](#exemplo-9-processamento-em-lote-grande)
- [Exemplo 10: Geração com Validação](#exemplo-10-geracao-com-validacao)

---

## Exemplos Básicos

### Exemplo 1: Hello World

**Propósito:** Exemplo mínimo funcional.

```python
from inference_pio.models.qwen3_vl_2b import Qwen3VLGenerator

# Inicializar
generator = Qwen3VLGenerator(
    model_path="H:/Qwen3-VL-2B-Instruct/model.safetensors"
)

# Gerar
output = generator.generate("Hello, world!", max_new_tokens=50)
print(output)
```

**Saída Esperada:**
```
Hello, world! This is a test of the Qwen3-VL-2B model...
```

**Notas:**
- Substitua o caminho pelo seu modelo
- Usa configurações padrão (device='auto', max_new_tokens=100)

---

### Exemplo 2: Configuração Básica

**Propósito:** Mostrar opções de inicialização.

```python
from inference_pio.models.qwen3_vl_2b import Qwen3VLGenerator

# Opção 1: Auto-detect (recomendado)
generator_auto = Qwen3VLGenerator(
    model_path="H:/Qwen3-VL-2B-Instruct/model.safetensors",
    device='auto'  # Detecta GPU/CPU automaticamente
)

# Opção 2: Forçar CPU
generator_cpu = Qwen3VLGenerator(
    model_path="H:/Qwen3-VL-2B-Instruct/model.safetensors",
    device='cpu'
)

# Opção 3: Forçar GPU
generator_gpu = Qwen3VLGenerator(
    model_path="H:/Qwen3-VL-2B-Instruct/model.safetensors",
    device='cuda'
)

# Opção 4: Customizar max_new_tokens
generator_custom = Qwen3VLGenerator(
    model_path="H:/Qwen3-VL-2B-Instruct/model.safetensors",
    max_new_tokens=200  # Default para todas gerações
)

# Verificar configuração
print(f"Device: {generator_auto.device}")
print(f"Hardware: {generator_auto.hardware_info}")
```

**Saída Esperada:**
```
Device: cuda
Hardware: HardwareInfo(ram_gb=16.0, vram_gb=6.0, cpu_threads=8, has_cuda=True, classification='high')
```

---

### Exemplo 3: Geração Simples

**Propósito:** Geração básica de texto.

```python
from inference_pio.models.qwen3_vl_2b import Qwen3VLGenerator

generator = Qwen3VLGenerator(
    model_path="H:/Qwen3-VL-2B-Instruct/model.safetensors"
)

# Prompt simples
prompt = "The capital of France is"
output = generator.generate(prompt, max_new_tokens=30)

print(f"Prompt: {prompt}")
print(f"Output: {output}")
```

**Saída Esperada:**
```
Prompt: The capital of France is
Output:  Paris, the city of lights...
```

---

## Exemplos Intermediários

### Exemplo 4: Parâmetros de Geração

**Propósito:** Demonstrar controle criativo via parâmetros.

```python
from inference_pio.models.qwen3_vl_2b import Qwen3VLGenerator

generator = Qwen3VLGenerator(
    model_path="H:/Qwen3-VL-2B-Instruct/model.safetensors"
)

prompt = "Write a short story about a robot"

# 1. Geração Determinística (Greedy)
output_deterministic = generator.generate(
    prompt,
    max_new_tokens=50,
    temperature=0.0  # Sempre mesma resposta
)
print(f"Deterministic: {output_deterministic}")

# 2. Geração Balanceada
output_balanced = generator.generate(
    prompt,
    max_new_tokens=50,
    temperature=0.7,  # Default
    top_p=0.9,
    top_k=40
)
print(f"Balanced: {output_balanced}")

# 3. Geração Criativa
output_creative = generator.generate(
    prompt,
    max_new_tokens=50,
    temperature=0.9,  # Mais variado
    top_p=0.95,
    top_k=60
)
print(f"Creative: {output_creative}")

# 4. Geração Focada
output_focused = generator.generate(
    "Explain quantum physics",
    max_new_tokens=50,
    temperature=0.3,  # Mais conservador
    top_k=20  # Limita escolhas
)
print(f"Focused: {output_focused}")
```

**Dicas:**
- `temperature=0.0`: Sempre retorna mesma resposta (útil para testes)
- `temperature=0.7`: Balanceado (default)
- `temperature=0.9+`: Mais criativo/imprevisível
- `top_k` baixo: Mais focado
- `top_p` alto: Mais exploratório

---

### Exemplo 5: Batch Generation

**Propósito:** Gerar múltiplos prompts eficientemente.

```python
from inference_pio.models.qwen3_vl_2b import Qwen3VLGenerator

generator = Qwen3VLGenerator(
    model_path="H:/Qwen3-VL-2B-Instruct/model.safetensors"
)

# Lista de prompts
prompts = [
    "The future of AI is",
    "Once upon a time",
    "In a world where",
    "The quick brown fox",
    "To be or not to be"
]

# Gerar batch
outputs = generator.generate_batch(
    prompts,
    max_new_tokens=50,
    temperature=0.7
)

# Imprimir resultados
for i, (prompt, output) in enumerate(zip(prompts, outputs)):
    print(f"\n{'='*50}")
    print(f"Prompt {i+1}: {prompt}")
    print(f"Output: {output}")
```

**Saída Esperada:**
```
==================================================
Prompt 1: The future of AI is
Output:  bright and full of possibilities...

==================================================
Prompt 2: Once upon a time
Output:  there was a brave knight...

...
```

---

### Exemplo 6: Encode/Decode

**Propósito:** Trabalhar diretamente com tokens.

```python
from inference_pio.models.qwen3_vl_2b import Qwen3VLGenerator

generator = Qwen3VLGenerator(
    model_path="H:/Qwen3-VL-2B-Instruct/model.safetensors"
)

# 1. Encode básico
text = "Hello, world!"
tokens = generator.encode(text)
print(f"Text: {text}")
print(f"Tokens: {tokens}")
print(f"Num tokens: {len(tokens)}")

# 2. Encode com BOS/EOS
tokens_with_bos = generator.encode(text, add_bos=True)
tokens_with_eos = generator.encode(text, add_bos=True, add_eos=True)
print(f"\nWith BOS: {tokens_with_bos}")
print(f"With BOS+EOS: {tokens_with_eos}")

# 3. Decode básico
decoded = generator.decode(tokens)
print(f"\nDecoded: {decoded}")

# 4. Round-trip
original = "The quick brown fox"
encoded = generator.encode(original)
decoded = generator.decode(encoded)
print(f"\nOriginal: {original}")
print(f"Decoded: {decoded}")
print(f"Match: {original == decoded}")
```

**Saída Esperada:**
```
Text: Hello, world!
Tokens: [151643, 198, 3970, 13, 12935, 30]
Num tokens: 6

With BOS: [151643, 198, 3970, 13, 12935, 30]
With BOS+EOS: [151643, 198, 3970, 13, 12935, 30, 151645]

Decoded: Hello, world!

Original: The quick brown fox
Decoded: The quick brown fox
Match: True
```

---

## Exemplos Avançados

### Exemplo 7: Geração Iterativa

**Propósito:** Criar história colaborativa com o modelo.

```python
from inference_pio.models.qwen3_vl_2b import Qwen3VLGenerator

generator = Qwen3VLGenerator(
    model_path="H:/Qwen3-VL-2B-Instruct/model.safetensors"
)

# Geração iterativa (estilo conversacional)
history = []
num_iterations = 5

print("Iniciando geração iterativa...\n")

for i in range(num_iterations):
    # Criar prompt baseado no histórico
    if history:
        prompt = f"Continue a história: {' '.join(history[-2:])}"
    else:
        prompt = "Era uma vez um dragão que"
    
    # Gerar continuação
    output = generator.generate(prompt, max_new_tokens=50)
    history.append(output)
    
    print(f"Iteração {i+1}:")
    print(f"  {output}\n")

# Imprimir história completa
print("\n" + "="*50)
print("HISTÓRIA COMPLETA:")
print("="*50)
print(" ".join(history))
```

**Saída Esperada:**
```
Iniciando geração iterativa...

Iteração 1:
  vivia em uma montanha distante...

Iteração 2:
  Protegia o reino de invasores...

...

==================================================
HISTÓRIA COMPLETA:
==================================================
vivía em uma montanha distante... Protegia o reino de invasores...
```

---

### Exemplo 8: Benchmark de Performance

**Propósito:** Medir tokens/segundo.

```python
import time
from inference_pio.models.qwen3_vl_2b import Qwen3VLGenerator

def benchmark(generator, prompt, num_runs=5, max_tokens=50):
    """
    Benchmark de performance.
    
    Args:
        generator: Instância de Qwen3VLGenerator
        prompt: Prompt de teste
        num_runs: Número de execuções
        max_tokens: Tokens por execução
    """
    times = []
    tokens_per_sec = []
    
    print(f"Benchmark: {num_runs} execuções, {max_tokens} tokens")
    print(f"Prompt: {prompt[:50]}...\n")
    
    for i in range(num_runs):
        start = time.time()
        output = generator.generate(prompt, max_new_tokens=max_tokens)
        elapsed = time.time() - start
        
        tps = max_tokens / elapsed if elapsed > 0 else 0
        
        times.append(elapsed)
        tokens_per_sec.append(tps)
        
        print(f"Run {i+1}: {elapsed:.2f}s ({tps:.2f} tokens/sec)")
    
    # Estatísticas
    avg_time = sum(times) / len(times)
    avg_tps = sum(tokens_per_sec) / len(tokens_per_sec)
    min_tps = min(tokens_per_sec)
    max_tps = max(tokens_per_sec)
    
    print(f"\n{'='*50}")
    print(f"Resultados:")
    print(f"  Tempo médio: {avg_time:.2f}s")
    print(f"  Tokens/sec médio: {avg_tps:.2f}")
    print(f"  Tokens/sec min: {min_tps:.2f}")
    print(f"  Tokens/sec max: {max_tps:.2f}")
    print(f"{'='*50}")
    
    return {
        'avg_time': avg_time,
        'avg_tps': avg_tps,
        'min_tps': min_tps,
        'max_tps': max_tps
    }

# Uso
if __name__ == "__main__":
    generator = Qwen3VLGenerator(
        model_path="H:/Qwen3-VL-2B-Instruct/model.safetensors"
    )
    
    results = benchmark(
        generator,
        "The future of artificial intelligence is",
        num_runs=5,
        max_tokens=50
    )
```

**Saída Esperada:**
```
Benchmark: 5 execuções, 50 tokens
Prompt: The future of artificial intelligence is...

Run 1: 2.50s (20.00 tokens/sec)
Run 2: 2.45s (20.41 tokens/sec)
Run 3: 2.55s (19.61 tokens/sec)
Run 4: 2.48s (20.16 tokens/sec)
Run 5: 2.52s (19.84 tokens/sec)

==================================================
Resultados:
  Tempo médio: 2.50s
  Tokens/sec médio: 20.00
  Tokens/sec min: 19.61
  Tokens/sec max: 20.41
==================================================
```

---

### Exemplo 9: Processamento em Lote Grande

**Propósito:** Processar muitos prompts eficientemente.

```python
import time
from inference_pio.models.qwen3_vl_2b import Qwen3VLGenerator

def process_large_batch(generator, prompts, batch_size=8):
    """
    Processa lote grande em chunks.
    
    Args:
        generator: Instância de Qwen3VLGenerator
        prompts: Lista de prompts
        batch_size: Tamanho do chunk
    
    Returns:
        Lista de outputs
    """
    all_outputs = []
    total_batches = (len(prompts) + batch_size - 1) // batch_size
    
    print(f"Processando {len(prompts)} prompts em batches de {batch_size}")
    print(f"Total de batches: {total_batches}\n")
    
    start_total = time.time()
    
    for i in range(0, len(prompts), batch_size):
        chunk = prompts[i:i + batch_size]
        batch_num = i // batch_size + 1
        
        print(f"Batch {batch_num}/{total_batches}...")
        
        batch_start = time.time()
        outputs = generator.generate_batch(chunk, max_new_tokens=50)
        batch_elapsed = time.time() - batch_start
        
        all_outputs.extend(outputs)
        
        print(f"  Completo em {batch_elapsed:.2f}s ({len(chunk)/batch_elapsed:.2f} prompts/sec)")
    
    total_elapsed = time.time() - start_total
    
    print(f"\n{'='*50}")
    print(f"Processamento completo!")
    print(f"  Total: {len(prompts)} prompts")
    print(f"  Tempo total: {total_elapsed:.2f}s")
    print(f"  Throughput: {len(prompts)/total_elapsed:.2f} prompts/sec")
    print(f"{'='*50}")
    
    return all_outputs

# Uso
if __name__ == "__main__":
    generator = Qwen3VLGenerator(
        model_path="H:/Qwen3-VL-2B-Instruct/model.safetensors"
    )
    
    # Criar 100 prompts
    prompts = [
        f"Prompt {i}: Generate a short story about"
        for i in range(100)
    ]
    
    outputs = process_large_batch(
        generator,
        prompts,
        batch_size=8
    )
    
    # Salvar resultados
    with open("outputs.txt", "w", encoding="utf-8") as f:
        for i, output in enumerate(outputs):
            f.write(f"Prompt {i+1}: {output}\n\n")
```

---

### Exemplo 10: Geração com Validação

**Propósito:** Validar qualidade da geração com retries.

```python
from inference_pio.models.qwen3_vl_2b import Qwen3VLGenerator

def generate_with_validation(
    generator,
    prompt,
    max_retries=3,
    min_length=10,
    **kwargs
):
    """
    Gera texto com validação de qualidade.
    
    Args:
        generator: Instância de Qwen3VLGenerator
        prompt: Prompt de entrada
        max_retries: Máximo de tentativas
        min_length: Comprimento mínimo do output
        **kwargs: Argumentos para generate()
    
    Returns:
        str: Texto gerado e validado
    
    Raises:
        RuntimeError: Se falhar em gerar texto válido
    """
    last_output = None
    
    for i in range(max_retries):
        # Aumentar temperatura a cada retry para mais variedade
        temperature = kwargs.get('temperature', 0.7) + (i * 0.1)
        
        output = generator.generate(
            prompt,
            temperature=temperature,
            **kwargs
        )
        
        last_output = output
        
        # Validação 1: Comprimento mínimo
        if len(output) < min_length:
            print(f"Retry {i+1}: Output muito curto ({len(output)} chars)")
            continue
        
        # Validação 2: Não é apenas whitespace
        if not output.strip():
            print(f"Retry {i+1}: Output vazio")
            continue
        
        # Validação 3: Não contém caracteres inválidos
        if '\ufffd' in output:  # Replacement character
            print(f"Retry {i+1}: Caracteres inválidos detectados")
            continue
        
        # Validado!
        print(f"Output validado na tentativa {i+1}")
        return output
    
    # Falhou em todas tentativas
    raise RuntimeError(
        f"Falha ao gerar texto válido após {max_retries} tentativas. "
        f"Último output: {last_output[:100] if last_output else 'None'}..."
    )

# Uso
if __name__ == "__main__":
    generator = Qwen3VLGenerator(
        model_path="H:/Qwen3-VL-2B-Instruct/model.safetensors"
    )
    
    try:
        output = generate_with_validation(
            generator,
            "Write a detailed explanation of",
            max_retries=3,
            min_length=50,
            max_new_tokens=100
        )
        print(f"\nOutput validado:\n{output}")
    except RuntimeError as e:
        print(f"Erro: {e}")
```

---

## Exemplos de Casos de Uso

### Caso 1: Chatbot Simples

```python
from inference_pio.models.qwen3_vl_2b import Qwen3VLGenerator

class SimpleChatbot:
    def __init__(self, model_path):
        self.generator = Qwen3VLGenerator(model_path=model_path)
        self.history = []
    
    def chat(self, user_input, max_tokens=100):
        """Responder a mensagem do usuário."""
        # Construir prompt com histórico
        if self.history:
            context = "\n".join(self.history[-4:])  # Últimas 2 trocas
            prompt = f"{context}\nUser: {user_input}\nAssistant:"
        else:
            prompt = f"User: {user_input}\nAssistant:"
        
        # Gerar resposta
        response = self.generator.generate(prompt, max_new_tokens=max_tokens)
        
        # Atualizar histórico
        self.history.append(f"User: {user_input}")
        self.history.append(f"Assistant: {response}")
        
        return response

# Uso
chatbot = SimpleChatbot("H:/Qwen3-VL-2B-Instruct/model.safetensors")

while True:
    user_input = input("You: ")
    if user_input.lower() in ('quit', 'exit'):
        break
    
    response = chatbot.chat(user_input)
    print(f"Bot: {response}")
```

---

### Caso 2: Gerador de Conteúdo SEO

```python
from inference_pio.models.qwen3_vl_2b import Qwen3VLGenerator

class SEOContentGenerator:
    def __init__(self, model_path):
        self.generator = Qwen3VLGenerator(model_path=model_path)
    
    def generate_article(self, topic, num_sections=3):
        """Gerar artigo SEO."""
        content = []
        
        # Título
        title_prompt = f"Create a catchy title about: {topic}"
        title = self.generator.generate(title_prompt, max_new_tokens=20)
        content.append(f"# {title.strip()}\n")
        
        # Introdução
        intro_prompt = f"Write an engaging introduction about {topic}"
        intro = self.generator.generate(intro_prompt, max_new_tokens=100)
        content.append(f"{intro.strip()}\n")
        
        # Seções
        for i in range(num_sections):
            section_prompt = f"Write section {i+1} about {topic}, focus on key aspects"
            section = self.generator.generate(section_prompt, max_new_tokens=150)
            content.append(f"## Section {i+1}\n{section.strip()}\n")
        
        # Conclusão
        conclusion_prompt = f"Write a conclusion about {topic}"
        conclusion = self.generator.generate(conclusion_prompt, max_new_tokens=80)
        content.append(f"## Conclusion\n{conclusion.strip()}")
        
        return "\n".join(content)

# Uso
generator = SEOContentGenerator("H:/Qwen3-VL-2B-Instruct/model.safetensors")

article = generator.generate_article(
    "The benefits of artificial intelligence in healthcare",
    num_sections=4
)

print(article)

# Salvar
with open("article.md", "w", encoding="utf-8") as f:
    f.write(article)
```

---

### Caso 3: Tradutor Simples

```python
from inference_pio.models.qwen3_vl_2b import Qwen3VLGenerator

class SimpleTranslator:
    def __init__(self, model_path):
        self.generator = Qwen3VLGenerator(model_path=model_path)
    
    def translate(self, text, source_lang="English", target_lang="Portuguese"):
        """Traduzir texto."""
        prompt = f"Translate the following text from {source_lang} to {target_lang}:\n\n{text}\n\nTranslation:"
        
        translation = self.generator.generate(
            prompt,
            max_new_tokens=200,
            temperature=0.3  # Baixa temperatura para precisão
        )
        
        return translation.strip()

# Uso
translator = SimpleTranslator("H:/Qwen3-VL-2B-Instruct/model.safetensors")

text = "Hello, how are you? I hope you're having a great day."

translation = translator.translate(text, "English", "Portuguese")
print(f"Original: {text}")
print(f"Translation: {translation}")
```

---

## Troubleshooting

### Problema: DLL não encontrada

```python
# Verificar DLLs antes de usar
import os

required_dlls = [
    'libswiglu_tensor_direct.dll',
    'attention_tensor_direct.dll',
    'libkv_cache_manager.dll',
]

missing = []
for dll in required_dlls:
    if not os.path.exists(dll):
        missing.append(dll)

if missing:
    print(f"DLLs faltando: {missing}")
    print("Execute: python scripts/build_all_dlls.py")
else:
    print("Todas DLLs encontradas!")
```

---

### Problema: Out of memory

```python
# Reduzir batch size e max_new_tokens
generator = Qwen3VLGenerator(
    model_path="H:/Qwen3-VL-2B-Instruct/model.safetensors",
    max_new_tokens=50  # Reduzir de 100 para 50
)

# Processar menos prompts por vez
small_batch = prompts[:4]  # Em vez de 16
outputs = generator.generate_batch(small_batch)
```

---

### Problema: Geração lenta

```python
# Verificar se está usando GPU
print(f"Device: {generator.device}")

# Se CPU, tentar forçar GPU
if generator.device == 'cpu':
    print("Usando CPU - considere usar device='cuda' se GPU disponível")
```

---

## Recursos Adicionais

- [API Reference](./API_REFERENCE_CURRENT.md) - Documentação completa das APIs
- [Qwen3VLGenerator Guide](./QWEN3VL_GENERATOR_GUIDE.md) - Guia detalhado
- [README Principal](../README.md) - Visão geral do projeto

---

**Documento Criado:** 2026-03-12  
**Última Atualização:** 2026-03-12
