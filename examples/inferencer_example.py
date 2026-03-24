#!/usr/bin/env python3
"""
Exemplo completo de uso do Inferencer (API v2.0).

Este script demonstra como usar a nova API unificada Inferencer
para geração de texto com todas as otimizações ativadas automaticamente.

Features demonstradas:
    - Geração básica de texto
    - Geração em batch
    - Parâmetros customizados (temperature, top_p, top_k)
    - Encode/Decode de tokens
    - Context manager para cleanup automático
    - Tratamento de erros

Uso:
    python examples/inferencer_example.py

Nota:
    Este script requer que o modelo Qwen3-VL-2B esteja disponível
    no caminho especificado. Ajuste MODEL_PATH conforme necessário.
"""

import os
import sys
import logging
import time

# Configurar logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Caminho para o modelo (AJUSTE CONFORME NECESSÁRIO)
MODEL_PATH = "H:/Qwen3-VL-2B-Instruct/model.safetensors"


def example_basic_generation():
    """
    Exemplo 1: Geração Simples

    Demonstração básica de geração de texto com parâmetros padrão.
    """
    print("\n" + "=" * 70)
    print(" EXEMPLO 1: Geração Simples")
    print("=" * 70)

    from inference_pio.models.qwen3_vl_2b import Inferencer

    if not os.path.exists(MODEL_PATH):
        print(f"Modelo não encontrado em: {MODEL_PATH}")
        print("Por favor, ajuste o MODEL_PATH no início do script.")
        return

    # Inicializar inferencer
    print("\n1. Inicializando Inferencer...")
    inferencer = Inferencer(
        model_path=MODEL_PATH,
        device='auto',  # Auto-detect GPU/CPU
        max_new_tokens=100
    )

    # Gerar texto
    print("\n2. Gerando texto...")
    prompt = "Once upon a time"

    output = inferencer.generate(
        prompt,
        max_new_tokens=50,
        temperature=0.7,
        top_p=0.9,
        top_k=40
    )

    print(f"\nPrompt: {prompt}")
    print(f"Resposta: {output}")


def example_batch_generation():
    """
    Exemplo 2: Geração em Batch

    Demonstração de geração múltipla com continuous batching.
    """
    print("\n" + "=" * 70)
    print(" EXEMPLO 2: Geração em Batch")
    print("=" * 70)

    from inference_pio.models.qwen3_vl_2b import Inferencer

    if not os.path.exists(MODEL_PATH):
        print(f"Modelo não encontrado em: {MODEL_PATH}")
        return

    inferencer = Inferencer(model_path=MODEL_PATH)

    prompts = [
        "The future of AI is",
        "Once upon a time",
        "In a world where",
        "The capital of France is",
        "Python is a programming language that"
    ]

    print(f"\nGerando para {len(prompts)} prompts...")

    start_time = time.time()

    outputs = inferencer.generate_batch(
        prompts,
        max_new_tokens=30,
        temperature=0.7,
        top_p=0.9
    )

    elapsed = time.time() - start_time

    print(f"\nResultados (tempo total: {elapsed:.2f}s):")
    print("-" * 70)

    for i, (prompt, output) in enumerate(zip(prompts, outputs), 1):
        print(f"\n{i}. {prompt}")
        print(f"   → {output[:60]}...")

    print("-" * 70)


def example_custom_parameters():
    """
    Exemplo 3: Parâmetros Customizados

    Demonstração de geração com diferentes parâmetros de sampling.
    """
    print("\n" + "=" * 70)
    print(" EXEMPLO 3: Parâmetros Customizados")
    print("=" * 70)

    from inference_pio.models.qwen3_vl_2b import Inferencer

    if not os.path.exists(MODEL_PATH):
        print(f"Modelo não encontrado em: {MODEL_PATH}")
        return

    inferencer = Inferencer(model_path=MODEL_PATH)

    prompt = "Write a haiku about"

    print(f"\nPrompt: {prompt}")
    print("-" * 70)

    # Testar diferentes temperaturas
    temperatures = [0.1, 0.5, 0.7, 0.9]

    for temp in temperatures:
        print(f"\nTemperatura: {temp}")

        output = inferencer.generate(
            prompt,
            max_new_tokens=50,
            temperature=temp,
            top_p=0.9,
            top_k=40
        )

        print(f"  → {output[:80]}...")

    print("-" * 70)


def example_encode_decode():
    """
    Exemplo 4: Encode/Decode

    Demonstração de codificação e decodificação de tokens.
    """
    print("\n" + "=" * 70)
    print(" EXEMPLO 4: Encode/Decode")
    print("=" * 70)

    from inference_pio.models.qwen3_vl_2b import Inferencer

    if not os.path.exists(MODEL_PATH):
        print(f"Modelo não encontrado em: {MODEL_PATH}")
        return

    inferencer = Inferencer(model_path=MODEL_PATH)

    text = "Hello, world!"

    # Encode
    tokens = inferencer.encode(text, add_bos=True, add_eos=False)
    print(f"\nTexto original: {text}")
    print(f"Tokens: {tokens}")
    print(f"Número de tokens: {len(tokens)}")

    # Decode
    decoded = inferencer.decode(tokens)
    print(f"\nTexto decodificado: {decoded}")


def example_context_manager():
    """
    Exemplo 5: Context Manager

    Demonstração de uso com context manager para cleanup automático.
    """
    print("\n" + "=" * 70)
    print(" EXEMPLO 5: Context Manager")
    print("=" * 70)

    from inference_pio.models.qwen3_vl_2b import Inferencer

    if not os.path.exists(MODEL_PATH):
        print(f"Modelo não encontrado em: {MODEL_PATH}")
        return

    # Usar com context manager
    with Inferencer(model_path=MODEL_PATH) as inferencer:
        prompt = "The meaning of life is"
        output = inferencer.generate(prompt, max_new_tokens=50)

        print(f"\nPrompt: {prompt}")
        print(f"Resposta: {output}")

    # Cleanup automático ao sair do bloco 'with'
    print("\nCleanup automático realizado!")


def example_error_handling():
    """
    Exemplo 6: Tratamento de Erros

    Demonstração de como lidar com erros comuns.
    """
    print("\n" + "=" * 70)
    print(" EXEMPLO 6: Tratamento de Erros")
    print("=" * 70)

    from inference_pio.models.qwen3_vl_2b import Inferencer

    # Testar com caminho inválido
    invalid_path = "C:/caminho/invalido/model.safetensors"

    print(f"\nTentando carregar modelo inexistente: {invalid_path}")

    try:
        inferencer = Inferencer(model_path=invalid_path)
    except FileNotFoundError as e:
        print(f"✓ Erro capturado (FileNotFoundError): {str(e)[:100]}...")
    except RuntimeError as e:
        print(f"✓ Erro capturado (RuntimeError): {str(e)[:100]}...")

    # Verificar DLLs obrigatórias
    print("\nVerificando DLLs obrigatórias:")

    required_dlls = [
        'libswiglu_tensor_direct.dll',
        'attention_tensor_direct.dll',
        'libkv_cache_manager.dll',
        'libtoken_cache.dll',
        'libspeculative_decode.dll',
        'memory_guardian.dll'
    ]

    for dll in required_dlls:
        dll_path = find_dll(dll)
        status = "✓" if dll_path else "✗"
        print(f"  {status} {dll}: {'ENCONTRADA' if dll_path else 'NÃO ENCONTRADA'}")


def example_advanced_features():
    """
    Exemplo 7: Features Avançadas

    Demonstração de features avançadas do Inferencer.
    """
    print("\n" + "=" * 70)
    print(" EXEMPLO 7: Features Avançadas")
    print("=" * 70)

    from inference_pio.models.qwen3_vl_2b import Inferencer

    if not os.path.exists(MODEL_PATH):
        print(f"Modelo não encontrado em: {MODEL_PATH}")
        return

    # Inicializar com features customizadas
    print("\n1. Inicializando com features customizadas...")
    inferencer = Inferencer(
        model_path=MODEL_PATH,
        device='auto',
        max_new_tokens=100,
        enable_speculative=True,      # Speculative decoding
        enable_kv_cache=True,         # KV cache
        enable_token_cache=True       # Token cache
    )

    print(f"\n2. Informações de hardware:")
    print(f"   RAM: {inferencer.hardware_info.ram_gb:.1f}GB")
    print(f"   VRAM: {inferencer.hardware_info.vram_gb:.1f}GB")
    print(f"   CPU Threads: {inferencer.hardware_info.cpu_threads}")
    print(f"   CUDA: {inferencer.hardware_info.has_cuda}")
    print(f"   Device: {inferencer.device}")

    print(f"\n3. Configuração de hardware:")
    print(f"   Batch size: {inferencer.config.batch_size}")
    print(f"   Speculative K: {inferencer.config.speculative_k}")
    print(f"   KV cache size: {inferencer.config.kv_cache_size}")

    # Gerar texto
    print("\n4. Gerando texto...")
    prompt = "Explain quantum computing in simple terms"

    output = inferencer.generate(
        prompt,
        max_new_tokens=100,
        temperature=0.7,
        top_p=0.9,
        top_k=40
    )

    print(f"\nPrompt: {prompt}")
    print(f"Resposta: {output[:200]}...")


def find_dll(dll_name: str) -> str:
    """
    Procurar DLL no sistema de arquivos.

    Args:
        dll_name: Nome da DLL

    Returns:
        Caminho completo ou None se não encontrada
    """
    base_dir = os.path.dirname(os.path.abspath(__file__))

    search_paths = [
        os.path.join(base_dir, '..', 'src', 'inference_pio', 'plugins', 'common', dll_name),
        os.path.join(base_dir, 'src', 'inference_pio', 'plugins', 'common', dll_name),
        os.path.join(base_dir, '..', 'build', 'bin', dll_name),
        os.path.join(base_dir, 'build', 'bin', dll_name),
        dll_name,
    ]

    for path in search_paths:
        normalized = os.path.normpath(path)
        if os.path.exists(normalized):
            return normalized

    return None


def main():
    """
    Executar todos os exemplos.
    """
    print("\n" + "=" * 70)
    print(" Inferencer (v2.0) - Exemplos de Uso")
    print("=" * 70)
    print(f"\nModel Path: {MODEL_PATH}")
    print(f"Model exists: {os.path.exists(MODEL_PATH)}")

    # Executar exemplos
    examples = [
        ("Geração Simples", example_basic_generation),
        ("Geração em Batch", example_batch_generation),
        ("Parâmetros Customizados", example_custom_parameters),
        ("Encode/Decode", example_encode_decode),
        ("Context Manager", example_context_manager),
        ("Tratamento de Erros", example_error_handling),
        ("Features Avançadas", example_advanced_features),
    ]

    for name, func in examples:
        try:
            func()
        except Exception as e:
            print(f"\nErro no exemplo '{name}': {e}")
            logger.exception("Detalhes do erro:")

    print("\n" + "=" * 70)
    print(" Todos exemplos concluídos!")
    print("=" * 70)


if __name__ == '__main__':
    main()
