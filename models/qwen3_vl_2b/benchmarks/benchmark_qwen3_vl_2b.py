#!/usr/bin/env python3
"""
Benchmark Inferencer API - Qwen3-VL-2B-Instruct

Testa a nova API Inferencer com o modelo Qwen3-VL-2B-Instruct.

Usage:
    python benchmark_qwen3_vl_2b.py --tokens 50
    python benchmark_qwen3_vl_2b.py --model "H:\Qwen3-VL-2B-Instruct"
"""

import sys
import os
import time
import argparse
from datetime import datetime
from pathlib import Path

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../")))

from inference_pio.models.qwen3_vl_2b import Inferencer

# Caminho default do modelo
DEFAULT_MODEL_PATH = r"H:\Qwen3-VL-2B-Instruct\model.safetensors"


def check_model_path(path: str) -> bool:
    """Verificar se caminho do modelo existe."""
    if not path:
        return False
    
    # Verificar arquivo direto
    if os.path.isfile(path):
        size_gb = os.path.getsize(path) / (1024**3)
        print(f"✅ Modelo encontrado: {path} ({size_gb:.2f} GB)")
        return True
    
    # Verificar diretório
    if os.path.isdir(path):
        # Procurar model.safetensors
        model_file = os.path.join(path, "model.safetensors")
        if os.path.isfile(model_file):
            size_gb = os.path.getsize(model_file) / (1024**3)
            print(f"✅ Modelo encontrado: {model_file} ({size_gb:.2f} GB)")
            return True
        
        # Procurar outros arquivos
        files = os.listdir(path)
        print(f"📁 Diretório: {path}")
        print(f"   Arquivos: {len(files)}")
        if files:
            print(f"   Exemplos: {files[:5]}")
        return False
    
    return False


def run_benchmark(model_path: str, tokens: int = 50, device: str = 'cpu'):
    """
    Rodar benchmark com modelo real.
    
    Args:
        model_path: Caminho para modelo
        tokens: Número de tokens para gerar
        device: 'cpu' ou 'cuda'
    """
    print("\n" + "="*60)
    print("BENCHMARK QWEN3-VL-2B-INSTRUCT - INFERENCER API")
    print("="*60)
    print(f"Data: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Modelo: {model_path}")
    print(f"Device: {device.upper()}")
    print(f"Tokens: {tokens}")
    print("="*60 + "\n")
    
    # Verificar modelo
    if not check_model_path(model_path):
        print(f"❌ Modelo não encontrado em: {model_path}")
        print("\nCaminhos alternativos:")
        print("  - H:\\Qwen3-VL-2B-Instruct\\model.safetensors")
        print("  - H:\\Qwen3-VL-2B-Instruct\\")
        return None
    
    # Carregar Inferencer
    print("\nCarregando Inferencer...")
    start_load = time.time()
    
    try:
        inferencer = Inferencer(
            model_path=model_path,
            device=device,
            max_new_tokens=tokens
        )
        load_time = time.time() - start_load
        print(f"✅ Inferencer carregado em {load_time:.2f}s")
        
    except Exception as e:
        print(f"❌ Erro ao carregar Inferencer: {e}")
        import traceback
        traceback.print_exc()
        return None
    
    # Prompts de benchmark
    prompts = [
        ("Explain quantum entanglement", "Ciência"),
        ("Write a haiku about programming", "Criativo"),
        ("What is the capital of France?", "Conhecimento"),
    ]
    
    results = []
    
    print("\n" + "-"*60)
    print("EXECUTANDO BENCHMARK")
    print("-"*60)
    
    for prompt_text, category in prompts:
        print(f"\n[{category}] Prompt: {prompt_text}")
        
        # Medir geração
        start_gen = time.time()
        
        try:
            output = inferencer.generate(
                prompt_text,
                max_new_tokens=tokens,
                temperature=0.7,
                top_p=0.9,
                top_k=40
            )
            
            total_time = time.time() - start_gen
            
            # Contar tokens
            output_tokens = len(inferencer.encode(output))
            tps = output_tokens / total_time if total_time > 0 else 0
            
            print(f"  Tempo: {total_time:.2f}s")
            print(f"  Tokens: {output_tokens}")
            print(f"  📊 TPS: {tps:.2f}")
            print(f"  Output: {output[:100]}...")
            
            results.append({
                'category': category,
                'prompt': prompt_text,
                'tokens': output_tokens,
                'time': total_time,
                'tps': tps,
                'output': output
            })
            
        except Exception as e:
            print(f"  ❌ Erro: {e}")
            results.append({
                'category': category,
                'prompt': prompt_text,
                'error': str(e)
            })
    
    # Resumo
    print("\n" + "="*60)
    print("RESUMO DO BENCHMARK")
    print("="*60)
    
    if results:
        successful = [r for r in results if 'tps' in r]
        if successful:
            avg_tps = sum(r['tps'] for r in successful) / len(successful)
            total_tokens = sum(r['tokens'] for r in successful)
            total_time = sum(r['time'] for r in successful)
            
            print(f"\n📊 MÉTRICAS GERAIS:")
            print(f"  Load time: {load_time:.2f}s")
            print(f"  Total tokens: {total_tokens}")
            print(f"  Tempo total: {total_time:.2f}s")
            print(f"  🚀 MÉDIA TPS: {avg_tps:.2f} tokens/sec")
            
            print(f"\n📈 POR CATEGORIA:")
            for r in successful:
                print(f"  {r['category']:<12} {r['tps']:>6.2f} TPS  ({r['tokens']} tokens)")
            
            # Comparativo
            print(f"\n📊 COMPARATIVO:")
            if avg_tps < 10:
                print(f"  Performance: CPU (baixo)")
            elif avg_tps < 30:
                print(f"  Performance: CPU (médio) ou GPU antiga")
            elif avg_tps < 60:
                print(f"  Performance: GPU RTX 3060/4060")
            else:
                print(f"  Performance: GPU RTX 4090")
        else:
            print("  ❌ Nenhum benchmark completado com sucesso")
    
    print("\n" + "="*60)
    
    return {
        'model_path': model_path,
        'device': device,
        'load_time': load_time,
        'results': results
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Benchmark Qwen3-VL-2B-Instruct')
    parser.add_argument('--model', type=str, default=DEFAULT_MODEL_PATH,
                       help=f'Caminho do modelo (default: {DEFAULT_MODEL_PATH})')
    parser.add_argument('--tokens', type=int, default=50,
                       help='Número de tokens para gerar (default: 50)')
    parser.add_argument('--device', type=str, default='cpu', choices=['cpu', 'cuda'],
                       help='Device: cpu ou cuda (default: cpu)')
    parser.add_argument('--save', type=str, default=None,
                       help='Salvar resultados em arquivo JSON')
    
    args = parser.parse_args()
    
    # Executar benchmark
    results = run_benchmark(
        model_path=args.model,
        tokens=args.tokens,
        device=args.device
    )
    
    # Salvar resultados
    if results and args.save:
        import json
        with open(args.save, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"\n✅ Resultados salvos em: {args.save}")
