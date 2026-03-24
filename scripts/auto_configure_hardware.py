"""
Configuração Automática - Multi-GPU + CPU Multi-Core

Detecta hardware e configura automaticamente a melhor configuração
para inferência do Qwen3-VL-2B.

Usage:
    python scripts/auto_configure_hardware.py
"""

import sys
import os
import json

sys.path.insert(0, os.path.abspath('src'))

def detect_hardware():
    """Detectar hardware disponível."""
    hardware = {
        'cpu': {
            'cores': 0,
            'threads': 0,
            'name': '',
        },
        'gpu_nvidia': {
            'available': False,
            'name': '',
            'vram_gb': 0,
            'compute_capability': '',
        },
        'gpu_intel': {
            'available': False,
            'name': '',
        },
    }
    
    # Detectar CPU
    try:
        import psutil
        hardware['cpu']['cores'] = psutil.cpu_count(logical=False)
        hardware['cpu']['threads'] = psutil.cpu_count(logical=True)
        
        # Pegar nome da CPU
        import platform
        hardware['cpu']['name'] = platform.processor()
    except:
        pass
    
    # Detectar NVIDIA GPU
    try:
        import ctypes
        cudart = ctypes.CDLL('cudart64_12.dll')
        
        device_count = ctypes.c_int()
        cudart.cudaGetDeviceCount(ctypes.byref(device_count))
        
        if device_count.value > 0:
            hardware['gpu_nvidia']['available'] = True
            
            # Nome do dispositivo
            name_buffer = ctypes.create_string_buffer(256)
            cudart.cudaDeviceGetName(name_buffer, 256, 0)
            hardware['gpu_nvidia']['name'] = name_buffer.value.decode('utf-8')
            
            # VRAM
            free_mem = ctypes.c_size_t()
            total_mem = ctypes.c_size_t()
            cudart.cudaMemGetInfo(ctypes.byref(free_mem), ctypes.byref(total_mem))
            hardware['gpu_nvidia']['vram_gb'] = total_mem.value / (1024**3)
            
            # Compute capability
            major = ctypes.c_int()
            minor = ctypes.c_int()
            cudart.cudaDeviceGetAttribute(ctypes.byref(major), 75, 0)
            cudart.cudaDeviceGetAttribute(ctypes.byref(minor), 76, 0)
            hardware['gpu_nvidia']['compute_capability'] = f"{major.value}.{minor.value}"
    except:
        pass
    
    # Detectar Intel GPU (via DirectX)
    try:
        # Verificar se há Intel GPU no sistema
        import subprocess
        result = subprocess.run(['dxdiag', '/t', 'temp_gpu.txt'], 
                                capture_output=True, timeout=5)
        with open('temp_gpu.txt', 'r', errors='ignore') as f:
            content = f.read()
            if 'Intel' in content and 'UHD' in content:
                hardware['gpu_intel']['available'] = True
                hardware['gpu_intel']['name'] = 'Intel UHD Graphics'
        os.remove('temp_gpu.txt')
    except:
        pass
    
    return hardware


def recommend_config(hardware):
    """Recomendar configuração baseada no hardware."""
    recommendations = {
        'config_name': '',
        'device': '',
        'gpu_layers': 0,
        'cpu_layers': 0,
        'cpu_threads': 0,
        'estimated_tps': '',
        'reasoning': '',
    }
    
    nvidia = hardware['gpu_nvidia']
    cpu = hardware['cpu']
    
    # Calcular camadas baseado na VRAM
    # Qwen3-VL-2B: ~4GB em FP16, ~2GB em FP16 por 14 camadas
    vram_gb = nvidia['vram_gb']
    
    if nvidia['available'] and vram_gb >= 1.5:
        # Usar GPU + CPU
        gpu_layers = min(28, int(vram_gb * 7))  # ~7 camadas por GB
        cpu_layers = 28 - gpu_layers
        
        recommendations['config_name'] = 'GPU + CPU (Recomendado)'
        recommendations['device'] = 'heterogeneous'
        recommendations['gpu_layers'] = gpu_layers
        recommendations['cpu_layers'] = cpu_layers
        recommendations['cpu_threads'] = cpu['threads']
        recommendations['estimated_tps'] = '25-40 tokens/sec'
        recommendations['reasoning'] = f'''
- NVIDIA {nvidia['name']} com {vram_gb:.1f}GB VRAM
- CPU {cpu['threads']} threads para camadas restantes
- Divisao ideal: {gpu_layers} camadas GPU + {cpu_layers} camadas CPU
- VRAM uso: ~{gpu_layers * 0.14:.1f}GB
'''
    elif nvidia['available']:
        # GPU com pouca VRAM
        recommendations['config_name'] = 'GPU Somente (Quantizacao Recomendada)'
        recommendations['device'] = 'cuda'
        recommendations['gpu_layers'] = 28
        recommendations['cpu_layers'] = 0
        recommendations['cpu_threads'] = 4
        recommendations['estimated_tps'] = '15-25 tokens/sec (Q4_K_M)'
        recommendations['reasoning'] = f'''
- NVIDIA {nvidia['name']} com apenas {vram_gb:.1f}GB VRAM
- Necessario quantizacao Q4_K_M
- Todas 28 camadas na GPU
'''
    else:
        # Somente CPU
        recommendations['config_name'] = 'CPU Somente'
        recommendations['device'] = 'cpu'
        recommendations['gpu_layers'] = 0
        recommendations['cpu_layers'] = 28
        recommendations['cpu_threads'] = cpu['threads']
        recommendations['estimated_tps'] = '8-15 tokens/sec'
        recommendations['reasoning'] = f'''
- Sem GPU NVIDIA disponivel
- CPU {cpu['cores']} cores / {cpu['threads']} threads
- Todas 28 camadas na CPU
- RAM necessaria: ~4GB (FP16) ou ~2GB (Q4_K_M)
'''
    
    return recommendations


def generate_config_file(config):
    """Gerar arquivo de configuração JSON."""
    config_json = {
        'inference_config': {
            'model': 'qwen3_vl_2b',
            'device': config['device'],
            'gpu_layers': config['gpu_layers'],
            'cpu_layers': config['cpu_layers'],
            'cpu_threads': config['cpu_threads'],
            'batch_size': 1,
            'flash_attention': True,
            'use_openmp': True,
        },
        'hardware_detected': True,
    }
    
    with open('config/auto_config.json', 'w') as f:
        json.dump(config_json, f, indent=2)
    
    print(f"\n[OK] Configuracao salva em: config/auto_config.json")
    return config_json


def main():
    print("=" * 70)
    print("CONFIGURAÇÃO AUTOMÁTICA - MULTI-GPU + CPU MULTI-CORE")
    print("=" * 70)
    print()
    
    # Detectar hardware
    print("Detectando hardware...")
    hardware = detect_hardware()
    
    print(f"\nCPU: {hardware['cpu']['name']}")
    print(f"  - Cores: {hardware['cpu']['cores']}")
    print(f"  - Threads: {hardware['cpu']['threads']}")
    
    if hardware['gpu_nvidia']['available']:
        print(f"\nGPU NVIDIA: {hardware['gpu_nvidia']['name']}")
        print(f"  - VRAM: {hardware['gpu_nvidia']['vram_gb']:.1f}GB")
        print(f"  - Compute: {hardware['gpu_nvidia']['compute_capability']}")
    else:
        print("\nGPU NVIDIA: Não detectada")
    
    if hardware['gpu_intel']['available']:
        print(f"\nGPU Intel: {hardware['gpu_intel']['name']}")
    else:
        print("\nGPU Intel: Não detectada")
    
    print()
    print()
    
    # Gerar recomendação
    print("Gerando recomendação...")
    config = recommend_config(hardware)
    
    print(f"\n[OK] CONFIGURACAO RECOMENDADA: {config['config_name']}")
    print()
    print(f"  device: {config['device']}")
    print(f"  gpu_layers: {config['gpu_layers']}")
    print(f"  cpu_layers: {config['cpu_layers']}")
    print(f"  cpu_threads: {config['cpu_threads']}")
    print(f"  TPS Estimado: {config['estimated_tps']}")
    print()
    print(f"Motivo:")
    print(config['reasoning'])
    
    # Gerar arquivo de configuração
    os.makedirs('config', exist_ok=True)
    generate_config_file(config)
    
    print()
    print("=" * 70)
    print("CONFIGURAÇÃO CONCLUÍDA")
    print("=" * 70)


if __name__ == '__main__':
    main()
