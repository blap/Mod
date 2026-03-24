#!/usr/bin/env python3
"""
Configurar otimizações para Qwen3-VL-2B baseado em hardware.

Este script analisa o hardware disponível (RAM, GPU, tipo de disco)
e gera uma configuração ótima para rodar o modelo Qwen3-VL-2B.

Usage:
    python scripts/config_qwen3vl.py

Output:
    config/qwen3vl_optimized_config.json

Autor: Inference PIO Team
Data: 2026-03-06
"""

import json
import os
import sys
import time


def analyze_hardware():
    """Analisar hardware disponível."""
    from inference_pio.core.engine.system_utils import cpu_count, cpu_freq, disk_usage, virtual_memory

    # RAM
    mem = virtual_memory()
    ram_total = mem["total"] / 1e9
    ram_available = mem["available"] / 1e9

    # CPU
    cpu_count_val = cpu_count()
    cpu_freq_val = cpu_freq()
    cpu_freq_mhz = cpu_freq_val["current"] if cpu_freq_val else 0

    # GPU (se disponível) - usar nvidia-smi em vez de torch
    gpu_info = None
    try:
        import subprocess

        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
        )

        if result.returncode == 0:
            lines = result.stdout.strip().split("\n")
            if lines:
                parts = lines[0].split(", ")
                gpu_info = {
                    "name": parts[0],
                    "memory": float(parts[1].replace(" MiB", "")) / 1024 if len(parts) > 1 else 0,
                    "cuda_version": "N/A",  # Não disponível via nvidia-smi
                }
    except Exception:
        pass

    # Tipo de disco (simplificado)
    disk_type = "SSD"  # Assumir SSD
    disk = disk_usage(".")
    disk_free = disk["free"] / 1e9 if disk else 0

    # Testar velocidade de escrita
    test_file = ".speed_test_temp"
    try:
        start = time.time()
        with open(test_file, "wb") as f:
            f.write(b"x" * 1024 * 1024)  # 1MB
        elapsed = time.time() - start
        os.remove(test_file)

        if elapsed > 0:
            speed_mbps = 1.0 / elapsed

            if speed_mbps > 500:
                disk_type = "NVMe SSD"
            elif speed_mbps > 100:
                disk_type = "SSD"
            else:
                disk_type = "HDD"
    except Exception:
        pass

    return {
        "ram_total_gb": round(ram_total, 2),
        "ram_available_gb": round(ram_available, 2),
        "cpu_count": cpu_count_val,
        "cpu_freq_mhz": round(cpu_freq_mhz, 0),
        "gpu": gpu_info,
        "disk_type": disk_type,
        "disk_free_gb": round(disk_free, 2),
    }


def recommend_config(hardware):
    """Recomendar configuração baseada em hardware."""
    ram_total = hardware["ram_total_gb"]
    ram_available = hardware["ram_available_gb"]
    gpu_memory = hardware["gpu"]["memory"] if hardware["gpu"] else 0
    disk_type = hardware["disk_type"]

    config = {
        "use_cpu_offloading": True,
        "use_activation_checkpointing": True,
        "use_layerwise_execution": False,
        "use_dynamic_memory": True,
        "checkpoint_interval": 2,
    }

    # Configurar baseado em RAM total
    if ram_total < 8:
        # Pouca RAM (< 8GB)
        config["max_ram_mb"] = int(ram_available * 0.7 * 1024)
        config["max_cpu_memory_mb"] = int(ram_available * 0.5 * 1024)
        config["use_layerwise_execution"] = True
        config["checkpoint_interval"] = 1
        config["layer_cache_dir"] = "./layer_cache_ssd" if "SSD" in disk_type else "./layer_cache"
        print("[AVISO] RAM limitada - ativando layer-wise execution")
    elif ram_total < 16:
        # RAM média (8-16GB)
        config["max_ram_mb"] = int(ram_available * 0.75 * 1024)
        config["max_cpu_memory_mb"] = min(4096, int(ram_available * 0.5 * 1024))
        config["checkpoint_interval"] = 2
        print("[INFO] RAM adequada - ativando checkpointing")
    else:
        # RAM abundante (> 16GB)
        config["max_ram_mb"] = min(16384, int(ram_available * 0.8 * 1024))
        config["max_cpu_memory_mb"] = 8192
        config["checkpoint_interval"] = 4
        print("[INFO] RAM abundante - configurações relaxadas")

    # Configurar GPU
    if gpu_memory > 0:
        config["max_gpu_mb"] = int(gpu_memory * 0.8 * 1024)  # 80% da VRAM

        if gpu_memory < 2:
            print("[AVISO] VRAM limitada (< 2GB) - CPU offloading intensivo")
            config["use_cpu_offloading"] = True
            config["use_activation_checkpointing"] = True
        elif gpu_memory < 4:
            print("[INFO] VRAM moderada (2-4GB) - offloading balanceado")
            config["use_cpu_offloading"] = True
        else:
            print("[INFO] VRAM adequada (> 4GB) - offloading mínimo")
            config["use_cpu_offloading"] = False
    else:
        config["max_gpu_mb"] = 0
        print("[INFO] GPU não disponível - CPU-only mode")

    # Configurar cache baseado em tipo de disco
    if "NVMe" in disk_type:
        config["layer_cache_dir"] = "./layer_cache_nvme"
        print("[INFO] NVMe detectado - cache de alta velocidade")
    elif "SSD" in disk_type:
        config["layer_cache_dir"] = "./layer_cache_ssd"
        print("[INFO] SSD detectado - cache de velocidade média")
    else:
        config["layer_cache_dir"] = "./layer_cache_hdd"
        print("[AVISO] HDD detectado - cache lento (considere SSD)")

    # Auto-otimize
    config["auto_optimize"] = True

    return config


def save_config(hardware, config, output_file):
    """Salvar configuração em arquivo JSON."""
    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    output = {
        "hardware": hardware,
        "optimization_config": config,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)


def print_config(config):
    """Imprimir configuração formatada."""
    print("\n" + "=" * 70)
    print("Configuração Recomendada")
    print("=" * 70)

    print("\nOtimizações:")
    print(f"  CPU Offloading: {config['use_cpu_offloading']}")
    print(f"  Activation Checkpointing: {config['use_activation_checkpointing']}")
    print(f"  Layer-wise Execution: {config['use_layerwise_execution']}")
    print(f"  Dynamic Memory: {config['use_dynamic_memory']}")
    print(f"  Auto-optimize: {config['auto_optimize']}")

    print("\nLimites de Memória:")
    print(f"  RAM: {config['max_ram_mb']}MB")
    print(f"  CPU Cache: {config['max_cpu_memory_mb']}MB")
    print(f"  GPU: {config['max_gpu_mb']}MB")

    print("\nCheckpointing:")
    print(f"  Interval: {config['checkpoint_interval']} layers")

    print(f"\nCache Directory: {config['layer_cache_dir']}")

    print("\n" + "=" * 70)


def main():
    print("=" * 70)
    print("Configuração Automática - Qwen3-VL-2B")
    print("=" * 70)

    # Analisar hardware
    print("\nAnalisando hardware...")
    hardware = analyze_hardware()

    print("\nHardware Detectado:")
    print(f"  RAM Total: {hardware['ram_total_gb']:.1f}GB")
    print(f"  RAM Disponível: {hardware['ram_available_gb']:.1f}GB")
    print(f"  CPUs: {hardware['cpu_count']} @ {hardware['cpu_freq_mhz']:.0f}MHz")

    if hardware["gpu"]:
        print(f"  GPU: {hardware['gpu']['name']} ({hardware['gpu']['memory']:.1f}GB VRAM)")
        if hardware["gpu"].get("cuda_version"):
            print(f"       CUDA: {hardware['gpu']['cuda_version']}")
    else:
        print("  GPU: Não disponível")

    print(f"  Disco: {hardware['disk_type']} ({hardware['disk_free_gb']:.1f}GB livre)")

    # Gerar configuração
    print("\nGerando configuração ótima...")
    config = recommend_config(hardware)

    # Imprimir configuração
    print_config(config)

    # Salvar configuração
    output_file = "config/qwen3vl_optimized_config.json"
    save_config(hardware, config, output_file)
    print(f"\nConfiguração salva em: {output_file}")

    # Instruções de uso
    print("\n" + "=" * 70)
    print("Como Usar")
    print("=" * 70)
    print(
        """
Para usar esta configuração no seu código:

    import json
    from inference_pio.models.qwen3_vl_2b.model_optimized import OptimizedQwen3VL2BModel

    # Carregar configuração
    with open('config/qwen3vl_optimized_config.json') as f:
        config_data = json.load(f)

    opt_config = config_data['optimization_config']

    # Criar modelo
    model = OptimizedQwen3VL2BModel(
        config,
        device='cuda:0' if opt_config['max_gpu_mb'] > 0 else 'cpu',
        use_optimizations=True,
        optimization_config=opt_config
    )

Ou use o script de teste:

    python test_layerwise_real_model.py
    python test_gpu_mx330.py
"""
    )

    print("\n" + "=" * 70)
    print("CONFIGURAÇÃO CONCLUÍDA")
    print("=" * 70)

    return 0


if __name__ == "__main__":
    sys.exit(main())
