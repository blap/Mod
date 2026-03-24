#!/usr/bin/env python3
"""
Validação de Carregamento CUDA - Testa se DLLs CUDA estão sendo carregadas.

Uso:
    python validate_cuda_load.py

Saída esperada:
    - Lista de DLLs encontradas
    - Status de carregamento
    - CUDA disponível: True/False
"""

import sys
import os
from pathlib import Path

# Adicionar src ao path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


def validate_cuda_dlls():
    """Validar carregamento de DLLs CUDA."""
    print("=" * 70)
    print("VALIDAÇÃO DE CARREGAMENTO CUDA")
    print("=" * 70)
    print()

    # 1. Listar DLLs disponíveis
    print("1. LISTANDO DLLs CUDA DISPONÍVEIS")
    print("-" * 70)

    cuda_dll_names = [
        "cuda_attention.dll",
        "cuda_matmul.dll",
        "cuda_softmax.dll",
        "cuda_norm.dll",
        "cuda_kernels.dll",
    ]

    possible_paths = [
        Path(__file__).parent.parent / "src" / "inference_pio" / "models" / "qwen3_vl_2b" / "build",
        Path(__file__).parent.parent / "src" / "inference_pio" / "plugins" / "cuda" / "build",
        Path(__file__).parent.parent / "src" / "inference_pio" / "plugins" / "cuda",
        Path.cwd(),
    ]

    found_dlls = {}

    for dll_name in cuda_dll_names:
        for base_path in possible_paths:
            dll_path = base_path / dll_name
            if dll_path.exists():
                found_dlls[dll_name] = str(dll_path)
                print(f"  ✓ {dll_name}: {dll_path}")
                break
        else:
            print(f"  ✗ {dll_name}: NÃO ENCONTRADA")

    print()
    print(f"Total encontradas: {len(found_dlls)}/{len(cuda_dll_names)}")
    print()

    # 2. Testar carregamento com DLLManager
    print("2. TESTANDO CARREGAMENTO COM DLLManager")
    print("-" * 70)

    try:
        from inference_pio.models.qwen3_vl_2b.utils.dll_manager import DLLManager

        manager = DLLManager()
        cuda_libs = manager.load_cuda_kernels()

        print(f"  DLLs carregadas: {len(cuda_libs)}/{len(cuda_dll_names)}")
        for name, lib in cuda_libs.items():
            print(f"  ✓ {name}: {lib}")

    except Exception as e:
        print(f"  ✗ Erro ao carregar: {e}")
        import traceback

        traceback.print_exc()

    print()

    # 3. Testar GPU Detector
    print("3. TESTANDO GPU DETECTOR")
    print("-" * 70)

    try:
        from inference_pio.models.qwen3_vl_2b.gpu_detector import (
            GPUDetector,
            is_cuda_available,
        )

        detector = GPUDetector()
        summary = detector.get_hardware_summary()

        print(f"  CUDA Available: {summary['cuda_available']}")
        if summary["cuda_available"]:
            print(f"  GPU Count: {summary['gpu_count']}")
            print(f"  Primary GPU: {summary['primary_gpu']}")
            print(f"  Compute Capability: {summary['compute_capability']}")
            print(f"  VRAM: {summary['vram_total_mb']} MB")
            print(f"  CUDA Version: {summary['cuda_version']}")
        else:
            print("  CUDA não disponível - verificando causas...")

            # Verificar nvidia-smi
            import subprocess

            try:
                result = subprocess.run(
                    ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                if result.returncode == 0:
                    print(f"  ✓ nvidia-smi disponível")
                    print(f"    GPUs: {result.stdout.strip()}")
                else:
                    print(f"  ✗ nvidia-smi falhou")
            except Exception as e:
                print(f"  ✗ nvidia-smi erro: {e}")

    except Exception as e:
        print(f"  ✗ Erro no GPU detector: {e}")
        import traceback

        traceback.print_exc()

    print()

    # 4. Testar Inferencer (se modelo disponível)
    print("4. TESTANDO INFERENCER (opcional)")
    print("-" * 70)

    # Procurar modelo no drive H:
    model_path = None
    h_paths = [
        r"H:\Qwen3-VL-2B-Instruct",
        r"H:\models\Qwen3-VL-2B-Instruct",
        r"H:\AI_Models\Qwen3-VL-2B-Instruct",
    ]

    for p in h_paths:
        if os.path.exists(p):
            model_file = os.path.join(p, "model.safetensors")
            if os.path.exists(model_file):
                model_path = p
                break

    if model_path:
        print(f"  Modelo encontrado: {model_path}")
        print("  Tentando carregar Inferencer...")

        try:
            from inference_pio.models.qwen3_vl_2b import Inferencer

            inferencer = Inferencer(model_path=model_path, device="auto", max_new_tokens=10)
            print(f"  ✓ Inferencer carregado com sucesso")
            print(f"  Device: {inferencer.device}")
            print(f"  CUDA Available: {inferencer.hardware_info.has_cuda}")
        except Exception as e:
            print(f"  ✗ Erro ao carregar Inferencer: {e}")
            import traceback

            traceback.print_exc()
    else:
        print("  Modelo não encontrado (opcional)")

    print()
    print("=" * 70)
    print("VALIDAÇÃO COMPLETA")
    print("=" * 70)

    # Retornar status
    return len(found_dlls) == len(cuda_dll_names)


if __name__ == "__main__":
    success = validate_cuda_dlls()
    sys.exit(0 if success else 1)
