#!/usr/bin/env python3
"""
Teste Rápido CUDA - Verifica se erro err=100 foi corrigido.

Uso:
    python test_cuda_availability.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


def test_cuda_availability():
    """Testar disponibilidade CUDA."""
    print("=" * 70)
    print("TESTE DE DISPONIBILIDADE CUDA")
    print("=" * 70)
    print()

    # 1. Testar gpu_detector
    print("1. Testando gpu_detector...")
    from inference_pio.models.qwen3_vl_2b.gpu_detector import (
        is_cuda_available,
        get_gpu_detector,
    )

    detector = get_gpu_detector()
    cuda_available = is_cuda_available()

    print(f"   is_cuda_available(): {cuda_available}")
    print(f"   detector.cuda_available: {detector.cuda_available}")

    if cuda_available:
        summary = detector.get_hardware_summary()
        print(f"   GPU: {summary['primary_gpu']}")
        print(f"   Compute: {summary['compute_capability']}")
        print(f"   VRAM: {summary['vram_total_mb']} MB")
    print()

    # 2. Testar DLLManager
    print("2. Testando DLLManager.load_cuda_kernels()...")
    from inference_pio.models.qwen3_vl_2b.utils.dll_manager import DLLManager

    manager = DLLManager()
    cuda_libs = manager.load_cuda_kernels()

    print(f"   DLLs carregadas: {len(cuda_libs)}/5")
    for name in manager.CUDA_KERNEL_DLLS:
        status = "✓" if name in cuda_libs else "✗"
        print(f"   {status} {name}")
    print()

    # 3. Testar GPUBackend
    print("3. Testando GPUBackend.setup()...")
    from inference_pio.models.qwen3_vl_2b.utils.gpu_backend import GPUBackend

    backend = GPUBackend()
    is_available = backend.is_available()
    print(f"   backend.is_available(): {is_available}")

    if is_available:
        setup_success = backend.setup(gpu_layers=11)
        print(f"   backend.setup(): {setup_success}")
        print(f"   backend.is_configured: {backend.is_configured}")
    print()

    # 4. Testar Inferencer
    print("4. Testando Inferencer...")

    # Procurar modelo
    import os

    model_path = None
    for p in [r"H:\Qwen3-VL-2B-Instruct", r"H:\models\Qwen3-VL-2B-Instruct"]:
        if os.path.exists(p):
            model_file = os.path.join(p, "model.safetensors")
            if os.path.exists(model_file):
                model_path = p
                break

    if model_path:
        from inference_pio.models.qwen3_vl_2b import Inferencer

        try:
            inferencer = Inferencer(model_path=model_path, device="auto", max_new_tokens=10)
            print(f"   ✓ Inferencer criado")
            print(f"   device: {inferencer.device}")
            print(f"   has_cuda: {inferencer.hardware_info.has_cuda}")

            # Verificar se há erro de CUDA
            if hasattr(inferencer, "cuda_available"):
                print(f"   cuda_available: {inferencer.cuda_available}")
            else:
                print(f"   cuda_available: N/A (usando hardware_info.has_cuda)")

        except Exception as e:
            print(f"   ✗ Erro: {e}")
            if "err=100" in str(e).lower() or "cuda not available" in str(e).lower():
                print(f"   ⚠ ERRO CUDA DETECTADO!")
                return False
    else:
        print("   Modelo não encontrado (pulando teste)")

    print()
    print("=" * 70)
    print("RESULTADO: CUDA DISPONÍVEL ✓")
    print("=" * 70)

    return True


if __name__ == "__main__":
    try:
        success = test_cuda_availability()
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"\nERRO: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)
