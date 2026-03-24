#!/usr/bin/env python3
"""
Teste simples para tensor_embed - verifica type mismatch.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

def test_tensor_embed_types():
    """Testar se tipos CTensor estão alinhados."""
    print("\n" + "="*60)
    print("TEST: tensor_embed type compatibility")
    print("="*60)

    try:
        from inference_pio.core.engine.backend import Tensor, CTensor as BackendCTensor
        from inference_pio.plugins.common.cpp_tensor_ops_wrapper import (
            tensor_embed,
            CTensorPtr,
            _CTensor as WrapperCTensor
        )
        import ctypes

        print(f"[OK] Imports successful")
        print(f"  Backend CTensor: {BackendCTensor}")
        print(f"  Wrapper CTensorPtr: {CTensorPtr}")
        print(f"  Wrapper _CTensor: {WrapperCTensor}")

        # Verificar se as definições são compatíveis
        print("\n[INFO] Comparing CTensor field definitions:")
        print(f"  Backend CTensor._fields_: {BackendCTensor._fields_}")
        print(f"  Wrapper _CTensor._fields_: {WrapperCTensor._fields_}")

        # Criar tensores de teste pequenos
        print("\n[INFO] Creating test tensors...")
        weight = Tensor([100, 32], device='cpu')  # vocab=100, hidden=32
        weight.fill(0.1)
        
        indices = Tensor([5], device='cpu')  # 5 indices
        indices.load([0, 1, 2, 3, 4])
        
        output = Tensor([5, 32], device='cpu')  # output: 5 x hidden
        
        print(f"[OK] Tensors created:")
        print(f"  weight: {weight.shape}")
        print(f"  indices: {indices.shape}")
        print(f"  output: {output.shape}")

        # Verificar handles
        print(f"\n[INFO] Tensor handles:")
        print(f"  weight._c_tensor: {weight._c_tensor}")
        print(f"  indices._c_tensor: {indices._c_tensor}")
        print(f"  output._c_tensor: {output._c_tensor}")

        # Fazer cast para CTensorPtr
        print("\n[INFO] Casting to CTensorPtr...")
        weight_ct = ctypes.cast(weight._c_tensor, CTensorPtr)
        indices_ct = ctypes.cast(indices._c_tensor, CTensorPtr)
        output_ct = ctypes.cast(output._c_tensor, CTensorPtr)
        
        print(f"[OK] Cast successful:")
        print(f"  weight_ct: {weight_ct}")
        print(f"  indices_ct: {indices_ct}")
        print(f"  output_ct: {output_ct}")

        # Chamar tensor_embed
        print("\n[INFO] Calling tensor_embed...")
        result = tensor_embed(weight_ct, indices_ct, output_ct)
        
        print(f"[OK] tensor_embed returned: {result}")
        
        if result == 0:
            print("\n[SUCCESS] tensor_embed completed without type mismatch!")
            
            # Verificar output
            output_data = output.to_list()
            print(f"[INFO] Output data (first 10): {output_data[:10]}")
            return True
        else:
            print(f"\n[WARNING] tensor_embed returned error code: {result}")
            return False

    except TypeError as e:
        print(f"\n[FAIL] TypeError: {e}")
        import traceback
        traceback.print_exc()
        return False
    except Exception as e:
        print(f"\n[FAIL] Exception: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_embed_method():
    """Testar o método embed() do Tensor."""
    print("\n" + "="*60)
    print("TEST: Tensor.embed() method")
    print("="*60)

    try:
        from inference_pio.core.engine.backend import Tensor

        # Criar embedding weight
        print("\n[INFO] Creating embedding weight [100, 32]...")
        embed_weight = Tensor([100, 32], device='cpu')
        embed_weight.fill(0.1)

        # Criar indices
        print("[INFO] Creating indices [5]...")
        indices = Tensor([5], device='cpu')
        indices.load([0, 10, 20, 30, 40])

        # Chamar embed
        print("[INFO] Calling embed_weight.embed(indices)...")
        output = embed_weight.embed(indices)

        print(f"[OK] embed() returned: {output.shape}")
        output_data = output.to_list()
        print(f"[INFO] Output data (first 10): {output_data[:10]}")
        
        return True

    except TypeError as e:
        print(f"\n[FAIL] TypeError: {e}")
        import traceback
        traceback.print_exc()
        return False
    except Exception as e:
        print(f"\n[FAIL] Exception: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    print("\n" + "="*60)
    print("TENSOR EMBED TYPE MISMATCH TEST")
    print("="*60)

    result1 = test_tensor_embed_types()
    result2 = test_embed_method()

    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"  test_tensor_embed_types: {'PASS' if result1 else 'FAIL'}")
    print(f"  test_embed_method: {'PASS' if result2 else 'FAIL'}")
    
    if result1 and result2:
        print("\n[SUCCESS] All tests passed!")
        sys.exit(0)
    else:
        print("\n[FAILURE] Some tests failed!")
        sys.exit(1)
