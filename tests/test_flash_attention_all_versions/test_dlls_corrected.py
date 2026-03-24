"""
Teste corrigido para Flash Attention V1-V4 com nomes de função corretos.

Funções exportadas reais:
- V1: flash_attention_v1_forward
- V2: flash_attention_v2_forward
- V3: flash_attention_v3_forward
- V4: flash_attention_v4_forward
"""

import unittest
import ctypes
import sys
import math
from pathlib import Path
from typing import Optional, List, Tuple

PROJECT_ROOT = Path(__file__).parent.parent.parent
BUILD_DIR = PROJECT_ROOT / "build"

# Configurar random seed
import random
random.seed(42)


def generate_qkv_cpu(batch_size: int, num_heads: int, seq_len: int, head_dim: int, scale: float = 0.1):
    """Gerar Q, K, V aleatórios."""
    total_size = batch_size * num_heads * seq_len * head_dim
    return (
        [random.gauss(0, scale) for _ in range(total_size)],
        [random.gauss(0, scale) for _ in range(total_size)],
        [random.gauss(0, scale) for _ in range(total_size)]
    )


def has_nan_inf(data: List[float]) -> bool:
    """Verificar NaN ou Inf."""
    for val in data:
        if val != val or val == float('inf') or val == float('-inf'):
            return True
    return False


class FlashAttentionDLLs:
    """Gerenciador de DLLs com nomes corretos."""

    def __init__(self):
        self.dll_v1: Optional[ctypes.CDLL] = None
        self.dll_v2: Optional[ctypes.CDLL] = None
        self.dll_v3: Optional[ctypes.CDLL] = None
        self.dll_v4: Optional[ctypes.CDLL] = None
        self.func_v1 = None
        self.func_v2 = None
        self.func_v3 = None
        self.func_v4 = None
        
        # Aliases para compatibilidade com testes
        self.v1_forward = None
        self.v2_forward = None
        self.v3_forward = None
        self.v4_forward = None
        
        self._load_dlls()

    def _load_dlls(self):
        """Carregar DLLs e configurar funções."""
        # V1
        v1_path = BUILD_DIR / "flash_attention_pascal.dll"
        if v1_path.exists():
            try:
                self.dll_v1 = ctypes.CDLL(str(v1_path))
                self.func_v1 = self.dll_v1.flash_attention_v1_forward
                self.v1_forward = self.func_v1  # Alias
                print(f"[INFO] V1 DLL carregada: {v1_path.name}")
            except Exception as e:
                print(f"[WARN] Falha V1: {e}")

        # V2
        v2_path = BUILD_DIR / "flash_attention_pascal_optimized.dll"
        if v2_path.exists():
            try:
                self.dll_v2 = ctypes.CDLL(str(v2_path))
                self.func_v2 = self.dll_v2.flash_attention_v2_forward
                self.v2_forward = self.func_v2  # Alias
                print(f"[INFO] V2 DLL carregada: {v2_path.name}")
            except Exception as e:
                print(f"[WARN] Falha V2: {e}")

        # V3
        v3_path = BUILD_DIR / "flash_attention_pascal_v3.dll"
        if v3_path.exists():
            try:
                self.dll_v3 = ctypes.CDLL(str(v3_path))
                self.func_v3 = self.dll_v3.flash_attention_v3_forward
                self.v3_forward = self.func_v3  # Alias
                print(f"[INFO] V3 DLL carregada: {v3_path.name}")
            except Exception as e:
                print(f"[WARN] Falha V3: {e}")

        # V4
        v4_path = BUILD_DIR / "flash_attention_pascal_optimized_v4.dll"
        if v4_path.exists():
            try:
                self.dll_v4 = ctypes.CDLL(str(v4_path))
                self.func_v4 = self.dll_v4.flash_attention_v4_forward
                self.v4_forward = self.func_v4  # Alias
                print(f"[INFO] V4 DLL carregada: {v4_path.name}")
            except Exception as e:
                print(f"[WARN] Falha V4: {e}")

    def setup_func(self, func, version: str):
        """Configurar argtypes/restype."""
        func.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,  # Q, K, V, O, L
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,  # batch, heads, seq, head_dim
            ctypes.c_bool, ctypes.c_int, ctypes.c_int,  # causal, sliding_window, sparsity
            ctypes.c_void_p  # stream
        ]
        func.restype = ctypes.c_int


class TestCorrectnessV1V2V3V4(unittest.TestCase):
    """Testes de corretude."""

    @classmethod
    def setUpClass(cls):
        cls.dlls = FlashAttentionDLLs()

    def test_v1_forward_basic(self):
        """V1: Forward pass básico."""
        if self.dlls.func_v1 is None:
            self.skipTest("V1 DLL/função não disponível")

        # Arrange
        batch_size, num_heads, seq_len, head_dim = 2, 4, 64, 32
        q, k, v = generate_qkv_cpu(batch_size, num_heads, seq_len, head_dim)
        output_size = batch_size * num_heads * seq_len * head_dim

        # Setup função
        self.dlls.setup_func(self.dlls.func_v1, 'V1')

        # Alocar arrays
        q_arr = (ctypes.c_float * len(q))(*q)
        k_arr = (ctypes.c_float * len(k))(*k)
        v_arr = (ctypes.c_float * len(v))(*v)
        o_arr = (ctypes.c_float * output_size)(*([0.0] * output_size))

        scale = 1.0 / math.sqrt(head_dim)

        # Act
        try:
            result = self.dlls.func_v1(
                ctypes.cast(q_arr, ctypes.c_void_p),
                ctypes.cast(k_arr, ctypes.c_void_p),
                ctypes.cast(v_arr, ctypes.c_void_p),
                ctypes.cast(o_arr, ctypes.c_void_p),
                None,  # L
                batch_size, num_heads, seq_len, head_dim,
                False,  # causal
                0,      # sliding_window
                0,      # sparsity
                None    # stream
            )

            # Assert
            self.assertEqual(result, 0, f"V1 falhou com código {result}")
            output_result = list(o_arr)
            self.assertFalse(has_nan_inf(output_result), "V1 output contém NaN/Inf")
            print(f"[OK] V1 forward básico passou")

        except Exception as e:
            self.fail(f"V1 forward exceção: {e}")

    def test_v2_forward_basic(self):
        """V2: Forward pass básico."""
        if self.dlls.func_v2 is None:
            self.skipTest("V2 DLL/função não disponível")

        batch_size, num_heads, seq_len, head_dim = 2, 4, 64, 32
        q, k, v = generate_qkv_cpu(batch_size, num_heads, seq_len, head_dim)
        output_size = batch_size * num_heads * seq_len * head_dim

        self.dlls.setup_func(self.dlls.func_v2, 'V2')

        q_arr = (ctypes.c_float * len(q))(*q)
        k_arr = (ctypes.c_float * len(k))(*k)
        v_arr = (ctypes.c_float * len(v))(*v)
        o_arr = (ctypes.c_float * output_size)(*([0.0] * output_size))

        scale = 1.0 / math.sqrt(head_dim)

        try:
            result = self.dlls.func_v2(
                ctypes.cast(q_arr, ctypes.c_void_p),
                ctypes.cast(k_arr, ctypes.c_void_p),
                ctypes.cast(v_arr, ctypes.c_void_p),
                ctypes.cast(o_arr, ctypes.c_void_p),
                None,  # L
                batch_size, num_heads, seq_len, head_dim,
                False,  # causal
                0,      # sliding_window
                0,      # sparsity
                None    # stream
            )

            self.assertEqual(result, 0, f"V2 falhou com código {result}")
            output_result = list(o_arr)
            self.assertFalse(has_nan_inf(output_result), "V2 output contém NaN/Inf")
            print(f"[OK] V2 forward básico passou")

        except Exception as e:
            self.fail(f"V2 forward exceção: {e}")

    def test_v3_forward_basic(self):
        """V3: Forward pass básico."""
        if self.dlls.func_v3 is None:
            self.skipTest("V3 DLL/função não disponível")

        batch_size, num_heads, seq_len, head_dim = 2, 4, 64, 32
        q, k, v = generate_qkv_cpu(batch_size, num_heads, seq_len, head_dim)
        output_size = batch_size * num_heads * seq_len * head_dim

        self.dlls.setup_func(self.dlls.func_v3, 'V3')

        q_arr = (ctypes.c_float * len(q))(*q)
        k_arr = (ctypes.c_float * len(k))(*k)
        v_arr = (ctypes.c_float * len(v))(*v)
        o_arr = (ctypes.c_float * output_size)(*([0.0] * output_size))

        scale = 1.0 / math.sqrt(head_dim)

        try:
            result = self.dlls.func_v3(
                ctypes.cast(q_arr, ctypes.c_void_p),
                ctypes.cast(k_arr, ctypes.c_void_p),
                ctypes.cast(v_arr, ctypes.c_void_p),
                ctypes.cast(o_arr, ctypes.c_void_p),
                None,  # L
                batch_size, num_heads, seq_len, head_dim,
                False,  # causal
                0,      # sliding_window
                0,      # sparsity
                None    # stream
            )

            self.assertEqual(result, 0, f"V3 falhou com código {result}")
            output_result = list(o_arr)
            self.assertFalse(has_nan_inf(output_result), "V3 output contém NaN/Inf")
            print(f"[OK] V3 forward básico passou")

        except Exception as e:
            self.fail(f"V3 forward exceção: {e}")

    def test_v4_forward_basic(self):
        """V4: Forward pass básico."""
        if self.dlls.func_v4 is None:
            self.skipTest("V4 DLL/função não disponível")

        batch_size, num_heads, seq_len, head_dim = 2, 4, 64, 32
        q, k, v = generate_qkv_cpu(batch_size, num_heads, seq_len, head_dim)
        output_size = batch_size * num_heads * seq_len * head_dim

        self.dlls.setup_func(self.dlls.func_v4, 'V4')

        q_arr = (ctypes.c_float * len(q))(*q)
        k_arr = (ctypes.c_float * len(k))(*k)
        v_arr = (ctypes.c_float * len(v))(*v)
        o_arr = (ctypes.c_float * output_size)(*([0.0] * output_size))

        scale = 1.0 / math.sqrt(head_dim)

        try:
            result = self.dlls.func_v4(
                ctypes.cast(q_arr, ctypes.c_void_p),
                ctypes.cast(k_arr, ctypes.c_void_p),
                ctypes.cast(v_arr, ctypes.c_void_p),
                ctypes.cast(o_arr, ctypes.c_void_p),
                None,  # L
                batch_size, num_heads, seq_len, head_dim,
                False,  # causal
                0,      # sliding_window
                0,      # sparsity
                None    # stream
            )

            self.assertEqual(result, 0, f"V4 falhou com código {result}")
            output_result = list(o_arr)
            self.assertFalse(has_nan_inf(output_result), "V4 output contém NaN/Inf")
            print(f"[OK] V4 forward básico passou")

        except Exception as e:
            self.fail(f"V4 forward exceção: {e}")


if __name__ == '__main__':
    print("=" * 70)
    print("FLASH ATTENTION V1/V2/V3/V4 - TESTES CORRIGIDOS")
    print("=" * 70)
    unittest.main(verbosity=2)
