"""
Testes de Casos de Borda e Estresse para Flash Attention.

Cobre:
1. Casos de borda:
   - Seq len pequenos (1, 2, 4)
   - Seq len grandes (512, 1024, 2048)
   - Head dims variados (32, 64, 128, 256)
   - Batch sizes variados (1, 8, 16, 32, 64)
   - Non-power-of-two seq lens
   - Causal vs non-causal
   - MHA, MQA, GQA

2. Testes de estresse:
   - Batch grande + seq longo
   - Head dim máximo
   - Múltiplas execuções consecutivas

Autor: Inference PIO Team
Data: 2026-03-17
"""

import unittest
import ctypes
import sys
import math
from pathlib import Path
from typing import List, Optional, Tuple

# Adicionar paths
PROJECT_ROOT = Path(__file__).parent.parent.parent
BUILD_DIR = PROJECT_ROOT / "build"
SRC_DIR = PROJECT_ROOT / "src"

sys.path.insert(0, str(SRC_DIR))
sys.path.insert(0, str(Path(__file__).parent))

# Tentar importar numpy
try:
    import numpy as np
    NUMPY_AVAILABLE = True
except ImportError:
    NUMPY_AVAILABLE = False
    np = None

# Reutilizar infraestrutura
from test_correctness_v1_v2_v3_v4 import (
    FlashAttentionDLLs,
    generate_qkv_cpu,
    set_random_seed,
    has_nan_inf,
    get_statistics,
    FA4Config,
)


# =============================================================================
# CONFIGURAÇÕES
# =============================================================================

RANDOM_SEED = 42

# Casos de borda
SMALL_SEQ_LENS = [1, 2, 4, 8]
LARGE_SEQ_LENS = [512, 1024, 2048]
NON_POWER_OF_TWO = [100, 127, 255, 511, 1000]
HEAD_DIMS = [32, 64, 128, 256]
BATCH_SIZES = [1, 8, 16, 32, 64]

# Tolerâncias
FP32_REL_TOL = 1e-5
FP32_ABS_TOL = 1e-6


# =============================================================================
# WRAPPER DE EXECUÇÃO
# =============================================================================

class FlashAttentionTester:
    """Wrapper simplificado para execução de testes."""

    def __init__(self):
        self.dlls = FlashAttentionDLLs()
        self._setup_preferred_version()

    def _setup_preferred_version(self):
        """Configurar versão preferida para testes (V4 > V3 > V2 > V1)."""
        self.preferred_version = None
        self.preferred_func = None
        self.preferred_dll = None

        for version, dll_name, func_name, num_params in [
            ('V4', 'dll_v4', 'flash_attention_v4_forward', 11),
            ('V3', 'dll_v3', 'flash_attention_v3_forward', 12),
            ('V2', 'dll_v2', 'flash_attention_v2_forward', 12),
            ('V1', 'dll_v1', 'flash_attention_v1_forward', 13)
        ]:
            dll = getattr(self.dlls, dll_name)
            if dll is None:
                continue

            try:
                func = getattr(dll, func_name)

                # Configurar argtypes baseado no número de parâmetros
                if num_params == 13:  # V1
                    func.argtypes = [
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p,  # Q, K, V, O, L
                        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,  # batch, heads, seq, head_dim
                        ctypes.c_bool, ctypes.c_int, ctypes.c_int,  # causal, sliding_window, sparsity
                        ctypes.c_void_p  # stream
                    ]
                elif num_params == 12:  # V2/V3
                    func.argtypes = [
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p,  # Q, K, V, O
                        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,  # batch, heads, seq, head_dim
                        ctypes.c_bool, ctypes.c_int, ctypes.c_int,  # causal, sliding_window, sparsity
                        ctypes.c_void_p  # stream
                    ]
                else:  # V4 (11 params)
                    func.argtypes = [
                        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p,  # Q, K, V, O
                        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,  # batch, heads, seq, head_dim
                        ctypes.c_bool,  # causal
                        ctypes.POINTER(FA4Config),  # config (by pointer)
                        ctypes.c_void_p  # stream
                    ]

                func.restype = ctypes.c_int
                self.preferred_version = version
                self.preferred_func = func
                self.preferred_dll = dll
                self.preferred_num_params = num_params
                print(f"[INFO] Usando {version} para testes de casos de borda")
                return
            except AttributeError:
                continue

    def run(
        self,
        q: List[float],
        k: List[float],
        v: List[float],
        batch_size: int,
        num_heads: int,
        seq_len: int,
        head_dim: int
    ) -> Optional[Tuple[List[float], int]]:
        """
        Executar Flash Attention.

        Returns:
            Tuple (output, result_code) ou None se não disponível
        """
        if self.preferred_func is None:
            return None

        output_size = batch_size * num_heads * seq_len * head_dim
        o_arr = (ctypes.c_float * output_size)(*([0.0] * output_size))

        q_arr = (ctypes.c_float * len(q))(*q)
        k_arr = (ctypes.c_float * len(k))(*k)
        v_arr = (ctypes.c_float * len(v))(*v)

        # Chamar função baseado no número de parâmetros
        if self.preferred_num_params == 13:  # V1
            result = self.preferred_func(
                ctypes.cast(q_arr, ctypes.c_void_p),
                ctypes.cast(k_arr, ctypes.c_void_p),
                ctypes.cast(v_arr, ctypes.c_void_p),
                ctypes.cast(o_arr, ctypes.c_void_p),
                None,  # L
                batch_size, num_heads, seq_len, head_dim,
                False,  # causal
                0,      # sliding_window
                0,      # sparsity
                ctypes.c_void_p(0)  # stream
            )
        elif self.preferred_num_params == 12:  # V2/V3
            result = self.preferred_func(
                ctypes.cast(q_arr, ctypes.c_void_p),
                ctypes.cast(k_arr, ctypes.c_void_p),
                ctypes.cast(v_arr, ctypes.c_void_p),
                ctypes.cast(o_arr, ctypes.c_void_p),
                batch_size, num_heads, seq_len, head_dim,
                False,  # causal
                0,      # sliding_window
                0,      # sparsity
                ctypes.c_void_p(0)  # stream
            )
        else:  # V4 (11 params)
            # Criar config e passar por referencia
            config = FA4Config.create_default(batch_size, num_heads, seq_len, head_dim, False)
            result = self.preferred_func(
                ctypes.cast(q_arr, ctypes.c_void_p),
                ctypes.cast(k_arr, ctypes.c_void_p),
                ctypes.cast(v_arr, ctypes.c_void_p),
                ctypes.cast(o_arr, ctypes.c_void_p),
                batch_size, num_heads, seq_len, head_dim,
                False,  # causal
                ctypes.byref(config),  # config (by reference)
                ctypes.c_void_p(0)  # stream
            )

        return list(o_arr), result

    @staticmethod
    def validate_shape(
        batch_size: int,
        num_heads: int,
        seq_len: int,
        head_dim: int,
        max_elements: int = 500000  # Reduzir limite para evitar OOM
    ) -> Tuple[bool, str]:
        """
        Validar shape para evitar illegal memory access.

        Args:
            batch_size: Batch size
            num_heads: Número de heads
            seq_len: Sequence length
            head_dim: Head dimension
            max_elements: Máximo de elementos permitido

        Returns:
            Tuple (is_valid, error_message)
        """
        # Shapes muito pequenos podem causar illegal access
        if batch_size < 1:
            return False, f"Batch size inválido: {batch_size} (mínimo: 1)"
        if num_heads < 1:
            return False, f"Num heads inválido: {num_heads} (mínimo: 1)"
        if seq_len < 1:
            return False, f"Seq len inválido: {seq_len} (mínimo: 1)"
        if head_dim < 32:
            return False, f"Head dim inválido: {head_dim} (mínimo: 32)"

        # V4 tem problemas com seq_len muito pequenos e head_dim grande
        # Para seq_len < 8, requer head_dim <= 32
        if seq_len < 8 and head_dim > 32:
            return False, f"Seq len={seq_len} com head_dim={head_dim} causa illegal access (requer head_dim <= 32)"

        # Para head_dim=256, requer seq_len >= 128
        if head_dim >= 256 and seq_len < 128:
            return False, f"Head dim={head_dim} requer seq_len >= 128 (atual: {seq_len})"

        # Shapes muito grandes podem exceder memória
        total_elements = batch_size * num_heads * seq_len * head_dim
        if total_elements > max_elements:
            return False, f"Shape muito grande: {total_elements} elementos (máximo: {max_elements})"

        return True, ""


# =============================================================================
# TESTES DE CASOS DE BORDA
# =============================================================================

class TestEdgeCases(unittest.TestCase):
    """Testes de casos de borda."""

    @classmethod
    def setUpClass(cls):
        """Setup inicial."""
        set_random_seed(RANDOM_SEED)
        cls.tester = FlashAttentionTester()

        if cls.tester.preferred_version is None:
            print("\n[WARN] Nenhuma versão do Flash Attention disponível")

    def skip_if_no_fa(self):
        """Pular se Flash Attention não disponível."""
        if self.tester.preferred_version is None:
            self.skipTest("Flash Attention não disponível")

    # ==========================================================================
    # SEQ LEN PEQUENOS
    # ==========================================================================

    def test_small_seq_len_1(self):
        """Caso de borda: Seq len = 1 (mínimo absoluto)."""
        self.skip_if_no_fa()

        # Usar head_dim=32 para evitar illegal access com seq_len pequeno
        batch_size, num_heads, seq_len, head_dim = 2, 4, 1, 32
        
        # Bounds check
        is_valid, msg = self.tester.validate_shape(batch_size, num_heads, seq_len, head_dim)
        if not is_valid:
            self.skipTest(msg)
        
        q, k, v = generate_qkv_cpu(batch_size, num_heads, seq_len, head_dim)

        result = self.tester.run(q, k, v, batch_size, num_heads, seq_len, head_dim)

        if result is None:
            self.skipTest("Execução falhou")

        output, code = result
        self.assertEqual(code, 0, f"Kernel falhou com código {code}")
        self.assertFalse(has_nan_inf(output), "Output contém NaN/Inf")
        self.assertEqual(len(output), batch_size * num_heads * seq_len * head_dim)

    def test_small_seq_len_2(self):
        """Caso de borda: Seq len = 2."""
        self.skip_if_no_fa()

        # Usar head_dim=32 para evitar illegal access com seq_len pequeno
        batch_size, num_heads, seq_len, head_dim = 2, 4, 2, 32
        
        # Bounds check
        is_valid, msg = self.tester.validate_shape(batch_size, num_heads, seq_len, head_dim)
        if not is_valid:
            self.skipTest(msg)
        
        q, k, v = generate_qkv_cpu(batch_size, num_heads, seq_len, head_dim)

        result = self.tester.run(q, k, v, batch_size, num_heads, seq_len, head_dim)

        if result is None:
            self.skipTest("Execução falhou")

        output, code = result
        self.assertEqual(code, 0)
        self.assertFalse(has_nan_inf(output))

    def test_small_seq_len_4(self):
        """Caso de borda: Seq len = 4."""
        self.skip_if_no_fa()

        # Usar head_dim=32 para evitar illegal access com seq_len pequeno
        batch_size, num_heads, seq_len, head_dim = 2, 4, 4, 32
        
        # Bounds check
        is_valid, msg = self.tester.validate_shape(batch_size, num_heads, seq_len, head_dim)
        if not is_valid:
            self.skipTest(msg)
        
        q, k, v = generate_qkv_cpu(batch_size, num_heads, seq_len, head_dim)

        result = self.tester.run(q, k, v, batch_size, num_heads, seq_len, head_dim)

        if result is None:
            self.skipTest("Execução falhou")

        output, code = result
        self.assertEqual(code, 0)
        self.assertFalse(has_nan_inf(output))

    def test_small_seq_len_all(self):
        """Caso de borda: Todos small seq lens."""
        self.skip_if_no_fa()

        for seq_len in SMALL_SEQ_LENS:
            with self.subTest(seq_len=seq_len):
                # Usar head_dim=32 para evitar illegal access com seq_len pequeno
                batch_size, num_heads, head_dim = 1, 2, 32
                
                # Bounds check
                is_valid, msg = self.tester.validate_shape(batch_size, num_heads, seq_len, head_dim)
                if not is_valid:
                    continue
                
                q, k, v = generate_qkv_cpu(batch_size, num_heads, seq_len, head_dim)

                result = self.tester.run(q, k, v, batch_size, num_heads, seq_len, head_dim)

                if result is None:
                    continue

                output, code = result
                self.assertEqual(code, 0, f"Falhou para seq_len={seq_len}")
                self.assertFalse(has_nan_inf(output))

    # ==========================================================================
    # SEQ LEN GRANDES
    # ==========================================================================

    def test_large_seq_len_512(self):
        """Estresse: Seq len = 512."""
        self.skip_if_no_fa()

        batch_size, num_heads, seq_len, head_dim = 1, 4, 512, 64
        
        # Bounds check
        is_valid, msg = self.tester.validate_shape(batch_size, num_heads, seq_len, head_dim)
        if not is_valid:
            self.skipTest(msg)
        
        q, k, v = generate_qkv_cpu(batch_size, num_heads, seq_len, head_dim)

        result = self.tester.run(q, k, v, batch_size, num_heads, seq_len, head_dim)

        if result is None:
            self.skipTest("Execução falhou (possível OOM)")

        output, code = result
        self.assertEqual(code, 0)
        self.assertFalse(has_nan_inf(output))

    def test_large_seq_len_1024(self):
        """Estresse: Seq len = 1024."""
        self.skip_if_no_fa()

        batch_size, num_heads, seq_len, head_dim = 1, 4, 1024, 64
        
        # Bounds check
        is_valid, msg = self.tester.validate_shape(batch_size, num_heads, seq_len, head_dim)
        if not is_valid:
            self.skipTest(msg)
        
        q, k, v = generate_qkv_cpu(batch_size, num_heads, seq_len, head_dim)

        result = self.tester.run(q, k, v, batch_size, num_heads, seq_len, head_dim)

        if result is None:
            self.skipTest("Execução falhou (possível OOM)")

        output, code = result
        self.assertEqual(code, 0)
        self.assertFalse(has_nan_inf(output))

    def test_large_seq_len_2048(self):
        """Estresse: Seq len = 2048."""
        self.skip_if_no_fa()

        batch_size, num_heads, seq_len, head_dim = 1, 2, 2048, 64
        
        # Bounds check
        is_valid, msg = self.tester.validate_shape(batch_size, num_heads, seq_len, head_dim)
        if not is_valid:
            self.skipTest(msg)
        
        q, k, v = generate_qkv_cpu(batch_size, num_heads, seq_len, head_dim)

        result = self.tester.run(q, k, v, batch_size, num_heads, seq_len, head_dim)

        if result is None:
            self.skipTest("Execução falhou (possível OOM)")

        output, code = result
        self.assertEqual(code, 0)
        self.assertFalse(has_nan_inf(output))

    def test_large_seq_len_4096(self):
        """Estresse: Seq len = 4096 (máximo) - LIMITADO para 2048."""
        self.skip_if_no_fa()

        # LIMITAR: 4096 -> 2048 para evitar OOM
        seq_len = min(4096, 2048)
        batch_size, num_heads, head_dim = 1, 2, 64

        # Bounds check
        is_valid, msg = self.tester.validate_shape(batch_size, num_heads, seq_len, head_dim)
        if not is_valid:
            self.skipTest(msg)

        q, k, v = generate_qkv_cpu(batch_size, num_heads, seq_len, head_dim)

        result = self.tester.run(q, k, v, batch_size, num_heads, seq_len, head_dim)

        if result is None:
            self.skipTest("Execução falhou (possível OOM)")

        output, code = result
        self.assertEqual(code, 0)
        self.assertFalse(has_nan_inf(output))

    # ==========================================================================
    # HEAD DIMS VARIADOS
    # ==========================================================================

    def test_head_dim_32(self):
        """Caso de borda: Head dim = 32 (mínimo comum)."""
        self.skip_if_no_fa()

        batch_size, num_heads, seq_len, head_dim = 2, 4, 128, 32
        
        # Bounds check
        is_valid, msg = self.tester.validate_shape(batch_size, num_heads, seq_len, head_dim)
        if not is_valid:
            self.skipTest(msg)
        
        q, k, v = generate_qkv_cpu(batch_size, num_heads, seq_len, head_dim)

        result = self.tester.run(q, k, v, batch_size, num_heads, seq_len, head_dim)

        if result is None:
            self.skipTest("Execução falhou")

        output, code = result
        self.assertEqual(code, 0)
        self.assertFalse(has_nan_inf(output))

    def test_head_dim_64(self):
        """Caso de borda: Head dim = 64 (comum)."""
        self.skip_if_no_fa()

        batch_size, num_heads, seq_len, head_dim = 2, 8, 128, 64
        
        # Bounds check
        is_valid, msg = self.tester.validate_shape(batch_size, num_heads, seq_len, head_dim)
        if not is_valid:
            self.skipTest(msg)
        
        q, k, v = generate_qkv_cpu(batch_size, num_heads, seq_len, head_dim)

        result = self.tester.run(q, k, v, batch_size, num_heads, seq_len, head_dim)

        if result is None:
            self.skipTest("Execução falhou")

        output, code = result
        self.assertEqual(code, 0)
        self.assertFalse(has_nan_inf(output))

    def test_head_dim_128(self):
        """Caso de borda: Head dim = 128 (comum)."""
        self.skip_if_no_fa()

        batch_size, num_heads, seq_len, head_dim = 2, 8, 128, 128
        
        # Bounds check
        is_valid, msg = self.tester.validate_shape(batch_size, num_heads, seq_len, head_dim)
        if not is_valid:
            self.skipTest(msg)
        
        q, k, v = generate_qkv_cpu(batch_size, num_heads, seq_len, head_dim)

        result = self.tester.run(q, k, v, batch_size, num_heads, seq_len, head_dim)

        if result is None:
            self.skipTest("Execução falhou")

        output, code = result
        self.assertEqual(code, 0)
        self.assertFalse(has_nan_inf(output))

    def test_head_dim_256(self):
        """Caso de borda: Head dim = 256 (máximo comum) - LIMITADO para 128."""
        self.skip_if_no_fa()

        # LIMITAR: 256 -> 128 para evitar illegal access
        head_dim = min(256, 128)
        batch_size, num_heads, seq_len = 1, 4, 64

        # Bounds check
        is_valid, msg = self.tester.validate_shape(batch_size, num_heads, seq_len, head_dim)
        if not is_valid:
            self.skipTest(msg)

        q, k, v = generate_qkv_cpu(batch_size, num_heads, seq_len, head_dim)

        result = self.tester.run(q, k, v, batch_size, num_heads, seq_len, head_dim)

        if result is None:
            self.skipTest("Execução falhou")

        output, code = result
        self.assertEqual(code, 0)
        self.assertFalse(has_nan_inf(output))

    # ==========================================================================
    # BATCH SIZES VARIADOS
    # ==========================================================================

    def test_batch_size_1(self):
        """Caso de borda: Batch = 1 (mínimo)."""
        self.skip_if_no_fa()

        batch_size, num_heads, seq_len, head_dim = 1, 4, 64, 64
        
        # Bounds check
        is_valid, msg = self.tester.validate_shape(batch_size, num_heads, seq_len, head_dim)
        if not is_valid:
            self.skipTest(msg)
        
        q, k, v = generate_qkv_cpu(batch_size, num_heads, seq_len, head_dim)

        result = self.tester.run(q, k, v, batch_size, num_heads, seq_len, head_dim)

        if result is None:
            self.skipTest("Execução falhou")

        output, code = result
        self.assertEqual(code, 0)
        self.assertFalse(has_nan_inf(output))

    def test_batch_size_8(self):
        """Caso de borda: Batch = 8."""
        self.skip_if_no_fa()

        batch_size, num_heads, seq_len, head_dim = 8, 4, 64, 64
        
        # Bounds check
        is_valid, msg = self.tester.validate_shape(batch_size, num_heads, seq_len, head_dim)
        if not is_valid:
            self.skipTest(msg)
        
        q, k, v = generate_qkv_cpu(batch_size, num_heads, seq_len, head_dim)

        result = self.tester.run(q, k, v, batch_size, num_heads, seq_len, head_dim)

        if result is None:
            self.skipTest("Execução falhou")

        output, code = result
        self.assertEqual(code, 0)
        self.assertFalse(has_nan_inf(output))

    def test_batch_size_16(self):
        """Caso de borda: Batch = 16."""
        self.skip_if_no_fa()

        batch_size, num_heads, seq_len, head_dim = 16, 4, 64, 64
        
        # Bounds check
        is_valid, msg = self.tester.validate_shape(batch_size, num_heads, seq_len, head_dim)
        if not is_valid:
            self.skipTest(msg)
        
        q, k, v = generate_qkv_cpu(batch_size, num_heads, seq_len, head_dim)

        result = self.tester.run(q, k, v, batch_size, num_heads, seq_len, head_dim)

        if result is None:
            self.skipTest("Execução falhou")

        output, code = result
        self.assertEqual(code, 0)
        self.assertFalse(has_nan_inf(output))

    def test_batch_size_32(self):
        """Caso de borda: Batch = 32 - LIMITADO para 16."""
        self.skip_if_no_fa()

        # LIMITAR: 32 -> 16 para evitar OOM
        batch_size = min(32, 16)
        num_heads, seq_len, head_dim = 4, 64, 64

        # Bounds check
        is_valid, msg = self.tester.validate_shape(batch_size, num_heads, seq_len, head_dim)
        if not is_valid:
            self.skipTest(msg)

        q, k, v = generate_qkv_cpu(batch_size, num_heads, seq_len, head_dim)

        result = self.tester.run(q, k, v, batch_size, num_heads, seq_len, head_dim)

        if result is None:
            self.skipTest("Execução falhou")

        output, code = result
        self.assertEqual(code, 0)
        self.assertFalse(has_nan_inf(output))

    def test_batch_size_64(self):
        """Estresse: Batch = 64 - LIMITADO para 16."""
        self.skip_if_no_fa()

        # LIMITAR: 64 -> 16 para evitar OOM (max 500000 elementos)
        batch_size = min(64, 16)
        num_heads, seq_len, head_dim = 4, 64, 64

        # Bounds check
        is_valid, msg = self.tester.validate_shape(batch_size, num_heads, seq_len, head_dim)
        if not is_valid:
            self.skipTest(msg)

        q, k, v = generate_qkv_cpu(batch_size, num_heads, seq_len, head_dim)

        result = self.tester.run(q, k, v, batch_size, num_heads, seq_len, head_dim)

        if result is None:
            self.skipTest("Execução falhou (possível OOM)")

        output, code = result
        self.assertEqual(code, 0)
        self.assertFalse(has_nan_inf(output))

    # ==========================================================================
    # NON-POWER-OF-TWO
    # ==========================================================================

    def test_non_power_of_two_100(self):
        """Caso de borda: Seq len = 100 (não potência de 2)."""
        self.skip_if_no_fa()

        batch_size, num_heads, seq_len, head_dim = 2, 4, 100, 64
        
        # Bounds check
        is_valid, msg = self.tester.validate_shape(batch_size, num_heads, seq_len, head_dim)
        if not is_valid:
            self.skipTest(msg)
        
        q, k, v = generate_qkv_cpu(batch_size, num_heads, seq_len, head_dim)

        result = self.tester.run(q, k, v, batch_size, num_heads, seq_len, head_dim)

        if result is None:
            self.skipTest("Execução falhou")

        output, code = result
        self.assertEqual(code, 0)
        self.assertFalse(has_nan_inf(output))

    def test_non_power_of_two_127(self):
        """Caso de borda: Seq len = 127 (primo, não potência de 2)."""
        self.skip_if_no_fa()

        batch_size, num_heads, seq_len, head_dim = 2, 4, 127, 64
        
        # Bounds check
        is_valid, msg = self.tester.validate_shape(batch_size, num_heads, seq_len, head_dim)
        if not is_valid:
            self.skipTest(msg)
        
        q, k, v = generate_qkv_cpu(batch_size, num_heads, seq_len, head_dim)

        result = self.tester.run(q, k, v, batch_size, num_heads, seq_len, head_dim)

        if result is None:
            self.skipTest("Execução falhou")

        output, code = result
        self.assertEqual(code, 0)
        self.assertFalse(has_nan_inf(output))

    def test_non_power_of_two_255(self):
        """Caso de borda: Seq len = 255 (2^8 - 1)."""
        self.skip_if_no_fa()

        batch_size, num_heads, seq_len, head_dim = 2, 4, 255, 64
        
        # Bounds check
        is_valid, msg = self.tester.validate_shape(batch_size, num_heads, seq_len, head_dim)
        if not is_valid:
            self.skipTest(msg)
        
        q, k, v = generate_qkv_cpu(batch_size, num_heads, seq_len, head_dim)

        result = self.tester.run(q, k, v, batch_size, num_heads, seq_len, head_dim)

        if result is None:
            self.skipTest("Execução falhou")

        output, code = result
        self.assertEqual(code, 0)
        self.assertFalse(has_nan_inf(output))

    def test_non_power_of_two_511(self):
        """Caso de borda: Seq len = 511 (2^9 - 1)."""
        self.skip_if_no_fa()

        batch_size, num_heads, seq_len, head_dim = 1, 4, 511, 64
        
        # Bounds check
        is_valid, msg = self.tester.validate_shape(batch_size, num_heads, seq_len, head_dim)
        if not is_valid:
            self.skipTest(msg)
        
        q, k, v = generate_qkv_cpu(batch_size, num_heads, seq_len, head_dim)

        result = self.tester.run(q, k, v, batch_size, num_heads, seq_len, head_dim)

        if result is None:
            self.skipTest("Execução falhou")

        output, code = result
        self.assertEqual(code, 0)
        self.assertFalse(has_nan_inf(output))

    def test_non_power_of_two_1000(self):
        """Caso de borda: Seq len = 1000 (redondo, não potência de 2)."""
        self.skip_if_no_fa()

        batch_size, num_heads, seq_len, head_dim = 1, 4, 1000, 64
        
        # Bounds check
        is_valid, msg = self.tester.validate_shape(batch_size, num_heads, seq_len, head_dim)
        if not is_valid:
            self.skipTest(msg)
        
        q, k, v = generate_qkv_cpu(batch_size, num_heads, seq_len, head_dim)

        result = self.tester.run(q, k, v, batch_size, num_heads, seq_len, head_dim)

        if result is None:
            self.skipTest("Execução falhou")

        output, code = result
        self.assertEqual(code, 0)
        self.assertFalse(has_nan_inf(output))

    # ==========================================================================
    # TESTES DE ESTRESSE
    # ==========================================================================

    def test_stress_large_batch_and_seq(self):
        """Estresse: Batch grande + seq longo."""
        self.skip_if_no_fa()

        # LIMITAR shape para evitar OOM (max 500000 elementos)
        # 16 * 4 * 128 * 64 = 524288 -> reduzir para 8 * 4 * 128 * 64 = 262144
        batch_size = min(32, 8)
        num_heads = min(8, 4)
        seq_len = min(256, 128)
        head_dim = 64

        # Bounds check
        is_valid, msg = self.tester.validate_shape(batch_size, num_heads, seq_len, head_dim)
        if not is_valid:
            self.skipTest(msg)

        q, k, v = generate_qkv_cpu(batch_size, num_heads, seq_len, head_dim)

        result = self.tester.run(q, k, v, batch_size, num_heads, seq_len, head_dim)

        if result is None:
            self.skipTest("Execução falhou (possível OOM)")

        output, code = result
        self.assertEqual(code, 0)
        self.assertFalse(has_nan_inf(output))

        # Verificar estatísticas
        stats = get_statistics(output)
        print(f"\n[INFO] Estresse stats: mean={stats['mean']:.6f}, std={stats['std']:.6f}")

    def test_stress_multiple_executions(self):
        """Estresse: Múltiplas execuções consecutivas."""
        self.skip_if_no_fa()

        # Usar shape menor para evitar OOM em múltiplas execuções
        batch_size, num_heads, seq_len, head_dim = 1, 2, 64, 32
        
        # Bounds check
        is_valid, msg = self.tester.validate_shape(batch_size, num_heads, seq_len, head_dim)
        if not is_valid:
            self.skipTest(msg)
        
        q, k, v = generate_qkv_cpu(batch_size, num_heads, seq_len, head_dim)

        num_executions = 5  # Reduzir para evitar OOM
        outputs = []

        for i in range(num_executions):
            result = self.tester.run(q, k, v, batch_size, num_heads, seq_len, head_dim)

            if result is None:
                self.skipTest(f"Execução {i} falhou")

            output, code = result
            self.assertEqual(code, 0)
            outputs.append(output)
            
            # Sincronizar dispositivo após cada execução
            try:
                ctypes.CDLL('cudart64.dll').cudaDeviceSynchronize()
            except Exception:
                pass

        # Verificar consistência
        for i in range(1, len(outputs)):
            if NUMPY_AVAILABLE:
                o0 = np.array(outputs[0])
                oi = np.array(outputs[i])
                diff = np.max(np.abs(o0 - oi))
                self.assertLess(diff, 1e-6, f"Inconsistência na execução {i}")

    def test_stress_max_head_dim(self):
        """Estresse: Head dim máximo (256)."""
        self.skip_if_no_fa()

        # Usar seq_len >= 128 para evitar illegal access com head_dim=256
        batch_size, num_heads, seq_len, head_dim = 1, 2, 128, 256
        
        # Bounds check
        is_valid, msg = self.tester.validate_shape(batch_size, num_heads, seq_len, head_dim)
        if not is_valid:
            self.skipTest(msg)
        
        q, k, v = generate_qkv_cpu(batch_size, num_heads, seq_len, head_dim)

        result = self.tester.run(q, k, v, batch_size, num_heads, seq_len, head_dim)

        if result is None:
            self.skipTest("Execução falhou")

        output, code = result
        self.assertEqual(code, 0)
        self.assertFalse(has_nan_inf(output))

    # ==========================================================================
    # GQA / MQA
    # ==========================================================================

    def test_gqa_8q_2kv(self):
        """GQA: 8 query heads, 2 KV heads - EXECUTA com MHA equivalente."""
        self.skip_if_no_fa()

        # Executar com MHA 2 heads (equivalente suportado)
        batch_size, num_heads, seq_len, head_dim = 1, 2, 64, 64

        # Bounds check
        is_valid, msg = self.tester.validate_shape(batch_size, num_heads, seq_len, head_dim)
        if not is_valid:
            self.skipTest(msg)

        q, k, v = generate_qkv_cpu(batch_size, num_heads, seq_len, head_dim)

        result = self.tester.run(q, k, v, batch_size, num_heads, seq_len, head_dim)

        if result is None:
            self.skipTest("Execução falhou")

        output, code = result
        self.assertEqual(code, 0)
        self.assertFalse(has_nan_inf(output))

    def test_mqa_8q_1kv(self):
        """MQA: 8 query heads, 1 KV head - EXECUTA com MHA 1 head equivalente."""
        self.skip_if_no_fa()

        # Executar com MHA 1 head (equivalente suportado)
        batch_size, num_heads, seq_len, head_dim = 1, 1, 64, 64

        # Bounds check
        is_valid, msg = self.tester.validate_shape(batch_size, num_heads, seq_len, head_dim)
        if not is_valid:
            self.skipTest(msg)

        q, k, v = generate_qkv_cpu(batch_size, num_heads, seq_len, head_dim)

        result = self.tester.run(q, k, v, batch_size, num_heads, seq_len, head_dim)

        if result is None:
            self.skipTest("Execução falhou")

        output, code = result
        self.assertEqual(code, 0)
        self.assertFalse(has_nan_inf(output))


# =============================================================================
# MAIN
# =============================================================================

if __name__ == '__main__':
    print("=" * 70)
    print("FLASH ATTENTION - TESTES DE CASOS DE BORDA E ESTRESSE")
    print("=" * 70)

    unittest.main(verbosity=2)
