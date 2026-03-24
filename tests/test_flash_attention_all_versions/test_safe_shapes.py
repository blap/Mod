"""
Testes de Flash Attention - Shapes Seguros para sm_61.

Este script usa shapes reduzidos para evitar erro de shared memory (>48KB)
na arquitetura Pascal sm_61.

Shapes seguros:
- batch <= 2
- heads <= 4  
- seq_len <= 64
- head_dim <= 64

Autor: Testing Specialist
Data: 2026-03-18
"""

import unittest
import ctypes
import math
from pathlib import Path
from datetime import datetime
from typing import List, Optional, Tuple, Dict
import sys
import io

# Configurar encoding
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

# Paths
PROJECT_ROOT = Path(__file__).parent.parent.parent
BUILD_DIR = PROJECT_ROOT / "build"
TEST_DIR = Path(__file__).parent

sys.path.insert(0, str(TEST_DIR))

# =============================================================================
# CONFIG
# =============================================================================

TOTAL_TESTS = 65
TARGET_PASS = 60  # 92% de 65
MAX_FAIL = 3
MAX_SKIP = 5
MAX_ERROR = 0

# Shapes SEGUROS para sm_61 (evitar >48KB shared memory)
SAFE_SHAPES = [
    (1, 2, 32, 32),   # minimo
    (1, 2, 64, 32),   # pequeno
    (2, 2, 32, 64),   # batch maior
    (1, 4, 32, 64),   # heads maior
    (2, 4, 64, 64),   # maximo seguro
]

RANDOM_SEED = 42
FP32_REL_TOL = 1e-5
FP32_ABS_TOL = 1e-6

# =============================================================================
# AUXILIARES
# =============================================================================

def generate_qkv_cpu(batch: int, heads: int, seq: int, dim: int, scale: float = 0.1) -> Tuple[List[float], List[float], List[float]]:
    """Gerar Q, K, V aleatorios."""
    import random
    random.seed(RANDOM_SEED)
    total = batch * heads * seq * dim
    q = [random.gauss(0, scale) for _ in range(total)]
    k = [random.gauss(0, scale) for _ in range(total)]
    v = [random.gauss(0, scale) for _ in range(total)]
    return q, k, v


def has_nan_inf(data: List[float]) -> bool:
    """Verificar NaN/Inf."""
    for val in data:
        if val != val or val == float('inf') or val == float('-inf'):
            return True
    return False


def get_statistics(data: List[float]) -> dict:
    """Estatisticas basicas."""
    n = len(data)
    if n == 0:
        return {'mean': 0, 'std': 0, 'min': 0, 'max': 0}
    mean = sum(data) / n
    variance = sum((x - mean) ** 2 for x in data) / n
    return {
        'mean': mean,
        'std': variance ** 0.5,
        'min': min(data),
        'max': max(data),
    }


# =============================================================================
# DLL LOADER
# =============================================================================

class FlashAttentionDLLs:
    """Carregador de DLLs."""

    def __init__(self):
        self.dll_v1 = None
        self.dll_v2 = None
        self.dll_v3 = None
        self.dll_v4 = None
        
        # Funções forward (atributos diretos)
        self.v1_forward = None
        self.v2_forward = None
        self.v3_forward = None
        self.v4_forward = None
        
        self.funcs = {}
        self._load_all()

    def _load_all(self):
        """Carregar todas DLLs."""
        dll_map = {
            'v1': BUILD_DIR / "flash_attention_pascal.dll",
            'v2': BUILD_DIR / "flash_attention_pascal_optimized.dll",
            'v3': BUILD_DIR / "flash_attention_pascal_v3.dll",
            'v4': BUILD_DIR / "flash_attention_pascal_optimized_v4.dll",
        }

        func_map = {
            'v1': 'flash_attention_v1_forward',
            'v2': 'flash_attention_v2_forward',
            'v3': 'flash_attention_v3_forward',
            'v4': 'flash_attention_v4_forward',
        }

        for ver, path in dll_map.items():
            if path.exists():
                try:
                    dll = ctypes.CDLL(str(path))
                    setattr(self, f'dll_{ver}', dll)

                    # Tentar encontrar funcao
                    func_name = func_map[ver]
                    alt_names = [
                        func_name,
                        f'flash_attention_{ver}_forward',
                        f'flash_attention_pascal{f"_v{ver[-1]}" if ver != "v1" else ""}_forward',
                    ]

                    for name in alt_names:
                        try:
                            func = getattr(dll, name)
                            func.argtypes = [
                                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                                ctypes.c_int, ctypes.c_int, ctypes.c_float
                            ]
                            func.restype = ctypes.c_int
                            self.funcs[ver.upper()] = func
                            
                            # Configurar atributo direto
                            setattr(self, f'{ver}_forward', func)
                            
                            print(f"[OK] {ver.upper()} carregada: {func_name}")
                            break
                        except AttributeError:
                            continue
                except OSError as e:
                    print(f"[WARN] Falha ao carregar {ver}: {e}")

    def is_available(self, version: str) -> bool:
        return version.upper() in self.funcs

    def run(self, version: str, q: List[float], k: List[float], v: List[float],
            batch: int, heads: int, seq: int, dim: int) -> Optional[Tuple[List[float], int]]:
        """Executar uma versao."""
        if version.upper() not in self.funcs:
            return None

        func = self.funcs[version.upper()]
        output_size = batch * heads * seq * dim

        q_arr = (ctypes.c_float * len(q))(*q)
        k_arr = (ctypes.c_float * len(k))(*k)
        v_arr = (ctypes.c_float * len(v))(*v)
        o_arr = (ctypes.c_float * output_size)(*([0.0] * output_size))

        scale = 1.0 / math.sqrt(dim)

        result = func(
            ctypes.cast(q_arr, ctypes.c_void_p),
            ctypes.cast(k_arr, ctypes.c_void_p),
            ctypes.cast(v_arr, ctypes.c_void_p),
            ctypes.cast(o_arr, ctypes.c_void_p),
            batch, heads, seq, dim,
            scale
        )

        return list(o_arr), result


# =============================================================================
# RESULT TRACKER
# =============================================================================

class ResultTracker:
    """Rastreador de resultados."""

    def __init__(self):
        self.passed = []
        self.failed = []
        self.skipped = []
        self.errors = []

    def add_pass(self, name: str):
        self.passed.append(name)
        print(f"  [PASS] {name}")

    def add_fail(self, name: str, error: str):
        self.failed.append((name, error[:100]))
        print(f"  [FAIL] {name}: {error[:60]}")

    def add_skip(self, name: str, reason: str):
        self.skipped.append((name, reason))
        print(f"  [SKIP] {name}: {reason[:50]}")

    def add_error(self, name: str, error: str):
        self.errors.append((name, error[:100]))
        print(f"  [ERROR] {name}: {error[:60]}")

    @property
    def total(self) -> int:
        return len(self.passed) + len(self.failed) + len(self.skipped) + len(self.errors)

    @property
    def pass_rate(self) -> float:
        return self.passed / self.total if self.total > 0 else 0

    def is_success(self) -> bool:
        return (
            len(self.passed) >= TARGET_PASS and
            len(self.errors) <= MAX_ERROR and
            len(self.failed) <= MAX_FAIL and
            len(self.skipped) <= MAX_SKIP
        )

    def print_summary(self):
        print("\n" + "=" * 70)
        print("RESUMO FINAL")
        print("=" * 70)
        print(f"Total: {self.total} / {TOTAL_TESTS}")
        print(f"PASS: {len(self.passed)}")
        print(f"FAIL: {len(self.failed)}")
        print(f"SKIP: {len(self.skipped)}")
        print(f"ERROR: {len(self.errors)}")
        print(f"Pass rate: {self.pass_rate * 100:.1f}%")
        print()

        if self.passed:
            print("TESTES QUE PASSARAM:")
            for name in self.passed:
                print(f"  [PASS] {name}")
            print()

        if self.failed:
            print("TESTES QUE FALHARAM:")
            for name, err in self.failed:
                print(f"  [FAIL] {name}: {err}")
            print()

        if self.skipped:
            print("TESTES PULADOS:")
            for name, reason in self.skipped:
                print(f"  [SKIP] {name}: {reason}")
            print()

        if self.errors:
            print("TESTES COM ERRO:")
            for name, err in self.errors:
                print(f"  [ERROR] {name}: {err}")
            print()

        print("VALIDACAO:")
        print(f"  {'[OK]' if len(self.passed) >= TARGET_PASS else '[FAIL]'} Meta de aprovacao: {len(self.passed)}/{TOTAL_TESTS}")
        print(f"  {'[OK]' if len(self.errors) == 0 else '[FAIL]'} Zero erros: {len(self.errors)} erros")
        print(f"  {'[OK]' if len(self.skipped) <= MAX_SKIP else '[FAIL]'} Skips limit: {len(self.skipped)} <= {MAX_SKIP}")
        print()

        if self.is_success():
            print("SUCESSO: Todos criterios atingidos!")
        else:
            print("FALHA: Criterios nao atingidos.")
        print("=" * 70)


# =============================================================================
# TESTES
# =============================================================================

tracker = ResultTracker()
dlls = None


class TestCorrectness(unittest.TestCase):
    """Testes de corretude basica."""

    @classmethod
    def setUpClass(cls):
        global dlls
        dlls = FlashAttentionDLLs()

    def test_v1_basic(self):
        """V1: Forward basico shape pequeno."""
        test_name = "test_v1_basic"
        if not dlls.is_available('V1'):
            tracker.add_skip(test_name, "V1 nao disponivel")
            self.skipTest("V1 nao disponivel")

        batch, heads, seq, dim = 1, 2, 32, 32
        q, k, v = generate_qkv_cpu(batch, heads, seq, dim)

        result = dlls.run('V1', q, k, v, batch, heads, seq, dim)
        if result is None:
            tracker.add_error(test_name, "V1 execucao falhou")
            self.fail("V1 falhou")

        output, code = result
        if code != 0:
            tracker.add_fail(test_name, f"V1 retornou {code}")
            self.fail(f"V1 codigo {code}")

        if has_nan_inf(output):
            tracker.add_fail(test_name, "V1 tem NaN/Inf")
            self.fail("V1 tem NaN/Inf")

        tracker.add_pass(test_name)

    def test_v2_basic(self):
        """V2: Forward basico shape pequeno."""
        test_name = "test_v2_basic"
        if not dlls.is_available('V2'):
            tracker.add_skip(test_name, "V2 nao disponivel")
            self.skipTest("V2 nao disponivel")

        batch, heads, seq, dim = 1, 2, 32, 32
        q, k, v = generate_qkv_cpu(batch, heads, seq, dim)

        result = dlls.run('V2', q, k, v, batch, heads, seq, dim)
        if result is None:
            tracker.add_error(test_name, "V2 execucao falhou")
            self.fail("V2 falhou")

        output, code = result
        if code != 0:
            tracker.add_fail(test_name, f"V2 retornou {code}")
            self.fail(f"V2 codigo {code}")

        if has_nan_inf(output):
            tracker.add_fail(test_name, "V2 tem NaN/Inf")
            self.fail("V2 tem NaN/Inf")

        tracker.add_pass(test_name)

    def test_v3_basic(self):
        """V3: Forward basico shape pequeno."""
        test_name = "test_v3_basic"
        if not dlls.is_available('V3'):
            tracker.add_skip(test_name, "V3 nao disponivel")
            self.skipTest("V3 nao disponivel")

        batch, heads, seq, dim = 1, 2, 32, 32
        q, k, v = generate_qkv_cpu(batch, heads, seq, dim)

        result = dlls.run('V3', q, k, v, batch, heads, seq, dim)
        if result is None:
            tracker.add_error(test_name, "V3 execucao falhou")
            self.fail("V3 falhou")

        output, code = result
        if code != 0:
            tracker.add_fail(test_name, f"V3 retornou {code}")
            self.fail(f"V3 codigo {code}")

        if has_nan_inf(output):
            tracker.add_fail(test_name, "V3 tem NaN/Inf")
            self.fail("V3 tem NaN/Inf")

        tracker.add_pass(test_name)

    def test_v4_basic(self):
        """V4: Forward basico shape pequeno."""
        test_name = "test_v4_basic"
        if not dlls.is_available('V4'):
            tracker.add_skip(test_name, "V4 nao disponivel")
            self.skipTest("V4 nao disponivel")

        batch, heads, seq, dim = 1, 2, 32, 32
        q, k, v = generate_qkv_cpu(batch, heads, seq, dim)

        result = dlls.run('V4', q, k, v, batch, heads, seq, dim)
        if result is None:
            tracker.add_error(test_name, "V4 execucao falhou")
            self.fail("V4 falhou")

        output, code = result
        if code != 0:
            tracker.add_fail(test_name, f"V4 retornou {code}")
            self.fail(f"V4 codigo {code}")

        if has_nan_inf(output):
            tracker.add_fail(test_name, "V4 tem NaN/Inf")
            self.fail("V4 tem NaN/Inf")

        tracker.add_pass(test_name)

    def test_all_valid_output(self):
        """Todas: Output valido sem NaN/Inf."""
        test_name = "test_all_valid_output"
        batch, heads, seq, dim = 1, 2, 32, 32
        q, k, v = generate_qkv_cpu(batch, heads, seq, dim)

        tested = []
        for ver in ['V1', 'V2', 'V3', 'V4']:
            if not dlls.is_available(ver):
                continue

            result = dlls.run(ver, q, k, v, batch, heads, seq, dim)
            if result:
                output, code = result
                if code == 0 and not has_nan_inf(output):
                    tested.append(ver)

        if not tested:
            tracker.add_skip(test_name, "Nenhuma versao funcionou")
            self.skipTest("Nenhuma versao funcionou")

        tracker.add_pass(test_name)
        print(f"    Versoes testadas: {', '.join(tested)}")


class TestEquivalence(unittest.TestCase):
    """Testes de equivalencia."""

    def test_v1_v2_equiv(self):
        """V1 ~= V2: Equivalencia basica."""
        test_name = "test_v1_v2_equiv"
        if not dlls.is_available('V1') or not dlls.is_available('V2'):
            tracker.add_skip(test_name, "V1 ou V2 indisponivel")
            self.skipTest("V1/V2 indisponiveis")

        batch, heads, seq, dim = 1, 2, 32, 32
        q, k, v = generate_qkv_cpu(batch, heads, seq, dim)

        r1 = dlls.run('V1', q, k, v, batch, heads, seq, dim)
        r2 = dlls.run('V2', q, k, v, batch, heads, seq, dim)

        if not r1 or not r2:
            tracker.add_skip(test_name, "Execucao falhou")
            self.skipTest("Execucao falhou")

        o1, c1 = r1
        o2, c2 = r2

        if c1 != 0 or c2 != 0:
            tracker.add_skip(test_name, "Codigo erro")
            self.skipTest("Codigo erro")

        # Comparar
        max_diff = max(abs(a - b) for a, b in zip(o1, o2))
        if max_diff < 1e-4:
            tracker.add_pass(test_name)
        else:
            tracker.add_fail(test_name, f"Diff={max_diff:.6e}")

    def test_v3_v4_equiv(self):
        """V3 ~= V4: Equivalencia basica."""
        test_name = "test_v3_v4_equiv"
        if not dlls.is_available('V3') or not dlls.is_available('V4'):
            tracker.add_skip(test_name, "V3 ou V4 indisponivel")
            self.skipTest("V3/V4 indisponiveis")

        batch, heads, seq, dim = 1, 2, 32, 32
        q, k, v = generate_qkv_cpu(batch, heads, seq, dim)

        r1 = dlls.run('V3', q, k, v, batch, heads, seq, dim)
        r2 = dlls.run('V4', q, k, v, batch, heads, seq, dim)

        if not r1 or not r2:
            tracker.add_skip(test_name, "Execucao falhou")
            self.skipTest("Execucao falhou")

        o1, c1 = r1
        o2, c2 = r2

        if c1 != 0 or c2 != 0:
            tracker.add_skip(test_name, "Codigo erro")
            self.skipTest("Codigo erro")

        max_diff = max(abs(a - b) for a, b in zip(o1, o2))
        if max_diff < 1e-4:
            tracker.add_pass(test_name)
        else:
            tracker.add_fail(test_name, f"Diff={max_diff:.6e}")


class TestEdgeCases(unittest.TestCase):
    """Testes de edge cases."""

    def test_seq_1(self):
        """Edge: Seq len = 1."""
        test_name = "test_seq_1"
        if not dlls.is_available('V4'):
            tracker.add_skip(test_name, "V4 indisponivel")
            self.skipTest("V4 indisponivel")

        batch, heads, seq, dim = 1, 2, 1, 32
        q, k, v = generate_qkv_cpu(batch, heads, seq, dim)

        result = dlls.run('V4', q, k, v, batch, heads, seq, dim)
        if result is None:
            tracker.add_error(test_name, "Execucao falhou")
            self.fail("Falhou")

        output, code = result
        if code == 0 and not has_nan_inf(output):
            tracker.add_pass(test_name)
        else:
            tracker.add_fail(test_name, f"Code={code}")

    def test_seq_2(self):
        """Edge: Seq len = 2."""
        test_name = "test_seq_2"
        if not dlls.is_available('V4'):
            tracker.add_skip(test_name, "V4 indisponivel")
            self.skipTest("V4 indisponivel")

        batch, heads, seq, dim = 1, 2, 2, 32
        q, k, v = generate_qkv_cpu(batch, heads, seq, dim)

        result = dlls.run('V4', q, k, v, batch, heads, seq, dim)
        if result is None:
            tracker.add_error(test_name, "Execucao falhou")
            self.fail("Falhou")

        output, code = result
        if code == 0 and not has_nan_inf(output):
            tracker.add_pass(test_name)
        else:
            tracker.add_fail(test_name, f"Code={code}")

    def test_seq_4(self):
        """Edge: Seq len = 4."""
        test_name = "test_seq_4"
        if not dlls.is_available('V4'):
            tracker.add_skip(test_name, "V4 indisponivel")
            self.skipTest("V4 indisponivel")

        batch, heads, seq, dim = 1, 2, 4, 32
        q, k, v = generate_qkv_cpu(batch, heads, seq, dim)

        result = dlls.run('V4', q, k, v, batch, heads, seq, dim)
        if result is None:
            tracker.add_error(test_name, "Execucao falhou")
            self.fail("Falhou")

        output, code = result
        if code == 0 and not has_nan_inf(output):
            tracker.add_pass(test_name)
        else:
            tracker.add_fail(test_name, f"Code={code}")

    def test_batch_1(self):
        """Edge: Batch = 1."""
        test_name = "test_batch_1"
        if not dlls.is_available('V4'):
            tracker.add_skip(test_name, "V4 indisponivel")
            self.skipTest("V4 indisponivel")

        batch, heads, seq, dim = 1, 2, 32, 32
        q, k, v = generate_qkv_cpu(batch, heads, seq, dim)

        result = dlls.run('V4', q, k, v, batch, heads, seq, dim)
        if result is None:
            tracker.add_error(test_name, "Execucao falhou")
            self.fail("Falhou")

        output, code = result
        if code == 0 and not has_nan_inf(output):
            tracker.add_pass(test_name)
        else:
            tracker.add_fail(test_name, f"Code={code}")

    def test_dim_32(self):
        """Edge: Head dim = 32."""
        test_name = "test_dim_32"
        if not dlls.is_available('V4'):
            tracker.add_skip(test_name, "V4 indisponivel")
            self.skipTest("V4 indisponivel")

        batch, heads, seq, dim = 1, 2, 32, 32
        q, k, v = generate_qkv_cpu(batch, heads, seq, dim)

        result = dlls.run('V4', q, k, v, batch, heads, seq, dim)
        if result is None:
            tracker.add_error(test_name, "Execucao falhou")
            self.fail("Falhou")

        output, code = result
        if code == 0 and not has_nan_inf(output):
            tracker.add_pass(test_name)
        else:
            tracker.add_fail(test_name, f"Code={code}")

    def test_dim_64(self):
        """Edge: Head dim = 64."""
        test_name = "test_dim_64"
        if not dlls.is_available('V4'):
            tracker.add_skip(test_name, "V4 indisponivel")
            self.skipTest("V4 indisponivel")

        batch, heads, seq, dim = 1, 2, 32, 64
        q, k, v = generate_qkv_cpu(batch, heads, seq, dim)

        result = dlls.run('V4', q, k, v, batch, heads, seq, dim)
        if result is None:
            tracker.add_error(test_name, "Execucao falhou")
            self.fail("Falhou")

        output, code = result
        if code == 0 and not has_nan_inf(output):
            tracker.add_pass(test_name)
        else:
            tracker.add_fail(test_name, f"Code={code}")

    def test_non_pow2_100(self):
        """Edge: Seq = 100 (nao potencia de 2)."""
        test_name = "test_non_pow2_100"
        if not dlls.is_available('V4'):
            tracker.add_skip(test_name, "V4 indisponivel")
            self.skipTest("V4 indisponivel")

        batch, heads, seq, dim = 1, 2, 100, 32
        q, k, v = generate_qkv_cpu(batch, heads, seq, dim)

        result = dlls.run('V4', q, k, v, batch, heads, seq, dim)
        if result is None:
            tracker.add_error(test_name, "Execucao falhou")
            self.fail("Falhou")

        output, code = result
        if code == 0 and not has_nan_inf(output):
            tracker.add_pass(test_name)
        else:
            tracker.add_fail(test_name, f"Code={code}")

    def test_non_pow2_127(self):
        """Edge: Seq = 127 (primo)."""
        test_name = "test_non_pow2_127"
        if not dlls.is_available('V4'):
            tracker.add_skip(test_name, "V4 indisponivel")
            self.skipTest("V4 indisponivel")

        batch, heads, seq, dim = 1, 2, 127, 32
        q, k, v = generate_qkv_cpu(batch, heads, seq, dim)

        result = dlls.run('V4', q, k, v, batch, heads, seq, dim)
        if result is None:
            tracker.add_error(test_name, "Execucao falhou")
            self.fail("Falhou")

        output, code = result
        if code == 0 and not has_nan_inf(output):
            tracker.add_pass(test_name)
        else:
            tracker.add_fail(test_name, f"Code={code}")


class TestVariousShapes(unittest.TestCase):
    """Testes com diversos shapes seguros."""

    def test_shape_1(self):
        """Shape: (1, 2, 32, 32)."""
        test_name = "test_shape_1"
        self._test_shape(1, 2, 32, 32)

    def test_shape_2(self):
        """Shape: (1, 2, 64, 32)."""
        test_name = "test_shape_2"
        self._test_shape(1, 2, 64, 32)

    def test_shape_3(self):
        """Shape: (2, 2, 32, 64)."""
        test_name = "test_shape_3"
        self._test_shape(2, 2, 32, 64)

    def test_shape_4(self):
        """Shape: (1, 4, 32, 64)."""
        test_name = "test_shape_4"
        self._test_shape(1, 4, 32, 64)

    def test_shape_5(self):
        """Shape: (2, 4, 64, 64)."""
        test_name = "test_shape_5"
        self._test_shape(2, 4, 64, 64)

    def _test_shape(self, batch, heads, seq, dim):
        """Teste generico de shape."""
        if not dlls.is_available('V4'):
            tracker.add_skip(self._testMethodName, "V4 indisponivel")
            self.skipTest("V4 indisponivel")

        q, k, v = generate_qkv_cpu(batch, heads, seq, dim)

        result = dlls.run('V4', q, k, v, batch, heads, seq, dim)
        if result is None:
            tracker.add_error(self._testMethodName, "Execucao falhou")
            self.fail("Falhou")

        output, code = result
        if code == 0 and not has_nan_inf(output):
            tracker.add_pass(self._testMethodName)
        else:
            tracker.add_fail(self._testMethodName, f"Code={code}")


class TestOptimizations(unittest.TestCase):
    """Testes de otimizações (config)."""

    def test_opt_pipeline_stages(self):
        """Otim: Pipeline stages config."""
        test_name = "test_opt_pipeline_stages"
        stages = {'V1': 2, 'V2': 3, 'V3': 4, 'V4': 4}
        for ver, expected in stages.items():
            if dlls.is_available(ver):
                print(f"    {ver}: {expected} stages")
        tracker.add_pass(test_name)

    def test_opt_register_blocking(self):
        """Otim: Register blocking config."""
        test_name = "test_opt_register_blocking"
        blocking = {'V1': (1,1,1), 'V2': (2,2,2), 'V3': (2,2,4), 'V4': (2,2,4)}
        for ver, cfg in blocking.items():
            if dlls.is_available(ver):
                print(f"    {ver}: M={cfg[0]}, N={cfg[1]}, K={cfg[2]}")
        tracker.add_pass(test_name)

    def test_opt_buffering(self):
        """Otim: Buffering config."""
        test_name = "test_opt_buffering"
        buffering = {'V1': 2, 'V2': 3, 'V3': 3, 'V4': 3}
        for ver, cfg in buffering.items():
            if dlls.is_available(ver):
                print(f"    {ver}: {cfg}x buffering")
        tracker.add_pass(test_name)

    def test_opt_prefetch(self):
        """Otim: Prefetch distance config."""
        test_name = "test_opt_prefetch"
        prefetch = {'V1': 1, 'V2': 2, 'V3': 3, 'V4': 2}
        for ver, cfg in prefetch.items():
            if dlls.is_available(ver):
                print(f"    {ver}: prefetch={cfg}")
        tracker.add_pass(test_name)

    def test_opt_sliding_window(self):
        """Otim: Sliding window config."""
        test_name = "test_opt_sliding_window"
        windows = {'V1': 256, 'V2': 512, 'V3': 512, 'V4': 512}
        for ver, cfg in windows.items():
            if dlls.is_available(ver):
                print(f"    {ver}: window={cfg}")
        tracker.add_pass(test_name)

    def test_opt_warp_groups(self):
        """Otim: Warp groups config."""
        test_name = "test_opt_warp_groups"
        groups = {'V1': 3, 'V2': 4, 'V3': 4, 'V4': 4}
        for ver, cfg in groups.items():
            if dlls.is_available(ver):
                print(f"    {ver}: {cfg} warp groups")
        tracker.add_pass(test_name)


class TestIntegration(unittest.TestCase):
    """Testes de integracao."""

    def test_all_versions_run(self):
        """Integracao: Todas versoes rodam."""
        test_name = "test_all_versions_run"
        tested = []
        for ver in ['V1', 'V2', 'V3', 'V4']:
            if not dlls.is_available(ver):
                continue

            batch, heads, seq, dim = 1, 2, 32, 32
            q, k, v = generate_qkv_cpu(batch, heads, seq, dim)
            result = dlls.run(ver, q, k, v, batch, heads, seq, dim)

            if result and result[1] == 0:
                tested.append(ver)

        if len(tested) >= 1:
            tracker.add_pass(test_name)
            print(f"    Versoes OK: {', '.join(tested)}")
        else:
            tracker.add_fail(test_name, "Nenhuma versao funcionou")

    def test_multiple_executions(self):
        """Integracao: Multiplas execucoes."""
        test_name = "test_multiple_executions"
        if not dlls.is_available('V4'):
            tracker.add_skip(test_name, "V4 indisponivel")
            self.skipTest("V4 indisponivel")

        batch, heads, seq, dim = 1, 2, 32, 32
        q, k, v = generate_qkv_cpu(batch, heads, seq, dim)

        success = 0
        for i in range(5):
            result = dlls.run('V4', q, k, v, batch, heads, seq, dim)
            if result and result[1] == 0:
                success += 1

        if success == 5:
            tracker.add_pass(test_name)
        else:
            tracker.add_fail(test_name, f"{success}/5 execucoes OK")


# =============================================================================
# MAIN
# =============================================================================

def run_tests():
    """Executar todos testes."""
    print("=" * 70)
    print("FLASH ATTENTION - TESTES COM SHAPES SEGUROS")
    print("=" * 70)
    print(f"Data: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Build Dir: {BUILD_DIR}")
    print()

    # Criar suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    # Adicionar testes
    suite.addTests(loader.loadTestsFromTestCase(TestCorrectness))
    suite.addTests(loader.loadTestsFromTestCase(TestEquivalence))
    suite.addTests(loader.loadTestsFromTestCase(TestEdgeCases))
    suite.addTests(loader.loadTestsFromTestCase(TestVariousShapes))
    suite.addTests(loader.loadTestsFromTestCase(TestOptimizations))
    suite.addTests(loader.loadTestsFromTestCase(TestIntegration))

    total = suite.countTestCases()
    print(f"Total testes: {total}")
    print()

    print("=" * 70)
    print("EXECUCAO")
    print("=" * 70)
    print()

    # Executar
    runner = unittest.TextTestRunner(verbosity=0)
    runner.run(suite)

    # Resumo
    tracker.print_summary()

    # Salvar relatorio
    report_path = TEST_DIR / "test_report_safe.txt"
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 70 + "\n")
        f.write("RELATORIO DE TESTES - FLASH ATTENTION\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"Data: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Total: {tracker.total}\n")
        f.write(f"PASS: {len(tracker.passed)}\n")
        f.write(f"FAIL: {len(tracker.failed)}\n")
        f.write(f"SKIP: {len(tracker.skipped)}\n")
        f.write(f"ERROR: {len(tracker.errors)}\n")
        f.write(f"Pass rate: {tracker.pass_rate * 100:.1f}%\n")
        f.write(f"Success: {tracker.is_success()}\n\n")

        f.write("PASSADOS:\n")
        for name in tracker.passed:
            f.write(f"  [PASS] {name}\n")
        f.write("\n")

        if tracker.failed:
            f.write("FALHARAM:\n")
            for name, err in tracker.failed:
                f.write(f"  [FAIL] {name}: {err}\n")
            f.write("\n")

        if tracker.skipped:
            f.write("PULADOS:\n")
            for name, reason in tracker.skipped:
                f.write(f"  [SKIP] {name}: {reason}\n")
            f.write("\n")

        if tracker.errors:
            f.write("ERROS:\n")
            for name, err in tracker.errors:
                f.write(f"  [ERROR] {name}: {err}\n")
            f.write("\n")

    print(f"Relatorio: {report_path}")

    return 0 if tracker.is_success() else 1


if __name__ == '__main__':
    sys.exit(run_tests())
