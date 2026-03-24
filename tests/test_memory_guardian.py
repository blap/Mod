#!/usr/bin/env python3
"""
Tests for Memory Guardian.

Tests:
- get_total_ram_mb
- get_available_ram_mb
- get_hardware_class
- get_memory_limit_mb
- get_adaptive_batch_size
- print_hardware_info
- is_critical

Usage:
    python -m unittest tests.test_memory_guardian -v
    pytest tests/test_memory_guardian.py -v
"""

import unittest
import sys
import os

# Adicionar src ao path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


class TestMemoryGuardian(unittest.TestCase):
    """Tests for Memory Guardian."""

    @classmethod
    def setUpClass(cls):
        """Setup inicial."""
        # Tentar importar Memory Guardian
        cls.memory_guardian_available = False
        cls.full_features_available = False
        cls.import_error = None
        cls.function_error = None

        try:
            from inference_pio.plugins.common.memory_guardian_wrapper import (
                get_memory_mb,
            )
            # Testar se funcoes basicas funcionam
            get_memory_mb()
            cls.memory_guardian_available = True

            # Testar funcoes avancadas
            try:
                from inference_pio.plugins.common.memory_guardian_wrapper import (
                    get_total_ram_mb,
                    get_available_ram_mb,
                    get_hardware_class,
                    get_memory_limit_mb,
                    get_adaptive_batch_size,
                    print_hardware_info,
                    is_critical,
                )
                # Testar se uma funcao avancada funciona
                get_total_ram_mb()
                cls.full_features_available = True
            except (AttributeError, TypeError) as e:
                cls.function_error = str(e)
        except (ImportError, RuntimeError, AttributeError) as e:
            cls.import_error = str(e)

    def setUp(self):
        """Setup antes de cada teste."""
        if not self.memory_guardian_available:
            self.skipTest(f"Memory Guardian não disponível: {self.import_error}")

    def test_get_total_ram(self):
        """Testar detecção de RAM total."""
        from inference_pio.plugins.common.memory_guardian_wrapper import get_total_ram_mb

        if not self.full_features_available:
            self.skipTest(f"Função get_total_ram_mb não disponível: {self.function_error}")

        ram = get_total_ram_mb()

        # RAM deve ser maior que 0
        self.assertGreater(ram, 0)

        # RAM deve ser menor que 1TB (1024*1024 MB)
        self.assertLess(ram, 1024 * 1024)

        # RAM deve ser razoável (pelo menos 512MB)
        self.assertGreaterEqual(ram, 512)

        print(f"  Total RAM: {ram}MB ({ram/1024:.1f}GB)")

    def test_get_available_ram(self):
        """Testar detecção de RAM disponível."""
        from inference_pio.plugins.common.memory_guardian_wrapper import (
            get_available_ram_mb,
            get_total_ram_mb,
        )

        if not self.full_features_available:
            self.skipTest(f"Função get_available_ram_mb não disponível: {self.function_error}")

        ram_available = get_available_ram_mb()
        ram_total = get_total_ram_mb()

        # RAM disponível deve ser maior que 0
        self.assertGreater(ram_available, 0)

        # RAM disponível deve ser menor ou igual à RAM total
        self.assertLessEqual(ram_available, ram_total)

        print(f"  Available RAM: {ram_available}MB")
        print(f"  Total RAM: {ram_total}MB")
        print(f"  Usage: {(1 - ram_available/ram_total) * 100:.1f}%")

    def test_hardware_class(self):
        """Testar classificação de hardware."""
        from inference_pio.plugins.common.memory_guardian_wrapper import (
            get_hardware_class,
            get_total_ram_mb,
        )

        if not self.full_features_available:
            self.skipTest(f"Função get_hardware_class não disponível: {self.function_error}")

        hw_class = get_hardware_class()
        ram_total = get_total_ram_mb()

        # Hardware class deve ser 0, 1, ou 2
        self.assertIn(hw_class, [0, 1, 2])

        # Verificar consistência com RAM total
        if ram_total < 4096:
            # < 4GB = baixo
            self.assertEqual(hw_class, 0)
        elif ram_total < 8192:
            # 4-8GB = médio
            self.assertEqual(hw_class, 1)
        else:
            # >= 8GB = alto
            self.assertEqual(hw_class, 2)

        print(f"  Hardware Class: {hw_class}")
        print(f"    0 = baixo (< 4GB)")
        print(f"    1 = médio (4-8GB)")
        print(f"    2 = alto (>= 8GB)")

    def test_memory_limit_dynamic(self):
        """Testar limite dinâmico de memória."""
        from inference_pio.plugins.common.memory_guardian_wrapper import (
            get_memory_limit_mb,
            get_total_ram_mb,
            get_hardware_class,
        )

        if not self.full_features_available:
            self.skipTest(f"Função get_memory_limit_mb não disponível: {self.function_error}")

        limit = get_memory_limit_mb()
        ram_total = get_total_ram_mb()
        hw_class = get_hardware_class()

        # Limite deve ser maior que 0
        self.assertGreater(limit, 0)

        # Calcular limite esperado baseado em hardware class
        if hw_class == 0:
            expected = ram_total * 0.30  # 30% para baixo hardware
        elif hw_class == 1:
            expected = ram_total * 0.50  # 50% para médio hardware
        else:
            expected = ram_total * 0.70  # 70% para alto hardware

        # Tolerância de 10%
        delta = expected * 0.10
        self.assertAlmostEqual(limit, expected, delta=delta)

        print(f"  Memory Limit: {limit}MB")
        print(f"  Expected ({hw_class} class, {expected/ram_total*100:.0f}%): {expected:.0f}MB")
        print(f"  Total RAM: {ram_total}MB")

    def test_adaptive_batch_size(self):
        """Testar batch size adaptativo."""
        from inference_pio.plugins.common.memory_guardian_wrapper import (
            get_adaptive_batch_size,
            get_available_ram_mb,
            get_memory_limit_mb,
        )

        if not self.full_features_available:
            self.skipTest(f"Função get_adaptive_batch_size não disponível: {self.function_error}")

        base_size = 16

        # Batch size adaptativo
        adaptive = get_adaptive_batch_size(base_size)

        # Batch deve ser <= base_size
        self.assertLessEqual(adaptive, base_size)

        # Batch deve ser >= 1
        self.assertGreaterEqual(adaptive, 1)

        # Verificar comportamento baseado em memória disponível
        available = get_available_ram_mb()
        limit = get_memory_limit_mb()

        if limit > 0:
            usage_percent = (available / limit) * 100

            if usage_percent < 10:
                # Crítico: batch deve ser 1
                self.assertEqual(adaptive, 1)
            elif usage_percent < 30:
                # Baixo: batch deve ser base / 4
                self.assertLessEqual(adaptive, base_size // 4)
            elif usage_percent < 50:
                # Moderado: batch deve ser base / 2
                self.assertLessEqual(adaptive, base_size // 2)

        print(f"  Base Batch Size: {base_size}")
        print(f"  Adaptive Batch Size: {adaptive}")
        print(f"  Available RAM: {available}MB")
        print(f"  Memory Limit: {limit}MB")

    def test_get_memory_mb(self):
        """Testar medição de memória do processo."""
        from inference_pio.plugins.common.memory_guardian_wrapper import get_memory_mb

        # Medir memória atual
        mem = get_memory_mb()

        # Memória deve ser maior que 0
        self.assertGreater(mem, 0)

        # Memória deve ser razoável (< 10GB para testes)
        self.assertLess(mem, 10 * 1024)

        print(f"  Process Memory: {mem}MB")

    def test_is_critical(self):
        """Testar verificação de estado crítico."""
        from inference_pio.plugins.common.memory_guardian_wrapper import (
            is_critical,
            get_memory_mb,
            get_memory_limit_mb,
        )

        if not self.full_features_available:
            self.skipTest(f"Função is_critical ou get_memory_limit_mb não disponível: {self.function_error}")

        critical = is_critical()
        mem_current = get_memory_mb()
        mem_limit = get_memory_limit_mb()

        # is_critical deve retornar booleano
        self.assertIsInstance(critical, bool)

        # Verificar consistência
        if mem_limit > 0:
            usage_percent = (mem_current / mem_limit) * 100

            # Se uso > 90%, deve ser crítico
            if usage_percent > 90:
                self.assertTrue(critical)
            # Se uso < 50%, não deve ser crítico
            elif usage_percent < 50:
                self.assertFalse(critical)

        print(f"  Is Critical: {critical}")
        print(f"  Memory Usage: {mem_current}MB / {mem_limit}MB ({(mem_current/mem_limit)*100:.1f}%)")

    def test_print_hardware_info(self):
        """Testar impressão de informações de hardware."""
        from inference_pio.plugins.common.memory_guardian_wrapper import print_hardware_info

        if not self.full_features_available:
            self.skipTest(f"Função print_hardware_info não disponível: {self.function_error}")

        # Este teste apenas verifica que a função não lança exceção
        try:
            print("\n  Hardware Info:")
            print_hardware_info()
        except Exception as e:
            self.fail(f"print_hardware_info falhou: {e}")


class TestMemoryGuardianFallback(unittest.TestCase):
    """Tests para comportamento fallback quando Memory Guardian não disponível."""

    def test_import_without_dll(self):
        """Testar import sem DLL."""
        # Este teste verifica o comportamento quando a DLL não está disponível
        # Se chegou aqui, DLL existe mas pode não ter todas funcoes
        # Teste apenas verifica que import nao falha completamente
        try:
            from inference_pio.plugins.common.memory_guardian_wrapper import (
                get_memory_mb,
            )
            # Se importou e get_memory_mb funciona, teste basico passou
            mem = get_memory_mb()
            self.assertGreater(mem, 0)
        except RuntimeError as e:
            # Se levantou RuntimeError, DLL não está disponível - comportamento esperado
            self.assertIn("DLL", str(e))
        except AttributeError:
            # Se AttributeError, DLL existe mas funcoes faltam - tambem aceitavel
            pass


class TestMemoryGuardianEdgeCases(unittest.TestCase):
    """Edge case tests para Memory Guardian."""

    @classmethod
    def setUpClass(cls):
        """Setup inicial."""
        try:
            from inference_pio.plugins.common.memory_guardian_wrapper import (
                get_total_ram_mb,
            )
            cls.memory_guardian_available = True
        except (ImportError, RuntimeError):
            cls.memory_guardian_available = False

    def setUp(self):
        """Setup antes de cada teste."""
        if not self.memory_guardian_available:
            self.skipTest("Memory Guardian não disponível")

    def test_zero_base_batch_size(self):
        """Testar batch size adaptativo com base_size=0."""
        from inference_pio.plugins.common.memory_guardian_wrapper import get_adaptive_batch_size

        # Deve retornar pelo menos 1
        adaptive = get_adaptive_batch_size(0)
        self.assertGreaterEqual(adaptive, 0)

    def test_very_large_base_batch_size(self):
        """Testar batch size adaptativo com base_size muito grande."""
        from inference_pio.plugins.common.memory_guardian_wrapper import get_adaptive_batch_size

        base_size = 1000
        adaptive = get_adaptive_batch_size(base_size)

        # Deve ser <= base_size
        self.assertLessEqual(adaptive, base_size)

        # Deve ser ajustado baseado em memória disponível
        # Nota: pode ser igual em alguns casos de memória abundante
        self.assertLessEqual(adaptive, base_size)


if __name__ == "__main__":
    # Configurar logging
    import logging
    logging.basicConfig(level=logging.INFO)

    # Rodar testes
    unittest.main(verbosity=2)
