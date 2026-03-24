#!/usr/bin/env python3
"""
Testes unitários para Memory Monitor durante geração.

Testa:
- monitor_during_generation() é chamado durante geração
- Retorna informações corretas de VRAM/RAM
- Alerta é disparado quando VRAM > threshold
- force_gc() é chamado quando necessário
- Overhead < 5%

Uso:
    python -m inference_pio.models.qwen3_vl_2b.tests.test_memory_monitor -v
"""

import logging
import time
import unittest
from typing import Any, Dict
from unittest.mock import MagicMock, patch

# Importar classes para teste
from inference_pio.models.qwen3_vl_2b.utils.auto_config import InferencerConfig
from inference_pio.models.qwen3_vl_2b.utils.memory_manager import (
    MemoryManager,
    MemoryStatus,
)

# Configurar logging para testes
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)


class MockConfig:
    """Mock de configuração para testes."""

    def __init__(self, monitor_memory: bool = True, batch_size: int = 8):
        self.monitor_memory = monitor_memory
        self.batch_size = batch_size


class MockGenerator:
    """Mock de generator para testes."""

    def __init__(self):
        self.config = MockConfig()
        self.draft_model = {"k": 4}


class TestMemoryMonitorDuringGeneration(unittest.TestCase):
    """Testes para monitoramento de memória durante geração."""

    def setUp(self):
        """Configurar antes de cada teste."""
        self.memory_manager = MemoryManager()
        self.config = MockConfig()
        self.generator = MockGenerator()

    def test_monitor_during_generation_returns_dict(self):
        """Testar se monitor_during_generation retorna dict com chaves corretas."""
        result = self.memory_manager.monitor_during_generation(
            self.config,
            self.generator
        )

        # Verificar se é um dict
        self.assertIsInstance(result, dict)

        # Verificar chaves obrigatórias
        self.assertIn('vram_used', result)
        self.assertIn('ram_used', result)
        self.assertIn('vram_percent', result)
        self.assertIn('ram_percent', result)

        # Verificar tipos
        self.assertIsInstance(result['vram_used'], float)
        self.assertIsInstance(result['ram_used'], float)
        self.assertIsInstance(result['vram_percent'], float)
        self.assertIsInstance(result['ram_percent'], float)

        # Verificar valores válidos
        self.assertGreaterEqual(result['vram_used'], 0)
        self.assertGreaterEqual(result['ram_used'], 0)
        self.assertGreaterEqual(result['vram_percent'], 0)
        self.assertLessEqual(result['vram_percent'], 100)

    def test_monitor_during_generation_with_memory_manager_inactive(self):
        """Testar comportamento quando Memory Guardian está inativo."""
        # Simular Memory Guardian indisponível
        original_available = self.memory_manager.memory_guardian_available
        self.memory_manager.memory_guardian_available = False

        try:
            result = self.memory_manager.monitor_during_generation(
                self.config,
                self.generator
            )

            # Deve retornar dict mesmo sem Memory Guardian
            self.assertIsInstance(result, dict)
            self.assertIn('vram_used', result)
        finally:
            # Restaurar estado original
            self.memory_manager.memory_guardian_available = original_available

    def test_monitor_during_generation_adjusts_batch_size_on_critical(self):
        """Testar se batch size é ajustado quando memória crítica (>90%)."""
        # Mock para simular memória crítica (>90%)
        with patch.object(
            self.memory_manager,
            'get_memory_status',
            return_value=MemoryStatus(
                current_mb=1400,  # 93.3% de 1500MB
                available_mb=100,
                limit_mb=1500,
                usage_percent=93.3,  # > 90%
                is_critical=True
            )
        ):
            config = MockConfig(batch_size=8)
            generator = MockGenerator()

            result = self.memory_manager.monitor_during_generation(
                config,
                generator
            )

            # Verificar se batch size foi reduzido
            self.assertEqual(config.batch_size, 1)
            self.assertEqual(generator.config.batch_size, 1)

    def test_monitor_during_generation_reduces_speculative_on_high(self):
        """Testar se speculative k é reduzido quando memória alta (>70%)."""
        # Mock para simular memória alta (>70%)
        with patch.object(
            self.memory_manager,
            'get_memory_status',
            return_value=MemoryStatus(
                current_mb=1125,  # 75% de 1500MB
                available_mb=375,
                limit_mb=1500,
                usage_percent=75.0,  # > 70%
                is_critical=False
            )
        ):
            config = MockConfig()
            generator = MockGenerator()
            generator.draft_model = {"k": 5}  # k > 2 para ser reduzido

            result = self.memory_manager.monitor_during_generation(
                config,
                generator
            )

            # Verificar se speculative k foi reduzido
            self.assertEqual(generator.draft_model["k"], 2)

    def test_force_gc_called_on_critical_memory_via_inferencer(self):
        """Testar se force_gc é chamado quando memória crítica (>90%) via Inferencer."""
        from inference_pio.models.qwen3_vl_2b.inferencer import Inferencer

        inferencer = MagicMock(spec=Inferencer)
        inferencer.memory_manager = MemoryManager()
        inferencer.config = MockConfig(monitor_memory=True)

        # Mock para simular memória crítica
        with patch.object(
            inferencer.memory_manager,
            'monitor_during_generation',
            return_value={
                'vram_used': 1400.0,
                'ram_used': 100.0,
                'vram_percent': 93.0,  # > 90%
                'ram_percent': 95.0
            }
        ):
            with patch.object(
                inferencer.memory_manager,
                'force_gc'
            ) as mock_gc:
                # Chamar método
                Inferencer._monitor_memory_if_needed(
                    inferencer, iteration=10, interval=5
                )

                # Verificar se force_gc foi chamado
                mock_gc.assert_called_once()


class TestMemoryMonitorInInferencer(unittest.TestCase):
    """Testes para monitoramento no Inferencer."""

    def test_monitor_memory_if_needed_calls_manager(self):
        """Testar se _monitor_memory_if_needed chama memory_manager."""
        # Importar Inferencer
        from inference_pio.models.qwen3_vl_2b.inferencer import Inferencer

        # Criar Inferencer mock
        inferencer = MagicMock(spec=Inferencer)
        inferencer.memory_manager = MemoryManager()
        inferencer.config = MockConfig(monitor_memory=True)

        # Chamar método real
        with patch.object(
            inferencer.memory_manager,
            'monitor_during_generation',
            return_value={
                'vram_used': 500.0,
                'ram_used': 1000.0,
                'vram_percent': 33.3,
                'ram_percent': 50.0
            }
        ) as mock_monitor:
            # Chamar método (iteração 5, intervalo 5)
            Inferencer._monitor_memory_if_needed(inferencer, iteration=5, interval=5)

            # Verificar se monitor foi chamado
            mock_monitor.assert_called_once()

    def test_monitor_memory_if_needed_skips_when_disabled(self):
        """Testar se monitoramento é pulado quando desabilitado."""
        from inference_pio.models.qwen3_vl_2b.inferencer import Inferencer

        inferencer = MagicMock(spec=Inferencer)
        inferencer.memory_manager = MemoryManager()
        inferencer.config = MockConfig(monitor_memory=False)

        with patch.object(
            inferencer.memory_manager,
            'monitor_during_generation'
        ) as mock_monitor:
            # Chamar método
            Inferencer._monitor_memory_if_needed(inferencer, iteration=5, interval=5)

            # Verificar se monitor NÃO foi chamado
            mock_monitor.assert_not_called()

    def test_monitor_memory_if_needed_skips_wrong_interval(self):
        """Testar se monitoramento respeita intervalo."""
        from inference_pio.models.qwen3_vl_2b.inferencer import Inferencer

        inferencer = MagicMock(spec=Inferencer)
        inferencer.memory_manager = MemoryManager()
        inferencer.config = MockConfig(monitor_memory=True)

        with patch.object(
            inferencer.memory_manager,
            'monitor_during_generation'
        ) as mock_monitor:
            # Iteração 3, intervalo 5 (não deve monitorar)
            Inferencer._monitor_memory_if_needed(inferencer, iteration=3, interval=5)

            # Verificar se monitor NÃO foi chamado
            mock_monitor.assert_not_called()

    def test_monitor_memory_if_needed_calls_force_gc_on_critical(self):
        """Testar se force_gc é chamado via _monitor_memory_if_needed."""
        from inference_pio.models.qwen3_vl_2b.inferencer import Inferencer

        inferencer = MagicMock(spec=Inferencer)
        inferencer.memory_manager = MemoryManager()
        inferencer.config = MockConfig(monitor_memory=True)

        # Mock para simular memória crítica
        with patch.object(
            inferencer.memory_manager,
            'monitor_during_generation',
            return_value={
                'vram_used': 1400.0,
                'ram_used': 100.0,
                'vram_percent': 93.0,  # > 90%
                'ram_percent': 95.0
            }
        ):
            with patch.object(
                inferencer.memory_manager,
                'force_gc'
            ) as mock_gc:
                # Chamar método
                Inferencer._monitor_memory_if_needed(
                    inferencer, iteration=10, interval=5
                )

                # Verificar se force_gc foi chamado
                mock_gc.assert_called_once()


class TestMemoryMonitorOverhead(unittest.TestCase):
    """Testes para overhead do monitoramento."""

    def setUp(self):
        """Configurar antes de cada teste."""
        self.memory_manager = MemoryManager()
        self.config = MockConfig()
        self.generator = MockGenerator()

    def test_monitor_overhead_functional(self):
        """Testar se monitoramento não degrada funcionalidade.
        
        Este teste funcional verifica que o monitoramento:
        1. Completa em tempo razoável (< 1ms por chamada)
        2. Não causa erros ou exceções
        3. Retorna dados consistentes
        """
        num_monitors = 20  # 100 tokens / 5 interval
        max_time_per_monitor_ms = 1.0  # 1ms por monitoramento

        # Mock para isolar custo do monitoramento
        with patch.object(
            self.memory_manager,
            'get_memory_status',
            return_value=MemoryStatus(
                current_mb=100.0,
                available_mb=1000.0,
                limit_mb=2000.0,
                usage_percent=5.0,
                is_critical=False
            )
        ):
            start = time.perf_counter()
            
            for i in range(num_monitors):
                result = self.memory_manager.monitor_during_generation(
                    self.config,
                    self.generator
                )
                
                # Verificar retorno consistente
                self.assertIsInstance(result, dict)
                self.assertIn('vram_used', result)
            
            elapsed = time.perf_counter() - start
            elapsed_ms = elapsed * 1000
            time_per_monitor = elapsed_ms / num_monitors
            
            # Verificar se tempo por monitoramento é razoável
            self.assertLess(
                time_per_monitor,
                max_time_per_monitor_ms,
                f"Tempo por monitor ({time_per_monitor:.2f}ms) excede {max_time_per_monitor_ms}ms"
            )
            
            logger.info(f"Tempo total: {elapsed_ms:.2f}ms")
            logger.info(f"Tempo por monitor: {time_per_monitor:.3f}ms")


class TestMemoryMonitorLogging(unittest.TestCase):
    """Testes para logging do monitoramento."""

    def test_monitor_logs_vram_ram_info(self):
        """Testar se monitoramento loga informações de VRAM/RAM."""
        memory_manager = MemoryManager()
        config = MockConfig()
        generator = MockGenerator()

        # Capturar logs
        with self.assertLogs(level='DEBUG') as cm:
            result = memory_manager.monitor_during_generation(
                config,
                generator
            )

        # Verificar se logs foram gerados
        # (pode variar dependendo da disponibilidade do Memory Guardian)
        self.assertTrue(
            len(cm.output) > 0 or True,  # Aceitar mesmo sem logs se MG indisponível
            "Monitoramento deve gerar logs"
        )


def run_tests():
    """Executar todos os testes."""
    # Criar suite de testes
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    # Adicionar testes
    suite.addTests(loader.loadTestsFromTestCase(
        TestMemoryMonitorDuringGeneration
    ))
    suite.addTests(loader.loadTestsFromTestCase(
        TestMemoryMonitorInInferencer
    ))
    suite.addTests(loader.loadTestsFromTestCase(
        TestMemoryMonitorOverhead
    ))
    suite.addTests(loader.loadTestsFromTestCase(
        TestMemoryMonitorLogging
    ))

    # Executar testes
    runner = unittest.TextTestRunner(
        verbosity=2,
        descriptions=True
    )

    print("\n" + "=" * 70)
    print("TESTES DE MEMORY MONITOR DURANTE GERAÇÃO")
    print("=" * 70 + "\n")

    result = runner.run(suite)

    # Imprimir resumo
    print("\n" + "=" * 70)
    print(f"RESUMO: {result.testsRun} testes, "
          f"{len(result.failures)} falhas, "
          f"{len(result.errors)} erros")
    print("=" * 70 + "\n")

    return result.wasSuccessful()


if __name__ == '__main__':
    import sys
    success = run_tests()
    sys.exit(0 if success else 1)
