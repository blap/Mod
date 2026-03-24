#!/usr/bin/env python3
"""
Testes unitários para MemoryManager.

Testa:
    - Integração com Memory Guardian (mock)
    - Fallback sem Memory Guardian
    - Cálculo de batch size adaptativo
    - Monitoramento de memória durante geração
    - Callbacks de eventos de memória
    
Usage:
    python -m unittest tests.unit.test_memory_manager -v
"""

from unittest.mock import Mock, patch
import unittest
import gc

from inference_pio.models.qwen3_vl_2b.utils.memory_manager import (
    MemoryManager,
    MemoryStatus,
)


class TestMemoryManagerInitialization(unittest.TestCase):
    """Testes de inicialização do MemoryManager."""

    def test_init_with_memory_guardian(self):
        """Testar inicialização com Memory Guardian disponível."""
        with patch(
            "inference_pio.models.qwen3_vl_2b.utils.memory_manager.MEMORY_GUARDIAN_AVAILABLE", True
        ):
            with patch(
                "inference_pio.models.qwen3_vl_2b.utils.memory_manager.initialize_memory_guardian"
            ):
                manager = MemoryManager()

                self.assertTrue(manager.memory_guardian_available)
                self.assertIsNone(manager._on_memory_critical)
                self.assertIsNone(manager._on_memory_high)
                self.assertIsNone(manager._on_memory_moderate)

    def test_init_without_memory_guardian(self):
        """Testar inicialização sem Memory Guardian."""
        with patch(
            "inference_pio.models.qwen3_vl_2b.utils.memory_manager.MEMORY_GUARDIAN_AVAILABLE", False
        ):
            manager = MemoryManager()

            self.assertFalse(manager.memory_guardian_available)


class TestGetMemoryLimit(unittest.TestCase):
    """Testes para get_memory_limit_mb()."""

    def test_get_memory_limit_with_guardian(self):
        """Testar obtenção de limite com Memory Guardian."""
        with patch(
            "inference_pio.models.qwen3_vl_2b.utils.memory_manager.MEMORY_GUARDIAN_AVAILABLE", True
        ):
            with patch(
                "inference_pio.models.qwen3_vl_2b.utils.memory_manager.initialize_memory_guardian"
            ):
                with patch(
                    "inference_pio.models.qwen3_vl_2b.utils.memory_manager.get_memory_limit_mb"
                ) as mock_get:
                    mock_get.return_value = 3072.0

                    manager = MemoryManager()
                    limit = manager.get_memory_limit_mb()

                    self.assertEqual(limit, 3072.0)
                    mock_get.assert_called_once()

    def test_get_memory_limit_without_guardian(self):
        """Testar obtenção de limite sem Memory Guardian (fallback)."""
        with patch(
            "inference_pio.models.qwen3_vl_2b.utils.memory_manager.MEMORY_GUARDIAN_AVAILABLE", False
        ):
            manager = MemoryManager()
            limit = manager.get_memory_limit_mb()

            # Fallback deve retornar 1500.0
            self.assertEqual(limit, 1500.0)

    def test_get_memory_limit_error_handling(self):
        """Testar tratamento de erro ao obter limite."""
        with patch(
            "inference_pio.models.qwen3_vl_2b.utils.memory_manager.MEMORY_GUARDIAN_AVAILABLE", True
        ):
            with patch(
                "inference_pio.models.qwen3_vl_2b.utils.memory_manager.initialize_memory_guardian"
            ):
                with patch(
                    "inference_pio.models.qwen3_vl_2b.utils.memory_manager.get_memory_limit_mb"
                ) as mock_get:
                    mock_get.side_effect = Exception("Erro simulado")

                    manager = MemoryManager()
                    limit = manager.get_memory_limit_mb()

                    # Deve retornar fallback em caso de erro
                    self.assertEqual(limit, 1500.0)


class TestCalculateAdaptiveBatchSize(unittest.TestCase):
    """Testes para calculate_adaptive_batch_size()."""

    def test_calculate_adaptive_batch_size_critical_memory(self):
        """Testar batch size com memória crítica (<10%)."""
        with patch(
            "inference_pio.models.qwen3_vl_2b.utils.memory_manager.MEMORY_GUARDIAN_AVAILABLE", False
        ):
            with patch.object(MemoryManager, "get_memory_limit_mb", return_value=1000.0):
                with patch(
                    "inference_pio.models.qwen3_vl_2b.utils.memory_manager.get_available_ram_mb"
                ) as mock_avail:
                    # 5% disponível (crítico)
                    mock_avail.return_value = 50.0

                    manager = MemoryManager()
                    batch_size = manager.calculate_adaptive_batch_size(base_size=16)

                    # Deve retornar 1 em memória crítica
                    self.assertEqual(batch_size, 1)

    def test_calculate_adaptive_batch_size_low_memory(self):
        """Testar batch size com memória baixa (<30%)."""
        with patch(
            "inference_pio.models.qwen3_vl_2b.utils.memory_manager.MEMORY_GUARDIAN_AVAILABLE", False
        ):
            with patch.object(MemoryManager, "get_memory_limit_mb", return_value=1000.0):
                with patch(
                    "inference_pio.models.qwen3_vl_2b.utils.memory_manager.get_available_ram_mb"
                ) as mock_avail:
                    # 20% disponível (baixo)
                    mock_avail.return_value = 200.0

                    manager = MemoryManager()
                    batch_size = manager.calculate_adaptive_batch_size(base_size=16)

                    # Deve retornar base / 4 = 4
                    self.assertEqual(batch_size, 4)

    def test_calculate_adaptive_batch_size_moderate_memory(self):
        """Testar batch size com memória moderada (<50%)."""
        with patch(
            "inference_pio.models.qwen3_vl_2b.utils.memory_manager.MEMORY_GUARDIAN_AVAILABLE", False
        ):
            with patch.object(MemoryManager, "get_memory_limit_mb", return_value=1000.0):
                with patch(
                    "inference_pio.models.qwen3_vl_2b.utils.memory_manager.get_available_ram_mb"
                ) as mock_avail:
                    # 40% disponível (moderado)
                    mock_avail.return_value = 400.0

                    manager = MemoryManager()
                    batch_size = manager.calculate_adaptive_batch_size(base_size=16)

                    # Deve retornar base / 2 = 8
                    self.assertEqual(batch_size, 8)

    def test_calculate_adaptive_batch_size_high_memory(self):
        """Testar batch size com memória suficiente (>=50%)."""
        with patch(
            "inference_pio.models.qwen3_vl_2b.utils.memory_manager.MEMORY_GUARDIAN_AVAILABLE", False
        ):
            with patch.object(MemoryManager, "get_memory_limit_mb", return_value=1000.0):
                with patch(
                    "inference_pio.models.qwen3_vl_2b.utils.memory_manager.get_available_ram_mb"
                ) as mock_avail:
                    # 60% disponível (suficiente)
                    mock_avail.return_value = 600.0

                    manager = MemoryManager()
                    batch_size = manager.calculate_adaptive_batch_size(base_size=16)

                    # Deve retornar batch size completo
                    self.assertEqual(batch_size, 16)

    def test_calculate_adaptive_batch_size_with_guardian(self):
        """Testar batch size com Memory Guardian."""
        with patch(
            "inference_pio.models.qwen3_vl_2b.utils.memory_manager.MEMORY_GUARDIAN_AVAILABLE", True
        ):
            with patch(
                "inference_pio.models.qwen3_vl_2b.utils.memory_manager.initialize_memory_guardian"
            ):
                with patch(
                    "inference_pio.models.qwen3_vl_2b.utils.memory_manager.get_adaptive_batch_size"
                ) as mock_batch:
                    mock_batch.return_value = 8

                    manager = MemoryManager()
                    batch_size = manager.calculate_adaptive_batch_size(base_size=16)

                    self.assertEqual(batch_size, 8)
                    mock_batch.assert_called_once()

    def test_calculate_adaptive_batch_size_minimum(self):
        """Testar que batch size nunca é menor que 1."""
        with patch(
            "inference_pio.models.qwen3_vl_2b.utils.memory_manager.MEMORY_GUARDIAN_AVAILABLE", False
        ):
            with patch.object(MemoryManager, "get_memory_limit_mb", return_value=1000.0):
                with patch(
                    "inference_pio.models.qwen3_vl_2b.utils.memory_manager.get_available_ram_mb"
                ) as mock_avail:
                    # 0% disponível (extremamente crítico)
                    mock_avail.return_value = 0.0

                    manager = MemoryManager()
                    batch_size = manager.calculate_adaptive_batch_size(base_size=16)

                    self.assertGreaterEqual(batch_size, 1)

    def test_calculate_adaptive_batch_size_custom_available(self):
        """Testar batch size com memória disponível customizada."""
        with patch(
            "inference_pio.models.qwen3_vl_2b.utils.memory_manager.MEMORY_GUARDIAN_AVAILABLE", False
        ):
            with patch.object(MemoryManager, "get_memory_limit_mb", return_value=1000.0):
                manager = MemoryManager()

                # Passar available_memory_mb explicitamente (25% = baixo)
                batch_size = manager.calculate_adaptive_batch_size(
                    base_size=16, available_memory_mb=250.0  # 25%
                )

                # Deve retornar base / 4 = 4
                self.assertEqual(batch_size, 4)


class TestMonitorDuringGeneration(unittest.TestCase):
    """Testes para monitor_during_generation()."""

    def _create_mock_config(self, batch_size: int = 16):
        """Criar mock de config."""
        config = Mock()
        config.batch_size = batch_size
        return config

    def _create_mock_generator(self, draft_k: int = 4):
        """Criar mock de generator."""
        generator = Mock()
        generator.config = Mock()
        generator.config.batch_size = 16
        generator.draft_model = {"k": draft_k}
        return generator

    def test_monitor_during_generation_reduces_batch(self):
        """Testar que monitoramento reduz batch size em memória crítica."""
        with patch(
            "inference_pio.models.qwen3_vl_2b.utils.memory_manager.MEMORY_GUARDIAN_AVAILABLE", True
        ):
            with patch(
                "inference_pio.models.qwen3_vl_2b.utils.memory_manager.initialize_memory_guardian"
            ):
                with patch.object(MemoryManager, "get_memory_status") as mock_status:
                    # Simular memória crítica (>90%)
                    mock_status.return_value = MemoryStatus(
                        current_mb=950.0,
                        available_mb=50.0,
                        limit_mb=1000.0,
                        usage_percent=95.0,
                        is_critical=True,
                    )

                    manager = MemoryManager()
                    config = self._create_mock_config(batch_size=16)
                    generator = self._create_mock_generator()

                    manager.monitor_during_generation(config, generator)

                    # Deve reduzir batch size para 1
                    self.assertEqual(config.batch_size, 1)
                    self.assertEqual(generator.config.batch_size, 1)

    def test_monitor_during_generation_reduces_speculative(self):
        """Testar que monitoramento reduz speculative decoding em memória alta."""
        with patch(
            "inference_pio.models.qwen3_vl_2b.utils.memory_manager.MEMORY_GUARDIAN_AVAILABLE", True
        ):
            with patch(
                "inference_pio.models.qwen3_vl_2b.utils.memory_manager.initialize_memory_guardian"
            ):
                with patch.object(MemoryManager, "get_memory_status") as mock_status:
                    # Simular memória alta (>70%, <90%)
                    mock_status.return_value = MemoryStatus(
                        current_mb=750.0,
                        available_mb=250.0,
                        limit_mb=1000.0,
                        usage_percent=75.0,
                        is_critical=False,
                    )

                    manager = MemoryManager()
                    config = self._create_mock_config(batch_size=16)
                    generator = self._create_mock_generator(draft_k=4)

                    manager.monitor_during_generation(config, generator)

                    # Deve reduzir speculative k para 2
                    self.assertEqual(generator.draft_model["k"], 2)
                    # Não deve alterar batch size
                    self.assertEqual(config.batch_size, 16)

    def test_monitor_during_generation_no_action_moderate(self):
        """Testar que monitoramento não altera nada em memória moderada."""
        with patch(
            "inference_pio.models.qwen3_vl_2b.utils.memory_manager.MEMORY_GUARDIAN_AVAILABLE", True
        ):
            with patch(
                "inference_pio.models.qwen3_vl_2b.utils.memory_manager.initialize_memory_guardian"
            ):
                with patch.object(MemoryManager, "get_memory_status") as mock_status:
                    # Simular memória moderada (>50%, <70%)
                    mock_status.return_value = MemoryStatus(
                        current_mb=600.0,
                        available_mb=400.0,
                        limit_mb=1000.0,
                        usage_percent=60.0,
                        is_critical=False,
                    )

                    manager = MemoryManager()
                    config = self._create_mock_config(batch_size=16)
                    generator = self._create_mock_generator(draft_k=4)

                    manager.monitor_during_generation(config, generator)

                    # Não deve alterar nada
                    self.assertEqual(config.batch_size, 16)
                    self.assertEqual(generator.draft_model["k"], 4)

    def test_monitor_during_generation_without_guardian(self):
        """Testar monitoramento sem Memory Guardian."""
        with patch(
            "inference_pio.models.qwen3_vl_2b.utils.memory_manager.MEMORY_GUARDIAN_AVAILABLE", False
        ):
            manager = MemoryManager()
            config = self._create_mock_config(batch_size=16)
            generator = self._create_mock_generator()

            # Não deve lançar erro, apenas skipar
            manager.monitor_during_generation(config, generator)

    def test_monitor_during_generation_error_handling(self):
        """Testar tratamento de erro durante monitoramento."""
        with patch(
            "inference_pio.models.qwen3_vl_2b.utils.memory_manager.MEMORY_GUARDIAN_AVAILABLE", True
        ):
            with patch(
                "inference_pio.models.qwen3_vl_2b.utils.memory_manager.initialize_memory_guardian"
            ):
                with patch.object(MemoryManager, "get_memory_status") as mock_status:
                    mock_status.side_effect = Exception("Erro simulado")

                    manager = MemoryManager()
                    config = self._create_mock_config()
                    generator = self._create_mock_generator()

                    # Não deve lançar erro
                    manager.monitor_during_generation(config, generator)


class TestMemoryStatus(unittest.TestCase):
    """Testes para get_memory_status()."""

    def test_get_memory_status_success(self):
        """Testar obtenção de status de memória."""
        with patch(
            "inference_pio.models.qwen3_vl_2b.utils.memory_manager.MEMORY_GUARDIAN_AVAILABLE", True
        ):
            with patch(
                "inference_pio.models.qwen3_vl_2b.utils.memory_manager.initialize_memory_guardian"
            ):
                with patch(
                    "inference_pio.models.qwen3_vl_2b.utils.memory_manager.get_memory_mb"
                ) as mock_current:
                    with patch(
                        "inference_pio.models.qwen3_vl_2b.utils.memory_manager.get_available_ram_mb"
                    ) as mock_avail:
                        with patch.object(
                            MemoryManager, "get_memory_limit_mb", return_value=1000.0
                        ):
                            mock_current.return_value = 500.0
                            mock_avail.return_value = 500.0

                            manager = MemoryManager()
                            status = manager.get_memory_status()

                            self.assertEqual(status.current_mb, 500.0)
                            self.assertEqual(status.available_mb, 500.0)
                            self.assertEqual(status.limit_mb, 1000.0)
                            self.assertEqual(status.usage_percent, 50.0)
                            self.assertFalse(status.is_critical)

    def test_get_memory_status_critical(self):
        """Testar status crítico (>90%)."""
        with patch(
            "inference_pio.models.qwen3_vl_2b.utils.memory_manager.MEMORY_GUARDIAN_AVAILABLE", True
        ):
            with patch(
                "inference_pio.models.qwen3_vl_2b.utils.memory_manager.initialize_memory_guardian"
            ):
                with patch(
                    "inference_pio.models.qwen3_vl_2b.utils.memory_manager.get_memory_mb"
                ) as mock_current:
                    with patch(
                        "inference_pio.models.qwen3_vl_2b.utils.memory_manager.get_available_ram_mb"
                    ) as mock_avail:
                        with patch.object(
                            MemoryManager, "get_memory_limit_mb", return_value=1000.0
                        ):
                            mock_current.return_value = 950.0
                            mock_avail.return_value = 50.0

                            manager = MemoryManager()
                            status = manager.get_memory_status()

                            self.assertEqual(status.usage_percent, 95.0)
                            self.assertTrue(status.is_critical)


class TestCallbacks(unittest.TestCase):
    """Testes para callbacks de memória."""

    def _create_mock_config(self, batch_size: int = 16):
        """Criar mock de config."""
        config = Mock()
        config.batch_size = batch_size
        return config

    def _create_mock_generator(self, draft_k: int = 4):
        """Criar mock de generator."""
        generator = Mock()
        generator.config = Mock()
        generator.config.batch_size = 16
        generator.draft_model = {"k": draft_k}
        return generator

    def test_set_callbacks(self):
        """Testar configuração de callbacks."""
        with patch(
            "inference_pio.models.qwen3_vl_2b.utils.memory_manager.MEMORY_GUARDIAN_AVAILABLE", True
        ):
            with patch(
                "inference_pio.models.qwen3_vl_2b.utils.memory_manager.initialize_memory_guardian"
            ):
                manager = MemoryManager()

                on_critical = Mock()
                on_high = Mock()
                on_moderate = Mock()

                manager.set_callbacks(
                    on_critical=on_critical, on_high=on_high, on_moderate=on_moderate
                )

                self.assertIs(manager._on_memory_critical, on_critical)
                self.assertIs(manager._on_memory_high, on_high)
                self.assertIs(manager._on_memory_moderate, on_moderate)

    def test_callback_triggered_on_critical(self):
        """Testar que callback é acionado em memória crítica."""
        with patch(
            "inference_pio.models.qwen3_vl_2b.utils.memory_manager.MEMORY_GUARDIAN_AVAILABLE", True
        ):
            with patch(
                "inference_pio.models.qwen3_vl_2b.utils.memory_manager.initialize_memory_guardian"
            ):
                with patch.object(MemoryManager, "get_memory_status") as mock_status:
                    mock_status.return_value = MemoryStatus(
                        current_mb=950.0,
                        available_mb=50.0,
                        limit_mb=1000.0,
                        usage_percent=95.0,
                        is_critical=True,
                    )

                    manager = MemoryManager()
                    on_critical = Mock()
                    manager.set_callbacks(on_critical=on_critical)

                    config = self._create_mock_config()
                    generator = self._create_mock_generator()

                    manager.monitor_during_generation(config, generator)

                    on_critical.assert_called_once()
                    # Verificar que o argumento é MemoryStatus
                    call_args = on_critical.call_args[0][0]
                    self.assertIsInstance(call_args, MemoryStatus)
                    self.assertEqual(call_args.usage_percent, 95.0)


class TestForceGC(unittest.TestCase):
    """Testes para force_gc()."""

    def test_force_gc_success(self):
        """Testar garbage collection forçado."""
        with patch(
            "inference_pio.models.qwen3_vl_2b.utils.memory_manager.MEMORY_GUARDIAN_AVAILABLE", False
        ):
            with patch("gc.collect") as mock_gc:
                manager = MemoryManager()
                manager.force_gc()

                mock_gc.assert_called_once()

    def test_force_gc_error_handling(self):
        """Testar tratamento de erro no GC."""
        with patch(
            "inference_pio.models.qwen3_vl_2b.utils.memory_manager.MEMORY_GUARDIAN_AVAILABLE", False
        ):
            with patch("gc.collect") as mock_gc:
                mock_gc.side_effect = Exception("Erro simulado")

                manager = MemoryManager()
                # Não deve lançar erro
                manager.force_gc()


class TestIsAllocationSafe(unittest.TestCase):
    """Testes para is_allocation_safe()."""

    def test_is_allocation_safe_enough_memory(self):
        """Testar alocação segura com memória suficiente."""
        with patch(
            "inference_pio.models.qwen3_vl_2b.utils.memory_manager.MEMORY_GUARDIAN_AVAILABLE", False
        ):
            with patch.object(MemoryManager, "get_memory_status") as mock_status:
                mock_status.return_value = MemoryStatus(
                    current_mb=500.0,
                    available_mb=500.0,
                    limit_mb=1000.0,
                    usage_percent=50.0,
                    is_critical=False,
                )

                manager = MemoryManager()

                # 100MB deve ser seguro com 500MB disponível (com margem)
                is_safe = manager.is_allocation_safe(100 * 1024 * 1024)
                self.assertTrue(is_safe)

    def test_is_allocation_safe_not_enough_memory(self):
        """Testar alocação insegura com memória insuficiente."""
        with patch(
            "inference_pio.models.qwen3_vl_2b.utils.memory_manager.MEMORY_GUARDIAN_AVAILABLE", False
        ):
            with patch.object(MemoryManager, "get_memory_status") as mock_status:
                mock_status.return_value = MemoryStatus(
                    current_mb=900.0,
                    available_mb=100.0,
                    limit_mb=1000.0,
                    usage_percent=90.0,
                    is_critical=True,
                )

                manager = MemoryManager()

                # 500MB não deve ser seguro com apenas 100MB disponível
                is_safe = manager.is_allocation_safe(500 * 1024 * 1024)
                self.assertFalse(is_safe)


class TestHelperMethods(unittest.TestCase):
    """Testes para métodos auxiliares."""

    def test_check_memory_guardian_true(self):
        """Testar _check_memory_guardian quando disponível."""
        with patch(
            "inference_pio.models.qwen3_vl_2b.utils.memory_manager.MEMORY_GUARDIAN_AVAILABLE", True
        ):
            manager = MemoryManager()
            result = manager._check_memory_guardian()
            self.assertTrue(result)

    def test_check_memory_guardian_false(self):
        """Testar _check_memory_guardian quando indisponível."""
        with patch(
            "inference_pio.models.qwen3_vl_2b.utils.memory_manager.MEMORY_GUARDIAN_AVAILABLE", False
        ):
            manager = MemoryManager()
            result = manager._check_memory_guardian()
            self.assertFalse(result)

    def test_get_available_ram_mb_success(self):
        """Testar _get_available_ram_mb com sucesso."""
        with patch(
            "inference_pio.models.qwen3_vl_2b.utils.memory_manager.MEMORY_GUARDIAN_AVAILABLE", True
        ):
            with patch(
                "inference_pio.models.qwen3_vl_2b.utils.memory_manager.initialize_memory_guardian"
            ):
                with patch(
                    "inference_pio.models.qwen3_vl_2b.utils.memory_manager.get_available_ram_mb"
                ) as mock_get:
                    mock_get.return_value = 2048.0

                    manager = MemoryManager()
                    result = manager._get_available_ram_mb()

                    self.assertEqual(result, 2048.0)
                    mock_get.assert_called_once()

    def test_get_available_ram_mb_error(self):
        """Testar _get_available_ram_mb com erro."""
        with patch(
            "inference_pio.models.qwen3_vl_2b.utils.memory_manager.MEMORY_GUARDIAN_AVAILABLE", True
        ):
            with patch(
                "inference_pio.models.qwen3_vl_2b.utils.memory_manager.initialize_memory_guardian"
            ):
                with patch(
                    "inference_pio.models.qwen3_vl_2b.utils.memory_manager.get_available_ram_mb"
                ) as mock_get:
                    mock_get.side_effect = Exception("Erro simulado")

                    manager = MemoryManager()
                    result = manager._get_available_ram_mb()

                    # Deve retornar 0.0 em caso de erro
                    self.assertEqual(result, 0.0)


class TestMemoryStatusDataclass(unittest.TestCase):
    """Testes para dataclass MemoryStatus."""

    def test_memory_status_creation(self):
        """Testar criação de MemoryStatus."""
        status = MemoryStatus(
            current_mb=500.0,
            available_mb=500.0,
            limit_mb=1000.0,
            usage_percent=50.0,
            is_critical=False,
        )

        self.assertEqual(status.current_mb, 500.0)
        self.assertEqual(status.available_mb, 500.0)
        self.assertEqual(status.limit_mb, 1000.0)
        self.assertEqual(status.usage_percent, 50.0)
        self.assertFalse(status.is_critical)

    def test_memory_status_repr(self):
        """Testar representação de MemoryStatus."""
        status = MemoryStatus(
            current_mb=500.0,
            available_mb=500.0,
            limit_mb=1000.0,
            usage_percent=50.0,
            is_critical=False,
        )

        # Dataclass deve ter repr automático
        repr_str = repr(status)
        self.assertIn("MemoryStatus", repr_str)
        self.assertIn("500.0", repr_str)


if __name__ == "__main__":
    unittest.main()
