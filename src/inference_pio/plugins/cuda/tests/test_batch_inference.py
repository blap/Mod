"""
Testes para Batch Inference CUDA

Testa:
- BatchInferenceConfig
- BatchData
- BatchInferenceEngine
- BatchInferenceWrapper
- Funções de conveniência
"""

import unittest
from typing import List

from src.inference_pio.plugins.cuda.batch_inference import (
    BatchInferenceConfig,
    BatchData,
    BatchInferenceEngine,
    BatchInferenceWrapper,
    create_batch_inference_engine,
    infer_sequences,
)


# =============================================================================
# TESTES: BatchInferenceConfig
# =============================================================================


class TestBatchInferenceConfig(unittest.TestCase):
    """Testes para configuração de batch inference."""

    def test_default_config(self):
        """Testa configuração com valores default."""
        config = BatchInferenceConfig()

        self.assertEqual(config.batch_size, 4)
        self.assertEqual(config.num_streams, 4)
        self.assertTrue(config.enable_memory_pool)
        self.assertTrue(config.enable_async_prefetch)
        self.assertTrue(config.enable_multi_stream_pipeline)
        self.assertEqual(config.layer_buffer_size_mb, 16)
        self.assertEqual(config.max_prefetch_size_mb, 32)

    def test_custom_config(self):
        """Testa configuração customizada."""
        config = BatchInferenceConfig(
            batch_size=8,
            num_streams=8,
            enable_memory_pool=False,
            enable_async_prefetch=False,
            enable_multi_stream_pipeline=False,
            layer_buffer_size_mb=32,
            max_prefetch_size_mb=64,
        )

        self.assertEqual(config.batch_size, 8)
        self.assertEqual(config.num_streams, 8)
        self.assertFalse(config.enable_memory_pool)
        self.assertFalse(config.enable_async_prefetch)
        self.assertFalse(config.enable_multi_stream_pipeline)
        self.assertEqual(config.layer_buffer_size_mb, 32)
        self.assertEqual(config.max_prefetch_size_mb, 64)

    def test_batch_size_validation(self):
        """Testa validação de batch_size."""
        # Batch size 1 deve funcionar
        config = BatchInferenceConfig(batch_size=1)
        self.assertEqual(config.batch_size, 1)

        # Batch size grande deve funcionar
        config = BatchInferenceConfig(batch_size=64)
        self.assertEqual(config.batch_size, 64)


# =============================================================================
# TESTES: BatchData
# =============================================================================


class TestBatchData(unittest.TestCase):
    """Testes para estrutura de dados de batch."""

    def test_create_batch(self):
        """Testa criação de batch."""
        batch = BatchData(batch_size=4)

        assert batch.batch_size == 4
        assert len(batch.sequences) == 4
        assert all(seq == [] for seq in batch.sequences)
        assert batch.is_empty() is True

    def test_add_sequence(self):
        """Testa adicionar sequência ao batch."""
        batch = BatchData(batch_size=4)
        sequence = [1.0, 2.0, 3.0, 4.0]

        batch.add_sequence(0, sequence)

        assert batch.get_sequence(0) == sequence
        assert batch.sequence_lengths[0] == 4
        assert batch.is_empty() is False

    def test_add_sequence_with_mask(self):
        """Testa adicionar sequência com máscara."""
        batch = BatchData(batch_size=2)
        sequence = [1.0, 2.0, 3.0]
        mask = [1.0, 1.0, 0.0]

        batch.add_sequence(0, sequence, mask=mask)

        assert batch.attention_masks[0] == mask
        assert batch.position_ids[0] == [0, 1, 2]

    def test_add_sequence_with_positions(self):
        """Testa adicionar sequência com posições customizadas."""
        batch = BatchData(batch_size=2)
        sequence = [1.0, 2.0, 3.0]
        positions = [10, 11, 12]

        batch.add_sequence(0, sequence, positions=positions)

        assert batch.position_ids[0] == positions

    def test_add_sequence_invalid_index(self):
        """Testa adicionar sequência com índice inválido."""
        batch = BatchData(batch_size=2)
        sequence = [1.0, 2.0]

        # Índice negativo
        batch.add_sequence(-1, sequence)
        assert batch.get_sequence(-1) is None

        # Índice >= batch_size
        batch.add_sequence(5, sequence)
        assert batch.get_sequence(5) is None

    def test_get_max_length(self):
        """Testa obter comprimento máximo."""
        batch = BatchData(batch_size=3)
        batch.add_sequence(0, [1.0, 2.0])
        batch.add_sequence(1, [1.0, 2.0, 3.0, 4.0])
        batch.add_sequence(2, [1.0])

        assert batch.get_max_length() == 4

    def test_get_total_tokens(self):
        """Testa obter total de tokens."""
        batch = BatchData(batch_size=3)
        batch.add_sequence(0, [1.0, 2.0])
        batch.add_sequence(1, [1.0, 2.0, 3.0])
        batch.add_sequence(2, [1.0, 2.0, 3.0, 4.0])

        assert batch.get_total_tokens() == 9

    def test_clear_batch(self):
        """Testa limpar batch."""
        batch = BatchData(batch_size=2)
        batch.add_sequence(0, [1.0, 2.0])
        batch.add_sequence(1, [3.0, 4.0])

        batch.clear()

        assert batch.is_empty() is True
        assert batch.get_total_tokens() == 0

    def test_multiple_sequences(self):
        """Testa adicionar múltiplas sequências."""
        batch = BatchData(batch_size=4)

        for i in range(4):
            batch.add_sequence(i, [float(i)] * (i + 1))

        assert batch.get_sequence(0) == [0.0]
        assert batch.get_sequence(1) == [1.0, 1.0]
        assert batch.get_sequence(2) == [2.0, 2.0, 2.0]
        assert batch.get_sequence(3) == [3.0, 3.0, 3.0, 3.0]


# =============================================================================
# TESTES: BatchInferenceEngine
# =============================================================================


class TestBatchInferenceEngine(unittest.TestCase):
    """Testes para engine de batch inference."""

    def test_create_engine_default(self):
        """Testa criação com configuração default."""
        engine = BatchInferenceEngine()

        assert engine._initialized is True
        assert engine.config.batch_size == 4
        assert engine.config.num_streams == 4

    def test_create_engine_custom(self):
        """Testa criação com configuração customizada."""
        config = BatchInferenceConfig(batch_size=8, num_streams=8)
        engine = BatchInferenceEngine(config)

        assert engine.config.batch_size == 8
        assert engine.config.num_streams == 8

    def test_prepare_batch(self):
        """Testa preparação de batch."""
        engine = BatchInferenceEngine()
        sequences = [
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
        ]

        batch = engine.prepare_batch(sequences)

        assert batch.batch_size == 2
        assert batch.get_sequence(0) == [1.0, 2.0, 3.0]
        assert batch.get_sequence(1) == [4.0, 5.0, 6.0]

    def test_prepare_batch_exceeds_max(self):
        """Testa preparação de batch excedendo tamanho máximo."""
        config = BatchInferenceConfig(batch_size=2)
        engine = BatchInferenceEngine(config)
        sequences = [
            [1.0, 2.0],
            [3.0, 4.0],
            [5.0, 6.0],  # Deve ser ignorado
            [7.0, 8.0],  # Deve ser ignorado
        ]

        batch = engine.prepare_batch(sequences)

        assert batch.batch_size == 2
        assert batch.get_sequence(0) == [1.0, 2.0]
        assert batch.get_sequence(1) == [3.0, 4.0]

    def test_infer_batch_empty(self):
        """Testa inferência com batch vazio."""
        engine = BatchInferenceEngine()
        batch = BatchData(batch_size=2)

        outputs = engine.infer_batch(batch)

        assert len(outputs) == 2
        assert all(out == [] for out in outputs)

    def test_infer_batch_single_sequence(self):
        """Testa inferência com única sequência."""
        engine = BatchInferenceEngine()
        batch = BatchData(batch_size=1)
        batch.add_sequence(0, [1.0, 2.0, 3.0])

        outputs = engine.infer_batch(batch)

        # Fallback: identidade
        assert len(outputs) == 1
        assert outputs[0] == [1.0, 2.0, 3.0]

    def test_infer_batch_multiple_sequences(self):
        """Testa inferência com múltiplas sequências."""
        engine = BatchInferenceEngine()
        batch = BatchData(batch_size=3)
        batch.add_sequence(0, [1.0, 2.0])
        batch.add_sequence(1, [3.0, 4.0, 5.0])
        batch.add_sequence(2, [6.0])

        outputs = engine.infer_batch(batch)

        assert len(outputs) == 3
        # Fallback: identidade
        assert outputs[0] == [1.0, 2.0]
        assert outputs[1] == [3.0, 4.0, 5.0]
        assert outputs[2] == [6.0]

    def test_get_stats(self):
        """Testa obtenção de estatísticas."""
        engine = BatchInferenceEngine()
        batch = BatchData(batch_size=2)
        batch.add_sequence(0, [1.0, 2.0])
        batch.add_sequence(1, [3.0, 4.0])

        engine.infer_batch(batch)
        stats = engine.get_stats()

        assert stats["batches_processed"] == 1
        assert stats["total_sequences"] == 2
        assert stats["total_tokens"] == 4
        assert "avg_inference_time_ms" in stats

    def test_reset_stats(self):
        """Testa reset de estatísticas."""
        engine = BatchInferenceEngine()
        batch = BatchData(batch_size=1)
        batch.add_sequence(0, [1.0])

        engine.infer_batch(batch)
        engine.reset_stats()
        stats = engine.get_stats()

        assert stats["batches_processed"] == 0
        assert stats["total_sequences"] == 0
        assert stats["total_tokens"] == 0
        assert stats["avg_inference_time_ms"] == 0.0

    def test_destroy_engine(self):
        """Testa destruição do engine."""
        engine = BatchInferenceEngine()
        engine.destroy()

        assert engine._initialized is False
        assert engine.stream_manager is None
        assert engine.memory_pool is None
        assert engine.pipeline is None

    def test_double_destroy(self):
        """Testa destruição dupla (deve ser seguro)."""
        engine = BatchInferenceEngine()
        engine.destroy()
        engine.destroy()  # Não deve levantar exceção

    def test_infer_after_destroy(self):
        """Testa inferência após destruição."""
        engine = BatchInferenceEngine()
        engine.destroy()

        batch = BatchData(batch_size=1)
        batch.add_sequence(0, [1.0, 2.0])

        outputs = engine.infer_batch(batch)

        # Deve retornar vazio ou fallback
        assert len(outputs) == 1


# =============================================================================
# TESTES: BatchInferenceWrapper
# =============================================================================


class TestBatchInferenceWrapper(unittest.TestCase):
    """Testes para wrapper C API."""

    def test_create_wrapper(self):
        """Testa criação de wrapper."""
        wrapper = BatchInferenceWrapper()

        assert wrapper._initialized is False
        assert wrapper.engine is None

    def test_initialize_wrapper(self):
        """Testa inicialização de wrapper."""
        wrapper = BatchInferenceWrapper()
        result = wrapper.initialize(batch_size=4, num_streams=4)

        assert result == 0
        assert wrapper._initialized is True
        assert wrapper.engine is not None

    def test_initialize_already_initialized(self):
        """Testa inicialização dupla."""
        wrapper = BatchInferenceWrapper()
        wrapper.initialize()

        # Deve retornar 0 e não levantar exceção
        result = wrapper.initialize()
        assert result == 0

    def test_process_batch(self):
        """Testa processamento de batch."""
        wrapper = BatchInferenceWrapper()
        wrapper.initialize(batch_size=2)

        sequences = [
            [1.0, 2.0, 3.0],
            [4.0, 5.0],
        ]

        outputs = wrapper.process_batch(sequences)

        assert len(outputs) == 2
        # Fallback: identidade
        assert outputs[0] == [1.0, 2.0, 3.0]
        assert outputs[1] == [4.0, 5.0]

    def test_process_batch_not_initialized(self):
        """Testa processamento sem inicialização."""
        wrapper = BatchInferenceWrapper()
        sequences = [[1.0, 2.0]]

        outputs = wrapper.process_batch(sequences)

        # Deve retornar input como fallback
        assert outputs == sequences

    def test_get_stats_wrapper(self):
        """Testa estatísticas no wrapper."""
        wrapper = BatchInferenceWrapper()
        wrapper.initialize()

        stats = wrapper.get_stats()

        assert isinstance(stats, dict)

    def test_get_stats_not_initialized(self):
        """Testa estatísticas sem inicialização."""
        wrapper = BatchInferenceWrapper()
        stats = wrapper.get_stats()

        assert stats == {}

    def test_destroy_wrapper(self):
        """Testa destruição de wrapper."""
        wrapper = BatchInferenceWrapper()
        wrapper.initialize()
        wrapper.destroy()

        assert wrapper._initialized is False
        assert wrapper.engine is None


# =============================================================================
# TESTES: Funções de Conveniência
# =============================================================================


class TestConvenienceFunctions(unittest.TestCase):
    """Testes para funções de conveniência."""

    def test_create_batch_inference_engine(self):
        """Testa criação de engine via função de conveniência."""
        engine = create_batch_inference_engine(
            batch_size=8,
            num_streams=8,
            enable_optimizations=True,
        )

        assert engine.config.batch_size == 8
        assert engine.config.num_streams == 8
        assert engine.config.enable_memory_pool is True

    def test_infer_sequences(self):
        """Testa função de inferência direta."""
        sequences = [
            [1.0, 2.0, 3.0],
            [4.0, 5.0],
            [6.0],
        ]

        outputs = infer_sequences(sequences, batch_size=4)

        assert len(outputs) == 3
        # Fallback: identidade
        assert outputs[0] == [1.0, 2.0, 3.0]
        assert outputs[1] == [4.0, 5.0]
        assert outputs[2] == [6.0]

    def test_infer_sequences_empty(self):
        """Testa inferência com lista vazia."""
        outputs = infer_sequences([])

        assert outputs == []

    def test_infer_sequences_single(self):
        """Testa inferência com única sequência."""
        sequences = [[1.0, 2.0, 3.0]]
        outputs = infer_sequences(sequences, batch_size=1)

        assert len(outputs) == 1
        assert outputs[0] == [1.0, 2.0, 3.0]


# =============================================================================
# TESTES: Integração de Componentes
# =============================================================================


class TestIntegration(unittest.TestCase):
    """Testes de integração entre componentes."""

    def test_full_batch_workflow(self):
        """Testa workflow completo de batch inference."""
        # Configurar
        config = BatchInferenceConfig(batch_size=4, num_streams=4)
        engine = BatchInferenceEngine(config)

        # Preparar batch
        sequences = [
            [float(i) for i in range(10)],
            [float(i) for i in range(10, 20)],
            [float(i) for i in range(20, 30)],
        ]
        batch = engine.prepare_batch(sequences)

        # Executar inferência
        outputs = engine.infer_batch(batch)

        # Validar
        assert len(outputs) == 3
        assert all(len(out) > 0 for out in outputs)

        # Verificar estatísticas
        stats = engine.get_stats()
        assert stats["batches_processed"] == 1
        assert stats["total_sequences"] == 3
        assert stats["total_tokens"] == 30

        # Limpar
        engine.destroy()

    def test_multiple_batches_sequential(self):
        """Testa múltiplos batches em sequência."""
        engine = BatchInferenceEngine()

        for batch_idx in range(3):
            batch = BatchData(batch_size=2)
            batch.add_sequence(0, [float(batch_idx)] * 5)
            batch.add_sequence(1, [float(batch_idx + 1)] * 5)

            outputs = engine.infer_batch(batch)

            assert len(outputs) == 2

        stats = engine.get_stats()
        assert stats["batches_processed"] == 3
        assert stats["total_sequences"] == 6

    def test_batch_with_varying_lengths(self):
        """Testa batch com sequências de comprimentos variados."""
        engine = BatchInferenceEngine()
        batch = BatchData(batch_size=4)

        # Sequências de tamanhos muito diferentes
        batch.add_sequence(0, [1.0])  # 1 token
        batch.add_sequence(1, [1.0] * 100)  # 100 tokens
        batch.add_sequence(2, [1.0] * 10)  # 10 tokens
        batch.add_sequence(3, [1.0] * 50)  # 50 tokens

        outputs = engine.infer_batch(batch)

        assert len(outputs) == 4
        assert len(outputs[0]) == 1
        assert len(outputs[1]) == 100
        assert len(outputs[2]) == 10
        assert len(outputs[3]) == 50


# =============================================================================
# TESTES: Edge Cases
# =============================================================================


class TestEdgeCases(unittest.TestCase):
    """Testes para casos extremos."""

    def test_batch_size_one(self):
        """Testa batch com tamanho 1."""
        config = BatchInferenceConfig(batch_size=1)
        engine = BatchInferenceEngine(config)
        batch = BatchData(batch_size=1)
        batch.add_sequence(0, [1.0, 2.0, 3.0])

        outputs = engine.infer_batch(batch)

        assert len(outputs) == 1

    def test_very_large_batch(self):
        """Testa batch muito grande (stress test)."""
        config = BatchInferenceConfig(batch_size=64)
        engine = BatchInferenceEngine(config)
        batch = BatchData(batch_size=64)

        for i in range(64):
            batch.add_sequence(i, [float(i)] * 10)

        outputs = engine.infer_batch(batch)

        assert len(outputs) == 64

    def test_very_long_sequence(self):
        """Testa sequência muito longa."""
        engine = BatchInferenceEngine()
        batch = BatchData(batch_size=1)
        batch.add_sequence(0, [1.0] * 10000)  # 10k tokens

        outputs = engine.infer_batch(batch)

        assert len(outputs[0]) == 10000

    def test_empty_sequences_in_batch(self):
        """Testa batch com sequências vazias."""
        engine = BatchInferenceEngine()
        batch = BatchData(batch_size=3)
        batch.add_sequence(0, [])
        batch.add_sequence(1, [1.0, 2.0])
        batch.add_sequence(2, [])

        outputs = engine.infer_batch(batch)

        assert len(outputs) == 3
        assert outputs[0] == []
        assert outputs[1] == [1.0, 2.0]
        assert outputs[2] == []

    def test_negative_values(self):
        """Testa sequências com valores negativos."""
        engine = BatchInferenceEngine()
        batch = BatchData(batch_size=1)
        batch.add_sequence(0, [-1.0, -2.0, -3.0])

        outputs = engine.infer_batch(batch)

        assert outputs[0] == [-1.0, -2.0, -3.0]

    def test_floating_point_precision(self):
        """Testa precisão de ponto flutuante."""
        engine = BatchInferenceEngine()
        batch = BatchData(batch_size=1)
        sequence = [1.123456789, 2.987654321, 3.14159265359]
        batch.add_sequence(0, sequence)

        outputs = engine.infer_batch(batch)

        assert outputs[0] == sequence


# =============================================================================
# EXECUTAR TESTES
# =============================================================================


if __name__ == "__main__":
    unittest.main()
