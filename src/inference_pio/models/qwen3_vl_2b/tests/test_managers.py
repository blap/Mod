"""
Testes Unitários para Managers do Qwen3-VL-2B

Testa os gerenciadores:
- KV Cache Manager
- Token Cache Manager
"""

import unittest
from inference_pio.core.engine.backend import Tensor


class TestKVCacheManager(unittest.TestCase):
    """Testes para KV Cache Manager."""

    def test_kv_cache_init(self):
        """Testar inicialização do KV Cache."""
        from inference_pio.models.qwen3_vl_2b.managers import KVCacheManager

        cache_mgr = KVCacheManager(
            max_batch=1,
            max_seq=512,
            num_heads=16,
            num_kv_heads=8,
            head_dim=128,
            device="cpu",
        )

        self.assertEqual(cache_mgr.max_batch, 1)
        self.assertEqual(cache_mgr.max_seq, 512)
        self.assertEqual(cache_mgr.num_heads, 16)
        self.assertEqual(cache_mgr.num_kv_heads, 8)
        self.assertEqual(cache_mgr.head_dim, 128)
        self.assertEqual(cache_mgr.seq_len, 0)

    def test_kv_cache_init_cache(self):
        """Testar inicialização do cache."""
        from inference_pio.models.qwen3_vl_2b.managers import KVCacheManager

        cache_mgr = KVCacheManager(
            max_batch=1,
            max_seq=512,
            num_heads=16,
            num_kv_heads=8,
            head_dim=128,
            device="cpu",
        )

        cache_mgr.init_cache()

        self.assertIsNotNone(cache_mgr.k_cache)
        self.assertIsNotNone(cache_mgr.v_cache)
        self.assertEqual(cache_mgr.seq_len, 0)

    def test_kv_cache_update(self):
        """Testar atualização do cache."""
        from inference_pio.models.qwen3_vl_2b.managers import KVCacheManager

        cache_mgr = KVCacheManager(
            max_batch=1,
            max_seq=512,
            num_heads=16,
            num_kv_heads=8,
            head_dim=128,
            device="cpu",
        )

        cache_mgr.init_cache()

        # Create dummy K/V tensors [batch=1, seq_len=4, num_kv_heads=8, head_dim=128]
        B, S, KV_H, D = 1, 4, 8, 128
        k = Tensor([B, S, KV_H, D])
        k.load([0.1] * (B * S * KV_H * D))
        v = Tensor([B, S, KV_H, D])
        v.load([0.2] * (B * S * KV_H * D))

        # Update cache
        cache_mgr.update(k, v, start_pos=0)

        self.assertEqual(cache_mgr.seq_len, 4)

    def test_kv_cache_get(self):
        """Testar obtenção do cache."""
        from inference_pio.models.qwen3_vl_2b.managers import KVCacheManager

        cache_mgr = KVCacheManager(
            max_batch=1,
            max_seq=512,
            num_heads=16,
            num_kv_heads=8,
            head_dim=128,
            device="cpu",
        )

        cache_mgr.init_cache()

        # Create dummy K/V tensors
        B, S, KV_H, D = 1, 4, 8, 128
        k = Tensor([B, S, KV_H, D])
        k.load([0.1] * (B * S * KV_H * D))
        v = Tensor([B, S, KV_H, D])
        v.load([0.2] * (B * S * KV_H * D))

        # Update cache
        cache_mgr.update(k, v, start_pos=0)

        # Get cache
        k_out, v_out = cache_mgr.get(end_pos=4)

        self.assertIsNotNone(k_out)
        self.assertIsNotNone(v_out)
        self.assertEqual(k_out.shape[1], 4)  # seq_len

    def test_kv_cache_reset(self):
        """Testar reset do cache."""
        from inference_pio.models.qwen3_vl_2b.managers import KVCacheManager

        cache_mgr = KVCacheManager(
            max_batch=1,
            max_seq=512,
            num_heads=16,
            num_kv_heads=8,
            head_dim=128,
            device="cpu",
        )

        cache_mgr.init_cache()

        # Update cache
        B, S, KV_H, D = 1, 4, 8, 128
        k = Tensor([B, S, KV_H, D])
        k.load([0.1] * (B * S * KV_H * D))
        v = Tensor([B, S, KV_H, D])
        v.load([0.2] * (B * S * KV_H * D))

        cache_mgr.update(k, v, start_pos=0)
        self.assertEqual(cache_mgr.seq_len, 4)

        # Reset cache
        cache_mgr.reset()

        self.assertEqual(cache_mgr.seq_len, 0)


class TestGetKVCacheManager(unittest.TestCase):
    """Testes para singleton do KV Cache Manager."""

    def test_singleton(self):
        """Testar que singleton retorna mesma instância."""
        from inference_pio.models.qwen3_vl_2b.managers import get_kv_cache_manager

        mgr1 = get_kv_cache_manager()
        mgr2 = get_kv_cache_manager()

        self.assertIs(mgr1, mgr2)


if __name__ == "__main__":
    unittest.main()
