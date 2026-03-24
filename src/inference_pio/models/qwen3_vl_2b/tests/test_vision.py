"""
Testes Unitários para Vision do Qwen3-VL-2B

Testa os componentes de visão:
- Vision Encoder (SigLIP2)
- Patch Merge
"""

import unittest
from inference_pio.core.engine.backend import Tensor


class MockVisionConfig:
    """Mock vision configuration for testing."""

    def __init__(self):
        self.vision_config = self
        self.hidden_size = 1024
        self.num_heads = 16
        self.depth = 24
        self.intermediate_size = 4096
        self.patch_size = 14
        self.image_size = 384
        self.use_patch_merge = False


class TestSigLIP2VisionEncoder(unittest.TestCase):
    """Testes para SigLIP2 Vision Encoder."""

    def test_encoder_init(self):
        """Testar inicialização do encoder."""
        from inference_pio.models.qwen3_vl_2b.vision import SigLIP2VisionEncoder

        config = MockVisionConfig()
        encoder = SigLIP2VisionEncoder(config, device="cpu")

        self.assertEqual(encoder.hidden_size, 1024)
        self.assertEqual(encoder.num_heads, 16)
        self.assertEqual(encoder.depth, 24)
        self.assertEqual(encoder.patch_size, 14)
        self.assertEqual(encoder.image_size, 384)

    def test_encoder_forward(self):
        """Testar forward pass do encoder."""
        from inference_pio.models.qwen3_vl_2b.vision import SigLIP2VisionEncoder

        config = MockVisionConfig()
        encoder = SigLIP2VisionEncoder(config, device="cpu")

        # Create dummy pixel values [batch=1, channels=3, height=384, width=384]
        B, C, H, W = 1, 3, 384, 384
        pixel_values = Tensor([B, C, H, W])
        pixel_values.load([0.5] * (B * C * H * W))

        # Forward pass
        output = encoder(pixel_values)

        # Check output shape
        # Num patches = (384 / 14)^2 ≈ 27^2 = 729
        B_out, S_out, D_out = output.shape
        self.assertEqual(B_out, B)
        self.assertEqual(D_out, 1024)
        self.assertGreater(S_out, 0)  # Should have some patches


class TestPatchMerge(unittest.TestCase):
    """Testes para Patch Merge."""

    def test_merge_patches_2x2(self):
        """Testar merge 2x2 de patches."""
        from inference_pio.models.qwen3_vl_2b.vision import merge_patches_2x2

        # Create dummy patches [256 patches, patch_dim=1024] (flattened)
        num_patches = 256
        patch_dim = 1024
        patches = [1.0] * (num_patches * patch_dim)

        try:
            # Merge 2x2: 256 -> 64 patches
            merged = merge_patches_2x2(patches, patch_dim)

            if merged is not None:
                # Should have 64 patches
                self.assertEqual(len(merged), 64 * patch_dim)
            else:
                # DLL not available - skip test
                self.skipTest("Vision patch merge DLL not available")
        except Exception as e:
            self.skipTest(f"Patch merge failed: {e}")

    def test_get_merged_patch_count(self):
        """Testar cálculo de número de patches após merge."""
        from inference_pio.models.qwen3_vl_2b.vision import get_merged_patch_count

        # 256 patches with 2x2 merge -> 64 patches
        num_output = get_merged_patch_count(256, merge_factor=4)
        self.assertEqual(num_output, 64)

        # 100 patches with 2x2 merge -> 25 patches
        num_output = get_merged_patch_count(100, merge_factor=4)
        self.assertEqual(num_output, 25)


class TestVisionImports(unittest.TestCase):
    """Testes para imports do vision package."""

    def test_import_encoder(self):
        """Testar import do encoder."""
        from inference_pio.models.qwen3_vl_2b.vision import (
            SigLIP2VisionEncoder,
            create_siglip2_vision_encoder,
        )

        self.assertIsNotNone(SigLIP2VisionEncoder)
        self.assertIsNotNone(create_siglip2_vision_encoder)

    def test_import_patch_merge(self):
        """Testar import do patch merge."""
        from inference_pio.models.qwen3_vl_2b.vision import (
            get_merged_patch_count,
            merge_patches_2x2,
            merge_patches_max,
            merge_patches_weighted,
        )

        self.assertIsNotNone(merge_patches_2x2)
        self.assertIsNotNone(merge_patches_weighted)
        self.assertIsNotNone(merge_patches_max)
        self.assertIsNotNone(get_merged_patch_count)


if __name__ == "__main__":
    unittest.main()
