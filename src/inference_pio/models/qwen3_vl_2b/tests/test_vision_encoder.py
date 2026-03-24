"""
Testes unitários para SigLIP2 Vision Encoder.

Testa as classes existentes:
- SigLIP2Attention
- SigLIP2MLP
- SigLIP2TransformerBlock
- SigLIP2VisionEncoder

Note: SigLIP2PatchEmbedding e SigLIP2PositionEmbedding não são classes separadas.
O patch embedding usa Conv2d diretamente e position embedding é um Tensor simples.
"""

import random
import unittest

# Inicializar backend antes dos testes
from inference_pio.core.engine import backend
backend.initialize()

from inference_pio.core.engine.backend import Tensor

# ============================================================================
# Flash Attention Availability Check
# ============================================================================


def _is_flash_attention_available():
    """Check if Flash Attention C++ library is available."""
    try:
        import ctypes
        import os

        # Try to load the DLL
        dll_path = os.path.join(
            os.path.dirname(__file__), "../../../../plugins/common/flash_attention.dll"
        )

        if not os.path.exists(dll_path):
            return False

        flash_dll = ctypes.CDLL(dll_path)

        # Check required functions
        getattr(flash_dll, "flash_attention")
        getattr(flash_dll, "flash_attention_with_qkv")

        return True
    except Exception:
        return False


class TestSigLIP2Attention(unittest.TestCase):
    """Testes para SigLIP2Attention."""

    def test_attention_init(self):
        """Testa inicialização da Attention."""
        from inference_pio.models.qwen3_vl_2b.vision_encoder import SigLIP2Attention

        attn = SigLIP2Attention(hidden_size=1024, num_heads=16, device="cpu")

        self.assertEqual(attn.hidden_size, 1024)
        self.assertEqual(attn.num_heads, 16)
        self.assertEqual(attn.head_dim, 64)  # 1024 / 16

    def test_attention_forward(self):
        """Testa forward pass da Attention."""
        from inference_pio.models.qwen3_vl_2b.vision_encoder import SigLIP2Attention

        attn = SigLIP2Attention(hidden_size=1024, num_heads=16, device="cpu")

        batch_size = 1
        seq_len = 576
        hidden_size = 1024

        random.seed(42)
        input_data = [random.gauss(0, 1) for _ in range(batch_size * seq_len * hidden_size)]
        input_tensor = Tensor([batch_size, seq_len, hidden_size])
        input_tensor.load(input_data)

        # Forward pass - skip if Flash Attention C++ library not available
        try:
            output = attn(input_tensor)
            self.assertEqual(output.shape[0], batch_size)
            self.assertEqual(output.shape[1], seq_len)
            self.assertEqual(output.shape[2], hidden_size)
        except RuntimeError as e:
            if (
                "Flash Attention C++ library not found" in str(e)
                or not _is_flash_attention_available()
            ):
                self.skipTest("Flash Attention C++ library not available")
            raise

    def test_attention_no_nan_inf(self):
        """Testa que Attention não produz NaN ou Inf."""
        from inference_pio.models.qwen3_vl_2b.vision_encoder import SigLIP2Attention

        attn = SigLIP2Attention(hidden_size=1024, num_heads=16, device="cpu")

        batch_size = 1
        seq_len = 576
        hidden_size = 1024

        random.seed(42)
        input_data = [random.gauss(0, 1) for _ in range(batch_size * seq_len * hidden_size)]
        input_tensor = Tensor([batch_size, seq_len, hidden_size])
        input_tensor.load(input_data)

        try:
            output = attn(input_tensor)
            output_list = output.to_list()

            # Verificar NaN
            has_nan = any(x != x for x in output_list)
            self.assertFalse(has_nan, "Output contém NaN")

            # Verificar Inf
            has_inf = any(abs(x) > 1e10 for x in output_list)
            self.assertFalse(has_inf, "Output contém Inf")
        except RuntimeError as e:
            if (
                "Flash Attention C++ library not found" in str(e)
                or not _is_flash_attention_available()
            ):
                self.skipTest("Flash Attention C++ library not available")
            raise


class TestSigLIP2MLP(unittest.TestCase):
    """Testes para SigLIP2MLP."""

    def test_mlp_init(self):
        """Testa inicialização do MLP."""
        from inference_pio.models.qwen3_vl_2b.vision_encoder import SigLIP2MLP

        mlp = SigLIP2MLP(hidden_size=1024, intermediate_size=4096, device="cpu")

        # Verify the MLP was created correctly by checking its components
        self.assertIsNotNone(mlp.fc1)
        self.assertIsNotNone(mlp.fc2)
        self.assertIsNotNone(mlp.activation)

    def test_mlp_forward(self):
        """Testa forward pass do MLP."""
        from inference_pio.models.qwen3_vl_2b.vision_encoder import SigLIP2MLP

        mlp = SigLIP2MLP(hidden_size=1024, intermediate_size=4096, device="cpu")

        batch_size = 1
        seq_len = 576
        hidden_size = 1024

        random.seed(42)
        input_data = [random.gauss(0, 1) for _ in range(batch_size * seq_len * hidden_size)]
        input_tensor = Tensor([batch_size, seq_len, hidden_size])
        input_tensor.load(input_data)

        # Forward pass
        output = mlp(input_tensor)

        self.assertEqual(output.shape[0], batch_size)
        self.assertEqual(output.shape[1], seq_len)
        self.assertEqual(output.shape[2], hidden_size)


class TestSigLIP2TransformerBlock(unittest.TestCase):
    """Testes para SigLIP2TransformerBlock."""

    def test_transformer_block_init(self):
        """Testa inicialização do TransformerBlock."""
        from inference_pio.models.qwen3_vl_2b.vision_encoder import SigLIP2TransformerBlock

        block = SigLIP2TransformerBlock(
            hidden_size=1024, num_heads=16, intermediate_size=4096, device="cpu"
        )

        # Verify the block was created correctly by checking its components
        self.assertIsNotNone(block.ln1)
        self.assertIsNotNone(block.ln2)
        self.assertIsNotNone(block.attention)
        self.assertIsNotNone(block.mlp)

    def test_transformer_block_forward(self):
        """Testa forward pass do TransformerBlock."""
        from inference_pio.models.qwen3_vl_2b.vision_encoder import SigLIP2TransformerBlock

        block = SigLIP2TransformerBlock(
            hidden_size=1024, num_heads=16, intermediate_size=4096, device="cpu"
        )

        batch_size = 1
        seq_len = 576
        hidden_size = 1024

        random.seed(42)
        input_data = [random.gauss(0, 1) for _ in range(batch_size * seq_len * hidden_size)]
        input_tensor = Tensor([batch_size, seq_len, hidden_size])
        input_tensor.load(input_data)

        # Forward pass - skip if Flash Attention C++ library not available
        try:
            output = block(input_tensor)
            self.assertEqual(output.shape[0], batch_size)
            self.assertEqual(output.shape[1], seq_len)
            self.assertEqual(output.shape[2], hidden_size)
        except RuntimeError as e:
            if (
                "Flash Attention C++ library not found" in str(e)
                or not _is_flash_attention_available()
            ):
                self.skipTest("Flash Attention C++ library not available")
            raise


class TestSigLIP2VisionEncoder(unittest.TestCase):
    """Testes para SigLIP2VisionEncoder."""

    def _create_vision_config(self):
        """Helper to create VisionConfig."""

        class VisionConfig:
            in_channels = 3
            hidden_size = 1024
            intermediate_size = 4096
            num_heads = 16
            depth = 2
            patch_size = 16
            image_size = 384
            num_position_embeddings = 2304
            hidden_act = "gelu_pytorch_tanh"
            layer_norm_eps = 1e-6
            deepstack_visual_indexes = [5, 11, 17]

        return VisionConfig()

    def test_vision_encoder_init(self):
        """Testa inicialização do VisionEncoder."""
        from inference_pio.models.qwen3_vl_2b.vision_encoder import SigLIP2VisionEncoder

        config = self._create_vision_config()
        encoder = SigLIP2VisionEncoder(config, device="cpu")

        self.assertEqual(encoder.hidden_size, 1024)
        self.assertEqual(encoder.depth, 2)
        self.assertEqual(len(encoder.blocks), 2)

    def test_vision_encoder_forward(self):
        """Testa forward pass do VisionEncoder."""
        from inference_pio.models.qwen3_vl_2b.vision_encoder import SigLIP2VisionEncoder

        class VisionConfig:
            in_channels = 3
            hidden_size = 1024
            intermediate_size = 4096
            num_heads = 16
            depth = 2
            patch_size = 16
            image_size = 384
            num_position_embeddings = 2304
            hidden_act = "gelu_pytorch_tanh"
            layer_norm_eps = 1e-6
            deepstack_visual_indexes = [1]  # Coletar features da layer 1

        config = VisionConfig()
        encoder = SigLIP2VisionEncoder(config, device="cpu")

        # Criar input [B, C, H, W]
        batch_size = 1
        channels = 3
        height = 384
        width = 384

        random.seed(42)
        pixel_data = [random.gauss(0, 1) for _ in range(batch_size * channels * height * width)]
        image_tensor = Tensor([batch_size, channels, height, width])
        image_tensor.load(pixel_data)

        # Forward pass - note: current implementation doesn't support return_multi_level
        try:
            final_features = encoder(image_tensor)

            # Verificar shape de saída
            expected_patches = (height // 16) ** 2  # 576
            self.assertEqual(final_features.shape[0], batch_size)
            self.assertEqual(final_features.shape[1], expected_patches)
            self.assertEqual(final_features.shape[2], 1024)
        except RuntimeError as e:
            if (
                "Flash Attention C++ library not found" in str(e)
                or not _is_flash_attention_available()
            ):
                self.skipTest("Flash Attention C++ library not available")
            raise

    def test_vision_encoder_no_multi_level(self):
        """Testa VisionEncoder sem multi-level features."""
        from inference_pio.models.qwen3_vl_2b.vision_encoder import SigLIP2VisionEncoder

        config = self._create_vision_config()
        encoder = SigLIP2VisionEncoder(config, device="cpu")

        batch_size = 1
        channels = 3
        height = 384
        width = 384

        random.seed(42)
        pixel_data = [random.gauss(0, 1) for _ in range(batch_size * channels * height * width)]
        image_tensor = Tensor([batch_size, channels, height, width])
        image_tensor.load(pixel_data)

        # Forward pass - current implementation returns single tensor
        try:
            final_features = encoder(image_tensor)
            self.assertIsNotNone(final_features)
        except RuntimeError as e:
            if (
                "Flash Attention C++ library not found" in str(e)
                or not _is_flash_attention_available()
            ):
                self.skipTest("Flash Attention C++ library not available")
            raise

    def test_vision_encoder_variable_resolution(self):
        """Testa VisionEncoder com resolução variável."""
        from inference_pio.models.qwen3_vl_2b.vision_encoder import SigLIP2VisionEncoder

        class VisionConfig:
            in_channels = 3
            hidden_size = 1024
            intermediate_size = 4096
            num_heads = 16
            depth = 2
            patch_size = 16
            image_size = 384
            num_position_embeddings = 2304
            hidden_act = "gelu_pytorch_tanh"
            layer_norm_eps = 1e-6
            deepstack_visual_indexes = []

        config = VisionConfig()
        encoder = SigLIP2VisionEncoder(config, device="cpu")

        # Testar com resoluções diferentes
        for size in [224, 256, 512]:
            batch_size = 1
            channels = 3

            random.seed(42)
            pixel_data = [random.gauss(0, 1) for _ in range(batch_size * channels * size * size)]
            image_tensor = Tensor([batch_size, channels, size, size])
            image_tensor.load(pixel_data)

            try:
                final_features = encoder(image_tensor)
                expected_patches = (size // 16) ** 2
                self.assertEqual(final_features.shape[0], batch_size)
                self.assertEqual(final_features.shape[1], expected_patches)
                self.assertEqual(final_features.shape[2], 1024)
            except RuntimeError as e:
                if (
                    "Flash Attention C++ library not found" in str(e)
                    or not _is_flash_attention_available()
                ):
                    self.skipTest("Flash Attention C++ library not available")
                raise

    def test_vision_encoder_no_nan_inf(self):
        """Testa que VisionEncoder não produz NaN ou Inf."""
        from inference_pio.models.qwen3_vl_2b.vision_encoder import SigLIP2VisionEncoder

        config = self._create_vision_config()
        encoder = SigLIP2VisionEncoder(config, device="cpu")

        batch_size = 1
        channels = 3
        height = 384
        width = 384

        random.seed(42)
        pixel_data = [random.gauss(0, 1) for _ in range(batch_size * channels * height * width)]
        image_tensor = Tensor([batch_size, channels, height, width])
        image_tensor.load(pixel_data)

        try:
            final_features = encoder(image_tensor)
            output_list = final_features.to_list()

            # Verificar NaN
            has_nan = any(x != x for x in output_list)
            self.assertFalse(has_nan, "Output contém NaN")

            # Verificar Inf
            has_inf = any(abs(x) > 1e10 for x in output_list)
            self.assertFalse(has_inf, "Output contém Inf")
        except RuntimeError as e:
            if (
                "Flash Attention C++ library not found" in str(e)
                or not _is_flash_attention_available()
            ):
                self.skipTest("Flash Attention C++ library not available")
            raise


class TestVisionPatchMerge(unittest.TestCase):
    """Testes para visão patch merge optimization."""

    def test_patch_merge_import(self):
        """Testa import do vision_patch_merge wrapper."""
        try:
            from inference_pio.models.qwen3_vl_2b.vision_patch_merge_wrapper import (
                get_merged_patch_count,
                merge_patches_2x2,
            )

            self.assertIsNotNone(merge_patches_2x2)
            self.assertIsNotNone(get_merged_patch_count)
        except ImportError:
            # Wrapper may not be available, skip test
            self.skipTest("vision_patch_merge_wrapper not available")

    def test_patch_merge_2x2_functionality(self):
        """Testa funcionalidade básica do patch merge 2x2."""
        try:
            from inference_pio.models.qwen3_vl_2b.vision_patch_merge_wrapper import merge_patches_2x2
        except ImportError:
            self.skipTest("vision_patch_merge_wrapper not available")

        # Criar 256 patches com dimensão 1024 (simulando saída SigLIP2)
        num_patches = 256
        patch_dim = 1024

        random.seed(42)
        patches = [random.gauss(0, 1) for _ in range(num_patches * patch_dim)]

        # Aplicar merge 2x2
        merged = merge_patches_2x2(patches, patch_dim)

        self.assertIsNotNone(merged)
        # 256 patches -> 64 patches (4x redução)
        self.assertEqual(len(merged), (num_patches // 4) * patch_dim)

    def test_patch_merge_config_option(self):
        """Testa opção use_patch_merge no config."""
        from inference_pio.models.qwen3_vl_2b.config import Qwen3VL2BConfig

        # Config padrão (patch merge desativado)
        config_default = Qwen3VL2BConfig()
        self.assertTrue(hasattr(config_default, "use_patch_merge"))
        self.assertFalse(config_default.use_patch_merge)

        # Config com patch merge ativado
        config_merge = Qwen3VL2BConfig()
        config_merge.use_patch_merge = True
        self.assertTrue(config_merge.use_patch_merge)

    def test_vision_encoder_with_patch_merge(self):
        """Testa VisionEncoder com patch merge ativado."""
        from inference_pio.models.qwen3_vl_2b.vision_encoder import SigLIP2VisionEncoder

        try:
            pass
        except ImportError:
            self.skipTest("vision_patch_merge_wrapper not available")

        class VisionConfig:
            in_channels = 3
            hidden_size = 1024
            intermediate_size = 4096
            num_heads = 16
            depth = 2
            patch_size = 16  # Use patch_size=16 for clean division
            image_size = 512  # 512/16 = 32, 32^2 = 1024 patches
            num_position_embeddings = 2304
            hidden_act = "gelu_pytorch_tanh"
            layer_norm_eps = 1e-6
            deepstack_visual_indexes = []

        config = VisionConfig()

        # Testar com patch merge desativado
        encoder_no_merge = SigLIP2VisionEncoder(config, device="cpu", use_patch_merge=False)
        self.assertFalse(encoder_no_merge.use_patch_merge)

        # Testar com patch merge ativado
        encoder_merge = SigLIP2VisionEncoder(config, device="cpu", use_patch_merge=True)
        self.assertTrue(encoder_merge.use_patch_merge)
        self.assertEqual(encoder_merge.patch_merge_factor, 4)
        # 512/16 = 32, 32^2 = 1024 original patches
        self.assertEqual(encoder_merge.original_num_patches, 1024)
        self.assertEqual(encoder_merge.merged_num_patches, 256)  # 1024 / 4

    def test_vision_encoder_forward_with_patch_merge(self):
        """Testa forward pass do VisionEncoder com patch merge."""
        from inference_pio.models.qwen3_vl_2b.vision_encoder import SigLIP2VisionEncoder

        try:
            pass
        except ImportError:
            self.skipTest("vision_patch_merge_wrapper not available")

        class VisionConfig:
            in_channels = 3
            hidden_size = 256  # Reduced for faster test
            intermediate_size = 512
            num_heads = 4
            depth = 1  # Single block for faster test
            patch_size = 16
            image_size = 128  # 128/16 = 8, 8^2 = 64 patches
            num_position_embeddings = 2304
            hidden_act = "gelu_pytorch_tanh"
            layer_norm_eps = 1e-6
            deepstack_visual_indexes = []

        config = VisionConfig()

        batch_size = 1
        channels = 3
        height = 128
        width = 128

        random.seed(42)
        pixel_data = [random.gauss(0, 1) for _ in range(batch_size * channels * height * width)]
        image_tensor = Tensor([batch_size, channels, height, width])
        image_tensor.load(pixel_data)

        # Testar sem patch merge
        encoder_no_merge = SigLIP2VisionEncoder(config, device="cpu", use_patch_merge=False)
        try:
            output_no_merge = encoder_no_merge(image_tensor)
        except RuntimeError as e:
            if "C++ library not found" in str(e):
                self.skipTest("Flash Attention C++ library not available")
            raise

        expected_patches_no_merge = (height // 16) ** 2  # 64
        self.assertEqual(output_no_merge.shape[1], expected_patches_no_merge)

        # Testar com patch merge
        encoder_merge = SigLIP2VisionEncoder(config, device="cpu", use_patch_merge=True)
        try:
            output_merge = encoder_merge(image_tensor)
        except RuntimeError as e:
            if "C++ library not found" in str(e):
                self.skipTest("Flash Attention C++ library not available")
            raise

        # Com patch merge: 64 -> 16 patches (4x redução)
        expected_patches_merge = expected_patches_no_merge // 4  # 16
        self.assertEqual(output_merge.shape[1], expected_patches_merge)

        # Hidden size deve ser o mesmo
        self.assertEqual(output_merge.shape[2], 256)

    def test_vision_encoder_config_integration(self):
        """Testa integração do patch merge com Qwen3VL2BConfig."""
        from inference_pio.models.qwen3_vl_2b.config import Qwen3VL2BConfig
        from inference_pio.models.qwen3_vl_2b.vision_encoder import SigLIP2VisionEncoder

        try:
            pass
        except ImportError:
            self.skipTest("vision_patch_merge_wrapper not available")

        # Config com patch merge ativado
        config = Qwen3VL2BConfig()
        config.use_patch_merge = True

        # Criar encoder com config
        encoder = SigLIP2VisionEncoder(config, device="cpu")

        self.assertTrue(encoder.use_patch_merge)
        self.assertEqual(encoder.patch_merge_factor, 4)

    def test_patch_merge_video_input(self):
        """Testa patch merge com batch de múltiplas imagens (simulando vídeo)."""
        from inference_pio.models.qwen3_vl_2b.vision_encoder import SigLIP2VisionEncoder

        try:
            pass
        except ImportError:
            self.skipTest("vision_patch_merge_wrapper not available")

        class VisionConfig:
            in_channels = 3
            hidden_size = 256  # Reduced for faster test
            intermediate_size = 512
            num_heads = 4
            depth = 1  # Single block for faster test
            patch_size = 16
            image_size = 128  # 128/16 = 8, 8^2 = 64 patches
            num_position_embeddings = 2304
            hidden_act = "gelu_pytorch_tanh"
            layer_norm_eps = 1e-6
            deepstack_visual_indexes = []

        config = VisionConfig()

        # Batch de 2 imagens
        batch_size = 2
        channels = 3
        height = 128
        width = 128

        random.seed(42)
        pixel_data = [random.gauss(0, 1) for _ in range(batch_size * channels * height * width)]
        image_tensor = Tensor([batch_size, channels, height, width])
        image_tensor.load(pixel_data)

        # Testar com patch merge
        encoder_merge = SigLIP2VisionEncoder(config, device="cpu", use_patch_merge=True)
        try:
            output = encoder_merge(image_tensor)
        except RuntimeError as e:
            if "C++ library not found" in str(e):
                self.skipTest("Flash Attention C++ library not available")
            raise

        # Batch size preservado
        self.assertEqual(output.shape[0], batch_size)

        # Patches reduzidos 4x: 64 -> 16
        expected_patches = (height // 16) ** 2 // 4  # 16
        self.assertEqual(output.shape[1], expected_patches)

        # Hidden size preservado
        self.assertEqual(output.shape[2], 256)

    def test_create_siglip2_vision_encoder_with_patch_merge(self):
        """Testa factory function com patch merge."""
        from inference_pio.models.qwen3_vl_2b.config import Qwen3VL2BConfig
        from inference_pio.models.qwen3_vl_2b.vision_encoder import create_siglip2_vision_encoder

        try:
            pass
        except ImportError:
            self.skipTest("vision_patch_merge_wrapper not available")

        # Testar com parâmetro explícito (fresh config)
        config1 = Qwen3VL2BConfig()
        encoder = create_siglip2_vision_encoder(config1, device="cpu", use_patch_merge=True)
        self.assertTrue(encoder.use_patch_merge)

        # Testar com config (fresh config)
        config2 = Qwen3VL2BConfig()
        config2.use_patch_merge = True
        encoder2 = create_siglip2_vision_encoder(config2, device="cpu")
        self.assertTrue(encoder2.use_patch_merge)

        # Testar override (fresh config with use_patch_merge=True, then override to False)
        config3 = Qwen3VL2BConfig()
        config3.use_patch_merge = True
        encoder3 = create_siglip2_vision_encoder(config3, device="cpu", use_patch_merge=False)
        self.assertFalse(encoder3.use_patch_merge)


if __name__ == "__main__":
    unittest.main(verbosity=2)
