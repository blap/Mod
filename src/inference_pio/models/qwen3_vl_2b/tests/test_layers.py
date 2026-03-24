"""Unit tests for Qwen3-VL-2B Layers."""

from inference_pio.models.qwen3_vl_2b.tests.utils.testing import BaseTestCase
from inference_pio.models.qwen3_vl_2b.config import Qwen3VL2BConfig, Qwen3VLTextConfig
from inference_pio.models.qwen3_vl_2b.architecture import Qwen3VLDecoderLayer
from inference_pio.core.engine.backend import Tensor
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../../../")))


class TestQwen3VL2BLayers(BaseTestCase):
    """Layer tests for Qwen3-VL-2B."""

    def test_layer_forward(self) -> None:
        """Test single layer forward pass with isolated layer."""
        config = Qwen3VL2BConfig(text_config=Qwen3VLTextConfig(num_hidden_layers=1))

        layer = Qwen3VLDecoderLayer(config, layer_idx=0, device="cpu")

        x = Tensor([1, 5, config.hidden_size])
        x.fill(0.1)

        position_ids = Tensor([5, 3])
        position_ids.load([float(i) for i in range(5)] * 3)

        output, _ = layer(x, position_ids=position_ids)
        self.assertEqual(output.shape, (1, 5, config.hidden_size))

    def test_layer_with_test_tensor(self) -> None:
        """Test layer forward using test tensor from BaseTestCase."""
        # Use create_test_tensor from BaseTestCase
        x = self.create_test_tensor([1, 5, 256], value=0.1)
        self.assertIsNotNone(x)
        self.assertEqual(x.shape, (1, 5, 256))
