"""
Testes para CPURMSNorm

Cobertura:
- Criação de camada
- Forward pass
- Edge cases
"""

import unittest
import math
from src.inference_pio.plugins.cpu.layers.norm import CPURMSNorm
from src.inference_pio.core.engine.backend import Tensor


class TestCPURMSNormCreation(unittest.TestCase):
    """Testes para criação de CPURMSNorm."""

    def test_create_norm_basic(self):
        """Testa criação básica de RMSNorm."""
        norm = CPURMSNorm(dim=512)
        self.assertEqual(norm.dim, 512)
        self.assertEqual(norm.eps, 1e-6)
        # Tensor.shape retorna tuple, não list
        self.assertEqual(tuple(norm.weight.shape), (512,))

    def test_create_norm_with_custom_eps(self):
        """Testa criação com epsilon customizado."""
        norm = CPURMSNorm(dim=256, eps=1e-5)
        self.assertEqual(norm.eps, 1e-5)

    def test_create_norm_weight_initialization(self):
        """Testa que peso é inicializado com 1.0."""
        norm = CPURMSNorm(dim=64)
        weight_data = norm.weight.to_list(nested=False)
        self.assertTrue(all(w == 1.0 for w in weight_data))

    # Nota: Validação de parâmetros é feita nas factory functions do CPUPlugin
    # Testes de validação estão em test_cpu_plugin.py (TestCPUPluginEdgeCases)


class TestCPURMSNormForward(unittest.TestCase):
    """Testes para forward pass da CPURMSNorm."""

    def test_forward_pass_basic(self):
        """Testa forward pass básico."""
        norm = CPURMSNorm(dim=64)

        # Criar input: batch=2, dim=64
        x = Tensor([2, 64])
        x.load([[float(i) for i in range(64)] for _ in range(2)])

        # Forward pass
        output = norm(x)

        # Verificar shape de saída
        self.assertEqual(output.shape, (2, 64))

    def test_forward_pass_normalization(self):
        """Testa que output está normalizado."""
        norm = CPURMSNorm(dim=4)

        # Input com valores conhecidos
        x = Tensor([1, 4])
        x.load([[1.0, 2.0, 3.0, 4.0]])

        # Forward pass
        output = norm(x)
        output_data = output.to_list(nested=False)

        # Calcular RMS esperado
        x_data = [1.0, 2.0, 3.0, 4.0]
        mean_square = sum(v * v for v in x_data) / len(x_data)
        rms = math.sqrt(mean_square + 1e-6)
        expected = [v / rms for v in x_data]

        # Verificar valores
        for i, (got, exp) in enumerate(zip(output_data, expected)):
            self.assertAlmostEqual(got, exp, places=5, msg=f"Erro no índice {i}")

    def test_forward_pass_2d_input(self):
        """Testa forward pass com input 2D."""
        norm = CPURMSNorm(dim=128)

        x = Tensor([4, 128])
        x.load([[0.1] * 128 for _ in range(4)])

        output = norm(x)
        self.assertEqual(output.shape, (4, 128))

    def test_forward_pass_preserves_device(self):
        """Testa que output está no mesmo device que input."""
        norm = CPURMSNorm(dim=64)

        x = Tensor([1, 64])
        x.load([[0.1] * 64])

        output = norm(x)
        self.assertEqual(output.device, x.device)

    def test_forward_pass_with_weight(self):
        """Testa forward pass com peso diferente de 1.0."""
        norm = CPURMSNorm(dim=4)

        # Set peso customizado
        norm.weight.load([2.0, 0.5, 1.0, 1.5])

        x = Tensor([1, 4])
        x.load([[2.0, 2.0, 2.0, 2.0]])

        output = norm(x)
        output_data = output.to_list(nested=False)

        # RMS de [2,2,2,2] = sqrt(4 + eps) ≈ 2
        # Resultado esperado: [2/2*2, 2/2*0.5, 2/2*1, 2/2*1.5] = [2, 0.5, 1, 1.5]
        self.assertAlmostEqual(output_data[0], 2.0, places=4)
        self.assertAlmostEqual(output_data[1], 0.5, places=4)
        self.assertAlmostEqual(output_data[2], 1.0, places=4)
        self.assertAlmostEqual(output_data[3], 1.5, places=4)


class TestCPURMSNormEdgeCases(unittest.TestCase):
    """Testes para edge cases da CPURMSNorm."""

    def test_small_dimension(self):
        """Testa RMSNorm com dimensão pequena."""
        norm = CPURMSNorm(dim=4)

        x = Tensor([1, 4])
        x.load([[1.0, 2.0, 3.0, 4.0]])

        output = norm(x)
        self.assertEqual(output.shape, (1, 4))

    def test_large_dimension(self):
        """Testa RMSNorm com dimensão grande."""
        norm = CPURMSNorm(dim=1024)

        x = Tensor([1, 1024])
        x.load([[0.1] * 1024])

        output = norm(x)
        self.assertEqual(output.shape, (1, 1024))

    def test_zero_input_values(self):
        """Testa RMSNorm com input zero."""
        norm = CPURMSNorm(dim=64)

        x = Tensor([1, 64])
        x.load([[0.0] * 64])

        output = norm(x)
        self.assertEqual(output.shape, (1, 64))
        # Output deve ser zero (ou muito próximo)
        output_data = output.to_list(nested=False)
        self.assertTrue(all(abs(v) < 1e-5 for v in output_data))

    def test_negative_input_values(self):
        """Testa RMSNorm com input negativo."""
        norm = CPURMSNorm(dim=64)

        x = Tensor([1, 64])
        x.load([[-0.1] * 64])

        output = norm(x)
        self.assertEqual(output.shape, (1, 64))

        # Output deve ter sinal oposto ao input
        output_data = output.to_list(nested=False)
        self.assertTrue(all(v < 0 for v in output_data))

    def test_mixed_positive_negative(self):
        """Testa RMSNorm com valores mistos positivos e negativos."""
        norm = CPURMSNorm(dim=8)

        x = Tensor([1, 8])
        x.load([[1.0, -2.0, 3.0, -4.0, 5.0, -6.0, 7.0, -8.0]])

        output = norm(x)
        self.assertEqual(output.shape, (1, 8))

        # Verificar que sinais são preservados
        output_data = output.to_list(nested=False)
        expected_signs = [1, -1, 1, -1, 1, -1, 1, -1]
        for i, (got, exp_sign) in enumerate(zip(output_data, expected_signs)):
            self.assertEqual(got > 0, exp_sign > 0, msg=f"Sinal errado no índice {i}")


class TestCPURMSNormStringRepr(unittest.TestCase):
    """Testes para representação string da CPURMSNorm."""

    def test_extra_repr(self):
        """Testa que extra_repr retorna string correta."""
        norm = CPURMSNorm(dim=512, eps=1e-5)
        repr_str = norm.extra_repr()

        self.assertIn("dim=512", repr_str)
        self.assertIn("eps=1e-05", repr_str)


if __name__ == "__main__":
    unittest.main()
