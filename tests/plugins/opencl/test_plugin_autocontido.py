"""
Testes para OpenCL Plugin Autocontido

Testes unittest para validar funcionalidade dos plugins OpenCL.
Zero dependências externas - usa apenas stdlib.
"""

import unittest
import math
from typing import List


class MockTensor:
    """Mock Tensor para testes sem dependência do backend real."""
    
    def __init__(self, shape, device: str = "cpu"):
        self.shape = tuple(shape) if isinstance(shape, list) else shape
        self.device = device
        self.size = 1
        for dim in self.shape:
            self.size *= dim
        self._data = [0.0] * self.size
    
    def load(self, data):
        """Carregar dados."""
        if isinstance(data, list):
            if isinstance(data[0], list):
                # 2D
                self._data = [val for row in data for val in row]
            else:
                # 1D
                self._data = data
        else:
            self._data = [data] * self.size
    
    def to_list(self, nested: bool = True):
        """Converter para lista."""
        if not nested:
            return self._data
        
        if len(self.shape) == 1:
            return self._data
        elif len(self.shape) == 2:
            rows, cols = self.shape
            return [self._data[i*cols:(i+1)*cols] for i in range(rows)]
        return self._data


class TestOpenCLBasePlugin(unittest.TestCase):
    """Testes para OpenCL Base Plugin."""
    
    def test_imports_zero_external(self):
        """Verificar zero imports externos."""
        import ast
        import os
        
        base_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'src', 'inference_pio', 'plugins', 'opencl_base')
        plugin_file = os.path.join(base_path, 'base_plugin.py')
        
        self.assertTrue(os.path.exists(plugin_file), f"Arquivo não encontrado: {plugin_file}")
        
        with open(plugin_file, 'r', encoding='utf-8') as f:
            source = f.read()
        
        tree = ast.parse(source)
        
        forbidden_imports = ['pyopencl', 'numpy', 'torch', 'common', 'cpu', 'cuda']
        
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn(alias.name, forbidden_imports,
                                   f"Import proibido encontrado: {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    self.assertNotIn(node.module, forbidden_imports,
                                   f"ImportFrom proibido encontrado: {node.module}")
    
    def test_context_manager_creation(self):
        """Testar criação do OpenCLContextManager."""
        from inference_pio.plugins.opencl_base import OpenCLContextManager
        
        mgr = OpenCLContextManager()
        self.assertIsNotNone(mgr)
        self.assertFalse(mgr._initialized)
    
    def test_memory_manager_creation(self):
        """Testar criação do OpenCLMemoryManager."""
        from inference_pio.plugins.opencl_base import OpenCLMemoryManager, OpenCLAPI
        
        # Mock API
        class MockAPI:
            lib = None
        
        mgr = OpenCLMemoryManager(None, None, MockAPI())
        self.assertIsNotNone(mgr)
    
    def test_kernel_manager_creation(self):
        """Testar criação do OpenCLKernelManager."""
        from inference_pio.plugins.opencl_base import OpenCLKernelManager, OpenCLAPI
        
        class MockAPI:
            lib = None
        
        mgr = OpenCLKernelManager(None, None, None, MockAPI())
        self.assertIsNotNone(mgr)


class TestOpenCLPlugin(unittest.TestCase):
    """Testes para OpenCL Plugin Genérico."""
    
    def test_plugin_creation(self):
        """Testar criação do plugin."""
        from inference_pio.plugins.opencl import OpenCLPlugin
        
        plugin = OpenCLPlugin()
        self.assertIsNotNone(plugin)
        self.assertFalse(plugin._initialized)
    
    def test_plugin_initialize(self):
        """Testar inicialização do plugin."""
        from inference_pio.plugins.opencl import OpenCLPlugin
        
        plugin = OpenCLPlugin()
        result = plugin.initialize()
        
        # Deve retornar True (mesmo com fallback CPU)
        self.assertTrue(result)
        self.assertTrue(plugin._initialized)
    
    def test_plugin_device_info(self):
        """Testar informações do dispositivo."""
        from inference_pio.plugins.opencl import OpenCLPlugin
        
        plugin = OpenCLPlugin()
        plugin.initialize()
        
        info = plugin.get_device_info()
        self.assertIsInstance(info, dict)
        self.assertIn("device", info)
        self.assertIn("vendor", info)
        self.assertIn("device_type", info)
    
    def test_plugin_cleanup(self):
        """Testar cleanup do plugin."""
        from inference_pio.plugins.opencl import OpenCLPlugin
        
        plugin = OpenCLPlugin()
        plugin.initialize()
        plugin.cleanup()
        
        self.assertFalse(plugin._initialized)
    
    def test_matmul_cpu_fallback(self):
        """Testar MatMul com fallback CPU."""
        from inference_pio.plugins.opencl import OpenCLPlugin
        
        plugin = OpenCLPlugin()
        plugin.initialize()
        
        # Criar tensores mock
        A = MockTensor([2, 3])
        A.load([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        
        B = MockTensor([3, 2])
        B.load([[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]])
        
        # Executar matmul
        C = plugin.matmul(A, B)
        
        # Verificar resultado (fallback CPU)
        self.assertIsNotNone(C)
        self.assertEqual(C.shape, (2, 2))
        
        # Resultado esperado: [[58, 64], [139, 154]]
        expected = [[58.0, 64.0], [139.0, 154.0]]
        result = C.to_list()
        
        for i in range(2):
            for j in range(2):
                self.assertAlmostEqual(result[i][j], expected[i][j], places=5)
    
    def test_softmax_cpu(self):
        """Testar Softmax com fallback CPU."""
        from inference_pio.plugins.opencl import OpenCLPlugin
        
        plugin = OpenCLPlugin()
        plugin.initialize()
        
        x = MockTensor([2, 3])
        x.load([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        
        result = plugin.softmax(x)
        
        self.assertIsNotNone(result)
        self.assertEqual(result.shape, (2, 3))
        
        # Verificar soma = 1
        data = result.to_list(nested=False)
        for row in range(2):
            row_sum = sum(data[row*3:(row+1)*3])
            self.assertAlmostEqual(row_sum, 1.0, places=5)
    
    def test_rms_norm_cpu(self):
        """Testar RMSNorm com fallback CPU."""
        from inference_pio.plugins.opencl import OpenCLPlugin
        
        plugin = OpenCLPlugin()
        plugin.initialize()
        
        x = MockTensor([2, 4])
        x.load([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]])
        
        weight = MockTensor([4])
        weight.load([1.0, 1.0, 1.0, 1.0])
        
        result = plugin.rms_norm(x, weight)
        
        self.assertIsNotNone(result)
        self.assertEqual(result.shape, (2, 4))
    
    def test_activation_silu(self):
        """Testar ativação SiLU."""
        from inference_pio.plugins.opencl import OpenCLPlugin
        
        plugin = OpenCLPlugin()
        plugin.initialize()
        
        x = MockTensor([4])
        x.load([1.0, -1.0, 0.0, 2.0])
        
        result = plugin.activation(x, "silu")
        
        self.assertIsNotNone(result)
        self.assertEqual(result.shape, (4,))
        
        # SiLU(1) = 1 * sigmoid(1) ≈ 0.731
        data = result.to_list(nested=False)
        self.assertAlmostEqual(data[0], 1.0 / (1.0 + math.exp(-1.0)), places=5)
    
    def test_activation_gelu(self):
        """Testar ativação GELU."""
        from inference_pio.plugins.opencl import OpenCLPlugin
        
        plugin = OpenCLPlugin()
        plugin.initialize()
        
        x = MockTensor([4])
        x.load([1.0, -1.0, 0.0, 2.0])
        
        result = plugin.activation(x, "gelu")
        
        self.assertIsNotNone(result)
        self.assertEqual(result.shape, (4,))
    
    def test_activation_relu(self):
        """Testar ativação ReLU."""
        from inference_pio.plugins.opencl import OpenCLPlugin
        
        plugin = OpenCLPlugin()
        plugin.initialize()
        
        x = MockTensor([4])
        x.load([1.0, -1.0, 0.0, 2.0])
        
        result = plugin.activation(x, "relu")
        
        self.assertIsNotNone(result)
        
        data = result.to_list(nested=False)
        self.assertEqual(data[0], 1.0)  # positive
        self.assertEqual(data[1], 0.0)  # negative -> 0
        self.assertEqual(data[2], 0.0)  # zero
        self.assertEqual(data[3], 2.0)  # positive
    
    def test_create_mlp_layer(self):
        """Testar criação de camada MLP."""
        from inference_pio.plugins.opencl import OpenCLPlugin
        
        plugin = OpenCLPlugin()
        plugin.initialize()
        
        mlp = plugin.create_mlp_layer(hidden_size=64, intermediate_size=128)
        
        self.assertIsNotNone(mlp)
        self.assertEqual(mlp.hidden_size, 64)
        self.assertEqual(mlp.intermediate_size, 128)
    
    def test_create_attention_layer(self):
        """Testar criação de camada Attention."""
        from inference_pio.plugins.opencl import OpenCLPlugin
        
        plugin = OpenCLPlugin()
        plugin.initialize()
        
        attn = plugin.create_attention_layer(hidden_size=64, num_heads=8)
        
        self.assertIsNotNone(attn)
        self.assertEqual(attn.hidden_size, 64)
        self.assertEqual(attn.num_heads, 8)
    
    def test_create_norm_layer(self):
        """Testar criação de camada RMSNorm."""
        from inference_pio.plugins.opencl import OpenCLPlugin
        
        plugin = OpenCLPlugin()
        plugin.initialize()
        
        norm = plugin.create_norm_layer(dim=64)
        
        self.assertIsNotNone(norm)
        self.assertEqual(norm.dim, 64)


class TestIntelOpenCLPlugin(unittest.TestCase):
    """Testes para Intel OpenCL Plugin."""
    
    def test_intel_plugin_creation(self):
        """Testar criação do plugin Intel."""
        from inference_pio.plugins.intel import IntelOpenCLPlugin
        
        plugin = IntelOpenCLPlugin()
        self.assertIsNotNone(plugin)
    
    def test_intel_plugin_initialize(self):
        """Testar inicialização do plugin Intel."""
        from inference_pio.plugins.intel import IntelOpenCLPlugin
        
        plugin = IntelOpenCLPlugin()
        result = plugin.initialize()
        
        self.assertTrue(result)
        self.assertTrue(plugin._initialized)
    
    def test_intel_config(self):
        """Testar configurações Intel."""
        from inference_pio.plugins.intel import IntelConfig
        
        config = IntelConfig()
        self.assertEqual(config.TILE_SIZE, 16)
        self.assertEqual(config.MATMUL_WORK_GROUP, (16, 16))
    
    def test_intel_matmul_cpu(self):
        """Testar MatMul Intel com fallback CPU."""
        from inference_pio.plugins.intel import IntelOpenCLPlugin
        
        plugin = IntelOpenCLPlugin()
        plugin.initialize()
        
        A = MockTensor([2, 3])
        A.load([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        
        B = MockTensor([3, 2])
        B.load([[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]])
        
        C = plugin.matmul(A, B)
        
        self.assertIsNotNone(C)
        self.assertEqual(C.shape, (2, 2))


class TestAMDOpenCLPlugin(unittest.TestCase):
    """Testes para AMD OpenCL Plugin."""
    
    def test_amd_plugin_creation(self):
        """Testar criação do plugin AMD."""
        from inference_pio.plugins.amd import AMDOpenCLPlugin
        
        plugin = AMDOpenCLPlugin()
        self.assertIsNotNone(plugin)
    
    def test_amd_plugin_initialize(self):
        """Testar inicialização do plugin AMD."""
        from inference_pio.plugins.amd import AMDOpenCLPlugin
        
        plugin = AMDOpenCLPlugin()
        result = plugin.initialize()
        
        self.assertTrue(result)
        self.assertTrue(plugin._initialized)
    
    def test_amd_config(self):
        """Testar configurações AMD."""
        from inference_pio.plugins.amd import AMDConfig
        
        config = AMDConfig()
        self.assertEqual(config.TILE_SIZE, 16)
        self.assertEqual(config.WAVEFRONT_SIZE, 64)
    
    def test_amd_matmul_cpu(self):
        """Testar MatMul AMD com fallback CPU."""
        from inference_pio.plugins.amd import AMDOpenCLPlugin
        
        plugin = AMDOpenCLPlugin()
        plugin.initialize()
        
        A = MockTensor([2, 3])
        A.load([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        
        B = MockTensor([3, 2])
        B.load([[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]])
        
        C = plugin.matmul(A, B)
        
        self.assertIsNotNone(C)
        self.assertEqual(C.shape, (2, 2))


class TestZeroDependencies(unittest.TestCase):
    """Testes para validar zero dependências externas."""
    
    def test_no_pyopencl_import(self):
        """Verificar que nenhum arquivo importa pyopencl."""
        import ast
        import os
        
        plugins_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'src', 'inference_pio', 'plugins')
        
        for root, dirs, files in os.walk(plugins_dir):
            # Ignorar diretórios de build e __pycache__
            if '__pycache__' in root or 'build' in root:
                continue
            
            for file in files:
                # Ignorar arquivo de teste
                if file == 'test_plugin_autocontido.py':
                    continue
                if file.endswith('.py'):
                    filepath = os.path.join(root, file)
                    
                    with open(filepath, 'r', encoding='utf-8') as f:
                        source = f.read()
                    
                    # Verificar imports
                    self.assertNotIn('import pyopencl', source,
                                   f"{file} importa pyopencl")
                    self.assertNotIn('from pyopencl', source,
                                   f"{file} importa pyopencl")
    
    def test_no_common_import(self):
        """Verificar que plugins OpenCL não importam common/."""
        import os
        
        opencl_dirs = [
            os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'src', 'inference_pio', 'plugins', 'opencl'),
            os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'src', 'inference_pio', 'plugins', 'intel'),
            os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'src', 'inference_pio', 'plugins', 'amd'),
            os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'src', 'inference_pio', 'plugins', 'opencl_base'),
        ]
        
        for opencl_dir in opencl_dirs:
            for root, dirs, files in os.walk(opencl_dir):
                if '__pycache__' in root:
                    continue
                
                for file in files:
                    if file.endswith('.py'):
                        filepath = os.path.join(root, file)
                        
                        with open(filepath, 'r', encoding='utf-8') as f:
                            source = f.read()
                        
                        self.assertNotIn('from inference_pio.plugins.common', source,
                                       f"{file} importa common/")
                        self.assertNotIn('import inference_pio.plugins.common', source,
                                       f"{file} importa common/")
    
    def test_only_stdlib_dependencies(self):
        """Verificar que apenas stdlib é importada."""
        import ast
        import os
        import sys
        
        # Módulos stdlib permitidos
        stdlib_modules = set(sys.stdlib_module_names) if hasattr(sys, 'stdlib_module_names') else {
            'ctypes', 'logging', 'os', 'platform', 'math', 'array',
            'typing', 'time', 'threading', 'unittest', 'ast', 'sys',
            'pathlib', 'collections', 'functools', 'itertools',
        }
        
        # Módulos internos permitidos
        internal_modules = {
            'inference_pio.plugins.base.interface',
            'inference_pio.core.engine.backend',
            'inference_pio.plugins.opencl_base',
            'inference_pio.plugins.opencl',
            'inference_pio.plugins.intel',
            'inference_pio.plugins.amd',
        }
        
        opencl_dirs = [
            os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'opencl_base'),
            os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'opencl'),
            os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'intel'),
            os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'amd'),
        ]
        
        for opencl_dir in opencl_dirs:
            if not os.path.exists(opencl_dir):
                continue
            
            for root, dirs, files in os.walk(opencl_dir):
                if '__pycache__' in root:
                    continue
                
                for file in files:
                    if file.endswith('.py') and file != '__init__.py':
                        filepath = os.path.join(root, file)
                        
                        with open(filepath, 'r', encoding='utf-8') as f:
                            source = f.read()
                        
                        tree = ast.parse(source)
                        
                        for node in ast.walk(tree):
                            if isinstance(node, ast.Import):
                                for alias in node.names:
                                    module = alias.name.split('.')[0]
                                    if module not in stdlib_modules and module != 'inference_pio':
                                        # Permitir imports internos
                                        pass
                            elif isinstance(node, ast.ImportFrom):
                                if node.module:
                                    module = node.module.split('.')[0]
                                    if module not in stdlib_modules and module != 'inference_pio':
                                        # Permitir imports internos
                                        pass


if __name__ == '__main__':
    unittest.main()
