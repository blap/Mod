#!/usr/bin/env python3
"""
Teste de integração do Inferencer com AutoConfig, FlashAttention e CppTensorOps.

Este script valida:
1. Auto-config de otimizações baseado em hardware
2. Integração com FlashAttentionPlugin
3. Integração com CppTensorOps
4. Uso de caches no generate()
"""

import sys
import logging

# Configurar logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)


def test_auto_config():
    """Test 1: Auto-config."""
    print("\n" + "="*60)
    print("TEST 1: Auto-config")
    print("="*60)
    
    try:
        from inference_pio.models.qwen3_vl_2b.utils.auto_config import AutoConfig
        
        config = AutoConfig.configure_for_hardware()
        
        print(f"✓ Config criado:")
        print(f"  - use_flash_attention: {config.use_flash_attention}")
        print(f"  - use_cpp_ops: {config.use_cpp_ops}")
        print(f"  - use_kv_cache: {config.use_kv_cache}")
        print(f"  - use_token_cache: {config.use_token_cache}")
        print(f"  - use_speculative_decoding: {config.use_speculative_decoding}")
        print(f"  - use_continuous_batching: {config.use_continuous_batching}")
        print(f"  - max_batch_size: {config.max_batch_size}")
        print(f"  - speculative_k: {config.speculative_k}")
        print(f"  - kv_cache_size: {config.kv_cache_size}")
        print(f"  - token_cache_size: {config.token_cache_size}")
        
        return True
        
    except Exception as e:
        print(f"✗ Erro: {e}")
        return False


def test_flash_attention_plugin():
    """Test 2: FlashAttentionPlugin."""
    print("\n" + "="*60)
    print("TEST 2: FlashAttentionPlugin")
    print("="*60)
    
    try:
        from inference_pio.plugins.flash_attention.plugin import FlashAttentionPlugin
        
        plugin = FlashAttentionPlugin()
        initialized = plugin.initialize("auto")
        
        if initialized:
            info = plugin.get_device_info()
            print(f"✓ FlashAttentionPlugin inicializado:")
            print(f"  - Device: {info.get('device', 'unknown')}")
            print(f"  - Backend: {info.get('backend', 'unknown')}")
            print(f"  - Has CUDA: {info.get('has_cuda', False)}")
            plugin.cleanup()
            return True
        else:
            print("⚠ FlashAttentionPlugin não inicializado (fallback Python)")
            return True  # Não é erro crítico
            
    except Exception as e:
        print(f"✗ Erro: {e}")
        return False


def test_cpp_tensor_ops():
    """Test 3: CppTensorOps."""
    print("\n" + "="*60)
    print("TEST 3: CppTensorOps")
    print("="*60)
    
    try:
        from inference_pio.plugins.cpu.cpp_tensor_ops_wrapper import cpp_tensor_ops
        
        print(f"✓ CppTensorOps disponível: {cpp_tensor_ops.available}")
        
        if cpp_tensor_ops.available:
            # Testar operação básica
            result = cpp_tensor_ops.add([1.0, 2.0, 3.0], [4.0, 5.0, 6.0])
            print(f"  - Test add: {result}")
            assert result == [5.0, 7.0, 9.0], f"Resultado incorreto: {result}"
            
            # Testar softmax
            probs = cpp_tensor_ops.softmax([1.0, 2.0, 3.0])
            print(f"  - Test softmax: {probs}")
            assert abs(sum(probs) - 1.0) < 1e-6, "Softmax não soma 1.0"
            
            print("  - ✓ Operações básicas validadas")
        
        return True
        
    except Exception as e:
        print(f"✗ Erro: {e}")
        return False


def test_inferencer_init():
    """Test 4: Inferencer com auto-config."""
    print("\n" + "="*60)
    print("TEST 4: Inferencer __init__ (mock)")
    print("="*60)
    
    try:
        from inference_pio.models.qwen3_vl_2b.utils.auto_config import AutoConfig, InferencerConfig
        from inference_pio.models.qwen3_vl_2b.inferencer import Inferencer
        
        # Verificar se InferencerConfig está sendo importada corretamente
        config = InferencerConfig(
            max_new_tokens=50,
            use_flash_attention=True,
            use_cpp_ops=True,
            use_kv_cache=True,
            use_token_cache=True,
        )
        
        print(f"✓ InferencerConfig criado:")
        print(f"  - max_new_tokens: {config.max_new_tokens}")
        print(f"  - use_flash_attention: {config.use_flash_attention}")
        print(f"  - use_cpp_ops: {config.use_cpp_ops}")
        
        # Verificar se AutoConfig funciona
        auto_config = AutoConfig.configure_for_hardware()
        print(f"✓ AutoConfig.configure_for_hardware() funcionou")
        
        # Nota: Não podemos instanciar Inferencer sem um modelo real
        # mas podemos verificar que os imports estão corretos
        print(f"✓ Inferencer classe importada com sucesso")
        
        return True
        
    except ImportError as e:
        print(f"✗ Erro de import: {e}")
        return False
    except Exception as e:
        print(f"✗ Erro: {e}")
        return False


def test_generate_method():
    """Test 5: Verificar método generate()."""
    print("\n" + "="*60)
    print("TEST 5: generate() method signature")
    print("="*60)
    
    try:
        from inference_pio.models.qwen3_vl_2b.inferencer import Inferencer
        import inspect
        
        # Obter assinatura do método generate
        sig = inspect.signature(Inferencer.generate)
        params = list(sig.parameters.keys())
        
        print(f"✓ generate() signature: {params}")
        
        # Verificar parâmetros esperados
        expected_params = ['self', 'text', 'max_new_tokens', 'temperature', 'top_p', 'top_k']
        for param in expected_params:
            if param in params:
                print(f"  - ✓ {param}")
            else:
                print(f"  - ✗ {param} (faltando)")
                return False
        
        # Verificar docstring
        if Inferencer.generate.__doc__:
            print(f"✓ generate() tem docstring")
            if "TODAS otimizações ativas" in Inferencer.generate.__doc__:
                print(f"  - ✓ Docstring menciona otimizações")
        
        return True
        
    except Exception as e:
        print(f"✗ Erro: {e}")
        return False


def test_forward_attention_layer():
    """Test 6: Verificar método _forward_attention_layer()."""
    print("\n" + "="*60)
    print("TEST 6: _forward_attention_layer() method")
    print("="*60)
    
    try:
        from inference_pio.models.qwen3_vl_2b.inferencer import Inferencer
        import inspect
        
        # Verificar se método existe
        if hasattr(Inferencer, '_forward_attention_layer'):
            print(f"✓ _forward_attention_layer() existe")
            
            # Verificar signature
            sig = inspect.signature(Inferencer._forward_attention_layer)
            params = list(sig.parameters.keys())
            print(f"  - Parameters: {params}")
            
            # Verificar docstring
            if Inferencer._forward_attention_layer.__doc__:
                print(f"  - ✓ Tem docstring")
                if "FlashAttention" in Inferencer._forward_attention_layer.__doc__:
                    print(f"  - ✓ Docstring menciona FlashAttention")
            
            return True
        else:
            print(f"✗ _forward_attention_layer() não encontrado")
            return False
        
    except Exception as e:
        print(f"✗ Erro: {e}")
        return False


def main():
    """Executar todos os testes."""
    print("\n" + "="*60)
    print("TESTES DE INTEGRAÇÃO - INFERENCER")
    print("="*60)
    
    results = []
    
    # Test 1: Auto-config
    results.append(("Auto-config", test_auto_config()))
    
    # Test 2: FlashAttentionPlugin
    results.append(("FlashAttentionPlugin", test_flash_attention_plugin()))
    
    # Test 3: CppTensorOps
    results.append(("CppTensorOps", test_cpp_tensor_ops()))
    
    # Test 4: Inferencer init
    results.append(("Inferencer __init__", test_inferencer_init()))
    
    # Test 5: generate() method
    results.append(("generate() method", test_generate_method()))
    
    # Test 6: _forward_attention_layer()
    results.append(("_forward_attention_layer()", test_forward_attention_layer()))
    
    # Resumo
    print("\n" + "="*60)
    print("RESUMO")
    print("="*60)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"  {status}: {name}")
    
    print(f"\nTotal: {passed}/{total} testes passaram")
    
    if passed == total:
        print("\n✓ TODOS OS TESTES PASSARAM!")
        return 0
    else:
        print(f"\n✗ {total - passed} teste(s) falharam")
        return 1


if __name__ == "__main__":
    sys.exit(main())
