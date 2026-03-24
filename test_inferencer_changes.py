#!/usr/bin/env python3
"""
Teste isolado das modificações do Inferencer.

Valida apenas:
1. Imports adicionados
2. Assinatura do __init__ com parâmetro config
3. Método generate() atualizado
4. Métodos _forward_attention_layer e helpers
"""

import sys
import ast
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def test_imports():
    """Test 1: Verificar imports adicionados."""
    print("\n" + "="*60)
    print("TEST 1: Imports")
    print("="*60)
    
    with open(r"C:\Users\Admin\Documents\GitHub\Mod\src\inference_pio\models\qwen3_vl_2b\inferencer.py", "r", encoding="utf-8") as f:
        content = f.read()
    
    required_imports = [
        "from inference_pio.models.qwen3_vl_2b.utils.auto_config import AutoConfig, InferencerConfig",
        "from inference_pio.plugins.flash_attention.plugin import FlashAttentionPlugin",
        "from inference_pio.plugins.cpu.cpp_tensor_ops_wrapper import cpp_tensor_ops",
    ]
    
    all_found = True
    for imp in required_imports:
        if imp in content:
            print(f"✓ Import encontrado: {imp[:60]}...")
        else:
            print(f"✗ Import faltando: {imp[:60]}...")
            all_found = False
    
    return all_found


def test_init_signature():
    """Test 2: Verificar assinatura do __init__."""
    print("\n" + "="*60)
    print("TEST 2: __init__ signature")
    print("="*60)
    
    with open(r"C:\Users\Admin\Documents\GitHub\Mod\src\inference_pio\models\qwen3_vl_2b\inferencer.py", "r", encoding="utf-8") as f:
        content = f.read()
    
    # Verificar parâmetro config
    if "config: Optional[InferencerConfig] = None" in content:
        print("✓ Parâmetro config adicionado ao __init__")
    else:
        print("✗ Parâmetro config faltando no __init__")
        return False
    
    # Verificar auto-config
    if "AutoConfig.configure_for_hardware()" in content:
        print("✓ AutoConfig.configure_for_hardware() chamado")
    else:
        print("✗ AutoConfig.configure_for_hardware() não encontrado")
        return False
    
    # Verificar integração FlashAttention
    if "self.flash_attention = FlashAttentionPlugin()" in content:
        print("✓ FlashAttentionPlugin inicializado")
    else:
        print("✗ FlashAttentionPlugin não encontrado")
        return False
    
    # Verificar integração CppTensorOps
    if "self.cpp_ops = cpp_tensor_ops" in content:
        print("✓ CppTensorOps integrado")
    else:
        print("✗ CppTensorOps não encontrado")
        return False
    
    return True


def test_generate_method():
    """Test 3: Verificar método generate()."""
    print("\n" + "="*60)
    print("TEST 3: generate() method")
    print("="*60)
    
    with open(r"C:\Users\Admin\Documents\GitHub\Mod\src\inference_pio\models\qwen3_vl_2b\inferencer.py", "r", encoding="utf-8") as f:
        content = f.read()
    
    checks = [
        ("Token cache lookup", "if self.config.use_token_cache and self.token_cache:"),
        ("KV cache reset", "if self.config.use_kv_cache and self.kv_cache:"),
        ("Continuous batching", "if self.config.use_continuous_batching and isinstance(text, list)"),
        ("Speculative decoding", "if self.config.use_speculative_decoding and self.draft_model:"),
        ("_generate_standard call", "tokens = self._generate_standard("),
        ("Token cache set", "self.token_cache.set(input_ids, tokens)"),
    ]
    
    all_passed = True
    for name, pattern in checks:
        if pattern in content:
            print(f"✓ {name}")
        else:
            print(f"✗ {name}")
            all_passed = False
    
    return all_passed


def test_forward_attention_layer():
    """Test 4: Verificar método _forward_attention_layer()."""
    print("\n" + "="*60)
    print("TEST 4: _forward_attention_layer() method")
    print("="*60)
    
    with open(r"C:\Users\Admin\Documents\GitHub\Mod\src\inference_pio\models\qwen3_vl_2b\inferencer.py", "r", encoding="utf-8") as f:
        content = f.read()
    
    checks = [
        ("Método existe", "def _forward_attention_layer("),
        ("FlashAttention check", "if self.config.use_flash_attention and self.flash_attention:"),
        ("FlashAttention forward", "self.flash_attention.forward(Q, K, V, causal=True)"),
        ("Fallback padrão", "return self._forward_standard_attention(q, k, v)"),
        ("Helper _get_qkv", "def _get_qkv("),
        ("Helper _tensor_to_list", "def _tensor_to_list("),
        ("Helper _reshape_for_attention", "def _reshape_for_attention("),
        ("Helper _reshape_from_attention", "def _reshape_from_attention("),
        ("Helper _forward_standard_attention", "def _forward_standard_attention("),
    ]
    
    all_passed = True
    for name, pattern in checks:
        if pattern in content:
            print(f"✓ {name}")
        else:
            print(f"✗ {name}")
            all_passed = False
    
    return all_passed


def test_generate_standard():
    """Test 5: Verificar método _generate_standard()."""
    print("\n" + "="*60)
    print("TEST 5: _generate_standard() method")
    print("="*60)
    
    with open(r"C:\Users\Admin\Documents\GitHub\Mod\src\inference_pio\models\qwen3_vl_2b\inferencer.py", "r", encoding="utf-8") as f:
        content = f.read()
    
    if "def _generate_standard(" in content:
        print("✓ _generate_standard() existe")
        
        # Verificar se chama _forward_pass
        if "logits = self._forward_pass(current_ids)" in content:
            print("✓ Chama _forward_pass")
        else:
            print("✗ Não chama _forward_pass")
            return False
        
        # Verificar se chama _sample_logits
        if "self._sample_logits(" in content:
            print("✓ Chama _sample_logits")
        else:
            print("✗ Não chama _sample_logits")
            return False
        
        return True
    else:
        print("✗ _generate_standard() não encontrado")
        return False


def test_syntax():
    """Test 6: Verificar sintaxe Python."""
    print("\n" + "="*60)
    print("TEST 6: Python syntax")
    print("="*60)
    
    try:
        with open(r"C:\Users\Admin\Documents\GitHub\Mod\src\inference_pio\models\qwen3_vl_2b\inferencer.py", "r", encoding="utf-8") as f:
            content = f.read()
        
        ast.parse(content)
        print("✓ Sintaxe Python válida")
        return True
        
    except SyntaxError as e:
        print(f"✗ Erro de sintaxe: {e}")
        return False


def main():
    """Executar todos os testes."""
    print("\n" + "="*60)
    print("TESTES DE MODIFICAÇÕES - INFERENCER")
    print("="*60)
    
    results = []
    
    results.append(("Imports", test_imports()))
    results.append(("__init__ signature", test_init_signature()))
    results.append(("generate() method", test_generate_method()))
    results.append(("_forward_attention_layer()", test_forward_attention_layer()))
    results.append(("_generate_standard()", test_generate_standard()))
    results.append(("Python syntax", test_syntax()))
    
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
        print("\n✓ TODAS AS MODIFICAÇÕES FORAM IMPLEMENTADAS!")
        return 0
    else:
        print(f"\n✗ {total - passed} teste(s) falharam")
        return 1


if __name__ == "__main__":
    sys.exit(main())
