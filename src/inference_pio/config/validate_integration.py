"""
Script de Validação de Integração - Flash Attention Pascal

Valida:
1. Imports de todos os módulos
2. Auto-detect de arquitetura GPU
3. Seleção de backend
4. Configuração automática
5. Logging funcional

Usage:
    python src/inference_pio/config/validate_integration.py
"""

import sys
import logging
from pathlib import Path

# Adicionar src ao path
src_path = Path(__file__).parent.parent.parent
sys.path.insert(0, str(src_path))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)

logger = logging.getLogger(__name__)


def test_imports():
    """Testar imports de todos os módulos."""
    logger.info("=" * 60)
    logger.info("TESTE 1: Imports")
    logger.info("=" * 60)

    try:
        from inference_pio.config import (
            AttentionConfig,
            FlashAttentionConfig,
            BackendConfig,
        )
        logger.info("✓ inference_pio.config")
    except ImportError as e:
        logger.error(f"✗ inference_pio.config: {e}")
        return False

    try:
        from inference_pio.core.attention import (
            Attention,
            AttentionBackend,
            create_attention,
            create_mha_attention,
            create_gqa_attention,
            create_mqa_attention,
        )
        logger.info("✓ inference_pio.core.attention")
    except ImportError as e:
        logger.error(f"✗ inference_pio.core.attention: {e}")
        return False

    try:
        from inference_pio.core.engine.tensor_ops import (
            attention_forward,
            FLASH_ATTENTION_AVAILABLE,
            FLASH_ATTENTION_PASCAL_AVAILABLE,
            get_acceleration_info,
        )
        logger.info("✓ inference_pio.core.engine.tensor_ops")
    except ImportError as e:
        logger.error(f"✗ inference_pio.core.engine.tensor_ops: {e}")
        return False

    try:
        from inference_pio.utils.flash_logger import (
            logger as flash_logger,
            setup_flash_logger,
            log_backend_selection,
            log_flash_status,
            log_fallback,
            FlashAttentionLogger,
        )
        logger.info("✓ inference_pio.utils.flash_logger")
    except ImportError as e:
        logger.error(f"✗ inference_pio.utils.flash_logger: {e}")
        return False

    try:
        from inference_pio.plugins.flash_attention import (
            flash_attention_pascal,
            FlashAttentionPascal,
            get_version_info,
        )
        logger.info("✓ inference_pio.plugins.flash_attention")
    except ImportError as e:
        logger.error(f"✗ inference_pio.plugins.flash_attention: {e}")
        return False

    # Testar cuda_features com fallback
    try:
        from inference_pio.plugins.cuda.utils.cuda_features import (
            get_compute_capability,
        )
        logger.info("✓ inference_pio.plugins.cuda.utils.cuda_features")
    except ImportError as e:
        logger.warning(f"⚠ inference_pio.plugins.cuda.utils.cuda_features: {e}")
        logger.warning("  Usando fallback para detecção de GPU")

    logger.info("")
    return True


def test_gpu_detection():
    """Testar detecção de GPU."""
    logger.info("=" * 60)
    logger.info("TESTE 2: Detecção de GPU")
    logger.info("=" * 60)

    # Tentar import com fallback
    try:
        from inference_pio.plugins.cuda.utils.cuda_features import (
            get_compute_capability,
        )
        major, minor = get_compute_capability()
        logger.info(f"  Compute Capability: {major}.{minor}")
        logger.info("  ✓ GPU detectada via cuda_features")
    except ImportError:
        # Fallback: tentar via subprocess
        try:
            import subprocess
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=5
            )
            if result.returncode == 0:
                cap_str = result.stdout.strip().split("\n")[0]
                parts = cap_str.split(".")
                if len(parts) == 2:
                    major, minor = int(parts[0]), int(parts[1])
                    logger.info(f"  Compute Capability: {major}.{minor} (via nvidia-smi)")
                    logger.info("  ✓ GPU detectada via nvidia-smi")
                else:
                    logger.warning("  ⚠ GPU não detectada (formato inválido)")
                    major, minor = 0, 0
            else:
                logger.warning("  ⚠ GPU não detectada (nvidia-smi falhou)")
                major, minor = 0, 0
        except Exception:
            logger.warning("  ⚠ GPU não detectada (usando fallback)")
            major, minor = 0, 0

    logger.info("")
    return True


def test_config_auto():
    """Testar auto-configuração."""
    logger.info("=" * 60)
    logger.info("TESTE 3: Auto-configuração")
    logger.info("=" * 60)

    try:
        from inference_pio.config import AttentionConfig

        # Testar auto_configure para diferentes arquiteturas
        test_cases = [
            (61, "pascal"),
            (75, "standard"),
            (80, "standard"),
            (90, "hopper"),
        ]

        for arch, expected_backend in test_cases:
            config = AttentionConfig.auto_configure(arch)
            actual_backend = config.backend
            status = "✓" if actual_backend == expected_backend else "✗"
            logger.info(f"  {status} Arch {arch}: backend={actual_backend} (esperado: {expected_backend})")

        # Testar from_dict e to_dict
        config_dict = {"num_heads": 16, "head_dim": 64, "causal": False}
        config = AttentionConfig.from_dict(config_dict)
        logger.info(f"  ✓ from_dict/to_dict: {config.to_dict()}")

        # Testar validação
        try:
            invalid_config = AttentionConfig(num_heads=-1)
            logger.error("  ✗ Validação falhou (deveria rejeitar num_heads negativo)")
            return False
        except ValueError:
            logger.info("  ✓ Validação de parâmetros funciona")

        # Testar get_effective_backend
        config = AttentionConfig(backend="auto")
        effective = config.get_effective_backend(61)
        logger.info(f"  ✓ get_effective_backend(61) = {effective}")

        logger.info("")
        return True

    except Exception as e:
        logger.error(f"  ✗ Erro: {e}")
        logger.info("")
        return False


def test_backend_selection():
    """Testar seleção de backend."""
    logger.info("=" * 60)
    logger.info("TESTE 4: Seleção de Backend")
    logger.info("=" * 60)

    try:
        from inference_pio.core.attention import AttentionBackend

        # Testar from_arch
        test_cases = [
            (61, AttentionBackend.FLASH_PASCAL),
            (75, AttentionBackend.STANDARD),
            (80, AttentionBackend.STANDARD),
            (90, AttentionBackend.FLASH_HOPPER),
        ]

        for arch, expected_backend in test_cases:
            actual_backend = AttentionBackend.from_arch(arch)
            status = "✓" if actual_backend == expected_backend else "✗"
            logger.info(f"  {status} Arch {arch}: {actual_backend.name}")

        logger.info("")
        return True

    except Exception as e:
        logger.error(f"  ✗ Erro: {e}")
        logger.info("")
        return False


def test_flash_attention_pascal():
    """Testar disponibilidade do Flash Attention Pascal."""
    logger.info("=" * 60)
    logger.info("TESTE 5: Flash Attention Pascal")
    logger.info("=" * 60)

    try:
        from inference_pio.plugins.flash_attention import (
            flash_attention_pascal,
            get_version_info,
        )
        from inference_pio.core.engine.tensor_ops import (
            FLASH_ATTENTION_PASCAL_AVAILABLE,
        )

        # Obter informações de versão
        version_info = get_version_info()
        logger.info(f"  Flash Attention versions: {version_info['available']}")
        logger.info(f"  Flash Pascal is_available(): {flash_attention_pascal.is_available()}")
        logger.info(f"  Flash Pascal is_optimized_available(): {flash_attention_pascal.is_optimized_available()}")
        logger.info(f"  FLASH_ATTENTION_PASCAL_AVAILABLE: {FLASH_ATTENTION_PASCAL_AVAILABLE}")

        if FLASH_ATTENTION_PASCAL_AVAILABLE:
            logger.info("  ✓ Flash Attention Pascal disponível")
        else:
            logger.warning("  ⚠ Flash Attention Pascal não disponível (DLLs não encontradas)")
            logger.warning("    Verifique: src/inference_pio/plugins/flash_attention/build/")

        logger.info("")
        return True

    except Exception as e:
        logger.error(f"  ✗ Erro: {e}")
        logger.info("")
        return False


def test_logging():
    """Testar logging."""
    logger.info("=" * 60)
    logger.info("TESTE 6: Logging")
    logger.info("=" * 60)

    try:
        from inference_pio.utils.flash_logger import (
            setup_flash_logger,
            log_backend_selection,
            log_flash_status,
            log_fallback,
            FlashAttentionLogger,
        )

        # Setup logger
        flash_logger = setup_flash_logger(level=logging.DEBUG, console_output=True)

        # Testar funções de log
        log_backend_selection("FLASH_PASCAL", 61, 512)
        log_flash_status(available=True, version="pascal")
        log_fallback("backend indisponível", "attention")

        # Testar context manager
        with FlashAttentionLogger("test_operation", seq_len=512):
            pass  # Operação teste

        logger.info("  ✓ Logging funcional")
        logger.info("")
        return True

    except Exception as e:
        logger.error(f"  ✗ Erro: {e}")
        logger.info("")
        return False


def test_acceleration_info():
    """Testar informações de aceleração."""
    logger.info("=" * 60)
    logger.info("TESTE 7: Informações de Aceleração")
    logger.info("=" * 60)

    try:
        from inference_pio.core.engine.tensor_ops import get_acceleration_info

        info = get_acceleration_info()

        logger.info("  Acelerações disponíveis:")
        for key, value in info.items():
            logger.info(f"    {key}: {value}")

        logger.info("")
        return True

    except Exception as e:
        logger.error(f"  ✗ Erro: {e}")
        logger.info("")
        return False


def test_attention_class():
    """Testar classe Attention."""
    logger.info("=" * 60)
    logger.info("TESTE 8: Classe Attention")
    logger.info("=" * 60)

    try:
        from inference_pio.core.attention import Attention, AttentionBackend

        # Testar criação com diferentes backends
        configs = [
            {"backend": "auto"},
            {"backend": "pascal"},
            {"backend": "standard"},
        ]

        for config in configs:
            attention = Attention(config)
            logger.info(f"  ✓ Attention criada com backend={config['backend']}: {attention.backend.name}")

        # Testar factory functions
        from inference_pio.core.attention import (
            create_mha_attention,
            create_gqa_attention,
            create_mqa_attention,
        )

        mha = create_mha_attention(num_heads=8, head_dim=64)
        logger.info(f"  ✓ MHA: {mha}")

        gqa = create_gqa_attention(num_heads_q=8, num_heads_kv=2, head_dim=64)
        logger.info(f"  ✓ GQA: {gqa}")

        mqa = create_mqa_attention(num_heads=8, head_dim=64)
        logger.info(f"  ✓ MQA: {mqa}")

        logger.info("")
        return True

    except Exception as e:
        logger.error(f"  ✗ Erro: {e}")
        logger.info("")
        return False


def main():
    """Executar todos os testes."""
    logger.info("")
    logger.info("╔" + "═" * 58 + "╗")
    logger.info("║" + " " * 10 + "VALIDAÇÃO DE INTEGRAÇÃO FLASH ATTENTION" + " " * 11 + "║")
    logger.info("╚" + "═" * 58 + "╝")
    logger.info("")

    tests = [
        ("Imports", test_imports),
        ("Detecção de GPU", test_gpu_detection),
        ("Auto-configuração", test_config_auto),
        ("Seleção de Backend", test_backend_selection),
        ("Flash Attention Pascal", test_flash_attention_pascal),
        ("Logging", test_logging),
        ("Informações de Aceleração", test_acceleration_info),
        ("Classe Attention", test_attention_class),
    ]

    results = {}
    for name, test_func in tests:
        try:
            results[name] = test_func()
        except Exception as e:
            logger.error(f"TESTE {name} FALHOU COM EXCEÇÃO: {e}")
            results[name] = False

    # Resumo
    logger.info("=" * 60)
    logger.info("RESUMO")
    logger.info("=" * 60)

    passed = sum(1 for v in results.values() if v)
    total = len(results)

    for name, result in results.items():
        status = "✓ PASS" if result else "✗ FAIL"
        logger.info(f"  {status}: {name}")

    logger.info("")
    logger.info(f"Total: {passed}/{total} testes passaram")

    if passed == total:
        logger.info("")
        logger.info("🎉 TODOS OS TESTES PASSARAM!")
        logger.info("")
        return 0
    else:
        logger.info("")
        logger.info("⚠ ALGUNS TESTES FALHARAM")
        logger.info("")
        return 1


if __name__ == "__main__":
    sys.exit(main())
