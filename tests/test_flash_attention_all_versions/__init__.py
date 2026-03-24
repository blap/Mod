"""
Testes de Flash Attention - Todas as Versões (V1, V2, V3, V4).

Este pacote contém testes abrangentes para validar as 4 versões do Flash Attention
com 15 otimizações cada.

Módulos:
- test_correctness_v1_v2_v3_v4: Testes de corretude funcional
- test_equivalence: Validação de equivalência entre versões
- test_edge_cases: Casos de borda e testes de estresse
- test_optimizations: Validação das 15 otimizações individuais

Autor: Inference PIO Team
Data: 2026-03-17
"""

__version__ = "1.0.0"
__author__ = "Inference PIO Team"

# Configurações de teste
RANDOM_SEED = 42
FP32_REL_TOL = 1e-5
FP32_ABS_TOL = 1e-6

# Imports úteis para testes
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.parent
BUILD_DIR = PROJECT_ROOT / "build"
