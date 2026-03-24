"""
Standardized Benchmark for Qwen3-0.6B - Multi-Backend Support
Tests:
1. Thinking Mode (Standard)
2. Non-Thinking Mode
3. Math Prompting
4. MCQ Prompting

Supports: CPU, CUDA, OpenCL Intel, OpenCL AMD
Uses real model from H: drive when available.

Updated: 2026-03-12 - Added Inferencer API support, improved TPS measurement
"""

from ..utils.prompt_utils import (
    apply_chat_template,
    format_math_prompt,
    format_mcq_prompt,
)
import json
import os
import sys
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional


def get_memory_mb():
    """Obter memória do processo em MB."""
    try:
        import resource
        usage = resource.getrusage(resource.RUSAGE_SELF)
        return usage.ru_maxrss / 1024  # KB para MB
    except Exception:
        return 0.0
