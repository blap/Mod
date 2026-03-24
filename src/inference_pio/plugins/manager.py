"""
Plugin Manager System for Inference-PIO
Dependency-Free
Supports Auto-Optimization for heterogeneous compute.
"""

import ctypes
import importlib
import importlib.util
import inspect
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from .base.hardware_analyzer import HardwareAnalyzer
from .base.interface import IModelPlugin as ModelPluginInterface
from .base.security_manager import ResourceLimits, SecurityLevel
from ..core.engine.backend import HAS_CPU, HAS_CUDA
from .base.gpu_interface import GPUHardwareInterface

logger = logging.getLogger(__name__)
  
  
class PluginManager:  
    def __init__(self):  
        self.active_backends = {}  
  
_instance = None  
  
def get_plugin_manager():  
    global _instance  
    if _instance is None:  
        _instance = PluginManager()  
    return _instance 
