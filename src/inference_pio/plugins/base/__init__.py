"""
Base package for Inference-PIO plugins.

This package contains base interfaces and common functionality for all plugins.
"""

from .interface import IPlugin, IModelPlugin

__all__ = ["IPlugin", "IModelPlugin"]
