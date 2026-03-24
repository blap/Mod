"""
ModuleList - Container para módulos de rede neural.
Implementação interna sem dependências externas.
"""

class Module:
    """Classe base para módulos."""
    pass

class ModuleList:
    """Lista de módulos."""
    def __init__(self, modules=None):
        self._modules = modules or []
    
    def __getitem__(self, idx):
        return self._modules[idx]
    
    def __len__(self):
        return len(self._modules)
    
    def __iter__(self):
        return iter(self._modules)
    
    def append(self, module):
        self._modules.append(module)
