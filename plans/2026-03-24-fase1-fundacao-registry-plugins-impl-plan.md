# Plano de Implementação: Fase 1 - Fundação (Registry de Plugins + Interfaces)

**Data:** 2026-03-24  
**Task Complexity:** medium  
**Design Depth:** standard  
**Workflow Mode:** standard

---

## Plano de Implementação

### Visão Geral

Este plano implementa a infraestrutura fundamental para o sistema de plugins autocontidos do Inference-PIO. A Fase 1 estabelece:

1. **Registry de Plugins**: Sistema de descoberta e carregamento automático de plugins
2. **Interfaces Claras**: Contratos bem definidos para todos os plugins
3. **Estrutura de Testes**: Infraestrutura de teste padronizada por plugin
4. **Validação Zero Dependencies**: Garantia de que plugins não importam código externo

**Total de Fases:** 4  
**Agentes Envolvidos:** `architect`, `coder`, `tester`, `code_reviewer`  
**Estimativa de Esforço:** 2-3 horas

---

## Grafo de Dependências

```
┌─────────────────────────────────────────────────────────────┐
│  Fase 1: Interfaces (plugins/interfaces/)                   │
│  - i_plugin.py (IPlugin)                                    │
│  - i_gpu_plugin.py (IGPUPlugin)                             │
│  Status: dependencies_exist                                 │
└─────────────────────────────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────┐
│  Fase 2: Registry (core/plugin_registry.py)                 │
│  - PluginRegistry class                                     │
│  - Descoberta via importlib                                 │
│  - Validação de interfaces                                  │
│  blocked_by: [1]                                            │
└─────────────────────────────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────┐
│  Fase 3: Estrutura de Testes por Plugin                     │
│  - tests/__init__.py por plugin                             │
│  - test_plugin.py básico por plugin                         │
│  - README.md de testes                                      │
│  blocked_by: [1]                                            │
└─────────────────────────────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────┐
│  Fase 4: Validação e Integração                             │
│  - Validar descoberta de plugins                            │
│  - Executar todos testes existentes                         │
│  - Validar zero dependências externas                       │
│  blocked_by: [2, 3]                                         │
└─────────────────────────────────────────────────────────────┘
```

**Oportunidades de Paralelismo:**
- **Fase 2 e Fase 3** podem rodar em paralelo (não compartilham arquivos)
- **Fase 4** é sequencial (depende de 2 e 3 completas)

---

## Tabela de Estratégia de Execução

| Fase | Agente Primário | Agente Secundário | Arquivos Criados | Arquivos Modificados | Execução |
|------|-----------------|-------------------|------------------|----------------------|----------|
| 1 | `architect` | - | 2 (interfaces) | 0 | Sequencial |
| 2 | `coder` | - | 1 (registry) | 0 | Sequencial |
| 3 | `tester` | - | 15+ (testes por plugin) | 0 | Parável por plugin |
| 4 | `tester` | `code_reviewer` | 1 (relatório) | 0 | Sequencial |

---

## Detalhes das Fases

### Fase 1: Interfaces Claras

**Objetivo:** Criar módulo de interfaces bem definido para todos os plugins.

**Agente:** `architect`

**Bloqueada por:** Nenhuma (fase inicial)

**Arquivos a Criar:**

| Arquivo | Propósito |
|---------|-----------|
| `plugins/interfaces/__init__.py` | Pacote de interfaces |
| `plugins/interfaces/i_plugin.py` | Interface IPlugin (nova versão consolidada) |
| `plugins/interfaces/i_gpu_plugin.py` | Interface IGPUPlugin para plugins GPU |

**Detalhes de Implementação:**

#### `plugins/interfaces/i_plugin.py`

```python
"""Interfaces base para plugins do Inference-PIO."""

from abc import ABC, abstractmethod
from typing import Any, Dict


class IPlugin(ABC):
    """Interface base para TODOS os plugins de hardware."""

    @abstractmethod
    def initialize(self, **kwargs) -> bool:
        """Inicializa o plugin e seus recursos."""
        pass

    @abstractmethod
    def cleanup(self) -> None:
        """Libera recursos e faz limpeza."""
        pass

    @abstractmethod
    def get_device_info(self) -> Dict[str, Any]:
        """Retorna informações sobre o dispositivo."""
        pass
```

#### `plugins/interfaces/i_gpu_plugin.py`

```python
"""Interface para plugins GPU com operações de memória."""

from abc import abstractmethod
from typing import Any

from .i_plugin import IPlugin


class IGPUPlugin(IPlugin, ABC):
    """Interface para plugins que gerenciam memória GPU."""

    @abstractmethod
    def allocate(self, size_bytes: int) -> Any:
        """Aloca memória no dispositivo."""
        pass

    @abstractmethod
    def free(self, ptr: Any) -> None:
        """Libera memória alocada."""
        pass

    @abstractmethod
    def memcpy_h2d(self, dst: Any, src: Any, size: int) -> None:
        """Copia dados Host → Device."""
        pass

    @abstractmethod
    def memcpy_d2h(self, dst: Any, src: Any, size: int) -> None:
        """Copia dados Device → Host."""
        pass

    @abstractmethod
    def synchronize(self) -> None:
        """Sincroniza dispositivo."""
        pass
```

**Critérios de Validação:**

```bash
# Validar sintaxe Python
python -m py_compile plugins/interfaces/i_plugin.py
python -m py_compile plugins/interfaces/i_gpu_plugin.py

# Validar imports
python -c "from plugins.interfaces import IPlugin, IGPUPlugin"
```

**Risco:** BAIXO - Interfaces são definições abstratas, sem lógica complexa.

---

### Fase 2: Registry de Plugins

**Objetivo:** Criar sistema de descoberta e carregamento automático de plugins.

**Agente:** `coder`

**Bloqueada por:** Fase 1 (interfaces devem existir primeiro)

**Arquivos a Criar:**

| Arquivo | Propósito |
|---------|-----------|
| `core/plugin_registry.py` | PluginRegistry com descoberta dinâmica |

**Detalhes de Implementação:**

#### `core/plugin_registry.py`

```python
"""Registry de Plugins com descoberta automática."""

import importlib.util
import logging
from pathlib import Path
from typing import Dict, List, Optional, Type

from plugins.interfaces.i_plugin import IPlugin

logger = logging.getLogger(__name__)


class PluginRegistry:
    """
    Registry para descoberta e carregamento de plugins.

    Features:
    - Descoberta dinâmica via importlib (stdlib, zero imports hardcoded)
    - Registro por nome (cpu, cuda, opencl, opencl_intel, opencl_amd)
    - Validação de interface (garante que plugin implementa IPlugin)
    - Zero dependências externas
    """

    def __init__(self):
        self._plugins: Dict[str, Type[IPlugin]] = {}
        self._instances: Dict[str, IPlugin] = {}

    def discover_plugins(self, plugin_dir: Path) -> Dict[str, Type[IPlugin]]:
        """
        Descobre plugins em um diretório.

        Args:
            plugin_dir: Diretório contendo subdiretórios de plugins

        Returns:
            Dict mapeando nome do plugin para classe
        """
        discovered = {}

        if not plugin_dir.exists():
            logger.warning(f"Plugin directory not found: {plugin_dir}")
            return discovered

        for item in plugin_dir.iterdir():
            if not item.is_dir():
                continue

            # Ignorar diretórios especiais
            if item.name.startswith('_') or item.name.startswith('.'):
                continue

            # Tentar carregar plugin.py do diretório
            plugin_file = item / "plugin.py"
            if plugin_file.exists():
                try:
                    plugin_class = self._load_plugin_from_file(item.name, plugin_file)
                    if plugin_class:
                        discovered[item.name] = plugin_class
                        logger.info(f"Discovered plugin: {item.name}")
                except Exception as e:
                    logger.error(f"Failed to load plugin {item.name}: {e}")

        self._plugins.update(discovered)
        return discovered

    def _load_plugin_from_file(
        self,
        name: str,
        file_path: Path
    ) -> Optional[Type[IPlugin]]:
        """
        Carrega classe Plugin de um arquivo.

        Args:
            name: Nome do plugin
            file_path: Caminho para arquivo plugin.py

        Returns:
            Classe do plugin ou None
        """
        spec = importlib.util.spec_from_file_location(
            f"inference_pio.plugins.{name}.plugin",
            str(file_path)
        )

        if spec is None or spec.loader is None:
            return None

        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        # Encontrar classe que herda de IPlugin
        for attr_name in dir(module):
            attr = getattr(module, attr_name)
            if (
                isinstance(attr, type)
                and issubclass(attr, IPlugin)
                and attr is not IPlugin
                and attr_name.endswith("Plugin")
            ):
                return attr

        return None

    def get_plugin(self, name: str) -> Optional[IPlugin]:
        """
        Obtém instância de plugin por nome.

        Args:
            name: Nome do plugin (cpu, cuda, opencl, etc.)

        Returns:
            Instância do plugin ou None
        """
        if name in self._instances:
            return self._instances[name]

        if name not in self._plugins:
            logger.warning(f"Plugin not found: {name}")
            return None

        plugin_class = self._plugins[name]
        instance = plugin_class()
        self._instances[name] = instance
        return instance

    def register_plugin(self, name: str, plugin_class: Type[IPlugin]) -> None:
        """
        Registra um plugin manualmente.

        Args:
            name: Nome do plugin
            plugin_class: Classe do plugin
        """
        if not issubclass(plugin_class, IPlugin):
            raise TypeError(f"Plugin must implement IPlugin, got {plugin_class}")

        self._plugins[name] = plugin_class
        logger.info(f"Registered plugin: {name}")

    def list_plugins(self) -> List[str]:
        """
        Lista todos os plugins registrados.

        Returns:
            Lista de nomes de plugins
        """
        return list(self._plugins.keys())

    def clear(self) -> None:
        """Limpa registry e instâncias."""
        # Fazer cleanup das instâncias
        for instance in self._instances.values():
            try:
                instance.cleanup()
            except Exception:
                pass

        self._plugins.clear()
        self._instances.clear()


# Singleton global
_registry: Optional[PluginRegistry] = None


def get_registry() -> PluginRegistry:
    """Obtém instância singleton do registry."""
    global _registry
    if _registry is None:
        _registry = PluginRegistry()
    return _registry
```

**Critérios de Validação:**

```bash
# Testar descoberta de plugins
python -c "
from core.plugin_registry import PluginRegistry
from pathlib import Path

registry = PluginRegistry()
plugins = registry.discover_plugins(Path('src/inference_pio/plugins'))
print(f'Discovered: {list(plugins.keys())}')
"

# Validar imports
python -m py_compile core/plugin_registry.py
```

**Risco:** MÉDIO - Descoberta dinâmica pode falhar se estrutura de diretórios mudar.

---

### Fase 3: Estrutura de Testes por Plugin

**Objetivo:** Criar estrutura de testes padronizada para cada plugin.

**Agente:** `tester`

**Bloqueada por:** Fase 1 (interfaces necessárias para testes)

**Arquivos a Criar (por plugin: cpu, cuda, opencl, opencl_intel, opencl_amd):**

| Arquivo | Propósito |
|---------|-----------|
| `plugins/<name>/tests/__init__.py` | Pacote de testes |
| `plugins/<name>/tests/test_plugin.py` | Teste básico de inicialização |
| `plugins/<name>/tests/README.md` | Instruções de execução |

**Total de arquivos:** ~15 arquivos (3 por plugin × 5 plugins)

**Detalhes de Implementação:**

#### Template `tests/__init__.py`

```python
"""Tests for <NAME> plugin."""
```

#### Template `tests/test_plugin.py`

```python
"""
Testes básicos para <NAME>Plugin.

Executar:
    python -m unittest discover -s plugins/<name>/tests
"""

import unittest
from pathlib import Path
import sys

# Adicionar path para imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))


class Test<NAME>PluginInitialization(unittest.TestCase):
    """Testes para inicialização do plugin."""

    def test_plugin_import(self):
        """Testa se o plugin pode ser importado."""
        try:
            # Import específico por plugin
            if "<NAME>" == "cpu":
                from inference_pio.plugins.cpu.plugin import CPUPlugin as Plugin
            elif "<NAME>" == "cuda":
                from inference_pio.plugins.cuda.plugin import CUDAPlugin as Plugin
            elif "<NAME>" == "opencl":
                from inference_pio.plugins.opencl.plugin import OpenCLPlugin as Plugin
            else:
                self.skipTest(f"Plugin <NAME> not implemented yet")

            self.assertTrue(True)
        except ImportError as e:
            self.fail(f"Não foi possível importar plugin: {e}")

    def test_plugin_implements_iplugin(self):
        """Testa se plugin implementa IPlugin."""
        from inference_pio.plugins.interfaces.i_plugin import IPlugin
        # Import específico por plugin (mesmo padrão acima)

        self.assertTrue(issubclass(Plugin, IPlugin))

    def test_initialize_returns_bool(self):
        """Testa se initialize() retorna boolean."""
        # Import específico por plugin
        plugin = Plugin()
        result = plugin.initialize()
        self.assertIsInstance(result, bool)

    def test_get_device_info_returns_dict(self):
        """Testa se get_device_info() retorna dict."""
        # Import específico por plugin
        plugin = Plugin()
        plugin.initialize()
        info = plugin.get_device_info()
        self.assertIsInstance(info, dict)
        self.assertIn("device", info)

    def test_cleanup_does_not_raise(self):
        """Testa se cleanup() não levanta exceções."""
        # Import específico por plugin
        plugin = Plugin()
        plugin.initialize()

        try:
            plugin.cleanup()
        except Exception as e:
            self.fail(f"cleanup() levantou exceção: {e}")


if __name__ == "__main__":
    unittest.main()
```

#### Template `tests/README.md`

```markdown
# Testes do Plugin <NAME>

## Executar Testes

```bash
# Executar todos os testes do plugin
python -m unittest discover -s plugins/<name>/tests

# Executar com verbose
python -m unittest discover -s plugins/<name>/tests -v

# Executar teste específico
python -m unittest plugins.<name>.tests.test_plugin.Test<NAME>PluginInitialization.test_initialize_returns_bool
```

## Requisitos

- Python 3.8+
- unittest (stdlib)
- Zero dependências externas

## Estrutura de Testes

- `test_plugin.py`: Testes básicos de inicialização e interface
- Testes específicos do plugin (ex: `test_cpu_kernels.py`, `test_cuda_memory.py`)

## Validação de Zero Dependências

```bash
# Verificar imports externos
python scripts/verify_zero_deps.py plugins/<name>/plugin.py
```
```

**Critérios de Validação:**

```bash
# Executar testes para cada plugin
for plugin in cpu cuda opencl; do
    echo "Testing $plugin..."
    python -m unittest discover -s src/inference_pio/plugins/$plugin/tests -v
done
```

**Risco:** BAIXO - Testes são simples e seguem padrão existente.

---

### Fase 4: Validação e Integração

**Objetivo:** Validar que toda a infraestrutura funciona corretamente.

**Agente:** `tester` (primário), `code_reviewer` (secundário)

**Bloqueada por:** Fases 2 e 3

**Arquivos a Criar:**

| Arquivo | Propósito |
|---------|-----------|
| `FASE1_VALIDACAO_REPORT.md` | Relatório de validação da Fase 1 |

**Critérios de Validação:**

#### 1. Registry Descobre Todos Plugins

```bash
python -c "
from core.plugin_registry import get_registry
from pathlib import Path

registry = get_registry()
plugins = registry.discover_plugins(Path('src/inference_pio/plugins'))

expected = {'cpu', 'cuda', 'opencl'}
discovered = set(plugins.keys())

print(f'Expected: {expected}')
print(f'Discovered: {discovered}')
print(f'Missing: {expected - discovered}')
print(f'Extra: {discovered - expected}')

assert expected.issubset(discovered), f'Missing plugins: {expected - discovered}'
print('✓ All expected plugins discovered')
"
```

#### 2. Interfaces Não Quebram Implementações

```bash
python -c "
from inference_pio.plugins.interfaces.i_plugin import IPlugin
from inference_pio.plugins.cpu.plugin import CPUPlugin
from inference_pio.plugins.cuda.plugin import CUDAPlugin
from inference_pio.plugins.opencl.plugin import OpenCLPlugin

for PluginClass in [CPUPlugin, CUDAPlugin, OpenCLPlugin]:
    assert issubclass(PluginClass, IPlugin), f'{PluginClass.__name__} does not implement IPlugin'
    print(f'✓ {PluginClass.__name__} implements IPlugin')
"
```

#### 3. 100% Testes Existentes Passam

```bash
# Executar todos os testes existentes
python -m unittest discover -s src/inference_pio/plugins -p "test_*.py" -v
```

#### 4. Zero Imports Externos Validado

```bash
# Usar script existente de validação
python scripts/verify_zero_deps.py src/inference_pio/plugins/cpu/plugin.py
python scripts/verify_zero_deps.py src/inference_pio/plugins/cuda/plugin.py
python scripts/verify_zero_deps.py src/inference_pio/plugins/opencl/plugin.py
```

**Arquivos de Validação:**

O script `scripts/verify_zero_deps.py` já existe e deve ser reutilizado.

**Risco:** MÉDIO - Pode haver dependências acidentais que precisam ser corrigidas.

---

## Inventário de Arquivos

### Fase 1: Interfaces

| Arquivo | Fase | Propósito |
|---------|------|-----------|
| `plugins/interfaces/__init__.py` | 1 | Pacote de interfaces |
| `plugins/interfaces/i_plugin.py` | 1 | Interface IPlugin consolidada |
| `plugins/interfaces/i_gpu_plugin.py` | 1 | Interface IGPUPlugin |

### Fase 2: Registry

| Arquivo | Fase | Propósito |
|---------|------|-----------|
| `core/plugin_registry.py` | 2 | PluginRegistry com descoberta |

### Fase 3: Testes por Plugin

| Arquivo | Fase | Propósito |
|---------|------|-----------|
| `plugins/cpu/tests/__init__.py` | 3 | Pacote de testes CPU |
| `plugins/cpu/tests/test_plugin.py` | 3 | Testes básicos CPU |
| `plugins/cpu/tests/README.md` | 3 | Instruções CPU |
| `plugins/cuda/tests/__init__.py` | 3 | Pacote de testes CUDA |
| `plugins/cuda/tests/test_plugin.py` | 3 | Testes básicos CUDA |
| `plugins/cuda/tests/README.md` | 3 | Instruções CUDA |
| `plugins/opencl/tests/__init__.py` | 3 | Pacote de testes OpenCL |
| `plugins/opencl/tests/test_plugin.py` | 3 | Testes básicos OpenCL |
| `plugins/opencl/tests/README.md` | 3 | Instruções OpenCL |

### Fase 4: Validação

| Arquivo | Fase | Propósito |
|---------|------|-----------|
| `FASE1_VALIDACAO_REPORT.md` | 4 | Relatório de validação |

---

## Classificação de Risco por Fase

| Fase | Risco | Racional |
|------|-------|----------|
| 1 | BAIXO | Interfaces são definições abstratas, sem lógica complexa |
| 2 | MÉDIO | Descoberta dinâmica pode falhar com estrutura de diretórios inesperada |
| 3 | BAIXO | Testes seguem padrão existente, template reutilizável |
| 4 | MÉDIO | Pode revelar dependências acidentais não previstas |

---

## Perfil de Execução

```
Execução Profile:
- Total fases: 4
- Fases paralelizáveis: 2 (Fase 2 e Fase 3 podem rodar em paralelo)
- Fases sequenciais: 2 (Fase 1 e Fase 4)
- Estimativa tempo paralelo: ~1.5 horas
- Estimativa tempo sequencial: ~2.5 horas

Nota: Fase 3 pode ser paralelizada por plugin (cpu, cuda, opencl em paralelo).
```

---

## Estimativa de Custo

| Fase | Agente | Modelo | Est. Input | Est. Output | Est. Custo |
|------|--------|--------|-----------|------------|-----------|
| 1 | architect | Pro | 2K | 1K | $0.06 |
| 2 | coder | Pro | 3K | 3K | $0.15 |
| 3 | tester | Pro | 5K | 5K | $0.25 |
| 4 | tester + code_reviewer | Pro | 2K | 2K | $0.10 |
| **Total** | | | **12K** | **11K** | **$0.56** |

*Nota: Custos estimados com margem de 50% para retries.*

---

## Critérios de Conclusão

- [ ] PluginRegistry funcional e descobrindo plugins
- [ ] Interfaces IPlugin e IGPUPlugin criadas
- [ ] Estrutura de testes em cada plugin (cpu, cuda, opencl)
- [ ] 100% testes existentes passam (unittest)
- [ ] Zero imports externos validado

---

## Próximos Passos

1. **Aprovar este plano** → Prosseguir para Fase 1
2. **Executar Fase 1** → Criar interfaces
3. **Executar Fase 2** → Criar registry
4. **Executar Fase 3** → Criar testes por plugin
5. **Executar Fase 4** → Validar integração completa
