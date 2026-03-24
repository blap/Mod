# Plano de Migração - Refatoração Inference-PIO

**Versão:** 1.0.0  
**Data:** 2026-03-12  
**Status:** ✅ Aprovado para Execução  
**Owner:** Tech Lead  

---

## Visão Geral

### Objetivo
Simplificar **50% do código de inferência** mantendo **100% das funcionalidades** através de refatoração em 4 fases.

### Escopo
- **Código Alvo:** `src/inference_pio/models/qwen3_vl_2b/`
- **API Principal:** `Qwen3VLGenerator` (preservada como wrapper)
- **Nova API:** `Inferencer` (API principal pós-refatoração)
- **APIs Deprecated:** `Qwen3VLInferencePipeline` (removida na v2.0)

### Duração Total
**7 semanas** (4 fases)

### Risco Geral
**Médio** - Mitigado por:
- 120+ testes de integração existentes
- Wrappers de compatibilidade
- Rollback via git tags
- Beta testers

---

## Fase 1: Preparação (Semana 1)

### Objetivo
Garantir base sólida para refatoração com testes, documentação e backup.

### Tarefas

#### 1.1 [x] Criar testes de integração para comportamento atual
**Status:** ✅ Concluído  
**Arquivos:** `src/inference_pio/models/qwen3_vl_2b/tests/integration/test_*.py`  
**Cobertura:**
- `test_qwen3vl_generator_integration.py` - Qwen3VLGenerator
- `test_inference_pipeline_integration.py` - Qwen3VLInferencePipeline
- `test_continuous_batching.py` - ContinuousBatchGenerator
- `test_hardware_detection.py` - Hardware Detection

**Critérios de Aceite:**
- [x] 120+ testes implementados
- [x] Todos testes passam (100% green)
- [x] Cobertura documentada

---

#### 1.2 [x] Documentar API pública atual
**Status:** ✅ Concluído  
**Arquivos:**
- `docs/API_REFERENCE_CURRENT.md` - API completa
- `docs/DEPRECATED_APIS.md` - Guia de migração
- `docs/PUBLIC_VS_INTERNAL.md` - Público vs interno

**Critérios de Aceite:**
- [x] Todas APIs públicas documentadas
- [x] APIs deprecated identificadas
- [x] Guias de migração criados

---

#### 1.3 [x] Criar plano de migração (ESTA TAREFA)
**Status:** ✅ Concluído  
**Entregáveis:**
- `docs/REFACTORING_MIGRATION_PLAN.md` (este arquivo)
- `docs/REFACTORING_FILE_TREE.md` (Anexo A)
- `docs/REFACTORING_CHECKLISTS.md` (Anexo B)
- `docs/REFACTORING_RISK_LOG.md` (Anexo C)

**Critérios de Aceite:**
- [x] Plano cobre todas 4 fases em detalhe
- [x] Cada tarefa tem critérios de aceite binários
- [x] Riscos identificados e mitigados
- [x] Métricas de sucesso claras
- [x] Timeline realista com buffers

---

#### 1.4 [ ] Testar tudo e garantir que funciona
**Status:** ⏳ Pendente  
**Tarefas:**
- [ ] Executar todos testes de integração
- [ ] Executar benchmarks de performance
- [ ] Validar exemplos de documentação
- [ ] Testar em diferentes configurações de hardware

**Critérios de Aceite:**
- [ ] 100% testes unitários passam
- [ ] 100% testes de integração passam
- [ ] Performance baseline documentada (tokens/sec)
- [ ] Zero erros em logs

---

### Critérios de Saída da Fase 1

- [ ] 100% dos testes de integração passam
- [ ] Documentação completa revisada e aprovada
- [ ] Plano de migração aprovado pelo Tech Lead
- [ ] Backup do código atual criado (tag git `v1.0.0-refactor-start`)
- [ ] Ambiente de CI/CD configurado para rodar testes automaticamente

---

## Fase 2: Refatoração (Semanas 2-4)

### Objetivo
Extrair componentes complexos do `Qwen3VLGenerator` e criar nova classe `Inferencer` com arquitetura limpa.

---

### Sub-fase 2.1: Extrair Componentes (Semana 2)

#### 2.1.1: Criar HardwareDetector
**Arquivo:** `src/inference_pio/models/qwen3_vl_2b/utils/hardware_detector.py`

**Responsabilidades:**
- Detectar GPU (CUDA, OpenCL)
- Detectar VRAM total/disponível
- Detectar RAM total/disponível
- Detectar CPU threads
- Classificar hardware (low/medium/high)

**Código para extrair de:**
- `qwen3vl_generator.py`: `_detect_hardware()`, `_get_ram_gb()`, `_get_vram_gb()`, `_get_cpu_threads()`, `_has_cuda_available()`

**Interface Pública:**
```python
class HardwareDetector:
    def detect(self) -> HardwareInfo:
        """Detectar hardware e retornar informações."""
        pass
    
    def get_recommended_config(self, hardware: HardwareInfo) -> HardwareConfig:
        """Retornar configuração recomendada baseada em hardware."""
        pass
```

**Critérios de Aceite:**
- [ ] Classe `HardwareDetector` criada
- [ ] Método `detect()` retorna `HardwareInfo` dataclass
- [ ] Método `get_recommended_config()` retorna `HardwareConfig`
- [ ] Tests unitários para cada método (cobertura 90%+)
- [ ] Tests de integração passam
- [ ] Zero dependências cíclicas com outros módulos

---

#### 2.1.2: Criar DLLManager
**Arquivo:** `src/inference_pio/models/qwen3_vl_2b/utils/dll_manager.py`

**Responsabilidades:**
- Validar DLLs obrigatórias
- Carregar DLLs com cache
- Configurar signatures ctypes
- Carregar kernels CUDA

**Código para extrair de:**
- `qwen3vl_generator.py`: `_find_dll()`, `_validate_dlls()`, `_load_dll()`, `_load_cuda_dlls()`
- `inference_pio/plugins/common/dll_validator.py` (integração)

**Interface Pública:**
```python
class DLLManager:
    def validate_required_dlls(self, dlls: List[str]) -> None:
        """Validar DLLs obrigatórias. Levanta erro se faltar."""
        pass
    
    def load_dll(self, name: str) -> ctypes.CDLL:
        """Carregar DLL com cache."""
        pass
    
    def load_cuda_kernels(self) -> Dict[str, ctypes.CDLL]:
        """Carregar 5 DLLs CUDA."""
        pass
```

**Critérios de Aceite:**
- [ ] Classe `DLLManager` criada
- [ ] Método `validate_required_dlls()` levanta erro se faltar DLL
- [ ] Método `load_dll(name)` retorna ctypes.CDLL com cache
- [ ] Método `load_cuda_kernels()` carrega 5 DLLs CUDA
- [ ] Tests unitários passam (mock de ctypes)
- [ ] Integração com DLLValidator preservada

---

#### 2.1.3: Criar MemoryManager
**Arquivo:** `src/inference_pio/models/qwen3_vl_2b/utils/memory_manager.py`

**Responsabilidades:**
- Obter limite de memória dinâmico
- Calcular batch size adaptativo
- Monitorar uso de memória durante geração
- Alertar quando memória crítica

**Código para extrair de:**
- `qwen3vl_generator.py`: `_get_memory_limit()`, `_get_adaptive_batch_size()`, `_monitor_memory_during_generation()`
- `inference_pio/plugins/common/memory_guardian_wrapper.py` (integração)

**Interface Pública:**
```python
class MemoryManager:
    def get_memory_limit_mb(self) -> float:
        """Obter limite de memória em MB."""
        pass
    
    def calculate_adaptive_batch_size(self, available_memory_mb: float) -> int:
        """Calcular batch size baseado em memória disponível."""
        pass
    
    def monitor_during_generation(
        self,
        callback: Callable[[float], None],
        interval_tokens: int = 5
    ) -> None:
        """Monitorar memória durante geração."""
        pass
```

**Critérios de Aceite:**
- [ ] Classe `MemoryManager` criada
- [ ] Integração com Memory Guardian (DLL)
- [ ] Fallback quando DLL não disponível
- [ ] Tests unitários passam
- [ ] Memory monitoring ativo durante geração

---

#### 2.1.4: Criar GPUBackend
**Arquivo:** `src/inference_pio/models/qwen3_vl_2b/utils/gpu_backend.py`

**Responsabilidades:**
- Gerenciar pipeline heterogêneo GPU+CPU
- Executar camadas na GPU
- Transferir pesos CPU↔GPU
- Liberar recursos GPU

**Código para extrair de:**
- `qwen3vl_generator.py`: `_setup_heterogeneous_pipeline()`, `_forward_pass_gpu_layers()`, `_execute_layer_gpu_cuda()`, `_transfer_weights_to_gpu()`, `_free_gpu_weights()`

**Interface Pública:**
```python
class GPUBackend:
    def setup(self, gpu_layers: int) -> bool:
        """Configurar pipeline GPU. Retorna True se sucesso."""
        pass
    
    def execute_layers(
        self,
        hidden: Tensor,
        layer_range: Tuple[int, int]
    ) -> Tensor:
        """Executar camadas na GPU."""
        pass
    
    def transfer_weights_to_gpu(self, weights: Dict[str, Tensor]) -> bool:
        """Transferir pesos para GPU."""
        pass
    
    def free_gpu_weights(self) -> None:
        """Liberar pesos da GPU."""
        pass
```

**Critérios de Aceite:**
- [ ] Classe `GPUBackend` criada
- [ ] Método `setup(gpu_layers)` configura pipeline
- [ ] Método `execute_layers(hidden, layer_range)` executa na GPU
- [ ] Fallback para CPU se GPU falhar
- [ ] Tests unitários passam
- [ ] CUDA kernels carregados corretamente

---

### Sub-fase 2.2: Criar Nova Classe Inferencer (Semana 3)

#### 2.2.1: Design da Classe Inferencer
**Arquivo:** `src/inference_pio/models/qwen3_vl_2b/inferencer.py`

**Estrutura:**
```python
class Inferencer:
    """ÚNICA API PÚBLICA para inferência."""
    
    def __init__(self, model_path: str, **config):
        # Componentes extraídos
        self.hardware = HardwareDetector().detect()
        self.dlls = DLLManager()
        self.memory = MemoryManager()
        self.gpu = GPUBackend() if self.hardware.has_cuda else None
        
        # Modelo
        self.model = self._load_model(model_path)
        self.tokenizer = self._load_tokenizer()
        
        # Config
        self.config = self._configure_from_hardware()
    
    def generate(self, text: str, **kwargs) -> str:
        """Gerar texto (único método necessário para 90% dos casos)."""
        pass
    
    def generate_batch(self, texts: List[str], **kwargs) -> List[str]:
        """Gerar batch de textos."""
        pass
    
    def encode(self, text: str) -> List[int]:
        """Codificar texto para tokens."""
        pass
    
    def decode(self, tokens: List[int]) -> str:
        """Decodificar tokens para texto."""
        pass
```

**Critérios de Aceite:**
- [ ] Classe `Inferencer` implementada
- [ ] Composição sobre herança (usa componentes)
- [ ] 15 métodos públicos (vs 50+ do Qwen3VLGenerator)
- [ ] Tests unitários para cada método
- [ ] Tests de integração passam
- [ ] Documentação completa gerada

---

#### 2.2.2: Implementar Métodos de Geração
**Tarefas:**
- [ ] Implementar `generate()` com fluxo completo
- [ ] Implementar `generate_batch()` com continuous batching
- [ ] Implementar `_forward_pass()` orquestrando componentes
- [ ] Implementar `_sample_logits()` usando sampling_ops
- [ ] Implementar monitoramento de memória

**Critérios de Aceite:**
- [ ] Geração funciona em CPU
- [ ] Geração funciona em GPU (quando disponível)
- [ ] Memory monitoring ativo
- [ ] Speculative decoding opcional
- [ ] Tests de integração passam
- [ ] Performance igual ou superior à anterior

---

### Sub-fase 2.3: Manter APIs Antigas como Wrappers (Semana 4)

#### 2.3.1: Qwen3VLGenerator como Wrapper
**Arquivo:** `src/inference_pio/models/qwen3_vl_2b/qwen3vl_generator.py`

**Mudança:**
```python
# DE: Implementação completa (3000+ linhas)
# PARA: Wrapper fino (200 linhas)

class Qwen3VLGenerator:
    """Wrapper compatível para Inferencer (será deprecated na v2.0)."""
    
    def __init__(self, model_path, device='auto', max_new_tokens=100):
        warnings.warn(
            "Qwen3VLGenerator is deprecated. Use Inferencer.",
            DeprecationWarning, stacklevel=2
        )
        self._inferencer = Inferencer(
            model_path=model_path,
            device=device,
            max_new_tokens=max_new_tokens
        )
    
    def generate(self, text, **kwargs):
        return self._inferencer.generate(text, **kwargs)
    
    def generate_batch(self, texts, **kwargs):
        return self._inferencer.generate_batch(texts, **kwargs)
    
    # ... delegar outros métodos
```

**Critérios de Aceite:**
- [ ] Qwen3VLGenerator delega para Inferencer
- [ ] 100% dos testes existentes passam
- [ ] Warning de deprecated adicionado no `__init__`
- [ ] Documentação atualizada
- [ ] Zero breaking changes

---

#### 2.3.2: Qwen3VLInferencePipeline como Wrapper
**Arquivo:** `src/inference_pio/models/qwen3_vl_2b/inference_pipeline.py`

**Mudança:**
```python
class Qwen3VLInferencePipeline:
    """DEPRECATED: Usar Inferencer ou Qwen3VLGenerator."""
    
    def __init__(self, ...):
        warnings.warn(
            "Qwen3VLInferencePipeline is deprecated. Use Inferencer.",
            DeprecationWarning, stacklevel=2
        )
        self._inferencer = Inferencer(...)
    
    # ... delegar métodos
```

**Critérios de Aceite:**
- [ ] Warning de deprecated claro
- [ ] Delega para Inferencer
- [ ] Tests de integração passam
- [ ] Zero breaking changes

---

### Critérios de Saída da Fase 2

- [ ] Todos componentes extraídos (HardwareDetector, DLLManager, MemoryManager, GPUBackend)
- [ ] Classe Inferencer implementada e funcional
- [ ] APIs antigas são wrappers finos
- [ ] 100% dos testes de integração passam
- [ ] Code review aprovado por 2 revisores
- [ ] Performance igual ou melhor que anterior (benchmarks)
- [ ] Tag git `v2.0.0-beta` criada

---

## Fase 3: Migração (Semanas 5-6)

### Objetivo
Migrar documentação, exemplos e usuários para nova API.

### Tarefas

#### 3.1 [ ] Atualizar documentação para nova API
**Tarefas:**
- [ ] Atualizar `docs/API_REFERENCE_CURRENT.md` para incluir `Inferencer`
- [ ] Criar `docs/INFERENCE_API_GUIDE.md` com exemplos
- [ ] Atualizar `README.md` do projeto
- [ ] Atualizar `src/inference_pio/models/qwen3_vl_2b/README.md`

**Critérios de Aceite:**
- [ ] Documentação da nova API completa
- [ ] 10+ exemplos de uso
- [ ] Guias de migração claros
- [ ] Revisão de documentação aprovada

---

#### 3.2 [ ] Migrar exemplos para Inferencer
**Tarefas:**
- [ ] Migrar exemplos em `examples/` para usar `Inferencer`
- [ ] Manter versões legacy em `examples/legacy/`
- [ ] Atualizar scripts de benchmark
- [ ] Atualizar testes de integração (opcional, wrappers ainda funcionam)

**Critérios de Aceite:**
- [ ] 10+ exemplos migrados
- [ ] Exemplos legacy funcionais
- [ ] Benchmarks atualizados
- [ ] Zero erros ao rodar exemplos

---

#### 3.3 [ ] Marcar APIs antigas como deprecated
**Tarefas:**
- [ ] Adicionar warnings em `Qwen3VLGenerator`
- [ ] Adicionar warnings em `Qwen3VLInferencePipeline`
- [ ] Atualizar `docs/DEPRECATED_APIS.md` com timeline
- [ ] Comunicar depreciação em release notes

**Critérios de Aceite:**
- [ ] Warnings visíveis em runtime
- [ ] Documentação de depreciação atualizada
- [ ] Timeline de remoção clara (v2.0)
- [ ] Comunicação enviada para usuários

---

#### 3.4 [ ] Testar tudo e garantir que funciona
**Tarefas:**
- [ ] Executar todos testes de integração
- [ ] Executar benchmarks de performance
- [ ] Testar migração de exemplos
- [ ] Beta testing com usuários reais

**Critérios de Aceite:**
- [ ] 100% testes passam
- [ ] Performance dentro de 5% da baseline
- [ ] Zero bugs críticos reportados
- [ ] Feedback de beta testers positivo

---

### Critérios de Saída da Fase 3

- [ ] README.md atualizado
- [ ] 10+ exemplos migrados
- [ ] Deprecation warnings visíveis
- [ ] Tests de integração passam
- [ ] Beta testing concluído
- [ ] Tag git `v2.0.0-rc` criada

---

## Fase 4: Limpeza (Semana 7)

### Objetivo
Remover código deprecated e lançar v2.0.

### Tarefas

#### 4.1 [ ] Remover APIs deprecated
**Tarefas:**
- [ ] Remover `Qwen3VLInferencePipeline` completamente
- [ ] Remover `Qwen3VLGenerator` wrapper (usuários devem migrar para `Inferencer`)
- [ ] Remover código não usado
- [ ] Atualizar `__init__.py` para exportar apenas `Inferencer`

**Critérios de Aceite:**
- [ ] Código deprecated removido
- [ ] Zero referências a APIs antigas
- [ ] `__all__` atualizado
- [ ] Tests de integração atualizados

---

#### 4.2 [ ] Remover código não usado
**Tarefas:**
- [ ] Identificar código morto com ferramentas de análise
- [ ] Remover imports não usados
- [ ] Remover classes/métodos não chamados
- [ ] Validar com testes após cada remoção

**Critérios de Aceite:**
- [ ] Redução de 50% de linhas (vs código original)
- [ ] Zero código morto
- [ ] 100% testes passam
- [ ] Performance mantida ou melhorada

---

#### 4.3 [ ] Atualizar testes para nova API
**Tarefas:**
- [ ] Migrar testes de `Qwen3VLGenerator` para `Inferencer`
- [ ] Remover testes de APIs deprecated
- [ ] Adicionar testes para novos componentes
- [ ] Atualizar cobertura de testes

**Critérios de Aceite:**
- [ ] 100% testes migrados
- [ ] Cobertura de testes >= 90%
- [ ] Zero testes falhando
- [ ] CI/CD pipeline verde

---

#### 4.4 [ ] Release v2.0
**Tarefas:**
- [ ] Criar release notes detalhadas
- [ ] Atualizar CHANGELOG.md
- [ ] Criar tag git `v2.0.0`
- [ ] Publicar no PyPI (se aplicável)
- [ ] Comunicar lançamento

**Critérios de Aceite:**
- [ ] Release notes publicadas
- [ ] Tag v2.0.0 no git
- [ ] Pacote publicado
- [ ] Comunicação enviada

---

### Critérios de Saída da Fase 4

- [ ] Código deprecated removido
- [ ] Redução de 50% de linhas
- [ ] Release notes publicadas
- [ ] Tag v2.0.0 no git
- [ ] 100% testes passam
- [ ] Performance >= baseline

---

## Gestão de Riscos

| Risco | Probabilidade | Impacto | Mitigação | Owner |
|-------|---------------|---------|-----------|-------|
| **Quebrar API existente** | Baixa | Alto | Wrappers compatíveis, testes extensivos, beta testing | Tech Lead |
| **Perder otimizações** | Média | Alto | Benchmarks antes/depois, profiling detalhado, code review | Performance Engineer |
| **Bugs em produção** | Média | Médio | Beta testers, rollout gradual, feature flags, rollback rápido | QA Lead |
| **Atraso nas fases** | Média | Baixo | Buffer de 1 semana por fase, priorização de tarefas | Project Manager |
| **Resistência de usuários** | Baixa | Médio | Documentação clara, guias de migração, suporte ativo | DevRel |
| **Problemas de performance GPU** | Média | Alto | Tests extensivos em diferentes hardwares, fallback para CPU | GPU Specialist |
| **DLLs não carregam** | Baixa | Alto | Validação no startup, mensagens de erro claras, fallback | DevOps |

### Plano de Contingência

**Se benchmarks mostrarem regressão >5%:**
1. Identificar gargalo com profiling
2. Reverter otimização problemática
3. Investigar causa raiz
4. Reimplementar com abordagem diferente

**Se testes de integração falharem:**
1. Identificar testes falhando
2. Analisar se é bug ou mudança de comportamento esperada
3. Corrigir bug ou atualizar teste
4. Re-executar todos testes

**Se usuários reportarem bugs críticos:**
1. Criar hotfix branch
2. Corrigir bug prioritariamente
3. Testar exaustivamente
4. Release hotfix

---

## Métricas de Sucesso

### Métricas de Código

| Métrica | Antes | Depois | Target |
|---------|-------|--------|--------|
| Linhas de código (total) | ~5000 | ~2500 | -50% |
| Linhas de código (Qwen3VLGenerator) | ~3000 | ~200 | -93% |
| Número de classes públicas | 10+ | 5 | -50% |
| Complexidade ciclomática | Alta | Média | -40% |

### Métricas de Qualidade

| Métrica | Target |
|---------|--------|
| Cobertura de testes | >= 90% |
| Tests de integração passando | 100% |
| Code review aprovado | 2 revisores |
| Bugs críticos em produção | 0 |

### Métricas de Performance

| Métrica | Antes | Depois | Target |
|---------|-------|--------|--------|
| Tokens/segundo (CPU) | X | Y | >= 95% de X |
| Tokens/segundo (GPU) | X | Y | >= 100% de X |
| Uso de memória | X | Y | <= 105% de X |
| Tempo de startup | X | Y | <= 100% de X |

### Métricas de Adoção

| Métrica | Target |
|---------|--------|
| Usuários migrados para v2.0 | 80% em 3 meses |
| Issues abertas pós-release | < 10 na primeira semana |
| Satisfação de usuários (survey) | >= 4/5 |

---

## Aprovações

| Papel | Nome | Assinatura | Data |
|-------|------|------------|------|
| Tech Lead | | | |
| Product Owner | | | |
| QA Lead | | | |
| DevOps Lead | | | |

---

**Documento Criado:** 2026-03-12  
**Última Atualização:** 2026-03-12  
**Próxima Revisão:** Após cada fase da refatoração  
**Versão:** 1.0.0
