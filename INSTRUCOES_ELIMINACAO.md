# Instruções para Eliminação do Diretório common/

**Data:** 2026-03-14  
**Status:** PRONTO PARA EXECUÇÃO ✅

## Status Atual

### ✅ Tarefas Concluídas

1. **plugin.py atualizado** - `models/qwen3_vl_2b/plugin.py`
   - Import de interface: `from ...plugins.base.interface import IModelPlugin`
   - Import de tokenizer: `from .utils.tokenizer import load_custom_tokenizer`
   - Import de batch_manager: `from .utils.batch_manager import BatchManager`

2. **Arquivos utilitários criados**
   - `models/qwen3_vl_2b/utils/tokenizer.py` ✅ Existe
   - `models/qwen3_vl_2b/utils/batch_manager.py` ✅ Existe

3. **Verificação de dependências**
   - Zero imports externos de `inference_pio.common/` ✅
   - Único imports são dentro do próprio diretório `common/` ✅

4. **Scripts de eliminação criados**
   - `scripts/eliminate_common_final.py` - Script completo
   - `scripts/eliminate_common.bat` - Script batch Windows
   - `scripts/do_eliminate_common.py` - Script simples

## Como Executar a Eliminação

### Opção 1: Script Python Completo (RECOMENDADO)

```bash
cd C:\Users\Admin\Documents\GitHub\Mod
python scripts/eliminate_common_final.py
```

Este script:
1. Verifica dependências externas
2. Elimina o diretório `common/`
3. Valida a eliminação
4. Testa imports de plugins e modelos

### Opção 2: Script Batch Windows

```bash
cd C:\Users\Admin\Documents\GitHub\Mod\scripts
eliminate_common.bat
```

### Opção 3: Manual (PowerShell)

```powershell
cd C:\Users\Admin\Documents\GitHub\Mod\src\inference_pio
Remove-Item -Recurse -Force common
```

## Validação Pós-Eliminação

### 1. Executar Teste Específico

```bash
cd C:\Users\Admin\Documents\GitHub\Mod
python tests/test_common_elimination.py
```

**Resultado esperado:**
```
✅ Zero imports de common/ encontrados
✅ Todos plugins funcionam
✅ Todos modelos funcionam
✅ Diretório common/ eliminado
```

### 2. Executar Todos os Testes

```bash
# Testes de plugins
python -m pytest tests/ -k "plugin" -v

# Testes de modelos
python -m pytest tests/ -k "model" -v

# Todos os testes
python -m pytest tests/ -v
```

### 3. Verificar Imports Manualmente

```bash
# Verificar zero imports de common/
python -c "
import ast, sys
from pathlib import Path

src = Path('src/inference_pio')
violations = []

for f in src.rglob('*.py'):
    if 'common' not in str(f) and '__pycache__' not in str(f):
        try:
            tree = ast.parse(open(f).read())
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module and 'common' in node.module:
                    violations.append((str(f), node.lineno))
        except: pass

if violations:
    print('VIOLACOES:', violations)
    sys.exit(1)
else:
    print('ZERO IMPORTS DE COMMON - OK')
"
```

## Critérios de Aceite

- [ ] ✅ Zero imports de `common/` em código fora do próprio `common/`
- [ ] ⏳ Diretório `common/` eliminado
- [ ] ⏳ Teste `test_common_elimination.py` passa (4/4 testes)
- [ ] ⏳ Todos plugins importáveis sem erros
- [ ] ⏳ Todos modelos importáveis sem erros

## Arquivos Criados para Esta Tarefa

| Arquivo | Propósito |
|---------|-----------|
| `scripts/eliminate_common_final.py` | Script completo de eliminação |
| `scripts/do_eliminate_common.py` | Script simples de eliminação |
| `scripts/eliminate_common.bat` | Script batch Windows |
| `scripts/exec_eliminate_common.py` | Script de execução direta |
| `COMMON_ELIMINATION_REPORT.md` | Relatório detalhado da análise |
| `INSTRUCOES_ELIMINACAO.md` | Este arquivo |

## Notas Importantes

1. **NÃO eliminar** `plugins/common/` - é um diretório diferente!
2. O diretório alvo é `src/inference_pio/common/`
3. Todos os componentes críticos já foram migrados
4. Não há dependências externas

## Próximos Passos Após Eliminação

1. Atualizar `CHANGELOG.md` com a eliminação
2. Atualizar `README.md` se necessário
3. Commit: `git add -A && git commit -m "feat: eliminar diretório common/ - componentes migrados"`
4. Tag: `git tag v2.0.0-common-elimination`

## Em Caso de Problemas

### Se o teste `test_common_elimination.py` falhar:

1. Verificar qual teste falhou
2. Corrigir imports restantes
3. Re-executar eliminação

### Se plugins/modelos não importarem:

1. Verificar erro específico
2. Identificar dependência faltante
3. Migrar componente necessário
4. Re-testar

## Contato

Para dúvidas ou problemas, consultar:
- `COMMON_ELIMINATION_REPORT.md` - Análise detalhada
- `tests/test_common_elimination.py` - Critérios de teste
- `scripts/eliminate_common_final.py` - Script de eliminação
