#!/usr/bin/env python3
"""Script para modificar _monitor_memory_if_needed no inferencer.py."""

import re

# Caminho do arquivo
file_path = r"C:\Users\Admin\Documents\GitHub\Mod\src\inference_pio\models\qwen3_vl_2b\inferencer.py"

# Ler arquivo completo
with open(file_path, 'r', encoding='utf-8') as f:
    content = f.read()

# Método antigo (padrão para busca)
old_method = '''    def _monitor_memory_if_needed(self, iteration: int, interval: int = 5):
        """
        Monitorar memória durante geração (a cada N iterações).

        Args:
            iteration: Iteração atual
            interval: Intervalo de monitoramento

        Example:
            >>> inferencer = Inferencer.__new__(Inferencer)
            >>> inferencer.memory_manager = MemoryManager()
            >>> inferencer._monitor_memory_if_needed(5, interval=5)
        """
        if iteration % interval != 0:
            return

        if not self.memory_manager:
            return

        logger.debug(f"Monitorando memória (iteração {iteration})...")

        status = self.memory_manager.get_memory_status()
        logger.debug(
            f"Memória: {status.current_mb:.0f}MB / {status.limit_mb:.0f}MB "
            f"({status.usage_percent:.1f}%)"
        )

        # Verificar se memória crítica
        if status.is_critical:
            logger.warning(f"Memória crítica ({status.usage_percent:.1f}%)!")'''

# Novo método
new_method = '''    def _monitor_memory_if_needed(self, iteration: int, interval: int = 5):
        """
        Monitorar memória durante geração (a cada N iterações).

        Args:
            iteration: Iteração atual
            interval: Intervalo de monitoramento

        Example:
            >>> inferencer = Inferencer.__new__(Inferencer)
            >>> inferencer.memory_manager = MemoryManager()
            >>> inferencer._monitor_memory_if_needed(5, interval=5)
        """
        if iteration % interval != 0:
            return

        if not self.memory_manager:
            return

        # Verificar se monitoramento está habilitado na config
        if hasattr(self, 'config') and hasattr(self.config, 'monitor_memory'):
            if not self.config.monitor_memory:
                return

        logger.debug(f"Monitorando memória (iteração {iteration})...")

        # Chamar monitor_during_generation para obter informações completas
        mem_info = self.memory_manager.monitor_during_generation(
            self.config if hasattr(self, 'config') else None,
            self
        )

        # Logar informações de VRAM/RAM
        logger.debug(
            f"[Memory] Token {iteration}: "
            f"VRAM={mem_info['vram_used']:.0f}MB ({mem_info['vram_percent']:.1f}%), "
            f"RAM={mem_info['ram_used']:.0f}MB ({mem_info['ram_percent']:.1f}%)"
        )

        # Alerta se VRAM > 90%
        if mem_info['vram_percent'] > 90:
            logger.warning(f"[Memory] VRAM crítica: {mem_info['vram_percent']:.1f}%")
            self.memory_manager.force_gc()'''

# Verificar se método antigo existe
if old_method not in content:
    print("ERRO: Método antigo não encontrado!")
    print("Conteúdo pode já ter sido modificado.")
    exit(1)

# Substituir
new_content = content.replace(old_method, new_method)

# Escrever arquivo modificado
with open(file_path, 'w', encoding='utf-8') as f:
    f.write(new_content)

print("Modificação aplicada com sucesso!")
print(f"Arquivo: {file_path}")
