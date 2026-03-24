"""
Wrapper para Pipeline Emulation.

Interface Python para emulação de pipeline de memória para arquiteturas
que não suportam pipeline hardware nativo (Pascal sm_61).

Pipeline de memória permite overlap entre transferência de dados e
computação, essencial para esconder latência de memória em kernels
de atenção eficientes.

Usage:
    from inference_pio.plugins.flash_attention import PipelineEmulator

    # Pipeline com 2 estágios (double buffering)
    pipeline = PipelineEmulator(num_stages=2)
    pipeline.init()
    
    # Producer: adquirir estágio
    pipeline.producer_acquire()
    
    # Producer: commit após carregar dados
    pipeline.producer_commit()
    
    # Consumer: esperar estágio estar pronto
    pipeline.consumer_wait(stage=0)
    
    # Consumer: liberar após processar
    pipeline.consumer_release(stage=0)

Autor: Inference PIO Team
Data: 2026-03-16
"""

import ctypes
import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

MODULE_DIR = Path(__file__).parent
BUILD_DIR = MODULE_DIR / "build"


def _load_dll(name: str) -> Optional[ctypes.CDLL]:
    """
    Carregar DLL pelo nome.

    Args:
        name: Nome da DLL (sem extensão)

    Returns:
        DLL carregada ou None se não encontrada
    """
    dll_path = BUILD_DIR / f"{name}.dll"
    if dll_path.exists():
        try:
            dll = ctypes.CDLL(str(dll_path))
            logger.debug(f"DLL carregada: {dll_path}")
            return dll
        except OSError as e:
            logger.warning(f"Falha ao carregar DLL {dll_path}: {e}")
            return None
    logger.debug(f"DLL não encontrada: {dll_path}")
    return None


class PipelineEmulator:
    """
    Pipeline Emulator para arquitetura Pascal (sm_61).

    Emula operações de pipeline de memória que estão disponíveis em
    arquiteturas mais recentes (Ampere+ com pipeline hardware). Esta
    emulação permite usar padrões de pipeline em Pascal para overlap
    de transferência de dados e computação.

    O pipeline usa o padrão producer-consumer com múltiplos estágios
    para double/multi-buffering:

    Producer (carrega dados):
        1. producer_acquire() - Adquire estágio disponível
        2. Carrega dados do global para shared memory
        3. producer_commit() - Marca estágio como pronto

    Consumer (processa dados):
        1. consumer_wait(stage) - Espera estágio estar pronto
        2. Processa dados do shared memory
        3. consumer_release(stage) - Libera estágio para reuso

    Attributes:
        dll: DLL carregada do pipeline emulator
        num_stages: Número de estágios no pipeline (default=2)
    """

    def __init__(self, num_stages: int = 2):
        """
        Inicializar Pipeline Emulator.

        Args:
            num_stages: Número de estágios no pipeline (default=2)
        """
        self.dll = _load_dll("pipeline_emulation")
        self.num_stages = num_stages

        if self.dll is None:
            logger.warning("DLL do Pipeline Emulation não encontrada")
        else:
            logger.info(f"Pipeline Emulation DLL carregada ({num_stages} estágios)")

    def init(self) -> int:
        """
        Inicializar pipeline.

        Deve ser chamado antes de usar qualquer operação de pipeline.
        Configura o número de estágios e inicializa o estado interno.

        Returns:
            0 em sucesso, -1 em erro
        """
        if self.dll is None:
            logger.error("Pipeline Emulation DLL não disponível")
            return -1

        try:
            func = self.dll.pipeline_init
            func.argtypes = [
                ctypes.c_int,  # num_stages
            ]
            func.restype = ctypes.c_int

            result = func(self.num_stages)

            if result != 0:
                logger.error(f"Pipeline init falhou com código {result}")

            return result

        except AttributeError as e:
            logger.error(f"Função pipeline_init não encontrada: {e}")
            return -1
        except Exception as e:
            logger.error(f"Erro ao executar pipeline init: {e}")
            return -1

    def producer_acquire(self) -> int:
        """
        Producer acquire.

        Bloqueia até um estágio do pipeline estar disponível para
        o producer escrever. Retorna o índice do estágio adquirido.

        Returns:
            Índice do estágio adquirido (>=0) em sucesso, -1 em erro
        """
        if self.dll is None:
            logger.error("Pipeline Emulation DLL não disponível")
            return -1

        try:
            func = self.dll.pipeline_producer_acquire
            func.argtypes = []
            func.restype = ctypes.c_int

            result = func()

            if result < 0:
                logger.error(f"Pipeline producer_acquire falhou com código {result}")

            return result

        except AttributeError as e:
            logger.error(f"Função pipeline_producer_acquire não encontrada: {e}")
            return -1
        except Exception as e:
            logger.error(f"Erro ao executar pipeline producer_acquire: {e}")
            return -1

    def producer_commit(self) -> int:
        """
        Producer commit.

        Marca o estágio atual como pronto para consumo. Deve ser
        chamado após o producer terminar de carregar dados no estágio.

        Returns:
            0 em sucesso, -1 em erro
        """
        if self.dll is None:
            logger.error("Pipeline Emulation DLL não disponível")
            return -1

        try:
            func = self.dll.pipeline_producer_commit
            func.argtypes = []
            func.restype = ctypes.c_int

            result = func()

            if result != 0:
                logger.error(f"Pipeline producer_commit falhou com código {result}")

            return result

        except AttributeError as e:
            logger.error(f"Função pipeline_producer_commit não encontrada: {e}")
            return -1
        except Exception as e:
            logger.error(f"Erro ao executar pipeline producer_commit: {e}")
            return -1

    def consumer_wait(self, stage: int) -> int:
        """
        Consumer wait.

        Bloqueia até o estágio especificado estar pronto para consumo.
        O consumer deve chamar esta função antes de ler dados do estágio.

        Args:
            stage: Índice do estágio a esperar

        Returns:
            0 em sucesso, -1 em erro
        """
        if self.dll is None:
            logger.error("Pipeline Emulation DLL não disponível")
            return -1

        try:
            func = self.dll.pipeline_consumer_wait
            func.argtypes = [
                ctypes.c_int,  # stage
            ]
            func.restype = ctypes.c_int

            result = func(stage)

            if result != 0:
                logger.error(f"Pipeline consumer_wait(stage={stage}) falhou com código {result}")

            return result

        except AttributeError as e:
            logger.error(f"Função pipeline_consumer_wait não encontrada: {e}")
            return -1
        except Exception as e:
            logger.error(f"Erro ao executar pipeline consumer_wait: {e}")
            return -1

    def consumer_release(self, stage: int) -> int:
        """
        Consumer release.

        Libera o estágio especificado após o consumer terminar de
        processar. O estágio fica disponível para o producer reutilizar.

        Args:
            stage: Índice do estágio a liberar

        Returns:
            0 em sucesso, -1 em erro
        """
        if self.dll is None:
            logger.error("Pipeline Emulation DLL não disponível")
            return -1

        try:
            func = self.dll.pipeline_consumer_release
            func.argtypes = [
                ctypes.c_int,  # stage
            ]
            func.restype = ctypes.c_int

            result = func(stage)

            if result != 0:
                logger.error(f"Pipeline consumer_release(stage={stage}) falhou com código {result}")

            return result

        except AttributeError as e:
            logger.error(f"Função pipeline_consumer_release não encontrada: {e}")
            return -1
        except Exception as e:
            logger.error(f"Erro ao executar pipeline consumer_release: {e}")
            return -1

    def is_available(self) -> bool:
        """
        Verificar se DLL está disponível.

        Returns:
            True se DLL está carregada
        """
        return self.dll is not None


__all__ = [
    "PipelineEmulator",
]
