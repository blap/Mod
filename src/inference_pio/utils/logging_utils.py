"""
=============================================================================
LOGGING UTILITIES - CENTRALIZED LOGGING FOR INFERENCE PIO
=============================================================================

Módulo centralizado para logging em todo o projeto Inference PIO.
Fornece funções padronizadas para logging de errors, warnings e informações
entre CUDA, CPU e Python.

Uso:
    from inference_pio.utils.logging_utils import log_error, log_warning, log_info

    log_error("Backend", "Failed to allocate memory", exc_info=True)
    log_warning("CUDA", "Memory usage high")
    log_info("Engine", "Model loaded successfully")

Autor: Inference PIO Team
Data: 2026-02-27
=============================================================================
"""

import logging
import os
import sys
import threading
from contextlib import contextmanager
from datetime import datetime
from enum import IntEnum
from typing import Any, Callable, Dict, List, Optional

# =============================================================================
# ENUMERAÇÃO DE NÍVEIS DE LOG
# =============================================================================


class LogLevel(IntEnum):
    """Níveis de log padronizados."""

    ERROR = 0
    WARNING = 1
    INFO = 2
    DEBUG = 3
    TRACE = 4


# =============================================================================
# CONFIGURAÇÕES GLOBAIS
# =============================================================================

# Nível de log current (pode ser modificado em runtime)
_current_log_level: int = LogLevel.INFO

# Formato de log padronizado
LOG_FORMAT = (
    "%(asctime)s [%(levelname)s] %(name)s | "
    "%(filename)s:%(lineno)d | %(funcName)s() | %(message)s"
)

# Formato simplificado para console
CONSOLE_LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s | %(message)s"

# Handler de arquivo (optional)
_file_handler: Optional[logging.FileHandler] = None
_console_handler: Optional[logging.StreamHandler] = None
_initialized: bool = False
_lock = threading.Lock()

# Callbacks de log personalizados
_log_callbacks: List[Callable[[str, int, str, str], None]] = []

# Estatísticas de log
_log_stats: Dict[str, int] = {"errors": 0, "warnings": 0, "infos": 0, "debugs": 0}


# =============================================================================
# INICIALIZAÇÃO DO LOGGING
# =============================================================================


def setup_logging(
    level: int = LogLevel.INFO,
    log_file: Optional[str] = None,
    console_output: bool = True,
    format_string: Optional[str] = None,
) -> None:
    """
    Configures o sistema de logging centralizado.

    Args:
        level: Nível de log (LogLevel.ERROR, WARNING, INFO, DEBUG, TRACE)
        log_file: Caminho para arquivo de log (optional)
        console_output: Se True, imprime logs no console
        format_string: Formato personalizado de log (optional)

    Example:
        setup_logging(
            level=LogLevel.DEBUG,
            log_file="inference_pio.log",
            console_output=True
        )
    """
    global _initialized, _current_log_level

    with _lock:
        if _initialized:
            return

        _current_log_level = level

        # Mapear LogLevel para logging default do Python
        level_map = {
            LogLevel.ERROR: logging.ERROR,
            LogLevel.WARNING: logging.WARNING,
            LogLevel.INFO: logging.INFO,
            LogLevel.DEBUG: logging.DEBUG,
            LogLevel.TRACE: logging.DEBUG - 1,  # TRACE é mais detalhado que DEBUG
        }

        py_level = level_map.get(level, logging.INFO)

        # Configuresr logger root
        root_logger = logging.getLogger()
        root_logger.setLevel(py_level)

        # Removesr handlers existentes
        root_logger.handlers.clear()

        # Createsr formatter
        fmt = format_string or LOG_FORMAT

        # Handler de console
        if console_output:
            _console_handler = logging.StreamHandler(sys.stderr)
            _console_handler.setLevel(py_level)
            _console_handler.setFormatter(logging.Formatter(CONSOLE_LOG_FORMAT))
            root_logger.addHandler(_console_handler)

        # Handler de arquivo
        if log_file:
            # Garantir que diretório existe
            log_dir = os.path.dirname(log_file)
            if log_dir and not os.path.exists(log_dir):
                os.makedirs(log_dir, exist_ok=True)

            _file_handler = logging.FileHandler(log_file, encoding="utf-8")
            _file_handler.setLevel(py_level)
            _file_handler.setFormatter(logging.Formatter(fmt))
            root_logger.addHandler(_file_handler)

        _initialized = True


def get_logger(name: str) -> logging.Logger:
    """
    Obtém um logger nomeado.

    Args:
        name: Nome do logger (geralmente nome do módulo/classe)

    Returns:
        Logger configuresdo
    """
    return logging.getLogger(name)


# =============================================================================
# FUNÇÕES DE LOGGING CENTRALIZADO
# =============================================================================


def _log_with_stats(level: int, module: str, message: str, **kwargs) -> None:
    """Function interna para logging com estatísticas."""
    # Updatesr estatísticas
    if level == logging.ERROR:
        _log_stats["errors"] += 1
    elif level == logging.WARNING:
        _log_stats["warnings"] += 1
    elif level == logging.INFO:
        _log_stats["infos"] += 1
    elif level <= logging.DEBUG:
        _log_stats["debugs"] += 1

    # Obter logger
    logger = get_logger(module)

    # Logar mensagem
    logger.log(level, message, **kwargs)

    # Chamar callbacks
    for callback in _log_callbacks:
        try:
            callback(module, level, message, kwargs.get("exc_info", None))
        except Exception:
            pass  # Não falhar se callback falhar


def log_error(
    module: str,
    message: str,
    exc_info: bool = False,
    exception: Optional[Exception] = None,
    **kwargs,
) -> None:
    """
    Loga uma mensagem de error.

    Args:
        module: Nome do módulo onde ocorreu o error
        message: Mensagem descritiva do error
        exc_info: Se True, inclui traceback da exceção current
        exception: Exceção específica para logar (optional)
        **kwargs: Argumentos addsis para o logger

    Example:
        log_error("Backend", "Failed to allocate memory", exc_info=True)
    """
    if exc_info or exception:
        if exception:
            kwargs["exc_info"] = (type(exception), exception, exception.__traceback__)
        else:
            kwargs["exc_info"] = True

    _log_with_stats(logging.ERROR, module, message, **kwargs)


def log_warning(module: str, message: str, **kwargs) -> None:
    """
    Loga uma mensagem de warning.

    Args:
        module: Nome do módulo
        message: Mensagem de warning
        **kwargs: Argumentos addsis para o logger

    Example:
        log_warning("CUDA", "Memory usage above 80%")
    """
    _log_with_stats(logging.WARNING, module, message, **kwargs)


def log_info(module: str, message: str, **kwargs) -> None:
    """
    Loga uma mensagem de informação.

    Args:
        module: Nome do módulo
        message: Mensagem informativa
        **kwargs: Argumentos addsis para o logger

    Example:
        log_info("Engine", "Model loaded successfully")
    """
    _log_with_stats(logging.INFO, module, message, **kwargs)


def log_debug(module: str, message: str, **kwargs) -> None:
    """
    Loga uma mensagem de debug.

    Args:
        module: Nome do módulo
        message: Mensagem de debug
        **kwargs: Argumentos addsis para o logger

    Example:
        log_debug("TensorPool", f"Acquired tensor with shape {shape}")
    """
    _log_with_stats(logging.DEBUG, module, message, **kwargs)


def log_trace(module: str, message: str, **kwargs) -> None:
    """
    Loga uma mensagem de trace (nível mais detalhado que debug).

    Args:
        module: Nome do módulo
        message: Mensagem de trace
        **kwargs: Argumentos addsis para o logger

    Example:
        log_trace("Backend", f"Entering function {func_name}")
    """
    _log_with_stats(logging.DEBUG - 1, module, message, **kwargs)


# =============================================================================
# LOGGING ESPECÍFICO PARA CUDA
# =============================================================================


def log_cuda_error(
    function: str, cuda_error: str, file: str = "", line: int = 0, message: str = ""
) -> None:
    """
    Loga um error CUDA de forma padronizada.

    Args:
        function: Nome da function onde ocorreu o error
        cuda_error: Mensagem de error CUDA
        file: Arquivo onde ocorreu o error (optional)
        line: Linha do error (optional)
        message: Mensagem addsl (optional)

    Example:
        log_cuda_error("cudaMalloc", "out of memory", __file__, __line__)
    """
    location = ""
    if file and line:
        # Extrair basename do arquivo
        basename = os.path.basename(file)
        location = f"{basename}:{line} | "

    full_message = f"CUDA error in {function}: {cuda_error}"
    if message:
        full_message += f" - {message}"

    log_error("CUDA", f"{location}{full_message}")


def log_cuda_warning(function: str, cuda_error: str, message: str = "") -> None:
    """
    Loga um warning CUDA de forma padronizada.

    Args:
        function: Nome da function onde ocorreu o warning
        cuda_error: Mensagem de warning CUDA
        message: Mensagem addsl (optional)
    """
    full_message = f"CUDA warning in {function}: {cuda_error}"
    if message:
        full_message += f" - {message}"

    log_warning("CUDA", full_message)


# =============================================================================
# LOGGING ESPECÍFICO PARA CPU
# =============================================================================


def log_cpu_error(function: str, error_code: int, message: str = "") -> None:
    """
    Loga um error de CPU de forma padronizada.

    Args:
        function: Nome da function onde ocorreu o error
        error_code: Código de error
        message: Mensagem descritiva (optional)
    """
    full_message = f"CPU error in {function} (code: {error_code})"
    if message:
        full_message += f" - {message}"

    log_error("CPU", full_message)


# =============================================================================
# CONTEXT MANAGERS
# =============================================================================


@contextmanager
def log_context(module: str, operation: str, level: int = LogLevel.DEBUG):
    """
    Context manager para logar início e fim de operações.

    Args:
        module: Nome do módulo
        operation: Nome da operação
        level: Nível de log

    Example:
        with log_context("Backend", "load_model"):
            load_model()
    """
    log_debug(module, f"Starting: {operation}")
    start_time = datetime.now()

    try:
        yield
        elapsed = (datetime.now() - start_time).total_seconds()
        log_debug(module, f"Completed: {operation} ({elapsed:.3f}s)")
    except Exception as e:  # noqa: F841
        elapsed = (datetime.now() - start_time).total_seconds()
        log_error(module, f"Failed: {operation} ({elapsed:.3f}s)", exc_info=True)
        raise


@contextmanager
def log_timer(module: str, operation: str):
    """
    Context manager para medir tempo de operações.

    Args:
        module: Nome do módulo
        operation: Nome da operação

    Example:
        with log_timer("Engine", "inference"):
            run_inference()
    """
    start_time = datetime.now()
    try:
        yield
        elapsed = (datetime.now() - start_time).total_seconds()
        log_info(module, f"{operation} completed in {elapsed:.3f}s")
    except Exception as e:  # noqa: F841
        elapsed = (datetime.now() - start_time).total_seconds()
        log_error(module, f"{operation} failed after {elapsed:.3f}s", exc_info=True)
        raise


# =============================================================================
# ESTATÍSTICAS E UTILITÁRIOS
# =============================================================================


def get_log_stats() -> Dict[str, int]:
    """
    Obtém estatísticas de logging.

    Returns:
        Dicionário com contagem de logs por nível
    """
    return _log_stats.copy()


def reset_log_stats() -> None:
    """Reseta as estatísticas de logging."""
    global _log_stats
    _log_stats = {"errors": 0, "warnings": 0, "infos": 0, "debugs": 0}


def set_log_level(level: int) -> None:
    """
    Define o nível de log em runtime.

    Args:
        level: Nível de log (LogLevel.ERROR, WARNING, INFO, DEBUG, TRACE)
    """
    global _current_log_level
    _current_log_level = level

    # Updatesr handlers existentes
    level_map = {
        LogLevel.ERROR: logging.ERROR,
        LogLevel.WARNING: logging.WARNING,
        LogLevel.INFO: logging.INFO,
        LogLevel.DEBUG: logging.DEBUG,
        LogLevel.TRACE: logging.DEBUG - 1,
    }

    py_level = level_map.get(level, logging.INFO)

    if _console_handler:
        _console_handler.setLevel(py_level)
    if _file_handler:
        _file_handler.setLevel(py_level)

    logging.getLogger().setLevel(py_level)


def get_log_level() -> int:
    """
    Obtém o nível de log current.

    Returns:
        Nível de log current
    """
    return _current_log_level


def register_log_callback(callback: Callable[[str, int, str, Any], None]) -> None:
    """
    Registra um callback para ser chamado em cada log.

    Args:
        callback: Function que recebe (module, level, message, exc_info)
    """
    _log_callbacks.append(callback)


def unregister_log_callback(callback: Callable[[str, int, str, Any], None]) -> None:
    """Removes um callback registrado."""
    if callback in _log_callbacks:
        _log_callbacks.removes(callback)


def flush_logs() -> None:
    """Força flush de todos os handlers de log."""
    for handler in logging.getLogger().handlers:
        handler.flush()


def close_logs() -> None:
    """Fecha todos os handlers de log."""
    global _initialized, _file_handler, _console_handler

    for handler in logging.getLogger().handlers:
        handler.close()
        logging.getLogger().removesHandler(handler)

    _file_handler = None
    _console_handler = None
    _initialized = False


# =============================================================================
# DECORADORES
# =============================================================================


def log_function_calls(level: int = LogLevel.DEBUG):
    """
    Decorador para logar chamadas de function.

    Args:
        level: Nível de log para as mensagens

    Example:
        @log_function_calls()
        def my_function(arg1, arg2):
            pass
    """

    def decorator(func: Callable) -> Callable:
        import functools

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            module = func.__module__ or "unknown"
            func_name = func.__name__

            log_debug(module, f"Calling {func_name}()")

            try:
                result = func(*args, **kwargs)
                log_debug(module, f"{func_name}() returned successfully")
                return result
            except Exception as e:  # noqa: F841
                log_error(module, f"{func_name}() raised exception", exc_info=True)
                raise

        return wrapper

    return decorator


# =============================================================================
# INICIALIZAÇÃO AUTOMÁTICA
# =============================================================================

# Initializesr logging automaticamente se variável de ambiente estiver definida
if os.environ.get("INFERENCE_PIO_LOGGING_AUTO_INIT", "0") == "1":
    log_file = os.environ.get("INFERENCE_PIO_LOG_FILE")
    log_level_str = os.environ.get("INFERENCE_PIO_LOG_LEVEL", "INFO")

    level_map = {
        "ERROR": LogLevel.ERROR,
        "WARNING": LogLevel.WARNING,
        "INFO": LogLevel.INFO,
        "DEBUG": LogLevel.DEBUG,
        "TRACE": LogLevel.TRACE,
    }

    setup_logging(
        level=level_map.get(log_level_str.upper(), LogLevel.INFO),
        log_file=log_file,
        console_output=True,
    )
