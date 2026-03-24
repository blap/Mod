"""Logging para Flash Attention."""

import logging
from typing import Optional, Dict, Any

logger = logging.getLogger("flash_attention")


def setup_flash_logger(
    level: int = logging.INFO,
    log_file: Optional[str] = None,
    console_output: bool = True
) -> logging.Logger:
    """
    Configurar logger para Flash Attention.

    Args:
        level: Nível de logging (default: INFO)
        log_file: Arquivo de log (opcional)
        console_output: Se True, imprime no console

    Returns:
        Logger configurado
    """
    logger.setLevel(level)

    # Evitar duplicação de handlers
    if logger.handlers:
        return logger

    # Formatter
    formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] FlashAttention | %(message)s",
        datefmt="%H:%M:%S"
    )

    # Console handler
    if console_output:
        console_handler = logging.StreamHandler()
        console_handler.setLevel(level)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    # File handler
    if log_file:
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def log_backend_selection(backend: str, arch: int, seq_len: int):
    """
    Logar seleção de backend.

    Args:
        backend: Backend selecionado ("pascal", "hopper", "standard")
        arch: Arquitetura GPU (ex: 61, 90)
        seq_len: Comprimento da sequência
    """
    logger.info(
        f"Backend: {backend} (arch: {arch}, seq_len: {seq_len})"
    )


def log_flash_status(available: bool, version: Optional[str] = None):
    """
    Logar status do Flash Attention.

    Args:
        available: Se Flash Attention está disponível
        version: Versão do Flash Attention (opcional)
    """
    if available:
        version_str = f" v{version}" if version else ""
        logger.info(f"Flash Attention disponível{version_str}")
    else:
        logger.warning("Flash Attention não disponível - usando fallback")


def log_kernel_launch(
    kernel_name: str,
    batch_size: int,
    num_heads: int,
    seq_len: int,
    head_dim: int,
    causal: bool = False
):
    """
    Logar lançamento de kernel CUDA.

    Args:
        kernel_name: Nome do kernel
        batch_size: Tamanho do batch
        num_heads: Número de heads
        seq_len: Comprimento da sequência
        head_dim: Dimensão do head
        causal: Se aplica causal mask
    """
    logger.debug(
        f"Kernel '{kernel_name}' launch: "
        f"batch={batch_size}, heads={num_heads}, seq={seq_len}, "
        f"dim={head_dim}, causal={causal}"
    )


def log_memory_usage(
    allocated_mb: float,
    reserved_mb: float,
    peak_mb: Optional[float] = None
):
    """
    Logar uso de memória GPU.

    Args:
        allocated_mb: Memória alocada em MB
        reserved_mb: Memória reservada em MB
        peak_mb: Pico de uso em MB (opcional)
    """
    msg = f"GPU Memory: allocated={allocated_mb:.1f}MB, reserved={reserved_mb:.1f}MB"
    if peak_mb:
        msg += f", peak={peak_mb:.1f}MB"
    logger.debug(msg)


def log_performance(
    operation: str,
    elapsed_ms: float,
    tflops: Optional[float] = None,
    bandwidth_gbps: Optional[float] = None
):
    """
    Logar métricas de performance.

    Args:
        operation: Nome da operação
        elapsed_ms: Tempo decorrido em milissegundos
        tflops: TFLOPs alcançados (opcional)
        bandwidth_gbps: Largura de banda em GB/s (opcional)
    """
    msg = f"Performance '{operation}': {elapsed_ms:.2f}ms"
    if tflops:
        msg += f", {tflops:.2f} TFLOPs"
    if bandwidth_gbps:
        msg += f", {bandwidth_gbps:.1f} GB/s"
    logger.info(msg)


def log_fallback(reason: str, operation: str = "attention"):
    """
    Logar fallback para implementação padrão.

    Args:
        reason: Razão do fallback
        operation: Operação que sofreu fallback
    """
    logger.warning(f"Fallback para {operation} padrão: {reason}")


def log_error_context(
    error_type: str,
    message: str,
    context: Optional[Dict[str, Any]] = None
):
    """
    Logar erro com contexto.

    Args:
        error_type: Tipo do erro
        message: Mensagem de erro
        context: Contexto adicional (opcional)
    """
    context_str = ""
    if context:
        context_parts = [f"{k}={v}" for k, v in context.items()]
        context_str = f" ({', '.join(context_parts)})"

    logger.error(f"{error_type}{context_str}: {message}")


def log_initialization(
    gpu_name: str,
    compute_capability: tuple,
    flash_available: bool,
    pascal_optimized: bool
):
    """
    Logar inicialização do módulo Flash Attention.

    Args:
        gpu_name: Nome da GPU
        compute_capability: Tuple (major, minor) da compute capability
        flash_available: Se Flash Attention está disponível
        pascal_optimized: Se versão Pascal otimizada está disponível
    """
    major, minor = compute_capability
    logger.info(
        f"Inicializando Flash Attention | "
        f"GPU: {gpu_name}, CC: {major}.{minor}, "
        f"Flash: {'disponível' if flash_available else 'indisponível'}, "
        f"Pascal Optimized: {'sim' if pascal_optimized else 'não'}"
    )


class FlashAttentionLogger:
    """
    Logger contextual para Flash Attention.

    Uso:
        with FlashAttentionLogger("forward", seq_len=512):
            # operação
            pass
    """

    def __init__(self, operation: str, **context):
        """
        Inicializar logger contextual.

        Args:
            operation: Nome da operação
            **context: Contexto adicional
        """
        self.operation = operation
        self.context = context
        self.start_time: Optional[float] = None

    def __enter__(self):
        """Entrar no contexto."""
        import time
        self.start_time = time.perf_counter()
        logger.debug(f"Iniciando '{self.operation}'...")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Sair do contexto."""
        import time
        elapsed_ms = (time.perf_counter() - self.start_time) * 1000

        if exc_type is None:
            logger.debug(
                f"'{self.operation}' completado em {elapsed_ms:.2f}ms"
            )
        else:
            logger.error(
                f"'{self.operation}' falhou após {elapsed_ms:.2f}ms: {exc_val}"
            )

        return False  # Não suprimir exceções


__all__ = [
    "logger",
    "setup_flash_logger",
    "log_backend_selection",
    "log_flash_status",
    "log_kernel_launch",
    "log_memory_usage",
    "log_performance",
    "log_fallback",
    "log_error_context",
    "log_initialization",
    "FlashAttentionLogger",
]
