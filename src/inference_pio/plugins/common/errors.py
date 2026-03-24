"""
Errors module - Python wrapper for C++ errors.h

Provides error codes and logging functions.
"""


# Error codes (matching C++ errors.h)
class ErrorCode:
    SUCCESS = 0
    ERROR_INVALID_ARG = -1
    ERROR_MEMORY = -2
    ERROR_FILE_NOT_FOUND = -3
    ERROR_FILE_READ = -4
    ERROR_FILE_WRITE = -5
    ERROR_CUDA = -6
    ERROR_OPENCL = -7
    ERROR_CPU_FEATURE = -8
    ERROR_UNKNOWN = -99


# Log levels
class LogLevel:
    DEBUG = 0
    INFO = 1
    WARNING = 2
    ERROR = 3
    FATAL = 4


def get_error_name(code):
    """Get error name from code."""
    names = {
        0: "SUCCESS",
        -1: "ERROR_INVALID_ARG",
        -2: "ERROR_MEMORY",
        -3: "ERROR_FILE_NOT_FOUND",
        -4: "ERROR_FILE_READ",
        -5: "ERROR_FILE_WRITE",
        -6: "ERROR_CUDA",
        -7: "ERROR_OPENCL",
        -8: "ERROR_CPU_FEATURE",
        -99: "ERROR_UNKNOWN",
    }
    return names.get(code, "UNKNOWN")


def log_error(message, file=None, line=None):
    """Log error message."""
    import sys
    from datetime import datetime

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    location = f"{file}:{line}" if file and line else ""
    msg = (
        f"{timestamp} [ERROR] {location}: {message}"
        if location
        else f"{timestamp} [ERROR]: {message}"
    )
    print(msg, file=sys.stderr)


def log_warning(message, file=None, line=None):
    """Log warning message."""
    from datetime import datetime

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    location = f"{file}:{line}" if file and line else ""
    msg = (
        f"{timestamp} [WARNING] {location}: {message}"
        if location
        else f"{timestamp} [WARNING]: {message}"
    )
    print(msg)


def log_info(message, file=None, line=None):
    """Log info message."""
    from datetime import datetime

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    location = f"{file}:{line}" if file and line else ""
    msg = (
        f"{timestamp} [INFO] {location}: {message}"
        if location
        else f"{timestamp} [INFO]: {message}"
    )
    print(msg)
