"""
SystemUtils - Substituto para psutil (ZERO dependências externas).

Fornece informações de sistema usando apenas a biblioteca padrão do Python.

Usage:
    from inference_pio.core.engine.system_utils import SystemUtils

    utils = SystemUtils()

    # Informações de memória
    mem = utils.virtual_memory()
    print(f"RAM Total: {mem['total'] / 1e9:.2f} GB")
    print(f"RAM Disponível: {mem['available'] / 1e9:.2f} GB")

    # Informações de CPU
    cpu_count = utils.cpu_count()
    cpu_freq = utils.cpu_freq()
    print(f"CPUs: {cpu_count} @ {cpu_freq['current']:.0f} MHz")

    # Informações de disco
    disk = utils.disk_usage("/")
    print(f"Disco Livre: {disk['free'] / 1e9:.2f} GB")
"""

import os
import platform
import subprocess
import sys
from typing import Any, Dict, List, Optional


class SystemUtils:
    """
    Utilitários de sistema - substituto para psutil.

    Usa apenas biblioteca padrão do Python.
    """

    def __init__(self):
        """Inicializar SystemUtils."""
        self._platform = platform.system()
        self._cache: Dict[str, Any] = {}

    def virtual_memory(self) -> Dict[str, int]:
        """
        Obter informações de memória virtual.

        Returns:
            Dict com: total, available, percent, used, free
        """
        cache_key = "virtual_memory"
        if cache_key in self._cache:
            return self._cache[cache_key]

        result = {
            "total": 0,
            "available": 0,
            "percent": 0.0,
            "used": 0,
            "free": 0,
        }

        try:
            if self._platform == "Windows":
                result = self._get_memory_windows()
            elif self._platform == "Linux":
                result = self._get_memory_linux()
            elif self._platform == "Darwin":
                result = self._get_memory_macos()
            else:
                # Fallback genérico
                result = self._get_memory_fallback()
        except Exception:
            result = self._get_memory_fallback()

        # Calcular percentual
        if result["total"] > 0:
            result["percent"] = ((result["total"] - result["available"]) / result["total"]) * 100
            result["used"] = result["total"] - result["available"]
            result["free"] = result["available"]

        self._cache[cache_key] = result
        return result

    def _get_memory_windows(self) -> Dict[str, int]:
        """Obter memória no Windows usando WMIC."""
        result = {"total": 0, "available": 0}

        try:
            # Total RAM
            output = subprocess.check_output(
                "wmic OS get FreePhysicalMemory /value",
                shell=True,
                stderr=subprocess.DEVNULL,
            ).decode("utf-8")

            for line in output.splitlines():
                if line.startswith("FreePhysicalMemory="):
                    free_kb = int(line.split("=")[1])
                    result["available"] = free_kb * 1024
                    break

            # Total RAM
            output = subprocess.check_output(
                "wmic ComputerSystem get TotalPhysicalMemory /value",
                shell=True,
                stderr=subprocess.DEVNULL,
            ).decode("utf-8")

            for line in output.splitlines():
                if line.startswith("TotalPhysicalMemory="):
                    result["total"] = int(line.split("=")[1])
                    break

        except Exception:
            return self._get_memory_fallback()

        return result

    def _get_memory_linux(self) -> Dict[str, int]:
        """Obter memória no Linux lendo /proc/meminfo."""
        result = {"total": 0, "available": 0}

        try:
            with open("/proc/meminfo", "r") as f:
                for line in f:
                    parts = line.split()
                    if len(parts) >= 2:
                        key = parts[0].rstrip(":")
                        value = int(parts[1]) * 1024  # Converter de KB para bytes

                        if key == "MemTotal":
                            result["total"] = value
                        elif key == "MemAvailable":
                            result["available"] = value
                            break
        except Exception:
            return self._get_memory_fallback()

        return result

    def _get_memory_macos(self) -> Dict[str, int]:
        """Obter memória no macOS usando sysctl."""
        result = {"total": 0, "available": 0}

        try:
            # Total RAM
            output = subprocess.check_output(
                ["sysctl", "-n", "hw.memsize"],
                stderr=subprocess.DEVNULL,
            ).decode("utf-8")
            result["total"] = int(output.strip())

            # Available RAM (aproximado)
            output = subprocess.check_output(
                ["sysctl", "-n", "vm.page_free_count"],
                stderr=subprocess.DEVNULL,
            ).decode("utf-8")
            page_size = subprocess.check_output(
                ["sysctl", "-n", "vm.pagesize"],
                stderr=subprocess.DEVNULL,
            ).decode("utf-8")

            free_pages = int(output.strip())
            page_size = int(page_size.strip())
            result["available"] = free_pages * page_size

        except Exception:
            return self._get_memory_fallback()

        return result

    def _get_memory_fallback(self) -> Dict[str, int]:
        """Fallback genérico para memória."""
        try:
            import resource

            # Tentar obter limite de memória
            soft, hard = resource.getrlimit(resource.RLIMIT_AS)
            if soft != resource.RLIM_INFINITY:
                return {"total": soft, "available": soft // 2}
        except Exception:
            pass

        # Último fallback - valores estimados
        return {"total": 8 * 1024 * 1024 * 1024, "available": 4 * 1024 * 1024 * 1024}

    def cpu_count(self, logical: bool = True) -> int:
        """
        Obter número de CPUs.

        Args:
            logical: True para CPUs lógicas, False para físicas

        Returns:
            Número de CPUs
        """
        cache_key = f"cpu_count_{logical}"
        if cache_key in self._cache:
            return self._cache[cache_key]

        try:
            if logical:
                # CPUs lógicas (com hyperthreading)
                result = os.cpu_count() or 1
            else:
                # CPUs físicas (tentar detectar)
                if self._platform == "Linux":
                    result = self._get_physical_cpus_linux()
                elif self._platform == "Darwin":
                    result = self._get_physical_cpus_macos()
                elif self._platform == "Windows":
                    result = self._get_physical_cpus_windows()
                else:
                    result = os.cpu_count() or 1

            self._cache[cache_key] = result
            return result

        except Exception:
            return os.cpu_count() or 1

    def _get_physical_cpus_linux(self) -> int:
        """Obter CPUs físicas no Linux."""
        try:
            physical_ids = set()
            with open("/proc/cpuinfo", "r") as f:
                for line in f:
                    if line.startswith("physical id"):
                        physical_ids.add(line.split(":")[1].strip())

            if physical_ids:
                # Contar cores por CPU
                cores_per_cpu = 0
                with open("/proc/cpuinfo", "r") as f:
                    for line in f:
                        if line.startswith("cpu cores"):
                            cores_per_cpu = int(line.split(":")[1].strip())
                            break

                return len(physical_ids) * (cores_per_cpu or 1)

        except Exception:
            pass

        return os.cpu_count() or 1

    def _get_physical_cpus_macos(self) -> int:
        """Obter CPUs físicas no macOS."""
        try:
            output = subprocess.check_output(
                ["sysctl", "-n", "hw.physicalcpu"],
                stderr=subprocess.DEVNULL,
            ).decode("utf-8")
            return int(output.strip())
        except Exception:
            return os.cpu_count() or 1

    def _get_physical_cpus_windows(self) -> int:
        """Obter CPUs físicas no Windows."""
        try:
            output = subprocess.check_output(
                "wmic cpu get NumberOfCores /value",
                shell=True,
                stderr=subprocess.DEVNULL,
            ).decode("utf-8")

            total = 0
            for line in output.splitlines():
                if line.startswith("NumberOfCores="):
                    total += int(line.split("=")[1])

            return total if total > 0 else os.cpu_count() or 1

        except Exception:
            return os.cpu_count() or 1

    def cpu_freq(self) -> Dict[str, float]:
        """
        Obter frequência da CPU.

        Returns:
            Dict com: current, min, max (em MHz)
        """
        cache_key = "cpu_freq"
        if cache_key in self._cache:
            return self._cache[cache_key]

        result = {"current": 0.0, "min": 0.0, "max": 0.0}

        try:
            if self._platform == "Windows":
                result = self._get_cpu_freq_windows()
            elif self._platform == "Linux":
                result = self._get_cpu_freq_linux()
            elif self._platform == "Darwin":
                result = self._get_cpu_freq_macos()
            else:
                result = self._get_cpu_freq_fallback()
        except Exception:
            result = self._get_cpu_freq_fallback()

        self._cache[cache_key] = result
        return result

    def _get_cpu_freq_windows(self) -> Dict[str, float]:
        """Obter frequência da CPU no Windows."""
        try:
            # Tentar obter do registry ou WMI
            output = subprocess.check_output(
                "wmic cpu get CurrentClockSpeed /value",
                shell=True,
                stderr=subprocess.DEVNULL,
            ).decode("utf-8")

            for line in output.splitlines():
                if line.startswith("CurrentClockSpeed="):
                    mhz = int(line.split("=")[1])
                    return {"current": float(mhz), "min": float(mhz * 0.8), "max": float(mhz * 1.2)}

        except Exception:
            pass

        return self._get_cpu_freq_fallback()

    def _get_cpu_freq_linux(self) -> Dict[str, float]:
        """Obter frequência da CPU no Linux."""
        try:
            with open("/proc/cpuinfo", "r") as f:
                for line in f:
                    if "cpu MHz" in line:
                        mhz = float(line.split(":")[1].strip())
                        return {"current": mhz, "min": mhz * 0.8, "max": mhz * 1.2}
        except Exception:
            pass

        return self._get_cpu_freq_fallback()

    def _get_cpu_freq_macos(self) -> Dict[str, float]:
        """Obter frequência da CPU no macOS."""
        try:
            output = subprocess.check_output(
                ["sysctl", "-n", "hw.cpufrequency"],
                stderr=subprocess.DEVNULL,
            ).decode("utf-8")
            hz = int(output.strip())
            mhz = hz / 1_000_000
            return {"current": mhz, "min": mhz * 0.8, "max": mhz * 1.2}
        except Exception:
            pass

        return self._get_cpu_freq_fallback()

    def _get_cpu_freq_fallback(self) -> Dict[str, float]:
        """Fallback para frequência da CPU."""
        # Valores estimados
        return {"current": 2500.0, "min": 800.0, "max": 4000.0}

    def disk_usage(self, path: str) -> Dict[str, int]:
        """
        Obter informações de uso de disco.

        Args:
            path: Caminho do diretório

        Returns:
            Dict com: total, used, free, percent
        """
        cache_key = f"disk_usage_{path}"
        if cache_key in self._cache:
            return self._cache[cache_key]

        try:
            stat = os.statvfs(path)

            total = stat.f_blocks * stat.f_frsize
            free = stat.f_bfree * stat.f_frsize
            available = stat.f_bavail * stat.f_frsize
            used = total - free

            percent = ((total - available) / total) * 100 if total > 0 else 0.0

            result = {
                "total": total,
                "used": used,
                "free": free,
                "percent": percent,
            }

            self._cache[cache_key] = result
            return result

        except Exception:
            # Fallback
            return {"total": 0, "used": 0, "free": 0, "percent": 0.0}


# Singleton global
_system_utils: Optional[SystemUtils] = None


def get_system_utils() -> SystemUtils:
    """Obter instância singleton de SystemUtils."""
    global _system_utils
    if _system_utils is None:
        _system_utils = SystemUtils()
    return _system_utils


# Convenience functions (API compatível com psutil)
def virtual_memory() -> Dict[str, Any]:
    """Obter memória virtual."""
    return get_system_utils().virtual_memory()


def cpu_count(logical: bool = True) -> int:
    """Obter número de CPUs."""
    return get_system_utils().cpu_count(logical)


def cpu_freq() -> Dict[str, float]:
    """Obter frequência da CPU."""
    return get_system_utils().cpu_freq()


def disk_usage(path: str) -> Dict[str, Any]:
    """Obter uso de disco."""
    return get_system_utils().disk_usage(path)


__all__ = [
    "SystemUtils",
    "get_system_utils",
    "virtual_memory",
    "cpu_count",
    "cpu_freq",
    "disk_usage",
]
