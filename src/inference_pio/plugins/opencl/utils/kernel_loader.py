"""
Kernel Loader para OpenCL

Carrega kernels OpenCL de arquivos .cl.
Não importa nada de common/, plugins/cpu/, plugins/cuda/, ou models/.
"""

import ctypes
import os
from typing import Any, Dict, Optional

from inference_pio.plugins.opencl.cl_loader import OpenCLLoader
from inference_pio.plugins.opencl.cl_api import OpenCLAPI


class KernelLoader:
    """
    Carregador de kernels OpenCL.

    Carrega kernels de arquivos .cl ou source strings.
    """

    def __init__(self, api: OpenCLAPI, context):
        self.api = api
        self.context = context
        self.programs: Dict[str, Any] = {}
        self.kernels: Dict[str, Any] = {}

    def load_from_file(self, filepath: str, device) -> bool:
        """
        Carrega kernel de arquivo .cl.

        Args:
            filepath: Caminho para arquivo .cl
            device: Dispositivo OpenCL

        Returns:
            True se sucesso.
        """
        if not os.path.exists(filepath):
            return False

        with open(filepath, "r", encoding="utf-8") as f:
            source = f.read()

        return self.load_from_source(source, device)

    def load_from_source(self, source: str, device) -> bool:
        """
        Carrega kernel de string source.

        Args:
            source: Código OpenCL source
            device: Dispositivo OpenCL

        Returns:
            True se sucesso.
        """
        try:
            source_bytes = source.encode("utf-8")
            err = ctypes.c_int()

            # Criar programa
            program = self.api.lib.clCreateProgramWithSource(
                self.context,
                1,
                ctypes.byref(ctypes.c_char_p(source_bytes)),
                None,
                ctypes.byref(err),
            )

            if err.value != 0 or program is None:
                return False

            # Build
            device_ptr = ctypes.c_void_p(device)
            err = ctypes.c_int()
            self.api.lib.clBuildProgram(
                program, 1, ctypes.byref(device_ptr), b"", None, None, ctypes.byref(err)
            )

            if err.value != 0:
                # Obter build log
                log_size = ctypes.c_size_t()
                self.api.lib.clGetProgramBuildInfo(
                    program, device_ptr, 0x1183, 0, None, ctypes.byref(log_size)
                )
                log = ctypes.create_string_buffer(log_size.value)
                self.api.lib.clGetProgramBuildInfo(
                    program, device_ptr, 0x1183, log_size.value, log, None
                )
                return False

            # Obter kernels
            num_kernels = ctypes.c_size_t()
            self.api.lib.clCreateKernelsInProgram(
                program, 0, None, ctypes.byref(num_kernels)
            )

            if num_kernels.value > 0:
                kernels = (ctypes.c_void_p * num_kernels.value)()
                self.api.lib.clCreateKernelsInProgram(
                    program, num_kernels.value, kernels, None
                )

                # Obter nomes dos kernels
                for kernel in kernels:
                    name_size = ctypes.c_size_t()
                    self.api.lib.clGetKernelInfo(
                        kernel, 0x1190, 0, None, ctypes.byref(name_size)
                    )
                    name_buffer = ctypes.create_string_buffer(name_size.value)
                    self.api.lib.clGetKernelInfo(
                        kernel, 0x1190, name_size.value, name_buffer, None
                    )
                    kernel_name = name_buffer.value.decode("utf-8")
                    self.kernels[kernel_name] = kernel

            self.programs[filepath if hasattr(filepath, "__str__") else "source"] = program
            return True

        except Exception:
            return False

    def get_kernel(self, name: str):
        """
        Obtém kernel por nome.

        Args:
            name: Nome do kernel

        Returns:
            Kernel ou None.
        """
        return self.kernels.get(name)

    def cleanup(self):
        """Libera recursos."""
        for kernel in self.kernels.values():
            if kernel:
                try:
                    self.api.lib.clReleaseKernel(kernel)
                except Exception:
                    pass

        for program in self.programs.values():
            if program:
                try:
                    self.api.lib.clReleaseProgram(program)
                except Exception:
                    pass

        self.kernels.clear()
        self.programs.clear()
