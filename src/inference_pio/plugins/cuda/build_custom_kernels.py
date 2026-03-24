"""
=============================================================================
BUILD SCRIPT FOR CUSTOM CUDA KERNELS
=============================================================================

Script de compilação para todos os kernels CUDA customizados.
100% código próprio - ZERO dependências externas.

Suporta:
- CUDA 12.9 (e versões compatíveis)
- Arquiteturas: sm_61, sm_75, sm_80, sm_86
- Windows (MSVC) e Linux (GCC)

Kernels compilados:
1. libtiled_matmul_custom.dll
2. libflash_attention_v1.dll
3. libflash_attention_v2.dll
4. libflash_attention_v3.dll
5. libconv2d_custom.dll
6. libnormalization_custom.dll

Autor: Custom Implementation
"""

import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Tuple

# =============================================================================
# CONFIGURAÇÕES
# =============================================================================

# Diretório base do script
SCRIPT_DIR = Path(__file__).parent.absolute()
C_SRC_DIR = SCRIPT_DIR / "native_src"
BUILD_DIR = SCRIPT_DIR / "build"
OUTPUT_DIR = SCRIPT_DIR

# Kernels para compilar
# Nota: tiled_matmul_custom consolida cuda_matmul
#       normalization_custom consolida cuda_norm
KERNELS = [
    {
        "name": "tiled_matmul_custom",
        "source": "tiled_matmul_custom.cu",
        "output": "libtiled_matmul_custom.dll",
    },
    {
        "name": "flash_attention_v1",
        "source": "flash_attention_v1.cu",
        "output": "libflash_attention_v1.dll",
    },
    {
        "name": "flash_attention_v2",
        "source": "flash_attention_v2.cu",
        "output": "libflash_attention_v2.dll",
    },
    {
        "name": "flash_attention_v3",
        "source": "flash_attention_v3.cu",
        "output": "libflash_attention_v3.dll",
    },
    {
        "name": "conv2d_custom",
        "source": "conv2d_custom.cu",
        "output": "libconv2d_custom.dll",
    },
    {
        "name": "normalization_custom",
        "source": "normalization_custom.cu",
        "output": "libnormalization_custom.dll",
    },
]

# Arquiteturas suportadas (atualizado para sm_61+)
SUPPORTED_ARCHS = ["sm_61", "sm_75", "sm_80", "sm_86"]


# =============================================================================
# DETECÇÃO DE CUDA
# =============================================================================


class CudaDetector:
    """Classe para detectar instalação do CUDA."""

    def __init__(self):
        self.cuda_path = None
        self.nvcc_path = None
        self.version = None
        self.archs = []

    def detect(self) -> bool:
        """Detectar instalação do CUDA."""
        # Tentar encontrar nvcc no PATH
        nvcc = self._find_nvcc()

        if nvcc is None:
            # Tentar caminhos padrão
            nvcc = self._find_nvcc_default_paths()

        if nvcc is None:
            print("ERROR: nvcc not found. Please install CUDA Toolkit.")
            return False

        self.nvcc_path = nvcc
        self.cuda_path = nvcc.parent.parent

        # Obter versão
        self.version = self._get_cuda_version()

        # Determinar arquiteturas suportadas
        self.archs = self._get_supported_archs()

        print("CUDA detected:")
        print(f"  Path: {self.cuda_path}")
        print(f"  Version: {self.version}")
        print(f"  Architectures: {', '.join(self.archs)}")

        return True

    def _find_nvcc(self) -> Optional[Path]:
        """Procurar nvcc no PATH."""
        nvcc_name = "nvcc.exe" if platform.system() == "Windows" else "nvcc"

        for path_dir in os.environ.get("PATH", "").split(os.pathsep):
            nvcc_path = Path(path_dir) / nvcc_name
            if nvcc_path.exists():
                return nvcc_path

        return None

    def _find_nvcc_default_paths(self) -> Optional[Path]:
        """Procurar nvcc em caminhos padrão."""
        system = platform.system()

        if system == "Windows":
            # Caminhos padrão do Windows
            default_paths = [
                r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA",
                r"C:\Program Files (x86)\NVIDIA GPU Computing Toolkit\CUDA",
            ]

            for base_path in default_paths:
                if os.path.exists(base_path):
                    # Procurar subdiretório de versão
                    for item in sorted(os.listdir(base_path), reverse=True):
                        nvcc_path = Path(base_path) / item / "bin" / "nvcc.exe"
                        if nvcc_path.exists():
                            return nvcc_path

        elif system == "Linux":
            default_paths = [
                "/usr/local/cuda/bin/nvcc",
                "/opt/cuda/bin/nvcc",
            ]

            for path in default_paths:
                if os.path.exists(path):
                    return Path(path)

        return None

    def _get_cuda_version(self) -> str:
        """Obter versão do CUDA."""
        try:
            result = subprocess.run(
                [str(self.nvcc_path), "--version"], capture_output=True, text=True, timeout=10
            )

            for line in result.stdout.split("\n"):
                if "release" in line.lower():
                    # Extrair versão (ex: "release 12.0, V12.0.142")
                    parts = line.split("release")
                    if len(parts) > 1:
                        version = parts[1].strip().split(",")[0]
                        return version

            return "unknown"

        except Exception as e:
            print(f"Warning: Could not get CUDA version: {e}")
            return "unknown"

    def _get_supported_archs(self) -> List[str]:
        """Obter arquiteturas suportadas pelo GPU atual."""
        # Por padrão, retornar todas as arquiteturas suportadas
        # Em produção, poderíamos detectar o GPU atual
        return SUPPORTED_ARCHS.copy()

    def get_compile_arch_flags(self) -> List[str]:
        """Obter flags de arquitetura para compilação."""
        flags = []
        for arch in self.archs:
            flags.append(f"-gencode=arch=compute_{arch[3:]},code={arch}")
        return flags


# =============================================================================
# COMPILADOR
# =============================================================================


class CudaCompiler:
    """Classe para compilar kernels CUDA."""

    def __init__(self, cuda_detector: CudaDetector):
        self.detector = cuda_detector
        self.build_dir = BUILD_DIR
        self.output_dir = OUTPUT_DIR

        # Criar diretórios
        self.build_dir.mkdir(exist_ok=True)

    def compile_kernel(self, kernel: dict) -> Tuple[bool, str]:
        """
        Compilar um kernel CUDA.

        Args:
            kernel: Dicionário com informações do kernel

        Returns:
            Tuple (success, message)
        """
        source = self._get_source_path(kernel["source"])
        output = self._get_output_path(kernel["output"])
        obj_file = self.build_dir / f"{kernel['name']}.obj"

        if not source.exists():
            return False, f"Source file not found: {source}"

        print(f"\nCompiling {kernel['name']}...")

        # Construir comando de compilação
        cmd = self._build_compile_command(source, obj_file)

        # Executar compilação
        success, message = self._run_command(cmd)

        if not success:
            return False, f"Compilation failed: {message}"

        # Linkar (se necessário)
        if platform.system() == "Windows":
            link_cmd = self._build_link_command(obj_file, output)
            success, message = self._run_command(link_cmd)

            if not success:
                return False, f"Linking failed: {message}"
        else:
            # No Linux, nvcc já produz o .so diretamente
            shutil.move(obj_file, output)

        print(f"  ✓ Compiled: {output.name}")
        return True, str(output)

    def _get_source_path(self, source_name: str) -> Path:
        """Obter caminho completo do arquivo fonte."""
        return C_SRC_DIR / source_name

    def _get_output_path(self, output_name: str) -> Path:
        """Obter caminho completo do arquivo de saída."""
        return self.output_dir / output_name

    def _build_compile_command(self, source: Path, output: Path) -> List[str]:
        """Construir comando de compilação."""
        cmd = [
            str(self.detector.nvcc_path),
            "-c",  # Compilar apenas (não linkar)
            "-o",
            str(output),
            str(source),
        ]

        # Adicionar flags de arquitetura
        cmd.extend(self.detector.get_compile_arch_flags())

        # Flags de otimização
        cmd.extend(
            [
                "-O3",
                "--use_fast_math",
                "-Xcompiler",
                "/O2" if platform.system() == "Windows" else "-O3",
            ]
        )

        # Flags específicas para Windows
        if platform.system() == "Windows":
            cmd.extend(
                [
                    "-Xcompiler",
                    "/MD",
                    "-Xcompiler",
                    "/EHsc",
                    "-Xcompiler",
                    "/W3",
                    "-Xcompiler",
                    "/nologo",
                ]
            )

        # Definir macro para Windows
        cmd.extend(["-D_WIN32"])

        return cmd

    def _build_link_command(self, obj_file: Path, output: Path) -> List[str]:
        """Construir comando de linkagem (Windows)."""
        # Usar link.exe do MSVC
        link_exe = self._find_link_exe()

        if link_exe is None:
            # Fallback: usar nvcc para linkar
            return [
                str(self.detector.nvcc_path),
                "-shared",
                "-o",
                str(output),
                str(obj_file),
                "-lcudart",
            ]

        cmd = [
            str(link_exe),
            "/DLL",
            "/OUT:" + str(output),
            str(obj_file),
            "/NOLOGO",
        ]

        # Adicionar bibliotecas CUDA
        cuda_lib_dir = self.detector.cuda_path / "lib" / "x64"
        if cuda_lib_dir.exists():
            cmd.append(f"/LIBPATH:{cuda_lib_dir}")

        cmd.extend(
            [
                "cudart.lib",
                "kernel32.lib",
                "user32.lib",
                "gdi32.lib",
                "winspool.lib",
                "comdlg32.lib",
                "advapi32.lib",
                "shell32.lib",
                "ole32.lib",
                "oleaut32.lib",
                "uuid.lib",
                "odbc32.lib",
                "odbccp32.lib",
            ]
        )

        return cmd

    def _find_link_exe(self) -> Optional[Path]:
        """Procurar link.exe do MSVC."""
        if platform.system() != "Windows":
            return None

        # Procurar no PATH
        for path_dir in os.environ.get("PATH", "").split(os.pathsep):
            link_path = Path(path_dir) / "link.exe"
            if link_path.exists():
                return link_path

        # Procurar em instalações do Visual Studio
        vs_paths = [
            r"C:\Program Files (x86)\Microsoft Visual Studio",
            r"C:\Program Files\Microsoft Visual Studio",
        ]

        for base in vs_paths:
            if os.path.exists(base):
                for root, dirs, files in os.walk(base):
                    if "link.exe" in files:
                        return Path(root) / "link.exe"

        return None

    def _run_command(self, cmd: List[str]) -> Tuple[bool, str]:
        """Executar comando e retornar resultado."""
        try:
            print(f"  Running: {' '.join(cmd)}")

            result = subprocess.run(
                cmd, capture_output=True, text=True, timeout=300  # 5 minutos timeout
            )

            if result.returncode != 0:
                error_msg = result.stderr if result.stderr else result.stdout
                return False, error_msg

            return True, result.stdout

        except subprocess.TimeoutExpired:
            return False, "Compilation timed out"
        except Exception as e:
            return False, str(e)


# =============================================================================
# FUNÇÕES PRINCIPAIS
# =============================================================================


def build_custom_kernels(selective: Optional[List[str]] = None) -> dict:
    """
    Compilar todos os kernels CUDA customizados.

    Args:
        selective: Lista de kernels para compilar (None para todos)

    Returns:
        Dicionário com resultados da compilação
    """
    print("=" * 60)
    print("BUILD CUSTOM CUDA KERNELS")
    print("=" * 60)

    # Detectar CUDA
    detector = CudaDetector()
    if not detector.detect():
        return {"success": False, "error": "CUDA not found"}

    # Criar compilador
    compiler = CudaCompiler(detector)

    # Filtrar kernels se necessário
    kernels_to_build = KERNELS
    if selective:
        kernels_to_build = [k for k in KERNELS if k["name"] in selective]

    # Compilar cada kernel
    results = {"success": True, "compiled": [], "failed": [], "errors": {}}

    for kernel in kernels_to_build:
        success, message = compiler.compile_kernel(kernel)

        if success:
            results["compiled"].append(kernel["name"])
        else:
            results["failed"].append(kernel["name"])
            results["errors"][kernel["name"]] = message
            results["success"] = False

    # Resumo
    print("\n" + "=" * 60)
    print("BUILD SUMMARY")
    print("=" * 60)
    print(f"Compiled: {len(results['compiled'])}/{len(kernels_to_build)}")

    if results["compiled"]:
        print("\nSuccessfully compiled:")
        for name in results["compiled"]:
            print(f"  ✓ {name}")

    if results["failed"]:
        print("\nFailed to compile:")
        for name in results["failed"]:
            print(f"  ✗ {name}")
            print(f"    Error: {results['errors'].get(name, 'Unknown')}")

    return results


def copy_dlls(destination: Optional[str] = None) -> bool:
    """
    Copiar DLLs compiladas para pasta de destino.

    Args:
        destination: Diretório de destino (padrão: OUTPUT_DIR)

    Returns:
        True se sucesso
    """
    if destination is None:
        destination = str(OUTPUT_DIR)

    dest_path = Path(destination)
    dest_path.mkdir(exist_ok=True)

    copied = 0

    for kernel in KERNELS:
        source = OUTPUT_DIR / kernel["output"]
        if source.exists():
            dest = dest_path / kernel["output"]
            shutil.copy2(source, dest)
            copied += 1
            print(f"Copied: {kernel['output']} -> {dest}")

    print(f"\nCopied {copied} DLL(s) to {dest_path}")
    return copied > 0


def test_build() -> bool:
    """
    Testar se os kernels foram compilados corretamente.

    Returns:
        True se todos os testes passarem
    """
    print("\n" + "=" * 60)
    print("TEST BUILD")
    print("=" * 60)

    all_passed = True

    for kernel in KERNELS:
        dll_path = OUTPUT_DIR / kernel["output"]

        if not dll_path.exists():
            print(f"  ✗ {kernel['output']} - NOT FOUND")
            all_passed = False
            continue

        # Verificar tamanho do arquivo (deve ser > 0)
        file_size = dll_path.stat().st_size
        if file_size == 0:
            print(f"  ✗ {kernel['output']} - EMPTY FILE")
            all_passed = False
            continue

        # Tentar carregar a DLL
        try:
            import ctypes

            ctypes.CDLL(str(dll_path))
            print(f"  ✓ {kernel['output']} - OK ({file_size} bytes)")
        except OSError as e:
            print(f"  ✗ {kernel['output']} - LOAD FAILED: {e}")
            all_passed = False

    return all_passed


def clean_build():
    """Limpar arquivos de build."""
    print("Cleaning build files...")

    # Remover diretório de build
    if BUILD_DIR.exists():
        shutil.rmtree(BUILD_DIR)
        print(f"  Removed: {BUILD_DIR}")

    # Remover DLLs
    for kernel in KERNELS:
        dll_path = OUTPUT_DIR / kernel["output"]
        if dll_path.exists():
            dll_path.unlink()
            print(f"  Removed: {dll_path}")

    # Remover arquivos intermediários
    for ext in ["*.obj", "*.exp", "*.lib", "*.pdb"]:
        for f in OUTPUT_DIR.glob(ext):
            f.unlink()
            print(f"  Removed: {f}")

    print("Clean complete.")


def show_help():
    """Mostrar ajuda."""
    help_text = """
Custom CUDA Kernels Build Script
=================================

Usage:
    python build_custom_kernels.py [command] [options]

Commands:
    build       Compilar todos os kernels (padrão)
    clean       Limpar arquivos de build
    test        Testar kernels compilados
    copy        Copiar DLLs para pasta de destino
    help        Mostrar esta ajuda

Options:
    --selective=name1,name2  Compilar apenas kernels específicos
    --output=DIR             Diretório de saída
    --archs=sm_61,sm_75      Arquiteturas para compilar

Examples:
    python build_custom_kernels.py build
    python build_custom_kernels.py build --selective=tiled_matmul_custom,conv2d_custom
    python build_custom_kernels.py clean
    python build_custom_kernels.py test
    python build_custom_kernels.py copy --output=./bin

Supported Architectures:
    sm_61 (Pascal), sm_75 (Turing), sm_80 (Ampere), sm_86 (Ampere)
"""
    print(help_text)


# =============================================================================
# MAIN
# =============================================================================


def main():
    """Função principal."""
    import argparse

    parser = argparse.ArgumentParser(description="Build Custom CUDA Kernels", add_help=False)
    parser.add_argument(
        "command", nargs="?", default="build", choices=["build", "clean", "test", "copy", "help"]
    )
    parser.add_argument(
        "--selective", type=str, default=None, help="Kernels específicos para compilar"
    )
    parser.add_argument("--output", type=str, default=None, help="Diretório de saída")
    parser.add_argument("--archs", type=str, default=None, help="Arquiteturas para compilar")
    parser.add_argument("-h", "--help", action="store_true", help="Mostrar ajuda")

    args = parser.parse_args()

    if args.help or args.command == "help":
        show_help()
        return

    if args.command == "clean":
        clean_build()
        return

    if args.command == "test":
        success = test_build()
        sys.exit(0 if success else 1)

    if args.command == "copy":
        copy_dlls(args.output)
        return

    if args.command == "build":
        # Atualizar configurações
        if args.selective:
            selective = args.selective.split(",")
        else:
            selective = None

        if args.archs:
            global SUPPORTED_ARCHS
            SUPPORTED_ARCHS = args.archs.split(",")

        if args.output:
            global OUTPUT_DIR
            OUTPUT_DIR = Path(args.output)

        # Executar build
        results = build_custom_kernels(selective)

        if results["success"]:
            print("\n✓ Build completed successfully!")

            # Copiar DLLs automaticamente
            copy_dlls()

            # Testar build
            test_build()
        else:
            print("\n✗ Build failed!")
            sys.exit(1)


if __name__ == "__main__":
    main()
