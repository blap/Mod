#!/bin/bash
# =============================================================================
# OPENCL KERNELS - LINUX COMPILE SCRIPT
# =============================================================================
#
# Script para compilar kernels OpenCL para shared objects no Linux.
# Requer:
#   - OpenCL SDK instalado
#   - GCC ou Clang
#   - Path do OpenCL configurado
#
# Uso: ./compile_opencl.sh [kernel_name]
#
# Autor: Custom Implementation
# =============================================================================

set -e

# Configurações
OPENCL_DIR="${OPENCL_DIR:-/usr/local/cuda}"
OPENCL_INCLUDE="${OPENCL_INCLUDE:-/usr/include/CL}"
OPENCL_LIB="${OPENCL_LIB:-/usr/lib/x86_64-linux-gnu}"

# Diretórios do projeto
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
OUTPUT_DIR="${SCRIPT_DIR}"

# Criar diretório de build
mkdir -p "${BUILD_DIR}"

# Compilador
CC="${CC:-gcc}"
CFLAGS="-O3 -fPIC -shared"
LDFLAGS="-lOpenCL"

# Função para compilar kernel
compile_kernel() {
    local KERNEL_NAME="$1"
    local SOURCE_FILE="${SCRIPT_DIR}/${KERNEL_NAME}.c"
    local OUTPUT_FILE="${OUTPUT_DIR}/lib${KERNEL_NAME}.so"

    echo ""
    echo "---------------------------------------------------------------"
    echo "Compilando ${KERNEL_NAME}..."
    echo "---------------------------------------------------------------"

    # Verificar se arquivo fonte existe
    if [ ! -f "${SOURCE_FILE}" ]; then
        echo "ERRO: Arquivo fonte nao encontrado: ${SOURCE_FILE}"
        return 1
    fi

    # Compilar
    echo "Executando: ${CC} ${CFLAGS} -I${OPENCL_INCLUDE} -o ${OUTPUT_FILE} ${SOURCE_FILE} ${LDFLAGS}"
    ${CC} ${CFLAGS} -I"${OPENCL_INCLUDE}" -o "${OUTPUT_FILE}" "${SOURCE_FILE}" ${LDFLAGS}

    if [ $? -ne 0 ]; then
        echo "ERRO: Falha ao compilar ${KERNEL_NAME}"
        return 1
    fi

    echo "SUCESSO: ${OUTPUT_FILE} compilado com sucesso"
    return 0
}

# Compilar todos ou kernel específico
if [ $# -eq 0 ]; then
    echo ""
    echo "================================================================"
    echo "COMPILANDO TODOS OS KERNELS OPENCL"
    echo "================================================================"
    echo ""

    # Lista de kernels
    KERNELS="cl_flash_attention cl_paged_attention cl_deltanet cl_bf16_conversion cl_tensor_core_fallback"

    for KERNEL in ${KERNELS}; do
        compile_kernel "${KERNEL}" || true
    done
else
    compile_kernel "$1"
fi

echo ""
echo "================================================================"
echo "COMPILACAO COMPLETA"
echo "================================================================"
echo ""
echo "Shared objects compilados em: ${OUTPUT_DIR}"
echo ""

# Listar arquivos compilados
ls -la "${OUTPUT_DIR}"/lib*.so 2>/dev/null || echo "Nenhum arquivo .so encontrado"

exit 0
