#!/bin/bash
# ============================================================================
# BUILD SCRIPT - TDD Tests Flash Attention (Pure C++)
# ============================================================================
#
# Este script compila e executa os testes TDD em C++ puro para Flash Attention.
# Sem dependências externas (pytest, numpy, torch).
#
# Requisitos:
# - CUDA Toolkit 12.9+
# - NVCC compiler
# - GPU compatível (sm_61 ou superior)
#
# Uso: ./build_tests.sh
#
# Autor: Inference PIO Team
# Data: 2026-03-16
# ============================================================================

set -e

# ============================================================================
# CONFIGURAÇÕES
# ============================================================================

# Caminho do CUDA (ajustar conforme instalação)
CUDA_PATH="${CUDA_PATH:-/usr/local/cuda}"

# Arquitetura da GPU (sm_61 = GTX 10xx, sm_75 = RTX 20xx, sm_80 = A100, sm_86 = RTX 30xx)
CUDA_ARCH="${CUDA_ARCH:-sm_61}"

# Nível de otimização
CUDA_OPT="-O3"

# Nome do executável
EXE_NAME="test_flash_attention"

# Arquivo fonte
SRC_FILE="test_flash_attention.cu"

# ============================================================================
# CORES PARA OUTPUT
# ============================================================================

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# ============================================================================
# FUNÇÕES AUXILIARES
# ============================================================================

print_header() {
    echo "======================================================================"
    echo "$1"
    echo "======================================================================"
}

print_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[OK]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[AVISO]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERRO]${NC} $1"
}

# ============================================================================
# VERIFICAÇÕES PRELIMINARES
# ============================================================================

print_header "BUILD SCRIPT - TDD Tests Flash Attention (Pure C++)"
echo ""

# Verificar se CUDA_PATH existe
if [ ! -d "$CUDA_PATH" ]; then
    print_warning "CUDA_PATH não encontrado: $CUDA_PATH"
    print_info "Tentando usar PATH do sistema..."
    
    if ! command -v nvcc &> /dev/null; then
        print_error "nvcc não encontrado no PATH!"
        print_info "Por favor, instale o CUDA Toolkit ou ajuste CUDA_PATH."
        exit 1
    fi
    NVCC="nvcc"
else
    NVCC="$CUDA_PATH/bin/nvcc"
fi

# Verificar se nvcc existe
if [ ! -f "$NVCC" ] && ! command -v nvcc &> /dev/null; then
    print_error "nvcc não encontrado: $NVCC"
    exit 1
fi

print_info "NVCC: $NVCC"
print_info "CUDA_ARCH: $CUDA_ARCH"
print_info "Otimização: $CUDA_OPT"
echo ""

# Verificar se arquivo fonte existe
if [ ! -f "$SRC_FILE" ]; then
    print_error "Arquivo fonte não encontrado: $SRC_FILE"
    exit 1
fi

# ============================================================================
# COMPILAÇÃO
# ============================================================================

print_header "[BUILD] Compilando testes..."

# Opções de compilação
NVCC_OPTS="-arch=$CUDA_ARCH $CUDA_OPT --use_fast_math"

# Adicionar warnings
NVCC_OPTS="$NVCC_OPTS -Xcompiler -Wall"

# Adicionar runtime library dinâmica
NVCC_OPTS="$NVCC_OPTS -cudart shared"

echo "[CMD] $NVCC $NVCC_OPTS -o $EXE_NAME $SRC_FILE"
echo ""

$NVCC $NVCC_OPTS -o "$EXE_NAME" "$SRC_FILE"

if [ $? -ne 0 ]; then
    echo ""
    print_header "[ERRO] Compilação falhou!"
    echo ""
    echo "Possíveis causas:"
    echo "- CUDA Toolkit não instalado corretamente"
    echo "- Versão do CUDA incompatível"
    echo "- Erros de sintaxe no código fonte"
    echo ""
    exit 1
fi

echo ""
print_header "[OK] Compilação concluída com sucesso!"
echo ""

# Verificar se executável foi criado
if [ ! -f "$EXE_NAME" ]; then
    print_error "Executável não foi criado!"
    exit 1
fi

# Tornar executável
chmod +x "$EXE_NAME"

# ============================================================================
# EXECUÇÃO DOS TESTES
# ============================================================================

print_header "[RUN] Executando testes..."
echo ""

# Adicionar CUDA lib ao LD_LIBRARY_PATH
if [ -d "$CUDA_PATH/lib64" ]; then
    export LD_LIBRARY_PATH="$CUDA_PATH/lib64:$LD_LIBRARY_PATH"
elif [ -d "$CUDA_PATH/lib" ]; then
    export LD_LIBRARY_PATH="$CUDA_PATH/lib:$LD_LIBRARY_PATH"
fi

# Executar testes
"./$EXE_NAME"
TEST_RESULT=$?

echo ""

# ============================================================================
# RESULTADO FINAL
# ============================================================================

print_header "RESULTADO FINAL"

if [ $TEST_RESULT -eq 0 ]; then
    print_success "Todos os testes passaram!"
else
    print_error "Alguns testes falharam!"
fi

print_header ""
echo ""

exit $TEST_RESULT
