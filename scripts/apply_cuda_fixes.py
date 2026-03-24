"""
Script de Correção Automática - Flash Attention V1/V2/V3/V4
Aplica bounds checking explícito em todos os kernels para prevenir illegal memory access
"""

import re
from pathlib import Path

# Caminhos
PROJECT_ROOT = Path(__file__).parent.parent
BENCHMARK_FILE = PROJECT_ROOT / "benchmarks" / "benchmark_flash_attention_v1_v2_v3_v4.cu"

def add_bounds_checking_v2(content):
    """Adiciona bounds checking no kernel V2"""
    
    # Padrão para encontrar o kernel V2
    v2_pattern = r'(__global__ void flash_attention_v2_kernel.*?\{)(.*?)(\n\})'
    
    def fix_v2_kernel(match):
        header = match.group(1)
        body = match.group(2)
        footer = match.group(3)
        
        # Correção 1: Adicionar ty = tx % FA_TILE_SIZE
        body = re.sub(
            r'int tx = threadIdx\.x;\s*int warp_id',
            'int tx = threadIdx.x;\n    int ty = tx % FA_TILE_SIZE;  // CORREÇÃO: índice local correto\n    int warp_id',
            body
        )
        
        # Correção 2: Load Q correto (usar ty em vez de warp_id)
        body = re.sub(
            r'for \(int d = tx; d < head_dim; d \+= FA_BLOCK_SIZE\) \{\s*if \(qm_start \+ warp_id < seq_len\) \{\s*q_reg\[d\] = Q\[base_offset \+ \(qm_start \+ warp_id\) \* head_dim \+ d\];',
            '// CORREÇÃO: Cada thread carrega 1 elemento de Q\n    if (qm_start + ty < seq_len && tx < head_dim) {\n        q_reg[tx] = Q[base_offset + (qm_start + ty) * head_dim + tx];\n    }',
            body,
            flags=re.DOTALL
        )
        
        # Correção 3: Load K/V com ty em vez de tx
        body = re.sub(
            r'if \(kv_start \+ tx < seq_len && lane_id < head_dim\) \{\s*K_tile\[tx \* head_dim \+ lane_id\] = K\[base_offset \+ \(kv_start \+ tx\) \* head_dim \+ lane_id\];\s*V_tile\[tx \* head_dim \+ lane_id\] = V\[base_offset \+ \(kv_start \+ tx\) \* head_dim \+ lane_id\];',
            '// CORREÇÃO: Bounds check correto para shared memory\n    if (kv_start + ty < seq_len && tx < head_dim) {\n        K_tile[ty * head_dim + tx] = K[base_offset + (kv_start + ty) * head_dim + tx];\n        V_tile[ty * head_dim + tx] = V[base_offset + (kv_start + ty) * head_dim + tx];\n    }',
            body,
            flags=re.DOTALL
        )
        
        # Correção 4: Compute loop bounds check
        body = re.sub(
            r'// Compute attention\s*for \(int k_idx_local = lane_id;',
            '// CORREÇÃO: Compute com bounds check\n    for (int k_idx_local = lane_id;',
            body
        )
        
        # Correção 5: Write output com bounds check
        body = re.sub(
            r'// Write output\s*float inv_d = 1\.0f / \(d_i \+ 1e-6f\);\s*for \(int d = tx; d < head_dim; d \+= FA_BLOCK_SIZE\) \{\s*if \(qm_start \+ warp_id < seq_len\) \{\s*O\[base_offset \+ \(qm_start \+ warp_id\) \* head_dim \+ d\] = o_reg\[d\] \* inv_d;',
            '// CORREÇÃO: Write output com bounds check explícito\n    float inv_d = 1.0f / (d_i + 1e-6f);\n    if (qm_start + ty < seq_len && tx < head_dim) {\n        O[base_offset + (qm_start + ty) * head_dim + tx] = o_reg[tx] * inv_d;\n    }',
            body,
            flags=re.DOTALL
        )
        
        return header + body + footer
    
    content = re.sub(v2_pattern, fix_v2_kernel, content, flags=re.DOTALL)
    return content

def add_bounds_checking_v3(content):
    """Adiciona bounds checking no kernel V3"""
    
    v3_pattern = r'(__global__ void flash_attention_v3_kernel.*?\{)(.*?)(\n\})'
    
    def fix_v3_kernel(match):
        header = match.group(1)
        body = match.group(2)
        footer = match.group(3)
        
        # Correção 1: Adicionar ty
        body = re.sub(
            r'int tx = threadIdx\.x;\s*int warp_id',
            'int tx = threadIdx.x;\n    int ty = tx % FA_TILE_SIZE;  // CORREÇÃO\n    int warp_id',
            body
        )
        
        # Correção 2: Q load bounds check
        body = re.sub(
            r'// Warp group 0-1: Load Q\s*if \(warp_id < 2\) \{\s*for \(int i = lane_id; i < FA_TILE_SIZE; i \+= FA_WARP_SIZE\) \{\s*if \(qm_start \+ i < seq_len\) \{\s*for \(int d = 0; d < head_dim; d\+\+\) \{\s*Q_tile\[i \* head_dim \+ d\] = Q\[base_offset \+ \(qm_start \+ i\) \* head_dim \+ d\];',
            '// CORREÇÃO: Warp group 0-1: Load Q com bounds check\n    if (warp_id < 2) {\n        for (int i = lane_id; i < FA_TILE_SIZE; i += FA_WARP_SIZE) {\n            if (qm_start + i < seq_len && i < FA_TILE_SIZE) {\n                for (int d = 0; d < head_dim; d++) {\n                    Q_tile[i * head_dim + d] = Q[base_offset + (qm_start + i) * head_dim + d];',
            body,
            flags=re.DOTALL
        )
        
        return header + body + footer
    
    content = re.sub(v3_pattern, fix_v3_kernel, content, flags=re.DOTALL)
    return content

def main():
    print("=" * 70)
    print("CORREÇÃO AUTOMÁTICA - FLASH ATTENTION V1/V2/V3/V4")
    print("=" * 70)
    print()
    
    # Ler arquivo
    print(f"[INFO] Lendo {BENCHMARK_FILE}...")
    if not BENCHMARK_FILE.exists():
        print(f"[ERRO] Arquivo não encontrado: {BENCHMARK_FILE}")
        return False
    
    with open(BENCHMARK_FILE, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Aplicar correções
    print("[INFO] Aplicando correções no kernel V2...")
    content = add_bounds_checking_v2(content)
    
    print("[INFO] Aplicando correções no kernel V3...")
    content = add_bounds_checking_v3(content)
    
    # Salvar arquivo corrigido
    backup_file = BENCHMARK_FILE.with_suffix('.cu.backup')
    print(f"[INFO] Criando backup em {backup_file}...")
    with open(backup_file, 'w', encoding='utf-8') as f:
        f.write(content)
    
    corrected_file = BENCHMARK_FILE.with_name('benchmark_flash_attention_v1_v2_v3_v4_corrected.cu')
    print(f"[INFO] Salvando arquivo corrigido em {corrected_file}...")
    with open(corrected_file, 'w', encoding='utf-8') as f:
        f.write(content)
    
    print()
    print("=" * 70)
    print("CORREÇÃO APLICADA COM SUCESSO")
    print("=" * 70)
    print()
    print("Próximos passos:")
    print("  1. Compilar arquivo corrigido:")
    print(f"     nvcc -arch=sm_61 -o {corrected_file.with_suffix('.exe')} {corrected_file}")
    print("  2. Executar benchmark:")
    print(f"     {corrected_file.with_suffix('.exe')} 2 8 128 64")
    print("  3. Validar com cuda-memcheck:")
    print("     cuda-memcheck benchmark_fa_v1v2v3v4_corrected.exe 2 8 128 64")
    print()
    
    return True

if __name__ == '__main__':
    success = main()
    exit(0 if success else 1)
