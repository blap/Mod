# Script para corrigir head_dim e reshape

$content = Get-Content 'C:\Users\Admin\Documents\GitHub\Mod\src\inference_pio\plugins\common\lazy_model_loader.cpp' -Raw -Encoding UTF8

# Corrigir QWEN3_HEAD_DIM de 256 para 128
$content = $content.Replace('#define QWEN3_HEAD_DIM 256', '#define QWEN3_HEAD_DIM 128')

# Corrigir reshape para usar hidden_size diretamente
$oldReshape = '    std::cout << "  Reshaping Q, K, V for GQA..." << std::endl;
    
    // Para Qwen3-VL-2B: hidden_size = 2048, mas Q/K/V tem apenas hidden_size canais
    // Q proj: [B*S, hidden_size] onde hidden_size = num_heads * head_dim = 16 * 256 = 4096
    // Mas no Qwen3-VL-2B, hidden_size = 2048 e head_dim = 256, entao num_heads * head_dim = 4096 != 2048
    // Isso significa que Qwen3-VL-2B usa uma arquitetura diferente
    // Vamos assumir que q_proj ja esta no formato correto [B*S, hidden_size]
    // e hidden_size = num_heads * head_dim para GQA
    
    // Na verdade, para Qwen3-VL-2B:
    // - hidden_size = 2048
    // - num_heads = 16
    // - head_dim = 256  (2048 / 16 = 128, nao 256!)
    // Entao head_dim correto e 128, nao 256
    
    // Vamos usar o head_dim correto: hidden_size / num_heads
    int actual_head_dim = hidden_size / num_heads;  // 2048 / 16 = 128
    std::cout << "  actual_head_dim = " << actual_head_dim << " (hidden_size=" << hidden_size << ", num_heads=" << num_heads << ")" << std::endl;
    
    // Reshape Q: [B*S, hidden_size] -> [B, num_heads, S, head_dim]
    // q_proj[t * hidden_size + h * actual_head_dim + d]
    for (int b = 0; b < batch; b++) {
        for (int h = 0; h < num_heads; h++) {
            for (int s = 0; s < seq_len; s++) {
                for (int d = 0; d < actual_head_dim; d++) {
                    int in_idx = (b * seq_len + s) * hidden_size + h * actual_head_dim + d;
                    int out_idx = ((b * num_heads + h) * seq_len + s) * actual_head_dim + d;
                    Q[out_idx] = q_proj[in_idx];
                }
            }
        }
    }

    // Reshape K: [B*S, kv_hidden] -> [B, kv_heads, S, head_dim]
    // kv_hidden = kv_heads * actual_head_dim = 8 * 128 = 1024
    int kv_hidden = kv_heads * actual_head_dim;
    for (int b = 0; b < batch; b++) {
        for (int h = 0; h < kv_heads; h++) {
            for (int s = 0; s < seq_len; s++) {
                for (int d = 0; d < actual_head_dim; d++) {
                    int in_idx = (b * seq_len + s) * kv_hidden + h * actual_head_dim + d;
                    int out_idx = ((b * kv_heads + h) * seq_len + s) * actual_head_dim + d;
                    K[out_idx] = k_proj[in_idx];
                }
            }
        }
    }

    // Reshape V: [B*S, kv_hidden] -> [B, kv_heads, S, head_dim]
    for (int b = 0; b < batch; b++) {
        for (int h = 0; h < kv_heads; h++) {
            for (int s = 0; s < seq_len; s++) {
                for (int d = 0; d < actual_head_dim; d++) {
                    int in_idx = (b * seq_len + s) * kv_hidden + h * actual_head_dim + d;
                    int out_idx = ((b * kv_heads + h) * seq_len + s) * actual_head_dim + d;
                    V[out_idx] = v_proj[in_idx];
                }
            }
        }
    }'

$newReshape = '    std::cout << "  Reshaping Q, K, V for GQA..." << std::endl;
    
    // Para Qwen3-VL-2B: hidden_size = num_heads * head_dim = 16 * 128 = 2048
    // q_proj: [B*S, hidden_size] = [B*S, 2048]
    // Q: [B, num_heads, S, head_dim] = [B, 16, S, 128]
    
    // Reshape Q: [B*S, hidden_size] -> [B, num_heads, S, head_dim]
    for (int b = 0; b < batch; b++) {
        for (int h = 0; h < num_heads; h++) {
            for (int s = 0; s < seq_len; s++) {
                for (int d = 0; d < head_dim; d++) {
                    int in_idx = (b * seq_len + s) * hidden_size + h * head_dim + d;
                    int out_idx = ((b * num_heads + h) * seq_len + s) * head_dim + d;
                    Q[out_idx] = q_proj[in_idx];
                }
            }
        }
    }

    // Reshape K: [B*S, kv_hidden] -> [B, kv_heads, S, head_dim]
    // kv_hidden = kv_heads * head_dim = 8 * 128 = 1024
    int kv_hidden = kv_heads * head_dim;
    for (int b = 0; b < batch; b++) {
        for (int h = 0; h < kv_heads; h++) {
            for (int s = 0; s < seq_len; s++) {
                for (int d = 0; d < head_dim; d++) {
                    int in_idx = (b * seq_len + s) * kv_hidden + h * head_dim + d;
                    int out_idx = ((b * kv_heads + h) * seq_len + s) * head_dim + d;
                    K[out_idx] = k_proj[in_idx];
                }
            }
        }
    }

    // Reshape V: [B*S, kv_hidden] -> [B, kv_heads, S, head_dim]
    for (int b = 0; b < batch; b++) {
        for (int h = 0; h < kv_heads; h++) {
            for (int s = 0; s < seq_len; s++) {
                for (int d = 0; d < head_dim; d++) {
                    int in_idx = (b * seq_len + s) * kv_hidden + h * head_dim + d;
                    int out_idx = ((b * kv_heads + h) * seq_len + s) * head_dim + d;
                    V[out_idx] = v_proj[in_idx];
                }
            }
        }
    }'

$content = $content.Replace($oldReshape, $newReshape)
$content | Out-File 'C:\Users\Admin\Documents\GitHub\Mod\src\inference_pio\plugins\common\lazy_model_loader.cpp' -Encoding UTF8 -NoNewline

Write-Host "Correcao head_dim e reshape concluida"
