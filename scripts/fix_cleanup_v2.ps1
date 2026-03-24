# Script para remover todo codigo residual e duplicado

$content = Get-Content 'C:\Users\Admin\Documents\GitHub\Mod\src\inference_pio\plugins\common\lazy_model_loader.cpp' -Raw -Encoding UTF8

# Encontrar o padrao residual completo
$oldPattern = @'
    }
}

    // LM head (tied with embedding)
    if (name == "lm_head.weight") {
        offset = 8 + 1000000;  // Same as embedding (tied)
        size = QWEN3_VOCAB_SIZE * QWEN3_HIDDEN_SIZE * 4;
        return true;
    }

    // Camadas: offsets sequenciais
    if (name.find("model.language_model.layers.") == 0) {
        // Extrair ndice da camada
        size_t dot1 = name.find('.', 13);
        int layer_idx = std::stoi(name.substr(13, dot1 - 13));

        // Offset aproximado (cada camada ~100MB)
        offset = 8 + 1000000 + (layer_idx * 186000000);
        size = 186000000;  // ~186MB por camada (corrigido)

        return true;
    }

    return false;
}

/* ============================================================================
 * PUBLIC API
 * ============================================================================ */
'@

$newPattern = @'
    }
}

/* ============================================================================
 * PUBLIC API
 * ============================================================================ */
'@

$content = $content.Replace($oldPattern, $newPattern)
$content | Out-File 'C:\Users\Admin\Documents\GitHub\Mod\src\inference_pio\plugins\common\lazy_model_loader.cpp' -Encoding UTF8 -NoNewline

Write-Host "Limpeza concluida"

# Verificar se ainda ha codigo residual
if ($content -like '*// LM head (tied with embedding)*') {
    Write-Host "AVISO: Ainda ha codigo residual no arquivo"
} else {
    Write-Host "OK: Codigo residual removido"
}
