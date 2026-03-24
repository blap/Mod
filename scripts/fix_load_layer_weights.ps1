# Script para adicionar validacao em load_layer_weights()

$content = Get-Content 'C:\Users\Admin\Documents\GitHub\Mod\src\inference_pio\plugins\common\lazy_model_loader.cpp' -Raw -Encoding UTF8

$oldFunc = 'static bool load_layer_weights(LazyModelLoader* loader, int layer_idx, LayerWeights* weights) {
    if (!loader || !loader->mapped_data || !weights) {
        return false;
    }

    std::string base = "model.language_model.layers." + std::to_string(layer_idx) + ".";'

$newFunc = 'static bool load_layer_weights(LazyModelLoader* loader, int layer_idx, LayerWeights* weights) {
    if (!loader || !loader->mapped_data || !weights) {
        std::cerr << "[ERRO] Parametros invalidos em load_layer_weights" << std::endl;
        return false;
    }
    
    // Verificar se mapped_data e valido
    if (loader->file_size < 8) {
        std::cerr << "[ERRO] Arquivo muito pequeno: " << loader->file_size << " bytes" << std::endl;
        return false;
    }
    
    std::cout << "[DEBUG] Carregando camada " << layer_idx << "..." << std::endl;

    std::string base = "model.language_model.layers." + std::to_string(layer_idx) + ".";'

$content = $content.Replace($oldFunc, $newFunc)
$content | Out-File 'C:\Users\Admin\Documents\GitHub\Mod\src\inference_pio\plugins\common\lazy_model_loader.cpp' -Encoding UTF8 -NoNewline

Write-Host "Validacao load_layer_weights concluida"
