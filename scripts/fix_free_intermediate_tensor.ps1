# Script para corrigir free_intermediate_tensor() - NAO liberar mmap

$content = Get-Content 'C:\Users\Admin\Documents\GitHub\Mod\src\inference_pio\plugins\common\lazy_model_loader.cpp' -Raw -Encoding UTF8

$oldFunc = 'static void free_intermediate_tensor(Tensor* t) {
    if (!t) return;
    if (t->shape) free(t->shape);
    if (t->data) free(t->data);
    delete t;
}'

$newFunc = 'static void free_intermediate_tensor(Tensor* t) {
    if (!t) return;
    
    // NAO liberar t->data - ponteiros para mmap sao liberados no destroy!
    // Apenas shape foi alocado dinamicamente
    if (t->shape) {
        free(t->shape);
        t->shape = nullptr;
    }
    
    delete t;
}'

$content = $content.Replace($oldFunc, $newFunc)
$content | Out-File 'C:\Users\Admin\Documents\GitHub\Mod\src\inference_pio\plugins\common\lazy_model_loader.cpp' -Encoding UTF8 -NoNewline

Write-Host "Correcao free_intermediate_tensor concluida"
