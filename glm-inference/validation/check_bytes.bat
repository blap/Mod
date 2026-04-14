@echo off
python -c "
test = open(r'C:/Users/Admin/Documents/GitHub/Mod/glm-inference/validation/test_ocr.raw', 'rb').read()[:20]
fatura = open(r'C:/Users/Admin/Documents/GitHub/Mod/glm-inference/validation/fatura.raw', 'rb').read()[:20]
print('test_ocr first 20 bytes:', list(test))
print('fatura first 20 bytes:', list(fatura))
"
