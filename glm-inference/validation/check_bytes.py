import sys
test = open('C:/Users/Admin/Documents/GitHub/Mod/glm-inference/validation/test_ocr.raw', 'rb').read()[:20]
fatura = open('C:/Users/Admin/Documents/GitHub/Mod/glm-inference/validation/fatura.raw', 'rb').read()[:20]
sys.stderr.write('test_ocr first 20 bytes: %s\n' % list(test))
sys.stderr.write('fatura first 20 bytes: %s\n' % list(fatura))
sys.stderr.flush()
