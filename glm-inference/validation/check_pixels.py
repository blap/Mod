import numpy as np
import sys

test = np.fromfile('C:/Users/Admin/Documents/GitHub/Mod/glm-inference/validation/test_ocr.raw', dtype=np.uint8).reshape(336, 336, 3)
fatura = np.fromfile('C:/Users/Admin/Documents/GitHub/Mod/glm-inference/validation/fatura.raw', dtype=np.uint8).reshape(336, 336, 3)

# Count non-white pixels (any channel < 240)
test_nonwhite = np.any(test < 240, axis=2).sum()
fatura_nonwhite = np.any(fatura < 240, axis=2).sum()

sys.stderr.write('test_ocr non-white pixels: %d / %d (%.1f%%)\n' % (test_nonwhite, 336*336, 100.0*test_nonwhite/(336*336)))
sys.stderr.write('fatura non-white pixels: %d / %d (%.1f%%)\n' % (fatura_nonwhite, 336*336, 100.0*fatura_nonwhite/(336*336)))

# Check mean values
sys.stderr.write('test_ocr mean RGB: %.1f, %.1f, %.1f\n' % (test[:,:,0].mean(), test[:,:,1].mean(), test[:,:,2].mean()))
sys.stderr.write('fatura mean RGB: %.1f, %.1f, %.1f\n' % (fatura[:,:,0].mean(), fatura[:,:,1].mean(), fatura[:,:,2].mean()))

sys.stderr.flush()
