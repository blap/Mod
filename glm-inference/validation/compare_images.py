import numpy as np
import sys

test = np.fromfile(r'C:\Users\Admin\Documents\GitHub\Mod\glm-inference\validation\test_ocr.raw', dtype=np.uint8)
fatura = np.fromfile(r'C:\Users\Admin\Documents\GitHub\Mod\glm-inference\validation\fatura.raw', dtype=np.uint8)

print('test_ocr size:', len(test), file=sys.stderr)
print('fatura size:', len(fatura), file=sys.stderr)
print('Same content:', np.array_equal(test, fatura), file=sys.stderr)

if not np.array_equal(test, fatura):
    diff = np.sum(test != fatura)
    print('Different pixels:', diff, '/', len(test), file=sys.stderr)
    # Show first difference
    for i in range(min(100, len(test))):
        if test[i] != fatura[i]:
            print('First diff at byte', i, ': test=', test[i], 'fatura=', fatura[i], file=sys.stderr)
            break
