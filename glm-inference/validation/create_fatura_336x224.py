from PIL import Image
import numpy as np
import os

img_path = r'C:\Users\Admin\Documents\GitHub\Mod\Fatura1324168 CCA_1.png'
out_path = r'C:\Users\Admin\Documents\GitHub\Mod\glm-inference\validation\fatura_336x224.raw'

print(f"Loading: {img_path}")
img = Image.open(img_path).convert('RGB')
print(f"Original: {img.size}")

# Resize to 336x224 (both divisible by 14 and merge=2)
img = img.resize((336, 224), Image.LANCZOS)
print(f"Resized: {img.size}")

arr = np.array(img)
arr.tofile(out_path)
print(f"Created: {os.path.getsize(out_path)} bytes")
print(f"Expected: {336*224*3} bytes")
