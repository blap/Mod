from PIL import Image
import numpy as np
import os

img_path = r'C:\Users\Admin\Documents\GitHub\Mod\Fatura1324168 CCA_1.png'
out_path = r'C:\Users\Admin\Documents\GitHub\Mod\glm-inference\validation\fatura_672x476.raw'

print(f"Loading: {img_path}")
img = Image.open(img_path).convert('RGB')
print(f"Original: {img.size}")

# Medium size, divisible by 14 and merge=2 (grid even)
# 672/14=48 (even), 476/14=34 (even)
w, h = 672, 476
print(f"Resizing to: {w}x{h}")
print(f"  W/14={w//14} (even={w//14%2==0}), H/14={h//14} (even={h//14%2==0})")

img = img.resize((w, h), Image.LANCZOS)
arr = np.array(img)
arr.tofile(out_path)
print(f"Created: {os.path.getsize(out_path)} bytes")
print(f"Patches: {h//14*w//14}, Merged: {h//14*w//14//4}")
