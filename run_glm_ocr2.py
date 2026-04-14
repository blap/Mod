import sys
sys.stdout.reconfigure(line_buffering=True)
import time
print(f'Time: {time.time()}', flush=True)

from transformers import AutoProcessor, AutoModelForImageTextToText
import torch
from PIL import Image

MODEL_PATH = 'H:/GLM-OCR'
IMAGE_PATH = r'C:\Users\Admin\Documents\GitHub\Mod\Fatura1324168 CCA_1.png'

print('Loading model...', flush=True)
model = AutoModelForImageTextToText.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.bfloat16,
    device_map='cpu',
)
processor = AutoProcessor.from_pretrained(MODEL_PATH)
print('Model loaded.', flush=True)

image = Image.open(IMAGE_PATH).convert('RGB')
w, h = image.size
print(f'Original: {w}x{h}', flush=True)

max_dim = 672
if w > max_dim or h > max_dim:
    scale = max_dim / max(w, h)
    new_w = int(w * scale)
    new_h = int(h * scale)
    image = image.resize((new_w, new_h), Image.LANCZOS)
    print(f'Resized: {image.size}', flush=True)
else:
    print('No resize', flush=True)

messages = [{
    'role': 'user',
    'content': [
        {'type': 'image', 'image': image},
        {'type': 'text', 'text': 'Text Recognition:'}
    ],
}]

print('Processing inputs...', flush=True)
inputs = processor.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,
    return_dict=True,
    return_tensors='pt',
    padding=True,
).to(model.device)
inputs.pop('token_type_ids', None)
print(f'Input shape: {inputs["input_ids"].shape}', flush=True)

print('Generating...', flush=True)
generated_ids = model.generate(**inputs, max_new_tokens=512)
print(f'Generated {len(generated_ids[0])} tokens', flush=True)
output_text = processor.decode(generated_ids[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)

print('')
print('=' * 60)
print('GLM-OCR RESULT')
print('=' * 60)
print(output_text)
