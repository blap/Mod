  
file_path = r'C:\Users\Admin\Documents\GitHub\Mod\src\inference_pio\models\qwen3_vl_2b\model_lazy.py'  
  
with open(file_path, 'r', encoding='utf-8') as f:  
    lines = f.readlines()  
  
new_impl = [  
    '        # Converter input para POINTER(CTensor) se necessario\n',  
    '        if hasattr(input_ids, "_handle"):\n',  
    '            input_tensor = input_ids._handle\n',  
    '        elif isinstance(input_ids, ctypes.POINTER(CTensor)):\n',  
    '            input_tensor = input_ids\n',  
    '        elif isinstance(input_ids, CTensor):\n',  
    '            input_tensor = ctypes.byref(input_ids)\n',  
    '        else:\n',  
    '            input_tensor = ctypes.cast(input_ids, ctypes.POINTER(CTensor))\n',  
    '        \n',  
    '        result = self.lib.lazy_model_loader_forward_embedding(\n',  
    '            self._handle, input_tensor\n',  
    '        )\n',  
] 
  
start_idx = None  
end_idx = None  
for i, line in enumerate(lines):  
    if 'def forward_embedding' in line:  
        start_idx = i  
    if start_idx and 'def forward_layer' in line and i  
        end_idx = i  
        break  
  
if start_idx and end_idx:  
    new_lines = lines[:start_idx+2]  
    new_lines.extend(new_impl)  
    new_lines.extend(['\n', '    def forward_layer(self, layer_idx: int, input_tensor):\n'])  
    new_lines.extend(lines[end_idx+1:])  
    with open(file_path, 'w', encoding='utf-8') as f:  
        f.writelines(new_lines)  
    print(f"Corrigido! {start_idx+1} a {end_idx}")  
else:  
    print("Nao encontrou") 
