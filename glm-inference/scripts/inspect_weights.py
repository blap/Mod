"""
Inspect safetensors file structure
"""
import struct
import json
import sys

def inspect_safetensors(path):
    print(f"Inspecting: {path}\n")
    
    with open(path, 'rb') as f:
        # Read header size (8 bytes, uint64)
        header_size = struct.unpack('<Q', f.read(8))[0]
        print(f"Header size: {header_size:,} bytes ({header_size/1024/1024:.2f} MB)")
        
        # Read header (JSON)
        header_bytes = f.read(header_size)
        header = json.loads(header_bytes.decode('utf-8'))
        
        print(f"\nNumber of tensors: {len(header)}\n")
        
        # Show all tensors
        total_params = 0
        for name, info in header.items():
            shape = info.get('shape', [])
            dtype = info.get('dtype', '')
            offsets = info.get('data_offsets', [])
            
            # Calculate parameters
            if shape:
                params = 1
                for s in shape:
                    params *= s
                total_params += params
            
            print(f"  {name:70s} shape={str(shape):30s} dtype={dtype:8s} size={params:,}")
        
        print(f"\n{'='*80}")
        print(f"Total parameters: {total_params:,}")
        print(f"Parameters (BF16): {total_params * 2 / 1024 / 1024:.2f} MB")
        print(f"Parameters (FP32): {total_params * 4 / 1024 / 1024:.2f} MB")

if __name__ == "__main__":
    path = r"H:\GLM-OCR\model.safetensors"
    if len(sys.argv) > 1:
        path = sys.argv[1]
    
    inspect_safetensors(path)
