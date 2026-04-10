"""
Extract tokenizer data and generate C-compatible arrays.
Usage: python scripts/extract_tokenizer.py
"""
import json
import sys

def extract_tokenizer():
    print("Loading tokenizer.json...")
    with open("H:/GLM-OCR/tokenizer.json", "r", encoding="utf-8") as f:
        tok_data = json.load(f)
    
    with open("H:/GLM-OCR/tokenizer_config.json", "r", encoding="utf-8") as f:
        config = json.load(f)
    
    vocab = tok_data["model"]["vocab"]
    merges = tok_data["model"]["merges"]
    added = tok_data.get("added_tokens", [])
    
    print(f"Vocab: {len(vocab)} tokens")
    print(f"Merges: {len(merges)} rules")
    print(f"Added tokens: {len(added)}")
    
    # Extract special tokens
    special = {}
    for t in added:
        special[t["id"]] = t["content"]
        if t.get("special"):
            print(f"  Special token ID {t['id']}: {repr(t['content'])}")
    
    # Save extracted data
    output = {
        "vocab_size": len(vocab),
        "num_merges": len(merges),
        "special_tokens": special,
        "config": config
    }
    
    with open("validation/tokenizer_info.json", "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    
    print(f"\nSaved to validation/tokenizer_info.json")
    print(f"\nSpecial tokens from config:")
    for k, v in config.items():
        if "token" in k.lower():
            print(f"  {k}: {v}")

if __name__ == "__main__":
    extract_tokenizer()
