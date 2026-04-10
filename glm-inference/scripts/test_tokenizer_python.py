"""
Test Python tokenizer and save test cases for C implementation.
Usage: python scripts/test_tokenizer_python.py
"""
import json
from transformers import AutoTokenizer

def main():
    print("Loading GLM-OCR tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained("H:/GLM-OCR")
    
    test_cases = [
        "Text Recognition:",
        "Table Recognition:",
        "Formula Recognition:",
        "Hello world!",
        "Hello world! 123 @#$",
        "Olá mundo! Português com acentos",
        "中文测试 Chinese characters",
        "A very long text " * 10,
    ]
    
    results = []
    for text in test_cases:
        # Encode
        tokens = tokenizer.encode(text, add_special_tokens=False)
        # Decode
        decoded = tokenizer.decode(tokens, skip_special_tokens=True)
        
        results.append({
            "text": text,
            "tokens": tokens,
            "decoded": decoded,
            "num_tokens": len(tokens),
            "match": text.strip() == decoded.strip()
        })
        
        print(f"\nText: {text[:50]}")
        print(f"Tokens: {len(tokens)}")
        print(f"First 10: {tokens[:10]}")
        print(f"Decoded: {decoded[:50]}")
        print(f"Match: {text.strip() == decoded.strip()}")
    
    # Save for C implementation
    with open("validation/tokenizer_test_cases.json", "w", encoding="utf-8") as f:
        json.dump({
            "vocab_size": tokenizer.vocab_size,
            "eos_token_id": tokenizer.eos_token_id if hasattr(tokenizer, 'eos_token_id') else None,
            "test_cases": results
        }, f, indent=2, ensure_ascii=False)
    
    print(f"\nSaved {len(results)} test cases to validation/tokenizer_test_cases.json")

if __name__ == "__main__":
    main()
