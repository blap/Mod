"""Generate C headers with tokenizer vocab/merges as static arrays."""
import json

def escape_c(s):
    return s.replace('\\', '\\\\').replace('"', '\\"').replace('\n', '\\n').replace('\r', '\\r')

with open("H:/GLM-OCR/tokenizer.json", "r", encoding="utf-8") as f:
    data = json.load(f)

vocab = data["model"]["vocab"]
merges = data["model"]["merges"]
added = data.get("added_tokens", [])

vocab_list = [""] * len(vocab)
for token, id in vocab.items():
    vocab_list[id] = token

print(f"Vocab: {len(vocab_list)}, Merges: {len(merges)}, Added: {len(added)}")

# Vocab header
with open("src/tokenizer/tokenizer_vocab.h", "w", encoding="utf-8") as f:
    f.write("#ifndef TOKENIZER_VOCAB_H\n#define TOKENIZER_VOCAB_H\n\n")
    f.write(f"#define VOCAB_SIZE {len(vocab_list)}\n\n")
    f.write("static const char* VOCAB[] = {\n")
    for i, token in enumerate(vocab_list):
        f.write(f'  "{escape_c(token)}",\n')
    f.write("};\n\n#endif\n")
    print("Created tokenizer_vocab.h")

# Merges header  
with open("src/tokenizer/tokenizer_merges.h", "w", encoding="utf-8") as f:
    f.write("#ifndef TOKENIZER_MERGES_H\n#define TOKENIZER_MERGES_H\n\n")
    f.write(f"#define NUM_MERGES {len(merges)}\n\n")
    f.write("typedef struct { const char* first; const char* second; uint32_t merged_id; } MergeRule;\n\n")
    f.write("static const MergeRule MERGES[] = {\n")
    for merge in merges:
        # Merges pode ser lista [t1, t2] ou string "t1 t2"
        if isinstance(merge, list):
            t1, t2 = merge[0], merge[1] if len(merge) > 1 else ""
        else:
            parts = merge.split(" ", 1)
            t1, t2 = (parts[0], parts[1]) if len(parts) == 2 else (merge, "")
        f.write(f'  {{"{escape_c(t1)}", "{escape_c(t2)}", 0}},\n')
    f.write("};\n\n#endif\n")
    print("Created tokenizer_merges.h")

# Added tokens header
with open("src/tokenizer/tokenizer_added.h", "w", encoding="utf-8") as f:
    f.write("#ifndef TOKENIZER_ADDED_H\n#define TOKENIZER_ADDED_H\n\n")
    f.write(f"#define NUM_ADDED {len(added)}\n\n")
    f.write("typedef struct { uint32_t id; const char* content; int special; } AddedToken;\n\n")
    f.write("static const AddedToken ADDED[] = {\n")
    for t in added:
        f.write(f'  {{{t["id"]}, "{escape_c(t["content"])}", {1 if t.get("special") else 0}}},\n')
    f.write("};\n\n#endif\n")
    print("Created tokenizer_added.h")

print("Done! Generated 3 C headers with tokenizer data.")
