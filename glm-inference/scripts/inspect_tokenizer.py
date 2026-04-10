"""Inspect tokenizer.json structure """
import json

with open(r"H:\GLM-OCR\tokenizer.json", "r", encoding="utf-8") as f:
    data = json.load(f)

lines = []
def log(msg):
    lines.append(str(msg))
    print(msg)

log("=== ADDED TOKENS ===")
for t in data["added_tokens"]:
    log(f'  ID {t["id"]}: {repr(t["content"])} special={t.get("special",False)}')

log("")
log("=== NORMALIZER ===")
log(json.dumps(data.get("normalizer"), indent=2, ensure_ascii=False)[:2000])

log("")
log("=== PRE_TOKENIZER ===")
log(json.dumps(data.get("pre_tokenizer"), indent=2, ensure_ascii=False)[:2000])

log("")
log("=== DECODER ===")
log(json.dumps(data.get("decoder"), indent=2, ensure_ascii=False)[:2000])

log("")
log("=== POST_PROCESSOR ===")
log(json.dumps(data.get("post_processor"), indent=2, ensure_ascii=False)[:2000])

log("")
log("=== MODEL DETAILS ===")
m = data["model"]
log(f'Type: {m["type"]}')
log(f'unk_token: {m.get("unk_token")}')
log(f'continuing_subword_prefix: {m.get("continuing_subword_prefix")}')
log(f'end_of_word_suffix: {m.get("end_of_word_suffix")}')
log(f'fuse_unk: {m.get("fuse_unk")}')
log(f'byte_fallback: {m.get("byte_fallback")}')
log(f'ignore_merges: {m.get("ignore_merges")}')

log("")
log("=== VOCAB (first 20) ===")
vocab_items = list(m["vocab"].items())[:20]
for k, v in vocab_items:
    log(f'  {repr(k)}: {v}')

log("")
log("=== VOCAB (last 20) ===")
vocab_items_all = list(m["vocab"].items())
for k, v in vocab_items_all[-20:]:
    log(f'  {repr(k)}: {v}')

log("")
log("=== MERGES (first 10) ===")
for mg in m["merges"][:10]:
    log(f'  {repr(mg)}')

log("")
log(f'=== STATS ===')
log(f'Vocab size: {len(m["vocab"])}')
log(f'Merges: {len(m["merges"])}')
log(f'Added tokens: {len(data["added_tokens"])}')

with open(r"C:\Users\Admin\Documents\GitHub\Mod\glm-inference\validation\tokenizer_inspect.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
