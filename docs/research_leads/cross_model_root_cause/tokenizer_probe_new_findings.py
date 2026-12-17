import os, json
os.environ["HF_HOME"] = "/tmp/tok_cache"
os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"
import truststore
truststore.inject_into_ssl()

# Each entry: (correct_word, error_word, gloss, which_tokenizers_to_check)
PAIRS = [
    ("גור", "גורה", "puppy (masc.) -> puppy (fem., Kira case)", ["o200k_base", "Qwen/Qwen3-32B", "moonshotai/Kimi-K2-Instruct"]),
    ("כלב", "כלבה", "dog (masc.) -> dog (fem., Kira case)", ["o200k_base", "Qwen/Qwen3-32B", "moonshotai/Kimi-K2-Instruct"]),
    ("שיגדל", "שתגדל", "he will grow -> she will grow (Kira case)", ["o200k_base", "Qwen/Qwen3-32B", "moonshotai/Kimi-K2-Instruct"]),
    ("יוגלה", "מתגלה", "will be banished (hufal) -> is revealed (hitpael), same root ג-ל-ה (Ministral vase case)", ["mistralai/Ministral-8B-Instruct-2410"]),
    ("תאומים", "תאום", "twins (pl./idiom 'I was twins') -> a twin (sg.), Reuveni autobiography case", ["Qwen/Qwen3-32B"]),
    ("נבגדים", "בוגדים", "those betrayed (nifal, passive) -> those betraying (paal, active), Golan Telecom case", ["mistralai/Ministral-8B-Instruct-2410"]),
]

RESULTS = []

def tiktoken_split(name, word):
    import tiktoken
    enc = tiktoken.get_encoding(name)
    ids = enc.encode(word)
    return [enc.decode([i]) for i in ids]

_hf_cache = {}
def hf_split(model_id, word):
    from transformers import AutoTokenizer
    if model_id not in _hf_cache:
        try:
            _hf_cache[model_id] = AutoTokenizer.from_pretrained(model_id)
        except Exception as e:
            _hf_cache[model_id] = e
    tok = _hf_cache[model_id]
    if isinstance(tok, Exception):
        raise tok
    ids = tok.encode(word, add_special_tokens=False)
    return [tok.decode([i]) for i in ids]

for correct, error, gloss, tokenizers in PAIRS:
    row = {"correct": correct, "error": error, "gloss": gloss, "by_tokenizer": {}}
    for tk in tokenizers:
        try:
            if tk in ("cl100k_base", "o200k_base"):
                c_pieces = tiktoken_split(tk, correct)
                e_pieces = tiktoken_split(tk, error)
            else:
                c_pieces = hf_split(tk, correct)
                e_pieces = hf_split(tk, error)
            row["by_tokenizer"][tk] = {
                "correct_pieces": c_pieces, "correct_n": len(c_pieces),
                "error_pieces": e_pieces, "error_n": len(e_pieces),
            }
        except Exception as e:
            row["by_tokenizer"][tk] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
    RESULTS.append(row)

out_path = "/private/tmp/claude-502/-Users-amit-avraham-PycharmProjects-urlf-classification/8d93004e-ad4a-48df-9a33-31c792ea0385/scratchpad/tokenizer_probe_new_findings_results.json"
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(RESULTS, f, ensure_ascii=False, indent=2)

print("DONE")
for row in RESULTS:
    print(f"\n{row['correct']} -> {row['error']}  ({row['gloss']})")
    for tk, d in row["by_tokenizer"].items():
        if "error" in d:
            print(f"  {tk}: ERROR {d['error'][:100]}")
        else:
            print(f"  {tk}: correct={d['correct_pieces']} ({d['correct_n']}) | error={d['error_pieces']} ({d['error_n']})")
