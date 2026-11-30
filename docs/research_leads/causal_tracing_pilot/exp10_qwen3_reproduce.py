import sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen3-8B"
PROMPT_TMPL = "סכם בקצרה את הכתבה הבאה בעברית, במשפט או שניים, באופן נאמן למקור בלבד:\n\n{article}"

ARTICLE_FILE = sys.argv[1] if len(sys.argv) > 1 else "article_73088.txt"
PREMISE = open(ARTICLE_FILE, encoding="utf-8").read()

def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"device: {device}, article: {ARTICLE_FILE}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16)
    model.to(device)
    model.eval()
    print("model loaded", flush=True)

    msgs = [{"role": "user", "content": PROMPT_TMPL.format(article=PREMISE)}]
    # disable thinking mode if supported, for a direct summary
    text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=4096).to(device)
    print(f"input length: {enc['input_ids'].shape[1]} tokens", flush=True)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=300, do_sample=False,
                              pad_token_id=tokenizer.eos_token_id)
    gen = tokenizer.decode(out[0][enc['input_ids'].shape[1]:], skip_special_tokens=True)
    print("\n=== GENERATED SUMMARY ===")
    print(gen)

if __name__ == "__main__":
    main()
