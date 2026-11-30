import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "dicta-il/DictaLM-3.0-1.7B-Instruct"
PROMPT_TMPL = "סכם בקצרה את הכתבה הבאה בעברית, במשפט או שניים, באופן נאמן למקור בלבד:\n\n{article}"

PREMISE = open("article_73088.txt", encoding="utf-8").read()

def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32)
    model.to(device)
    model.eval()

    msgs = [{"role": "user", "content": PROMPT_TMPL.format(article=PREMISE)}]
    text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=3072).to(device)
    print(f"input length: {enc['input_ids'].shape[1]} tokens")
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=250, do_sample=False,
                              pad_token_id=tokenizer.eos_token_id)
    gen = tokenizer.decode(out[0][enc['input_ids'].shape[1]:], skip_special_tokens=True)
    print("\n=== GENERATED SUMMARY ===")
    print(gen)

if __name__ == "__main__":
    main()
