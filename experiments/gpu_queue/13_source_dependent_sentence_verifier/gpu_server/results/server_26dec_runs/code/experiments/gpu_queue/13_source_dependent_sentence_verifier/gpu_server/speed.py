"""Time and memory of the 0.4B encoder and of an LLM on the same input. Usage (in the data folder): speed.py encoder=<folder> llm=<hub id>"""
import sys, time, pandas as pd, torch
from transformers import AutoModelForSequenceClassification, AutoModelForCausalLM, AutoTokenizer
dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"); N = 400
d = pd.read_csv("real_sent_test.csv").sample(N, random_state=0); E, S = list(d.E.astype(str)), list(d.sentence.astype(str))
PROMPT = "לפניכם קטע מכתבה ואחריו משפט. האם כל פרט במשפט (שמות, מספרים, מי עשה מה, זמן, כיוון) נתמך בקטע? ענו במילה אחת: כן או לא.\n\nקטע:\n{e}\n\nמשפט:\n{s}"
print(f"Device: {torch.cuda.get_device_name(0) if dev == 'cuda' else dev}. {N} sentences of the real summaries, each with its three evidence sentences.\n\n| Model | Parameters | Batch | Sentences per second | Peak GPU memory |\n|---|---|---|---|---|")
for spec in sys.argv[1:]:
    kind, path = spec.split("=", 1); tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    if kind == "encoder": model = AutoModelForSequenceClassification.from_pretrained(path, trust_remote_code=True).to(dev).eval(); texts = None
    else:
        model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16 if dev == "cuda" else torch.float32).to(dev).eval(); tok.padding_side = "left"; texts = []
        for e, s in zip(E, S):
            msg = [{"role": "user", "content": PROMPT.format(e=e[:3000], s=s)}]
            try: texts.append(tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, enable_thinking=False))
            except TypeError: texts.append(tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True))
    for bs in (1, 16):
        if dev == "cuda": torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
        t0 = time.time()
        with torch.no_grad():
            for i in range(0, N, bs):
                x = tok(E[i:i + bs], S[i:i + bs], return_tensors="pt", truncation="only_first", max_length=512, padding=True) if texts is None else tok(texts[i:i + bs], return_tensors="pt", add_special_tokens=False, padding=True)
                model(**x.to(dev)).logits[:, -1 if texts is not None else slice(None)].float().cpu()
        if dev == "cuda": torch.cuda.synchronize()
        mem = f"{torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB" if dev == "cuda" else "n/a"
        print(f"| {path.rstrip('/').split('/')[-1]} | {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B | {bs} | {N / (time.time() - t0):.1f} | {mem} |", flush=True)
    del model
    if dev == "cuda": torch.cuda.empty_cache()
print("\nOne forward pass per sentence for both models (the LLM answers with one token). The LLM is loaded in half precision on a GPU.")
