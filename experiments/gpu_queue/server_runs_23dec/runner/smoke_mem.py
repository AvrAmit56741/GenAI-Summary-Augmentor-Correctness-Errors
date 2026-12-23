# smoke_mem.py <model dir> : worst-case memory of the benchmark scorer (batch of the 4 longest pairs, 4,096 tokens, fp32)
import os, sys, time, torch
sys.path.insert(0, os.getcwd()); import run_eval as R
from transformers import AutoModelForSequenceClassification, AutoTokenizer
d = R.load_bench(); d = d.assign(_l=d.premise.str.len() + d.hypothesis.str.len()).sort_values("_l").tail(4)
tok = AutoTokenizer.from_pretrained(sys.argv[1], trust_remote_code=True)
m = AutoModelForSequenceClassification.from_pretrained(sys.argv[1], trust_remote_code=True, torch_dtype=torch.float32).to(R.device()).eval()
enc = tok(list(d.premise), list(d.hypothesis), return_tensors="pt", padding=True, truncation=True, max_length=4096).to(R.device())
t = time.time()
with torch.no_grad(): p = torch.softmax(m(**enc).logits.float(), -1)
print("device", R.device(), "| input shape", tuple(enc["input_ids"].shape), "| probs", p.cpu().numpy().round(3).tolist(),
      "| peak GB %.1f" % (torch.cuda.max_memory_allocated() / 1e9), "| sec %.1f" % (time.time() - t), flush=True)
