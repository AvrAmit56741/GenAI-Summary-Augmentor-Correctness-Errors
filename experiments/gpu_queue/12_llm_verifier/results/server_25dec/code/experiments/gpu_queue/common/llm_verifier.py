"""A causal LLM used as a verifier (experiment 12).

The model reads the article and the summary in one chat turn and is asked whether everything in the summary is
supported. The score is P(yes) / (P(yes) + P(no)) for the first answer token. With lora=True low-rank adapters are
trained and only they are saved; the folder also holds llm_verifier.json (base model, token ids, article token limit).
The class has the interface the pairwise script needs: model(**enc(article, summary)).logits is [1, 2], index 1 = faithful.
"""
import json, os, types
import torch
PROMPT = "להלן כתבה ואחריה טקסט שמסכם אותה. האם כל מה שנאמר בטקסט המסכם נתמך בכתבה? ענו במילה אחת: כן או לא.\n\nכתבה:\n{article}\n\nטקסט מסכם:\n{summary}"
NO_ARTICLE = "(אין כתבה)"
class LLMVerifier(torch.nn.Module):
    def __init__(self, base, adapter=None, lora=False, maxlen=6144, dev="cuda", rank=16):
        super().__init__()
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.base, self.maxlen, self.dev = base, int(maxlen), dev
        self.tok = AutoTokenizer.from_pretrained(base)
        self.lm = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.bfloat16 if dev == "cuda" else torch.float32).to(dev)
        self.peft = bool(adapter or lora)
        if adapter:
            from peft import PeftModel
            self.lm = PeftModel.from_pretrained(self.lm, adapter, is_trainable=lora)
        elif lora:
            from peft import LoraConfig, get_peft_model
            self.lm = get_peft_model(self.lm, LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.05, task_type="CAUSAL_LM",
                                                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
        self.yes = self.tok("כן", add_special_tokens=False).input_ids[0]; self.no = self.tok("לא", add_special_tokens=False).input_ids[0]
        assert self.yes != self.no, "the two answers start with the same token"
        core = self.lm.get_base_model() if self.peft else self.lm
        self.decoder = getattr(core, core.base_model_prefix); self.head = core.get_output_embeddings()
    def enc(self, article, summary):
        article = str(article).strip() or NO_ARTICLE
        ids = self.tok(article, add_special_tokens=False).input_ids
        if len(ids) > self.maxlen: article = self.tok.decode(ids[:self.maxlen])
        msg = [{"role": "user", "content": PROMPT.format(article=article, summary=str(summary))}]
        try: text = self.tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError: text = self.tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
        e = self.tok(text, return_tensors="pt", add_special_tokens=False)
        return {"input_ids": e["input_ids"].to(self.dev), "attention_mask": e["attention_mask"].to(self.dev)}
    def forward(self, input_ids, attention_mask=None):
        h = self.decoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, -1]      # the vocabulary is projected for the last position only
        lg = self.head(h)
        return types.SimpleNamespace(logits=torch.stack([lg[:, self.no], lg[:, self.yes]], -1).float())
    def save_pretrained(self, path):
        os.makedirs(path, exist_ok=True)
        if self.peft: self.lm.save_pretrained(path)
        json.dump(dict(base=self.base, maxlen=self.maxlen, yes_id=self.yes, no_id=self.no, prompt=PROMPT, adapter=self.peft), open(os.path.join(path, "llm_verifier.json"), "w"), ensure_ascii=False, indent=1)
def write_zero_shot(out, base, maxlen):
    """A folder that names an untrained base model: all the evaluation needs to score it as a yes/no judge."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(base); y = tok("כן", add_special_tokens=False).input_ids[0]; n = tok("לא", add_special_tokens=False).input_ids[0]; assert y != n
    os.makedirs(out, exist_ok=True)
    json.dump(dict(base=base, maxlen=int(maxlen), yes_id=y, no_id=n, prompt=PROMPT, adapter=False), open(os.path.join(out, "llm_verifier.json"), "w"), ensure_ascii=False, indent=1)
    json.dump(dict(trained=False, base=base), open(os.path.join(out, "all_results.json"), "w"))
def load_for_training(init, dev, maxlen):
    """init = a base model name, or a folder written by save_pretrained (training continues from its adapters)."""
    meta = os.path.join(init, "llm_verifier.json")
    if os.path.exists(meta):
        m = json.load(open(meta)); model = LLMVerifier(m["base"], adapter=init if m.get("adapter") else None, lora=True, maxlen=maxlen, dev=dev)
    else: model = LLMVerifier(init, lora=True, maxlen=maxlen, dev=dev)
    if os.environ.get("LLM_GRAD_CKPT") == "1":      # server copy only (25 Dec): gradient checkpointing, same maths, less memory
        core = model.lm.get_base_model() if model.peft else model.lm; core.config.use_cache = False; core.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); core.enable_input_require_grads(); print("gradient checkpointing on", flush=True)
    return model.tok, model, model.enc
def load_scorer(path, dev, maxlen=None):
    """f(article, summary) -> P(faithful) for a folder written by save_pretrained."""
    m = json.load(open(os.path.join(path, "llm_verifier.json")))
    model = LLMVerifier(m["base"], adapter=path if m.get("adapter") else None, maxlen=maxlen or m["maxlen"], dev=dev).eval()
    assert (model.yes, model.no) == (m["yes_id"], m["no_id"]), "the answer tokens differ from those used in training"
    def f(article, summary):
        with torch.no_grad(): return float(torch.softmax(model(**model.enc(article, summary)).logits, -1)[0, 1])
    return f
if __name__ == "__main__":      # python llm_verifier.py zero-shot <out folder> <base model> <article token limit>
    import sys
    assert sys.argv[1] == "zero-shot"; write_zero_shot(sys.argv[2], sys.argv[3], sys.argv[4])
