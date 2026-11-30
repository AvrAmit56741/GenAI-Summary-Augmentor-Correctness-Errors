"""
Direct causal test of the "feminine-singular-form-frequency" hypothesis:
does the model prefer the plural/masculine forms over the feminine singular
even with NO subject established anywhere in context (i.e. is the bias
baked into the token's own prior, independent of this specific sentence)?

We use a maximally neutral opener ("In 1920, ___ to Israel") that never
specifies who the subject is -- grammatically any of masc./fem./plural
could follow, so if the model still strongly prefers one form, that
preference must come from something other than context/subject-tracking.
We test this on BOTH models (DictaLM-3.0 and Qwen3-8B) and on a SECOND,
unrelated verb pair to check whether this is specific to "ala/alta/alu" or
a more general pattern.
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

NEUTRAL_CONTEXTS = {
    "aliyah_verb": {
        "prefix": "בשנת 1920,",
        "forms": {
            "masc_sg": " עלה לארץ ישראל",
            "fem_sg": " עלתה לארץ ישראל",
            "plural": " עלו לארץ ישראל",
        },
    },
    # second, unrelated verb pair to check generality: "came/arrived" (higher-frequency verb overall)
    "arrival_verb": {
        "prefix": "בשנת 1920,",
        "forms": {
            "masc_sg": " הגיע לישראל",
            "fem_sg": " הגיעה לישראל",
            "plural": " הגיעו לישראל",
        },
    },
}

MODELS = {
    "DictaLM-3.0-1.7B": ("dicta-il/DictaLM-3.0-1.7B-Instruct", torch.float32),
    "Qwen3-8B": ("Qwen/Qwen3-8B", torch.bfloat16),
}


@torch.no_grad()
def continuation_logprob(model, tokenizer, prefix_text, continuation, device):
    prefix_ids = tokenizer(prefix_text, return_tensors="pt").input_ids.to(device)
    cont_ids = tokenizer(continuation, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
    full_ids = torch.cat([prefix_ids, cont_ids], dim=1)
    out = model(full_ids)
    logprobs = torch.log_softmax(out.logits[0].float(), dim=-1)
    start = prefix_ids.shape[1]
    total = 0.0
    for i in range(cont_ids.shape[1]):
        tok_id = cont_ids[0, i].item()
        total += logprobs[start - 1 + i, tok_id].item()
    return total


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"device: {device}\n", flush=True)

    for model_name, (model_id, dtype) in MODELS.items():
        print(f"{'='*70}\nMODEL: {model_name}\n{'='*70}", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype)
        model.to(device)
        model.eval()

        for test_name, spec in NEUTRAL_CONTEXTS.items():
            print(f"\n--- {test_name} --- prefix: {spec['prefix']!r} (NO subject specified)")
            lps = {}
            for form_name, cont in spec["forms"].items():
                lp = continuation_logprob(model, tokenizer, spec["prefix"], cont, device)
                lps[form_name] = lp
                print(f"  {form_name:>8}: {cont!r:30}  logprob={lp:.3f}")
            ranked = sorted(lps.items(), key=lambda x: -x[1])
            print(f"  RANKING (best first): {[f'{n}({v:.2f})' for n, v in ranked]}")

        del model
        import gc
        gc.collect()
        if device == "mps":
            torch.mps.empty_cache()


if __name__ == "__main__":
    main()
