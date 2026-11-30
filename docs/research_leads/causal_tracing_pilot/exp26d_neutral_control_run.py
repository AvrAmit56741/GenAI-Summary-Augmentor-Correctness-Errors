"""
Neutral control: forced re-tokenization of a noun with NO gender stakes
(טלפון, telephone). If forcing an unusual-but-valid split generically wrecks
the model regardless of content, a neutral continuation's logprob should
also collapse. If it stays roughly stable, the earlier effects in exp25 are
specific to the morphological decision, not a generic disruption artifact.
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen3-8B"
NATURAL_IDS = [126347, 126071]          # טל/פון
FORCED_IDS = [123800, 49291, 123793, 123831]  # ט/ל/פ/ון

PREFIX_HEAD = "אתמול קניתי "
CONT = " חדש והוא עובד מצוין"


@torch.no_grad()
def continuation_logprob(model, tokenizer, prefix_ids_tensor, continuation, device):
    cont_ids = tokenizer(continuation, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
    full_ids = torch.cat([prefix_ids_tensor, cont_ids], dim=1)
    out = model(full_ids)
    logprobs = torch.log_softmax(out.logits[0].float(), dim=-1)
    start = prefix_ids_tensor.shape[1]
    total = 0.0
    for i in range(cont_ids.shape[1]):
        tok_id = cont_ids[0, i].item()
        total += logprobs[start - 1 + i, tok_id].item()
    return total


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16)
    model.to(device)
    model.eval()
    print("model loaded\n", flush=True)

    head_ids = tokenizer.encode(PREFIX_HEAD, add_special_tokens=False)
    for cond_name, subject_ids in [("natural", NATURAL_IDS), ("forced", FORCED_IDS)]:
        decoded = tokenizer.decode(subject_ids)
        prefix_tensor = torch.tensor([head_ids + subject_ids], device=device)
        lp = continuation_logprob(model, tokenizer, prefix_tensor, CONT, device)
        print(f"{cond_name:>8}  decoded_subject={decoded!r}  logprob(neutral continuation)={lp:.3f}")


if __name__ == "__main__":
    main()
