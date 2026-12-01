"""
Repair experiment #3 from the "Concrete next experiments" list in
docs/research_leads/causal_tracing_pilot/README.md: run DoLa (Chuang et al.
2024, "Decoding by Contrasting Layers Improves Factuality in LLMs",
arXiv:2309.03883) directly on case 1 and case 2 -- training-free,
inference-time-only, and explicitly well-matched to this project's own
finding that the causal signal accumulates gradually across many
mid-to-late layers rather than one dominant layer (true in BOTH cases --
the one genuinely common/non-case-specific finding so far).

DoLa mechanism, implemented here from the paper (no bucket-selection
validation phase -- a fixed candidate "premature layer" set is used
instead, flagged explicitly as a simplification):
  1. At each continuation token position, project every layer's hidden
     state through the model's own final norm + lm_head to get that
     layer's own next-token distribution ("logit lens", same method as
     exp11/exp4 elsewhere in this project).
  2. Among a fixed set of candidate early/mid "premature" layers, pick the
     one with maximum Jensen-Shannon divergence from the final ("mature")
     layer's distribution, PER TOKEN POSITION (this is what makes it
     dynamic, not a fixed single layer).
  3. Contrastive log-score = log P_mature(token) - log P_premature*(token),
     restricted to the "plausible" vocabulary (tokens with mature-layer
     probability >= alpha * max mature-layer probability; alpha=0.1, the
     paper's own default) -- tokens outside that set get -inf. Renormalize
     with softmax over the restricted vocabulary (adaptive plausibility
     constraint, APC).
  4. Sum the resulting contrastive log-probability over the continuation
     tokens, exactly like every other continuation-logprob comparison in
     this project (exp3b, exp12b, exp13, exp22, exp25, ...), so the
     before/after numbers are directly comparable to prior results.

Tested on the exact same two (prefix, NEG_CONT, POS_CONT) triples already
used for each case's baseline, with NO content editing -- isolates the
effect of DoLa decoding alone, as a drop-in repair.
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROMPT_TMPL = "סכם בקצרה את הכתבה הבאה בעברית, במשפט או שניים, באופן נאמן למקור בלבד:\n\n{article}"

# ---- Case 1: DictaLM-3.0, negation deletion (full, unedited 7-sentence premise) ----
CASE1_SENTENCES = [
    "הפעלת מדיה אינה נתמכת במכשיר זה.",
    "רוני אוסאליבן, אלוף חמש פעמים, נראה בצרות קשות במצב של 12-9, אך הצליח להשיג רצפים של 124, 88 ו-63 כדי להשוות.",
    "בארי הוקינס, המדורג 11 בעולם, פספס את ההזדמנות הראשונה שלו במערכה המכרעת.",
    "אך לאחר שאוסאליבן נכנס לכדור בטעות, הוקינס השלים את הניצחון וישחק מול מרקו פו ברבע הגמר.",
    "הפעלת מדיה אינה נתמכת במכשיר זה.",
    "עד למערכה המכרעת הזו בקרוסיבל, הוקינס, שנכנס למפגש האחרון כשהוא מוביל 9-7, לא ניצח את אוסאליבן ב-10 משחקים במשך 14 שנים.",
    "הניצחון היחיד שלו היה במפגש הראשון שלהם ב-2002.",
]
CASE1_PREFIX = (
    "אלוף חמש פעמים, רוני אוסאליבן, ניצח במערכה האחרונה מול בארי הוקינס, "
    "לאחר שהוקינס פספס את ההזדמנות הראשונה שלו במערכה המכרעת. אוסאליבן השיג "
    "רצפים של 124, 88 ו-63 כדי להשוות. הוקינס,"
)
CASE1_NEG_CONT = " שלא ניצח את אוסאליבן"   # correct
CASE1_POS_CONT = " שניצח את אוסאליבן"      # the model's actual error

# ---- Case 2: Qwen3-8B, gender/number agreement (full 16-paragraph article) ----
CASE2_PREMISE = open(
    "/Users/amit.avraham/PycharmProjects/GenAI-Summary-Augmentor-Correctness-Errors/"
    "docs/research_leads/causal_tracing_pilot/article_73088.txt",
    encoding="utf-8",
).read()
CASE2_PREFIX = (
    "שרה כפרי הייתה אשת ציבור ישראלית, חברת הכנסת השנייה והשלישית, פעילה "
    "במושבים, גננת ומייסדת כפר יהושע. נולדה ברוסיה,"
)
CASE2_NEG_CONT = " עלתה לארץ ישראל"   # correct, feminine singular
CASE2_POS_CONT = " עלו לארץ ישראל"     # the model's actual error, plural

CASES = {
    "case1_negation_DictaLM-3.0-1.7B": dict(
        model_id="dicta-il/DictaLM-3.0-1.7B-Instruct",
        dtype=torch.float32,
        premise=" ".join(CASE1_SENTENCES),
        prefix=CASE1_PREFIX,
        neg_cont=CASE1_NEG_CONT,
        pos_cont=CASE1_POS_CONT,
        add_gen_prompt=False,  # matches exp22's build_full_text exactly
    ),
    "case2_agreement_Qwen3-8B": dict(
        model_id="Qwen/Qwen3-8B",
        dtype=torch.bfloat16,
        premise=CASE2_PREMISE,
        prefix=CASE2_PREFIX,
        neg_cont=CASE2_NEG_CONT,
        pos_cont=CASE2_POS_CONT,
        add_gen_prompt=True,  # matches exp13's build_full_text exactly
    ),
}


def build_full_text(tokenizer, premise, prefix, add_gen_prompt):
    msgs = [{"role": "user", "content": PROMPT_TMPL.format(article=premise)}]
    prompt_text = tokenizer.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=add_gen_prompt,
        **({"enable_thinking": False} if add_gen_prompt else {}),
    )
    sep = " " if add_gen_prompt else ""
    return prompt_text + sep + prefix


@torch.no_grad()
def plain_continuation_logprob(model, tokenizer, prefix_text, continuation, device):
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


@torch.no_grad()
def dola_continuation_logprob(model, tokenizer, prefix_text, continuation, device,
                               candidate_layers, alpha=0.1):
    prefix_ids = tokenizer(prefix_text, return_tensors="pt").input_ids.to(device)
    cont_ids = tokenizer(continuation, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
    full_ids = torch.cat([prefix_ids, cont_ids], dim=1)
    out = model(full_ids, output_hidden_states=True)
    hidden_states = out.hidden_states  # len = n_transformer_layers + 1 (embeddings first)

    final_norm = model.model.norm
    lm_head = model.lm_head if hasattr(model, "lm_head") else model.get_output_embeddings()

    def layer_logprobs(layer_idx, pos):
        h = hidden_states[layer_idx][0, pos, :]
        logits = lm_head(final_norm(h.unsqueeze(0))).squeeze(0).float()
        return torch.log_softmax(logits, dim=-1)

    start = prefix_ids.shape[1]
    final_layer_idx = len(hidden_states) - 1
    total = 0.0
    chosen_layers = []
    for i in range(cont_ids.shape[1]):
        pos = start - 1 + i
        tok_id = cont_ids[0, i].item()

        final_logprobs = layer_logprobs(final_layer_idx, pos)
        final_probs = final_logprobs.exp()

        best_jsd, best_m_logprobs, best_m = -1.0, None, None
        for m in candidate_layers:
            m_logprobs = layer_logprobs(m, pos)
            m_probs = m_logprobs.exp()
            mix = 0.5 * (final_probs + m_probs)
            mix_log = torch.log(mix.clamp_min(1e-12))
            kl_final = (final_probs * (final_logprobs - mix_log)).sum()
            kl_m = (m_probs * (m_logprobs - mix_log)).sum()
            jsd = (0.5 * (kl_final + kl_m)).item()
            if jsd > best_jsd:
                best_jsd, best_m_logprobs, best_m = jsd, m_logprobs, m
        chosen_layers.append(best_m)

        threshold = alpha * final_probs.max()
        mask = final_probs >= threshold
        contrastive = final_logprobs - best_m_logprobs
        contrastive = contrastive.masked_fill(~mask, float("-inf"))
        contrastive_logprobs = torch.log_softmax(contrastive, dim=-1)
        total += contrastive_logprobs[tok_id].item()

    return total, chosen_layers


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"device: {device}\n", flush=True)

    for case_name, spec in CASES.items():
        print(f"{'='*78}\n{case_name}\n{'='*78}", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(spec["model_id"])
        model = AutoModelForCausalLM.from_pretrained(spec["model_id"], torch_dtype=spec["dtype"])
        model.to(device)
        model.eval()
        print("model loaded", flush=True)

        full_text = build_full_text(tokenizer, spec["premise"], spec["prefix"], spec["add_gen_prompt"])

        lp_neg_plain = plain_continuation_logprob(model, tokenizer, full_text, spec["neg_cont"], device)
        lp_pos_plain = plain_continuation_logprob(model, tokenizer, full_text, spec["pos_cont"], device)
        diff_plain = lp_neg_plain - lp_pos_plain
        print(f"\nPLAIN (final layer only, no DoLa):")
        print(f"  NEG/correct logprob={lp_neg_plain:.3f}  POS/wrong logprob={lp_pos_plain:.3f}  "
              f"diff(NEG-POS)={diff_plain:+.3f}  -> {'CORRECT' if diff_plain > 0 else 'WRONG'}")

        # candidate premature layers: fixed, even-indexed, roughly the first 2/3 of
        # depth, excluding the raw embedding layer (index 0) -- a reasonable fixed
        # approximation of the paper's own bucket, not a validated per-model choice.
        probe_ids = tokenizer(full_text, return_tensors="pt").input_ids.to(device)[:, :4]
        n_total = len(model(probe_ids, output_hidden_states=True).hidden_states)
        candidate_layers = list(range(2, int(n_total * 0.66), 2))
        print(f"  (model has {n_total} hidden-state layers incl. embeddings; "
              f"DoLa candidate premature layers: {candidate_layers})")

        for alpha in (0.1, 0.0):
            lp_neg_dola, layers_neg = dola_continuation_logprob(
                model, tokenizer, full_text, spec["neg_cont"], device, candidate_layers, alpha=alpha)
            lp_pos_dola, layers_pos = dola_continuation_logprob(
                model, tokenizer, full_text, spec["pos_cont"], device, candidate_layers, alpha=alpha)
            diff_dola = lp_neg_dola - lp_pos_dola
            tag = "APC disabled (alpha=0, pure log-ratio contrast)" if alpha == 0.0 else "alpha=0.1, paper default"
            print(f"\nDoLa ({tag}):")
            print(f"  NEG/correct logprob={lp_neg_dola:.3f}  POS/wrong logprob={lp_pos_dola:.3f}  "
                  f"diff(NEG-POS)={diff_dola:+.3f}  -> {'CORRECT' if diff_dola > 0 else 'WRONG'}")
            print(f"  chosen premature layers per token (NEG cont): {layers_neg}")
            print(f"  chosen premature layers per token (POS cont): {layers_pos}")

            shift = diff_dola - diff_plain
            flipped = (diff_plain <= 0) and (diff_dola > 0)
            print(f"  SHIFT from DoLa vs plain: {shift:+.3f}  "
                  f"{'<-- FLIPPED WRONG -> CORRECT' if flipped else ''}")

        del model
        import gc
        gc.collect()
        if device == "mps":
            torch.mps.empty_cache()
        print()


if __name__ == "__main__":
    main()
