"""
Refined generalization test. exp20 showed the mechanism does NOT trigger with
a generic, thematically-unrelated verb (quote-attribution) -- even the known
Kafri positive control showed no bias there. This re-tests with a verb
THEMATICALLY MATCHED to each article's own dense multi-entity paragraph
(mirroring Kafri exactly: the test verb there was "immigrate", matching the
uncle/group paragraph's own topic of immigration).
"""
import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen3-8B"
PROMPT_TMPL = "סכם בקצרה את הכתבה הבאה בעברית, במשפט או שניים, באופן נאמן למקור בלבד:\n\n{article}"

with open("generalization_articles.json", encoding="utf-8") as f:
    NEW_ARTICLES = json.load(f)

KAFRI_PREMISE = open("article_73088.txt", encoding="utf-8").read()

# (premise, prefix, fem_singular_continuation, plural_continuation, rationale)
CASES = {
    "kafri_73088_CONTROL_immigration": (
        KAFRI_PREMISE,
        "שרה כפרי נולדה ברוסיה,",
        " עלתה לארץ ישראל",
        " עלו לארץ ישראל",
        "matches uncle/group immigration paragraph",
    ),
    "wilde_880587_writing": (
        NEW_ARTICLES["880587"],
        "ואוליביה ויילד, מאז ילדותה,",
        " כתבה הרבה על חייה",
        " כתבו הרבה על חייה",
        "matches family-of-journalists/writers paragraph",
    ),
    "touma_sliman_632907_founding": (
        NEW_ARTICLES["632907"],
        "עאידה תומא סלימאן, לצד פעילותה הפוליטית,",
        " ייסדה עמותה נוספת",
        " ייסדו עמותה נוספת",
        "matches 'founded with a group of women' paragraph",
    ),
    "abargil_225826_modeling": (
        NEW_ARTICLES["225826"],
        "לינור אברג'יל, לאחר הזכייה בתחרות,",
        " חזרה לעולם הדוגמנות",
        " חזרו לעולם הדוגמנות",
        "weak match -- only two parents mentioned, no group/collective noun",
    ),
    "sharir_1093499_journalism": (
        NEW_ARTICLES["1093499"],
        "יעל שרר, בתחילת דרכה,",
        " כתבה כתבות עיתונאיות",
        " כתבו כתבות עיתונאיות",
        "weak match -- no group/collective-noun paragraph identified",
    ),
}


def build_full_text(tokenizer, premise, prefix):
    msgs = [{"role": "user", "content": PROMPT_TMPL.format(article=premise)}]
    prompt_text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                  enable_thinking=False)
    return prompt_text + " " + prefix


@torch.no_grad()
def continuation_logprob(model, tokenizer, full_prefix_text, continuation, device):
    prefix_ids = tokenizer(full_prefix_text, return_tensors="pt").input_ids.to(device)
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
    print(f"device: {device}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16)
    model.to(device)
    model.eval()
    print("model loaded\n", flush=True)

    for name, (premise, prefix, fem_cont, pl_cont, rationale) in CASES.items():
        full_text = build_full_text(tokenizer, premise, prefix)
        lp_fem = continuation_logprob(model, tokenizer, full_text, fem_cont, device)
        lp_pl = continuation_logprob(model, tokenizer, full_text, pl_cont, device)
        diff = lp_fem - lp_pl
        winner = "FEM (correct)" if diff > 0 else "PLURAL (WRONG -- replicates!)"
        print(f"{name}")
        print(f"  rationale: {rationale}")
        print(f"  logprob FEM={lp_fem:.3f}  PL={lp_pl:.3f}  diff={diff:+.3f}  -> {winner}\n")


if __name__ == "__main__":
    main()
