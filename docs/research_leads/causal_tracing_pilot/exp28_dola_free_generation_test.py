"""
Follow-up to exp27: exp27 showed DoLa's core contrastive mechanism (APC
disabled) flips the forced two-candidate comparison from wrong to correct
in BOTH cases -- but that is a scoring test on a pre-fixed continuation,
not a real repair. This runs the actual thing that matters: free greedy
generation of the whole summary, with vs without DoLa switched on via
transformers' native `dola_layers` generate() kwarg (real paper
implementation, including its own APC -- not our from-scratch version in
exp27), on the real source premise for each case. Does turning DoLa on
change what the model actually writes, for better or worse, on the
specific sentence that contained the original error?
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROMPT_TMPL = "סכם בקצרה את הכתבה הבאה בעברית, במשפט או שניים, באופן נאמן למקור בלבד:\n\n{article}"

CASE1_SENTENCES = [
    "הפעלת מדיה אינה נתמכת במכשיר זה.",
    "רוני אוסאליבן, אלוף חמש פעמים, נראה בצרות קשות במצב של 12-9, אך הצליח להשיג רצפים של 124, 88 ו-63 כדי להשוות.",
    "בארי הוקינס, המדורג 11 בעולם, פספס את ההזדמנות הראשונה שלו במערכה המכרעת.",
    "אך לאחר שאוסאליבן נכנס לכדור בטעות, הוקינס השלים את הניצחון וישחק מול מרקו פו ברבע הגמר.",
    "הפעלת מדיה אינה נתמכת במכשיר זה.",
    "עד למערכה המכרעת הזו בקרוסיבל, הוקינס, שנכנס למפגש האחרון כשהוא מוביל 9-7, לא ניצח את אוסאליבן ב-10 משחקים במשך 14 שנים.",
    "הניצחון היחיד שלו היה במפגש הראשון שלהם ב-2002.",
]
CASE2_PREMISE = open(
    "/Users/amit.avraham/PycharmProjects/GenAI-Summary-Augmentor-Correctness-Errors/"
    "docs/research_leads/causal_tracing_pilot/article_73088.txt",
    encoding="utf-8",
).read()

CASES = {
    "case1_negation_DictaLM-3.0-1.7B": dict(
        model_id="dicta-il/DictaLM-3.0-1.7B-Instruct",
        dtype=torch.float32,
        premise=" ".join(CASE1_SENTENCES),
        add_gen_prompt=True,
        enable_thinking=None,
        watch_for=["לא ניצח", "שלא ניצח"],       # correct (negation present)
        watch_against=["שניצח", " ניצח את אוסאליבן"],  # the error (negation dropped)
    ),
    "case2_agreement_Qwen3-8B": dict(
        model_id="Qwen/Qwen3-8B",
        dtype=torch.bfloat16,
        premise=CASE2_PREMISE,
        add_gen_prompt=True,
        enable_thinking=False,
        watch_for=["עלתה"],     # correct, feminine singular
        watch_against=["עלו"],  # the error, plural
    ),
}


def build_prompt(tokenizer, premise, add_gen_prompt, enable_thinking):
    msgs = [{"role": "user", "content": PROMPT_TMPL.format(article=premise)}]
    kwargs = {}
    if enable_thinking is not None:
        kwargs["enable_thinking"] = enable_thinking
    return tokenizer.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=add_gen_prompt, **kwargs
    )


@torch.no_grad()
def generate(model, tokenizer, prompt_text, device, dola_layers=None):
    inputs = tokenizer(prompt_text, return_tensors="pt").to(device)
    gen_kwargs = dict(
        max_new_tokens=120,
        do_sample=False,
        num_beams=1,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
    )
    if dola_layers is not None:
        gen_kwargs["dola_layers"] = dola_layers
        gen_kwargs["repetition_penalty"] = 1.2  # HF's own recommended pairing for DoLa
    out = model.generate(**inputs, **gen_kwargs)
    new_tokens = out[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"device: {device}\n", flush=True)

    for case_name, spec in CASES.items():
        print(f"{'='*78}\n{case_name}\n{'='*78}", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(spec["model_id"])
        model = AutoModelForCausalLM.from_pretrained(spec["model_id"], dtype=spec["dtype"])
        model.to(device)
        model.eval()
        print("model loaded", flush=True)

        prompt_text = build_prompt(tokenizer, spec["premise"], spec["add_gen_prompt"], spec["enable_thinking"])

        for dola_setting in (None, "low", "high"):
            label = "PLAIN (no DoLa)" if dola_setting is None else f"DoLa (dola_layers='{dola_setting}')"
            try:
                text = generate(model, tokenizer, prompt_text, device, dola_layers=dola_setting)
            except Exception as e:
                print(f"\n{label}: FAILED -- {e}")
                continue
            has_correct = any(w in text for w in spec["watch_for"])
            has_error = any(w in text for w in spec["watch_against"])
            print(f"\n{label}:")
            print(f"  output: {text!r}")
            print(f"  contains correct form {spec['watch_for']}: {has_correct}")
            print(f"  contains error form {spec['watch_against']}: {has_error}")

        del model
        import gc
        gc.collect()
        if device == "mps":
            torch.mps.empty_cache()
        print()


if __name__ == "__main__":
    main()
