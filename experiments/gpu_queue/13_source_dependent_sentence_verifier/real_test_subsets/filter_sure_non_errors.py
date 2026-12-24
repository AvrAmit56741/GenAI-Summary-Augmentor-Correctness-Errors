"""Removal-only filter over the 525 recorded errors: take out what is surely not a testable factual error, keep every doubtful case.

Layer 1, fixed rules:   not_located   the erroneous sentence was not found in a stored summary (cannot be scored)
                        copied        the quoted erroneous text, or the located sentence, appears word for word in the article
                        foreign       the quoted erroneous text contains Arabic, CJK or Cyrillic characters (garbled output)
Layer 2, LLM veto:      three judges (GPT-5.4-mini, Claude Haiku 4.5, Gemini 4 Hydrogen) read the three retrieved article sentences and the
                        located summary sentence; the error is removed only if ALL THREE answer "no factual error". A failed call counts as
                        "not no". On 90 sentences with known answers (judge_test_known_answers.py) this rule removed 16, 15 of them truly
                        error-free, and lost 1 of 45 real errors.
Errors whose sentence the new sentence verifier flags (flag_new) are kept without asking the judges (the user's decision, 24 Dec).
This makes the kept set favour the metric: its hits are never removed while its misses can be. A detection rate on the kept set is
therefore an upper bound until the judges are also run on the flagged errors (JUDGE_FLAGGED=1).
The filter never decides that an error is in scope or which family it has; that stays with the annotators.
    python filter_sure_non_errors.py   -> judge_votes.jsonl (resumable), filtered.csv; needs OPENROUTER_API_KEY and the git-ignored
                                          paper/results/eval/real_error_summaries.csv; REAL_SENT_TEST = csv of build_real_sentence_test.py"""
import json, os, re, sys, time
from concurrent.futures import ThreadPoolExecutor
import pandas as pd, requests
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "../../../.."))
EV = os.path.join(ROOT, "paper/results/eval"); sys.path.insert(0, EV)
import exp_family_gap as g
norm = lambda s: re.sub(r"\s+", " ", re.sub(r"[*_#`\"״]", "", str(s))).strip()
VOTES = os.path.join(HERE, "judge_votes.jsonl")
JUDGES = ["openai/gpt-5.4-mini", "anthropic/claude-haiku-4.5", "google/gemini-4-hydrogen"]
SYSTEM = ("You check one sentence of a Hebrew summary against a passage from the Hebrew source article.\n"
 "1. real_error: \"yes\" if the sentence states something the passage contradicts or does not support; \"no\" if every detail is supported; \"unclear\" if the passage is not enough to decide.\n"
 "2. family: if real_error is yes, the one family that names the MECHANISM of the error (what changed in the words); otherwise \"none\".\n"
 "Answer with JSON only: {\"real_error\": \"yes|no|unclear\", \"family\": \"<family name|other|none>\"}.\n\nFamilies:\n" + "\n".join(f"- {k}: {v}" for k, v in g.FAMILIES.items()))

S = pd.read_csv(os.path.join(HERE, "subsets.csv"))
F = pd.DataFrame(json.load(open(os.path.join(EV, "all_models_all_findings_master.json")))["findings"]).set_index("finding_id")
real = pd.read_csv(os.path.join(EV, "real_error_summaries.csv"))
T = pd.read_csv(os.environ.get("REAL_SENT_TEST", "real_sent_test.csv")); T = T[T.y == 1].drop_duplicates("finding_id").set_index("finding_id")
S["sentence"] = S.finding_id.map(T.sentence); S["passage"] = S.finding_id.map(T.E)
def rule(r):
    if not r.located: return "not_located"
    art = norm(real.premise.iloc[int(r.summary_row)]); fc = norm(F.false_claim[r.finding_id])
    if (len(fc) >= 12 and fc in art) or norm(r.sentence) in art: return "copied"
    if re.search(r"[\u0600-\u06FF\u0400-\u04FF\u3040-\u30FF\u4E00-\u9FFF\uAC00-\uD7AF]", fc): return "foreign"
    return ""
S["rule"] = [rule(r) for r in S.itertuples()]
SKIP = os.environ.get("JUDGE_FLAGGED", "0") != "1"
S["kept_unjudged_metric_flag"] = (S.rule == "") & S.flag_new.fillna(False).astype(bool) & SKIP
todo_items = S[(S.rule == "") & ~S.kept_unjudged_metric_flag]
done = {(json.loads(l)["finding_id"], json.loads(l)["model"]) for l in open(VOTES)} if os.path.exists(VOTES) else set()
key = g.fs.get_key()
def one(a):
    m, r = a
    for t in range(5):
        try:
            x = requests.post("https://openrouter.ai/api/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, timeout=180,
                json={"model": m, "temperature": 0, "max_tokens": 2500, "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": f"Passage:\n{r.passage}\n\nSentence:\n{r.sentence}"}]})
            x.raise_for_status(); j = x.json(); c = j["choices"][0]["message"]["content"] or ""; o = json.loads(c[c.find("{"):c.rfind("}") + 1])
            return dict(finding_id=int(r.finding_id), model=m, real_error=str(o.get("real_error", "")), family=str(o.get("family", "")), cost=j.get("usage", {}).get("cost", 0))
        except Exception: time.sleep(2 ** t)
    return None
jobs = [(m, r) for m in JUDGES for r in todo_items.itertuples() if (int(r.finding_id), m) not in done]
with ThreadPoolExecutor(8) as ex:
    for o in ex.map(one, jobs):
        if o: open(VOTES, "a").write(json.dumps(o, ensure_ascii=False) + "\n")
V = pd.read_json(VOTES, lines=True).drop_duplicates(["finding_id", "model"])
P = V.pivot(index="finding_id", columns="model", values="real_error").reindex(columns=JUDGES)
S["n_judges_no"] = S.finding_id.map((P == "no").sum(axis=1)).fillna(0).astype(int); S["n_judges_yes"] = S.finding_id.map((P == "yes").sum(axis=1)).fillna(0).astype(int)
S["n_judges_answered"] = S.finding_id.map(P.notna().sum(axis=1)).fillna(0).astype(int)
S["removed"] = S.rule.where(S.rule != "", ((S.n_judges_no == 3) & ~S.kept_unjudged_metric_flag).map({True: "all_three_judges_no_error", False: ""}))
S["keep_for_annotation"] = S.removed == ""
S.drop(columns=["sentence", "passage"]).to_csv(os.path.join(HERE, "filtered.csv"), index=False)
print("recorded errors", len(S)); print(S.removed.replace("", "KEPT").value_counts().to_string())
k = S[S.keep_for_annotation]; print("kept by group", k.group.value_counts().to_dict(), "| models", k.model.nunique(), "| kept without judging (metric flags them):", int(S.kept_unjudged_metric_flag.sum()),
      "| judged:", len(todo_items), "| all three judges answered:", int((S.loc[todo_items.index].n_judges_answered == 3).sum()))
print("kept, by number of judges saying 'yes, an error':", k.n_judges_yes.value_counts().sort_index().to_dict()); print("cost $", round(V.cost.sum(), 2))
for name, x in [("KEPT", k), ("removed by the three judges", S[S.removed == "all_three_judges_no_error"])]:
    print(f"{name}: n={len(x)} | new metric flags {100 * x.flag_new.mean():.0f}% | old verifier on the sentence {100 * x.flag_released_sentence.mean():.0f}%")
