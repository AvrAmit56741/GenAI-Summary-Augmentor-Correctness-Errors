"""Strict check of subset 1: does each recorded error really fit the definition of its declared family?
Grade A = a real factual error whose mechanism is the family's definition; B = a real factual error, another mechanism;
C = weak: not clearly a factual error, or the quoted source does not contradict the summary text.
An LLM (GPT-5.4-mini) grades from the quoted source text, the quoted summary text and the family definition. Provisional: humans decide.
    python strict_family_check.py   -> strict_grades.jsonl (finding_id, grade, alt_family); resumable; needs OPENROUTER_API_KEY"""
import json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import pandas as pd, requests
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "../../../.."))
sys.path.insert(0, os.path.join(ROOT, "paper/results/eval"))
import exp_family_gap as g
OUT = os.path.join(HERE, "strict_grades.jsonl")
SYSTEM = ("You audit one recorded factual error from a Hebrew summary. You get the family it was assigned to, with the family's "
          "definition, the text quoted from the source article and the text quoted from the summary.\n"
          "Grade A: the summary text states something the source text contradicts or does not support, AND what changed in the words is "
          "exactly the mechanism of the family's definition.\n"
          "Grade B: it is a real factual error, but the mechanism is a different one (name the better family, or 'other').\n"
          "Grade C: weak. It is not clearly a factual error (a rewording, a style or grammar slip that keeps the fact, a typo), or the quoted "
          "source text does not show that the summary text is wrong.\n"
          "Be strict: when in doubt between A and B choose B; between B and C choose C.\n"
          "Answer with JSON only: {\"grade\": \"A|B|C\", \"alt_family\": \"<family name, other, or empty>\"}.\n\nFamilies:\n"
          + "\n".join(f"- {k}: {v}" for k, v in g.FAMILIES.items()))
S = pd.read_csv(os.path.join(HERE, "subsets.csv")); S = S[S.subset1_candidate].set_index("finding_id")
done = {json.loads(l)["finding_id"] for l in open(OUT)} if os.path.exists(OUT) else set()
F = [f for f in json.load(open(os.path.join(ROOT, "paper/results/eval/all_models_all_findings_master.json")))["findings"] if f["finding_id"] in S.index and f["finding_id"] not in done]
key = g.fs.get_key()
def one(f):
    fam = S.family_llm[f["finding_id"]]
    msg = (f"Assigned family: {fam}: {g.FAMILIES[fam]}\n\nRecorded error name:\n{str(f['error_type'])[:400]}\n\n"
           f"Text quoted from the source article:\n{str(f['source_claim'])[:1500]}\n\nText quoted from the summary:\n{str(f['false_claim'])[:1500]}")
    for a in range(4):
        try:
            r = requests.post("https://openrouter.ai/api/v1/chat/completions", headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                              json={"model": g.MODEL, "temperature": 0, "max_tokens": 60, "reasoning": {"enabled": False},
                                    "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": msg}]}, timeout=120)
            r.raise_for_status(); t = r.json()["choices"][0]["message"]["content"] or ""
            d = json.loads(t[t.find("{"):t.rfind("}") + 1])
            if d.get("grade") in ("A", "B", "C"): return {"finding_id": f["finding_id"], "grade": d["grade"], "alt_family": d.get("alt_family", "")}
        except Exception as e: time.sleep(2 ** a)
    return None
with ThreadPoolExecutor(6) as ex:
    for o in ex.map(one, F):
        if o: open(OUT, "a").write(json.dumps(o, ensure_ascii=False) + "\n")
print("graded now", len(F), "| file has", sum(1 for _ in open(OUT)))
