"""A larger real test at sentence level: in the 333 real erroneous summaries, sentences that a finding points to (erroneous)
against the other sentences of the same summaries (no finding recorded; presumed faithful, not verified)."""
import os
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
import sys, json, difflib, numpy as np, pandas as pd
sys.path.insert(0, ROOT + "/experiments/gpu_queue/common")
from sentences import scored_sentences
import importlib.util; spec = importlib.util.spec_from_file_location("b", os.path.join(os.path.dirname(os.path.abspath(__file__)), "build_evidence_rows.py")); b = importlib.util.module_from_spec(spec); spec.loader.exec_module(b)
EV = ROOT + "/paper/results/eval/"
real = pd.read_csv(EV + "real_error_summaries.csv"); real["doc_id"] = real.doc_id.astype(str)
F = pd.DataFrame(json.load(open(EV + "all_models_all_findings_master.json"))["findings"]); F["article_id"] = F.article_id.astype(str)
norm = lambda s: " ".join(str(s).replace('"', "").replace("״", "").split())
def sim(a, b_):
    a, b_ = norm(a), norm(b_)
    if a in b_ or b_ in a: return 1.0
    m = difflib.SequenceMatcher(None, a, b_, autojunk=False); return m.find_longest_match(0, len(a), 0, len(b_)).size / max(1, min(len(a), len(b_)))
rows = []; matched = 0
for si, r in enumerate(real.itertuples()):
    sents = scored_sentences(r.summary); f = F[F.article_id == r.doc_id]; lab = [None] * len(sents)
    for x in f.itertuples():
        if not isinstance(x.false_claim, str) or len(x.false_claim) < 8: continue
        sc = [sim(s, x.false_claim) for s in sents]; j = int(np.argmax(sc))
        if sc[j] >= 0.6: lab[j] = x.finding_id; matched += 1
    if not any(l is not None for l in lab): continue           # the findings of this article belong to another model's summary
    for s, l in zip(sents, lab): rows.append(dict(sid=si, doc_id=r.doc_id, group=r.group, sentence=s, finding_id=l, y=int(l is not None), E=b.evidence(r.premise, s, b.K)))
d = pd.DataFrame(rows); d.to_csv("real_sent_test.csv", index=False)
print("summaries with a located finding", d.sid.nunique(), "| sentences", len(d), "| erroneous", int(d.y.sum()), "| other", int((1 - d.y).sum()), "| findings located", matched, "| by group", d.groupby("group").y.agg(["size", "sum"]).to_dict())
