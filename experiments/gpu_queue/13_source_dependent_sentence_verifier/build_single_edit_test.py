"""One-wrong-word test for the sentence verifier: the 203 single edits of the paper's table "Which single edits are caught?".
Each row is a faithful sentence of a reference summary and its copy with one typed word changed, each with its own retrieved evidence.
Articles that occur in the sentence-pair training data or in the real errors are left out."""
import os, sys, json, pandas as pd
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")); EV = ROOT + "/paper/results/eval/"
sys.path.insert(0, ROOT + "/experiments/gpu_queue/common"); sys.path.insert(0, EV)
import run_eval as R
import importlib.util; spec = importlib.util.spec_from_file_location("b", os.path.join(os.path.dirname(os.path.abspath(__file__)), "build_evidence_rows.py")); b = importlib.util.module_from_spec(spec); spec.loader.exec_module(b)
u = pd.read_csv(EV + "single_edit_summary.csv"); p = pd.DataFrame([json.loads(x) for x in open(EV + "cache/patching.jsonl")]).drop_duplicates("unit_id").set_index("unit_id")
w = pd.read_csv(EV + "layers_words_sample.csv").drop_duplicates("unit_id").set_index("unit_id")
g = R.load_bench(); g = g[(g.part == "MAFAT-Aug") & (g.y == 1)].drop_duplicates("doc_id").set_index("doc_id")
n = lambda x: " ".join(str(x).split()); D = ROOT + "/thesisdatasets/finetune_datasets/9_sentence_pairs/"
used = set().union(*[set(pd.read_csv(D + f).premise.map(n)) for f in os.listdir(D) if f.endswith(".csv")]) | set(pd.read_csv(EV + "real_error_summaries.csv").premise.map(n))
rows = []
for x in u.itertuples():
    art = g.premise[w.doc_id[x.unit_id]]; sp, sm = w.gold_sent[x.unit_id], p.minimal_sent[x.unit_id]
    if n(art) in used or sp == sm: continue
    rows.append(dict(unit_id=x.unit_id, kind=x.kind, s_plus=sp, s_minus=sm, E=b.evidence(art, sp, b.K), E_minus=b.evidence(art, sm, b.K)))
d = pd.DataFrame(rows); d.to_csv("single_edit_test.csv", index=False)
print("single edits", len(u), "| kept", len(d), "| by kind", d.kind.value_counts().to_dict())
