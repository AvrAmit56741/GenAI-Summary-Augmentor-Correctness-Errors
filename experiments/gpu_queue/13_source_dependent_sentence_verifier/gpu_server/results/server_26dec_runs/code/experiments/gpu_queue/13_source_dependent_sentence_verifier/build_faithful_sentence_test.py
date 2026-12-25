"""Sentences of faithful Hebrew reference summaries (the benchmark's Injected part), with their retrieved evidence.
Used to set a summary-level threshold at a fixed false-alarm rate for the sentence verifier (summary_level.py).
Articles that occur in the four-row training or validation items are left out."""
import os, sys, numpy as np, pandas as pd
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
sys.path.insert(0, ROOT + "/experiments/gpu_queue/common"); sys.path.insert(0, ROOT + "/paper/results/eval")
from sentences import scored_sentences
import run_eval as R
import importlib.util; spec = importlib.util.spec_from_file_location("b", os.path.join(os.path.dirname(os.path.abspath(__file__)), "build_evidence_rows.py")); b = importlib.util.module_from_spec(spec); spec.loader.exec_module(b)
d = R.load_bench(); d = d[(d.part == "MAFAT-Aug") & (d.y == 1) & d.method.isna()]
n = lambda x: " ".join(str(x).split())
P = pd.concat([pd.read_csv(ROOT + f"/thesisdatasets/finetune_datasets/9_sentence_pairs/{f}") for f in os.listdir(ROOT + "/thesisdatasets/finetune_datasets/9_sentence_pairs") if f.endswith(".csv")])
used = set(P.premise.map(n)) if "premise" in P else set(); real = set(pd.read_csv(ROOT + "/paper/results/eval/real_error_summaries.csv").premise.map(n))
keep = d[~d.premise.map(n).isin(used | real)]
rows = [dict(sid=int(r.uid), sentence=s, E=b.evidence(r.premise, s, b.K)) for r in keep.itertuples() for s in scored_sentences(r.hypothesis)]
pd.DataFrame(rows).to_csv("faithful_sent_test.csv", index=False)
print("faithful reference summaries", len(d), "| after removing articles of the sentence-pair data and of the real errors", len(keep), "| sentences", len(rows))
