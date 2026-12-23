"""Diagnosis of the failed runs of 23 Dec: scores A2 and A1 on pairs from their own training file (original summary and
its one-error copy), on Natural training rows, and the released verifier on the held-out file.
    python diagnose_failed_runs.py <out.jsonl>   (run from the repo root)
"""
import json, os, sys, numpy as np, pandas as pd, torch
sys.path.insert(0, 'paper/results/eval'); import run_eval as R
from transformers import AutoModelForSequenceClassification, AutoTokenizer
D='thesisdatasets/finetune_datasets/'; O='experiments/verifier_ablation_morph_vs_generic/finetune/outputs/'
out=open(sys.argv[1],'a')
def load(path):
    if path=='released': return R.load_cls("NLI-hebrew-binary-correctness-metric")
    tok=AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    return tok, AutoModelForSequenceClassification.from_pretrained(path, trust_remote_code=True, torch_dtype=torch.float32).to(R.device()).eval()
def score(tok, model, a, s):
    enc=tok(str(a), str(s), return_tensors="pt", truncation="only_first", max_length=3072).to(R.device())
    with torch.no_grad(): return float(torch.softmax(model(**enc).logits.float(), -1)[0, 1])
for run, trainfile in (('A2','train_A2_morph.csv'),('A1','train_A1_generic.csv'),('released',None)):
    tok, model = load('released' if run=='released' else O+f'verifier_{run}_seed42')
    if trainfile:
        tr=pd.read_csv(D+'5_verifier_ablation_generalization/'+trainfile)
        neg=tr[tr.neg_type=='single'].sample(150, random_state=0)
        for r in neg.itertuples():
            out.write(json.dumps(dict(run=run,set='train_pair',fam=r.error_types,p_neg=score(tok,model,r.premise,r.hypothesis),p_orig=score(tok,model,r.premise,r.original_hypothesis)))+'\n'); out.flush()
        for kind,x in (('train_rewrite',tr[(tr.neg_type=='faithful')&tr.method.notna()].sample(80,random_state=0)),('train_nat_pos',tr[(tr.neg_type=='natural')&(tr.label=='entailment')].sample(100,random_state=0)),('train_nat_neg',tr[(tr.neg_type=='natural')&(tr.label!='entailment')].sample(100,random_state=0))):
            for r in x.itertuples(): out.write(json.dumps(dict(run=run,set=kind,p=score(tok,model,r.premise,r.hypothesis)))+'\n'); out.flush()
    else:
        ev=pd.read_csv(D+'4_verifier_retrain_sparse_errors/eval_sparse_heldout.csv')
        for i,r in enumerate(ev.itertuples()): out.write(json.dumps(dict(run=run,set='heldout',row=i,p=score(tok,model,r.premise,r.hypothesis)))+'\n'); out.flush()
    del model; torch.mps.empty_cache() if torch.backends.mps.is_available() else None
    print('done',run,flush=True)
