"""Pairwise-margin fine-tuning of the verifier (asked for by the reviews of 23 Dec).

Each step takes one training pair (article A, faithful summary S+, its copy S- with one to four injected errors) and adds
    cross-entropy on (A, S+) = faithful and (A, S-) = unfaithful
    margin loss   max(0, M - (z(A,S+) - z(A,S-))),  z = logit(faithful) - logit(unfaithful)
    cross-entropy on (A', S+) = unfaithful, A' = the article of another pair (forces use of the source)
    cross-entropy on one Natural row, and on one dense injected negative every fourth step (keeps the benchmark skills)
The margin is back-propagated through one summary at a time (the other side's z is taken without gradient), so the
memory need is that of one sequence.

    python pairwise_margin_run.py <out_dir> [n_pairs=600] [epochs=2] [lr=1e-5]
Environment: PW_INIT=<model dir> (default: the released verifier in ~/.cache/morphevalheb_models), PW_MARGIN (2.0),
             PW_GATE_STEP (200): at that step the training pairs must have improved, or the run stops.
Writes <out_dir>/log.jsonl (paired measure on training and held-out pairs), <out_dir>/model (last step) and
<out_dir>/model_best (best held-out paired AUC over one to four errors).
"""
import json, os, sys, time
import numpy as np, pandas as pd, torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
OUT = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 600; EPOCHS = int(sys.argv[3]) if len(sys.argv) > 3 else 2
LR = float(sys.argv[4]) if len(sys.argv) > 4 else 1e-5
M = float(os.environ.get("PW_MARGIN", 2.0)); GATE = int(os.environ.get("PW_GATE_STEP", 200)); ACC = 4
INIT = os.environ.get("PW_INIT", os.path.expanduser("~/.cache/morphevalheb_models/NLI-hebrew-binary-correctness-metric"))
HERE = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(HERE, "..", "..", "..", "thesisdatasets", "finetune_datasets", "6_verifier_retrain_balanced_errors")
os.makedirs(OUT, exist_ok=True); LOG = os.path.join(OUT, "log.jsonl")
dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
torch.manual_seed(42); rng = np.random.default_rng(42)
t = pd.read_csv(os.path.join(D, "train_B2.csv")); KS = ["k1", "k2", "k3", "k4"]
def take(d, n, seed):
    d = d[d.neg_type.isin(KS) & d.original_hypothesis.notna()]
    d = pd.concat([g.sample(min(len(g), n // 4), random_state=seed) for _, g in d.groupby("neg_type")]).sample(frac=1, random_state=seed)
    return [(r.premise, r.original_hypothesis, r.hypothesis, r.neg_type) for r in d.itertuples()]
train = take(t, N, 0)
nat = t[t.neg_type == "natural"].sample(frac=1, random_state=0)[["premise", "hypothesis", "label"]].values.tolist()
dense = t[t.neg_type == "dense"].sample(frac=1, random_state=0)[["premise", "hypothesis"]].values.tolist()
h = pd.read_csv(os.path.join(D, "eval_balanced_heldout.csv")); held = {k: take(h[h.neg_type == k], 160, 1)[:int(os.environ.get("PW_HELD", 40))] for k in KS}   # PW_HELD: held-out pairs per number of errors
print("train pairs", len(train), "held-out pairs", {k: len(v) for k, v in held.items()}, "device", dev, "init", os.path.basename(INIT), flush=True)
tok = AutoTokenizer.from_pretrained(INIT, trust_remote_code=True)
model = AutoModelForSequenceClassification.from_pretrained(INIT, trust_remote_code=True, torch_dtype=torch.float32).to(dev)
enc = lambda a, s: tok(str(a), str(s), return_tensors="pt", truncation="only_first", max_length=3072).to(dev)
z = lambda lg: lg[0, 1] - lg[0, 0]
ce = lambda lg, y: torch.nn.functional.cross_entropy(lg.float(), torch.tensor([y], device=dev))
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
total = EPOCHS * len(train) // ACC; warm = max(1, int(0.1 * total))
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (total - s) / max(1, total - warm)))
def paired(ps):
    model.eval(); po, pn = [], []
    with torch.no_grad():
        for a, o, c, _ in ps:
            po.append(float(torch.softmax(model(**enc(a, o)).logits.float(), -1)[0, 1])); pn.append(float(torch.softmax(model(**enc(a, c)).logits.float(), -1)[0, 1]))
            if dev == "mps": torch.mps.empty_cache()
    po, pn = np.array(po), np.array(pn)
    from scipy.stats import rankdata
    r = rankdata(np.r_[po, pn]); n = len(po)
    return dict(lower_005=round(float(np.mean(po - pn > 0.05)), 3), auc=round(float((r[:n].sum() - n * (n + 1) / 2) / (n * n)), 3), mean_orig=round(float(po.mean()), 3), mean_copy=round(float(pn.mean()), 3))
best = -1.0
def report(step, loss, full=True):
    global best
    r = dict(step=step, loss=loss, train=paired(train[:60]), minutes=round((time.time() - T0) / 60, 1))
    if full:
        r.update({"held_" + k: paired(v) for k, v in held.items()}); r["held_auc_mean"] = round(float(np.mean([r["held_" + k]["auc"] for k in KS])), 3)
        if step > 0 and r["held_auc_mean"] > best:
            best = r["held_auc_mean"]; model.save_pretrained(os.path.join(OUT, "model_best")); tok.save_pretrained(os.path.join(OUT, "model_best")); r["saved_best"] = True
    open(LOG, "a").write(json.dumps(r) + "\n"); print(json.dumps(r), flush=True); model.train(); return r
T0 = time.time(); start = report(0, None); step = 0; tot = []
def back(loss):
    (loss / ACC).backward(); tot.append(float(loss))
    if dev == "mps": torch.mps.empty_cache()
for ep in range(EPOCHS):
    for j in rng.permutation(len(train)):
        a, sp, sn, _ = train[j]; a2 = train[(j + 1 + int(rng.integers(len(train) - 1))) % len(train)][0]
        with torch.no_grad(): zn0 = float(z(model(**enc(a, sn)).logits.float()))
        lg = model(**enc(a, sp)).logits; zp = z(lg.float()); zp0 = float(zp)
        back(ce(lg, 1) + torch.relu(M - (zp - zn0)))
        lg = model(**enc(a, sn)).logits
        back(ce(lg, 0) + torch.relu(M - (zp0 - z(lg.float()))))
        if a2 != a: back(ce(model(**enc(a2, sp)).logits, 0))                      # the right summary under the wrong article
        p, hy, lab = nat[step % len(nat)]; back(ce(model(**enc(p, hy)).logits, int(lab == "entailment")))
        if step % 4 == 0: p, hy = dense[(step // 4) % len(dense)]; back(ce(model(**enc(p, hy)).logits, 0))
        step += 1
        if step % ACC == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); opt.zero_grad()
        if step == GATE:
            g = report(step, round(float(np.mean(tot)), 3), full=False); tot = []
            if g["train"]["auc"] < start["train"]["auc"] + 0.03 and g["train"]["lower_005"] < start["train"]["lower_005"] + 0.05:
                print("GATE FAILED: the training pairs did not improve; stopping.", flush=True); sys.exit(2)
            print("GATE PASSED", flush=True)
        elif step % 300 == 0 or step == EPOCHS * len(train):
            report(step, round(float(np.mean(tot)), 3)); tot = []
model.save_pretrained(os.path.join(OUT, "model")); tok.save_pretrained(os.path.join(OUT, "model")); print("done", flush=True)
