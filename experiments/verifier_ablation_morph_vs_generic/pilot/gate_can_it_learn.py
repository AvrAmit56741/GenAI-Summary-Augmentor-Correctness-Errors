"""Gate test: can NeoDictaBERT learn to tell a summary from its one-error copy at all?

Run before any ablation arm. Trains on a few hundred PAIRS (original, one-error copy; same article) for several
epochs and after every epoch reports the paired measure, on the training pairs and on pairs from held-out articles:
    lower        share of pairs in which the copy gets a lower P(faithful) than its original
    lower>0.05   the same with a margin of 0.05
    auc          original vs. copy
A model that does not see the edit gives lower ~0.5, lower>0.05 = 0, auc = 0.5 (the failed runs of 23 Dec).

    python gate_can_it_learn.py <summary|claim> <out.jsonl> [n_train_pairs=240] [epochs=8] [lr=2e-5]
    summary: article + whole summary (the verifier's input)   claim: article + the one sentence that differs
Environment: GATE_MIX=1   training pairs in equal shares with one, two, three and many errors (from train_R2.csv);
                          the held-out pairs stay one-error pairs
             GATE_ACC=<n>   rows per optimizer update (default 4; the first run on 23 Dec used 16, which gave only
                          180 updates in 6 epochs, fewer than the failed long runs had, so it was restarted)
             GATE_SAVE=<dir>   save the trained model there
             GATE_INIT=<model dir>   start from that model (for example the released verifier), not the base encoder
"""
import json, os, re, sys, time
import numpy as np, pandas as pd, torch
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer
MODE, OUT = sys.argv[1], sys.argv[2]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 240; EPOCHS = int(sys.argv[4]) if len(sys.argv) > 4 else 8; LR = float(sys.argv[5]) if len(sys.argv) > 5 else 2e-5
HERE = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(HERE, "..", "..", "..", "thesisdatasets", "finetune_datasets")
dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
torch.manual_seed(42); rng = np.random.default_rng(42)
sents = lambda t: [s for s in re.split(r"(?<=[.!?])\s+|\n+", str(t)) if s.strip()]
MIX = os.environ.get("GATE_MIX") == "1"
def pairs(csv, n, seed, kinds=("single",)):
    d = pd.read_csv(csv)
    ref = d[(d.neg_type == "faithful") & d.method.isna()].drop_duplicates("doc_id").set_index("doc_id").hypothesis   # dense rows: original = the reference
    d.loc[d.neg_type == "dense", "original_hypothesis"] = d.doc_id[d.neg_type == "dense"].map(ref)
    d = d[d.neg_type.isin(kinds) & d.original_hypothesis.notna()]
    d = pd.concat([g.sample(min(len(g), n // len(kinds)), random_state=seed) for _, g in d.groupby("neg_type")]).sample(frac=1, random_state=seed) if len(kinds) > 1 else d.sample(frac=1, random_state=seed); out = []
    for r in d.itertuples():
        if MODE == "claim":
            a, b = sents(r.original_hypothesis), sents(r.hypothesis)
            diff = [(x, y) for x, y in zip(a, b) if x != y]
            if len(a) != len(b) or len(diff) != 1: continue
            out.append((r.premise, diff[0][0], diff[0][1], r.error_types))
        else:
            out.append((r.premise, r.original_hypothesis, r.hypothesis, r.error_types))
        if len(out) == n: break
    return out
train = pairs(os.path.join(D, "4_verifier_retrain_sparse_errors", "train_R2.csv"), N, 0, ("single", "k2", "k3", "dense")) if MIX else pairs(os.path.join(D, "5_verifier_ablation_generalization", "train_A3_both.csv"), N, 0)
HELD = os.path.join(D, "4_verifier_retrain_sparse_errors", "eval_sparse_heldout.csv")
held = pairs(HELD, 120, 0)
held_more = {} if MODE == "claim" else {k: pairs(HELD, 80, 0, (k,)) for k in ("k2", "k3")}   # two and three errors, held-out articles
print(MODE, "train pairs", len(train), "held-out pairs", len(held), "device", dev, flush=True)
name = os.environ.get("GATE_INIT", "dicta-il/neodictabert")
print("mix" if MIX else "one-error pairs only", "| init", os.path.basename(name.rstrip("/")), flush=True)
tok = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
model = AutoModelForSequenceClassification.from_pretrained(name, config=AutoConfig.from_pretrained(name, num_labels=2, trust_remote_code=True), trust_remote_code=True).to(dev)
enc = lambda a, s: tok(str(a), str(s), return_tensors="pt", truncation="only_first", max_length=3072).to(dev)
rows = [(a, o, 1) for a, o, c, _ in train] + [(a, c, 0) for a, o, c, _ in train]
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01); ACC = int(os.environ.get("GATE_ACC", 4))   # rows per update
total = EPOCHS * int(np.ceil(len(rows) / ACC)); warm = max(1, int(0.1 * total))
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * max(0.0, (total - s) / max(1, total - warm)) if s >= warm else (s + 1) / warm)
def paired(ps):
    model.eval(); po, pn = [], []
    with torch.no_grad():
        for a, o, c, _ in ps:
            po.append(float(torch.softmax(model(**enc(a, o)).logits.float(), -1)[0, 1])); pn.append(float(torch.softmax(model(**enc(a, c)).logits.float(), -1)[0, 1]))
            if dev == "mps": torch.mps.empty_cache()
    po, pn = np.array(po), np.array(pn)
    from scipy.stats import rankdata
    r = rankdata(np.r_[po, pn]); n = len(po)
    return dict(lower=float(np.mean(pn < po)), lower_005=float(np.mean(po - pn > 0.05)), auc=float((r[:n].sum() - n * (n + 1) / 2) / (n * n)), mean_orig=float(po.mean()), mean_copy=float(pn.mean()))
def report(ep, loss):
    r = dict(acc=ACC, updates=total, **{"held_" + k: paired(v) for k, v in held_more.items()}, mode=MODE, mix=MIX, init=os.path.basename(name.rstrip("/")), epoch=ep, loss=loss, train=paired(train[:100]), held=paired(held), minutes=round((time.time() - T0) / 60, 1))
    open(OUT, "a").write(json.dumps(r) + "\n"); print(json.dumps(r), flush=True)
T0 = time.time(); report(0, None)
for ep in range(1, EPOCHS + 1):
    model.train(); order = rng.permutation(len(rows)); tot = 0.0
    for i, j in enumerate(order):
        a, s, y = rows[j]
        loss = model(**enc(a, s), labels=torch.tensor([y], device=dev)).loss; (loss / ACC).backward(); tot += float(loss)
        if (i + 1) % ACC == 0 or i + 1 == len(order):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); opt.zero_grad()
        if dev == "mps": torch.mps.empty_cache()
    report(ep, tot / len(rows))
if os.environ.get("GATE_SAVE"):          # keep the trained model for the side-effect checks
    model.save_pretrained(os.environ["GATE_SAVE"]); tok.save_pretrained(os.environ["GATE_SAVE"])
