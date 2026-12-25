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
             PW_SEED (42); PW_PAIRWISE (1; 0 switches the margin term off); PW_TOKEN (0): weight of a token-level loss,
             in which a linear head on the encoder's last layer marks the summary tokens that differ from the faithful
             original (found by a diff of the two token sequences). The head is saved as token_head.pt and is not
             needed for scoring: the saved model is an ordinary sequence classifier.
             PW_BACKEND=llm trains a causal LLM with adapters instead of the encoder (gpu_queue/common/llm_verifier.py).
             PW_TRAIN_FILE, PW_SELECT_FILE, PW_EXTRA_PAIRS may hold single sentences in place of summaries (experiment 10).
Writes <out_dir>/log.jsonl (paired measure on training pairs and on selection pairs from validation_pairs.csv; the
keys are named held_k1..held_k4), <out_dir>/model (last step) and <out_dir>/model_best (best paired AUC on the
selection pairs, mean over one to four errors). eval_balanced_heldout.csv is not read by this script.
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
dev = os.environ.get("PW_DEVICE") or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
SEED = int(os.environ.get("PW_SEED", 42)); PAIRW = float(os.environ.get("PW_PAIRWISE", 1)); TOKW = float(os.environ.get("PW_TOKEN", 0))
torch.manual_seed(SEED); rng = np.random.default_rng(SEED)
t = pd.read_csv(os.path.join(D, "train_B2.csv")); KS = ["k1", "k2", "k3", "k4"]
def take(d, n, seed):
    d = d[d.neg_type.isin(KS) & d.original_hypothesis.notna()]
    d = pd.concat([g.sample(min(len(g), n // 4), random_state=seed) for _, g in d.groupby("neg_type")]).sample(frac=1, random_state=seed)
    return [(r.premise, r.original_hypothesis, r.hypothesis, r.neg_type) for r in d.itertuples()]
# PW_TRAIN_FILE: another file of dataset 6 to take the PAIRS from (train_A1_generic.csv, train_A2_morph.csv,
# train_A3_both.csv for the ablation). Natural, dense and faithful replay rows always come from train_B2.csv, so arms
# that differ in PW_TRAIN_FILE differ only in their pairs.
tp = pd.read_csv(os.path.join(D, os.environ["PW_TRAIN_FILE"])) if os.environ.get("PW_TRAIN_FILE") else t
train = take(tp, N, 0) if N > 0 else []
# PW_EXTRA_PAIRS = csv of further pairs (premise, hypothesis = erroneous, original_hypothesis = its correction, fold,
# clean_original). Rows of fold PW_FOLD are left out (they are the test fold); the others are added PW_EXTRA_REPEAT
# times. Where clean_original is False the corrected summary still has other recorded errors, so it gets the margin
# term only and no "faithful" label. Used by experiment 9 (real LLM errors with their corrections).
EXTRA = os.environ.get("PW_EXTRA_PAIRS"); FOLD = int(os.environ.get("PW_FOLD", -1)); REP = int(os.environ.get("PW_EXTRA_REPEAT", 1)); n_extra = 0
if EXTRA:
    x = pd.read_csv(EXTRA); test_articles = set(x[x.fold == FOLD].premise); x = x[x.fold != FOLD]
    extra = [(r.premise, r.original_hypothesis, r.hypothesis, "real" if r.clean_original else "real_partial") for r in x.itertuples()]
    assert extra and not ({a for a, *_ in extra} & test_articles), "a test-fold article is in the training pairs"
    assert not ({a for a, *_ in extra} & set(t.premise)), "an article of the extra pairs is in the injected training file"
    n_extra = len(extra); train = train + extra * REP
assert train, "no training pairs"
nat = t[t.neg_type == "natural"].sample(frac=1, random_state=0)[["premise", "hypothesis", "label"]].values.tolist()
dense = t[t.neg_type == "dense"].sample(frac=1, random_state=0)[["premise", "hypothesis"]].values.tolist()
# PW_FAITHFUL = n: every n-th step adds cross-entropy on one more faithful summary (label faithful), taken from the
# faithful rows that are not the original of a training pair: mostly paraphrases and back-translations. 0 = off.
# Reason: the pilot of 23 Dec flagged 6.1% of the benchmark's faithful summaries (released verifier: 0.5%).
DENSE_EVERY = int(os.environ.get("PW_DENSE_EVERY", 4))     # a dense negative every n-th step (2 for runs that start from the base encoder)
FAITH = int(os.environ.get("PW_FAITHFUL", 0)); _used = {(a, o) for a, o, _, _ in train}
faith = [r for r in t[t.neg_type == "faithful"].sample(frac=1, random_state=0)[["premise", "hypothesis"]].values.tolist() if (r[0], r[1]) not in _used]
assert set(t[t.neg_type == "faithful"].label) == {"entailment"} and (not FAITH or len(faith) >= 100), "too few faithful rows for PW_FAITHFUL"
# Pairs scored during training, also used to pick model_best: from validation_pairs.csv, whose articles are in no
# training file and not in eval_balanced_heldout.csv, so the held-out file stays untouched until the final evaluation.
# PW_HELD = pairs per number of errors (the file has 100). PW_SELECT_FILE overrides the file.
h = pd.read_csv(os.environ.get("PW_SELECT_FILE") or os.path.join(D, "validation_pairs.csv")); NH = int(os.environ.get("PW_HELD", 40))
held = {k: take(h[h.neg_type == k], 4 * NH, 1)[:NH] for k in KS}
# logged only, never used to choose a model: faithful rows and Natural rows of the selection file, to see a model that
# starts to reject faithful summaries or forgets Natural while it trains
_hf = h[h.neg_type == "faithful"].head(2 * NH)[["premise", "hypothesis"]].values.tolist(); _hn = h[h.neg_type == "natural"].head(2 * NH)[["premise", "hypothesis", "label"]].values.tolist()
def watch():
    with torch.no_grad():
        f = [float(torch.softmax(model(**enc(a, s)).logits.float(), -1)[0, 1]) for a, s in _hf]; n = [(float(torch.softmax(model(**enc(a, s)).logits.float(), -1)[0, 1]) >= 0.5) == (l == "entailment") for a, s, l in _hn]
    return dict(faithful_flagged=round(float(np.mean(np.array(f) < 0.5)), 3) if f else None, natural_accuracy=round(float(np.mean(n)), 3) if n else None)
assert not ({p for v in held.values() for p, *_ in v} & {p for p, *_ in train}), "a selection article is a training article"
assert set(t[t.neg_type == "dense"].label) == {"contradiction"} and set(t[t.neg_type.isin(KS)].label) == {"contradiction"}
print("train pairs", len(train), "selection pairs", {k: len(v) for k, v in held.items()}, "device", dev, "init", os.path.basename(INIT), "extra pairs", n_extra, "x", REP, "without fold", FOLD, "faithful replay every", FAITH, "steps from", len(faith), "rows", flush=True)
MAXLEN = int(os.environ.get("PW_MAXLEN", 3072))   # 3072 fits the Mac; use 4096 on the server (201 training pairs are longer than 3,072 tokens)
if os.environ.get("PW_BACKEND") == "llm":      # experiment 12: a causal LLM with low-rank adapters; PW_INIT = base model name, PW_MAXLEN = article tokens
    sys.path.insert(0, os.path.join(HERE, "..", "..", "gpu_queue", "common"))
    from llm_verifier import load_for_training
    assert not TOKW, "the token-level loss is for the encoder only"
    tok, model, enc = load_for_training(INIT, dev, MAXLEN)
else:
    tok = AutoTokenizer.from_pretrained(INIT, trust_remote_code=True)
    model = AutoModelForSequenceClassification.from_pretrained(INIT, trust_remote_code=True, torch_dtype=torch.float32).to(dev)
    enc = lambda a, s: tok(str(a), str(s), return_tensors="pt", truncation="only_first", max_length=MAXLEN).to(dev)
z = lambda lg: lg[0, 1] - lg[0, 0]
ce = lambda lg, y: torch.nn.functional.cross_entropy(lg.float(), torch.tensor([y], device=dev))
head = torch.nn.Linear(model.config.hidden_size, 2).to(dev) if TOKW else None; last = {}
if TOKW:      # the classifier calls its encoder's forward directly, so hooks do not fire: wrap the method instead
    _enc_forward = model.model.forward
    def _keep(*a, **k):
        o = _enc_forward(*a, **k); last["h"] = o.last_hidden_state; return o
    model.model.forward = _keep
def token_loss(e, s_orig):
    """Cross-entropy of the token head on the summary tokens of the last forward pass; label 1 = token not in the faithful original."""
    import difflib
    pos = [k for k, q in enumerate(e.sequence_ids(0)) if q == 1]
    if not pos: return 0.0
    ids = e["input_ids"][0, pos].tolist(); lab = [0] * len(ids)
    if s_orig is not None:
        ref = tok(str(s_orig), add_special_tokens=False)["input_ids"]
        for tag, _, _, j1, j2 in difflib.SequenceMatcher(None, ref, ids, autojunk=False).get_opcodes():
            if tag in ("replace", "insert"): lab[j1:j2] = [1] * (j2 - j1)
            elif tag == "delete" and ids: lab[min(j1, len(ids) - 1)] = 1          # a deletion marks the token after the gap
    lg = head(last["h"][0, pos].float())
    return TOKW * torch.nn.functional.cross_entropy(lg, torch.tensor(lab, device=dev), weight=torch.tensor([1.0, 5.0], device=dev))
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad] + (list(head.parameters()) if TOKW else []), lr=LR, weight_decay=0.01)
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
        r.update({"held_" + k: paired(v) for k, v in held.items()}); r.update(watch()); r["held_auc_mean"] = round(float(np.mean([r["held_" + k]["auc"] for k in KS])), 3)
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
        e = enc(a, sp); lg = model(**e).logits; zp = z(lg.float()); zp0 = float(zp)
        back((ce(lg, 1) if train[j][3] != "real_partial" else 0.0) + PAIRW * torch.relu(M - (zp - zn0)) + (token_loss(e, None) if TOKW else 0.0))
        e = enc(a, sn); lg = model(**e).logits
        back(ce(lg, 0) + PAIRW * torch.relu(M - (zp0 - z(lg.float()))) + (token_loss(e, sp) if TOKW else 0.0))
        if a2 != a: back(ce(model(**enc(a2, sp)).logits, 0))                      # the right summary under the wrong article
        p, hy, lab = nat[step % len(nat)]; back(ce(model(**enc(p, hy)).logits, int(lab == "entailment")))
        if step % DENSE_EVERY == 0: p, hy = dense[(step // DENSE_EVERY) % len(dense)]; back(ce(model(**enc(p, hy)).logits, 0))
        if FAITH and step % FAITH == 0: p, hy = faith[(step // FAITH) % len(faith)]; back(ce(model(**enc(p, hy)).logits, 1))
        step += 1
        if step % ACC == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); opt.zero_grad()
        if step == GATE:
            g = report(step, round(float(np.mean(tot)), 3), full=False); tot = []
            if g["train"]["auc"] < start["train"]["auc"] + 0.03 and g["train"]["lower_005"] < start["train"]["lower_005"] + 0.05:
                print("GATE FAILED: the training pairs did not improve; stopping.", flush=True); sys.exit(2)
            print("GATE PASSED", flush=True)
        elif step % int(os.environ.get("PW_EVAL_EVERY", 300)) == 0 or step == EPOCHS * len(train):
            report(step, round(float(np.mean(tot)), 3)); tot = []
model.save_pretrained(os.path.join(OUT, "model")); tok.save_pretrained(os.path.join(OUT, "model"))
if TOKW: torch.save(head.state_dict(), os.path.join(OUT, "token_head.pt"))
print("done", flush=True)
