"""Evidence-focused verifier: train on 2x2 rows (evidence x sentence), log the real sentence pairs (never used for selection)."""
import os, sys, json, time, random, numpy as np, pandas as pd, torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
INIT = os.environ.get("INIT", os.path.expanduser("~/.cache/morphevalheb_models/NLI-hebrew-binary-correctness-metric"))
OUT = os.environ["OUT"]; LR = float(os.environ.get("LR", 1e-5)); STEPS = int(os.environ.get("STEPS", 6000)); EVERY = int(os.environ.get("EVERY", 500))
M = float(os.environ.get("MARGIN", 2.0)); SEED = int(os.environ.get("SEED", 42)); MAXLEN = 512; EVAL_ONLY = os.environ.get("EVAL_ONLY") == "1"
QUADS_ONLY = os.environ.get("QUADS_ONLY") == "1"; HOLD_FOLD = int(os.environ.get("HOLD_FOLD", -1)); REAL_REP = int(os.environ.get("REAL_REP", 0))
random.seed(SEED); torch.manual_seed(SEED); os.makedirs(OUT, exist_ok=True)
dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
BACKEND = os.environ.get("BACKEND", "encoder")
if BACKEND == "llm":
    from transformers import AutoModelForCausalLM
    from peft import LoraConfig, get_peft_model
    PROMPT = "לפניכם קטע מכתבה ואחריו משפט. האם כל פרט במשפט (שמות, מספרים, מי עשה מה, זמן, כיוון) נתמך בקטע? ענו במילה אחת: כן או לא.\n\nקטע:\n{e}\n\nמשפט:\n{s}"
    tok = AutoTokenizer.from_pretrained(INIT); lm = AutoModelForCausalLM.from_pretrained(INIT, torch_dtype=torch.bfloat16 if os.environ.get("DTYPE") == "bf16" else torch.float32).to(dev)
    model = lm if EVAL_ONLY else get_peft_model(lm, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], task_type="CAUSAL_LM"))
    if os.environ.get("DTYPE") == "bf16":
        for p_ in model.parameters():
            if p_.requires_grad: p_.data = p_.data.float()
    YES = tok("כן", add_special_tokens=False).input_ids[0]; NO = tok("לא", add_special_tokens=False).input_ids[0]; assert YES != NO
    def logits(E, S):
        out = []
        for e, s_ in zip(E, S):
            msg = [{"role": "user", "content": PROMPT.format(e=str(e)[:3000], s=str(s_))}]
            try: text = tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            except TypeError: text = tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
            ids = tok(text, return_tensors="pt", add_special_tokens=False).to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev == "cuda" and os.environ.get("DTYPE") == "bf16")): lg = model(**ids).logits[0, -1].float(); out.append(torch.stack([lg[NO], lg[YES]]))
        return torch.stack(out)
else:
    tok = AutoTokenizer.from_pretrained(INIT, trust_remote_code=True)
    model = AutoModelForSequenceClassification.from_pretrained(INIT, trust_remote_code=True, torch_dtype=torch.float32).to(dev)
    def logits(E, S):
        e = tok([str(x) for x in E], [str(x) for x in S], return_tensors="pt", truncation="only_first", max_length=MAXLEN, padding=True).to(dev)
        return model(**e).logits.float()
z = lambda lg: lg[:, 1] - lg[:, 0]
def score(E, S, bs=16):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(E), bs): out += torch.softmax(logits(E[i:i + bs], S[i:i + bs]), -1)[:, 1].tolist()
    model.train(); return np.array(out)
tr = pd.read_csv("evq_train.csv"); va = pd.read_csv("evq_validation.csv"); real = pd.read_csv("evq_real_pairs.csv")
vq = va[va.E_cf.notna()].head(200); vp = va[va.E_cf.isna()].head(200)
vqu = va[va.E_cf.notna()].drop_duplicates(["doc_id", "s_plus", "s_minus"])      # every distinct four-row validation item
REAL_SENT = int(os.environ.get("REAL_SENT", 0))
if REAL_SENT:
    rs = pd.read_csv("real_sent_test.csv"); rs["doc_id"] = rs.doc_id.astype(str)
    fo = pd.read_csv(os.environ.get("REAL_FOLDS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../thesisdatasets/finetune_datasets/8_real_error_pairs/real_folds.csv"))); fo["doc_id"] = fo.doc_id.astype(str)
    rs = rs.merge(fo, on="doc_id", how="left"); assert rs.fold.notna().all(); rs_tr, rs_te = rs[rs.fold != HOLD_FOLD], rs[rs.fold == HOLD_FOLD]
def auc(pos, neg): return float(np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg]))
def evaluate(step):
    r = dict(step=step)
    a, b, c, d = score(list(vq.E), list(vq.s_plus)), score(list(vq.E), list(vq.s_minus)), score(list(vq.E_cf), list(vq.s_minus)), score(list(vq.E_cf), list(vq.s_plus))
    r["val_quads"] = dict(acc=float(np.mean(np.r_[a >= .5, b < .5, c >= .5, d < .5])), same_sentence_two_sources_auc=auc(np.r_[a, c], np.r_[d, b]), plus_no_evidence=float(score(["-"] * 50, list(vq.s_plus[:50])).mean()))
    ua, ub, uc, ud = score(list(vqu.E), list(vqu.s_plus)), score(list(vqu.E), list(vqu.s_minus)), score(list(vqu.E_cf), list(vqu.s_minus)), score(list(vqu.E_cf), list(vqu.s_plus))
    r["val_quads_distinct"] = dict(n=len(vqu), same_sentence_two_sources_auc=auc(np.r_[ua, uc], np.r_[ud, ub]), all_four_right=float(np.mean((ua >= .5) & (ub < .5) & (uc >= .5) & (ud < .5))))
    a, b = score(list(vp.E), list(vp.s_plus)), score(list(vp.E_minus), list(vp.s_minus)); r["val_pairs"] = dict(faithful_flagged=float((a < .5).mean()), erroneous_flagged=float((b < .5).mean()), auc=auc(a, b))
    for name, d_ in (("real_all", real), ("real_heldout_fold", real[real.fold == HOLD_FOLD])):
        if not len(d_): continue
        c_, e_ = score(list(d_.E), list(d_.s_plus)), score(list(d_.E_minus), list(d_.s_minus))        # deployment: each sentence retrieves its own evidence
        r[name] = dict(n=len(d_), corrected_flagged=float((c_ < .5).mean()), erroneous_flagged=float((e_ < .5).mean()), auc=auc(c_, e_), err_lower_005=float((c_ - e_ > .05).mean()), mean_cor=float(c_.mean()), mean_err=float(e_.mean()))
        if name == "real_all": pd.DataFrame(dict(fid=d_.fid, fold=d_.fold, family=d_.family, cor=c_, err=e_)).to_csv(f"{OUT}/real_scores_step{step}.csv", index=False)
    if REAL_SENT and len(rs_te):
        p = score(list(rs_te.E.astype(str)), list(rs_te.sentence.astype(str))); yy = rs_te.y.values
        r["real_sentences_heldout_fold"] = dict(n=len(p), errors=int(yy.sum()), auc=auc(p[yy == 0][:1500], p[yy == 1]), erroneous_flagged=float((p[yy == 1] < .5).mean()), other_flagged=float((p[yy == 0] < .5).mean()))
        rs_te.assign(p=p)[["sid", "doc_id", "finding_id", "y", "p"]].to_csv(f"{OUT}/real_sent_heldout_step{step}.csv", index=False)
    if os.environ.get("SENT_TEST") == "1" and not REAL_SENT and (EVAL_ONLY or step == STEPS) and os.path.exists("real_sent_test.csv"):
        ra = pd.read_csv("real_sent_test.csv"); p = score(list(ra.E.astype(str)), list(ra.sentence.astype(str)), bs=32); yy = ra.y.values
        r["real_sentences_all"] = dict(n=len(p), errors=int(yy.sum()), erroneous_flagged=float((p[yy == 1] < .5).mean()), other_flagged=float((p[yy == 0] < .5).mean()))
        ra.assign(p=p)[["sid", "doc_id", "finding_id", "y", "p"]].to_csv(f"{OUT}/real_sent_all_step{step}.csv", index=False)
    print(json.dumps(r), flush=True); open(f"{OUT}/log.jsonl", "a").write(json.dumps(r) + "\n")
evaluate(0)
if EVAL_ONLY: sys.exit()
GENERIC = {"sentence_negation", "number_swap", "measure_unit_swap", "entity_person_swap", "entity_location_swap", "entity_organization_swap", "entity_title_swap", "entity_event_swap", "entity_date_swap"}
FAMILY_SET = os.environ.get("FAMILY_SET", "")          # "generic": every edit of the pair is one of the 9 cross-lingual families; "hebrew": none is; "both": half of each
if FAMILY_SET:
    # The family column lists every family injected into the summary copy the row comes from, so it contains the family of
    # this sentence's own edit. A row whose list is all generic (or all Hebrew-specific) therefore fixes the group of its
    # sentence pair. The same pair occurs in several copies: one row per distinct pair is kept.
    fs = tr.family.fillna("").str.split(","); tr = tr.assign(gen=fs.apply(lambda f: set(f) <= GENERIC), heb=fs.apply(lambda f: not (set(f) & GENERIC)))
    KEY = ["doc_id", "s_plus", "s_minus"]; uniq = lambda m: tr[m].drop_duplicates(KEY)
    NQ, NP = int(os.environ.get("N_QUADS", 400)), int(os.environ.get("N_PAIRS", 500))
    def take(d, nq, np_): return pd.concat([d[d.E_cf.notna()].sample(nq, random_state=SEED), d[d.E_cf.isna()].sample(np_, random_state=SEED)])
    g_, h_ = uniq(tr.gen), uniq(tr.heb); assert not set(map(tuple, g_[KEY].values)) & set(map(tuple, h_[KEY].values))
    tr = {"generic": lambda: take(g_, NQ, NP), "hebrew": lambda: take(h_, NQ, NP), "both": lambda: pd.concat([take(g_, NQ // 2, NP // 2), take(h_, NQ - NQ // 2, NP - NP // 2)])}[FAMILY_SET]()
    print("family set", FAMILY_SET, "four-row items", int(tr.E_cf.notna().sum()), "two-row items", int(tr.E_cf.isna().sum()), "articles", tr.doc_id.nunique(), flush=True)
items = [("q", r) for r in tr[tr.E_cf.notna()].itertuples()] + ([] if QUADS_ONLY else [("p", r) for r in (tr[tr.E_cf.isna()] if FAMILY_SET else tr[tr.E_cf.isna()].sample(3000, random_state=SEED)).itertuples()])
rtrain = real[real.fold != HOLD_FOLD] if REAL_REP else real.iloc[:0]
items += [("r", r) for r in rtrain.itertuples()] * REAL_REP
if REAL_SENT:
    pos = list(rs_tr[rs_tr.y == 1].itertuples()); neg = list(rs_tr[rs_tr.y == 0].sample(min(len(rs_tr[rs_tr.y == 0]), 2 * len(pos) * REAL_SENT), random_state=SEED).itertuples())
    items += [("s", r) for r in pos] * REAL_SENT + [("s", r) for r in neg]
random.shuffle(items); allE = list(tr.E)
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.01); model.train(); t0 = time.time(); run = 0.0
for step in range(1, STEPS + 1):
    kind, r = items[(step - 1) % len(items)]
    if kind == "s": E, S, y, pairs = [r.E], [r.sentence], [1 - int(r.y)], []
    elif kind == "q" and os.environ.get("TWO_ROW") == "1": E, S, y, pairs = [r.E, r.E], [r.s_plus, r.s_minus], [1, 0], [(0, 1)]   # ablation: same items, no counterfactual evidence
    elif kind == "q": E, S, y, pairs = [r.E, r.E, r.E_cf, r.E_cf], [r.s_plus, r.s_minus, r.s_minus, r.s_plus], [1, 0, 1, 0], [(0, 1), (2, 3)]
    else: E, S, y, pairs = [r.E, r.E_minus if kind == "p" else r.E], [r.s_plus, r.s_minus], [1, 0], [(0, 1)]
    if step % 4 == 0 and kind != "s" and os.environ.get("NO_UNRELATED") != "1": E, S, y = E + [random.choice(allE)], S + [r.s_plus], y + [0]                    # unrelated evidence: not supported
    lg = logits(E, S); zz = z(lg)
    loss = torch.nn.functional.cross_entropy(lg, torch.tensor(y, device=dev)) + (sum(torch.relu(M - (zz[i] - zz[j])) for i, j in pairs) / len(pairs) if pairs and os.environ.get("NO_PAIR_LOSS") != "1" else 0.0)
    for g in opt.param_groups: g["lr"] = LR * min(1.0, step / 200) * max(0.1, 1 - step / STEPS)
    loss.backward(); torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0); opt.step(); opt.zero_grad(); run += float(loss)
    if step % EVERY == 0: print(f"step {step} loss {run / EVERY:.3f} minutes {(time.time() - t0) / 60:.1f}", flush=True); run = 0.0; evaluate(step)
model.save_pretrained(f"{OUT}/model"); tok.save_pretrained(f"{OUT}/model"); print("done")
