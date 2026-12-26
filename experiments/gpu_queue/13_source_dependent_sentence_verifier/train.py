"""Evidence-focused verifier: train on 2x2 rows (evidence x sentence), log the real sentence pairs (never used for selection)."""
import os, sys, json, time, random, numpy as np, pandas as pd, torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
INIT = os.environ.get("INIT", os.path.expanduser("~/.cache/morphevalheb_models/NLI-hebrew-binary-correctness-metric"))
OUT = os.environ["OUT"]; LR = float(os.environ.get("LR", 1e-5)); STEPS = int(os.environ.get("STEPS", 6000)); EVERY = int(os.environ.get("EVERY", 500))
M = float(os.environ.get("MARGIN", 2.0)); SEED = int(os.environ.get("SEED", 42)); MAXLEN = int(os.environ.get("MAXLEN", 512)); EVAL_ONLY = os.environ.get("EVAL_ONLY") == "1"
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
    _lab = {int(k): str(v).lower() for k, v in model.config.id2label.items()}; print("labels of the start checkpoint:", _lab, flush=True)
    ENTAIL = os.environ.get("ENTAIL_INDEX")      # start from a three-class NLI model: its entailment class is "supported", the other two together "not supported"
    assert ENTAIL is not None or (model.config.num_labels == 2 and not ("entail" in _lab.get(0, "") or "contra" in _lab.get(1, ""))), f"class 1 must be the faithful class, got {_lab} (for an NLI model set ENTAIL_INDEX)"
    def logits(E, S):
        e = tok([str(x) for x in E], [str(x) for x in S], return_tensors="pt", truncation="only_first", max_length=MAXLEN, padding=True).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev == "cuda" and os.environ.get("AMP") == "1")): lg = model(**e).logits   # AMP=1: half the memory, for whole-article evidence
        lg = lg.float()
        if ENTAIL is None: return lg
        k = int(ENTAIL); rest = [i for i in range(lg.shape[1]) if i != k]; return torch.stack([torch.logsumexp(lg[:, rest], -1), lg[:, k]], -1)
z = lambda lg: lg[:, 1] - lg[:, 0]
def score(E, S, bs=int(os.environ.get("EVAL_BS", 16))):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(E), bs): out += torch.softmax(logits(E[i:i + bs], S[i:i + bs]), -1)[:, 1].tolist()
    model.train(); return np.array(out)
tr = pd.read_csv(os.environ.get("TRAIN_FILE", "evq_train.csv")); va = pd.read_csv("evq_validation.csv"); real = pd.read_csv("evq_real_pairs.csv")
vq = va[va.E_cf.notna()].head(200); vp = va[va.E_cf.isna()].head(200)
vqu = va[va.E_cf.notna()].drop_duplicates(["doc_id", "s_plus", "s_minus"])      # every distinct four-row validation item
_GEN = {"sentence_negation", "number_swap", "measure_unit_swap", "entity_person_swap", "entity_location_swap", "entity_organization_swap", "entity_title_swap", "entity_event_swap", "entity_date_swap"}
_vf = va.assign(g=va.family.fillna("").str.split(",").apply(lambda f: set(f) <= _GEN), h=va.family.fillna("").str.split(",").apply(lambda f: not (set(f) & _GEN))).groupby(["doc_id", "s_plus", "s_minus"])[["g", "h"]].any().reset_index()
vqu = vqu.merge(_vf, on=["doc_id", "s_plus", "s_minus"], how="left")      # g: the edit is a name, number or negation (cannot break agreement in the edited evidence); h: a Hebrew-specific family
EVIDENCE_ONLY = os.environ.get("EVIDENCE_ONLY") == "1"                      # probe: train to tell the evidence from its edited copy with no sentence; read evidence_only_* on the held-out items (0.5 = the edit leaves no trace)
REAL_SENT = int(os.environ.get("REAL_SENT", 0))
if REAL_SENT:
    rs = pd.read_csv("real_sent_test.csv"); rs["doc_id"] = rs.doc_id.astype(str)
    fo = pd.read_csv(os.environ.get("REAL_FOLDS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../thesisdatasets/finetune_datasets/8_real_error_pairs/real_folds.csv"))); fo["doc_id"] = fo.doc_id.astype(str)
    rs = rs.merge(fo, on="doc_id", how="left"); assert rs.fold.notna().all(); rs_tr, rs_te = rs[rs.fold != HOLD_FOLD], rs[rs.fold == HOLD_FOLD]
def auc(pos, neg): return float(np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg]))
def evaluate(step):
    r = dict(step=step)
    a, b, c, d = score(list(vq.E), list(vq.s_plus)), score(list(vq.E), list(vq.s_minus)), score(list(vq.E_cf), list(vq.s_minus)), score(list(vq.E_cf), list(vq.s_plus))
    r["val_quads"] = dict(acc=float(np.mean(np.r_[a >= .5, b < .5, c >= .5, d < .5])), same_sentence_two_sources_auc=auc(np.r_[a, c], np.r_[d, b]), plus_no_evidence=float(score(["-"] * len(vq.s_plus[:50]), list(vq.s_plus[:50])).mean()))
    ua, ub, uc, ud = score(list(vqu.E), list(vqu.s_plus)), score(list(vqu.E), list(vqu.s_minus)), score(list(vqu.E_cf), list(vqu.s_minus)), score(list(vqu.E_cf), list(vqu.s_plus))
    r["val_quads_distinct"] = dict(n=len(vqu), same_sentence_two_sources_auc=auc(np.r_[ua, uc], np.r_[ud, ub]), preference_reverses=float(np.mean((ua > ub) & (uc > ud))), all_four_right=float(np.mean((ua >= .5) & (ub < .5) & (uc >= .5) & (ud < .5))))
    four = lambda m: auc(np.r_[ua[m], uc[m]], np.r_[ud[m], ub[m]]) if m.sum() >= 5 else None
    r["val_quads_distinct"].update(n_generic=int(vqu.g.sum()), auc_generic_edits=four(vqu.g.values), n_hebrew=int(vqu.h.sum()), auc_hebrew_specific_edits=four(vqu.h.values))
    e0, e1 = score(list(vqu.E), ["-"] * len(vqu)), score(list(vqu.E_cf), ["-"] * len(vqu)); r["evidence_only_original_above_edited_auc"] = auc(e0, e1); r["evidence_only_by_edit"] = dict(generic=auc(e0[vqu.g.values], e1[vqu.g.values]) if vqu.g.sum() >= 5 else None, hebrew_specific=auc(e0[vqu.h.values], e1[vqu.h.values]) if vqu.h.sum() >= 5 else None)      # 0.5 = the evidence alone says nothing
    sc_, se_ = score(list(real.E), list(real.s_plus)), score(list(real.E), list(real.s_minus)); sc2, se2 = score(list(real.E_minus), list(real.s_plus)), score(list(real.E_minus), list(real.s_minus))
    same = lambda c, e: dict(corrected_flagged=float((c < .5).mean()), erroneous_flagged=float((e < .5).mean()), auc=auc(c, e), err_below_cor=float((e < c).mean()))
    r["real_same_evidence"] = dict(evidence_of_corrected=same(sc_, se_), evidence_of_erroneous=same(sc2, se2))      # both versions read the same passage, so retrieval cannot differ between them
    pd.DataFrame(dict(fid=real.fid, fold=real.fold, cor_E=sc_, err_E=se_, cor_Eminus=sc2, err_Eminus=se2)).to_csv(f"{OUT}/real_same_evidence_step{step}.csv", index=False)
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
    if os.environ.get("SENT_TEST") == "1" and (EVAL_ONLY or step == STEPS) and os.path.exists("faithful_sent_test.csv"):      # for the summary-level test (summary_level.py)
        fa = pd.read_csv("faithful_sent_test.csv"); fa.assign(p=score(list(fa.E.astype(str)), list(fa.sentence.astype(str)), bs=32))[["sid", "p"]].to_csv(f"{OUT}/faithful_sent_step{step}.csv", index=False)
    if (EVAL_ONLY or step == STEPS) and os.path.exists("single_edit_test.csv"):      # one wrong word, by kind of edit (the whole-summary verifier flags 13% of these)
        se = pd.read_csv("single_edit_test.csv"); pc, pe = score(list(se.E), list(se.s_plus)), score(list(se.E_minus), list(se.s_minus)); se = se.assign(cor=pc, err=pe)
        one = lambda x: dict(n=len(x), edited_flagged=float((x.err < .5).mean()), faithful_flagged=float((x.cor < .5).mean()), auc=auc(x.cor.values, x.err.values), edited_below_faithful=float((x.err < x.cor).mean()))
        r["single_edit"] = dict(all=one(se), **{k: one(x) for k, x in se.groupby("kind")}); se[["unit_id", "kind", "cor", "err"]].to_csv(f"{OUT}/single_edit_step{step}.csv", index=False)
    if (EVAL_ONLY or step == STEPS) and os.path.exists("role_swap_test.csv"):      # both passages hold the same words, only who-did-what differs: word matching cannot solve it
        rw = pd.read_csv("role_swap_test.csv"); rw = rw.assign(a=score(list(rw.E), list(rw.s_plus)), b=score(list(rw.E), list(rw.s_minus)), c=score(list(rw.E_cf), list(rw.s_minus)), d=score(list(rw.E_cf), list(rw.s_plus)))
        sw = lambda x: dict(n=len(x), two_sources_auc=auc(np.r_[x.a.values, x.c.values], np.r_[x.d.values, x.b.values]), preference_reverses=float(((x.a > x.b) & (x.c > x.d)).mean()), all_four_right=float(((x.a >= .5) & (x.b < .5) & (x.c >= .5) & (x.d < .5)).mean()))
        r["role_swap"] = dict(all=sw(rw), **{k: sw(x) for k, x in rw.groupby("kind")}); rw[["kind", "a", "b", "c", "d"]].to_csv(f"{OUT}/role_swap_step{step}.csv", index=False)
    if (EVAL_ONLY or step == STEPS) and os.path.exists("misleading_overlap_test.csv"):      # matching words favours the unsupported sentence: the evidence says the fact in other words and a distractor holds the wrong word
        mo = pd.read_csv("misleading_overlap_test.csv"); mo = mo.assign(a=score(list(mo.E), list(mo.s_plus)), b=score(list(mo.E), list(mo.s_minus)), c=score(list(mo.E_cf), list(mo.s_minus)), d=score(list(mo.E_cf), list(mo.s_plus)))
        sw = lambda x: dict(n=len(x), two_sources_auc=auc(np.r_[x.a.values, x.c.values], np.r_[x.d.values, x.b.values]), preference_reverses=float(((x.a > x.b) & (x.c > x.d)).mean()), all_four_right=float(((x.a >= .5) & (x.b < .5) & (x.c >= .5) & (x.d < .5)).mean()))
        r["misleading_overlap"] = dict(all=sw(mo), **{k: sw(x) for k, x in mo.groupby("kind")}); mo[["kind", "a", "b", "c", "d"]].to_csv(f"{OUT}/misleading_overlap_step{step}.csv", index=False)
    if EVAL_ONLY or step == STEPS:      # experiment 14: any xtest_<name>.csv in the data folder (kind, E, E_cf, s_plus, s_minus) is scored as a two-sources test
        import glob as _g
        for f_ in sorted(_g.glob("xtest_*.csv")):
            xt = pd.read_csv(f_); xt = xt.assign(a=score(list(xt.E), list(xt.s_plus)), b=score(list(xt.E), list(xt.s_minus)), c=score(list(xt.E_cf), list(xt.s_minus)), d=score(list(xt.E_cf), list(xt.s_plus)))
            sw = lambda x: dict(n=len(x), two_sources_auc=auc(np.r_[x.a.values, x.c.values], np.r_[x.d.values, x.b.values]), preference_reverses=float(((x.a > x.b) & (x.c > x.d)).mean()), all_four_right=float(((x.a >= .5) & (x.b < .5) & (x.c >= .5) & (x.d < .5)).mean()))
            n_ = os.path.basename(f_)[:-4]; r[n_] = dict(all=sw(xt), **{k: sw(x) for k, x in xt.groupby("kind")}); xt[[c_ for c_ in ("id", "kind", "group", "a", "b", "c", "d") if c_ in xt]].to_csv(f"{OUT}/{n_}_step{step}.csv", index=False)
        for f_ in sorted(_g.glob("xreal_*.csv")):      # experiment 14: real pairs in another form (fid, group, E, E_minus, s_plus, s_minus), scored as the real-pair tests
            rh = pd.read_csv(f_); rh = rh.assign(cor=score(list(rh.E), list(rh.s_plus)), err=score(list(rh.E_minus), list(rh.s_minus)))
            rs_ = lambda x: dict(n=len(x), auc=auc(x.cor.values, x.err.values), err_flagged=float((x.err < .5).mean()), cor_flagged=float((x.cor < .5).mean()), ranked=float((x.err < x.cor).mean()))
            n_ = os.path.basename(f_)[:-4]; r[n_] = dict(all=rs_(rh), **{str(k): rs_(x) for k, x in rh.groupby("group")}); rh[["fid", "group", "cor", "err"]].to_csv(f"{OUT}/{n_}_step{step}.csv", index=False)
    if (EVAL_ONLY or step == STEPS) and os.path.exists("real_new_test.csv"):      # second real-pair test: errors of all 15 LLMs, corrections accepted by two blinded LLM judges
        rn = pd.read_csv("real_new_test.csv"); rn = rn.assign(cor=score(list(rn.E), list(rn.s_plus)), err=score(list(rn.E_minus), list(rn.s_minus)))
        rs = lambda x: dict(n=len(x), auc=auc(x.cor.values, x.err.values), err_flagged=float((x.err < .5).mean()), cor_flagged=float((x.cor < .5).mean()), ranked=float((x.err < x.cor).mean()), ranked_05=float((x.cor - x.err > .05).mean()))
        r["real_new"] = dict(all=rs(rn), **{k: rs(x) for k, x in rn.groupby("group")}); rn[["finding_id", "doc_id", "group", "cor", "err"]].to_csv(f"{OUT}/real_new_step{step}.csv", index=False)
    if (EVAL_ONLY or step == STEPS) and os.path.exists("real_four_row_test.csv"):      # the two-sources test on real errors: the evidence edited to state the erroneous sentence
        rq = pd.read_csv("real_four_row_test.csv"); rq = rq.assign(a=score(list(rq.E), list(rq.s_plus)), b=score(list(rq.E), list(rq.s_minus)), c=score(list(rq.E_cf), list(rq.s_minus)), d=score(list(rq.E_cf), list(rq.s_plus)))
        r["real_four_row"] = dict(n=len(rq), two_sources_auc=auc(np.r_[rq.a.values, rq.c.values], np.r_[rq.d.values, rq.b.values]), preference_reverses=float(((rq.a > rq.b) & (rq.c > rq.d)).mean()), all_four_right=float(((rq.a >= .5) & (rq.b < .5) & (rq.c >= .5) & (rq.d < .5)).mean()), original_evidence_auc=auc(rq.a.values, rq.b.values), edited_evidence_auc=auc(rq.c.values, rq.d.values))
        rq[[c_ for c_ in ("fid", "fold", "source", "a", "b", "c", "d") if c_ in rq]].to_csv(f"{OUT}/real_four_row_step{step}.csv", index=False)
    print(json.dumps(r), flush=True); open(f"{OUT}/log.jsonl", "a").write(json.dumps(r) + "\n")
evaluate(0)
_s0 = json.loads(open(f"{OUT}/log.jsonl").read().strip().split("\n")[-1])["val_pairs"]["auc"]
if _s0 < 0.45: print(f"WARNING: before training the start checkpoint scores injected sentences ABOVE faithful ones (AUC {_s0:.2f}); check that its class 1 is the faithful class", flush=True)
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
    if FAMILY_SET.startswith("without:"):      # "without:fam1+fam2": as "both", but no Hebrew-specific row comes from a summary copy that holds one of the named families (held-out families)
        out_ = set(FAMILY_SET[8:].split("+")); assert out_ <= set(f for l in fs for f in l) - GENERIC, "unknown or generic family in FAMILY_SET"
        h_ = h_[~h_.family.fillna("").str.split(",").apply(lambda f: bool(set(f) & out_))]; tr = pd.concat([take(g_, NQ // 2, NP // 2), take(h_, NQ - NQ // 2, NP - NP // 2)])
        assert not tr.family.fillna("").str.split(",").apply(lambda f: bool(set(f) & out_)).any()
    else: tr = {"generic": lambda: take(g_, NQ, NP), "hebrew": lambda: take(h_, NQ, NP), "both": lambda: pd.concat([take(g_, NQ // 2, NP // 2), take(h_, NQ - NQ // 2, NP - NP // 2)])}[FAMILY_SET]()
    print("family set", FAMILY_SET, "four-row items", int(tr.E_cf.notna().sum()), "two-row items", int(tr.E_cf.isna().sum()), "articles", tr.doc_id.nunique(), flush=True)
if os.environ.get("ADD_CONTROLS") == "1":      # experiment 14 factorial: the word-matching control items on top of a family set
    _c = pd.read_csv("evq_train_robust.csv"); _c = _c[_c.family.astype(str).str.startswith("same_words_")]; tr = pd.concat([tr, _c], ignore_index=True); print("control items added", len(_c), flush=True)
items = [("q", r) for r in tr[tr.E_cf.notna()].itertuples()] + ([] if QUADS_ONLY or EVIDENCE_ONLY else [("p", r) for r in (tr[tr.E_cf.isna()] if FAMILY_SET else tr[tr.E_cf.isna()].sample(3000, random_state=SEED)).itertuples()])
rtrain = real[real.fold != HOLD_FOLD] if REAL_REP else real.iloc[:0]
items += [("r", r) for r in rtrain.itertuples()] * REAL_REP
if REAL_SENT:
    pos = list(rs_tr[rs_tr.y == 1].itertuples()); neg = list(rs_tr[rs_tr.y == 0].sample(min(len(rs_tr[rs_tr.y == 0]), 2 * len(pos) * REAL_SENT), random_state=SEED).itertuples())
    items += [("s", r) for r in pos] * REAL_SENT + [("s", r) for r in neg]
random.shuffle(items); allE = list(tr.E)
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.01); model.train(); t0 = time.time(); run = 0.0
for step in range(1, STEPS + 1):
    kind, r = items[(step - 1) % len(items)]
    if EVIDENCE_ONLY: E, S, y, pairs = [r.E, r.E_cf], ["-", "-"], [1, 0], [(0, 1)]      # probe: original evidence against its edited copy, no sentence
    elif kind == "s": E, S, y, pairs = [r.E], [r.sentence], [1 - int(r.y)], []
    elif kind == "q" and os.environ.get("TWO_ROW") == "1": E, S, y, pairs = [r.E, r.E], [r.s_plus, r.s_minus], [1, 0], [(0, 1)]   # ablation: same items, no counterfactual evidence
    elif kind == "q": E, S, y, pairs = [r.E, r.E, r.E_cf, r.E_cf], [r.s_plus, r.s_minus, r.s_minus, r.s_plus], [1, 0, 1, 0], [(0, 1), (2, 3)]
    else: E, S, y, pairs = [r.E, r.E_minus if kind == "p" else r.E], [r.s_plus, r.s_minus], [1, 0], [(0, 1)]
    if step % 4 == 0 and kind != "s" and os.environ.get("NO_UNRELATED") != "1" and not EVIDENCE_ONLY: E, S, y = E + [random.choice(allE)], S + [r.s_plus], y + [0]                    # unrelated evidence: not supported
    lg = logits(E, S); zz = z(lg)
    loss = torch.nn.functional.cross_entropy(lg, torch.tensor(y, device=dev)) + (sum(torch.relu(M - (zz[i] - zz[j])) for i, j in pairs) / len(pairs) if pairs and os.environ.get("NO_PAIR_LOSS") != "1" else 0.0)
    for g in opt.param_groups: g["lr"] = LR * min(1.0, step / 200) * max(0.1, 1 - step / STEPS)
    loss.backward(); torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0); opt.step(); opt.zero_grad(); run += float(loss)
    if step % EVERY == 0: print(f"step {step} loss {run / EVERY:.3f} minutes {(time.time() - t0) / 60:.1f}", flush=True); run = 0.0; evaluate(step)
model.save_pretrained(f"{OUT}/model"); tok.save_pretrained(f"{OUT}/model"); print("done")
