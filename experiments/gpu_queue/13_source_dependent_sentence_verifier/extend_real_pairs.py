"""Minimal corrections for the screened real errors that have none yet (all 15 LLMs).
Step 1: one LLM writes a minimal correction of the erroneous sentence from the article and the recorded finding.
Step 2: a judge of another family sees the article and the two sentences in random order, without knowing which is which, and says for each
        whether the article supports it, with an exact quote. Step 3: a second judge call (fresh, other order) on the pairs that passed.
A pair is kept when the correction changes at most MAXW words, both judges say the correction is supported and the original is not.
Usage: python extend_pairs.py <repo> <data folder with real_sent_test.csv> [N]"""
import os, sys, json, re, time, random, difflib, pandas as pd, urllib.request
from concurrent.futures import ThreadPoolExecutor
REPO, DATA, N = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 10**9
KEY = os.environ["OPENROUTER_API_KEY"]; S = os.path.dirname(os.path.abspath(__file__)); EV = REPO + "/paper/results/eval/"; MAXW = 5
WRITER, JUDGE1, JUDGE2 = "anthropic/claude-sonnet-5.6", "google/gemini-3.8-flash", "anthropic/claude-sonnet-5.6"
cache_f = S + "/cache.jsonl"; cache = {}; usage = [0.0]
if os.path.exists(cache_f):
    for l in open(cache_f): d = json.loads(l); cache[d["k"]] = d["v"]
def call(model, prompt, tag):
    k = tag + "\x00" + model + "\x00" + prompt
    if k in cache: return cache[k]
    body = dict(model=model, messages=[{"role": "user", "content": prompt}], max_tokens=1500, reasoning={"effort": "low"}, usage={"include": True}, temperature=0)
    for t in range(4):
        try:
            r = json.load(urllib.request.urlopen(urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", json.dumps(body).encode(), {"Authorization": "Bearer " + KEY, "Content-Type": "application/json"}), timeout=180))
            txt = r["choices"][0]["message"]["content"] or ""; v = json.loads(re.search(r"\{.*\}", txt, re.S).group(0)); usage[0] += r.get("usage", {}).get("cost", 0) or 0
            cache[k] = v; open(cache_f, "a").write(json.dumps(dict(k=k, v=v), ensure_ascii=False) + "\n"); return v
        except Exception as ex: err = str(ex)[:150]; time.sleep(2 + 3 * t)
    print("FAILED", tag, err, flush=True); return {}
WRITE = """You are given a Hebrew news article, one sentence from an LLM-written summary of it, and a note on a factual error that was recorded in that sentence.
Write the MINIMAL correction of the sentence: change only the word or words that carry the error so that the sentence agrees with the article. Keep every other word, the order and the punctuation exactly as they are. Do not improve style and do not fix anything else.
If the sentence does not contradict the article, answer status "not_an_error". If it cannot be made correct by changing at most five words, answer status "no_minimal_fix".
Answer with JSON only: {{"status": "ok" | "not_an_error" | "no_minimal_fix", "corrected": "<the full corrected sentence>"}}

Article:
{a}

Sentence:
{s}

Recorded error: {t}
The article says: {sc}
The summary says: {fc}"""
JUDGE = """You are given a Hebrew news article and two Hebrew sentences that differ in a few words. For each sentence decide whether every detail in it is supported by the article ("supported") or whether some detail contradicts the article or is absent from it ("not_supported"). Both, one or neither may be supported.
Then copy from the article, character by character, the shortest passage that decides between them.
Answer with JSON only: {{"s1": "supported" | "not_supported", "s2": "supported" | "not_supported", "quote": "<exact passage from the article>"}}

Article:
{a}

Sentence 1:
{x}

Sentence 2:
{y}"""
F = pd.DataFrame(json.load(open(EV + "all_models_all_findings_master.json"))["findings"]); F["finding_id"] = F.finding_id.astype(int); F = F.set_index("finding_id")
K = pd.read_csv(REPO + "/experiments/gpu_queue/13_source_dependent_sentence_verifier/real_test_subsets/filtered.csv"); K = K[K.keep_for_annotation == True].set_index("finding_id")
have = set(pd.read_csv(REPO + "/thesisdatasets/finetune_datasets/8_real_error_pairs/real_pairs.csv").finding_id.astype(int))
real = pd.read_csv(EV + "real_error_summaries.csv"); art = dict(zip(real.doc_id.astype(str), real.premise))
T = pd.read_csv(DATA + "/real_sent_test.csv"); T = T[T.y == 1]; T["fid"] = T.finding_id.astype(int)
T = T[T.fid.isin(K.index) & ~T.fid.isin(have)].drop_duplicates("fid"); T = T.assign(g=[K.loc[i, "group"] for i in T.fid]).sort_values(["g", "fid"]).drop(columns="g"); print("all candidates", len(T)); T = T.head(N).reset_index(drop=True)      # the newer LLMs first
print("screened findings", len(K), "| already paired", len(have), "| candidates with a located sentence", len(T), "| by group", K.loc[T.fid, "group"].value_counts().to_dict(), flush=True)
W = lambda t: re.findall(r"\S+", str(t)); norm = lambda t: re.sub(r"[\s\"'״׳`*\-–—.,:;!?()]+", "", str(t))
def changed(a, b): return max(sum(max(i2 - i1, j2 - j1) for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, W(a), W(b), autojunk=False).get_opcodes() if tag != "equal"), 0)
def judge(model, a, err, cor, fid, salt):
    flip = random.Random(fid * 7 + salt).random() < .5; x, y = (cor, err) if flip else (err, cor)
    v = call(model, JUDGE.format(a=a, x=x, y=y), f"judge{salt}"); c, e = (v.get("s1"), v.get("s2")) if flip else (v.get("s2"), v.get("s1"))
    return dict(cor=c, err=e, quote_found=bool(v.get("quote")) and norm(v.get("quote")) in norm(a))
def one(r):
    a = art[str(r.doc_id)]; f = F.loc[r.fid]; o = dict(finding_id=r.fid, doc_id=r.doc_id, group=K.loc[r.fid, "group"], model=K.loc[r.fid, "model"], family=K.loc[r.fid, "family_llm"], s_minus=r.sentence)
    w = call(WRITER, WRITE.format(a=a, s=r.sentence, t=f.error_type, sc=f.source_claim, fc=f.false_claim), "write"); o["status"] = w.get("status", "failed"); cor = str(w.get("corrected", "")).strip()
    if o["status"] != "ok" or not cor or cor == r.sentence.strip(): o["status"] = o["status"] if o["status"] != "ok" else "unchanged"; return o
    o.update(s_plus=cor, changed_words=changed(r.sentence, cor))
    if o["changed_words"] > MAXW: o["status"] = "too_many_changes"; return o
    j1 = judge(JUDGE1, a, r.sentence, cor, r.fid, 1); o.update(j1_cor=j1["cor"], j1_err=j1["err"], j1_quote=j1["quote_found"])
    if not (j1["cor"] == "supported" and j1["err"] == "not_supported"): o["status"] = "judge1_rejects"; return o
    j2 = judge(JUDGE2, a, r.sentence, cor, r.fid, 2); o.update(j2_cor=j2["cor"], j2_err=j2["err"], j2_quote=j2["quote_found"])
    o["status"] = "kept" if (j2["cor"] == "supported" and j2["err"] == "not_supported") else "judge2_rejects"; return o
with ThreadPoolExecutor(8) as ex: out = pd.DataFrame(list(ex.map(one, T.itertuples())))
out.to_csv(S + "/extended_candidates.csv", index=False); kept = out[out.status == "kept"]
print("status", out.status.value_counts().to_dict()); print("kept", len(kept), "| by group", kept.group.value_counts().to_dict(), "| models", kept.model.value_counts().to_dict(), "| changed words median", kept.changed_words.median() if len(kept) else None, "| both quotes found", int((kept.j1_quote & kept.j2_quote).sum()) if len(kept) else 0)
print("cost $%.2f" % usage[0])
