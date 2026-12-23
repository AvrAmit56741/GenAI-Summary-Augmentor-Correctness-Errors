"""mFACT-He baseline row: NeoDictaBERT fine-tuned on translated mFACT only (run M1), scored on the 4,024-pair benchmark.

Usage: python exp_mfact_he.py <model_dir> [tag] [file_prefix] [column_name]
(the last two default to mfact_he and mFACT-He; other experiments pass their own, e.g. ablation and A2)
Scores every benchmark pair exactly as run_eval.run_binary does (max length 3,072, length-sorted batches),
then computes the table row with analyze.evaluate (article-grouped bootstrap, out-of-fold thresholds, Holm).
Outputs: mfact_he_<tag>.jsonl (scores, resumable), mfact_he_<tag>.txt (row and comparison with MorphEvalHeb).
"""
import os, sys, json, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_eval as R, analyze as A

def main():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    path = sys.argv[1]; tag = sys.argv[2] if len(sys.argv) > 2 else "M1"
    prefix = sys.argv[3] if len(sys.argv) > 3 else "mfact_he"; col = sys.argv[4] if len(sys.argv) > 4 else "mFACT-He"
    out = os.path.join(HERE, f"{prefix}_{tag}.jsonl")
    d = R.load_bench()
    done = {json.loads(l)["uid"] for l in open(out)} if os.path.exists(out) else set()
    todo = d[~d.uid.isin(done)]
    if len(todo):
        tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        model = AutoModelForSequenceClassification.from_pretrained(path, trust_remote_code=True, torch_dtype=torch.float32).to(R.device()).eval()
        ent = [i for i, l in model.config.id2label.items() if str(l).lower().startswith("entail")]
        ent = int(ent[0]) if ent else 1
        print("id2label", model.config.id2label, "-> faithful index", ent, "| todo", len(todo), flush=True)
        todo = todo.assign(_l=todo.premise.str.len() + todo.hypothesis.str.len()).sort_values("_l")
        with open(out, "a") as fh:
            for i in range(0, len(todo), 4):
                b = todo.iloc[i:i + 4]
                enc = tok(list(b.premise), list(b.hypothesis), return_tensors="pt", padding=True, truncation=True, max_length=int(os.environ.get("EVAL_MAXLEN", 3072))).to(R.device())
                with torch.no_grad():
                    p = torch.softmax(model(**enc).logits.float(), -1)[:, ent].cpu().numpy()
                for u, s in zip(b.uid, p): fh.write(json.dumps({"uid": int(u), "p": float(s)}) + "\n")
                fh.flush()
                if (i // 4) % 100 == 0: print(f"  {i + len(b)}/{len(todo)}", flush=True)
    s = pd.DataFrame([json.loads(l) for l in open(out)]).drop_duplicates("uid").set_index("uid").p
    df = pd.read_csv(os.path.join(HERE, "scores.csv"))
    df[col] = df.uid.map(s)
    assert df[col].notna().all()
    df["group"] = np.where(df.doc_id.notna(), df.doc_id.astype(str), "u" + df.uid.astype(str))
    ms = ["MorphEvalHeb", col]
    res = {"all": A.evaluate(df, ms)}
    for part, g in df.groupby("part"): res[part] = A.evaluate(g.reset_index(drop=True), ms)
    lines = []
    for m in ms:
        a, i, n = res["all"][m], res["MAFAT-Aug"][m], res["mFACT-He"][m]
        lines.append(f"{m}: All AUC {a['auc']:.3f} [{a['auc_ci'][0]:.2f},{a['auc_ci'][1]:.2f}] BAcc {a['bacc_cv']:.3f} tau {a['tau_b']:.3f} | "
                     f"Injected AUC {i['auc']:.3f} BAcc {i['bacc_cv']:.3f} | Natural AUC {n['auc']:.3f} BAcc {n['bacc_cv']:.3f}"
                     + (f" | Holm p vs MorphEvalHeb: all {a.get('p_vs_ours_holm')}, Injected {i.get('p_vs_ours_holm')}, Natural {n.get('p_vs_ours_holm')}" if m != "MorphEvalHeb" else ""))
    txt = "\n".join(lines); print(txt)
    open(os.path.join(HERE, f"{prefix}_{tag}.txt"), "w").write(txt + "\n")

if __name__ == "__main__":
    main()
