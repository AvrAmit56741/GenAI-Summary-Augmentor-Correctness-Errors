"""Snapshot of finished GPU-queue results for the repository: scores and tables of finished models only, logs
scrubbed of user, host, account and wandb names, no article or summary text. -> ~/gpu_queue_runs/export/snapshot.tgz"""
import glob, json, os, re, shutil, tarfile, sys
import pandas as pd
H = os.path.expanduser("~"); ROOT = os.path.join(H, "gpu_queue_runs"); ST = os.path.join(ROOT, "export", "stage")
shutil.rmtree(ST, ignore_errors=True); os.makedirs(ST)
DONE_C = ["R0_seed13", "R1_seed42", "R2_seed13", "R2_seed42", "R2_seed7"]   # exp 1 models whose evaluation is complete
DONE_A = ["CJ_seed42"]
USER = os.path.basename(H)
SUBS = [(re.escape(H), "~"), (r"\b%s\b" % re.escape(USER), "<user>"), (r"[\w-]+\.auth\.ad\.bgu\.ac\.il", "<node>"),
        (r"\b(?:cs|ise|ee)-(?:6000|4090|cpu128|l40s)-\d+\b", "<node>"), (r"\b\d{1,3}(?:\.\d{1,3}){3}\b", "<ip>"),
        (r"<wandb-entity>", "<wandb-entity>"), (r"<wandb-user>", "<wandb-user>"), (r"<account>", "<account>"),
        (r"https://wandb\.ai/[^\s]+", "https://wandb.ai/<wandb-entity>/...
        (r"Sample \d+ of the training set: .*", "Sample of the training set: [row text removed]")]
def scrub(t):
    for a, b in SUBS: t = re.sub(a, b, t)
    return t
def put(src, rel, text=None):
    dst = os.path.join(ST, rel); os.makedirs(os.path.dirname(dst), exist_ok=True)
    if text is not None: open(dst, "w", encoding="utf-8").write(text); return
    if src.endswith((".log", ".txt", ".md", ".sh", ".json", ".py", ".tsv", ".args")):
        open(dst, "w", encoding="utf-8").write(scrub(open(src, encoding="utf-8", errors="replace").read()))
    elif src.endswith(".csv") and "test_predictions" in src or os.path.basename(src) == "predictions.csv":
        d = pd.read_csv(src); d.drop(columns=[c for c in ("premise", "hypothesis") if c in d], errors="ignore").to_csv(dst, index=False)
    else: shutil.copy2(src, dst)
def mine(fn, models): return any(re.search(r"_%s([._]|$)" % re.escape(m), fn) for m in models)
# 1. scoring outputs in paper/results/eval (same layout as the paper session's commits)
for repo, models in (("repo_C", DONE_C), ("repo_A", DONE_A)):
    for f in sorted(glob.glob(os.path.join(ROOT, repo, "paper/results/eval/*"))):
        if os.path.isfile(f) and mine(os.path.basename(f), models): put(f, "paper/results/eval/" + os.path.basename(f))
# 2. result tables and score copies of the two evaluation folders
for repo, sub, models in (("repo_C", "experiments/verifier_retrain_sparse_errors/results", DONE_C),
                          ("repo_A", "experiments/gpu_queue/released_recipe/results", DONE_A)):
    base = os.path.join(ROOT, repo, sub)
    for n in ("acceptance_summary.md", "acceptance_results.csv", "retrain_v2_results.csv", "retrain_v2_summary.md"):
        if os.path.exists(os.path.join(base, n)): put(os.path.join(base, n), f"{sub}/{n}")
    for f in sorted(glob.glob(os.path.join(base, "scores/*"))):
        if mine(os.path.basename(f), models): put(f, f"{sub}/scores/" + os.path.basename(f))
# 3. training metadata of finished models (no weights)
META = ("all_results.json", "eval_results.json", "predict_results.json", "train_results.json", "trainer_state.json",
        "training_info.txt", "training_info_args.json", "config.json", "train.log", "predictions.csv", "training_log.jsonl")
runs = "experiments/gpu_queue/server_runs_23dec"
for d in sorted(glob.glob(os.path.join(ROOT, "repo_A/experiments/gpu_queue/*/outputs/verifier_*")) +
                glob.glob(os.path.join(ROOT, "repo_B/experiments/gpu_queue/*/outputs/verifier_*"))):
    if not os.path.exists(os.path.join(d, "all_results.json")): continue
    exp = d.split("/experiments/gpu_queue/")[1].split("/")[0]
    for n in META:
        if os.path.exists(os.path.join(d, n)): put(os.path.join(d, n), f"{runs}/models/{exp}/{os.path.basename(d)}/{n.replace('predictions.csv', 'predictions_test.csv')}")
# 4. runner, notes and logs
for f in sorted(glob.glob(os.path.join(ROOT, "runner/*"))): put(f, f"{runs}/runner/" + os.path.basename(f))
put(os.path.join(ROOT, "RUN_NOTES.md"), f"{runs}/RUN_NOTES.md")
for f in sorted(glob.glob(os.path.join(ROOT, "logs/*.log"))):
    b = os.path.basename(f)
    if b.endswith((".steps.log", ".launcher.log")) or b.startswith(("validate_data", "build_", "smoke_")): put(f, f"{runs}/logs/{b}")
# checks: no private names, no long Hebrew text outside the score files the paper session also commits
bad = []
for p in glob.glob(os.path.join(ST, "**/*"), recursive=True):
    if not os.path.isfile(p) or p.endswith((".jsonl",)) and "/paper/results/eval/" in p: continue
    t = open(p, encoding="utf-8", errors="ignore").read()
    if re.search(r"%s|<wandb-user>|<account>|auth\.ad\.bgu|\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}" % re.escape(USER), t): bad.append(("private", p))
    if re.search(r"[\u0590-\u05FF]{2,}(?:\s+[\u0590-\u05FF\"']+){5,}", t): bad.append(("hebrew text", p))
print("\n".join(f"{a}: {b}" for a, b in bad) or "checks: clean")
n = sum(1 for p in glob.glob(os.path.join(ST, "**/*"), recursive=True) if os.path.isfile(p)); print("files", n)
with tarfile.open(os.path.join(ROOT, "export", "snapshot.tgz"), "w:gz") as tf: tf.add(ST, arcname=".")
