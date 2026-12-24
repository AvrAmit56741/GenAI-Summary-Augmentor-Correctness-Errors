"""Export of all finished GPU-queue results, one folder per experiment, for the public repository.
Scores (ids and probabilities), result tables, matched false-alarm tests, model metadata (no weights) and
training logs. Private names scrubbed; article and summary text removed. -> ~/gpu_queue_runs/export/all.tgz"""
import glob, os, re, shutil, tarfile
import pandas as pd
H = os.path.expanduser("~"); ROOT = os.path.join(H, "gpu_queue_runs"); ST = os.path.join(ROOT, "export", "stage_all")
shutil.rmtree(ST, ignore_errors=True); os.makedirs(ST)
USER = os.path.basename(H)
SUBS = [(re.escape(H), "~"), (r"\b%s\b" % re.escape(USER), "<user>"), (r"[\w-]+\.auth\.ad\.bgu\.ac\.il", "<node>"),
        (r"\b(?:cs|ise|ee)-(?:6000|4090|2080|cpu128|cpu256|l40s)-\d+\b", "<node>"), (r"\b\d{1,3}(?:\.\d{1,3}){3}\b", "<ip>"),
        (r"<wandb-entity>", "<wandb-entity>"), (r"<wandb-user>", "<wandb-user>"), (r"<account>", "<account>"),
        (r"https://wandb\.ai/[^\s]+", "https://wandb.ai/<wandb-entity>/...
        (r"Sample \d+ of the training set: .*", "Sample of the training set: [row text removed]")]
ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]|\x1b[()][A-Z0-9]|\x1b[=>]")
def scrub(t):
    t = ANSI.sub("", t)
    t = "\n".join(l.split("\r")[-1] for l in t.split("\n"))          # keep only the final state of progress bars
    for a, b in SUBS: t = re.sub(a, b, t)
    return t
TEXT = (".log", ".txt", ".md", ".sh", ".json", ".jsonl", ".py", ".tsv", ".args", ".csv")
def put(src, rel):
    dst = os.path.join(ST, rel); os.makedirs(os.path.dirname(dst), exist_ok=True)
    b = os.path.basename(src)
    if b.endswith(".csv") and ("test_predictions" in b or b == "predictions.csv"):
        d = pd.read_csv(src); d.drop(columns=[c for c in ("premise", "hypothesis") if c in d]).to_csv(dst, index=False)
    elif b.endswith(TEXT):
        open(dst, "w", encoding="utf-8").write(scrub(open(src, encoding="utf-8", errors="replace").read()))
    else: shutil.copy2(src, dst)
def mine(fn, models): return any(re.search(r"_%s([._]|$)" % re.escape(m), fn) for m in models)
META = ("all_results.json", "eval_results.json", "predict_results.json", "train_results.json", "trainer_state.json",
        "training_info.txt", "training_info_args.json", "config.json", "train.log", "predictions.csv", "training_log.jsonl")
def models_meta(dirs, dest):
    for d in dirs:
        if not os.path.exists(os.path.join(d, "all_results.json")): continue
        for n in META:
            if os.path.exists(os.path.join(d, n)):
                put(os.path.join(d, n), f"{dest}/{os.path.basename(d)}/{n.replace('predictions.csv', 'predictions_test.csv')}")
        ts = os.path.join(d, "checkpoint-1000", "trainer_state.json")
        if os.path.exists(ts): put(ts, f"{dest}/{os.path.basename(d)}/checkpoint-1000_trainer_state.json")
G = "experiments/gpu_queue"; OUT = "results/server_24dec"
A, B, C = (os.path.join(ROOT, r) for r in ("repo_A", "repo_B", "repo_C"))
EXP = {  # experiment folder: repo with its eval files, its evaluation folder, models, model dirs, queue logs
    "1_score_existing_models": (C, "experiments/verifier_retrain_sparse_errors/results",
        ["R0_seed13", "R1_seed42", "R2_seed13", "R2_seed42", "R2_seed7", "R3_seed42"], [], ["C"]),
    "7_single_part_training": (A, f"{G}/released_recipe/results", ["CI_seed42", "CN_seed42"],
        sorted(glob.glob(f"{A}/{G}/released_recipe/outputs/verifier_C[IN]_seed*")), ["D"]),
    "8_released_recipe_clean_seeds": (A, f"{G}/released_recipe/results", ["CJ_seed42", "CJ_seed13", "CJ_seed7"],
        sorted(glob.glob(f"{A}/{G}/released_recipe/outputs/verifier_CJ_seed*")), ["A", "D"]),
    "6_from_scratch_pairwise_token": (A, f"{G}/6_from_scratch_pairwise_token/results", ["CPWF_seed42"],
        sorted(glob.glob(f"{A}/{G}/6_from_scratch_pairwise_token/outputs/verifier_CPWF_seed*")), ["F"]),
    "2_ablation_generic_vs_morph": (os.path.join(ROOT, "repo_H"), f"{G}/2_ablation_generic_vs_morph/results", ["PA1_seed42", "PA2_seed42", "PA3_seed42"],
        sorted(glob.glob(f"{ROOT}/repo_H/{G}/2_ablation_generic_vs_morph/outputs/verifier_PA*_seed*")), ["H"]),
}
for exp, (repo, evdir, models, mdirs, queues) in EXP.items():
    out = f"{G}/{exp}/{OUT}"
    for n in ("acceptance_summary.md", "acceptance_results.csv", "retrain_v2_results.csv", "retrain_v2_summary.md"):
        if os.path.exists(f"{repo}/{evdir}/{n}"): put(f"{repo}/{evdir}/{n}", f"{out}/tables/{n}")
    for f in sorted(glob.glob(f"{repo}/{evdir}/scores/*")):
        if mine(os.path.basename(f), models + ["released_seed0"]): put(f, f"{out}/scores/{os.path.basename(f)}")
    for f in sorted(glob.glob(f"{repo}/paper/results/eval/*")):
        if os.path.isfile(f) and mine(os.path.basename(f), models): put(f, f"{out}/eval/{os.path.basename(f)}")
    models_meta(mdirs, f"{out}/models")
    for q in queues:
        for k in ("steps", "tmux"): put(f"{ROOT}/logs/{q}.{k}.log", f"{out}/logs/queue_{q}.{k}_log.txt")
    # the canonical places the evaluation scripts and the paper session use
    for n in ("acceptance_summary.md", "acceptance_results.csv", "retrain_v2_results.csv", "retrain_v2_summary.md"):
        if os.path.exists(f"{repo}/{evdir}/{n}"): put(f"{repo}/{evdir}/{n}", f"{evdir}/{n}")
    for f in sorted(glob.glob(f"{repo}/{evdir}/scores/*")):
        if mine(os.path.basename(f), models): put(f, f"{evdir}/scores/{os.path.basename(f)}")
    for f in sorted(glob.glob(f"{repo}/paper/results/eval/*")):
        if os.path.isfile(f) and mine(os.path.basename(f), models): put(f, f"paper/results/eval/{os.path.basename(f)}")
e6o = f"{A}/{G}/6_from_scratch_pairwise_token/outputs"; o6 = f"{G}/6_from_scratch_pairwise_token/{OUT}/training_logs"
for f in sorted(glob.glob(f"{e6o}/work_*/log.jsonl")): put(f, o6 + "/" + f.split("/")[-2].replace("work_", "") + ".jsonl")
for f in sorted(glob.glob(f"{e6o}/*.log")): put(f, f"{o6}/{os.path.basename(f)[:-4]}_log.txt")
e2o = f"{ROOT}/repo_H/{G}/2_ablation_generic_vs_morph/outputs"; o2 = f"{G}/2_ablation_generic_vs_morph/{OUT}/training_logs"
for f in sorted(glob.glob(f"{e2o}/work_*/log.jsonl")): put(f, o2 + "/" + f.split("/")[-2].replace("work_", "") + ".jsonl")
for f in sorted(glob.glob(f"{e2o}/*.log")): put(f, f"{o2}/{os.path.basename(f)[:-4]}_log.txt")
# experiment 4: PWF (its evaluation writes the shared verifier_retrain_sparse_errors tables, so only copies here)
e4 = f"{A}/{G}/4_pairwise_margin"; o4 = f"{G}/4_pairwise_margin/{OUT}"; ev4 = f"{A}/experiments/verifier_retrain_sparse_errors/results"
for n in ("acceptance_summary.md", "acceptance_results.csv", "retrain_v2_results.csv", "retrain_v2_summary.md"):
    if os.path.exists(f"{ev4}/{n}"): put(f"{ev4}/{n}", f"{o4}/tables/{n}")
for f in sorted(glob.glob(f"{ev4}/scores/*")):
    if mine(os.path.basename(f), ["PWF_seed42", "PWF_seed13", "released_seed0"]): put(f, f"{o4}/scores/{os.path.basename(f)}")
for f in sorted(glob.glob(f"{A}/paper/results/eval/*")):
    if os.path.isfile(f) and mine(os.path.basename(f), ["PWF_seed42", "PWF_seed13"]):
        put(f, f"{o4}/eval/{os.path.basename(f)}"); put(f, f"paper/results/eval/{os.path.basename(f)}")
models_meta(sorted(glob.glob(f"{e4}/outputs/verifier_PWF_seed*")), f"{o4}/models")
for f in sorted(glob.glob(f"{e4}/outputs/work_*/log.jsonl")): put(f, o4 + "/training_logs/" + f.split("/")[-2].replace("work_", "") + ".jsonl")
for f in sorted(glob.glob(f"{e4}/outputs/*.log")): put(f, f"{o4}/training_logs/{os.path.basename(f)[:-4]}_log.txt")
for k in ("steps", "tmux"): put(f"{ROOT}/logs/G.{k}.log", f"{o4}/logs/queue_G.{k}_log.txt")
# experiment 11: baselines on the real errors (repo_E)
e11 = f"{ROOT}/repo_E/{G}/11_baselines_on_real_errors/results/baselines"; o11 = f"{G}/11_baselines_on_real_errors/results/server_24dec"
for f in sorted(glob.glob(f"{e11}/*")):
    if os.path.isfile(f): put(f, f"{o11}/{os.path.basename(f)}")
for k in ("steps", "tmux"): put(f"{ROOT}/logs/I.{k}.log", f"{o11}/logs/queue_I.{k}_log.txt")
# experiment 9: everything of the 5-fold run
e9 = f"{B}/{G}/9_train_on_real_errors"; out = f"{G}/9_train_on_real_errors/results/server_5folds"
for f in sorted(glob.glob(f"{e9}/results/*")):
    if os.path.isfile(f): put(f, f"{out}/{os.path.basename(f)}")
models_meta(sorted(glob.glob(f"{e9}/outputs/verifier_*")), f"{out}/models")
for f in sorted(glob.glob(f"{e9}/outputs/work_*/log.jsonl")): put(f, f"{out}/training_logs/{f.split('/')[-2].replace('work_', '')}.jsonl")
for f in sorted(glob.glob(f"{e9}/outputs/*.log")): put(f, f"{out}/training_logs/{os.path.basename(f)[:-4]}_log.txt")
for q in ("B", "E", "F"):
    for k in ("steps", "tmux"): put(f"{ROOT}/logs/{q}.{k}.log", f"{out}/logs/queue_{q}.{k}_log.txt")
# experiment 6: the interrupted CPWF run (training curve only)
e6 = f"{A}/{G}/6_from_scratch_pairwise_token/outputs"; out = f"{G}/6_from_scratch_pairwise_token/results/server_24dec_interrupted"
if os.path.exists(f"{e6}/work_CPWF_seed42/log.jsonl"): put(f"{e6}/work_CPWF_seed42/log.jsonl", f"{out}/CPWF_seed42_training_curve.jsonl")
for f in glob.glob(f"{e6}/*.log"): put(f, f"{out}/{os.path.basename(f)[:-4]}_log.txt")
# runner, notes, all queue logs
runs = f"{G}/server_runs_23dec"
for f in sorted(glob.glob(f"{ROOT}/runner/*")): put(f, f"{runs}/runner/{os.path.basename(f)}")
put(f"{ROOT}/RUN_NOTES.md", f"{runs}/RUN_NOTES.md")
for f in sorted(glob.glob(f"{ROOT}/logs/*.log")):
    b = os.path.basename(f)
    if b.endswith((".steps.log", ".launcher.log")) or b.startswith(("validate_data", "build_", "smoke")):
        put(f, f"{runs}/logs/{b[:-4]}_log.txt")
# checks
bad = []; big = []
for p in glob.glob(f"{ST}/**/*", recursive=True):
    if not os.path.isfile(p): continue
    if os.path.getsize(p) > 20e6: big.append(p)
    t = open(p, encoding="utf-8", errors="ignore").read()
    if re.search(r"%s|<wandb-user>|<account>|auth\.ad\.bgu|\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b" % re.escape(USER), t): bad.append(("private", p))
    if re.search(r"[\u0590-\u05FF]{2,}(?:[\s,.:]+[\u0590-\u05FF\"'\-]+){5,}", t): bad.append(("hebrew text", p))
print("\n".join(f"{a}: {b}" for a, b in bad) or "checks: clean")
print("over 20 MB:", big or "none")
fs = [p for p in glob.glob(f"{ST}/**/*", recursive=True) if os.path.isfile(p)]
print("files", len(fs), "MB", round(sum(map(os.path.getsize, fs)) / 1e6, 1))
with tarfile.open(f"{ROOT}/export/all.tgz", "w:gz") as tf: tf.add(ST, arcname=".")
