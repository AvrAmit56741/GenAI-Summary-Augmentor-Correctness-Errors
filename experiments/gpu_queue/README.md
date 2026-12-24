# GPU queue: the twelve server experiments (written 23 Dec 2026)

Twelve experiments that need a GPU. 1 to 8 train on injected errors; 9 to 12 are aimed at the real LLM errors. Each folder has a README (goal, gap closed,
data, models, design, requirements, command, expected results, how to read the outcome) and a `run.sh`.

| # | Folder | Trains? | GPU time | Ready |
|---|---|---|---|---|
| 1 | `1_score_existing_models` | no | about 1 hour per model, 6 models | yes |
| 2 | `2_ablation_generic_vs_morph` | 9 runs | 3 to 4 hours each | yes |
| 3 | `3_retrain_balanced_errors` | 4 runs | about 4 hours each | yes |
| 4 | `4_pairwise_margin` | 3 runs | about 6 hours each | yes; start after the Mac pilot is read |
| 5 | `5_token_level_supervision` | 6 runs | about 6 hours each | yes; code smoke-tested on four pairs only |
| 6 | `6_from_scratch_pairwise_token` | 12 runs (4 arms, 3 seeds) | about 6 hours each | yes; rehearsed at tiny size; local learning gate in `VALIDATION.md` |
| 7 | `7_single_part_training` | 4 runs | about 5 hours each (Hebrew-article arm), 1 hour (translated arm) | yes; rehearsed at tiny size |
| 8 | `8_released_recipe_clean_seeds` | 3 runs | about 2.5 hours each | yes; rehearsed at tiny size |
| 9 | `9_train_on_real_errors` | 11 short runs (5 folds x 2 arms + 1 control) | about 1 hour each | yes; rehearsed at tiny size; one fold running on the Mac |
| 10 | `10_sentence_level_verifier` | 11 short runs (5 folds x 2 arms + 1 control) | about 1 hour each; evaluation 2 to 4 hours per arm | yes; rehearsed at tiny size |
| 11 | `11_baselines_on_real_errors` | 1 short run (summary-only encoder); the rest is scoring | about 5 GPU-hours in all | yes; rehearsed at tiny size |
| 12 | `12_llm_verifier` | 6 runs (5 folds + 1 control), low-rank adapters on a Hebrew LLM | 1.5 to 3 hours each (estimate) | yes; rehearsed at tiny size; needs `peft` |
| 13 | `13_source_dependent_sentence_verifier` | short runs: one sentence with retrieved evidence, four-row training | minutes per run on short inputs | first result on the Mac (24 Dec); not yet prepared for the server |

Experiments 6 to 8 train from the base encoder and were added after the user confirmed that full retraining is
possible. 6 is the cleanest test of the paper's main claim (contrastive objective, three epochs, no released verifier
in the starting point, no evaluation article in the training data). 8 gives the headline numbers on clean data with
three seeds and is the control of 7, which tests whether joint training on the two data sources caused the verifier
to ignore the article on Injected. 7 and 8 share the launcher, settings and result tables in `released_recipe/`.
Experiment 9 is the only one that trains on real LLM errors (88 pairs of a real error and its correction, five folds
by article); it has its own evaluation script. It is cheap and can run first.
Experiment 4 has a new arm `PWF` (one more faithful summary per step), because its pilot raised false alarms.

**What the runs that succeeded say (read before choosing an order).** Every run that learned sparse errors used the
pairwise loss and started from a model that already had the dense skill. Cross-entropy from the base encoder on
sparse errors has not learned the edit in any run so far (first-design ablation, R3; R1 and R2 unknown until
experiment 1). So the best-supported runs are: experiment 9, `PWF` of experiment 4, `CPWF` of experiment 6 and the
pairwise arms `PA1` to `PA3` of experiment 2. Experiment 3 and the cross-entropy arms of experiment 2 have the lowest
chance and are gated by a first stage.

Suggested order with several GPUs (older note, superseded by the paragraph above where they differ): experiment 1, stage 1 of experiment 3, `CJ` seed 42 (experiment 8) and `SPW` seed 42
(experiment 6) at once; then the rest of 8 and 7 (short runs), stage 1 of 2, and the other arms of 6, 4 and 5.

Experiment 1 and stage 1 of experiment 3 can start at once. Stage 1 of experiment 2 follows stage 1 of experiment 3.
Before anything: `python validate_data.py` must end with `total FAIL lines: 0` on the server's copy of the data. Every model is scored by the same evaluation
(`experiments/verifier_retrain_sparse_errors/evaluate/run_evaluation.sh`): held-out pairs with one to four errors,
the benchmark, the edit curve, the two-source test, article dependence and the 333 real erroneous summaries.

That evaluation now also scores the 88 corrected real-error pairs (added 23 Dec, late): two rows in the acceptance
table, "erroneous summary scored below its correction". For the released verifier's value run
`python paper/results/eval/exp_acceptance_tests.py` once with no `VERIFIER_MODEL`. First reading, the pairwise pilot
of experiment 4 (injected pairs only): 5.7% of the 88 pairs by more than 0.05, 56.8% by any margin (chance 50%); it
flags 23.9% of the erroneous summaries and 22.7% of their corrections. So the pilot's higher flag rate on real
summaries is not tied to the error.

**Experiments 9 to 12: the real errors.** All four use the same 88 pairs, the same five folds by article and the same
result table (`9_train_on_real_errors/evaluate_real_cv.py`), so their numbers sit side by side.

| # | What changes against the released verifier | Question |
|---|---|---|
| 9 | training data: real pairs added | was the encoder only never shown such errors? |
| 10 | unit: one sentence at a time, lowest sentence score | is the error lost in a whole-summary score? |
| 11 | nothing trained on real errors: Hebrew NLI baselines, open LLM judges, a summary-only encoder | what do simpler or untrained models reach on the same table? |
| 12 | model: a Hebrew LLM with adapters | is the encoder the limit? |

Shared code: `common/sentences.py` (sentence splitting, the changed sentence of a pair), `common/llm_verifier.py`
(the LLM as a two-class scorer). Library versions: transformers 4.x for everything; under 5.27 the NeoDictaBERT
models returned NaN (see `12_llm_verifier/README.md`).

Ideas not built: errors written by an LLM into stored LLM summaries (training data in the target style); more real
pairs from the 81 recorded errors that have no verified correction.

After the runs, send back for each experiment the folder named under "What to send back" in its README.
