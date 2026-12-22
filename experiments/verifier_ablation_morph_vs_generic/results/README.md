# Result format

Nothing here yet: no model has been trained. `../evaluate/run_evaluation.sh` writes:

**`scores/sparse_eval_ablation_<run>_seed<seed>.jsonl`**: one line per row of `eval_sparse_heldout.csv`:
`{"row": <row index>, "p": <P(faithful)>}`.

**`scores/sparse_eval_ablation_<run>_seed<seed>_by_family.csv`**: per error family:
`set, family, n, articles, flagged_5fa, ci_lo, ci_hi, flagged_05, auc`.

**`ablation_results.csv`**: one line per run and seed.

| Column | Meaning |
|---|---|
| `run`, `seed` | A1, A2, A3, A2b, A1b; training seed |
| `threshold` | P(faithful) below which a summary is flagged; gives 5% false alarms on the faithful summaries |
| `hebrew_specific` | flagged rate, one corrupted claim, Hebrew-specific family (primary) |
| `hebrew_specific_no_construct` | the same without construct state |
| `generic` | flagged rate, one corrupted claim, generic family other than negation |
| `negation` | flagged rate, one corrupted claim, sentence negation |
| `single_all`, `k2`, `k3` | flagged rate with one, two, three corrupted claims |
| `n_<measure>` | number of summaries behind each rate |
| `auc_<group>` | AUC of the faithful summaries against that group (threshold-free), for every group above |
| `flagged_at_0.5_single` | flagged rate at the fixed threshold 0.5 |

**`ablation_summary.md`**: per run, AUC and flagged rate for every group with 95% intervals, and the planned
comparisons on both measures. The file has 118 faithful summaries, so the 5% threshold rests on about six of them;
every interval resamples articles and sets the threshold again in each resample, and the AUC needs no threshold.
On simulated scores the flagged-rate intervals were about ±0.10 wide and the AUC intervals about ±0.04.

Planned comparisons:

| Comparison | Measure | Tests |
|---|---|---|
| A2 minus A1 | `hebrew_specific` | H1 |
| A2 minus A1 | `generic` | H2 (expected negative) |
| A3 minus A1 | `hebrew_specific` | H3 |
| A3 minus A2 | `generic` | H3 |
| A3 minus A1 | `single_all` | overall |
| A2b minus A1b | `hebrew_specific_no_construct` | sensitivity |

**`scores/ablation_bench_<run>_seed<seed>.txt`** (only with `BENCH=1`): AUC, balanced accuracy and Kendall's tau on
the benchmark, beside the released verifier.
