# Post-training audit: does instruction tuning, reasoning training or quantization create Hebrew summary errors?

**Status:** done (pilot, full run, and independent verification of every correction), 2026-12-14. **In the paper** since 2026-12-17: Analysis paragraph "Origin of real errors",
Appendix "Do Post-Training or Quantization Cause the Errors?" (figures `fig_posttrain_explainer`, `fig_posttrain_audit`,
from `paper/figures_src/charts/make_posttrain_audit.py`) and a Limitations entry. Corrections were written by LLM helpers and then **independently re-checked by a second LLM reviewer** (see
§5a); a native-speaker spot check is still advisable before publication.

**Code, data and raw results:** `paper/results/eval/posttrain_audit/` (all paths below are relative to it).

**Background research:** `reports/Post training leads for MorphEvalHeb.md` (Lead 1) and its notes in
`research_notes/Post training leads for MorphEvalHeb/`.

---

## 1. Question

MorphEvalHeb detects errors that LLM summarizers make in Hebrew. Where do those errors come from? An LLM goes through
several stages: pretraining, sometimes extra Hebrew pretraining, then post-training (instruction/chat tuning, preference
optimization, reasoning training), and often quantization for deployment. **Does any of these stages make the model
prefer the erroneous form?**

The test trains nothing. It takes **real errors** that real summarizers made (from the project's confirmed-findings
catalogue) and asks each checkpoint which form it finds more probable at that exact spot: the correct one or the
erroneous one.

## 2. Method

For each real error we build a **minimal pair**:

- `err_sentence`: the sentence exactly as the summarizer wrote it.
- `correct_sentence`: the same sentence with only the erroneous word(s) fixed, at most 3 words, everything else
  identical.

Example (finding 370, written by Qwen3-14B, verb gender):
`...פעולה זו זכתה...` → `...על פעולה זו זכה...`.

Each checkpoint reads the article and the summary up to the error, then scores both versions of the sentence
(teacher forcing, no generation):

```
margin = log P(correct_sentence | context) − log P(err_sentence | context)
```

`margin > 0` means the model prefers the correct form; `margin ≤ 0` means it prefers the error.

**Contexts**

| Name | Form | Used for |
|---|---|---|
| `plain` | `מאמר:\n<article>\n\nסיכום:\n<summary up to the sentence>` | every checkpoint |
| `chat` | the model's own chat template with the user turn `סכם את המאמר הבא בעברית:\n\n<article>` (thinking disabled), and the assistant turn starting with the summary prefix | instruct and thinking models |

- **Article length:** truncated to 3,000 tokens.
- **What is scored:** only the sentence tokens. A space separator is added when a prefix exists.

**Length controls.** A correction that adds a word (for example `לא`) lowers the sentence log-probability by itself.
Three controls guard against this:
1. a per-token margin, `margin_per_tok = lp_c/ntok_c − lp_e/ntok_e`;
2. a subset of **equal-token-length pairs** (27 items);
3. sign tests on paired differences, which don't depend on the margin scale.

**Statistics.**
- **Paired over items:** for each stage A→B, the change `margin_B − margin_A` per item, tested with a two-sided exact
  sign test.
- **Flips:** counted in both directions, correct→wrong and wrong→correct.
- **Severity:** not used anywhere (project rule).

## 3. Models (all ≤ 4B, run locally on a Mac)

The design is a 2×2 plus extra stages. DictaLM-3.0-1.7B is Qwen3-1.7B-Base with continued Hebrew pretraining and the
**same tokenizer**, so comparing the two isolates Hebrew pretraining with the tokenization held fixed.

| Name in results | HF repo | Revision | What it adds |
|---|---|---|---|
| `qwen3-1.7b-base` | Qwen/Qwen3-1.7B-Base | ea980cb0 | general pretraining |
| `qwen3-1.7b` | Qwen/Qwen3-1.7B | 70d244cc | + Qwen post-training (chat) |
| `dicta3-1.7b-base` | dicta-il/DictaLM-3.0-1.7B-Base | b0bdc0d1 | + Hebrew continued pretraining |
| `dicta3-1.7b-instruct` | dicta-il/DictaLM-3.0-1.7B-Instruct | 5add44d6 | + Dicta SFT + DPO |
| `dicta3-1.7b-thinking` | dicta-il/DictaLM-3.0-1.7B-Thinking | 43e2fac2 | + reasoning training |
| `dicta3-instruct-mlx-bf16` | Instruct converted to MLX, bf16 | — | control for the framework switch |
| `dicta3-instruct-mlx-8bit` | MLX 8-bit (8.5 bits/weight) | — | 8-bit quantization |
| `dicta3-instruct-mlx-4bit` | MLX 4-bit, group size 64 (4.5 bits/weight) | — | 4-bit quantization |

**PyTorch models**
- **Stack:** torch 2.15.0 and transformers 4.53.3 in `~/.cache/morphevalheb_env`, on MPS at fp32.
- **Speed-up:** the LM head is applied only at target positions. This was verified to give identical numbers to the
  full forward pass.

**MLX models**
- **Stack:** mlx 0.32.5 and mlx-lm 0.32.2, in a separate venv.
- **Models:** quantized with `mlx_lm.convert`.
- **Parity check:** the MLX bf16 copy is compared against PyTorch fp32 (median |Δmargin| 0.12; 88/90 same sign
  plain, 90/90 chat). So the 8-bit and 4-bit differences reflect quantization, not the change of framework.

## 4. Data

**Source:** `paper/results/eval/all_models_all_findings_master.json` as of 2026-12-14: 503 confirmed findings across 14 models (findings 504–525 were added on 2026-12-17, after the audit was built).

**Pipeline**

| Step | Script / file | Output |
|---|---|---|
| Join each finding to its article and full model summary (the finder CSVs in `thesisdatasets/error_finder/`, located via the `source_file=` note), and locate the false claim inside the summary | `build_items.py` | `candidates.json`: **175** located findings (75 without a finder file, 275 whose claim text could not be found in the summary) |
| Pilot: 23 hand-written corrections | `make_pilot.py` | `pilot_items.json`, `pilot_corrections_for_review.csv` |
| Corrections for the remaining 152, written by 4 parallel LLM helpers under fixed rules (≤3 words, change only the error, `old` occurs once, skip if no local fix exists) | `batches/batch_{1..4}.json` → `batches/edits_{1..4}.json` | 71 edits, 81 skips (each with a reason) |
| Merge, validate, and flag weak edits | `merge_edits.py` | `items.json` (**94** items), `corrections_for_review.csv` |

**Fuzzy locating (2026-12-17, `fuzzy_locate.py`).** Exact matching missed findings whose quote is not verbatim
(leading/trailing "...", markdown bold, finder commentary around a quoted span, quote vs. gershayim). The fuzzy step scores
every summary sentence and adjacent-sentence pair by character-4-gram containment of the claim (and of each quoted span
inside it), accepting ≥ 0.6. DictaLM 2.0: 89 of the 91 previously unlocated findings are now located
(`fuzzy_candidates_DictaLM_20.json`, median containment 1.0; lowest accepted 0.61, all spot-checked correct). The other 2
(findings 145, 146) cannot be located because the saved summary is degenerate output (repeated prompt markers):
**these two catalog findings look invalid** and should be re-checked. **Corrections and verification for the 89 (2026-12-17, `merge_dicta2.py`, `batches_dicta2/`).** 3 writers (≤3-word
local edits, same rules as wave 1) → 31 edits (9 writer-flagged uncertain), 58 skips; then **3 reviewers each judged every
edit** (majority vote; wave 1 split the items among reviewers): 24 OK, 7 REJECT, 0 FIX; 26 of 31 unanimous. Verified set
(not rejected, not writer-flagged): **18** → `items_dicta2.json`.
**Catalog precision:** the writers called 40 of the 89 findings "not an error" (the model's sentence is faithful to the
article); the same 3 reviewers confirmed 37 (NOT_ERROR majority) and found 3 real errors that need more than a local fix
(80, 121, 153). So **≈ 37 of 89 (42%) of these historical-pool DictaLM 2.0 findings are false positives of the error
finder.** This includes finding 182 (`האופי` → `אופיו`), which the causal-tracing pilot used as case 10: all 3 reviewers
judged it NOT_ERROR (the summary's "his character" paraphrases the article's sarcastic "the character [you don't have]"),
so case 10's "confirmed" label must be withdrawn.

**Important data note.** The master JSON's `summary` field holds the finder's *explanation*, not the model's summary.
The model summary is the `generative_summary` column of the finder CSV.

**Flagged uncertain** (`uncertain=1`, excluded from the main analysis, so the analysis uses n = 90):

| Finding | Why flagged |
|---|---|
| 441 | assumes a gender the excerpt doesn't state |
| 45 | the edit contradicts the excerpt |
| one batch-3 edit (`קיבל את מלך` → `התקבל אצל המלך`) | not supported by the excerpt |
| one batch-3 edit (`להיעשות` → `להפעיל`) | over-reads the excerpt |

**Why 81 were skipped:** no edit of ≤3 words fixes them, typically invented content, whole-claim or stance
reversals, or cases where the excerpt doesn't give the correct form.

**The 94 items**

| Family | Items | | Source model | Items |
|---|---|---|---|---|
| root/binyan | 21 | | DictaLM 2.0 | 31 |
| other | 14 | | Qwen3-14B | 27 |
| construct state | 11 | | Gemma-3-12B | 15 |
| specificity shift | 8 | | gpt-oss-20B | 14 |
| verb gender | 6 | | GPT-3.5-Turbo | 7 |
| number | 5 | | | |
| verb tense | 4 | | | |
| noun gender | 4 | | | |
| preposition | 4 | | | |
| entity swaps | 12 | | | |
| connective | 2 | | | |
| pronoun | 2 | | | |
| negation | 1 | | | |

## 5. Raw data files

| File | Content |
|---|---|
| `candidates.json` | 175 findings with article, summary prefix, erroneous sentence, source excerpt |
| `items.json` | 94 scored minimal pairs (`finding_id`, `model`, `family`, `edit`, `err_sentence`, `correct_sentence`, `uncertain`, `source`) |
| `corrections_for_review.csv` | Excel-ready (UTF-8 BOM) review sheet with an empty "ok?" column for the native check |
| `scores.jsonl` | **Full run, 1,222 rows.** One row per model × item × context: `lp_correct`, `lp_error`, `margin`, `ntok_correct`, `ntok_error`, `margin_per_tok` |
| `pilot_scores.jsonl` | Pilot run, 23 items × the same 8 checkpoints (no token-count fields) |
| `audit_results.txt` | Full output of `analyze_audit.py` (the tables below) |
| `full_run.log`, `pilot_run.log` | Run logs with timings (≈6 min per checkpoint per context on MPS, ≈4 min on MLX) |
| `batches/edits_*.json` | Every helper edit and every skip with its reason |

**To reproduce**

```bash
cd paper/results/eval/posttrain_audit
~/.cache/morphevalheb_env/bin/python build_items.py
python3 merge_edits.py
~/.cache/morphevalheb_env/bin/python score_pairs.py items.json scores.jsonl          # 5 HF checkpoints
<mlx-venv>/bin/python -m mlx_lm convert --hf-path dicta-il/DictaLM-3.0-1.7B-Instruct -q --q-bits 4 --mlx-path <dir>
<mlx-venv>/bin/python score_pairs_mlx.py items.json scores.jsonl dicta3-instruct-mlx-4bit=<dir>,chat   # also bf16 and 8-bit
python3 analyze_audit.py
```

## 5a. Independent verification of the corrections

Three fresh reviewers (not the writers) judged all 94 corrections against the source excerpt: does the edit fix the
error, is it grammatical, does it change nothing else, and is the edited span really the error?
Verdicts are in `verify/verdicts_{1,2,3}.json` (applied by `apply_verification.py`); I then reviewed every flagged
item and agreed with all of them.

| Verdict | Items | Action |
|---|---|---|
| OK | 81 | kept |
| FIX | 7 (231, 253, 283, 331, 358, 373, 378) | correction reworded, re-scored on all 8 versions |
| REJECT | 6 (99, 109, 214, 244, 254, 432) | excluded: original sentence was not actually wrong, or the correction was |

Five of the six rejections were in the pilot corrections or the error labels themselves (e.g. #99 `הצהיר`/`אמר`
is not a factual error; #432's "source excerpt" is an annotator note). The 4 items the writers had flagged as
uncertain (45, 333, 376, 441) were all judged OK, but the main analysis still excludes them.

- **Main set ("verified"):** 84 items = 94 − 6 rejected − 4 writer-flagged.
- **Sensitivity set ("all_ok"):** 88 items = 94 − 6 rejected. `AUDIT_SET=all_ok python3 analyze_audit.py`.

The pre-verification run (90 items) is kept in `verify/scores_prefix.jsonl`; conclusions are the same except that the
Hebrew-pretraining effect became stronger (below).

## 6. Results (verified set, n = 84)

**Share of items where each checkpoint prefers the correct form** (`plain` context):

| Checkpoint | Prefers correct | Same, per-token margin | Median margin |
|---|---|---|---|
| Qwen3-1.7B Base | 49/84 | 51 | +2.08 |
| Qwen3-1.7B (chat) | 46/84 | 49 | +1.87 |
| DictaLM-3.0-1.7B Base | 58/84 | 61 | +3.80 |
| DictaLM-3.0-1.7B Instruct | 58/84 | 59 | +3.15 |
| DictaLM-3.0-1.7B Thinking | 55/84 | 60 | +3.93 |
| Instruct, MLX bf16 | 56/84 | 58 | +3.20 |
| Instruct, MLX 8-bit | 57/84 | 61 | +2.89 |
| Instruct, MLX 4-bit | 58/84 | 59 | +3.76 |

**Effect of each stage** (paired over 84 items, `plain` context; Holm over the 6 stage tests):

| Stage | Worse on | Sign test p | Holm p | Median Δ | Mean \|Δ\| | Equal-length subset worse on | Flips wrong→correct / correct→wrong |
|---|---|---|---|---|---|---|---|
| Hebrew continued pretraining (Qwen base → Dicta base) | 31/84 | **0.021** | 0.13 | +1.78 | 4.23 | 6/21 (p = 0.08) | **14 / 5** |
| Qwen post-training (base → chat) | 45/84 | 0.59 | 1 | −0.78 | 3.79 | 11/21 | 4 / 7 |
| Dicta instruction tuning (base → instruct) | 47/84 | 0.33 | 1 | −0.23 | 1.23 | 13/21 | 2 / 2 |
| Dicta reasoning training (instruct → thinking) | 38/84 | 0.45 | 1 | +0.07 | 0.92 | 10/21 | 1 / 4 |
| 8-bit quantization (MLX bf16 → 8-bit) | 48/84 | 0.23 | 1 | −0.05 | 0.28 | 11/21 | 1 / 0 |
| 4-bit quantization (MLX bf16 → 4-bit) | 42/84 | 1.00 | 1 | 0.00 | 2.03 | 13/21 | 2 / 0 |

- **Sensitivity set (n = 88):** same picture; Hebrew pretraining worse on 31/88, p = 0.007 (Holm ≈ 0.04), flips
  15 / 5; every other stage p ≥ 0.17.
- **`chat` context:** DictaLM Instruct 58/84, Qwen chat 43/84; 8-bit p = 0.59, 4-bit p = 0.91.
- **Parity:** MLX bf16 vs PyTorch fp32 same sign on 82/84 (plain) and 84/84 (chat).
- **Errors the base models already prefer:** DictaLM base 26/84, Qwen base 35/84, both 21/84.

**Per family** (share preferring correct, families with ≥5 items):

| Family | n | Qwen base | Qwen chat | Dicta base | Dicta instr. | Dicta think. | bf16 | 8-bit | 4-bit |
|---|---|---|---|---|---|---|---|---|---|
| root/binyan | 17 | .71 | .59 | .76 | .76 | .76 | .71 | .76 | .76 |
| other | 14 | .64 | .36 | .57 | .57 | .57 | .57 | .57 | .57 |
| construct state | 10 | .80 | .80 | 1.00 | 1.00 | .90 | 1.00 | 1.00 | 1.00 |
| specificity shift | 7 | .14 | .29 | .43 | .43 | .29 | .43 | .43 | .43 |
| verb gender | 6 | .33 | .33 | .83 | .67 | .67 | .67 | .67 | .67 |
| number | 5 | .60 | .60 | .60 | .60 | .60 | .60 | .60 | .60 |

**Figure:** `fig_posttrain_audit.pdf` (`make_figure.py`): (a) per-checkpoint share with 95% Wilson CI; (b) per stage,
share of items whose margin improves, with sign-test p and flips.

**Worked examples** (`plain` margins; all three passed verification)

**Finding 370:** Qwen3-14B, verb gender, `פעולה זו זכתה` → `על פעולה זו זכה`.

| Qwen base | Qwen chat | Dicta base | Dicta instruct | Dicta thinking | 4-bit |
|---|---|---|---|---|---|
| +2.43 | +4.97 | +2.27 | **−1.96** | −1.43 | −5.86 |

The one clean case of Dicta instruction tuning flipping a correct preference to the error; 4-bit deepens it.

**Finding 137:** DictaLM 2.0, noun gender, `כלבה יפהפייה ... לה` → `כלב יפהפה ... לו`.

| Qwen base | Qwen chat | Dicta base | Dicta instruct | Dicta thinking |
|---|---|---|---|---|
| +6.59 | +8.36 | **−0.55** | −1.87 | −2.21 |

Every Dicta checkpoint prefers the error: the reverse of the usual pattern, here Hebrew pretraining hurt.

**Finding 47:** GPT-3.5-Turbo, verb gender, `ותתקיימו` → `ויתקיימו`.

| Qwen base | Qwen chat | Dicta base | Dicta instruct | Dicta thinking |
|---|---|---|---|---|
| −2.90 | −3.92 | +1.71 | +2.44 | +2.89 |

Hebrew pretraining fixes it.

## 7. Main finding

> On real summary errors scored as minimal pairs, the preference for the erroneous form is **already present in the
> base model** (26/84 items for DictaLM base, 35/84 for Qwen base). **Neither instruction tuning, reasoning training,
> nor 8- or 4-bit quantization measurably changes it** (all p ≥ 0.23, flips balanced; 8-bit moves margins by only
> 0.3 nats on average). The one stage that helps is **Hebrew continued pretraining**: it fixes 14 errors and
> introduces 5 (p = 0.021; Holm 0.13 on the main set, ≈0.04 on the 88-item sensitivity set).

**Implication for the paper:**
- The errors are learned in pretraining and are reduced only by more in-language pretraining; post-training and
  quantization neither cause nor fix them.
- So they must be detected after generation, which motivates a dedicated metric such as MorphEvalHeb.

**Proposed wording:** "we find no evidence that post-training or quantization introduces these errors, while
Hebrew continued pretraining reduces them". The first half is a negative result, not a proof of absence.

## 8. Limitations

1. **Corrections are LLM-verified, not native-verified.** Written by LLM helpers and re-checked by an independent LLM
   reviewer (§5a); a native-speaker spot check is still advisable.
2. **Small and partly off-policy.** These are 1.7B models scored at positions where *other, larger* models made the
   error. The test measures whether a checkpoint is *susceptible* to the form, not how often it generates the error
   itself.
3. **Few items per family.** 84 items, 1–19 per family; no per-family test survives multiple-comparison correction.
4. **Selection bias.** Only errors fixable with a ≤3-word edit are included (94 of 175 located); invented content and
   whole-claim reversals aren't covered.
5. **Length.** Corrections that change length bias the raw margin. The per-token and equal-length analyses agree with
   the main one, but the equal-length subset is small (27).
6. **Only Dicta has separate stages.** Its instruct stage merges SFT and DPO; no public checkpoint separates them.
7. **Quantization tested on MLX only.** Group-wise affine quantization; GPTQ/AWQ not tested.

## 9. Relevant papers

**Directly motivating**
- **MultiBLiMP** (Jumelet et al., 2025, arXiv 2504.02768). Multilingual grammatical minimal pairs including Hebrew;
  reports that instruction tuning *lowers* agreement accuracy (e.g. Gemma-3 Hebrew 90.7 base → 84.1 instruct at 27B).
  Our result on real summary errors does **not** reproduce that drop for DictaLM/Qwen 1.7B.
- **Ukrainian base vs. instruct grammaticality** (arXiv 2611.34016). Five of six base/instruct pairs lost minimal-pair
  accuracy.
- **Marchisio et al., 2024, "How does quantization affect multilingual LLMs?"** (arXiv 2407.03211). Non-Latin scripts
  lose most under quantization. We see no systematic 4-bit harm here, only added noise.
- **DictaLM 3.0** (arXiv 2602.02104). Hebrew continued pretraining of Qwen3-1.7B with the same tokenizer; SFT + DPO
  for instruct.

**Method precedents**
- **BLiMP** (Warstadt et al., 2020): minimal-pair log-probability comparison.
- **Hebrew minimal-pair benchmarks** already cited in the paper.
- **Razin et al.** (arXiv 2410.08847): likelihood displacement in DPO on near-identical pairs. Relevant if this is
  extended to training on the same pairs.

**Related post-training for faithfulness** (context for a Related-Work paragraph)
- RLEF (arXiv 2306.00186)
- TrueBrief (arXiv 2601.04212)
- Fine-Grained RLHF (arXiv 2306.01693)
- Chat vector (arXiv 2310.04799)
- Alignment-tax weight averaging (arXiv 2309.06256)

Full list with claims and reading depth: `reports/Post training leads for MorphEvalHeb.md`.

## 10. Next steps

1. Optional native-speaker spot check of `corrections_for_review.csv`, then re-run `analyze_audit.py`. Scores don't need
   recomputing unless corrections change; changed items can be re-scored by deleting their rows from `scores.jsonl`
   (the scorers resume by `(model, finding_id, ctx)`).
2. Optionally, an on-policy check on larger checkpoints of the model families that produced the errors (Qwen3-4B
   base vs. instruct fits the 4B limit).
3. If the paper uses it: one Analysis/appendix paragraph plus the stage table above.
