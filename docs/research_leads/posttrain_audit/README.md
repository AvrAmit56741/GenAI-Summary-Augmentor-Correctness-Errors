# Post-training audit: does instruction tuning, reasoning training or quantization create Hebrew summary errors?

**Status:** done (pilot and full run), 2026-12-14. Not yet in the paper. All corrections are machine-written and
**still await a native-speaker check** (`corrections_for_review.csv`), so every number below is provisional.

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

**Source:** `paper/results/eval/all_models_all_findings_master.json`, 525 confirmed findings across 14 models.

**Pipeline**

| Step | Script / file | Output |
|---|---|---|
| Join each finding to its article and full model summary (the finder CSVs in `thesisdatasets/error_finder/`, located via the `source_file=` note), and locate the false claim inside the summary | `build_items.py` | `candidates.json`: **175** located findings (75 without a finder file, 275 whose claim text could not be found in the summary) |
| Pilot: 23 hand-written corrections | `make_pilot.py` | `pilot_items.json`, `pilot_corrections_for_review.csv` |
| Corrections for the remaining 152, written by 4 parallel LLM helpers under fixed rules (≤3 words, change only the error, `old` occurs once, skip if no local fix exists) | `batches/batch_{1..4}.json` → `batches/edits_{1..4}.json` | 71 edits, 81 skips (each with a reason) |
| Merge, validate, and flag weak edits | `merge_edits.py` | `items.json` (**94** items), `corrections_for_review.csv` |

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

## 6. Results (n = 90, uncertain items excluded)

**Share of items where each checkpoint prefers the correct form** (`plain` context):

| Checkpoint | Prefers correct | Same, per-token margin | Median margin |
|---|---|---|---|
| Qwen3-1.7B Base | 53/90 | 55 | +2.53 |
| Qwen3-1.7B (chat) | 47/90 | 50 | +1.13 |
| DictaLM-3.0-1.7B Base | 61/90 | 63 | +3.61 |
| DictaLM-3.0-1.7B Instruct | 61/90 | 62 | +3.15 |
| DictaLM-3.0-1.7B Thinking | 58/90 | 63 | +3.58 |
| Instruct, MLX bf16 | 59/90 | 61 | +3.08 |
| Instruct, MLX 8-bit | 60/90 | 64 | +2.89 |
| Instruct, MLX 4-bit | 61/90 | 63 | +3.86 |

**Effect of each stage** (paired over 90 items, `plain` context):

| Stage | Worse on | Sign test p | Median Δ | Mean \|Δ\| | Equal-length subset worse on | Flips correct→wrong / wrong→correct |
|---|---|---|---|---|---|---|
| Hebrew continued pretraining (Qwen base → Dicta base) | 36/90 | 0.073 | +1.34 | 4.20 | 9/27 (p = 0.12) | 6 / **14** |
| Qwen post-training (base → chat) | 48/90 | 0.60 | −0.77 | 3.72 | 14/27 (p = 1.0) | 9 / 3 |
| Dicta instruction tuning (base → instruct) | 50/90 | 0.34 | −0.20 | 1.26 | 17/27 (p = 0.25) | 2 / 2 |
| Dicta reasoning training (instruct → thinking) | 40/90 | 0.34 | +0.09 | 0.87 | 13/27 (p = 1.0) | 4 / 1 |
| 8-bit quantization (MLX bf16 → 8-bit) | 48/90 | 0.60 | −0.03 | 0.30 | 14/27 (p = 1.0) | 0 / 1 |
| 4-bit quantization (MLX bf16 → 4-bit) | 47/90 | 0.75 | −0.26 | 2.01 | 16/27 (p = 0.44) | 0 / 2 |

The `chat` context gives the same picture:
- **DictaLM Instruct:** 61/90 correct.
- **Qwen3-1.7B chat:** 45/90.
- **8-bit:** p = 0.60, 0 correct→wrong flips.
- **4-bit:** p = 0.75, 3 correct→wrong and 2 wrong→correct flips.

**Errors the base models already prefer**
- DictaLM base prefers the error in 29/90 items; Qwen base in 37/90.
- Both base models prefer the error in **23/90** items.

**Per family** (share preferring correct, families with ≥4 items; columns in table order above):

| Family | n | Qwen base | Qwen chat | Dicta base | Dicta instr. | Dicta think. | bf16 | 8-bit | 4-bit |
|---|---|---|---|---|---|---|---|---|---|
| root/binyan | 19 | .74 | .63 | .79 | .79 | .79 | .74 | .79 | .79 |
| other | 14 | .57 | .29 | .50 | .50 | .50 | .50 | .50 | .50 |
| construct state | 11 | .73 | .73 | .91 | .91 | .82 | .91 | .91 | .91 |
| specificity shift | 8 | .12 | .25 | .38 | .38 | .25 | .38 | .38 | .38 |
| verb gender | 6 | .50 | .33 | 1.00 | .83 | .83 | .83 | .83 | .83 |
| number | 5 | .60 | .60 | .60 | .60 | .60 | .60 | .60 | .60 |
| verb tense | 4 | .50 | .50 | .50 | .50 | .50 | .50 | .50 | .50 |
| entity organization | 4 | .50 | .50 | .25 | .25 | .25 | .25 | .25 | .25 |

**Worked examples** (`plain` margins)

**Finding 370:** Qwen3-14B, verb gender, `פעולה זו זכתה` → `על פעולה זו זכה`.

| Qwen base | Qwen chat | Dicta base | Dicta instruct | Dicta thinking | 4-bit |
|---|---|---|---|---|---|
| +2.43 | +4.97 | +2.27 | **−1.96** | −1.43 | −5.86 |

The one clean case of Dicta instruction tuning flipping a correct preference to the error; 4-bit deepens it.

**Finding 137:** DictaLM 2.0, noun gender, `כלבה יפהפייה ... לה` → `כלב יפהפה ... לו`.

| Qwen base | Qwen chat | Dicta base | Dicta instruct | Dicta thinking |
|---|---|---|---|---|
| +6.59 | +8.36 | **−0.55** | −1.87 | −2.21 |

Every Dicta checkpoint prefers the error. This is the reverse of the usual pattern: here Hebrew pretraining hurt.

**Finding 47:** GPT-3.5-Turbo, verb gender, `ותתקיימו` → `ויתקיימו`.

| Qwen base | Qwen chat | Dicta base | Dicta instruct | Dicta thinking |
|---|---|---|---|---|
| −2.90 | −3.92 | +1.71 | +2.44 | +2.89 |

Hebrew pretraining fixes it.

## 7. Main finding

> On real summary errors scored as minimal pairs, the preference for the erroneous form is **already present in the
> base model** (about a third of items: 29/90 for DictaLM base, 37/90 for Qwen base). **Neither instruction tuning,
> reasoning training, nor 8- or 4-bit quantization measurably changes it** (all p ≥ 0.34, flips balanced in both
> directions; 8-bit changes margins by only 0.3 nats on average). The only stage that tends to help is **Hebrew
> continued pretraining** (14 fixed vs. 6 introduced, p = 0.07).

**Implication for the paper:**
- The errors are learned in pretraining, so lightweight post-training, choosing the chat model, or avoiding
  quantization won't remove them.
- So they must be detected after generation, which motivates a dedicated metric such as MorphEvalHeb.

**Proposed wording** (a short analysis paragraph or appendix):
"we find no evidence that post-training or quantization introduces these errors".
It is a negative result, not a positive claim.

## 8. Limitations

1. **Corrections are unverified.** LLM-written; native-speaker review pending (`corrections_for_review.csv`).
2. **Small and partly off-policy.** These are 1.7B models scored at positions where *other, larger* models made the
   error. The test measures whether a checkpoint is *susceptible* to the form, not how often it generates the error
   itself.
3. **Few items per family.** 90 items, 1–19 per family; no per-family test survives multiple-comparison correction.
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

1. Native-speaker check of `corrections_for_review.csv`, then re-run `analyze_audit.py`. Scores don't need
   recomputing unless corrections change; changed items can be re-scored by deleting their rows from `scores.jsonl`
   (the scorers resume by `(model, finding_id, ctx)`).
2. Optionally, an on-policy check on larger checkpoints of the model families that produced the errors (Qwen3-4B
   base vs. instruct fits the 4B limit).
3. If the paper uses it: one Analysis/appendix paragraph plus the stage table above.
