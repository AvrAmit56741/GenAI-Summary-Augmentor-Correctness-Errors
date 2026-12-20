# Root-cause battery: pre-registration (v1, 2026-12-17, written before any battery result)

Scope of v1: the 28 verified DictaLM 2.0 errors from the post-training audit
(`paper/results/eval/posttrain_audit/items.json`, verdict ≠ REJECT, not uncertain), scored on
**DictaLM 2.0-Instruct itself** (`dicta-il/dictalm2.0-instruct`, bf16, PyTorch MPS), with the
**original generation prompt** (`summary_augmentation/summary_generator_open_llm.py::summary_dicta`,
chat template, full article, no truncation).

## Unit of measurement
**Divergence-token margin** `d` (nats): tokenize the context + correct continuation and context +
erroneous continuation; at the first token where they differ,
`d = log P(correct token) − log P(error token)`. Positive = model prefers the correct form.
Secondary: whole-sentence margin (sum of log-probs), as in the audit.

## Measurements
| Code | What | How |
|---|---|---|
| M1 | `d_full` | article + summary prefix (the real generation context) |
| M2 | `d_noart` | same prompt with an empty article, same summary prefix |
| Δ | context effect | `d_full − d_noart` (how far the article moves the model toward correct) |
| M3 | source attribution | 64 random masks keeping each source unit with p=0.5; units = article sentences + summary-prefix sentences (the sentence containing the error is always kept); Lasso (α chosen by 5-fold CV) of `d` on the mask; weight `w_u` = change in `d` from including unit u |
| M4 | position/length | article length (tokens); relative position of the evidence sentence (article sentence with the highest character-4-gram overlap with `source_claim`) |
| M5 | form cost | tokens of the erroneous vs corrected edit span (DictaLM 2.0 tokenizer) |
| M6 | logit lens | `d` at every layer (final norm + LM head on the residual stream at the divergence position); first layer after which the sign never changes |
| M7 | reproduction | 20 samples of the continuation from the real context with the original settings (T=0.2, top-p 0.9); share containing the error form vs the corrected form |

## Cause labels (rules frozen here; thresholds in nats)
An item can get several labels.
- **NEAR-TIE**: `|d_full| < 0.5` (the error is a near coin-flip at the decision point).
- **C2 prior**: `d_noart < −0.5` (without the article the model prefers the error).
- **C1 article under-used**: `Δ < 0.5` (the article moves the model toward correct by less than 0.5).
- **C3 misleading source**: some article unit other than the evidence sentence has `w_u < −0.5`
  (including it pushes toward the error).
- **C7 self-conditioning**: some summary-prefix unit has `w_u < −0.5`.
- **C5 form cost**: the corrected edit span needs more tokens than the erroneous one.
- **C4 position** is tested only at population level (relative position and length as covariates).
- **Not reproduced**: M7 error rate = 0/20 (report the Wilson upper bound, not "spurious").

## Population-level tests (exploratory at n=28; confirmatory once the set grows)
- Share of items with each label, Wilson 95% CIs.
- Sign test: is `d_noart < 0` more often than chance (prior favours the error)?
- Wilcoxon on Δ (does the article move the model toward correct at all?).
- Spearman of `d_full` with article length and evidence position.

## Known limits of v1
- Unit removal in M3 deletes text (out of distribution); in-distribution swaps come in v2.
- Logit lens, not tuned lens, in v1; early/mid-layer values are not interpreted.
- Precision: bf16 here vs the original run's settings; the audit found precision changes little.

---

# v2 amendment (2026-12-17), written after stopping v1 at 16/46 items

**Why v1 was stopped (problems found in its own outputs, not in its conclusions):**
1. M3 rebuilt the article by joining split sentences, which changed whitespace; for 6/16 items the all-sentences
   rebuild did not reproduce `d_full` (2 sign flips: #164 −0.01→+0.25, #96 −0.86→+0.10). Attribution was computed on
   a different text.
2. The evidence sentence was chosen by 4-gram overlap with `source_claim`, often weak (0.31–0.50); #87's
   "misleading" sentence was the evidence itself.
3. `d_full < 0` is true by selection (these are errors the model made): it is not a finding.
4. No control positions, so no label share had a baseline.
5. C1 (`Δ < 0.5`) also fired when the article actively pushed toward the error (a different cause).
v1 partial output kept as `results_dictalm2_v1_partial.jsonl` and is not analysed further.

**v2 changes**
- **M3 ablation on the original string:** sentence *spans* of the original article (and summary prefix) are removed
  in place; keeping all spans reproduces the exact original text. Check: `|d_rebuilt − d_full| < 0.05`, else the item is
  flagged and its attribution is not used.
- **Support and error-carrier units by the edit, not by overlap:** diff words = words of the corrected span not in the
  erroneous span (and vice versa, length ≥ 2). *Support units* = article sentences containing a corrected diff word;
  *error-carrier units* = article sentences containing an erroneous diff word. If no corrected diff word occurs in the
  article, fall back to the `source_claim` overlap sentence only if overlap ≥ 0.7, else "no support unit found".
- **Item check:** `error_form_in_article` = an erroneous diff word occurs in a support unit (possible bad item, e.g. #68);
  such items are reported separately.
- **Controls:** 2 control positions per item: words of the summary prefix that the model wrote and that also occur in
  the article (copied content words), seeded random choice. For a control, "chosen" = the model's token, "alternative"
  = the top-ranked other token in the full context. `d = log P(chosen) − log P(alternative)` for controls, and
  `d = log P(correct) − log P(error)` for errors, so in both cases negative `d` means "prefers the wrong/alternative
  token". Same M1/M2/M3 measurements on controls (M3 over article units only, 32 masks).
- **Labels (v2):**
  - C1 article barely moves the choice: `|Δ| < 0.5`.
  - C3a article pushes toward the error overall: `Δ < −0.5`.
  - C3b a specific non-support article unit pushes toward the error: `w_u < −0.5` (sub-flag: the unit is an
    error-carrier, i.e. the wrong word is copied from elsewhere in the article).
  - C2, C5, C7, NEAR-TIE, not-reproduced: unchanged.
- **Primary comparisons (errors vs controls):** share with C2, C3a, C3b; median `d_noart`; median `Δ`
  (Fisher / Mann–Whitney, article-clustered). Shares of errors alone are descriptive only.
- Masks: 48 for errors, 32 for controls.

## v2b amendment (2026-12-18): fair controls, written before the run

**Why.** In v2 the controls were words the model copied from the article, and the "alternative" was any top-ranked
token, usually not in the article. The article therefore favoured the control word by construction, which biases the
C3a comparison (errors 59% vs controls 15%) in favour of the effect. The prior comparison (C2) was not affected.

**Fair control (`controls_fair.py`).** A position in the summary prefix where:
- the model wrote a whole Hebrew word of 3+ letters that also occurs in the article, starting a new token-word;
- a *different* article word of 3+ letters is a real rival there: its first token is among the model's 20
  highest-ranked word-initial tokens (with the article).

The alternative is the rival with the highest full-word log-probability among the 4 best-ranked rivals. As for the
errors, `d` is taken at the first token where the chosen and the alternative word differ. So both the
"correct" form and the competing form occur in the article, as for errors whose wrong form is in the article.
Up to 3 controls per item, seeded random choice. Same M1, M2 and M3 measurements (32 masks); the support units contain
the chosen word, and the carrier units contain the alternative word. A secondary flag `related_form` marks rivals that
share a 3-letter substring with the chosen word (closer to a morphological competitor).

**Analysis.** The errors are the same 34 v2 errors (their measurements are reused, not re-run). The same five primary
comparisons and two medians as v2, against the fair controls instead of the v2 controls. The secondary comparisons
are against the `related_form` controls only, and against errors whose wrong form appears in the article.
If the C3a gap shrinks to non-significance with fair controls, conclusion 3 of `RESULTS_v2_dictalm2.md` is withdrawn.

## v2c amendment (2026-12-18): prior-matched comparison dropped, per-error breakdown instead

**Prior-matched comparison: not identifying, dropped.** The plan was to pair each error with fair controls whose
d_noart is within 1.0 and compare Δ. This was checked on the data before any interpretation. Errors have d_full < 0
and controls d_full > 0. Since Δ = d_full − d_noart, a matched pair must satisfy Δ_error < Δ_control + 1.
It came out 385/394 pairs, with 0 violations of that bound. The result is fixed by arithmetic, so it is not reported as
evidence. The same selection affects the v2 and v2b Δ comparisons, so their size is not interpreted as an effect size.

**Replacement (post hoc, labelled as such): per-error breakdown by its own intervention** (`decompose_v2c.py`).
Each error is classified by its prior (d_noart) and the article's effect (Δ), with the same 0.5 threshold as the
labels. A: prior right (d_noart > 0.5), the article flips it to the wrong form. B: prior wrong and the article makes it
worse (Δ < −0.5). C: prior wrong, the article has no effect. D: prior wrong, the article helps but not enough (Δ > 0.5).
E: prior undecided. Each class is a statement about what removing the article does to that error, and needs no
control group. No significance tests are attached; morphological vs entity counts are descriptive.

## v3 amendment (2026-12-19): repair test, context-aware decoding by cause class. Written before the full run.

**Question.** Does the v2c breakdown predict which repair works? If it does, it is more than a description.

**Repair.** Context-aware decoding (CAD, Shi et al. 2024):
log p_cad = (1+a)·log p(·|article, prefix) − a·log p(·|no article, prefix), renormalised. It is followed by the
original sampling (T=0.2, top-p 0.9), with a ∈ {0, 0.5, 1}; a=0 is ordinary sampling. The script is `cad_repair.py`.

**Main measure.** 20 samples per setting, starting at the decision point: the summary prefix plus the tokens shared by
the correct and the erroneous continuation. Each sample is scored by its first generated token: the error's token,
the correct form's token, or other. This is the same decision that d measures. Secondary: 20 free samples from the
summary prefix (a=0 and a=1), scored by text. For class A only, a further 20 decision-point samples at a=0 are drawn
with the strongest misleading article sentence removed (the top non-support unit with w < −0.5).

**Predictions** (by the v2c class; the 34 non-suspect errors):
- P1, class D (the article pushes the right way): CAD lowers the error count. Summed over D items, errors at a=1 are
  fewer than at a=0, and most D items with any error at a=0 improve.
- P2, classes A and B (the article pushes the wrong way): CAD does not lower the error count (equal or higher).
- P3, class A: removing the misleading sentence lowers the error count.
- P4, collateral damage: on the 91 fair controls, the share whose decision flips to the rival under CAD
  (d_full + a·Δ < 0) stays at or below 5% for a=1. This is computed from the stored values at the decision token only.

**Tests.** Per class, a Wilcoxon signed-rank test on per-item error counts (a=0 vs a=1), plus summed counts. Classes
are small (A 6, B 10, D 11), so only large effects can be detected; a non-significant result is reported as "not
detected". Class C (2) and class E (5) are reported descriptively. Teacher-forced d at the decision token under CAD
equals d_full + a·Δ by construction. It is reported as arithmetic, not as evidence.

## v2.1 amendment (2026-12-19): tokenization fix; all error measurements re-run

**Bug.** The error contexts were built as `ids(prefix) + ids(" " + sentence)`. DictaLM 2.0's SentencePiece
tokenizer adds a leading space to each piece, so this inserted a spurious standalone `▁` token (a double space) before
the sentence. It affected 30 of the 34 analysed errors: `▁ 5 . ▁ ▁המס…` instead of `▁ 5 . ▁המס…`. Every error
measurement was taken after a token the model never wrote: d_full, d_noart, Δ, attribution, the lens, the v2c classes,
and the CAD decision point. It was found because item #125 never produced either form at the decision point.

**Not affected.** The fair controls and the v2 controls (scored inside the model's own token sequence); the
reproduction samples (drawn from the natural prefix); the post-training audit in the paper (Qwen3 byte-level BPE:
0 of 188 sentence pairs change between separate and joint tokenization).

**Fix.** The prefix and the sentence are tokenized jointly; the context is everything before the first token where the
correct and erroneous versions differ (`battery_v2.decision`). The same applies to the prefix ablations and to
`cad_repair.py`. The old outputs are kept with a `_spacebug` suffix and are not analysed. All analyses, thresholds and
the v3 predictions are unchanged, and the v2c classes are recomputed from the re-run.
