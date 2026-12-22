# Root-cause battery v2: DictaLM 2.0 results (2026-12-18)

> **Updated 2026-12-22.** The section "Current results (v2.1)" below is the valid result. Everything after the
> heading "Earlier text (v2, tokenization bug)" was measured with a spurious space token before the error sentence in
> 30 of 34 errors (`PREREGISTRATION.md`, "v2.1 amendment") and is kept only for the record. Controls and reproduction
> rates were not affected by the bug.

## Current results (v2.1, joint tokenization, re-run complete)

Run: 46/46 items, 0 failures, every ablation-rebuild check passed, tokenization `joint-v2.1`
(`results_v2_dictalm2.jsonl`). 34 errors analysed (12 suspect items set aside, as before). Printouts:
`analysis_v2_dictalm2.txt`, `analysis_v2b_fair_dictalm2.txt`, `decomposition_v2c_dictalm2.txt`,
`analysis_cad_dictalm2.txt`. Figures: `rootcause_results.png`, `rootcause_examples.png`, `rootcause_cad.png`.

**Errors against 91 fair controls**

| Signal | Errors (34) | Controls (91) | p |
|---|---|---|---|
| The model's prior (no article) favours the wrong form | 62% | 21% | 3e-5 |
| The article pushes toward the wrong form | 59% | 7% | 2e-9 |
| Another article sentence pushes toward the wrong form | 56% | 29% | 0.006 |
| The article barely moves the choice | 15% | 10% | 0.53 |

Errors were selected because the model got them wrong, so these gaps show direction, not effect size.

**Cause classes (34 errors):** A misleading article sentence 6; B prior and article both wrong 8; C article ignored
4; D prior wrong, article helps but not enough 9; E other 7.

**Reproduction:** the model repeats the error in 31% of samples; 9 of 34 errors never reproduce; 5 reproduce in
20 of 20 samples (#87, 137, 164, 211, 219).

**Repair by context-aware decoding (CAD), pre-registered predictions** (`cad_repair_dictalm2.jsonl`, 34/34 items,
20 samples per setting, α = 0, 0.5, 1):

| Prediction | Outcome | Evidence |
|---|---|---|
| P1: CAD fixes class D (prior wrong, article right) | **Held** | Errors 136 → 14 of 180 samples; 9 of 9 items improved; p = 0.004 |
| P2: CAD does not help classes A and B | **Partly** | A got worse (39 → 60). B errors fell (127 → 49, p = 0.016), but no sample in B became correct at any α: the error turned into other text |
| P3: removing the misleading sentence fixes class A | **Held** | Errors 24 → 6 on 4 items; #95 and #142 fully fixed (20 of 20 correct) |
| P4: CAD harms at most 5% of correct control words | **Narrowly failed** | 5 of 91 = 5.5% at α = 1 (3 of 91 at α = 0) |

**Reading:** one repair does not fit all errors. Amplifying the article helps only when the article is right and the
prior is wrong (class D, about a quarter of the errors). When the article itself misleads (class A) the same repair
makes things worse, and removing the misleading sentence is what works.

**Limits:** one model (DictaLM 2.0), 34 errors, classes of 4 to 9 items; the error set is LLM-verified, not
native-checked.

## Earlier text (v2, tokenization bug) — kept for the record

The question: why does an LLM write a summary that states something different from its source article, when the
false fact is carried by a word form (morphology) or a swapped entity? This run tests the pre-registered candidate
causes on every verified real error that DictaLM 2.0 made in the catalog. It compares each error with control words
the same model wrote correctly in the same summaries.

The rules are in `PREREGISTRATION.md`, including the v2 amendment explaining why v1 was stopped. The code is
`battery_v2.py` (measurements) and `analyze_v2.py` (comparisons). The full analysis printout is
`analysis_v2_dictalm2.txt`.

## Data

| | |
|---|---|
| Model | `dicta-il/dictalm2.0-instruct` (7B), bf16 on MPS, LM head in fp32 |
| Prompt | the original generation prompt (verbatim from `summary_generator_open_llm.py::summary_dicta`), full article, the model's own summary up to the error |
| Items | 46 verified DictaLM 2.0 errors: 28 from the first audit wave (`paper/results/eval/posttrain_audit/items.json`), plus 18 from fuzzy locating and 3-reviewer verification of the remaining 89 catalog findings (`items_dicta2.json`). Rejected and uncertain items are excluded. |
| Set aside | 12 items flagged `SUSPECT-ITEM` (the "wrong" form is in the article and no sentence supports the correction): #68, 83, 86, 93, 119, 132, 148, 154, 155, 174, 191, 209. They are reported apart, not dropped silently. |
| Analysed | **34 errors**: 17 morphological (construct state 4, root-pattern 4, specificity 4, preposition, gender, negation, pronoun, tense 1 each) and 17 entity/content (organization 3, person 3, title 2, number 1, event 1, "other" 7). "Other" and number swaps are counted as entity/content. |
| Controls | **62 control words**: up to 2 per item (4 items had none). Each is a word of 4+ letters that the model wrote in the same summary prefix and that also appears in the article. Its "alternative" is the model's top-ranked other word-initial token. |
| Output | `results_v2_dictalm2.jsonl` (one line per error, with its controls), `run_v2_dictalm2.log`; 0 failures; about 3.9 h of compute |
| Integrity | The ablation-rebuild check (`|d_rebuilt − d_full| < 0.05`) passed for every error and every control. |

## Measurements (per error and per control)

- **d_full**: log P(correct) − log P(error) at the first token where they differ (for controls: log P(chosen) −
  log P(alternative)), with the article. Negative means the model prefers the wrong (or alternative) form.
- **d_noart**: the same, with an empty article: the model's prior.
- **Δ = d_full − d_noart**: what the article adds. Negative means the article moves the model toward the wrong form.
- **Attribution**: sentences of the article and of the summary prefix are removed at random (48 masks for errors, 32
  for controls), and a Lasso fit gives each sentence a weight w. A weight below −0.5 on a sentence that does not
  support the correction is labelled C3b. It is a "carrier" if that sentence contains the wrong word.
- **Reproduction**: 20 samples from the real prefix at the original settings (T=0.2, top-p 0.9).
- **Form cost** (C5): the correct form needs more tokens than the wrong one. **Logit lens**: the layer where the
  preference settles.

## Results

### Pre-registered comparisons, errors (n=34) vs controls (n=62)

| Candidate cause | Errors | Controls | Fisher p |
|---|---|---|---|
| C2: without the article, the prior favours the wrong form (d_noart < −0.5) | 23/34, 68% [51, 81] | 26/62, 42% [30, 54] | 0.020 |
| C3a: the article moves the model toward the wrong form (Δ < −0.5) | 20/34, 59% [42, 74] | 9/62, 15% [8, 25] | 1.4e-5 |
| C3b: one non-supporting sentence pushes toward the wrong form | 19/34, 56% [39, 71] | 21/62, 34% [23, 46] | 0.051 |
| C1: the article barely changes the choice (|Δ| < 0.5) | 3/34, 9% [3, 23] | 5/62, 8% [3, 18] | 1.0 |
| Near-tie (|d_full| < 0.5) | 5/34, 15% [6, 30] | 15/62, 24% [15, 36] | 0.31 |

| Medians | Errors | Controls | Mann-Whitney p |
|---|---|---|---|
| d_noart (prior) | −1.48 | +0.30 | 0.004 |
| Δ (article effect) | −0.60 | +1.45 | 2.8e-6 |

Brackets are 95% Wilson intervals.

### Subgroups (each vs all 62 controls)

| | C2 prior favours wrong | C3a article pushes wrong |
|---|---|---|
| Morphological (n=17) | 13/17, 76%, p=0.015 | 10/17, 59%, p=0.0005 |
| Entity/content (n=17) | 10/17, 59%, p=0.28 | 10/17, 59%, p=0.0005 |

### Errors only (descriptive, no baseline)

- Wrong word copied from a different article sentence (C3b carrier): 7/34. Example: #139, where "affectionate" comes
  from the sentence about the other dog (w = −3.30).
- Correct form needs more tokens (C5): 12/34.
- Self-conditioning from the model's own earlier summary text (C7): 3/34.
- Reproduction: 193/680 samples (28%) repeat the error. 11/34 errors never recur in 20 samples. A few are stable: #87,
  137, 164 and 211 recur 20/20, and #219 recurs 19/20.
- Logit lens: the preference settles at a median layer of 24 of 32.

## Conclusions

1. **Errors are not "the article was ignored".** The article barely changes the choice (C1) in only 9% of errors, the
   same as for correctly copied words (8%). For most errors the article does change the model's preference, often
   toward the wrong form.
2. **The model's prior leans toward the wrong form more often for errors than for correct words** (68% vs 42%, median
   −1.48 vs +0.30). The difference is clearer for morphological errors (76%, p=0.015) than for entity errors (59%,
   p=0.28, not significant). The tentative reading: morphological errors come more from the model's default word
   form, while entity errors come less from it.
3. **The article often moves the model toward the error** (59% vs 15%). In about 1 in 5 errors this is because the
   wrong word itself appears elsewhere in the article and is copied into the wrong slot.
4. **Most errors are not stable preferences.** Only 28% of resamples repeat the error, and a third never recur. Many
   errors are a near-even race that sampling happened to lose. A smaller set (#87, 137, 164, 211, 219) is a stable
   preference, and those are the right targets for single-case mechanistic work.

## Limits of this evidence

- **Conclusion 3 is biased in favour of the effect.** Controls were chosen as words the model copied from the article,
  so the article favours them by construction. The 59% vs 15% gap overstates the article's specific role in errors.
  The prior comparison (conclusion 2) does not use the article and does not have this bias. **Next run:** a fairer
  control, words the model got right where the article also contains a competing form.
- **Multiple tests.** There are 5 primary comparisons, so a Bonferroni threshold is 0.01. C3a and both medians pass it;
  C2 (p=0.020) and the morphological subgroup (p=0.015) are suggestive only.
- **One model, small groups.** 17 errors per subgroup is below the 47–81 per type the continuation plan gives for
  per-type claims, so no per-family conclusion is drawn. A second model (Qwen3-14B, 83 catalog findings) first needs
  the same locate, correct and verify process: about 42% of DictaLM's catalog findings were not errors.
- **Correlational.** The attribution and Δ measure what changes the model's preference when text is removed; they do
  not identify an internal mechanism.
- Controls are not clustered by article in the Fisher tests (up to 2 per item).

## v2b: fair controls (2026-12-18)

Pre-registered in `PREREGISTRATION.md` ("v2b amendment"). Code: `controls_fair.py`. Output:
`controls_fair_dictalm2.jsonl`, `run_controls_fair.log`. Analysis: `analysis_v2b_fair_dictalm2.txt`
(`analyze_v2.py results_v2_dictalm2.jsonl controls_fair_dictalm2.jsonl`).

A fair control is a word the model copied from the article at a position where a *different* article word was a
real rival (its first token in the model's top 20). The margin is taken at the first token where the two words differ,
as for errors. There are 91 controls on 31 of the 34 items (3 items had no eligible position), and the rebuild check
passed for all of them. 11 of the 91 rivals are related forms (they share 3 letters with the chosen word, e.g.
שיפודים / שיפודי, קלאסיקות / קלאסיקה).

| | Errors (n=34) | v2 controls (n=62) | Fair controls (n=91) | p (errors vs fair) |
|---|---|---|---|---|
| C2 prior favours the wrong/rival form | 68% | 42% | 21% | 3e-6 |
| C3a article moves toward the wrong/rival form | 59% | 15% | 7% | 2e-9 |
| C3b one non-support sentence pushes wrong | 56% | 34% | 29% | 0.006 |
| C1 article barely changes the choice | 9% | 8% | 10% | 1.0 |
| Near-tie | 15% | 24% | 9% | 0.34 |
| median d_noart | −1.48 | +0.30 | +2.13 | 1e-6 |
| median Δ | −0.60 | +1.45 | +2.62 | 1e-9 |

- Subgroups vs fair controls: morphological errors have C2 76% (p=2e-5) and C3a 59% (p=3e-6); entity/content errors
  have C2 59% (p=0.003) and C3a 59% (p=3e-6).
- Secondary comparisons: against related-form controls only (n=11), C2 9% and C3a 9% (p=0.001 and 0.005). Errors
  whose wrong form is in the article (n=18) vs all fair controls: C2 72% and C3a 61%.

**Decision rule outcome:** the C3a gap did not shrink. It widened (59% vs 7%), so conclusion 3 is **not**
withdrawn by this test. With fair controls, the prior difference (C2) is now significant for entity errors too.

**Remaining caveat: selection on the outcome.** Errors are positions the model got wrong (d_full < 0), and controls
are positions it got right (d_full > 0, except 3 of 91). Since Δ = d_full − d_noart, and d_noart tracks d_full, both
comparisons are partly produced by this selection, not only by the article or the prior. No choice of control word
removes this. What stays valid regardless is the per-item intervention: for 20 of 34 errors, removing the article makes
the model *less* wrong. A prior-matched analysis (errors vs controls with a similar d_noart) is the proposed next check.

## v2c: prior matching does not fix the selection; per-error breakdown (2026-12-18)

**The prior-matched comparison is uninformative.** It pairs errors and fair controls with a similar d_noart (within
1.0). Because errors have d_full < 0 and controls d_full > 0, a matched pair must satisfy
Δ_error < Δ_control + 1. It came out 385/394 with 0 violations, which is arithmetic, not evidence. The same
selection affects the v2 and v2b Δ comparisons. Their direction is consistent with the per-error results below, but
**their size (59% vs 7%) is not an effect size**, and the C2 gap is affected through the correlation of d_noart with
d_full.

**Per-error breakdown** (`decompose_v2c.py`, output `decomposition_v2c_dictalm2.txt`; post hoc, descriptive):

| What removing the article shows | All (34) | Morph. (17) | Entity (17) | Errors in resamples | Items |
|---|---|---|---|---|---|
| A. Article-induced: without the article the model is right; the article flips it | 6 | 1 | 5 | 23% | 73, 95, 149, 77, 142, 76 |
| B. Prior wrong, and the article makes it worse | 10 | 6 | 4 | 38% | 137, 91, 131, 165, 180, 215, 219, 74, 188, 151 |
| C. Prior wrong, the article has no effect | 2 | 1 | 1 | 0% | 169, 133 |
| D. Prior wrong, the article pushes toward the correct form but not enough | 11 | 6 | 5 | 29% | 197, 125, 164, 96, 138, 166, 172, 179, 211, 194, 187 |
| E. Prior undecided | 5 | 3 | 2 | 26% | 87, 139, 195, 135, 203 |

**What this supports (selection-proof):**
- **The prior is wrong in 23 of 34 errors (B+C+D).** In 11 of them the article does push toward the correct form, but
  not far enough (D). There are 13 of these errors (C+D) where the article does not make things worse. For them the
  error comes from the model's default, not from misleading text.
- **In 16 of 34 errors the article itself pushes toward the wrong form (A+B).** In 6 it is the whole cause: the model
  would be right without the article (A).
- **Morphological and entity errors differ in pattern (descriptive, small n).** 12 of 17 morphological errors start
  from a wrong prior (B+C+D), and only 1 is article-induced. Article-induced errors are mostly entity errors (5 of 6),
  consistent with copying a wrong name or term from elsewhere in the article.

**Revised conclusions 2 and 3.** These replace the error-vs-control framing above. For morphological errors, the main
source is the model's default form, which the article fails to override (and sometimes reinforces). Entity errors
split between a wrong default and article-induced confusion. The comparisons with controls agree in direction but are
partly produced by selection, so they are not used as evidence of size.
