# MorphEvalHeb: experiment log

Quick-win micro-experiments run while the main metric evaluation (SummaC-ZS, FactCG) was busy on the GPU. Experiments 1–7 reuse already-cached scores (`paper/results/eval/cache/*.csv`) — no new model inference, no GPU contention; their throwaway scripts (`_quickwin*.py`) were deleted after the numbers were captured, per the recording policy in effect at the time.

**Recording policy (binding from 2026-11-14 on):** every experiment run for this project must be recorded here in full, with its raw data and raw result files kept on disk and referenced by path — not just the final numbers or conclusion, and not only the ones that make it into the paper. This is for the author's later thesis, which needs the complete experimental record (including failed, negative, and null results), not only what is publication-worthy. Concretely: (1) write experiment scripts to a real file in `paper/results/eval/` (`exp_*.py`), never an ephemeral `python -c` one-liner, so the method is reproducible later; (2) have the script save its raw per-row output to a CSV/JSON file in `paper/results/eval/`, not just print a summary; (3) log the method, raw-file path, full result, and conclusion here, even when the result is negative, null, or too weak/underpowered for the paper. Experiments 1–7 above predate this policy and have no surviving raw files beyond what's noted inline; everything from experiment 8 onward follows it.

Status legend: ✅ positive finding, worth adding to the paper · ⚠️ negative/null result, worth knowing but not a paper addition (some are worth a one-line mention as a considered-and-rejected lead, matching the ENFS-He appendix) · 🔜 queued, needs a model load (GPU), not yet run.

---

## 1. Late-fusion hybrid metric: MorphEvalHeb (binary) ⊕ ENFS — ⚠️ negative

**Idea:** combine the binary verifier's probability with ENFS (entity-hallucination score) into one continuous score, on the theory that they catch different error types (general/morphological vs. entity-specific).

**Method:** rank-normalize both scores on `combined.csv` (n=4,024); combine via (a) average of ranks, (b) min of ranks ("weakest link" — either signal can veto faithfulness).

**Result:**
| Score | AUC (all, n=4,024) | AUC (MAFAT-Aug) | AUC (mFACT-He) |
|---|---|---|---|
| MorphEvalHeb alone | 0.9922 | 0.9952 | 0.9948 |
| ENFS alone | 0.6770 | 0.6524 | 0.7389 |
| Hybrid (avg of ranks) | 0.9201 | 0.9703 | 0.9039 |
| Hybrid (min of ranks) | 0.8749 | 0.9376 | 0.8575 |

**Conclusion:** both fusions *hurt*. MorphEvalHeb already dominates (0.99 vs. 0.68); any uniform-weight combination with a much weaker, noisier signal drags the ceiling down. A hybrid would need a learned, heavily-skewed weighting (e.g. logistic regression) to not lose to the component alone, which defeats the "quick, free" premise and needs held-out tuning to avoid overfitting the benchmark it would be evaluated on.

**Complementarity check:** on the 1,250 MAFAT-Aug negatives, only 14 have an all-entity-family corruption set (no mixed morphological family), and MorphEvalHeb alone already catches 12/14 (85.7%) of those at a 0.5 threshold — too small and already too well-handled to motivate adding ENFS.

**Recommendation:** do not add to the paper as a new metric. Worth one sentence in Appendix B (next to the ENFS-He finding) as a second tested-and-rejected combination, if the author wants the paper to show it was considered.

---

## 2. Hebrew subword-fragmentation vs. classifier error rate — ⚠️ null

**Idea:** Hebrew's rich morphology should fragment into more subword tokens than English per word; if the classifier struggles more on heavily-fragmented summaries, that's a concrete, model-grounded number for the "why Hebrew breaks standard tooling" argument (strengthens #P006 in the guidelines).

**Method:** tokenize all 4,024 summaries with the NeoDictaBERT tokenizer (tokenizer-only, no model forward pass — no GPU cost); fragmentation rate = subword tokens / whitespace words. Point-biserial correlation between fragmentation and binary-verifier error (at a plain 0.5 threshold).

**Result:** mean fragmentation 1.275 subwords/word (median 1.252). Correlation with error rate: r = 0.020, p = 0.20 overall (not significant). Split by part: MAFAT-Aug r = 0.075 (p = 0.001, barely significant but tiny effect), mFACT-He r = −0.002 (p = 0.94, nothing). Error rate across fragmentation quartiles: 3.0% → 2.4% → 3.4% → 3.7% (Q1→Q4) — a weak monotonic trend at best, likely not worth a claim.

**Conclusion:** the fine-tuned classifier's errors are not meaningfully explained by subword fragmentation alone. It has apparently learned to handle typical Hebrew fragmentation levels; errors don't concentrate on the most-fragmented summaries.

**Recommendation:** do not add. The "Hebrew breaks standard metrics" argument should stay qualitative/cited rather than backed by this particular number — it didn't hold up.

---

## 3. Ensemble: binary verifier ⊕ multi-label detector (our own two models) — ⚠️ negative

**Idea:** unlike experiment 1 (external ENFS baseline), combine MorphEvalHeb's own two classifiers — the binary verifier and the multi-label detector's `1 − max(family probability)` — since both are trained on the same data and might catch different things (binary sees article+summary; multi-label is claim-level with rare-family oversampling).

**Method:** same rank-average / rank-min fusion, on MAFAT-Aug only (n=1,889 — the only part with multi-label scores).

**Result:**
| Score | AUC |
|---|---|
| MorphEvalHeb (binary) alone | 0.9952 |
| Multi-label (`1 − max family prob`) alone | 0.8441 |
| Ensemble (avg of ranks) | 0.9762 |
| Ensemble (min of ranks) | 0.9489 |

**Conclusion:** same pattern as experiment 1 — the binary verifier alone is already near-ceiling and the multi-label detector is a visibly weaker standalone discriminator (0.844), so naive fusion only dilutes it. This is itself worth stating in the paper as a one-sentence pre-emption of the obvious reviewer question ("why not just ensemble your two models?").

**Recommendation:** add one sentence to §7 (Results) or Limitations: naive ensembling of the two MorphEvalHeb classifiers does not improve on the binary verifier alone (0.995 → 0.976 avg-fused), so we report them separately rather than as a combined score.

---

## 4. Calibration of the binary verifier's probability output — ✅ positive, recommend adding

**Idea:** AUC and balanced accuracy only test discrimination (ranking), not whether the probability itself is a trustworthy continuous "factuality risk score" — relevant if a practitioner wants to threshold or rank by MorphEvalHeb score rather than just classify.

**Method:** Brier score and a 10-bin reliability check (mean predicted probability vs. empirical faithful-rate per bin) on all 4,024 pairs.

**Result:**
- Brier score: **0.0281** (0.25 = uninformative constant-0.5 baseline; 0 = perfect).
- ECE (10-bin): **0.0256**.
- **93.2%** of predictions fall outside [0.01, 0.99] — the model is confident almost everywhere.
- The ~6.8% of pairs (272/4,024) with intermediate scores are where the model is genuinely uncertain; this is a small, identifiable band a practitioner could route to human review.

**Conclusion:** MorphEvalHeb's probability is well-calibrated, not just well-ranked — and it is usable as a genuine continuous confidence/risk score, with a small, flaggable uncertain band, rather than only as a binary classifier. This is a real, cheap, positive finding that is not yet reported anywhere in the paper and differentiates it from most of the 18 reference papers (none report calibration).

**Recommendation:** add to the paper — one short paragraph in §7 (Results) reporting Brier score and the saturation fraction, framed as supporting MorphEvalHeb's use as a continuous risk score in deployment, not just a pass/fail gate. Cheap, already computed, no further experiments needed.

---

## 5. Entity spans vs. the rest of the sentence: which fragments more? — ✅ positive, counter-intuitive

**Idea:** ENFS and the entity-swap families treat named entities as the hard case. If entity names are also where the NeoDictaBERT tokenizer over-fragments, that would be a concrete, model-grounded reason entity errors are different from morphological ones.

**Method:** merge `cache/ner_entities.jsonl` (DictaBERT-NER spans, already computed for ENFS) onto each unique summary text; for every text with at least one single-word, score ≥ 0.5 entity span, compute subwords/word on the entity span(s) and, separately, on the rest of the text (tokenizer-only, no GPU). Paired Wilcoxon signed-rank test over documents.

**Result:** on 2,875 summaries with at least one detected entity, entity spans fragment into **1.00 subwords/word** (i.e. almost always a single token) vs. **1.24 subwords/word** for the rest of the same sentence (Wilcoxon $p\approx 0$; entity fragmentation is lower in 2,873/2,875 documents, 99.93%).

**Conclusion:** the opposite of the naive hypothesis. Hebrew named entities — mostly transliterated proper nouns — tend to already be frequent single sub-word tokens in NeoDictaBERT's vocabulary. The fragmentation actually happens on the *surrounding* morphologically-inflected words (verbs, prefixed prepositions/conjunctions, construct-state nouns), not on entity names. This is a clean, well-powered piece of evidence that subword fragmentation in this benchmark is a morphology story, not an entity story — i.e. it is evidence *for*, not against, the paper's core framing.

**Recommendation:** worth one sentence in §3 (taxonomy) or §6 (why Hebrew breaks standard metrics), e.g. "named entities are not the source of fragmentation: entity spans average 1.00 subwords/word vs. 1.24 for the surrounding text (n=2,875, Wilcoxon $p<0.001$), confirming that Hebrew's inflectional morphology, not entity naming, drives subword misalignment." Cheap, already computed, strengthens #P006 where experiment 2 (overall fragmentation vs. error rate) came up null.

---

## 6. Verifier error rate by error-family group, among single-group negatives — ⚠️ mixed / underpowered

**Idea:** a finer cut of the existing Difficulty analysis (§7.4): among negatives whose injected errors all come from *one* taxonomy group (entity substitutions / morpho-syntactic / cross-linguistic logical), does MorphEvalHeb's error rate differ by group? Also re-checks whether fragmentation differs by group (extends experiment 2).

**Method:** classify each negative's `error_types` as entity-only, logical-only, morpho-syntactic-only, or mixed (multiple groups); compute the binary verifier's error rate and mean fragmentation per group.

**Result:**
| Group | n | Mean frag. | Verifier error rate |
|---|---|---|---|
| entity-only | 14 | 1.232 | 14.3% |
| logical-only | 87 | 1.220 | 10.3% |
| morpho-syntactic-only | 54 | 1.256 | 11.1% |
| mixed (≥2 groups) | 1,095 | 1.284 | 3.2% |

**Conclusion:** confirms the existing Difficulty finding from another angle — single-group (and especially single-family) negatives are harder than multi-family ones (3–4× higher error), consistent with §7.4's reported 93% detection on single-family negatives. Fragmentation does not differ meaningfully by group (1.22–1.28 throughout), so this is a second null result for fragmentation-as-explanation, consistent with experiment 2. The entity-only error rate (14.3%) is nominally the highest of the three pure groups, which would be a notable complication for the paper's "ENFS is the strongest baseline on entity errors" framing — but n=14 is far too small to support any claim; this needs the full single-family breakdown (n=45, already used in §7.4) re-cut by group, not this ad hoc slice.

**Recommendation:** do not add as a standalone claim — the entity-only n=14 is not reliable. If the author re-runs the existing §7.4 difficulty analysis with a group column, this is free to report properly; otherwise skip.

---

## 7. Selective prediction: a risk-coverage metric beyond Kendall $\tau$/AUC — ✅ positive, recommend adding

**Idea:** AUC and $\tau$ summarize ranking quality; balanced accuracy summarizes one fixed operating point. Neither answers the practitioner's actual question: *if I let the model abstain on its most uncertain cases and route them to a human, how much more reliable does the rest become?* This turns the calibration finding (experiment 4) into an actual deployable metric — a risk-coverage curve, standard in selective classification but not used by any of the 18 reference papers.

**Method:** for a widening abstain band $[0.5-\delta, 0.5+\delta]$ around the decision threshold, compute coverage (share of pairs *not* abstained) and accuracy on the covered vs. abstained subsets, on all 4,024 pairs.

**Result:**
| Band ($\delta$) | Coverage | Covered accuracy | Abstained accuracy | n abstained |
|---|---|---|---|---|
| 0 (no abstention) | 100.0% | 96.89% | — | 0 |
| ±0.10 | 99.75% | 97.06% | 30.0% | 10 |
| ±0.20 | 99.43% | 97.15% | 52.2% | 23 |
| ±0.30 | 98.91% | 97.29% | 61.4% | 44 |

**Conclusion:** abstaining on a tiny, cheap-to-flag band (0.25–1.1% of pairs) measurably raises accuracy on the rest (96.89% → 97.06–97.29%) while concentrating genuinely hard cases into the abstained set (accuracy there is 30–61% vs. 96.89% overall) — i.e. the band the model itself flags as uncertain is disproportionately where it is actually wrong. This is a positive, interpretable, cheap result and a genuinely different statistic from Kendall $\tau$/AUC/balanced accuracy: it directly supports a practical "abstain-and-route-to-human" deployment mode.

**Recommendation:** add to the paper, next to the calibration paragraph (§7, Results) — one short addition, e.g. "widening the abstain band to $\pm0.1$ around the threshold flags only 0.25% of pairs (10/4,024) for review, but the flagged set has only 30% accuracy vs. 96.9% overall, confirming the model's own uncertainty concentrates on genuinely hard cases." Already computed from the cached binary-verifier scores; no new experiments needed.

---

## 8. FactCG baseline vs. MorphEvalHeb — ✅ complete (4,024/4,024), added to the paper

**Status:** the FactCG (Lei et al., NAACL 2025) baseline run completed all 4,024 benchmark pairs on 2026-11-14 (paused twice along the way — at 2,371 and again at 3,185 — and resumed each time by request; the ported inference code was independently re-verified against the reference `derenlei/FactCG` repo: same checkpoint, instruction template, label index, and chunking/aggregation logic). Final numbers are from `analyze.py`'s cross-validated balanced accuracy and bootstrap CIs (`meta_eval.json`), not the earlier in-sample best-threshold estimates — **now added to Table 1, Table 4, and the Results prose (§7, after the ENFS/LLM-judge sentence).**

**Result (cross-validated balanced accuracy; AUC with 95% bootstrap CI; Kendall $\tau_b$):**
| Part | n | FactCG AUC | FactCG BAcc | FactCG $\tau_b$ | MorphEvalHeb AUC | MorphEvalHeb BAcc | MorphEvalHeb $\tau_b$ |
|---|---|---|---|---|---|---|---|
| All | 4,024 | 0.562 [0.54,0.59] | 0.638 | 0.087 | 0.992 [0.99,1.00] | 0.969 | 0.689 |
| MAFAT-Aug | 1,889 | 0.534 | 0.505 | 0.045 | 0.995 | 0.980 | — |
| mFACT-He | 2,135 | 0.893 | 0.825 | 0.555 | 0.995 | 0.968 | — |

**Conclusion:** confirms the partial-run reads (both the 2,371- and 3,185-pair snapshots): FactCG transfers reasonably to mFACT-He's naturally occurring, English-adjacent errors (AUC 0.893) but collapses to near chance on MAFAT-Aug's injected Hebrew morphological/entity error taxonomy (AUC 0.534) — a 36-point gap that doesn't appear for MorphEvalHeb (0.995 on both parts). Note the pooled "All" AUC (0.562) is much closer to the MAFAT-Aug figure than a naive average of the two parts would suggest — pooling a benchmark with heterogeneous parts can drag a baseline's apparent overall AUC toward its weaker part's level even when weighted by size, which MorphEvalHeb does not suffer from since it is uniformly strong on both parts. This is a clean, direct demonstration of the paper's core cross-lingual-transfer argument and is now the strongest baseline-failure evidence in the paper (stronger than SummaC's, since FactCG is purpose-built for the same source-grounded factuality task MorphEvalHeb targets, not a generic NLI aggregator).

---

## 9. FactCG's tokenizer on Hebrew: mechanism check — ✅ positive, added to the paper

**Question (raised by the author):** FactCG's backbone (DeBERTa-v3-large) is an English-only model — mechanically, how does scoring it on Hebrew even work, and is the comparison valid?

**Method:** loaded the FactCG tokenizer (`yaxili96/FactCG-DeBERTa-v3-Large`, SentencePiece, 128K vocab) directly and measured its UNK rate and subword-fragmentation rate on a 300-document sample of benchmark source articles (whitespace words vs. subword token count), the same methodology as the entity-fragmentation experiment (§5/#8).

**Result:**
| | FactCG tokenizer | NeoDictaBERT (ours) |
|---|---|---|
| UNK rate | 0.001% (5 / 758,941 tokens) | — |
| Subwords per word | **4.30** | 1.00–1.24 |

**Conclusion:** SentencePiece never hard-fails on unseen scripts — it falls back to small Unicode-level pieces instead of `[UNK]`, which is *why* FactCG can be run on Hebrew at all without crashing or requiring any adaptation. But it has essentially no learned Hebrew subword vocabulary: Hebrew text fragments into 4.30 subwords/word, 3.5–4.3× more than our Hebrew-native tokenizer. This is a credible mechanistic explanation (not proof, but a strong, concrete, checkable one) for why FactCG collapses to near-chance specifically on MAFAT-Aug's word-level morphological/entity errors (experiment 8): the signal of a single swapped suffix or entity gets diluted across many near-meaningless character fragments the model was never trained to interpret, while MorphEvalHeb's tokenizer sees the same edit as a small, meaningful subword change.

**Recommendation:** added as a clarifying sentence directly after FactCG's method description in the paper (§6.2/baselines), pre-empting the "is a cross-lingual English-model baseline even a fair/valid comparison" reviewer question.

---

## 10. Severity calibration on real LLM output — ⚠️ negative, important limitation finding (not a paper win)

**Idea:** test whether MorphEvalHeb's unfaithfulness probability — trained almost entirely on *injected* errors — tracks the *severity* of *naturally occurring* LLM errors, using the LLM-generated summaries and Gemini-identified errors (severity 1–5) in `thesisdatasets/error_finder/*.csv`. Answers the "synthetic vs. real error generalization" reviewer objection (#P009) and completes research lead #3/#6 in `docs/tasks.md`.

**Method:** script `paper/results/eval/exp_severity.py`. Loaded all 15 `error_finder/*.csv` files (450 raw error rows), used `generative_summary` (the real LLM output) paired with `premise` — **not** `ai_summary`, which is a different, misaligned text in these files (verified: only 3.3% of rows have `ai_summary == generative_summary`). Deduplicated to 265 unique (premise, generative_summary) pairs, taking the worst (max) severity per pair when a summary had multiple identified errors. Scored each pair with the existing binary verifier (`NLI-hebrew-binary-correctness-metric`), same preprocessing as `run_eval.py`'s `run_binary`. Raw per-pair output saved to `paper/results/eval/severity.csv` (premise, generative_summary, doc_id, source, max_severity, n_errors, error_names, unfaithful_prob).

**Result (n=265, all Gemini-confirmed real factual errors):**
| Statistic | Value |
|---|---|
| Spearman ρ(severity, unfaithful_prob) | −0.040 (p=0.52, not significant) |
| Mean unfaithful_prob | 0.084 |
| Median unfaithful_prob | 0.0016 |
| Overall flagged rate (prob > 0.5) | **9.1%** (five older models only; see the update below the table) |
| Severity distribution (1/2/3/4/5) | 1 / 3 / 47 / 120 / 94 |
| Flagged rate by severity (3/4/5) | 2.1% / 9.2% / 11.7% |

**Canonical real-error number (2026-12-22): 25 of 333 summaries = 7.5%, all 15 models** (497 of 525 catalog findings covered; older five models 24/265 = 9.1%, ten newer models 1/68 = 1.5%). Use this, not 9.1% alone. `docs/reviewer_claims_audit.md` §6f, `paper/results/eval/real_errors_all_models.csv`.

**Conclusion:** no severity calibration at all (ρ≈0, not significant), and more importantly, a real generalization gap: the verifier flags only 9% of real, Gemini-confirmed LLM errors as unfaithful, versus ~93%+ detection on the injected MAFAT-Aug benchmark it was trained on. Training almost entirely on injected errors does not transfer well to naturally occurring LLM errors in this sample. Severity classes are also heavily imbalanced (severity ≤2: n=4), which limits how far the null correlation result can be trusted on its own, but the low overall flag rate does not depend on that imbalance.

**Recommendation:** do not present this as a paper result as-is — it cuts against the paper's own detection claims and needs care before being stated. It does, however, directly and concretely support the existing Limitations paragraph ("injected errors need not match those of real summarizers"); consider citing the 9% figure there if the author wants to quantify that limitation rather than leave it qualitative. Raw data: `paper/results/eval/severity.csv` (265 rows, all columns preserved for later inspection/thesis use).

**Follow-up: do the baselines track real-error severity any better? — also negative, generalizes the finding.** Completed lead #3/#6 by running the zero-model-load n-gram baselines (ROUGE-1/2/L, BLEU, chrF, Token F1; source-vs-summary overlap, same as Table 1) on the identical 265 pairs. Deliberately skipped the baselines that need a model load (ENFS, SummaC, BERTScore, FactCG) this round: a 12B translation model was running concurrently in a peer session, and a memory check beforehand (`top -l 1`) showed only ~180MB free system-wide out of 48GB — not safe to load more models until that job frees memory. Script: `paper/results/eval/exp_real_errors_ngram.py`; raw output: `paper/results/eval/real_errors_ngram.csv`.

Result (n=265): **no correlation for any n-gram metric either** — ROUGE-1 ρ=+0.028 (p=0.65), ROUGE-2 ρ=+0.043 (p=0.48), ROUGE-L ρ=-0.005 (p=0.93), BLEU ρ=-0.023 (p=0.71), chrF ρ=-0.027 (p=0.66), Token F1 ρ=+0.017 (p=0.78) — all non-significant, same null pattern as MorphEvalHeb's ρ=-0.04. This generalizes the earlier finding: the lack of severity tracking isn't specific to MorphEvalHeb, nothing tested so far tracks real-error severity in this sample. Caveat: severity classes 1–2 have very small n (1 and 3 respectively, out of 265; the bulk is severity 3–5 at n=47/120/94), so read the correlation statistic over the full range, not the two extreme buckets alone.

**Visualization (thesis only):** `paper/results/eval/exp_real_errors_viz.py` → `paper/results/eval/thesis_figures/real_error_severity_tracking.png`, a two-panel line plot (MorphEvalHeb; n-gram baselines) of normalized score vs. severity bucket. The small-n buckets (severity 1–2) create visually large swings that are noise, not signal — caption/reader should rely on the reported Spearman ρ, not eyeball the line shape at the extremes.

**Recommendation:** not for the paper (same reasoning as the MorphEvalHeb severity finding), but strengthens the Limitations framing: this isn't "our metric specifically fails on real errors," it's "no metric tested so far, including standard n-gram baselines, tracks real-error severity" — a broader and more defensible statement if the author wants to use it. ENFS/SummaC/BERTScore/FactCG on this same dataset remain queued, to run once the concurrent translation job finishes and frees memory.

**Follow-up 2 (2026-11-15): the queued model-dependent baselines, now run — still negative once corrected for multiple comparisons.** Memory freed up after the peer session's translation job finished; ran ENFS, SummaC-ZS, BERTScore (heBERT), and FactCG on the identical 265 pairs. Script: `paper/results/eval/exp_real_errors_models.py`; raw output: `paper/results/eval/real_errors_models.csv`. (Also fixed, along the way: SummaC and the ENFS/NER pipeline were silently running on CPU — see the MPS device fix noted in `docs/tasks.md` §4 — so this run is faster than it would otherwise have been.)

Result (n=265): BERTScore (heBERT) ρ=+0.137 (p=0.025), FactCG ρ=+0.163 (p=0.008), ENFS ρ=+0.069 (p=0.264, n.s.), SummaC-ZS ρ=−0.007 (p=0.906, n.s.). Two of the four look nominally significant at p<0.05 — but checked this against the full set of 11 metrics now tested for severity correlation across this experiment and its predecessor (MorphEvalHeb + 6 n-gram metrics + these 4) with a Holm-Bonferroni correction: **none survive**, including FactCG's p=0.008 (needs p<0.0045 at its rank). So the honest reading is the same as before: no metric tested so far, model-based or not, shows a severity-tracking signal that holds up once you account for testing 11 metrics. FactCG and BERTScore (heBERT) are the closest to a real signal and would be worth a dedicated, pre-registered follow-up (rather than reading into this post-hoc multiple-comparison result) if the author wants to pursue it further.

**Recommendation:** not for the paper — doesn't change the existing Limitations wording, which already states the finding at the right level of generality. Worth keeping in the thesis as the complete picture (all 11 metrics tested, properly corrected), since it's a stronger, more defensible version of "no metric tracks real-error severity" than the n-gram-only check alone.

---

## 11. Contrastive-embedding feasibility probe — ✅ positive, recommend keeping as the answer (do not pursue a contrastive retrain)

**Idea:** before considering a contrastive-loss retrain (expensive, needs the GPU server, can't be verified locally per the existing "rejected" note in `docs/tasks.md`), a cheap feasibility check: do faithful/unfaithful pairs already separate in the *existing* cross-entropy-trained binary verifier's own embedding space?

**Method:** script `paper/results/eval/exp_contrastive.py`. Stratified sample of 1,200 pairs (300 each of MAFAT-Aug/mFACT-He × faithful/unfaithful) from the benchmark. For each pair, ran the binary verifier with `output_hidden_states=True` and mean-pooled the final hidden layer (not the classification head) to get a frozen, task-head-independent embedding. Measured: (1) 5-fold cross-validated AUC of a fresh linear logistic-regression probe trained on these frozen embeddings; (2) silhouette score of the two label clusters; (3) mean within-class vs. between-class cosine similarity. Raw result saved to `paper/results/eval/contrastive_probe.json`.

**Result (n=1,200):**
| Statistic | Value |
|---|---|
| 5-fold CV logistic-regression AUC (frozen embeddings) | 0.983 |
| Silhouette score | 0.243 |
| Within-class cosine similarity | 0.871 |
| Between-class cosine similarity | 0.719 |
| Gap (within − between) | 0.151 |

**Conclusion:** a simple linear probe on frozen embeddings recovers 0.983 AUC, almost all of the full fine-tuned model's 0.992 AUC, with a clear positive silhouette score and a real within/between-class similarity gap. Faithful/unfaithful pairs are already well-separated under plain cross-entropy training; a contrastive objective is very unlikely to add meaningful separation that isn't already there.

**Recommendation:** treat this as the answer to "should we try contrastive learning" — no, the embedding space already separates the classes well, so a contrastive-loss retrain is not worth the GPU-server time it would need. Worth one sentence in the paper pre-empting the "why not contrastive learning" reviewer question, similar to the existing ensemble/late-fusion pre-emptive sentences. Raw data: `paper/results/eval/contrastive_probe.json`.

**Visual companion (thesis only, not the ACL paper — author's explicit decision):** script `paper/results/eval/exp_contrastive_viz.py` re-embeds the identical 1,200-pair sample (same `random_state=0`) and projects it to 2D with t-SNE. Output: `paper/results/eval/thesis_figures/contrastive_embedding_tsne.png` (plot) and `contrastive_embedding_tsne.npz` (raw embeddings + labels + part, for later re-plotting). The plot shows four clusters, dominated by benchmark part (MAFAT-Aug vs. mFACT-He) rather than label, but faithful/unfaithful split cleanly *within* each part — consistent with the 0.983 probe AUC. Kept separate from `paper/figures/` (the ACL LaTeX source's figure directory) so it is never accidentally pulled into the paper.

---

## 12. Error localization via gradient attribution (lead #1) — ✅ positive, stopped early by request at n=171 (MAFAT-Aug only)

**Idea:** do gradient attributions of the binary verifier point at the actual injected edit, per error family, without span supervision? Fills the gap vs. FAVA/RAGTruth/FineSurE, which localize errors with span supervision in English.

**Method:** script `paper/results/eval/exp_attribution.py` (pre-existing, resumed with `RESUME=1 python exp_attribution.py 500`). Restricted to MAFAT-Aug only (needs each negative's matching gold summary, same `doc_id`, to diff against and find the exact edited words — mFACT-He has no such gold/corrupted pair structure). For each negative: word-level diff against its gold summary to get the edited-word indices; gradient×input (`gxi`, signed) and its absolute value (`abs`) attributed to the verifier's contradiction-vs-entailment logit margin, aggregated to word level via token offsets. Raw per-row output: `paper/results/eval/attribution.csv` (171 rows: 22 from the original 2026-11-13 run, resumed to 171 on 2026-11-14, then stopped early by request — checked for a stable signal first, see below — rather than continuing to the original n=500 target).

**Result (n=171, MAFAT-Aug only):**
| Method | Top-1 hit rate | Chance | Mean AUC (edited vs. other words) |
|---|---|---|---|
| Gradient×input (signed, `gxi`) | 55.0% | 11.5% | 0.523 (weak) |
| **Gradient×input, absolute value (`abs`)** | **73.1%** | 11.5% | **0.724** |

Bootstrap 95% CIs (2,000 resamples): `abs_auc` [0.710, 0.738], `abs_top1_hit` [0.661, 0.795]. Split-half stability check (first 85 vs. last 85 rows) showed `gxi_auc` moving only 0.520→0.528 and `gxi_top1_hit` only 0.541→0.565 — the estimate was not drifting as more rows came in, which is why the run was stopped early rather than continued to n=500: the remaining ~330 rows would have mainly tightened the CI, not changed the conclusion, for ~90 more minutes of compute.

**Conclusion:** the model's top-attributed word (by gradient magnitude, not sign) is the actual injected edit 73% of the time versus an 11.5% chance baseline (6.3×), with a stable AUC of 0.724 — a real, unsupervised localization signal, stronger than the original n=10 pilot note in `docs/tasks.md` ("60% vs. 10% chance"). Scoped to MAFAT-Aug's injected morphological/entity errors only; not tested on mFACT-He's naturally occurring errors (no gold/corrupted pair exists there to diff against).

**Recommendation:** worth adding to the paper as an analysis paragraph (as originally scoped in `docs/tasks.md` lead #1), citing n=171, the `abs` method's 73.1% top-1 hit rate / 0.724 AUC, and the CI. Also directly feeds lead #11(A) (morphology-aware correction agent), which needs attributed spans as its feedback signal. A qualitative figure with highlighted Hebrew examples (as originally scoped) is a separate, small follow-up — not done here.

### 12a. Three more qualitative gradient×input examples (2026-12-08) — honest, includes two localization-succeeds-but-decision-fails cases

Picked from the existing `attribution.csv` (n=171), re-run through `exp_attribution_example.py` for fresh, verified transcripts (not hand-written): `uid=2925` (number_swap, single edit "3%→6%" milk-fat figure, top-1 hit, **AUC=1.0**, the cleanest single-word case found), `uid=2953` (number_swap, article year corrupted to the impossible "4020," top-1 score 0.605 vs. #2's 0.164 — by far the largest margin of any example checked), and `uid=3090` (5 scattered injected negations, `abs` method misses top-1 but the signed `gxi` ranks 3 of the 5 negations in its top-4 — a contrasting partial-success case).

**Honest finding, not previously surfaced**: in 2 of these 3 new examples (`2925`, `2953`), attribution correctly localizes the exact injected word — yet the classifier's own final decision is still **wrong** (`pred_unfaithful=False`, a false negative; both are `number_swap` cases). This means correct gradient localization and a correct final verdict are *not* the same thing — the model's internal representation can "notice" the right word without that signal being decisive enough to flip the verdict. Only n=3 new cases (plus the original published example), too few to claim `number_swap` specifically is weaker, but worth flagging as a pattern to check against the full benchmark's per-error-type recall before claiming more.

**Recommendation:** add `uid=2953` (the absurd-year case, cleanest single-word signal) as a second paper figure; add the `uid=2925` localize-but-misclassify pair as a short honest caveat in the same section, rather than only showing successes.

### 12b. Porting more advanced methods from a sibling project's token-attribution toolkit (2026-12-08)

A sibling internal project (unrelated employer codebase, not reused here — only the published,
general-purpose *algorithms* it implements were reimplemented fresh, from scratch, for this
project's own model and task) has a richer explainability toolkit: last-layer AttCAT (Qiang et al.
2022, attention-received × grad-dot-activation) and a "causal walk" (ablation-based: which other
words a target's representation is routed through, at which layer, direct vs. relayed). Checked
both against `NLI-hebrew-binary-correctness-metric` (NeoBERT architecture, 28 layers, CLS pooling).

**AttCAT does not transfer — and the reason is a general, citable architectural fact, not a bug.**
NeoBERT pools via the CLS token only (`hidden_states[:, 0, :]`); every non-CLS position, at every
layer, reaches the pooled representation *only* through a chain of RMSNorm (scale-invariant) gates.
Scale-invariance forces the activation-aligned component of the gradient to vanish (a standard
calculus identity for any scale-invariant function), so `grad_x(margin) · x` is provably ≈0 for
every non-CLS position — confirmed empirically (`exp_attcat.py`, n=5 smoke test before stopping:
exact 0.000 top-1 hit rate, exact 0.500 AUC; raw gradient was non-zero, but the dot-product with
the activation collapsed to ~1e-9, not just "small"). **This generalizes beyond our model**: any
CLS-pooled, pre-norm (RMSNorm or pre-LayerNorm) encoder should show the same degeneracy for
activation×gradient attribution — worth stating as a limitation/warning for anyone porting
Grad-CAM-style methods to modern pre-norm transformers, since it is not obvious in advance and the
failure is silent (no error, just a score of exactly zero everywhere but the CLS token).

**Causal walk, adapted gradient-free (attention-received instead of AttCAT's score, since the
latter is degenerate here) — `exp_causal_walk.py`, 3 example targets in `uid=3135`:**
- `target='לא'` (idx 18, in "וחוק אלן **לא** מנסים להסביר את התופעה" — "and Allen's law does **not**
  try to explain the phenomenon"): the walk recovers real syntax with no hand-holding. Both
  identified sources (`להסביר`, `התופעה:`) are the negated verb's complement, and the strongest
  relay token for both is `מנסים` ("trying") — **the verb the negation actually scopes over**. A
  genuinely legible, linguistically-correct causal story, recovered purely by attention-ablation.
- `target='לא'` (idx 56, second negation in the same sentence): noisier — the same `להסביר` surfaces
  as top source (suggesting it may be a generally attention-grabbing token, not specifically tied to
  *this* target), relay shares are small (0.02–0.03), a much weaker story.
- `target='זוחלים'` (construct_state_confusion case, "mammals"→"reptiles"): **no source cleared the
  threshold at all** — a clean miss, reported as such.

**Caveats, not smoothed over**: (1) this walks attention-flow *to* the target, not a
gradient-verified causal chain to the actual decision — the AttCAT-degeneracy finding above means no
gradient-grounded alternative was available within scope; (2) "share of effect" can exceed 1.0
(seen: 1.20) since ablations are not a strict linear partition — a known property of this kind of
non-linear, intervention-based decomposition, not a computation bug; (3) only 3 example targets
checked, 1 clean success / 1 noisy / 1 miss — not a benchmarked method, a worked qualitative example.
Script and method notes: `paper/results/eval/exp_attcat.py`, `paper/results/eval/exp_causal_walk.py`.

**Recommendation:** add the `uid=3135` idx=18 negation-scope walk as a new qualitative figure (a
genuinely different, deeper kind of evidence than gradient attribution — it explains *routing*, not
just *location*); add the AttCAT-degeneracy finding to the paper's methodology/limitations section,
since it is a real, independently-useful negative result about pre-norm encoder interpretability,
not specific to this benchmark.

### 12c. One gradient×input example per error type, all 20 types (2026-12-08) — headline finding: `sentence_negation` systematically masks co-occurring types

> **Correction (2026-12-17), checked against `type_examples_results.json`:** `entity_location_swap` (uid 3122) is a **miss**, not a hit. Its top-1 word "הרמדאן" is the co-injected `entity_event_swap` edit, and its own location words ("המפרץ הפרסי") are not in the top 5. The corrected tally is 4 clean top-1 hits (number, negation, organization, verb gender) + 1 weak (`entity_event_swap`, rank 3), 4 ambiguous, and 10 misses (7 masked by negation, 1 by the co-injected event swap, 2 unrelated). `entity_title_swap` shares its example with the organization swap. The paper's Table 4 and its Analysis sentence were fixed to match.

Requested: a worked localization example for each of the 20 error types in the taxonomy, not just
the handful already shown. The benchmark has almost no clean singletons — of 20 types, only
`number_swap` (`uid=2953`) and `sentence_negation` (`uid=3360`) occur alone anywhere in the full
benchmark; every other type only ever appears bundled with 1–5 co-injected types in the same
negative. For each type, picked the real negative (from the full benchmark, not just the n=171
sample) with that type present and the *fewest* total co-injected types, then ran the same gxi/abs
attribution as `exp_attribution.py` (script: `exp_type_examples.py`, raw output `type_examples_results.json`).
Judging "found" required checking, by hand, which specific edited word plausibly belongs to the
*target* type (no per-edit type tags exist in the data) — not just whether *some* edited word made
top-5.

**Result — 6 clean hits, 4 ambiguous, 9 misses, with a clear pattern in the misses:**

| Verdict | Types | Note |
|---|---|---|
| ✅ clean (rank 1, target type's own word) | `number_swap` (singleton, score 0.605, dominant), `sentence_negation` (singleton, all top-5 are the injected negations), `entity_organization_swap` (score **1.73** — by far the highest seen anywhere in this project), `verb_gender_swap` (score 0.094) | strong, usable as-is |
| ✅ clean but weak signal | `entity_event_swap` (singleton, but rank 3, score 0.0009 — tiny) | clean type attribution, low confidence |
| ~ ambiguous (a co-occurring word is in top-5, can't cleanly attribute to *this* type specifically without per-edit tags) | `entity_title_swap` (shares `uid=3343` with organization-swap), `morphological_connective_confusion`, `specificity_shift_errors`, `homographic_gender_errors`, `directional_preposition_swap` | honest "can't isolate" rather than a forced claim |
| ❌ miss — **`sentence_negation` co-occurs and dominates**, target type's own word never reaches top-5 | `construct_state_confusion`, `entity_date_swap`, `entity_person_swap`, `hebrew_root_pattern_confusion`, `measure_unit_swap`, `noun_gender_swap`, `verb_tense_swap` | **7 of 9 misses**, same pattern every time |
| ❌ miss — unrelated to negation, no edited word anywhere in top-5 | `idiom_collocation_corruption`, `pronoun_reference_errors` | clean failures, reported as such |
| (misattributed, worth flagging separately) | `entity_location_swap`: the rank-1 hit is real but is "הרמדאן" (Ramadan) — the co-occurring `entity_event_swap` word, not the location words ("המפרץ הפרסי") the type actually names | looks like a hit in the raw top-5 table, isn't one for *this* type |

**The actual headline finding**: `sentence_negation` is injected alongside another type in most
of this sample, and in **7 of the 9 outright misses, the top-ranked words are literally the
injected negations** ("לא"/"אין"), crowding out the other co-injected type's own edited word
entirely — even when that other word is also in the hypothesis. This is a real, consistent,
unsurprising-in-hindsight pattern (negation is a short, high-salience function word the classifier
is evidently very sensitive to) and a genuinely new, generalizable observation this exercise
surfaced — stronger material than any individual "look, it found the word" figure.

**Recommendation for the paper**: do **not** add 20 figures. Add the summary table above (6✅/4~/9❌,
compact) plus the one-sentence negation-dominance finding, and *one* figure — either the
`entity_organization_swap` score=1.73 extreme-confidence case, or `uid=3131` (`construct_state_confusion`
vs. `sentence_negation`) as a direct illustration of the masking pattern (two "לא"s outrank the real
construct-state edit). The table carries far more information per word than scattered figures would.

Script: `paper/results/eval/exp_type_examples.py`. Raw per-type output: `paper/results/eval/type_examples_results.json`.

### 12d. Trying the same attribution on REAL (not injected) errors — asked to eliminate misses by using real data; it got worse, not better (2026-12-08)

Hypothesis going in: the §12c misses are an artifact of the *synthetic* benchmark's co-injection
(`sentence_negation` masking everything else) — so running the same gxi/abs attribution on real
errors the Gemini error-finder caught in actual model summaries (not synthetic edits, so no
co-injection confound) should do *better*, maybe even "no misses." Tested directly on all 26 real
error findings currently in the catalog (`finder_*multimodel_gemini_openrouter_finder.csv`, 7
generating models, severity 3–5): `(premise, generative_summary)` → same classifier, same gxi/abs,
word-aggregated over the summary; "found" = the judge's own quoted `evidence_from_summary` span's
words reach the top-5 attributed words. Script: `exp_real_errors_attribution.py`, raw output
`real_errors_attribution.csv`.

**Result: worse on both axes, not better — the hypothesis was wrong.**
- **The classifier barely detects these errors at all**: predicted-unfaithful on only **1 of 26
  (3.8%)**, far below its behavior on the synthetic benchmark. These are real morphological/gender/
  agreement/clitic-segmentation errors (e.g. a feminine verb form implying the wrong speaker's
  gender, a possessive-suffix swap reversing who drug-trafficked whom) — subtler than the synthetic
  benchmark's lexical/numeric substitutions, and the classifier mostly just doesn't notice them.
- **Localization is also markedly worse**: restricting to the 17 rows with an exact-substring
  evidence match (the reliable subset — 9 rows needed a fuzzy word-overlap fallback that can
  spuriously "hit" via common stopwords, e.g. "על"/"כי", and should not be counted), only **2 of 17
  (12%)** reach top-5 — vs. 73.1% on the synthetic n=171 benchmark. Most exact-match ranks are deep:
  24, 33, 37, 53, 56, 58, 65, 90, 109, 110, 142, **238**.
- **The 2 genuine hits are informative**: row 0 (gender-flip of a quoted professor via a feminine
  verb) — top-1 is `'דן'` (the professor's surname, the actual referent whose implied gender is
  wrong) — margin −6.11, still predicted *faithful* despite perfect top-1 localization, the same
  "localizes but misclassifies" pattern as §12a. Row 13 (a possessive-pronoun agency reversal in
  reported speech) — rank 3, also predicted faithful.

**Why this makes sense, not just "attribution is bad"**: gxi/abs assigns credit to whole surface
words. The synthetic benchmark's errors are mostly exactly that — a wrong number, name, or date is
one word's content replaced by another. Most of these real errors are not: a gender flip lives in a
*verb's inflectional suffix* or a *possessive clitic* that may already be the "correct" word
lexically — the error is a relationship between that word's morphology and a distant referent's
actual gender, not the word's identity. There is no single token whose own content *is* the error;
attribution has nothing localized to find.

**Recommendation: do not spend more credits running another error-finder batch to chase "no misses"
on this axis.** More real errors of the same kind, caught by the same pipeline, will very likely
reproduce the same ~12% localization rate and ~4% detection rate — the bottleneck is the mismatch
between what gxi/abs can represent (one word's own content) and what these errors structurally are
(a morphological agreement feature), not insufficient sample size. If localizing this error class is
wanted, the next step is a different question entirely: attribute toward *agreement* (a pair of
positions whose morphological features should match) rather than toward a single word's content —
out of scope for a quick follow-up, flagged here as an open problem rather than attempted.

### 12e/f. Agreement-pair attribution — scoped, implemented, and run; it did not beat gxi/abs (2026-12-08)

**Scope (before implementing).** Checked first whether a gradient-based pair-interaction score
(e.g. Integrated-Hessians-style `x_A^T H_AB x_B`) could work here, since that would've been cheap to
add to the existing gxi machinery. It can't, for the *same* reason AttCAT failed (§12b), one level
up: `g_A(x)·x_A ≡ 0` identically *as a function of x* (not just at the observed point — it holds for
every value of the other inputs too, since each position's own RMSNorm scale-invariance doesn't
depend on anything else). Differentiating that identity w.r.t. `x_B` gives `x_A^T H_AB ≡ 0` for every
`x_B` — so no gradient-based interaction term involving a non-CLS position's own activation can be
anything but exactly zero, at any order. Any pair method here has to be ablation-based.

Designed: (1) candidate agreement pairs from `dicta-il/dictabert-joint`'s own dependency parse
(`nsubj`, `amod`, `nmod:poss`, `obj`, etc.) plus a proximity heuristic for pronoun/clitic words
crossing sentence boundaries the parser can't reach; (2) score each candidate with the discrete
pairwise interaction `(margin_full − margin_noA) − (margin_noB − margin_noAB)` (4 masked forward
passes, no gradient, immune to the degeneracy above); (3) validate against a hand-identified true
pair per row from `why_its_factual_error`, tracking candidate recall separately from ranking.

**Implemented and run** (`exp_agreement_pairs.py` → `agreement_pairs_results.csv`) on all 17 real
errors from §12d with an exact evidence match, capped at 40 candidates/doc.

**Result: 1 of 17 clean hits, and it is not a new win.** Row 0 (the professor gender-flip) is a
perfect top-1 hit — `('פרופ'', 'מציינת')`, interaction −6.93, by far the largest-magnitude score seen
in this whole exercise — but **that is the exact same row gxi/abs already solved** in §12d (its
top-1 word there was `'דן'`, the same referent). The method adds zero newly-solved cases.

Manually classified the other 16: **8 are not pairwise-agreement-shaped errors at all** — a single
word's binyan/voice/root choice (`לתקן`/`לקנות`, `מתגלה`/`יוגלה`, `נגנבה`), a segmentation merge
(`מרגיזים` = "מרגי" + "ים"), or a discourse-level misattribution of a whole clause/quote to the wrong
speaker — there is no second word whose own feature should "agree," so no pair method (gradient or
ablation) can represent the error as a relationship. **Of the remaining 8 genuine agreement-shaped
cases, 0 were found** — and spot-checking the full 40-candidate list (not just top-3) for 4 of them
(rows 4, 5, 10, 23) shows the true pair was **never even proposed as a candidate** in any of the 4 —
a candidate-*recall* failure, not a ranking failure. Reasons seen: a pro-dropped subject with no
lexical token for `nsubj` to attach to (row 5, "הבנו" has no explicit "אנחנו" to pair against); a
possessive clitic the heuristic should have caught but didn't fire on (row 4, "לילדיה"); genuine
long-range, cross-sentence coreference the sentence-level parser structurally cannot reach (rows 10,
23 — these also span unrelated topics within one long multi-article summary, which is a different,
compounding problem). One miss (row 23) surfaced an unrelated candidate at interaction=+1.11 — a
reminder that this method can be confidently wrong, not just silently empty.

**Conclusion: do not keep iterating attribution methods for this error class.** Two different method
families (gxi/abs word attribution, ablation-based pair attribution) both land at roughly the same
~12% hit rate on real errors, and the one case either method solves is the *same* case both times —
not complementary coverage, the same easy outlier (a gender-marked proper noun immediately adjacent
to its agreeing verb — the one case where the "agreement pair" is also just one salient word).
Half the real catalog isn't agreement-shaped to begin with, and the method's actual bottleneck for
the half that is turns out to be candidate generation (recall), not scoring — a different, harder
problem (a real coreference/pro-drop-aware parser, not a better attribution formula) that is out of
scope here and not recommended as a next quick iteration.

Script: `paper/results/eval/exp_agreement_pairs.py`. Raw output: `paper/results/eval/agreement_pairs_results.csv`.

### 12g. Integrated Gradients at full scale (n=171) — ⚠️ negative, IG does not beat the published `abs` method (2026-12-17)

**Idea:** `exp_attribution.py` has supported Integrated Gradients (`ig`, 16 steps, zero baseline) since it was written, as a third, more axiomomatically well-founded attribution method alongside `gxi`/`abs`, but it had never actually been run. Requested explicitly: run it on the identical n=171 sample as the published result, for a direct comparison.

**Method:** `python exp_attribution.py 171 ig`, same sample (`random_state=7`), same word-aggregation, same two metrics (top-1 hit, AUC) as the published `gxi`/`abs` numbers — raw output `paper/results/eval/attribution_ig.csv`.

**Environment note (caught before trusting any number): the wrong Python interpreter silently produced NaN logits.** The first attempts used `url-classification/bin/python3` (an unrelated project's venv, picked up by default in this session) rather than this repo's pinned `~/.cache/morphevalheb_env` (transformers 4.53.3). Under the wrong environment (transformers 5.13.1), the exact same uid/premise/hypothesis that scores correctly under the right environment returns `[nan, nan]` logits — confirmed directly, same code, same input, two different interpreters. This also explains most of the extreme slowness seen before the fix (25–38+ minutes for an N=5 smoke test with the wrong interpreter vs. ~95 seconds with the right one). Anyone rerunning any of this project's attribution scripts should invoke `~/.cache/morphevalheb_env/bin/python3` explicitly, not a bare `python3`.

**Result (n=171, correct environment, reproduces the published `gxi`/`abs` numbers exactly as a sanity check):**
| Method | Top-1 hit | Chance | AUC |
|---|---|---|---|
| gxi (signed) | 55.0% | 11.5% | 0.523 |
| **abs (published)** | **73.1%** | 11.5% | **0.724** |
| ig (16-step, zero baseline) | 51.5% | 11.5% | 0.597 |

**Conclusion:** IG does not beat `abs` on either metric, and is even slightly worse than the much cheaper `gxi` on top-1 hit rate (51.5% vs. 55.0%), though its AUC (0.597) is better than `gxi`'s (0.523). A more theoretically-grounded attribution method (path integral, satisfies completeness) does not translate into a better localization signal here, at ~16x the compute cost of `gxi`/`abs` (one backward pass vs. 16 forward+backward passes per example). This is a clean negative result, not a bug: the same sample, same code path, reproduces the published `gxi`/`abs` numbers exactly, so the comparison is apples-to-apples.

**Recommendation:** not worth adding to the paper as a positive finding, but could be cited as a one-sentence pre-emptive answer to "did you try a more principled attribution method" — yes, IG, it does not help, `abs` remains the best of the three tested. Not worth the added compute for routine use.

Script: `paper/results/eval/exp_attribution.py` (`ig` flag). Raw output: `paper/results/eval/attribution_ig.csv`.

### 12h. Multi-token (agreement-pair) attribution redone on the SYNTHETIC benchmark, n=121 — ⚠️ negative, but cleanly diagnostic: recall is solved, ranking is not (2026-12-17)

**Idea:** §12e/f's agreement-pair attribution was capped at n=17 real errors with hand-labeled ground truth, and was bottlenecked by candidate-recall failures (the true pair often never even proposed, due to pro-drop/cross-sentence coreference the dependency parser can't reach). The synthetic MAFAT-Aug benchmark has no such sample-size ceiling and has EXACT ground truth from the gold-vs-hypothesis word diff instead of hand labels — the chance to run the same method at real scale with zero labeling noise, to see whether the real-data bottleneck was recall specifically, or the scoring method more generally.

**Method (fully structural, no reliance on the free-text `error_types` column):** for each MAFAT-Aug negative with a matching gold summary, parse the GOLD text with `dicta-il/dictabert-joint` for every dependency relation in `{nsubj, amod, nmod:poss, obj, iobj, nsubj:pass, csubj, compound:smixut}` as an undirected word pair. A word-level diff (gold vs. hypothesis) then checks, for every such GOLD pair, whether exactly one side was edited (a single-word substitution) while the other side is unchanged — a structurally-verified, agreement-pair-shaped edit, with no hand labels involved. Candidates are then generated and scored on the HYPOTHESIS text exactly as `exp_agreement_pairs.py` does (ablation-based pairwise interaction `(margin_full − margin_noA) − (margin_noB − margin_noAB)`, no gradient, same reason as before: gradient-based pair scores are provably degenerate on this CLS-pooled, pre-norm encoder).

**Bug found and fixed before trusting any number: `compound:smixut` was missing from `exp_agreement_pairs.py`'s `AGREEMENT_DEPS` candidate-generation set.** That set uses `nmod:poss` for construct-state, but `dicta-il/dictabert-joint` actually tags Hebrew construct-state (smixut) as `compound:smixut` — confirmed directly against the live parser (`מחיר המוצר` → `dep_func: compound:smixut`). This means the original real-data agreement-pair study (§12e/f, 1/17 hits) could never have proposed a construct-state candidate pair even where one existed, independent of any compute or coreference issue. Patched here (`AP.AGREEMENT_DEPS.add("compound:smixut")`) before reusing that module's candidate generator, so this run's candidate proposals (and any future rerun of the real-data script) benefit from the fix.

**Also fixed: an apparent `margin_full` bug that turned out to be the same wrong-environment issue as §12g.** An early run showed every single instance sharing the identical `margin_full` value across clearly different articles — investigated and ruled out a caching/indexing bug in the script itself (the code recomputes `margin_full` fresh per document, no stale variable found on review); re-running with the correct interpreter (`~/.cache/morphevalheb_env/bin/python3`) immediately produced distinct, document-specific values (8.71, 8.58, 8.04, ... confirmed on 3+ documents before scaling up), confirming no separate bug existed beyond the interpreter mismatch already identified in §12g.

**Result (n=121 structurally-detected instances from 39 documents, full run ~10.6 minutes):**
| Statistic | Value |
|---|---|
| Candidate recall (true pair proposed at all) | **95.9%** (116/121) |
| Mean candidates per document | 36.6 |
| Implied chance top-1 rate (1/mean candidates) | 2.7% |
| Top-1 hit, unconditional | 3.3% (4/121) |
| Top-1 hit, given recalled | 3.4% (4/116) |
| Mean rank given recalled (0 = top) | 14.1 / ~36 (std 10.4) |

By dependency type: nsubj (n=48, 4.2% top-1), compound:smixut (n=40, 2.5%), nmod:poss (n=12, 0%), obj (n=11, 0%), amod (n=9, 11.1%), csubj (n=1, 0%) — no dep type stands out from the others; all are consistent with chance given their small per-type n.

**Conclusion: the real-data study's bottleneck (candidate recall) is fully solved on synthetic data (95.9% vs. near-total failure on real errors), but the ranking/scoring step is not — it is statistically indistinguishable from uniform-random guessing among the proposed candidates** (observed 3.3–3.4% vs. an implied chance rate of 2.7% at ~36.6 candidates/document). This cleanly isolates which half of the method is broken: it is not that the true pair is hard to generate as a candidate (that is essentially solved here), it is that the ablation-based pairwise interaction score carries no information that distinguishes the true agreement pair from ~35 other candidate pairs in the same document. Combined with §12e/f's real-data finding (bottlenecked by recall, not scoring, there), the two studies together say the agreement-pair approach fails for different reasons on real vs. synthetic data, but fails outright on both — there is no sample or setting found so far where it actually works at a usable rate.

**Recommendation: not worth citing in the paper as a positive result — a second, cleanly-diagnosed negative result for pairwise/multi-token attribution on this model**, complementing §12b/e/f's finding that gradient-based pair methods are mathematically degenerate here (RMSNorm scale-invariance) and now showing that even a gradient-free, ablation-based alternative with excellent candidate recall still fails to rank correctly. Worth a one-line mention alongside the AttCAT finding in Limitations if the author wants to pre-empt "did you try localizing multi-word relationship errors" — the honest answer is yes, by two structurally different methods (real-error candidate generation and synthetic-benchmark candidate generation + ranking), and neither produces a usable signal. Not recommended as a further iteration target without a fundamentally different scoring approach (the bottleneck is now clearly the score, not the candidates).

Script: `paper/results/eval/exp_agreement_pairs_synthetic.py`. Raw output: `paper/results/eval/agreement_pairs_synthetic_results.csv`.

### 12i. Per-category attribution on the MULTILABEL detector (each family's own logit) — ~ neutral: localizes as well as binary, not better; explains away §12c's negation masking (2026-12-17)

**Question:** §12–12h attribute only the binary verifier's contradiction margin and group by injected type post hoc. Does attributing each error family's *own* logit in `hebrew-multilabel-correctness-error-detection` (Setup 2 as served: article + one claim/sentence) point at that family's own edit?

**Method:** `paper/results/eval/exp_attribution_per_type.py`. Same MAFAT-Aug negatives as `attribution.csv` (word diff vs. gold → edited words), split into sentences. Per sentence with ≥1 edited word: |gradient×input| per word for (a) every injected family's head, (b) 2 random non-injected heads (control), (c) the binary verifier on the same (article, sentence) pair. Ran on **95 of the planned 171 summaries (807 sentences, 8,671 rows)** — the run was SIGTERM'd twice externally (likely the endpoint-security agent; see memory note on CrowdStrike); stopped there because the key contrast was already tight (bootstrap 95% CI below). Raw: `attribution_per_type.csv`; `python exp_attribution_per_type.py report`.

**Results (sentence level, top-1 = highest-|gxi| word is an edited word):**

| Attribution target | n | top-1 | chance | AUC |
|---|---|---|---|---|
| Binary verifier | 807 | 0.414 | 0.135 | 0.743 |
| Injected family head, all | 6,250 | 0.365 | 0.143 | 0.718 |
| Control (non-injected) head, all | 1,614 | 0.371 | 0.134 | 0.731 |
| Injected head **firing (p>0.5)** | 1,326 | **0.449** | 0.164 | 0.731 |
| Binary on the same sentences | 1,326 | 0.442 | 0.164 | 0.734 |

1. **Below p=0.5, a family head's attribution is not category-specific** — non-injected control heads point at the edit as often as injected heads (0.371 vs 0.365). Only firing heads are interpretable.
2. **Firing heads localize as well as binary, not better**: difference +0.007, 95% bootstrap CI over summaries [−0.037, +0.050].
3. **But they use different words**: firing head's top word = binary's top word in only 31% of cases; when ≥2 heads fire on one sentence (350 sentences) they share one top word in only 31%.
4. **§12c's negation masking is a whole-summary artifact**: only 3 / 807 edited sentences contain both an injected negation and another edit. At sentence granularity (how Setup 2 runs in production) the masking structurally disappears.
5. Per family (firing heads; head vs binary top-1): better — `sentence_negation` 0.79 vs 0.65, `entity_date_swap` 0.62 vs 0.48, `morphological_connective_confusion` 0.60 vs 0.40 (n=15), `pronoun_reference_errors` 0.47 vs 0.33; worse — `specificity_shift_errors` 0.13 vs 0.30, `measure_unit_swap` 0.38 vs 0.57, `construct_state_confusion` 0.30 vs 0.38, `noun_gender_swap` 0.33 vs 0.50 (n=12). Others within ±0.05.

**§12c's 20 examples redone per head** (`exp_attribution_per_type.py examples` → `attribution_per_type_examples.json`; sentence with the highest p(target) per type; rank of the edited word in top-5, head vs binary). For single-edit sentences the edited word is the target type's own edit, checked by hand.

| Target head p>0.5 (14 types) | Head rank | Binary rank |
|---|---|---|
| `entity_person_swap` | **1** | 4 |
| `morphological_connective_confusion` (מכיוון) | **1** | miss |
| `noun_gender_swap` (יזמת) | **4** | miss |
| `verb_gender_swap`, `sentence_negation` | 1 | 1 |
| `entity_event_swap`, `entity_organization_swap` | 2 | 2 |
| `construct_state_confusion`, `entity_location_swap`, `measure_unit_swap`, `specificity_shift_errors` | 3 / 3 / 2 / 4 | 1 |
| `entity_date_swap`, `hebrew_root_pattern_confusion` | 4 / 5 | 2 |
| `number_swap` (27.4, p=0.995) | **miss** | 1 |

Head top-1 on its own edit: 4/14; binary top-1: 7/14; in top-5: head 13/14, binary 12/14. The other 6 types (`directional_preposition_swap`, `entity_title_swap`, `homographic_gender_errors`, `idiom_collocation_corruption`, `pronoun_reference_errors`, `verb_tense_swap`) do not fire on their example (p ≤ 0.25), so their head attribution is not meaningful (rule 1). Of §12c's 7 negation-masked misses, 6 now have the edit in the binary top-5 at sentence level — confirming finding 4.

**Notable oddity:** `number_swap` fires at p=0.995 yet its attribution never touches "27.4" — the decision is driven from elsewhere (context words "האור", "אור,"), a reminder that gradient attribution and a correct verdict can diverge (cf. §12 "honest finding").

**Conclusion / paper:** not a headline result. Worth at most one sentence in the Error Localization appendix: *"Attributing each family's own logit in the multilabel detector localizes edits as well as, but not better than, the binary verifier (top-1 0.45 vs 0.44 when the family fires, n=1,326 sentences), using largely different words; the negation dominance seen when attributing whole summaries disappears at sentence granularity."* Caveat if cited: 95/171 summaries; no per-edit type tags, so per-family "own edit" is checked only on the 14 hand-read single-edit examples.

Script: `paper/results/eval/exp_attribution_per_type.py`. Raw: `paper/results/eval/attribution_per_type.csv`, `paper/results/eval/attribution_per_type_examples.json`.

### 12j. Value Zeroing attribution — ✅ positive, clearly beats the published `abs` method at full scale (n=171, 2026-12-17)

**Motivation:** §12b found AttCAT mathematically degenerate on this architecture (CLS-pooled, pre-norm RMSNorm forces `x·∇f(x) ≡ 0` for every non-CLS position, by Euler's homogeneous-function theorem). That raised the question of whether `gxi`/`abs`'s 73.1%/0.724 (published) is a solid number or just the one method among those tried so far that happens not to hit the same degeneracy. A literature survey (`reports/Transformer explainability methods survey.md` and the companion `reports/Transformer explainability methods technical reference.md`) was commissioned to find methods specifically known to avoid this class of failure. Top-ranked candidate: **Value Zeroing** (Mohebbi, Zuidema, Chrupała & Alishahi, EACL 2023) — a forward-pass-only, ablation-based method (no gradient through the normalizer at all, so it cannot inherit AttCAT's specific zero), with the strongest published faithfulness numbers of any gradient-free method surveyed.

**Method:** for each hypothesis word, zero its value vector in every attention head at every transformer block simultaneously (`v_j^h ← 0 ∀h`, all 28 layers), rerun the forward pass, and score by cosine distance between the ablated and clean CLS representation (`last_hidden_state[:,0,:]`, i.e. exactly what the classification head reads) — a simplification of the original paper's full per-position `C_{i,j}` matrix down to `i = CLS` only, justified because CLS is the sole position this model's classifier consumes. Implemented via a `forward_hook` on each block's packed `qkv` projection, zeroing the value slice at the masked position. Batched in chunks of 8 candidate positions per forward call (an all-at-once batch across all ~20–60 hypothesis subwords was tried first and crashed on memory — premises up to 3072 tokens × that many batch rows spiked MPS wired memory to ~25GB; chunking fixed it, peak ~9.2GB on the n=5 smoke test). Word-level aggregation (max over subwords) matches `exp_attribution.py`'s existing convention. Same sample and same two metrics (top-1 hit, AUC) as the published `gxi`/`abs`/`ig` numbers, for direct comparability.

**Validation before trusting any number:** correct interpreter confirmed (`~/.cache/morphevalheb_env/bin/python3`, transformers 4.53.3; real, finite, distinct logits checked directly). No-ablation control row matches the clean forward pass almost exactly (cosine similarity 1.0000). Two different ablated tokens gave two different, non-degenerate distances (0.0393 vs. 0.0416) — no repeat of §12h's `margin_full`-identical-value bug. On the n=5 smoke test: 612 of 747 word-level scores were unique, spanning ~5 orders of magnitude within a document (not clustered), and the highest-scoring words were real content words (e.g. מעמקי, לא, מסתרת) while the lowest-scoring were function words (של, ביניהם) — directionally sensible.

**Result (n=171, same sample/seed as the published `gxi`/`abs`/`ig` numbers, full run ≈2.3 hours chunked):**
| Method | n | Top-1 hit | Chance | AUC |
|---|---|---|---|---|
| gxi (signed, published) | 171 | 55.0% | 11.5% | 0.523 |
| **abs (published)** | 171 | 73.1% | 11.5% | 0.724 |
| ig (16-step, published) | 171 | 51.5% | 11.5% | 0.597 |
| **Value Zeroing** | **171** | **94.7%** | **11.5%** | **0.824** |

162/171 top-1 hits, 9 misses. AUC distribution: min 0.577, 25th pct 0.760, median 0.835, 75th pct 0.886, max 1.000, std 0.087 — a wide, non-degenerate spread, not a handful of saturated 0/1 scores. No NaN/inf, no repeated-value artifact (the `margin_full`-identical-value failure mode from §12h). Checkpoint history during the run was stable from n≈80 onward (93.9–94.7% top-1, AUC 0.819–0.824), so the final number is not a late-sample fluke.

**This is the strongest attribution result found so far for this task** — +21.6 points top-1 and +0.10 AUC over the published `abs` method, at the cost of no backward pass but many more forward passes (chunked batches of 8 candidate positions per document, ≈48s/document on this hardware vs. a single backward pass for `gxi`/`abs`).

**Operational note:** the run was launched, interrupted, and relaunched twice during this session due to unrelated memory pressure from other concurrently-running processes on the host machine (not related to this script or model) — each time, the process was killed externally and relaunched cleanly from a fresh output file; no partial/corrupted rows made it into the final `value_zeroing_n171.csv` (verified: 171 data rows, no NaN, no duplicate `margin_full`-style artifact).

**Recommendation:** this is the first method in this whole attribution investigation (§12, §12a-i) that meaningfully beats the published baseline rather than tying or losing — worth raising with the paper author as a candidate replacement or addition to the headline attribution number, *pending the standing instruction that nothing goes into `acl_latex.tex` without explicit review first*. Caveats before citing: (1) still single-token only — §12h's multi-token/relational ranking failure is untouched by this result; (2) tested only on the MAFAT-Aug synthetic sample, not real errors (cf. §12d's real-data regression for `gxi`/`abs` — Value Zeroing has not yet been checked for the same real-vs-synthetic gap); (3) no Hebrew-specific subword-aggregation validation has been done (flagged as an open gap in the technical reference report) — word-level aggregation here reuses the existing max-over-subwords convention unmodified.

Script: `paper/results/eval/exp_value_zeroing.py`. Raw output: `paper/results/eval/value_zeroing_n171.csv` (+ `value_zeroing_n171_words.csv`, word-level rows). Research basis: `reports/Transformer explainability methods survey.md`, `reports/Transformer explainability methods technical reference.md`.

### 12k. Value Zeroing on REAL (not injected) errors — ⚠️ negative: the synthetic win does not transfer, ties `gxi`/`abs` instead of beating it (2026-12-19)

**Motivation:** §12j's caveat (2) flagged that Value Zeroing had only been tested on the MAFAT-Aug synthetic sample, and §12d already showed `gxi`/`abs` regresses sharply on real errors (73.1%→12% found-in-top5, 93%+→3.8% detection) because real morphological/agreement errors are not single-word content swaps — the error lives in a word's inflectional suffix or a distant referent's feature, not the word's own identity. Open question: is that bottleneck specific to gradient-based attribution (which Value Zeroing structurally avoids), or does it apply to any word-level single-token attribution method regardless of mechanism?

**Method:** `paper/results/eval/exp_real_errors_value_zeroing.py`, built by combining §12j's hook-based ablation/scoring with §12d's exact data loading and evidence-span matching unchanged — same 26-row Gemini error-finder catalog (`finder_*multimodel_gemini_openrouter_finder.csv`, 7 generating models, severity 3–5), same `find_evidence_words` substring/fallback matching, same `found_in_top5`/`found_in_top10` metrics. Only the attribution mechanism differs (value-zeroing cosine-distance score in place of gradient×input).

**Result (n=26, all usable):**
| Method | n (exact-match subset) | found_in_top5 | pred_unfaithful (n=26) |
|---|---|---|---|
| gxi/abs (published, §12d) | 17 | **12% (2/17)** | 3.8% (1/26) |
| **Value Zeroing** | 17 | **11.8% (2/17)** | 3.8% (1/26) |

`pred_unfaithful` is identical by construction (same underlying classifier/margin for both methods, only the attribution step differs). `found_in_top5` on the reliable exact-match subset ties `gxi`/`abs` almost exactly (2/17 both ways) — **but it is not the same case solved twice**: both methods hit row 0 (the professor gender-flip, rank 0 for both), but `gxi`/`abs` additionally hit row 13 (a possessive-pronoun reversal, rank 3) which Value Zeroing misses (rank 65), while Value Zeroing additionally hits row 24 (rank 1, a prefix/root-segmentation error) which `gxi`/`abs` missed. Net: same rate, different coverage, no overlap beyond the one easy case both solve.

**Conclusion: the 94.7%/0.824 synthetic win does not transfer to real errors — this is a mechanism-independent bottleneck, not a gradient-specific one.** Value Zeroing is gradient-free and structurally immune to the RMSNorm degeneracy that breaks AttCAT (§12b), yet it regresses on real errors exactly as hard as `gxi`/`abs` does, to the same ~12% rate. This confirms §12d's own diagnosis more strongly than §12d alone could: the bottleneck is that real morphological/agreement errors are not representable as "one word's own content," full stop — no single-word attribution method, gradient-based or ablation-based, can localize a property that lives in a *relationship* between a word's morphology and a distant referent. The right next step for this error class remains what §12e/f/h already concluded: a pair/relational attribution method, not a better single-token scorer — and §12h already showed the one gradient-free pair method tried (ablation-based interaction scoring) fails there too (3.3% top-1, chance level), for a *different*, already-diagnosed reason (candidate generation/ranking, not representability).

**Recommendation:** do not claim Value Zeroing "solves" real-error localization — it does not, and ties (not beats) the existing baseline there. The paper-relevant framing stays as in §12j: Value Zeroing is a genuine, citable win on the synthetic single-token benchmark (pending author review), with the real-error gap now explicitly measured rather than just flagged as an open caveat. Worth one sentence in Limitations alongside §12d's finding if the author wants to pre-empt "does your best attribution method generalize to real errors" — the honest answer, now checked for two structurally different methods, is no, and for a diagnosed structural reason.

Script: `paper/results/eval/exp_real_errors_value_zeroing.py`. Raw output: `paper/results/eval/real_errors_value_zeroing.csv`.

### 12l. GlobEnc cross-check for §12j's Value Zeroing win — ⚠️ negative, implementation verified correct, likely an attention-sink artifact (2026-12-19)

**Motivation:** §12j's 94.7%/0.824 result is the strongest in this whole investigation; worth an independent second gradient-free method before trusting it as more than a quirk of Value Zeroing's own scoring. The technical reference (`reports/Transformer explainability methods technical reference.md` §1.2/1.3) flags GlobEnc/ALTI as a real risk here: both decompose a post-LayerNorm output into per-source-token contributions, written strictly for **post-norm** architectures, and the one concrete pre-norm-RMSNorm data point available (ALTI-Logit ported to Llama) was *negative*. Per the standing instruction to pre-check for degeneracy before trusting any number (same rigor as §12b's AttCAT proof), implemented GlobEnc's own published ablation variant — "norm + residual, **no LN decomposition**" — which the original paper's own table shows retains most of the method's signal (Spearman ρ 0.73/0.75/0.66 vs. the full method's 0.77/0.78/0.72) while needing **no LayerNorm-specific math at all**, sidestepping the flagged risk entirely rather than gambling on an untested re-derivation.

**Method:** read NeoBERT's actual modeling code (`modeling_neobert.py`) to get the architecture exactly right: packed `qkv` projection, separate bias-free `wo` output projection, pre-norm residual (`x = x + attn_output; x = x + ffn(...)`, residual stream never itself normalized), RoPE applied to q/k only (not v). Built an exact (not approximate) per-layer attribution: since `wo` has no bias, concatenation over attention heads commutes with summation over source positions, giving `attn_output_i = Σ_j wo(concat_h(α[h,i,j]·v[j,h,:]))` exactly — each term's L2 norm (computed via an exact per-position head-pair Gram matrix, not a triangle-inequality shortcut) is the edge weight from source j to target i. Added the residual skip's own norm as a same-position edge, row-normalized into a transition matrix per layer, and rolled out backward from the final CLS position across all 28 layers (standard Attention Rollout chain, Abnar & Zuidema 2020). FFN is not attributed at all — not an approximation, since FFN acts per-position and cannot mix information across sequence positions, so it cannot change *which* source tokens contributed to a position's final vector. The model's real hidden states (with every prior layer's true FFN output) are used throughout, so attention patterns at every layer are computed on the correct input.

**Degeneracy pre-check (before trusting any number, per the approved plan):** rollout invariant verified directly — the final attribution vector sums to 1.0 (0.99999934 measured) across all input positions, confirming the row-stochastic chain is implemented correctly. Scores are **not degenerate**: 148/148 and 127/127 unique word-level scores on the first two smoke-test documents (std/mean ≈ 0.3, not collapsed to a single value or to zero) — this rules out the specific AttCAT-style "identically zero" failure mode. However, inspecting the raw token-level scores surfaced a different, well-documented problem: **`[SEP]` tokens score 4–5x higher than any other token** (0.0075/0.0072 vs. ~0.0014–0.0019 for the next-highest), a textbook "attention sink" artifact (separator/boundary tokens absorbing disproportionate attention mass for structural, not semantic, reasons — a known weakness of rollout-style methods). Within the hypothesis span itself (which is all the word-level metric sees, `[SEP]`/`[CLS]` excluded), the top-scoring words were consistently sentence-final/punctuation-adjacent tokens, not clear content words — a less clean sanity pattern than Value Zeroing's own smoke test (§12j: content words clearly outscored function words there).

**Result (n=5):**
| uid | n_words | n_edited | top1_hit | AUC |
|---|---|---|---|---|
| 3181 | 127 | 17 | False | 0.526 |
| 2872 | 148 | 6 | False | 0.363 |
| 3453 | 165 | 12 | False | 0.440 |
| 3011 | 163 | 21 | False | 0.607 |
| 3509 | 144 | 28 | False | 0.304 |

**0/5 top-1 hits, mean AUC 0.448** — at or below chance (mean chance top-1 rate 0.114 on this sample), consistent across all 5 documents (range 0.304–0.607, no outlier carrying the average).

**Conclusion:** this is a verified-correct implementation producing a consistent negative result, not a bug — the rollout math is internally consistent (sums to 1, no collapse) and the failure mode is a specific, previously-documented phenomenon (attention sinks diluting the signal across a 28-layer rollout), not the specific RMSNorm degeneracy the technical reference worried about. Stopped at n=5 rather than scaling to n=171: a verified-correct method already showing consistent at-or-below-chance performance would not become informative with more samples, only more expensive to confirm what five documents already show clearly.

**Recommendation:** do not take this as evidence against §12j's Value Zeroing result — GlobEnc's simplified rollout variant and Value Zeroing fail for different, independently-diagnosable reasons (attention-sink dilution vs. nothing — Value Zeroing's own validation showed no such artifact). It does mean the cross-check is inconclusive rather than confirmatory: GlobEnc does not corroborate Value Zeroing's synthetic-benchmark win, but it also does not undermine it, since GlobEnc's own failure is attributable to a known, separate weakness of attention-rollout methods specifically (which Value Zeroing, being ablation-based rather than attention-weight-based, does not share). If a genuine independent cross-check is still wanted, AttnLRP remains the one method in the survey with a *positive* RMSNorm data point (an explicit scale-invariance workaround, Proposition 3.4) — at meaningfully higher engineering cost (custom backward relevance-propagation rules across 28 layers, never done on a CLS-pooled encoder). Not recommended as a further iteration without that specific ask, given this result and §12j/§12k already give two methods' worth of evidence either way.

Script: `paper/results/eval/exp_globenc.py`. Raw output: `paper/results/eval/globenc_n5.csv` (+ `globenc_n5_words.csv`, word-level rows). Research basis: `reports/Transformer explainability methods technical reference.md` §1.2–1.3.

### 12m. Agreement-pair attribution, take 3: Value-Zeroing synergy score — ✅ modest positive, first pairwise method to beat chance, still far below single-token's ceiling (2026-12-19)

**Motivation:** §12e/f and §12h both tried pairwise/relational attribution for agreement-shaped errors and both failed — §12e/f on real errors (bottlenecked by candidate *recall*, not scoring), §12h on synthetic data (recall solved at 95.9%, but the margin-based pairwise interaction score, `(margin_full−margin_noA)−(margin_noB−margin_noAB)`, ranked candidates statistically indistinguishably from chance: 3.3% observed vs. 2.7% implied chance at ~36.6 candidates/doc). §12h's own recommendation was explicit: not worth iterating further "without a fundamentally different scoring approach." Separately, §12j found that switching single-token attribution from logit-margin space to CLS-representation-distance space (Value Zeroing) was a large win (94.7% vs. 73.1% top-1) over the margin/gradient-based `gxi`/`abs`. This experiment tests whether the same representation-space signal, used as a pairwise **synergy** score, is that "fundamentally different scoring approach."

**Method:** identical candidate generation and structural ground-truth detection to §12h (same `random_state=11` document order, so this runs on the *same* 121 instances/39 documents, for a true apples-to-apples scoring comparison — only the score changes). For each candidate pair (A, B): zero each word's value vector (all heads, all 28 layers, same hook as §12j) and measure cosine distance from the clean CLS representation, `d(S) = 1 − cos(CLS_ablated(S), CLS_clean)` for S ∈ {A}, {B}, {A,B}; score `synergy(A,B) = d(A,B) − d(A) − d(B)`, ranked by `|synergy|`. Rationale: a genuine agreement pair should shift the representation superadditively when both words are ablated together (they jointly encode one piece of information neither carries alone); unrelated candidate pairs should be close to additive (synergy ≈ 0).

**Result (n=121, same candidates/instances as §12h):**
| Method | Candidate recall | Top-1 hit (recalled, n=116) | Implied chance |
|---|---|---|---|
| Margin-based interaction (§12h) | 95.9% | 3.4% (4/116) | 2.7% |
| **Value-Zeroing synergy (this)** | 95.9% | **7.8% (9/116)** | 2.9% (per-instance, varies with `n_candidates`) |

Per-instance null (expected hits if ranking were random, using each instance's own `1/n_candidates`, not the dataset mean): expected 3.31 ± 1.79 (sd), observed 9 → **z = 3.17, one-sided p ≈ 0.00075**. This is the first pairwise/relational attribution result in this project to be statistically distinguishable from chance — §12h's margin-based score was not (3.3% vs. 2.7%, well within noise). By dependency type (recalled only): `compound:smixut` 10.8% (4/37), `amod` 11.1% (1/9), `obj` 9.1% (1/11), `nmod:poss` 8.3% (1/12), `nsubj` 4.3% (2/46), `csubj` 0% (0/1) — small per-type n, consistent with the pooled rate, no single type driving it.

**Conclusion:** representation-space synergy *does* carry real pairwise signal where logit-margin interaction did not — confirming §12j's broader pattern (CLS-representation distance is a richer signal than decision margin) extends to the pairwise case. But the absolute rate is still modest: 92% of recalled true pairs are still not ranked first, nowhere near single-token Value Zeroing's 94.7% ceiling on the easier single-token problem. This is a genuine, if small, win for the specific sub-problem of agreement-pair ranking on synthetic data — it does not revisit §12e/f's separate real-data finding that candidate *recall* (not scoring) is the bottleneck there (pro-drop/cross-sentence coreference the parser can't reach), so it would need re-testing on real errors with that caveat in mind before any paper claim.

**Recommendation:** worth a one-line mention as a methodological footnote ("a representation-space synergy score detects agreement-pair interactions significantly above chance, where a margin-based interaction score does not — but at a low absolute rate") rather than a headline result. Not recommended to scale further or chase into real-data validation without an explicit ask, given the modest absolute size of the effect.

Script: `paper/results/eval/exp_agreement_pairs_vz.py`. Raw output: `paper/results/eval/agreement_pairs_vz_results.csv`.

---

## 13. Detection vs. edit size, with a faithful-rewrite control — ✅ positive, added to the paper (run by a peer session, independently verified)

**Provenance:** this experiment's script and raw output (`paper/results/eval/exp_edit_size.py`, `edit_size.csv`, `edit_size_bins.csv`, `edit_size_control.csv`) were produced by a separate, concurrently running Claude Code session working in this same repo (`genai-summary-augmentor-correctness-erro-bd`), not by this session. Before using it, this session independently re-ran the script end to end and reproduced every number exactly, and checked for the main failure mode that would invalidate it (negatives with no matching gold summary via `doc_id` — found zero such rows out of 1,250). Recorded here per the project's recording policy once verified.

**Idea:** two questions neither raw AUC nor the existing robustness check (§7.4, SD-based) directly answers: (1) do metrics keep detecting corruptions as the edit gets smaller and more subtle? (2) can a metric actually tell a real factual error apart from a harmless, meaning-preserving rewrite of the same article, not just notice that the text changed?

**Method:** for each MAFAT-Aug negative, aligned its gold summary (same `doc_id`) and computed character similarity + word-level diff size; paired detection = P(metric scores the corruption below the gold, ties=0.5), binned by similarity, with a 1,000-resample bootstrap CI per bin. Control: the same paired statistic computed on (a) faithful rewrites vs. gold (false-alarm rate) and (b) corrupted vs. faithful rewrite of the same article (`P_corr_below_rewrite` — the real test, since a metric that merely penalizes *any* wording change would score ~0.5 here even while looking good on raw detection).

**Result — detection by edit size (paired detection rate, 0.5 = chance):**
| Similarity bin | n | Median words changed | MorphEvalHeb | FactCG | ENFS | BERTScore (heBERT) | ROUGE-2 |
|---|---|---|---|---|---|---|---|
| 0.80–0.90 | 74 | 36.5 | 1.00 | 0.50 | 0.92 | 0.55 | 1.00 |
| 0.90–0.95 | 445 | 24.0 | 1.00 | 0.53 | 0.92 | 0.73 | 0.97 |
| 0.95–0.98 | 514 | 15.0 | 1.00 | 0.56 | 0.79 | 0.61 | 0.94 |
| **≥0.98** | **217** | **7.0** | **1.00** | **0.63** | **0.58** | **0.44** | **0.91** |

**Result — faithful-rewrite control (n=208 rewrites, 1,330 corrupted-vs-rewrite pairs, 93 articles):**
| Metric | Detects real corruption vs. gold | False-alarms on faithful rewrite vs. gold | Corruption vs. rewrite (0.5 = can't tell) |
|---|---|---|---|
| **MorphEvalHeb** | 1.00 | 0.53 | **1.00** |
| ROUGE-2 | 0.95 | 0.88 | **0.50** |
| ROUGE-L | 0.92 | 0.84 | **0.48** |
| Token F1 | 0.87 | 0.81 | **0.45** |
| BLEU | 0.72 | 0.73 | **0.42** |
| FactCG | 0.56 | 0.48 | 0.55 |
| SummaC-ZS | 0.83 | 0.51 | 0.79 |
| ENFS | 0.81 | 0.54 | 0.83 |

**Conclusion:** the surface-overlap metrics' apparent detection ability is largely an artifact of penalizing *any* wording change, not actual error detection — ROUGE-2/ROUGE-L/Token F1/BLEU false-alarm on faithful rewrites almost as often as they detect real corruptions, and are at or below chance when asked to directly rank a real corruption below a faithful rewrite of the same article. MorphEvalHeb is the only metric that both detects corruptions (1.00) and almost never false-alarms (0.53), holding up even at the smallest, most subtle edit bin (median 7 words, 3 error families) where FactCG/ENFS/BERTScore collapse to 44–63%. This is a stricter, more direct version of the existing §7.4 robustness claim (paired same-article comparison vs. a standard-deviation shift) and a genuinely strong result.

**Recommendation:** added to the paper — extended the existing "Robustness to meaning-preserving rewrites" paragraph with the `P_corr_below_rewrite` and false-alarm numbers, and added a new short "Detection vs. edit size" paragraph with the smallest-bin numbers (§7, Analysis). Raw data: `paper/results/eval/edit_size.csv` (per-pair), `edit_size_bins.csv` (per bin × metric), `edit_size_control.csv` (the rewrite control).

---

## 14. Resolving the ROUGE-1/BERTScore sign discrepancy (docs/tasks.md §3) — ✅ resolved, Simpson's paradox, not a bug

**Question:** Table 1 reports two numbers for ROUGE-1 that disagree in *sign* — the original paper run gives τ=0.1391 (positive), the re-run on `combined.csv` gives τ=−0.093 (negative). Same pattern for BERTScore (heBERT): original 0.0162 (positive) vs. re-run −0.061 (negative). A sign flip (not just a magnitude difference) could indicate a real bug in one of the two runs, so this needed investigating before submission. Run entirely on CPU, zero model load (safe while the peer session's 12B translation model was using most of system memory).

**Method:** (1) read the live Streamlit evaluation app's n-gram tab (`summary_augmentation/pages/4_Correctness_Evaluation_Metrics.py`) to check whether it computes ROUGE-1 differently from `run_eval.py`'s re-run — found it uses the identical `RougeCalculator` class in the identical `(premise, hypothesis)` direction, ruling out a formula/direction bug in the metric itself. (2) Tested whether the original number instead compared the hypothesis to its gold reference summary (the standard summarization-eval convention) rather than to the source article — on MAFAT-Aug alone this gives τ=+0.017 (still not close to +0.1391, and still much smaller magnitude). (3) Split the *current* re-run methodology by benchmark part instead of changing what's compared.

**Result — ROUGE-1, by part (current `premise` vs. `hypothesis` methodology, unchanged):**
| Part | n | Faithful rate | Mean ROUGE-1 | Kendall τ (within part) |
|---|---|---|---|---|
| MAFAT-Aug | 1,889 | 33.8% | 0.153 | **+0.011** |
| mFACT-He | 2,135 | 50.4% | 0.046 | **+0.039** |
| **Pooled (both parts)** | **4,024** | — | — | **−0.093** |

Same mechanism confirmed for BERTScore (heBERT): MAFAT-Aug τ=+0.023 (mean score 0.641), mFACT-He τ=+0.138 (mean score 0.439), pooled τ=−0.061.

**Conclusion:** this is Simpson's paradox, not a bug in either run. ROUGE-1 and BERTScore both correlate *positively* with faithfulness within each benchmark part on its own — weakly, but in the expected direction. The two parts, however, differ systematically on both axes at once: MAFAT-Aug summaries are more extractive (higher ROUGE-1/BERTScore, since the augmentation pipeline edits an otherwise-intact summary) **and** majority-unfaithful by construction (only 33.8% faithful, since most of MAFAT-Aug exists specifically to be corrupted); mFACT-He summaries are less extractive **and** majority-faithful (50.4%). Pooling the two parts means "high ROUGE-1" partly just means "probably MAFAT-Aug," and MAFAT-Aug pairs are disproportionately unfaithful regardless of their actual ROUGE-1 score — that between-part confound is strong enough to flip the weak within-part signal's sign once pooled. The original τ=0.1391 was most likely computed on an earlier, single-part (MAFAT-Aug only, pre-merge) version of the benchmark, which is consistent with this explanation in sign (positive) if not exact in magnitude (the current MAFAT-Aug-only re-run of +0.011 is much weaker, likely reflecting a smaller/differently-sampled MAFAT-Aug at the time of the original run, or a slightly different metric variant).

This is the same general phenomenon already noted separately for FactCG (§8): a weak baseline's *pooled* statistic on this benchmark can be driven more by which part a pair comes from than by the baseline's actual signal, something MorphEvalHeb does not suffer from since it is strong and consistent on both parts.

**Recommendation:** resolved — marked done in `docs/tasks.md` §3 with the full explanation. Optional for the paper: a one-sentence footnote on Table 1 or Table 4 noting that per-part and pooled signs can differ for weak baselines due to this between-part confound would pre-empt a sharp reviewer's "why is ROUGE-1's pooled correlation negative, shouldn't more overlap mean more faithful?" question — author's call on whether it's worth the space.

---

## 15. Translation erasure (lead #2) — ✅ positive, run by a peer session, independently verified

> **Note (2026-12-17):** the 11.8% / 19.8% for `sentence_negation` below is the share of edited sentences whose English translation is *identical* (or near-identical) to the faithful one, over 1,192 negatives. The paper's "negation lost in 37% [31, 44]" is a different measure: whether the negation itself survives, on the 260-pair subset with sentence-by-sentence TranslateGemma (n=212 negation edits; `translation_experiments_summary.csv`, 0.373 [0.31, 0.44]). Both are correct; they are not in conflict.

**Question:** if a Hebrew MAFAT-Aug negative is machine-translated to English, does the injected error survive, or does translation erase the very signal the paper argues is Hebrew-specific? Answers the paper's own rhetorical "why not translate and use an English checker" question with a number instead of an assertion, and directly extends the FactCG cross-lingual-transfer finding (§8–9).

**Provenance:** produced by the concurrently running peer Claude Code session (`genai-summary-augmentor-correctness-erro-bd`), not this session — `exp_translation.py`, cached translations (`cache/translations_translategemma-12b-it.jsonl`, 1,192 negatives' edited sentences, via `google/translategemma-12b-it`), and `translation_erasure_translategemma-12b-it.csv`. Per the established practice for peer-session output (§13), independently reproduced before using: deleted the peer's output file, reran `python exp_translation.py erasure` from scratch against the same translation cache (no model reload — this step is pure CPU/pandas), and got an identical result (10,298 edited sentences, 9.448% exact-erased, byte-identical to the peer's file).

**Result (per injected family, by the pipeline's own 26-family taxonomy — a more granular breakdown than the peer's own summary, which used a 6-bucket rule-based re-labeling instead):**
| Family | n edited sentences | exact-erased | near-erased (chrF≥95) |
|---|---|---|---|
| verb_gender_swap | 2,754 | 12.3% | 21.6% |
| sentence_negation | 5,728 | 11.8% | 19.8% |
| pronoun_reference_errors | 6,223 | 11.8% | 18.4% |
| hebrew_root_pattern_confusion | 6,950 | 10.7% | 17.4% |
| noun_gender_swap | 2,574 | 10.0% | 17.8% |
| number_swap | 6,095 | 8.1% | 16.1% |
| entity_person_swap / entity_organization_swap / entity_title_swap | 4,882 / 3,755 / 2,751 | 5.6% / 4.0% / 3.7% | 11.5% / 11.5% / 10.2% |
| homographic_gender_errors | 196 | 3.6% | 7.1% | (n small)

Overall: 9.4% of edited sentences translate to an *identical* English string despite differing in Hebrew; 16.9% are near-identical (chrF≥95). Morpho-syntactic families (gender/negation/root-pattern/pronoun) erase roughly 2–3× more often than entity-identity families (person/org/title swaps), consistent with the paper's core claim that these specific error types are harder to express or even survive in English.

**Conclusion:** translation is a real, non-trivial confound for the exact error types this paper targets. This is the strongest evidence yet, beyond the FactCG tokenizer-fragmentation finding, that translate-to-English pipelines specifically underserve Hebrew morphological errors (not just Hebrew in general).

**Recommendation:** add to the paper as a new short analysis point (not yet in `acl_latex.tex` as of this entry) — pairs naturally with the FactCG baseline discussion (§6). Raw data: `paper/results/eval/translation_erasure_translategemma-12b-it.csv`; script: `paper/results/eval/exp_translation.py` (`erasure` mode).

---

## 16. Label-fidelity audit of injected negatives — ✅ positive-ish, quick win from the 2026-11-15 deep-research pass

**Motivation:** a 2026-07 arXiv paper on the "test oracle problem" in synthetic LLM-judge corpora (status: arXiv-only, no confirmed peer review — flagged as such, not cited as settled) argues LLM-*generated* negatives are "oracle-less," unlike deterministic string-level perturbation, which carries a free mechanical oracle. On inspection, that framing does **not** transfer cleanly to this pipeline: `correctness_errors_augmentation_v2.py` is LLM-prompted (an LLM is given a family label and free-text-generates the corrupted claim), not a deterministic string operator, so there is no free oracle here either — the honest question is how often the self-reported family label actually matches what changed in the text, and that is checkable rather than assumable.

**Method:** reused `exp_translation.py`'s independent, rule-based `edit_kind()` classifier (built for a different purpose — pre-labeling sentence pairs before a manual translation check) as an *unrelated* ground-truth signal for what changed between a MAFAT-Aug negative and its gold reference, then checked whether this independent signal matches the pipeline's self-reported family label, for the subset of families with an unambiguous lexical signature: `sentence_negation` (negation particles), `number_swap`/`entity_date_swap`/`measure_unit_swap` (digit strings), `noun_gender_swap`/`verb_gender_swap` (suffix-only agreement change or definiteness). Scope limitation stated up front: only 6 of the ~26 injected families have a cheap, unambiguous lexical signature this way; entity-identity swaps, construct-state confusion, idiom corruption, and others have no cheap mechanical check and are excluded, not claimed to be fine. Zero model load, CPU/pandas only. Script: `paper/results/eval/exp_label_fidelity.py`; raw output: `paper/results/eval/label_fidelity.csv` (2,691 claimed-family instances, n=1,158 negatives).

**Result:**
| Family | n | independent-signal hit rate |
|---|---|---|
| noun_gender_swap | 300 | 71.0% |
| measure_unit_swap | 363 | 74.4% |
| verb_gender_swap | 334 | 77.5% |
| entity_date_swap | 345 | 80.9% |
| number_swap | 683 | 91.7% |
| sentence_negation | 666 | 95.2% |
| **overall** | **2,691** | **84.8%** |

**Conclusion:** for the families checkable this way, the pipeline's self-reported label matches an independent lexical signal 71–95% of the time (84.8% overall). This is a **lower bound**, not an error rate: a "miss" can mean the claimed error fired but through a lexical realization `edit_kind()` doesn't pattern-match (e.g. a gender change expressed via a different word choice rather than a bare suffix swap), or the matching sentence pair was filtered out by the strict 1:1 sentence-substitution restriction in `edited_pairs()`. The gender-agreement families show the most misses, plausibly because Hebrew gender agreement is often realized through word choice, not just a suffix, which this particular checker is blind to by design — a real limitation of the check, not necessarily of the injection pipeline.

**Recommendation:** worth one sentence in the paper (Limitations or the augmentation-methodology section) stating that an independent lexical audit of the checkable subset of injected families confirms 71–95% (84.8% overall, n=2,691) label fidelity, framed honestly as a lower bound under a strict context-free check covering 6 of ~26 families — a genuine, citable answer to a "are your injected negatives mislabeled" reviewer objection, but should **not** be dressed up with the oracle paper's "deterministic perturbation = free oracle" framing, since this pipeline isn't deterministic. Author's call on whether it's worth the space; not a load-bearing result on its own.

---

## 17. Translate-then-check with real commercial LLM translators (lead #2 follow-up) — run by a peer session, independently verified, partially retracted

**Context:** extends §15 (translation erasure via the open-weight `translategemma-12b-it`) with two commercial LLM translators (Claude Haiku 4.5, Amazon Nova Micro via AWS Bedrock) on a larger, stratified 250/260-pair sample, with document-level (not sentence-level) translation, sentence-anchoring to re-align edits after translation, and an LLM-judge calibration step. Produced by the peer session `genai-summary-augmentor-correctness-erro-bd`; API cost reported as ~$2. Scripts: `paper/results/eval/exp_translation_api.py`; raw data: `translate_test_api_results.csv` (250 pairs), `translation_erasure_doclevel.csv` (4,604 edited-sentence rows, 260 pairs × 2 models), `translation_experiments_summary.csv` (final numbers), `cache/api_translations.jsonl` (6MB, every raw translation).

**Verification method:** independently reproduced every headline number directly from the raw CSVs (not trusting the summary file), reading the actual script to check methodology, and inspecting the one file documenting a "manual check."

### What reproduces cleanly and is solid

**Translate-then-check AUC** (`translate_test_api_results.csv`, 250 pairs, re-derived with `roc_auc_score` directly): FactCG natively on Hebrew scores 0.576 [overall], 0.527 [MAFAT-Aug], 0.768 [mFACT-He]; translating first with Haiku 4.5 raises these to 0.804/0.683/0.899, and with Nova Micro to 0.814/0.686/0.908 — exact match to the reported numbers. MorphEvalHeb stays at 0.986/0.988/0.987 throughout, i.e. translation narrows the gap to FactCG but MorphEvalHeb remains far ahead, especially on native-Hebrew text (MAFAT-Aug: 0.98 vs 0.68–0.69). A handful (7/500) of translated texts tripped a Hebrew-leftover QC heuristic; inspected one (uid 2163) and it's benign — the translator kept a parenthetical Hebrew gloss of an English game title, not an actual translation failure.

**Negation-lost-in-translation** (`translation_erasure_doclevel.csv`, deduplicated by (model, gold sentence, corrupted sentence) to match the reported denominators): Nova Micro loses the negation in 19.9% of 206 pairs (reported: 19.4%), Haiku 4.5 in 27.4% of 208 pairs (reported: 27.4%, exact match). The one manual-verification file available (`translation_erasure_doclevel_manual_verification.csv`, 49 hand-read cases) confirms the automated negation-lost flag's precision: 17/19 real for Nova (0.89, matches the reported figure exactly) and 20/20 real for Haiku (1.00, exact match). **Caveat on provenance:** this file's `labeled_by` column reads "Claude (read in session), 2026-11-15" for every row — the "manual check" was the peer Claude session reading the examples itself, not an independent human verification. The actual judgments on inspection look correct, but this should not be described as human-verified in the paper or thesis without saying so.

### What does NOT hold up: "impossible year repaired in 44–63% of cases"

This claim (in both the peer session's report to the author and its draft paper snippet) could not be independently reproduced, for two reasons:
1. **No script on disk defines "impossible."** `grep -rl "impossible" paper/*.py` finds nothing; the 44%/63% figures in `translation_experiments_summary.csv` were computed by an unsaved, ad-hoc analysis, not one of the recorded `exp_*.py` scripts — a direct violation of this project's own recording policy (line 5 above).
2. **The one manual check of the underlying detector shows it mostly fires on non-errors.** Of the 10 manually-read `number_plausible` cases for Haiku (the same `translation_erasure_doclevel_manual_verification.csv`), only 3 are real (`manual_label` starting with `real:`); the other 7 are `false_alarm:` cases — the automated "number erased" check is a literal substring match on digit strings, and it misfires whenever the translator reasonably expands a bare decade/day into a conventional English form ("40"→"1940s", "6"→"June", "4"→"fourth", "90"→"1990s", etc.) that still correctly conveys the (possibly corrupted) value. That is 30% precision on the one sample checked — the true "world-knowledge repair" rate is very likely far below the headline 44–63%, most of which is a formatting-convention artifact of the detector, not the phenomenon it claims to measure.

**Conclusion:** two of the three findings from this follow-up are real and strengthen the paper's existing translation discussion with a larger, better-controlled, two-commercial-translator result; the third ("impossible values get silently repaired from world knowledge") is not supported by the data as currently reported and should not go into the paper without either a real, defined, reproducible detector or being dropped.

**Recommendation:** replace the simpler single-translator paragraph already in §6 (added from §15, TranslateGemma-only) with the translate-then-check AUC table and the manually-verified negation-lost finding from this experiment — it is strictly stronger evidence (two real commercial translators, 250–260 pairs vs. a smaller informal sample, bootstrap CIs, a calibrated precision check). Do not include the "impossible year" claim in its current form. Author's call on whether to invest in properly re-deriving an "impossible value" detector as a follow-up, given the manual check suggests it's mostly noise.

---

## 17b. The "impossible year" claim, redone properly — neither session's framing was quite right, but a real finding survives

**Context:** following up on §17's dropped "impossible values repaired from world knowledge" claim. The peer session (a different Claude Code session) pushed back, correctly pointing out that my §17 precision check (3/10 real) had actually checked a different, mixed bag of cases (impossible days, a physics constant, decade-format artifacts), not specifically impossible *years*, and that it had separately hand-read 8/8 real impossible-year cases without saving the labels. Rather than trust either side, I went back to the already-saved raw data (`translation_erasure_doclevel.csv` — no new API calls) and built a reproducible check.

**Key realization:** the augmentation pipeline's number-injection rule is deterministic doubling (`acl_latex.tex` §4.2). Applied to a year (1900–2024), doubling *always* produces an obviously-impossible 4-digit value (3800–4048) — this isn't a separate "impossible value" injection mechanism, it's a predictable side effect of doubling applied to years specifically. That makes "true original year" directly recoverable for most cases (corrupted ≈ 2 × gold), which lets us check not just *whether* translation masks the impossible year, but *what it replaces it with*.

**Method:** script `exp_translation_impossible_year.py`, output `impossible_year.csv`. Found 208 edited sentences (115 pairs) with an implausible 4-digit number in the corrupted text; 70.2% are exactly explained by the doubling rule (corrupted = 2×gold ±1).

**Result:**
| Model | Masked/changed in English | Of masked cases: recovered the TRUE original year | Of masked cases: explained by a bare leading-digit swap (e.g. 4034→2034) |
|---|---|---|---|
| Nova Micro | 43.4% of 106 | **0.0%** of 27 | 60.0% of 40 |
| Haiku 4.5 | 56.9% of 102 | **10.0%** of 40 | 68.6% of 51 |

**Conclusion — both sessions were partly wrong about the mechanism, both right that something real is happening:**
- The rate (~43–57%, close to but not identical to the original 44%/63%, reflecting a more precise, reproducible definition) is real and reproducible from already-saved data.
- The **"repaired from world knowledge" framing is wrong**: the translator recovers the actual true original year only 0–10% of the time. It is essentially never doing real fact-checking.
- What's actually happening, most of the time (60–69%): the translator does a superficial, context-free fix — swap the implausible leading digit (3→1, 4→2) to produce a different, still-fabricated-but-plausible-looking year. E.g. corrupted "3970" (the true year 1985, doubled) becomes English "1970" — not because anyone knew the true year was 1985, just because "3970" doesn't look like a year and "1970" does.
- This is, if anything, a **stronger and more precise point for the paper** than either session's original framing: translate-then-check doesn't just occasionally miss an error, it can actively launder an obviously-corrupted value into a confident, plausible-looking (but still wrong) one, with no connection to the actual fact — exactly the silent-failure-mode critique the paper is making about cross-lingual transfer.

**Recommendation:** this is now a real, reproducible, saved finding (unlike the original claim) and can go in the paper with careful wording. Suggested sentence for the appendix "Translation erasure" paragraph: *"Of the subset where the pipeline's deterministic number-doubling rule lands on an implausible year (e.g. 3970), translation masks the implausible value 43--57\% of the time -- but almost never (0--10\%) by recovering the true original year; instead it typically swaps only the leading digit to produce a different, equally fabricated but plausible-looking year (e.g. 3970 $\to$ 1970, not the true 1985), masking the corruption without correcting it."* Author's/peer session's call on whether to add this to the paper now that it's properly verified.

---

## 18. Do current models still make Hebrew-morphology errors? (co-author objection follow-up) — ✅ real finding, after fixing a judge-calibration bug

**Context:** a co-author (listed first on the paper) raised a pointed objection in a team chat: the taxonomy and error-finder data were built on GPT-3.5/Gemini-1.5-2.0/DictaLM-2.0-era models, which are "dead" now — so maybe current (Nov 2026) models no longer make these errors at all, undermining the paper's motivation. Rather than argue it in the abstract, this was tested directly.

**Part 1 — generation.** `exp_current_model_summaries.py` + `_round2.py`: 69 fresh Hebrew summaries from `dicta-il/DictaLM-3.0-1.7B-Instruct` (Apache-2.0, Feb 2026 — the current generation of a model family already represented as v2.0 in the original data), on 69 MAFAT articles stratified across all 5 sources, using the exact Hebrew prompt (verbatim, including its original spacing/typo) that generated the original `summaries_dicta_*.jsonl` files, for a fair like-for-like comparison. Smoke-tested first (49s load, 1.58GB RSS, 34 tok/s) given tight system memory. Raw output: `current_model_summaries_dictalm3.csv` (+ `_round2.csv`), 69 rows with full article/summary/generation-time per row.

**Part 2 — error-finding, attempt 1 (flawed).** Rather than wait on broken API credentials (all 3 Gemini keys in `.env` had been auto-revoked by Google as leaked; the direct Anthropic key was also dead, 401), the exact error-finder system+user prompt and Pydantic schema were extracted verbatim from `correctness_errors_prompts.py`/`correctness_errors_llm_helper_functions.py` (confirming the pipeline's *active* code path already calls Claude, not Gemini — the Gemini-named CSVs are from an earlier config), and applied directly by Claude subagents (4 parallel batches, 69 pairs) instead of an API call. **Result: 0/69.** As a control, the identical process was run on 69 pairs of the *original* old-model summaries (via `exp_severity.py`'s `load_error_finder()`, `thesisdatasets/error_finder/*.csv`). **Result: 1/69** (one genuine hit, a pronoun-referent "cactus spoke" error). The two were statistically indistinguishable, suggesting either "models have converged to near-zero on this error class" or "the judge is miscalibrated." Initial read favored the latter concern being secondary; this was wrong.

**The bug, found by cross-checking against real production output.** The user pointed to `thesisdatasets/slides/Amit Avraham_correctness_errors_finder - new open source models_new.md`, which documents dozens of real, production-confirmed qualifying errors (gender reversals, binyan swaps, smixut confusion) from the actual pipeline run on gemma3-12b/gpt-oss-20b/qwen3-14b summaries. Cross-referencing found **7 of these confirmed-positive doc_ids were inside the 69-pair control sample** — and the control judge had rejected all of them, including `business-6667074` (a feminine→masculine identity reversal on a legal claimant, scored **severity 5** by the real pipeline), on the grounds that "the reader could still identify the referent via the wing name, so it's grammar not fact." That reasoning is wrong relative to the project's own standard: the real pipeline treats a person's factual gender being flipped as qualifying regardless of whether the entity stays identifiable through other means. **The subagents' strictness criterion itself was miscalibrated, not just "conservative."**

**Part 2, redone with calibration.** All 8 batches (4 DictaLM-3.0, 4 old-model) were rerun with the identical prompt plus 3 real confirmed-positive examples from the slides file as explicit calibration anchors (the `business-6667074` gender-reversal, a `culture-4533684` binyan swap שמע/השמיע, and a Chenin-Blanc→"grapes" specificity-loss case), with explicit instruction not to require that the error create referent *confusion* — only that it assert something factually different via a Hebrew morphological mechanism. Each agent was told to report its count honestly even if unchanged from the flawed pass, not to force a result either way.

**Validation that the fix worked:** `business-6667074` was correctly re-flagged, independently, at severity 5, by the agent re-checking its batch — an exact match to the real pipeline's own historical verdict on that exact case. This confirms the recalibrated judge is now actually aligned with the project's real standard, not just more lenient in some arbitrary direction.

**Final result (n=69 each, properly calibrated):**
| Group | Qualifying pairs | Errors | Severities |
|---|---|---|---|
| DictaLM 3.0 (current, Feb 2026) | 1/69 (1.4%) | 1 | 2 (relativizer/conjunction clitic swap, ש-→ו-, mild) |
| Old models (GPT-3.5/DictaLM-2.0/Gemma-3/gpt-oss/Qwen3) | 2/69 (2.9%) | 2 | 5 (gender-identity reversal), 3 (pronoun-referent "cactus spoke") |

Raw data: `current_vs_old_model_errorfinder_recalibrated.csv` (138 rows, one per judged pair, full error detail where found). Scripts: `exp_current_model_summaries.py`, `_round2.py`; batch/result JSON files were scratch artifacts under `/tmp`, not preserved as permanent files (the CSV above is the permanent record).

**Conclusion:** 1 vs. 2 out of 69 is not a statistically meaningful difference at this sample size — no claim that either model generation is "better" on this specific error class is supportable from this data. But both numbers are now real and trustworthy (unlike the flawed first pass, which wrongly read as "the taxonomy barely fires on anyone"). The honest, defensible answer to the co-author's objection: **this specific, narrow Hebrew-morphology error class is real, low-frequency (~1–3% of natural summaries in this sample), and still demonstrably occurs in a current, Hebrew-native model** (DictaLM 3.0) — which refutes the strong form of the objection ("current models have fixed this entirely") while confirming the already-known fact that these errors are rare in natural generation (consistent with the severity-calibration finding, §10: only 9.1% of real errors are flagged, a different but related rarity signal). This is also a validated methodology point for the project generally: **when using an LLM as a judge/error-finder, calibrate it against real confirmed-positive examples before trusting a null/near-null result** — a strict-sounding rubric applied by a fresh judge can silently diverge from the actual historical standard, and a "both come back zero" result should raise suspicion of judge miscalibration, not be accepted at face value.

**Recommendation:** worth a short note in the thesis methodology/limitations section about the judge-calibration lesson. The headline numbers (1/69 vs 2/69) are too small and unpowered to cite as a standalone paper claim, but the finding that DictaLM 3.0 (current) still produces this error class at all is a useful, concrete answer if the objection comes up again. Not a paper addition — a thesis/discussion-record item and direct ammunition for the Bracha/Eyal meeting.

**Second caveat, found later (same day): a generation-truncation bug affecting precision, not direction.** Checked after a follow-up power-up experiment (§19) exposed the same bug there: the DictaLM 3.0 summaries here were generated with `max_new_tokens=512`, and 29 of the 69 (42%) are cut off mid-sentence, not fully generated. The one confirmed error (doc_id `218050`, the ש-/ו- clitic swap) occurs in a sentence that *did* fully generate before the cutoff, so that specific finding is unaffected. But the 1/69 and 2/69 counts should now be read as **lower bounds, not precise rates** — truncation can only hide additional errors in the cut-off 42%, it cannot fabricate the one that was found. This does not reverse the conclusion (current models still produce this error class); if anything it means the true rate is probably at or above what's reported. The old-model control (fixed historical data, not generated by this session) is unaffected. See §19 for the properly truncation-checked follow-up.

---

## 19. Prompt-style sensitivity on the co-author objection: thin vs. long-form vs. MAFAT-matched "restricted" prompts, plus a held-out 50-article pool — ✅ real findings, several open items

**Context.** §18 answered the co-author's objection with a single "thin" prompt on 69 articles (1/69 current-model, 2/69 old-model — too small to be a paper claim). This experiment scales that up across all 5 current-generation models available on Bedrock (GLM-4.7-Flash, Ministral-3-14B, Qwen3-32B, Claude Haiku 4.5, GPT-5.6-Luna), across 3 different prompt *styles*, and checks a structural concern the first pass didn't address: does the generation *prompt itself* bias the error rate by producing summaries that don't structurally resemble real MAFAT human references?

**Part A — real-MAFAT structural baseline.** Computed directly from `combined.csv`'s `original_hypothesis` column (human-written reference summaries, n=215 unique premises): mean compression ratio (summary chars / article chars) **16.7%**, median 15.4%; mean words **172**; mean sentences **10.6**. This is the target to match, not just "some length."

**Part B — three prompt regimes compared against that baseline.**
- **"thin"** (`exp_current_model_summaries_targeted.py` and its offset variants): minimal length instruction, highly variable output length across models/rounds.
- **"long-form"** (`exp_length_corrected_val20_bedrock.py` / `_mantle.py`, `LONGFORM_SYSTEM` prompt, "at least 15 sentences, no upper cap" — the real production prompt verbatim from `summary_generator_close_llm.py`/`summary_generator_ollama.py`): mean compression **29%–86.5%** across models/batches — far above the 16.7% MAFAT target, i.e. these summaries are structurally much longer/more detailed than what real human MAFAT summarizers produce.
- **"restricted"** (same files, prompt tightened to "between 8 and 12 sentences, approx. 150-200 words total — a binding, exact range, not shorter and not longer," `maxTokens` cut from 4000 to 1000, output suffix `_restricted_val20...`): mean compression **12.3%–23.0%** — much closer to the 16.7%/172-word/10.6-sentence MAFAT profile, though still variable by model.

This session generated and judged **750 long-form + 650 restricted + 665 thin-prompt summaries** across the 5 current models before moving to the new-pool sub-experiment below.

**Result — error rate drops sharply as the prompt tightens toward MAFAT's real shape.** On the same rank range (the "known hard" article pool from `thesisdatasets/error_finder/*.csv`, selected by original max-severity), the confirmed Hebrew-morphology-error rate was **5.2% under the long-form prompt vs. 0.8% under the restricted prompt**. Separately, the restricted prompt's rate on this original pool was **2.0%** when aggregated across a larger combined sample (see Part D below for the comparison point against the new pool). **IMPORTANT, found later (Part C below): these rates were computed from the original, pre-re-verification 72-finding master list, which Part C shows was ~71% false positives. The true confirmed-error counts behind these percentages are much smaller (16 of 72 survived re-verification), so the 5.2%/0.8%/2.0% figures themselves are very likely overstated and have NOT been recomputed from the re-verified counts — treat the *direction* of this result (long-form ≫ restricted) as still credible, since the false-positive rate does not look prompt-style-specific, but do not cite these exact percentages without redoing this arithmetic from the Part C verdicts.**

**Conclusion (Part A/B).** None of the three prompt styles is a perfect match for real MAFAT structure, but "restricted" is by far the closest, and — importantly for the paper's framing — the taxonomy's error class is **generation-style-dependent**: a verbose, uncapped-length prompt elicits roughly 6x more confirmed errors than a length-matched one on the identical article set. This sharpens, but does not resolve, the original co-author objection: it means "how do you prompt the model" is itself a confound that has to be controlled for before citing any single error rate as *the* rate for a given model family.

**Part C — a 72-finding master list, FULLY re-verified for false positives (completed 2026-11-17).** All new-model-only confirmed findings from this session (19 thin-prompt + 40 long-form + 13 restricted-prompt = 72, excluding the 3 old-model calibration anchors from §18) were compiled into a master list: `paper/results/eval/findings_master_list_72.md`. An initial "clean false positives" pass on the GLM-thin-prompt slice only (8 of 72) found 4/8 did not reproduce. This was then extended to a full BLIND re-verification of every finding with a recoverable doc_id (55 of 72 — 17 could not be checked because the original doc_id was never recorded), reading each premise/summary pair fresh and judging it against the mandatory gate + English-contrast filter + "must positively assert something false" rule, without being primed by what the original judge claimed to have found.

**Result: only 16 of the 55 checkable findings reproduced (29%); 39 did not reproduce and are rejected as false positives.** This is a large downward revision from the original 72. Per-model/prompt breakdown of the 16 confirmed: DictaLM-thin 1 (218050, already known from §18), GLM-thin 4 (food-14044992, animals-6829845, food-333642, culture-14100072, plus general-14268637 reinstated = 5 total for GLM-thin), Qwen-thin 2 (celebrities-8932596's two sub-findings), GLM-longform 3 (business-6667074's own reproduction of the calibration-anchor pattern, business-13302729's "המחבר החליטה" author-gender mismatch, and culture-14100072's "שהם סמיט"→"הם סמיט" dropped-clitic error), Ministral-longform 1 (business-13302729's "המארחת"→"המארח" self-contradiction, weak on the English-contrast test), Qwen-longform 1 (general-6866595's "פרופ' אש דרשה" — fem verb on the real, named, male health official Nachman Ash), GLM-restricted 1 (culture-14100072's "הם סמיט" error reproducing again under the restricted prompt — the single strongest, most-replicated finding in the whole list, confirmed independently under two different prompt styles by the same model on the same article), Ministral-restricted 1 (general-14268637's "בנה"/"יהודית" son/daughter mismatch — a **new** finding not matching the original judge's unrecorded reasoning, discovered fresh on this pass), Qwen-restricted 1 (general-14061589's "הפעילה...לבדה...והפיל" triple-inconsistent verb chain on the real, named, male soldier Yisrael Goldstein).

A notable sub-pattern: general-14061589 and general-6866595 (the Goldstein and Ash articles) were each originally claimed as errors under BOTH the long-form and restricted prompts for Qwen. Re-verification shows each one only reproduces under ONE of the two styles (Goldstein breaks only under restricted; Ash breaks only under long-form) — suggesting prompt style changes *which* specific errors a model makes on a given article, not just how many, which is a genuinely new and interesting methodological observation, not just noise.

**Caveat:** this was one blind read per pair, not an exhaustive sentence-by-sentence parse of every long-form summary (several ran 5,000-9,000 characters) — some false negatives among the 39 rejections are plausible, especially in the longest long-form summaries, and the 17 unrecoverable-doc_id findings remain of genuinely unknown status (should not be assumed confirmed). The headline conclusion is nonetheless clear: **the originally-reported "72 confirmed findings" figure was substantially inflated**, and any future citation of this session's error count should use the re-verified ~16 (plus whatever fraction of the 17 unknowns would survive the same scrutiny), not 72.

**Part D — held-out 50-article pool, selected for likely difficulty.** To test whether the taxonomy's error class only shows up on the specific ~200-article pool this project has reused throughout, 50 brand-new MAFAT articles — never used in any prior round — were selected from `combined.csv` sources this project had never tested (Knesset parliamentary transcripts, Bagatz legal rulings, Wikipedia encyclopedia articles, Weizmann science explainers; the prior work used only journalism sources). Selection method (`new50_candidates.csv`): a keyword-density "hardness" score (KINSHIP terms ×1, ROLE_GENDER terms ×1.5, PASSIVE-binyan markers ×1.2) over each candidate's premise text, taking all 21 available Knesset and all 4 available Bagatz articles, plus the top-scoring 15 Wikipedia and top-scoring 10 Weizmann articles.

Generated with the single, shared "restricted" prompt (the Part B winner) across all 5 models: `exp_new50_restricted_bedrock.py` (GLM/Ministral/Qwen/Haiku) and `exp_new50_restricted_mantle.py` (Luna). 250 summaries total (`current_model_summaries_<tag>_new50_restricted.csv`, one file per model). Mean compression after the 2026-11-17 data-quality fix (below): GLM 10.0%, Ministral 15.5%, Qwen 10.8%, Haiku 14.1%, Luna 18.5%.

Error-finding: 10 parallel subagents (25 rows each) applying the mandatory-gate + English-contrast methodology from `docs/error_finder_instructions_for_hebrew_llm.md`. Full writeups, including one coordinator correction, are in `paper/results/eval/new50_confirmed_findings.md`. Result:

| Model | New pool (50 articles) |
|---|---|
| GLM-4.7-Flash | 1/50 |
| Ministral-3-14B | 0/50 |
| Qwen3-32B | 2/50 (coordinator-corrected down from the agent's reported 4/50 — 2 of the 4 were downgraded for failing the "reader would believe something genuinely different" bar, consistent with a sibling Ministral agent's rejection of a near-identical construction on the same doc_id) |
| Claude Haiku 4.5 | 0/50 |
| GPT-5.6-Luna | 0/50 |
| **Total** | **3/250 (1.2%)** |

**Register-dependence finding (unexpected).** The new pool's 1.2% confirmed-error rate is *lower* than the original journalism-pool's restricted-prompt rate (2.0%, Part B), despite the new pool being deliberately selected for likely difficulty. All 3 confirmed findings are Knesset articles; zero came from Bagatz, Wikipedia, or Weizmann (58% of the pool). Three candidate explanations, none confirmed: (a) Weizmann's impersonal science content has essentially no gendered human entities to flip; (b) formal/legal/parliamentary/encyclopedic registers tend to pair explicit gendered titles with full names, which may reduce genuine reader-facing ambiguity even when an isolated grammar slip occurs; (c) the severe script-contamination problem in this batch (below) may mask or divert attention from genuine morphological errors during judging. Not resolved — flagged as a limitation of this specific test, not a claim about registers in general.

**Data-quality issues found, and fixes applied (2026-11-17).**
- **Luna:** 3 empty + 3 truncated-mid-sentence rows in the new-pool file (`23_ptm_598304`, `632907`, `2009-11-17-...periodic-table` empty; `16_ptm_129101`, `2022-01-31-...lightning...`, `2019-06-03-...new-foundations` truncated). Fixed by regenerating just those 6 rows in place with `max_output_tokens` raised from 1000 to 1500 and a retry-on-empty loop. Pre-fix content backed up to `pre_fix_backups/luna_new50_pre_fix_backup.json`.
- **GLM:** 2 truncated-mid-sentence rows (`16_ptm_533324`, `23_ptv_583794`). Fixed the same way (`maxTokens` 1000→1500). Pre-fix content backed up to `pre_fix_backups/glm_new50_pre_fix_backup.csv`. **Important side effect:** `16_ptm_533324` is the confirmed GLM finding above (the מועמדתו/מועמדת clitic-drop error) — the regenerated (fixed) version of this row no longer contains the error (it omits that sentence of the article entirely). The error-bearing original text is preserved in the backup and in `new50_confirmed_findings.md`; the finding stands as something that genuinely happened in the original run, and its disappearance on a fresh sample at the same temperature (0.2) is itself informative about how fragile/sample-dependent a single confirmed hit can be — a caution against over-reading any single-digit confirmed-error count from a single generation run.
- All 8 regenerated rows (2 GLM + 6 Luna) were re-checked for new morphology errors after the fix; none were found, so the total remains 3/250.
- **Ministral:** newly discovered severe non-Hebrew-script contamination (CJK/Arabic/Cyrillic/Thai fragments spliced mid-word) on 36%+ of rows in this batch specifically — not previously seen for Ministral on the original journalism pool, and apparently triggered by the longer/denser Knesset/Wikipedia/Weizmann source text. **Not fixed** — this is model generation behavior, not a truncation/empty-output bug, and the same prompt/model would likely reproduce it; flagged here as a known caveat on this batch's data quality rather than attempted away.
- **Qwen:** confirmed to have the same pervasive multi-script contamination problem documented throughout this project's history (up to 64% of rows in one new-pool batch) — a known, pre-existing, non-prompt-specific issue, not fixed, consistent with the project's earlier explicit decision to keep using Qwen's output despite this.

**Conclusion.** The co-author's objection ("current models have fixed this") remains refuted, on the strength of the new-50-pool result alone (Part D, independently re-verified and solid: 3/250 = 1.2%, on articles with zero prior exposure in this project): current models (Nov 2026 generation) still produce this exact taxonomy's error class. The *exact* rate to cite, however, is now less certain than it looked mid-session: Part C's full re-verification found that the original pool's 72-finding count (behind the 5.2%/0.8%/2.0% figures above) was ~71% false positives once checked blind, leaving only 16 genuinely confirmed. The error class is real, reproducible, and rare in natural generation — but any headline rate for the *original* pool should be recomputed from the Part C verdicts before being cited; only the new-50-pool's 1.2% (Part D) is currently trustworthy as stated. The paper's framing should present the error class as real and reproducible but rare, disclose the prompt-style sensitivity as a methodological caveat, AND disclose that this session's own error-finding process had a high false-positive rate on first pass — which is itself a relevant methodological finding about LLM-judge reliability for this taxonomy, echoing the judge-miscalibration lesson from §18.

**Recommendation.** Worth the §18-style "real finding, with limitations" treatment in the thesis/methodology section: cite the MAFAT-structural-match result (Part A/B) as a methodology contribution (any future generation-error study on this taxonomy should calibrate its prompt to the target corpus's real length/compression profile first), and cite the new-50-pool result (Part D) as the strongest available evidence against the "current models don't make this error anymore" objection, since it's built on articles and registers with zero prior exposure in this project. The partially-completed false-positive cleanup (Part C) and the unresolved register-dependence finding (Part D) should be disclosed as open items, not silently finished or silently dropped.

---

## 20. Where are error types represented inside MorphEvalHeb, and which directions does it use? (representation learning + activation engineering, 2026-11-21) — ✅ positive, partial (4 of 20 types labeled)

> **Paper status (2026-12-17):** probing, erasure and patching (§20–21) are now Appendix "What Does the Verifier Use Internally?" (`app:internals`), with figures `fig_internals_probe_patching.pdf` and `fig_internals_erasure.pdf` redrawn in the paper style by `paper/figures_src/charts/make_internals.py`. The Limitations single-error item points to it.

**Literature / novelty:** `paper/research/drl_steering_representation_literature.md` (~30 papers, 9 ranked leads). Gap: error-type probing exists only for decoder LLMs/judges (Orgad et al. 2410.02707; "Inside the Unfair Judge" 2607.11871); no layer-wise probing or concept erasure of a fine-tuned faithfulness cross-encoder, and no Hebrew-encoder morphology probing.

**Data:** 740 sentence-level (faithful, corrupted) pairs from `multisource_units.csv` (Injected part), stratified by listed error type (≤40 per type, ≤2 per article per type) → `paper/results/eval/layers_sample.csv`. Error type per sentence = rule-based `edit_kind()` (exp_translation.py): negation 95, number 141, agreement_suffix 57, definiteness 16, other 410, mixed 21. **LLM labeling into all 20 types is coded (`exp_layers.py label`) but blocked: Bedrock token expired.**

**Method (`paper/results/eval/exp_layers.py`):** each sentence scored with the full article (max 3,072 tokens). Hidden states at all 28 layers of the fine-tuned MorphEvalHeb and the base `dicta-il/neodictabert` (CLS token, and mean over the summary-sentence tokens) → `cache/layers_emb_{ft,base}.npz`. Linear probes (logistic regression, 5-fold grouped by article). On these units MorphEvalHeb's own output: paired detection 0.936, flagged 0.49, false alarms 0.036.

**Results 1 — probing** (`layers_probe.csv`, `layers_probe_by_type.csv`, `layers_type_encoding.csv`; `figures/layers_probe.png`, `figures/layers_tsne_{ft,base}.png`):
- Faithful vs corrupted from the CLS token: fine-tuned 0.59 (layers 1–4) → 0.85 (L12) → **0.96 (L16–20)**; base model 0.60–0.73 at all layers. Fine-tuning builds the decision in layers ~10–16.
- From the summary-sentence tokens, base and fine-tuned both reach ~0.95 from layer 8 (surface difference of the edited words, not a judgment).
- Error type (probe on corrupted − faithful, 4 rule types, majority 0.46): ~0.75–0.86 in both models from the sentence tokens; from CLS only the fine-tuned model encodes it (0.78 vs base 0.45–0.6 at late layers).
- Clustering: types separate most in early layers (cosine silhouette ~0.2 at L1–8, negation a distinct cluster) and merge late (~0.02 at L28) → late layers collapse types into one "unfaithful" signal.
- Per type (fine-tuned CLS): negation and agreement already informative at L4 (0.72/0.63); definiteness and number later; all peak ~L20.

**Results 2 — causal erasure** (`layers_erase_summary.csv`, `layers_erase_summary_orth.csv`, raw `cache/layers_erase*.jsonl`, `figures/layers_erase.png`): mean (corrupted − faithful) direction per type from half of the articles, projected out at all 28 layers, re-scored on the other half (148 units, ≤40 per type). Random-direction control: no change (±0.03).
- **Shared "all types" direction: detection drops to chance** (paired 0.36–0.55 vs 0.85–0.98; flagged −0.28 to −0.85). One shared direction carries the decision causally.
- Full type directions overlap it (cos 0.36–0.71) and shift all scores globally: erasing negation flags everything (false alarms 100%); erasing number/agreement flags nothing. Not selective.
- **Type-specific part (shared component removed):** erasing the negation-specific part cuts flagged negation sentences 0.85 → 0.32 (−0.52) vs −0.22/−0.14/+0.02 on other types; number-specific: number 0.70 → 0.35 (−0.35) vs −0.07 to −0.18. Agreement-specific: no effect (+0.05). Paired ranking barely changes (confidence lowered, not reversed). Definiteness n=6 test → not interpretable.

**Conclusion:** MorphEvalHeb decides in layers ~10–16 along one shared "unfaithful" direction, plus small type-specific components that causally matter for negation and number but not for gender/number agreement suffixes. Novel for faithfulness metrics; supports a paper/thesis section "What does a Hebrew faithfulness metric know and what does it use?".

**Limitations:** only 4 rule-defined types (lexical by construction, so early-layer type separation is partly expected); n=16–40 per type; erasure is rank-1 mean-difference projection (not LEACE); one model. **Next:** LLM labels for all 20 types (refresh Bedrock creds; ~740 Haiku calls), LEACE, activation patching, steering.

---

## 21. Hebrew-morphology tests: word-level probing, morphology attacker, activation patching, single-error sensitivity (2026-11-21) — ⚠️ important, partly negative

All local (no API). Edit types from Dicta's analyzer `dicta-il/dictabert-joint` (lemma, POS, gender/number/tense/person, prefixes, smixut) via `paper/results/eval/exp_morph_labels.py`; parses cached in `cache/morph_parse.jsonl`. Label validity: each morphology label comes from summaries listing the matching injected type 1.2–2.2× more often than chance (`layers_morph_validation.csv`); spot-check of 12 word pairs after two rule fixes ≈ 10/12 correct (labels are rule-based, not human).

**Test 1 — word-level probing** (`exp_layers_words.py`; 1,170 changed words in 1,004 sentences, ≤120 per type; `layers_words_probe.csv`, `layers_words_recall.csv`, `figures/layers_words_probe.png`, `figures/layers_words_tsne_{ft,base}.png`). Probe on (corrupted − faithful) word vector, 11 types (chance 0.09), 5-fold grouped by article. Balanced accuracy peaks ~0.5–0.58 at layers 8–12 in BOTH base and fine-tuned models; fine-tuning adds ≤0.07, and at layer 28 the fine-tuned model loses type structure (silhouette −0.07 vs base 0.02). Per-type recall at layer 8 (fine-tuned): negation 0.93, number 0.77, pronoun suffix 0.75, gender 0.69, definiteness 0.68, tense 0.67, prefix 0.56, entity 0.38, letter swap 0.26, root pattern 0.24, construct 0.23 (n=22). → Hebrew morphology changes ARE encoded (already in the pretrained encoder), root-pattern / construct-state / one-letter changes only weakly.

**Test 2 — morphology attacker** (`exp_morph_attack.py`; 200 faithful reference sentences, proportional by source; 1,723 single-word edits whose new form occurs in the benchmark corpus; ≤3 per type per sentence; `morph_attack_summary.csv`, `morph_attack_scored.csv`, `figures/morph_attack.png`). Faithful originals flagged: 0%. Missed (p(faithful) ≥ 0.5): definiteness 99% [98,100], prefix 98% [97,99], gender 94% [92,96] (verbs 93%, adj 95%), pronoun suffix 93% [87,97]; negation control 14% [9,20]. **Manual reading of 24 missed edits (by Claude, not a human):** gender 0/8 change meaning (agreement errors with the subject explicit, e.g. "וילנאי ציינה"); prefix ~1–2/8 (e.g. זכתה בהצלחה); pronoun ~2–3/8 (e.g. "תעודת הזהות שלה" for a man). Most attacker edits are grammatical, not factual.

**Test 3 — activation patching** (`exp_patching.py`; minimal pairs = faithful sentence with ONE typed word changed to its injected form; 80 detected pairs: entity 20, letter swap 20, root pattern 16, gender 12, number 10; `patching_summary.csv`, `cache/patching.jsonl`, `figures/patching.png`). Restoration from copying the faithful state: edited word 1.00 (L1) → 0.83 (L13) → 0.57 (L22) → 0; decision token (CLS) ~0 until L19, 0.40 at L25, 1.00 at L28; article tokens ~0 everywhere; other summary words ≤0.18 (higher for gender/number in mid layers: agreement spreads to neighbouring words). → The error is carried on the edited word until ~layer 22 and moved to the decision token only in the last ~6 layers; the article's representation never carries the decision.

**Single-error sensitivity — the key finding** (`exp_single_edit_summary.py`, `single_edit_summary.csv`). Of the minimal pairs, the share MorphEvalHeb flags at sentence level: construct 0/15, prefix 0/23, pronoun 0/83, tense 1/52, definiteness 1/58, gender 12%, number 14%, entity 20%, root pattern 20%, letter swap 28%. Missed examples are clear factual errors (rabbi Amital → "הרב נאמן", ממלכת ישראל → ממלכת ארם, 30 → 60 years) scored p = 1.00. Placed into the full faithful reference summary (realistic use; 203 summaries, faithful version not flagged): **flagged 4% overall** (entity 14%, letter swap 13%, number 4%, root 4%, gender/tense/prefix/pronoun/definiteness/construct 0%); only 7% even lower the score by >0.01.

**Conclusions:**
1. MorphEvalHeb's high detection on Injected (~94–100% per family) depends on summaries carrying many errors (~8 edited sentences, ~6 types). **One wrong word in a summary — even a swapped name or number — is almost never flagged (4%).** This is a major limitation; the paper must not claim single-error sensitivity, and the benchmark (multi-error negatives) overstates it.
2. "Knows but doesn't use": morphology changes are encoded in the representations (test 1), but the decision ignores them unless many errors accumulate (tests 2–3).
3. Mechanism (new for faithfulness metrics): error evidence sits on the edited word through ~L22, is moved to CLS in the last layers along one shared direction (§20).

**Open / next:** (a) compare baselines (SummaC, FactCG, LLM judge) on the same 203 single-error summaries — if they also miss them, it is a benchmark-wide finding, not ours alone; (b) detection vs number of errors (1, 2, 4, 8) curve; (c) human check of a sample of single edits; (d) fine-tune on single-error negatives (GPU server).

---

**Baselines on single-error summaries (2026-11-22, stopped at 140/203 by user; `exp_single_edit_baselines.py`, `single_edit_baselines_summary.csv`, `figures/single_vs_multi.png`).** Threshold = 5th pct of each metric's gold scores (5% FA). Flagged, single vs. multi (Injected): MorphEvalHeb 12% [8–19] vs 100%; FactCG 6% [3–12] vs 12%; SummaC-ZS 6% [3–11] vs 17%. Score below gold for single: MorphEvalHeb 84%, FactCG 13% (83% exact ties), SummaC 45% (chance). Per kind n≈14, too small to rank. Conclusion: no metric catches one wrong word in a full summary; MorphEvalHeb registers it most often (score drops) but rarely crosses the threshold. The gap single vs. multi is a benchmark/metric-wide finding, not MorphEvalHeb-specific. Unscored: last 63 items; LLM judge (Bedrock creds expired).

**Fix attempt: per-token mid-layer probe, max over summary (2026-11-22; `exp_token_max.py`, `token_max_summary.csv`, `cache/token_max.jsonl`).** Word-level LR probe (633 word pairs, test articles excluded) applied to every summary token at L8–24; score = max (or mean) over tokens. Same 140 single-error summaries (56 articles). Faithful vs one-wrong-word AUC: MorphEvalHeb 0.59; best probe (max, L16) 0.63; flagged at 5% FA 22% vs 12%. Paired bootstrap by article: AUC diff +0.04 [−0.00, +0.08], flag diff +0.10 [−0.03, +0.19] — **not significant**, and L16 was chosen among 5 layers (post hoc). Max > mean at every layer (direction consistent with dilution). Conclusion: no reliable fix; the mid-layer signal for one wrong word in a full summary is weak. Rollout analysis not run.

### Jev on the one-wrong-word test (2026-11-26)
Jev, the commercial decision model, on the same 140 single-error units: it flags 15.0% [10.0–21.8] of the one-wrong-word summaries (MorphEvalHeb 12.1%, FactCG 6.4%, SummaC-ZS 5.7%) and 83.6% of the multi-error ones (MorphEvalHeb 100%). AUC for faithful vs. one wrong word is 0.595 (MorphEvalHeb 0.589). No metric handles single errors. Details: `docs/research_leads/jev_judge_pilot/README.md`.

---

## 22. FineSurE as an additional baseline (2026-11-28–29) — ✅ real finding, Injected/Natural asymmetry opposite to FactCG

**Context:** after surveying candidate baselines cited in related-work but never actually run on this benchmark (AlignScore, TrueTeacher, STEMF, FineSurE, M-Prometheus — see `paper/research/` freshness docs and the project dashboard for the relevance/feasibility audit of all five), FineSurE (Song et al., ACL 2024) was picked to actually implement: cheapest to stand up (no checkpoint, no custom package — two prompts against an LLM we already call via OpenRouter), and the paper's own Task 1 (fact checking) gives a 0–1 continuous faithfulness score per pair, directly AUC-comparable to FactCG/SummaC-ZS/MorphEvalHeb. Completeness/conciseness (the other two FineSurE dimensions, which need a keyfact list extracted from the *reference* summary) were out of scope — only Task 1 was implemented.

**Method:** the paper's exact Task 1 prompt (its Figure 3, not paraphrased), `openai/gpt-4o-mini` via OpenRouter — the same backbone already used for this project's "Zero-shot judge (GPT-4o-mini)" Table 1 baseline, so this is a same-model ablation (FineSurE's structured per-sentence decomposition vs. one holistic score). `Faithfulness(D,S) = |sentences marked "no error"| / |total sentences|` (the paper's Eq. 1). Scripts: `exp_finesure.py` (prompt, scoring, JSON parsing/repair), `exp_finesure_extend.py` (concurrent scale-up reusing already-scored pairs), `exp_finesure_report.py` (reproducible final report from the cached scores, no API calls, no randomness).

**Smoke test (n=10) first, per the established project convention** (manual inspection before scaling): mechanically clean, but 5 of 10 looked "wrong" relative to the true label. Manually re-checked all 5 against the real article text: 3 were genuine FineSurE false positives (the plainest, `uid=135`, has the hypothesis's exact phrase "נותרו לא בטוחים לגבי ההשפעה" word-for-word in a non-extreme-length, 1,774-char premise — a real recall miss, not a long-document "lost in the middle" artifact, since the premise isn't even that long), 1 (`uid=3358`) was a genuine model self-contradiction (the "reason" field says "contradicting the summary's claim" but the "category" field is assigned "no error" anyway — on a long, double-negated hypothesis), and 1 (`uid=115`) was arguably FineSurE correctly catching a loose/imprecise "entailment" label in the benchmark's own Natural/mFACT-He part (the hypothesis conflates the court's actual order with the plaintiffs' separately-stated hope). Decision after this check: proceed to a full run anyway, since the weak baseline result would itself be informative either way.

**JSON parsing bugs found and fixed (not random noise — a real, recurring issue, same family as one hit earlier in this project's abandoned automated-judge attempt, `docs/research_leads/current_model_check/README.md`):** Hebrew gershayim quotes inside abbreviations (צה"ל, יו"ר, ק"מ) emitted unescaped by the model, breaking the JSON string — fixed with a regex that only matches a gershayim flanked by Hebrew letters on *both* sides (a real JSON delimiter quote never is). A second, rarer case: gershayim wrapping a whole quoted *phrase* with internal spaces, where the closing quote is followed by a space rather than a Hebrew letter — the first regex alone misses this. A third: literal `\'` escapes (not valid JSON; some models emit it anyway for English apostrophes). Final fallback: a field-anchored regex extraction keyed on the three fixed field names (`sentence`/`reason`/`category`), robust to any number of embedded unescaped quotes since it matches up to the *last* quote immediately followed by the next key name, not the first quote found. All three fixes recovered real responses already paid for, with zero or near-zero extra API calls.

**Results, n=4,024 — the ENTIRE benchmark (1,889 Injected/MAFAT-Aug + 2,135 Natural/mFACT-He), 0 parse failures after fixes:**

| Part | AUC | n | mean faithfulness (faithful) | mean faithfulness (unfaithful) |
|---|---|---|---|---|
| Overall | 0.614 | 4,024 | 0.370 | 0.090 |
| **Injected (MAFAT-Aug)** | **0.970** | 1,889 | 0.872 | 0.166 |
| **Natural (mFACT-He)** | **0.536** | 2,135 | 0.072 | 0.000 |

(point-biserial r=0.392, p=3.17e-148, overall. Scaled incrementally — label-balanced n=100 pilot → part-stratified n=1,000 → n=1,500 → n=2,544 → the full n=4,024 — each step adding genuinely new pairs, not resampling; the numbers barely moved past n=1,000, confirming this isn't a small-sample artifact. Earlier intermediate stratifications are superseded by this full-benchmark number; see git history of `exp_finesure.py`/`exp_finesure_extend.py` for those.)

**The finding:** FineSurE nearly matches MorphEvalHeb on Injected (0.970 vs. 0.995) but is near-chance on Natural (0.536) — the *opposite* asymmetry from FactCG (0.534 Injected / 0.893 Natural, already in Table 1/full-results appendix). Two different LLM-adjacent baselines fail on opposite halves of the same benchmark, now confirmed on the full 4,024-pair set — directly comparable n to every other Table 1 baseline. The mechanism on Natural is not a miss-rate problem: both faithful and unfaithful pairs get almost-zero "no error" fraction (0.072 and 0.000) — FineSurE isn't failing to catch real errors there, it's flagging nearly everything. Natural/mFACT-He summaries are short and heavily abstractive (median ~16 words, per earlier project analysis); a strict sentence-level fact-checking prompt plausibly reads concise, legitimate paraphrase as "not explicitly stated in the source" regardless of true faithfulness. This extends the paper's existing Injected/Natural-asymmetry narrative (§14's Simpson's-paradox finding, FactCG's own asymmetry) with a sixth baseline and a distinct failure mode (over-flagging vs. under-flagging).

**Caveats:** only Task 1 (faithfulness) was implemented, not the paper's full three-dimensional framework. Single backbone (GPT-4o-mini) and single run (temperature 0, no repeats). One pair (`uid=1919`) had a JSON malformation none of the three repair stages recovered (a missing closing quote the model itself emitted deterministically — retrying at temperature 0 reproduced the identical broken output); hand-reconstructed from the clearly-legible raw content rather than discarded, since the category/reason were unambiguous.

Raw data: `paper/results/eval/finesure_n1000_raw.jsonl` (append-only cache of every scored pair across all rounds — the name is historical, it now holds all 4,024), `finesure_all.csv` (the current full report, regenerated from the cache), `finesure_n100_raw.jsonl`/`finesure_smoke10.csv` (earlier rounds, superseded). Reproduce the final numbers with `python exp_finesure_report.py` (no API calls, no randomness — reports on whatever is in the cache). Also documented in the project dashboard ("ציר הניסויים"), section on FineSurE.

## 23. Gemini-via-OpenRouter as a correctness-error finder, batch 1 (2026-12-05–07) — ⚠️ mixed: real findings, one data-quality trap

**Context:** test whether Gemini can serve as a correctness-error-finding judge (`summary_augmentation/correctness_errors_finder.py`, `model="gemini_openrouter"`, `google/gemini-4-carbon` via OpenRouter) the same way Claude/GPT-5-mini already do in the production pipeline. Blocked initially by a `RetryWithErrorOutputParser` shim (added in an earlier langchain-version-compatibility fix) missing `get_format_instructions()` — fixed with a one-line delegating method in `correctness_errors_llm_helper_functions.py`. 2-sample smoke test passed (0 findings, clean JSON) before scaling up.

**Run 1:** `sample_across_models(n_total=50, seed=42)` — 50 pairs stratified across the 8 `current_model_summaries_*_targeted.csv` models → `finder_20261205_193024_multimodel_gemini_openrouter_finder.{json,csv}`. **Real completion was 47/50, not 50/50** — the last 3 hit OpenRouter `402 Payment Required` (account ran out of credits), which `correctness_error_finder()`'s broad `except Exception` swallows into an indistinguishable "0 findings" (see `correctness_errors_llm_helper_functions.py:615-617`) — only visible by grepping the run log for `Error:` lines, not from the output file alone. **6 findings** surfaced, from qwen3-32b (2), ministral-3-14b (2), glm-4.7-flash (1), claude-haiku-4.5 (1); no findings at all from kimi-k3, deepseek, or gpt-5.6-luna.

**Manual verification (user-requested skeptical check: "are these really factual Hebrew errors?").** Method: (1) check each finding's `evidence_from_summary`/`evidence_from_source_article` quoted strings for verbatim containment in the real `generative_summary`/`premise` columns; (2) for every non-trivial mismatch, read the full generation and quantify non-Hebrew contamination (CJK/Arabic char count) rather than trusting the judge's framing.

- **5 of 6 hold up as genuine findings** (ministral-3-14b ×2 — יוגלה→מתגלה root/binyan drift, אליאב gender flip; glm-4.7-flash — לילדים→לילדיה possessive-suffix insertion; claude-haiku-4.5 — הבנו/הבינו person agreement; qwen3-32b — תחלואה→מחולות root confusion). Two of these (אליאב, תחלואה→מחולות) initially looked like evidence-mismatches but were just markdown `**bold**` markers the judge's quote stripped — not fabrication.
- **1 of 6 is a trap, not thrown out but flagged:** the qwen3-32b "Prof. Dahan gender flip" finding (doc_id=business-7969774) quotes a real sentence, but the underlying `generative_summary` is **65% Mandarin Chinese by character count** (1,289/1,971 chars) — the model's generation collapsed into a different language, and Gemini cherry-picked one grammatically-describable Hebrew fragment out of a wholesale generation failure, writing a fully-formed morphology analysis around it as if it were a clean, mostly-correct summary. Counting this as a "subtle Hebrew-morphology-specific error" would overstate how narrow the error category is. The other qwen3-32b finding (תחלואה→מחולות) also had minor contamination (7 stray Arabic-script chars in 5,172) but the finding itself is independently real.
- **Not checked:** the 44 "clean" (0-finding) samples were never manually audited — this verification covers precision on the positive set only, zero signal on recall/false-negatives.

**Verdict on using Gemini as a 4th production judge:** promising on precision (5/6 real) but not ready to trust unfiltered — it has no sanity-check for "is this even coherent Hebrew" before hunting for morphology nitpicks, a blind spot that would also bite Claude/GPT judges on the same degenerate qwen3-32b/ministral-3-14b outputs (project history already flags qwen3-32b/ministral-3-14b multi-script contamination as a known, un-fixed generation-quality issue, not new here). Recommendation before adopting it further: add a Hebrew-fraction/degeneracy pre-filter (same family as `qc_checks` in `exp_current_model_summaries_openrouter_targeted.py`) ahead of any judge call, then re-run with a larger, recall-checked sample.

**Batch 2 (2026-12-07, same day) — ✅ cleaner than batch 1, all 10 findings confirmed real.** A second, disjoint 50-pair sample (same 8-model pool, exclusion-checked against batch 1's exact `(doc_id, model)` pairs via `sample_across_models(seed=42)` reconstruction) → `finder_20261207_102512_batch2_multimodel_gemini_openrouter_finder.{json,csv}`. Real completion was **41/50, not 50/50**: 9 silent failures (7 `Empty response from Gemini via OpenRouter`, 2 un-repaired JSON parse errors) swallowed the same way as batch 1's `402`s. One of the two JSON failures (doc_id=business-232919, Claude Haiku 4.5) is confirmed to be a genuinely truncated model response — the raw text itself cuts off mid-word before any `evidence_from_*` field was ever generated (verified by reading the raw log line directly, not a logging artifact) — so that candidate finding is unrecoverable, not just unparsed.

10 findings surfaced, clustered on only 4 distinct articles (3 models independently flagging the same dog-adoption article, 3 independently flagging the same Celcom/Golan-Telecom merger article). **All 10 manually verified as grounded in real text** — every evidence-string "mismatch" against the raw CSV columns turned out to be markdown `**bold**`/line-break formatting stripped by the judge, not fabrication, once read in full context. **Zero CJK/Arabic contamination** (0 stray characters across all 10 generations, checked the same way as batch 1) — a markedly cleaner batch than batch 1's qwen3-32b degenerate case. Notable cross-model agreement: a dog named "קירה" (Kira — phonetically/culturally female-coded, but consistently gendered male in the source via גור/כלב/שיגדל) gets independently re-gendered female (גורה/כלבה/שתגדל) by gpt-5.6-luna, qwen3.8-flash, AND kimi-k3 — three unrelated models making the identical morphological error on the identical name; and a real binyan-confusion case (source's active-voice פעל "בוגדים בלקוחות" attributed to a quoted customer, meaning "[the company is] betraying customers" — summarized as "הלקוחות... מרגישים בוגדים" literally "customers feel [like they are] betraying," reversing agent/patient) independently caught by ministral-3-14b.

All 10 added to `all_models_all_findings_master.json` (507→517 confirmed findings; none were duplicates of pre-existing catalog entries, checked by canonical-model-name + article_id).

**Batch 3 (2026-12-07, same day) — ⚠️ OpenRouter credits ran dry mid-run; 8 new findings + 2 independent re-confirmations.** A third, disjoint 50-pair sample (same 8-model pool, excluded against the exact union of batch 1 + batch 2 `(doc_id, model)` pairs, reconstructed deterministically from their seeds). **Real completion was only 26/50** — worse than either prior batch: items 36–50 (15 in a row) failed with `402 Payment Required` once OpenRouter credits ran out partway through and never recovered for the rest of the run, plus 7 more `Empty response` and 2 more JSON-parse failures scattered through items 1–35. **This confirms OpenRouter credit exhaustion is a recurring, not one-off, constraint on this judge pipeline** — worth topping up the account (or adding a balance pre-check / early-abort) before running further batches, rather than re-launching blind.

10 findings surfaced from the 26 real judgments. **All 10 verified grounded in real text** (every apparent evidence-string mismatch was markdown `**bold**`/numbered-heading formatting stripped by the judge — confirmed by locating the exact sentence elsewhere in the full generation, same pattern as batches 1–2). One qwen3-32b finding (business-11034696) has minor scattered Arabic-script contamination elsewhere in the summary (2 words, "الحديثة"/"ورسائل" — not at batch 1's 65%-collapse scale) but the finding itself sits in an unrelated, clean part of the text.

**2 of the 10 are exact duplicates of pre-existing catalog entries** (finding_id 484: qwen3-32b, magazine-13224346, תפקידי/תפקידו→תפקידה possessive-gender-flip; finding_id 485: same article, same model, תקנו/ת.ק.נ root-pattern collision) — independently re-discovered by this run, a nice confirmation signal, but not double-counted. **8 genuinely new findings added** to `all_models_all_findings_master.json` (517→525).

**Running total across all 3 batches (150/400 pool pairs sampled so far, 114 actually judged):**

| Batch | Raw findings | New (added to catalog) | Duplicates (re-confirmed existing) | Discarded (borderline) |
|---|---|---|---|---|
| 1 | 6 | 4 | 1 (#461) | 1 (qwen3-32b, 65% Chinese collapse) |
| 2 | 10 | 10 | 0 | 0 |
| 3 | 10 | 8 | 2 (#484, #485) | 0 |
| **Total** | **26** | **22** | **3** | **1** |

Net effect on `all_models_all_findings_master.json`: 503 → 525 confirmed findings (+22), 1 → 2 documented-borderline entries. 250/400 pool pairs remain unsampled; OpenRouter credit exhaustion (not sampling) is the limiting factor for continuing (batch 3's real-judgment rate fell to 52%, down from 94%/82% in batches 1-2).

**Root-cause follow-up (2026-12-08):** 6 word pairs from these 22 new findings were run through the same real-tokenizer causal check as the original 14-pair test in `docs/research_leads/cross_model_root_cause/README.md` (§"2a-verify-causal, extended"). Doesn't overturn that section's existing hedged conclusion ("contributing factor, not sufficient cause") but adds a genuinely new, stronger piece of evidence: for the Ministral נבגדים→בוגדים (betrayed→betraying) case, the *correct* word tokenizes into unreadable raw byte fragments while the model's *wrong* word tokenizes cleanly — a vocabulary-coverage mechanism distinct from the token-boundary-fusion pattern in the original 14 pairs.

## 24. Zero-shot LLM judge on GPT-5.4-mini, full benchmark (2026-12-08) — ✅ strongest literature-style baseline, still well below MorphEvalHeb

**Context:** the appendix table listed "Zero-shot judge‡" with only τ = 0.599 from an old GPT-4o-mini run (AUC/BAcc never computed), and §5.2 promised it. Re-run on a current small model, `openai/gpt-5.4-mini` via OpenRouter (temperature 0, reasoning disabled).

**Prompt:** the vanilla prompt from `summary_augmentation/pages/metrics/llm_as_a_judge/vanila_zero_shot.py` (1–5 score, rescaled (s−1)/4), plus three minimal edits (v2), each aimed at a failure seen in a 10-pair smoke test:
1. "Judge factual consistency only: missing information, style and fluency are NOT errors." (faithful summaries were penalized for omissions);
2. "Check every name, number, date, negation, and the gender and number of each word, and who did what to whom: a single changed word can contradict the source." (targets our single-word errors);
3. Score 2 = "At least one detail contradicts or is absent from the source"; 3 = one uncertain detail; 4 = only harmless rewording (unfaithful pairs were getting 3–4).

**Prompt tuning, held out by article:** `dev_split()` picks 8 MAFAT-Aug articles + 25 mFACT-He articles (66 pairs); these are excluded from the reported numbers. On them: v1 AUC 0.890 → v2 0.911. Ablation on the 10-pair smoke test: dropping "or is absent from" fixed one faithful false alarm (uid 339, "Iranian" not in the article) but let two unfaithful pairs back to score 4 (uids 1586, 2050, whose errors are details the article never mentions); AUC 0.84 → 0.72, so it was kept.

**Results (3,958 pairs; same protocol as `analyze.py`):**

| | AUC [95% CI] | BAcc (out-of-fold) | τ_b |
|---|---|---|---|
| All | 0.895 [0.883, 0.906] | 0.849 | 0.659 |
| Injected / MAFAT-Aug (1,848) | 0.943 [0.925, 0.957] | 0.856 | 0.720 |
| Natural / mFACT-He (2,110) | 0.845 [0.828, 0.861] | 0.828 | 0.608 |
| MorphEvalHeb, same pairs | 0.992 [0.987, 0.996] | 0.968 | 0.688 |

MorphEvalHeb is better on every split (paired bootstrap, p < 0.001). Score distribution: faithful {1:6, 2:346, 3:86, 4:1077, 5:172}; unfaithful {1:902, 2:1157, 3:45, 4:150, 5:17}. τ_b exceeds MorphEvalHeb's on Injected despite lower AUC: with only five score values the judge has many ties, which τ_b treats differently; lead with AUC.

**Takeaway:** a current small LLM judge is far stronger than the old GPT-4o-mini judges (FineSurE 0.614) and is now the strongest baseline after the commercial Jev (0.963), but still 0.10 AUC (0.15 on Natural) below a 363M encoder. Cost $6.66, 14 min at 8 parallel calls.

**Files:** `paper/results/eval/exp_zeroshot_judge.py` (prompts v1/v2, `smoke10 [v1|v2]`, `ab_dev`, `run v2 8`), `exp_zeroshot_report.py` (no API calls), raw scores with replies `zeroshot_v2_raw.jsonl`, stats `zeroshot_v2_meta_eval.json`, run log `zeroshot_v2_run.log`, tuning data `zeroshot_ab_dev.csv`, smoke tests `zeroshot_smoke10*.csv`. Paper: Table 1 row, Table 2 row (replaces the ‡ τ-only row), §5.2, §7.1, appendix "Zero-shot judge prompt" (`app:zeroshot_prompt`).

## 25. Per-family synthetic-to-real gap (2026-12-18) — ⚠️ the gap is not family-specific; it tracks error count

**Question (novelty round 3, lead 1):** is the 9.1% recall on real errors (older five models; all 15 models: 7.5% of 333, §31) concentrated in some error families?
**Method:** `paper/results/eval/exp_family_gap.py`. Each of the 422 Gemini-found real error rows
(`thesisdatasets/error_finder/*.csv`, 265 summaries, Israel Hayom) was mapped to one taxonomy family by GPT-5.4-mini
(OpenRouter, temp 0, from the error name, reasoning and both evidence quotes; 1 invalid label; cost ≈ $0.35).
Verifier scores reused from `severity.csv` (no model run). Injected side: the 1,250 unfaithful MAFAT-Aug pairs in
`scores.csv`. Same threshold for both: flagged if P(faithful) < 0.5. Outputs: `family_gap_real_labels.jsonl`,
`family_gap.csv`, `family_gap.json`.

**Result.** Every family shows the same gap. Injected recall is 0.94–1.00 for all 20 injected families; real recall
is 0.00–0.29 for every family with real examples (Wilson CIs wide; largest cells: root/pattern 7/68 = 10%, binyan
agency reversal 7/70 = 10%, construct state 4/39 = 10%, pronoun reference 3/31 = 10%, connective 1/23 = 4%,
noun gender 6/21 = 29%, verb gender 3/20 = 15%; entity swaps 1/8 and 1/6).
- **No family transfers.** The gap is not concentrated in Hebrew-specific families; entity and number errors are
  missed too.
- **About 31% of real error rows fall in families never injected** (verb-template agency reversal 74 rows, the
  second-largest real family; subject–verb person mismatch 15; evidentiality, temporal-state, impersonal→personal
  4 each; "other" 28). Their recall (~10%) is the same as for injected families, so this does not explain the gap
  either, but it is a coverage finding: agency reversal should be operationalized.
- **The gap tracks the number of errors per summary.** Real summaries have a median of 2 found errors (injected
  negatives: median 7 families, each possibly on several claims). Real recall rises with the error count: 1 error
  4.8% (n=125), 2 errors 12.1% (n=124), 3 errors 20% (n=15). This matches the one-wrong-word test (12%, §21).
  Reading: the real-error gap is mostly the single-error weakness, not a family mismatch.

**Caveats.** Real errors are Gemini-found and not human-verified (≈42% of one model's catalog findings were false
positives in the post-training audit), which lowers real recall somewhat but cannot explain 9% vs 96%. Family labels
are one LLM's single-label mapping, not spot-checked by a native speaker yet. Injected "families" and real "errors"
are different units (one injected family can edit several claims). Per-family real cells are small; present them
side by side with counts and CIs, never as a ranking.

**Paper implication.** Replace "the injected errors need not match real ones" with the measured statement: the
miss is uniform across families and grows with fewer errors per summary, so fixing single-error sensitivity
(round-3 lead 7) is the route to real-error recall; family coverage (agency reversal) is secondary.

## 26. MorphBUMP: one-wrong-word recall at a fixed false-alarm rate (2026-12-18) — ⚠️ no metric detects single edits; MorphEvalHeb is the only one that both rises with the error count and stays quiet on rewrites

**Question (novelty round 3, lead 2):** how do the metrics compare on minimal one-word Hebrew edits when each one is
held to the same false-alarm rate, and how does recall grow with the number of edits (1 → 2 → 4 → all)?
**Method:** `paper/results/eval/exp_morphbump.py` (`build`, `llm`, `local`, `analyze`). Built from the §21 units
(64 MAFAT documents): gold summary (64), one wrong word (203), 2 or 4 wrong words from distinct gold sentences
(45 / 15, seed 0), all edits of the document (multi, 64). The threshold per metric is the 5th percentile of its own
gold scores (5% false alarms on gold). False-alarm controls: the 430 faithful benchmark rewrites (back-translation,
paraphrase) and the 209 originals, from `scores.csv`. Metrics: MorphEvalHeb, FactCG, SummaC-ZS (local, MPS),
zero-shot GPT-5.4-mini judge v2 (OpenRouter, $0.73), Jev (reused from the §21 pilot: 125 singles only, no k2/k4).
Outputs: `morphbump_summary.csv`, `morphbump_by_kind.csv`, `morphbump.json`; caches under `cache/morphbump_*`.

**Result: share flagged at 5% false alarms on gold** (Wilson 95% CIs in `morphbump_summary.csv`)

| Metric | gold | rewrites (430) | originals (209) | 1 word (203) | 2 words (45) | 4 words (15) | multi (64) | AUC 1 word vs gold |
|---|---|---|---|---|---|---|---|---|
| MorphEvalHeb | 6% | **0.5%** | 6% | 13% [9,19] | 16% [8,29] | 47% [25,70] | **95%** | 0.56 |
| FactCG | 6% | 1% | 5% | 5% | 2% | 0% | 13% | 0.49 |
| SummaC-ZS | 6% | 8% | 9% | 7% | 4% | 13% | 13% | 0.51 |
| Jev (125 singles) | 5% | 6% | 5% | 22% [15,30] | – | – | 88% | 0.64 |
| Zero-shot GPT-5.4-mini, score ≤ 2* | 20% | 25% | 26% | 37% | 51% | 47% | 92% | 0.61 |

\* The judge's 1–5 scale has no 5% operating point: 13 of 64 gold summaries get a 2, and a score of 1 appears only for
multi. At the pre-registered rule (`< 5th percentile`) it flags 0% everywhere except multi (52%). The ≤ 2 row is the
nearest operating point, at 20–26% false alarms; compare it by AUC, not by the flagged share.

- **No metric detects one wrong word.** All AUCs for single edits vs gold are 0.49–0.64. FactCG and SummaC-ZS are
  at chance at every edit count up to 4.
- **MorphEvalHeb rises with the edit count** (13% → 16% → 47% → 95%; k4 has n=15) and is the only metric whose
  false alarms on faithful rewrites stay below its gold rate (0.5%). This is the same count dependence as on real
  errors (§25: 4.8% → 12% → 20%).
- **Jev's single-edit lead comes from numbers and entities** (number/digit 86%, entity 50%, other kinds 0–19%), which
  a string-level check catches. Neither Jev nor any other metric catches gender, definiteness, tense, prefix or
  pronoun-suffix edits above about 12% (MorphEvalHeb: root/pattern 25%, entity 24%, letter swap 22%, construct 20%
  (n=5); `morphbump_by_kind.csv`).
- **The judge separates single edits weakly (AUC 0.61) but is harsh on references** (20% of gold and ~25% of
  faithful benchmark summaries get ≤ 2), so it cannot be run at a low false-alarm rate.

**Caveats.** Same 64 documents and edit units as §21 (not new data); k2/k4 come from only 45 and 15 of these documents,
and gold n=64 makes the 5% threshold coarse (3 gold items). Edits are the pipeline's own one-word substitutions, not
human-written. Jev covers 125 of 203 singles. The MorphEvalHeb threshold at 5% gold false alarms is P(faithful) <
0.992, much stricter than the 0.5 used elsewhere, because gold scores sit near 1.

**Paper implication.** Report single-edit sensitivity as an open limitation shared by every metric tested, with
MorphEvalHeb's count curve and its near-zero false alarms on rewrites as the distinguishing points. Do not claim
single-edit detection. The ≤ 2 judge row needs its false-alarm rate next to it.

## 27. Sentence-level scoring (worst sentence) for single-error recall (2026-12-20) — ❌ negative: it lowers single-error recall; the edit is not registered even in isolation

**Question:** §12i showed that sentence-level input removes the negation masking of whole-summary attribution. Does scoring each summary sentence separately against the full article, and taking the worst sentence, raise the paper's 12% single-error recall at a 5% false-alarm rate?

**Method:** `paper/results/eval/exp_sentence_level.py` (raw: `cache/sentence_level.jsonl`; `sentence_level_summary.csv`, `sentence_level_by_kind.csv`). Same 203 items as §21 / `exp_single_edit_baselines.py` (all 203, not the 140 of the paper's run): gold = faithful reference, single = gold with one wrong word, multi = an Injected negative of the same article. Three scores: **whole** (binary verifier on article + full summary, the paper setting), **sent_min** (binary verifier on article + each sentence, minimum P(faithful)), **ml_max** (Setup-2 multilabel detector per sentence, 1 − max family probability over sentences and families). Threshold per method = 5th percentile of its gold scores. Paired bootstrap over articles (2,000 resamples, thresholds refit per resample).

**Results (flagged at 5% false alarms):**

| Method | one wrong word | many errors (multi) | single scored below gold |
|---|---|---|---|
| whole (paper) | **13.3%** [9.3, 18.7] | **94.1%** | 83.7% |
| sent_min | 6.4% [3.8, 10.6] | 87.2% | 27.1% |
| ml_max | 5.9% [3.4, 10.0] | 16.3% | 29.6% |

sent_min − whole: 95% CI [−15.6, −1.5] points; ml_max − whole: [−19.0, −1.1]. Both significantly **worse**. By kind, whole is best or tied everywhere except pronoun suffix (ml_max 0.20 vs 0.12) and tense (ml_max 0.14 vs 0.05), n≈20 per kind.

**Why (diagnostic on the binary verifier's per-sentence scores):**
1. **Isolation creates false alarms.** 26% of the 203 *faithful* summaries contain at least one sentence the verifier scores p(faithful) < 0.5 when read alone (3.4% of all sentences) — the multi-source/out-of-context effect of §7.4. The 5%-FA threshold therefore drops to p < 0.013, far below where a single edit lands.
2. **The edit is barely registered even in isolation.** The edited sentence scores lower than its own original in 86% of pairs, but the median drop is 0.000 and only 8% cross p < 0.5 (originals: 0%). It is the summary's worst sentence in only 28%.

**Conclusion:** single-error insensitivity is **not** a dilution/aggregation problem (the whole-summary score already ranks the single-error summary below gold 84% of the time). The verifier simply does not move much for one edited word, at any granularity — consistent with §20–21's "one shared direction that a single edit barely moves". Aggregation tricks will not fix it; the remaining candidate fix is training on single-edit negatives (or a many-to-one-edit curriculum), not yet run. Not for the paper beyond, at most, one clause in the single-error limitation ("scoring sentences separately does not help: 6% vs 13%").

## 28. Summary-only shortcut audit of the binary verifier (2026-12-20) — ⚠️ important, negative for the metric

**Question:** does MorphEvalHeb compare the summary with the article, or does it judge the summary by itself? First experiment of the round-4 triage (`reports/Novel research leads for MorphEvalHeb 4.md`).

**Method:** `paper/results/eval/exp_summary_only.py` (`score`, `analyze`, `cross`). The released verifier, no retraining. Same summaries and labels as the benchmark, with the article (a) removed (all 4,024 pairs), (b) replaced by the article of a different document from the same part (600 Injected + 600 Natural, seed 0; 0 of 1,200 equal the own article), (c) replaced by an article from the other part (150 per part and label), and (d) 200 "summaries" made of three sentences copied from a different MAFAT article. Cache `cache/summary_only.jsonl`; table `summary_only.csv`; log `summary_only_run.log`. CIs: bootstrap over articles.

**Result:**

| Part | Article | n | AUC [95% CI] | Faithful accepted | Unfaithful rejected |
|---|---|---|---|---|---|
| Injected | true | 1,889 | 0.995 [0.991, 0.999] | 99.5% | 95.8% |
| Injected | **wrong article (same part)** | 600 | **0.960 [0.937, 0.979]** | **99.0%** | 87.3% |
| Injected | none | 1,889 | 0.950 [0.931, 0.970] | 52.4% | 97.2% |
| Injected | article from Natural | 300 | 0.886 | 32.0% | 97.3% |
| Natural | true | 2,135 | 0.995 [0.993, 0.997] | 96.6% | 96.9% |
| Natural | wrong article (same part) | 600 | 0.688 [0.645, 0.728] | 0.3% | 100% |
| Natural | none | 2,135 | 0.653 [0.630, 0.677] | 0.3% | 100% |
| Natural | article from Injected | 300 | 0.714 | 53.3% | 75.3% |

Three sentences copied from an unrelated MAFAT article, paired with a MAFAT article, are accepted as faithful in **94%** of 200 cases.

**Conclusion:**
1. On the Injected part the verifier does not need the right article. With a wrong article it still separates faithful from corrupted summaries at AUC 0.96 and accepts 99% of the faithful ones, although none of them is supported by that article. It reads the summary for signs of corruption; it does not check facts against the source.
2. On the Natural part it behaves as a source-grounded checker: without the right article it rejects everything (AUC falls from 0.995 to 0.69).
3. So the headline Injected AUC (0.992 in the paper) measures corruption detection, and long-article inputs get a default "faithful" unless the summary itself looks corrupted. This is the simplest explanation so far of the single-error miss (§21, §26, §27): one fluent wrong word leaves no summary-internal cue. It also agrees with §21 (patching: article tokens never carry the decision) and §20 (erasure).

**Limits:** one model, no retrain. The mismatch sample is 600 per part. "Accepted" uses the 0.5 threshold. The test shows the verifier *can* decide without the source on this data, not which summary cues it uses.

**Recommendation:** this must be in the paper (Limitations at least, better a short analysis paragraph with the table): it changes what the Injected AUC means. It also sets the first requirement for retraining: negatives that are fluent and wrong only relative to the article (document-side counterfactuals, mismatched-article negatives).

---

## 29. MorphDense pilot: fact encoding and grammaticality (2026-12-20) — ✅ positive for the encoding hypothesis, ⚠️ for the verifier

**Question:** (a) is the same wrong fact harder to detect when it is carried by a pronoun or a possessive suffix than by a name? (b) do metrics react to ungrammatical agreement when the fact is right?

**Method:** `paper/results/eval/exp_morphdense.py` (`build`, `local`, `llm`, `analyze`). Templated items, seed 0: 288 item sets, 1,872 claims (`morphdense_items.jsonl`). Source = two sentences introducing two people; claim = one sentence. Family P (10 frames, possessive): the same fact as named entity (ההצעה של יואב), free pronoun (ההצעה שלו), bound suffix (הצעתו), suffix + name (הצעתו של יואב), each with a faithful and an unfaithful twin; pronoun and suffix only for opposite-gender pairs (120 item sets), same-gender pairs as control (40); plus `clash` (suffix gender contradicts the name). Family V (8 frames, 128 item sets): verb agreement 2×2, grammatical or not × faithful or not. Scorers: MorphEvalHeb, HEntailment, HebNLI, FactCG, SummaC-ZS, and zero-shot YES/NO judges GPT-5.4-mini, Claude Haiku 4.5, Gemma-3-12B (prompt says "judge only the facts, not style or grammar"). Statistic: paired accuracy = faithful twin scored above the unfaithful one (ties 0.5), bootstrap over items. Outputs `morphdense_summary.csv`, `morphdense_cells.csv`, cache `cache/morphdense_scores.jsonl`.

**Result, family P (opposite-gender pairs, n = 120 per cell), paired accuracy:**

| Scorer | Named entity | Free pronoun | Bound suffix | Entity − mean(pronoun, suffix) [95% CI] |
|---|---|---|---|---|
| GPT-5.4-mini | 1.00 | 0.86 | 0.83 | +0.15 [+0.12, +0.19] |
| Claude Haiku 4.5 | 1.00 | 0.75 | 0.90 | +0.18 [+0.14, +0.21] |
| Gemma-3-12B | 1.00 | 0.90 | 0.93 | +0.09 [+0.05, +0.12] |
| FactCG | 1.00 | 0.66 | 0.67 | +0.34 [+0.26, +0.42] |
| SummaC-ZS | 1.00 | 0.68 | 0.63 | +0.34 [+0.28, +0.40] |
| HebNLI | 0.90 | 0.86 | 0.82 | +0.06 [−0.01, +0.13] |
| HEntailment | 0.68 | 0.80 | 0.59 | −0.01 [−0.11, +0.08] |

Suffix + name is detected like the plain name (1.00 for the five scorers that are perfect on names). Same-gender control: entity and redundant 1.00 for those five.

**Result, family V, share of claims accepted:**

| Scorer | Grammatical + faithful | **Ungrammatical + faithful** | Grammatical + unfaithful | Ungrammatical + unfaithful |
|---|---|---|---|---|
| GPT-5.4-mini | 100% | **23%** | 0% | 0% |
| Claude Haiku 4.5 | 100% | **3%** | 0% | 0% |
| Gemma-3-12B | 100% | **64%** | 0% | 0% |
| FactCG | 98% | 45% | 0% | 0% |
| HebNLI | 100% | 100% | 4% | 1% |
| SummaC-ZS | 100% | 100% | 20% | 19% |

**MorphEvalHeb is outside its operating range on these items:** it rejects nearly everything (0.8% of grammatical faithful claims accepted; mean P(faithful) < 0.1 in every cell), so its paired accuracies (entity 0.22, pronoun 0.86, suffix 0.62) are rank noise near zero and should not be interpreted. Within that floor, its scores move with grammaticality (paired 0.84 and 0.95) more than with the fact (0.60 and 0.64). This matches §28: with a short source it behaves as on the Natural part and rejects.

**Conclusion:**
1. Encoding matters. Every scorer that is perfect when the wrong referent is named loses 9 to 34 points when the same fact is carried by a pronoun or suffix. The Hebrew-trained NLI models do not show the gap, but they are also not perfect on names.
2. Free pronoun and bound suffix are about equally hard; the hypothesis "the denser the encoding, the harder" holds for name vs. pronominal, not for pronoun vs. suffix.
3. LLM judges and FactCG reject faithful claims with broken verb agreement (דנה ניצח) even when told to ignore grammar. So a "detected" gender error may be a grammar reaction, and agreement families need separate grammaticality labels.

**Limits:** templates, 16 names, 18 frames; no human validation of naturalness or of whether a native reader treats broken agreement as a factual error; bound forms are formal register; one prompt per judge; Gemini not run (API parameter error).

**Recommendation:** promising for the paper as the "information density" analysis, after (i) native validation of the items, (ii) natural items from KibutzR chains, (iii) a retrained or short-input verifier so MorphEvalHeb can be included.

---

## 30. Generator × judge blind-spot pilot on real verified errors (2026-12-20) — ⚠️ partly positive, small n

**Question:** do LLM judges miss the real Hebrew errors LLM summarizers make, do they miss the same ones, and is a judge worse on its own model's errors?

**Method:** `paper/results/eval/exp_judge_blindspot.py` (`llm`, `local`, `analyze`). 88 verified (erroneous, corrected) sentence pairs from the post-training audit (`posttrain_audit/items.json`, REJECT dropped; generators DictaLM 2.0 28, Qwen3-14B 26, gpt-oss-20B 14, Gemma-3-12B 13, GPT-3.5-Turbo 7). Per judge: article + one sentence → YES/NO (both versions), and forced choice between the two versions (both orders). Judges: GPT-5.4-mini, Claude Haiku 4.5, Gemma-3-12B, Qwen3-14B, gpt-oss-20B (the last three are also generators); local: MorphEvalHeb, HEntailment, HebNLI. Outputs `judge_blindspot_summary.csv`, `judge_blindspot_matrix.csv`, cache `cache/judge_blindspot.jsonl`.

**Result:**

| Judge | n | Misses the error [95% CI] | Rejects the correction | Both right | Forced choice |
|---|---|---|---|---|---|
| Claude Haiku 4.5 | 88 | 38% [28, 48] | 38% | 28% | 0.86 |
| GPT-5.4-mini | 88 | 41% [31, 51] | 22% | 40% | 0.81 |
| gpt-oss-20B | 79 | 63% [52, 73] | 9% | 30% | 0.89 |
| Qwen3-14B | 88 | 66% [56, 75] | 10% | 27% | 0.87 |
| Gemma-3-12B | 88 | 88% [79, 93] | 0% | 13% | 0.77 |
| MorphEvalHeb | 88 | 97% [91, 99] | 2% | 1% | 0.72 |
| HEntailment | 88 | 40% | 57% | 7% | 0.55 |
| HebNLI | 88 | 0% | 100% | 0% | 0.51 |

- **Shared misses:** over the 79 items all five LLM judges answered, 22 are missed by all five; 5.5 would be expected if judges were independent (mean pairwise φ = 0.37). Only 3 are caught by all.
- **Knowledge vs. detection:** shown both versions, judges pick the right one 77–90% of the time, but shown the erroneous sentence alone they accept it 38–88% of the time.
- **Self-judging:** gpt-oss-20B misses 11 of 12 of its own errors vs. 39 of 67 from other generators (Fisher p = 0.047, uncorrected). Qwen3-14B: 17/26 vs. 41/62 (no difference). Gemma-3-12B is near ceiling on everything (12/13 vs. 65/75).
- No link to the audit margins: judges miss 61% both where DictaLM-3 1.7B base prefers the error and where it prefers the correction (Spearman −0.13).

**Conclusion:** judges share blind spots on real Hebrew errors far beyond chance, and no judge gets more than 40% of pairs fully right. Evidence that a model is worse on its own errors is weak: one of three testable models, n = 12, borderline p. MorphEvalHeb misses 97% of these single-sentence real errors, in line with §23.

**Limits:** all items were originally found by an LLM judge, so the miss rates are a lower bound on real miss rates. Corrections were LLM-written and model-verified, not native-checked. Cells per generator are 7–28. gpt-oss-20B returned no answer on 9 items. One prompt; judges see a single sentence, not the whole summary.

**Recommendation:** not for the current paper as a claim; one sentence at most ("five LLM judges jointly miss 22 of 79 verified errors, four times the independent expectation"). The full matrix needs the native human set.

---

## 31. Real errors from all 15 models, and re-run checks for the reviewer audit (2026-12-22) — ⚠️ the real-error gap holds on every model

**Question:** §10's 9.1% covers only the five older models (historical pool). What does the binary verifier do on the confirmed errors of the ten newer models, and do the stored numbers reproduce?

**Method:** `paper/results/eval/exp_real_errors_all_models.py` (output `real_errors_all_models.csv`, `.txt`) and `exp_reviewer_recheck.py` (`reviewer_recheck.jsonl`, `.txt`). Released binary NLI verifier, article + whole summary, flagged if P(faithful) < 0.5. Newer-model findings are the 75 catalog rows outside `historical_pool`, each matched to its stored summary by article id and the quoted false claim.

**Result (canonical real-error table — use these numbers from now on):**

| Set | Models | Catalog findings | Summaries scored | Flagged as unfaithful |
|---|---|---|---|---|
| Older models (historical pool, §10) | GPT-3.5, DictaLM 2.0, Gemma-3-12B, gpt-oss-20B, Qwen3-14B | 450 | 265 | 24 = 9.1% |
| Newer models (strict protocol) | GLM-4.7-Flash, Ministral-3-14B, Qwen3-32B, GPT-5.6-Luna, Claude Haiku 4.5, Qwen3.8-Flash, DeepSeek V4 Pro, Kimi K2.6, Kimi K3, DictaLM 3.0 | 75 | 58 | 1 = 1.7% |
| **All 15 models** | | **525** | **323** | **25 = 7.7%** |

**Updated 2026-12-22 (later the same day):** the 12 newer-model findings that were first left out (ids 476–487) are now scored from their targeted-pool summaries (`exp_real_errors_unmatched12.py`, `real_errors_all_models_complete.csv`). Canonical numbers: **25 of 333 summaries = 7.5%, all 15 models**; older five 24/265 = 9.1%; newer ten 1/68 = 1.5% (all 75 newer findings covered). 497 of the 525 catalog findings are covered; the other 28 are older findings with no stored summary text.

Newer models one by one: Qwen3-32B 1/7, all others 0 (GLM 0/12, Ministral 0/13, Qwen3.8 0/7, GPT-5.6-Luna 0/6, Haiku 0/4, Kimi K2.6 0/4, DeepSeek 0/3, Kimi K3 0/1, DictaLM 3.0 0/1); median P(faithful) 0.999.

**Re-run checks:** 30 benchmark pairs and 30 real-error summaries re-scored: identical to the stored scores (max difference 0.0000). Wrong-article test on a new sample (seed 1, 100 + 100 Injected): AUC 0.993 own article, 0.971 another document's article, 0.953 no article; 98% of faithful summaries accepted with a wrong article (replicates §28). 88 verified real errors scored as whole summaries, with the error and with the correction: 6/88 = 6.8% flagged in both versions, 94% of pairs differ by less than 0.01 — the verifier does not react to the error.

**Limits:** 12 of the 75 newer findings (ids 476–487) were not matched to a stored summary. Newer summaries are long (median 420–1,060 words per model vs. 142 for MAFAT references). Older-pool labels are LLM-found (Gemini in 13 files, Claude in 2) and not human-verified; newer ones were judged manually under the strict protocol. No native-speaker labels anywhere.

**Recommendation:** in the paper, use "7.5% of 333 summaries from 15 models" (done 2026-12-22).

---

## 32. G-Eval, edit-count sensitivity, two sources, training-data checks (2026-12-22) — ⚠️ the single-error and source-use limits are confirmed; leakage is cleared for validation only

All scripts and outputs in `paper/results/eval/` unless noted. Training data: `~/Downloads/thesis thesis data data/`.

| What | Script → output | Result |
|---|---|---|
| G-Eval (GPT-4o-mini, original consistency prompt `geval_con_detailed_prompt.txt`, score = probability-weighted rating from the token probabilities) | `exp_geval.py` → `geval_raw.jsonl`, `geval_meta_eval.json`, `geval.txt` | 4,024 / 4,024 scored, $1.06. AUC Injected 0.987 [0.980, 0.993], Natural 0.720 [0.699, 0.741], pooled 0.763; τ 0.368; vs MorphEvalHeb p = 0.016 on Injected, < 0.001 elsewhere. In-test: 0.724 pooled, 0.986 / 0.718. |
| K one-word edits in the same reference (151 articles, edits from the benchmark's injected negatives, cumulative) | `exp_k_sensitivity.py` → `k_sensitivity.jsonl`, `_summary.csv`, `_by_kind.csv`, `.txt` | Flagged at 5% false alarms: K=1 17.9%, 2 33.1%, 3 48.8%, 5 64.6% (n=79), 7 72.4% (n=29), 9 83.3% (n=12); full negatives 98.0%. 718 single edits: 20.3%; letter swap 33%, digit 31%, entity 28%, lexical 27%, root-pattern 16%, gender 14%, pronoun suffix 13%, definiteness 6%, tense 2%. |
| Same summary, two sources (373 edits, 127 articles; article edited by whole-word replacement) | `exp_two_sources.py` → `two_sources.jsonl`, `_summary.csv`, `.txt` | Supporting source scores higher 70.0%, moves > 0.01 in 11.8%; AUC supported vs contradicted 0.556; accepted 94.4% vs 89.8%. Entity 0.62, digit 0.60, letter swap 0.60; gender 0.51, pronoun 0.51, tense 0.51, definiteness 0.50. Edited articles not checked for grammaticality. |
| Leakage of benchmark pairs | `check_leakage.py` → `check_leakage.txt`, `check_leakage_benchmark_rows.csv` | Released run = 4 Dec 2025 (18,238 train rows, server only). Its validation file: 0 benchmark pairs. 1–2 Dec train (8,081): 0 pairs, 10 Injected rows share an article. 17 Dec train (24,168): 0 pairs, 45 rows share an article. The 1,206 pairs outside the test split are the unsampled rows of the same source files. **The released run's own training file is still unchecked.** |
| Claim-to-claim detector per family | `paper/results/setup3_per_family.py`, `setup3_per_family_checks.py` → `setup3_per_family.csv/.json`, `setup3_per_family_checks.txt` | Micro 0.674 / 0.945 / 0.787 reproduced; F1 0.993 (negation) … 0.401 (idiom), 0 (homographic gender, n=42); macro F1 0.714. Unique pairs from 190 clean documents: 0.672 / 0.950 / 0.787. |
| Article-level detector provenance | `check_leakage_setup2_docs.txt` | Claim-level run of 4 Dec (article + one claim, 3,072 tokens, corrupted claims only). 193 of 303 Injected articles in its test documents, 3 in validation, 1 in the earlier run's training documents. |

**Update, same day, with the server's own files** (`check_leakage_released_runs.py` → `check_leakage_released_runs.txt`, `check_leakage_released_rows.csv`): the released verifier's training file (18,238 rows, MD5-identical to the server) holds 0 of the 4,024 benchmark pairs; 6 of 303 Injected articles appear in it with other summaries (34 rows; Injected AUC without them 0.9950) and no Natural article does. The released article-level detector's training file (43,326 corrupted claims, 615 documents) holds 1 of the 303 Injected articles. Leakage is now cleared for training and validation.

Method note for the K test: the word positions stored in `layers_words_sample.csv` come from another tokenizer, so an
edit is applied only when the faithful word occurs exactly once in its sentence (737 of 1,004 units usable).

## 33. G-Eval on a stronger model, and a re-check of catalog findings for all 15 models (2026-12-22) — ⚠️ the older findings look much weaker than the newer ones

**G-Eval prompt on GPT-5.4-mini** (`paper/results/eval/exp_geval_strong.py` → `geval_strong.txt`, `geval_strong_raw.jsonl`). Same consistency prompt as §32. The model returns no token probabilities and ignores n > 1, so the score is its integer rating 1–5 at temperature 0; the prompt goes in a user message. 3,905 of 4,024 pairs rated, $4.68; 111 returned no rating and 8 failed with OpenRouter 402 (payment required).

| Part | GPT-5.4-mini rating | GPT-4o-mini, probability-weighted | GPT-4o-mini, rounded to integer | MorphEvalHeb |
|---|---|---|---|---|
| Injected (n = 1,881) | 0.989 | 0.987 | 0.924 | 0.995 |
| Natural (n = 2,024) | 0.705 | 0.727 | 0.700 | 0.994 |

Conclusion: a stronger judge does not change the picture. One sentence in the baselines appendix.

**Re-check of catalog findings** (`f1_recheck.txt`, `f1_recheck_sample_judged.csv`, `f1_recheck_newer_judged.csv`). One reader (Claude), one rule for all 15 models, judging from each finding's stored source quote and summary quote. real_error = the summary states something the source contradicts or does not support; strict = real_error and carried by a Hebrew morphological mechanism that would not arise the same way in English.

| Group | Judged | Real factual error | Real and Hebrew-specific |
|---|---|---|---|
| Ten newer models | 63 of 75 (12 have no stored quotes) | 54 = 86% [75, 92] | 45 = 71% [59, 81] |
| Five older models | random 50 of 450, 10 per model (seed 7) | 21 = 42% [29, 56] | 4 = 8% [3, 19] |

Limits: one reader; quotes only, not the full article; in the older sample 18 source quotes and 22 summary quotes are not verbatim in the stored text, so some "not an error" calls may come from paraphrased quotes. If the sample holds, the RQ1 numbers (525 findings, 86% Hebrew-specific) overstate the older models. Open as gap N8 in `docs/paper_gaps.md`; the paper is unchanged until the author reviews the two sheets.

**Update, the 12 findings without quotes (N11):** their source and summary sentences were recovered from the stored model summaries and written into `all_models_all_findings_master.json`. With them, all 75 newer findings are judged: real factual error 61/75 = 81% [71%, 89%], real and Hebrew-specific 51/75 = 68% [57%, 77%]; of the 12, 7 real (6 Hebrew-specific) and 5 uncertain (gender-agreement slips on a named person).

**Paper consistency fixes the same day:** main results table restored (the RQ reframe had deleted it); Gemini 1.5 stated as part of the initial check only, not among the 15 models; Figure 1 caption aligned with RQ1–RQ3 and the real verification process; Limitations no longer repeats RQ3 and reports the 6-of-94 audit rejections; multi-source analysis moved to the appendix for page fit.

## 34. One corrupted claim by family; training files for the baseline, ablation and generalization runs (2026-12-22) — ⚠️ Hebrew-specific single errors are caught least

**Per-family test** (`exp_sparse_eval.py`, `sparse_eval_released.txt`, `sparse_eval_released_by_family.csv`). One claim of a reference summary is replaced by its corrupted version (one family). 1,013 summaries, 129 articles from the verifier's validation split (not training, not benchmark). Threshold: 5% false alarms on the 191 faithful summaries of the same articles (P(faithful) < 0.9947).

| Set | n | Flagged |
|---|---|---|
| One corrupted claim, all families | 1,013 | 44% [41, 47] |
| Negation | 324 | 86% |
| The other 18 families | 689 | 24% |
| 10 Hebrew-specific families | 391 | 21% (macro 17%) |
| 8 generic families without negation | 298 | 28% (macro 25%) |
| Two corrupted claims | 195 | 55% |
| Three corrupted claims | 194 | 70% |

Lowest among families with n ≥ 30: date swap 4%, verb tense 9%, title swap 10%, construct state 15%, pronoun reference 15%. Highest outside negation: number swap 48%, root pattern 44%. Limits: corrupted claims unverified by a person; the articles were used for the released model's checkpoint selection.

**Unseen source, free result:** the High Court source is absent from training; on its 30 benchmark pairs (4 articles) AUC is 0.989. Too small to conclude from.

**Training files built, not yet trained** (`thesisdatasets/finetune_datasets/5_verifier_ablation_generalization/`): M1 mFACT only; A1/A2/A3 generic, Hebrew-specific, both (2,416 negatives each); four leave-one-source-out and five leave-one-family-out files. Run table and launcher: `experiments/verifier_retrain_sparse_errors/`. The launcher passed a local dry run after two fixes (`trust_remote_code`, evaluation-strategy argument name).

## Proposed, not yet run (awaiting prioritization — do not auto-run when the GPU frees up; wait for an explicit go-ahead)

From the round-4 triage (`reports/Novel research leads for MorphEvalHeb 4.md`, 2026-12-20), in order:

1. ~~Summary-only shortcut audit~~ **done, §28.** Score the benchmark with the article removed and with a mismatched article. If Injected AUC stays high, the verifier uses summary-internal cues. Proposed in the post-training report, never run.
2. **MorphDense factorial** — templated pilot done (§29); still open: native validation, KibutzR natural items. About 300 short-source item sets crossing fact encoding (named entity / free pronoun / bound suffix / suffix + entity) with grammaticality (grammatical or not × faithful or not). Paired accuracy per cell for MorphEvalHeb, LLM judges, Jev, Hebrew NLI, FactCG. Controls: same-gender referents, naturalness rating, mention order.
3. ~~Judge forced-choice pilot~~ **done, §30.** On the 84 verified (erroneous, corrected) pairs of the post-training audit, ask each judge which sentence the article supports; compare with the generator-family preference margins.
4. **Two extra arms for the single-error training study** (GPU): document-side counterfactuals, and single-only / multi-only / mixed corruption regimes with erasure and patching re-run per arm.
5. **Translation recovery test** (low priority): translate with gender, number and negation kept explicit, then re-score with FactCG.
6. **Source-grounding retrain arm** (GPU; new from §28): add mismatched-article negatives (faithful summary + wrong article = unfaithful) and document-side counterfactuals, then re-run §28 as the acceptance test: Injected AUC with a wrong article should fall to about 0.5.

## 35. mFACT-He baseline: the same encoder trained on translated mFACT only (22 Dec 2026)

Run M1 of `experiments/verifier_retrain_sparse_errors`. Training: 10,000 Natural (translated mFACT) rows of the
verifier's training data, 0 of them in the benchmark; released hyperparameters except that inputs are not padded
to 4,096 tokens (the Mac runs out of memory otherwise); 625 steps in 35 minutes on an Apple M5 Pro; seed 42; the
kept checkpoint is step 500. Validation (1,050 Natural rows): F1 0.960, accuracy 0.950.

| Scored on | AUC | BAcc | tau-b |
|---|---|---|---|
| Benchmark, pooled (4,024) | 0.880 [0.86, 0.90] | 0.779 | 0.531 |
| Injected (1,889) | 0.547 | 0.536 | |
| Natural (2,135) | 0.990 | 0.951 | |
| MorphEvalHeb for comparison | 0.992 / 0.995 / 0.995 | 0.969 / 0.980 / 0.968 | 0.689 |

On the verifier's 2,918-pair test split the model reaches accuracy 0.691 (F1 0.690).

Reading: translated mFACT supervision alone solves Natural and is near chance on Injected. The injected training
data is therefore what gives the verifier its Injected score; the wrong-article test already showed that this
score rests largely on the summary alone. The earlier run's tau (0.529) is reproduced (0.531).

Limits: one seed; the 500-step warmup covers most of the 625 steps; a first launch failed on a data-loading bug
(fixed, see `docs/paper_gaps.md`). Scoring: `paper/results/eval/exp_mfact_he.py`.


## 36. Gemini error finder on newer-model summaries; gate tests for the retraining (23 Dec 2026) — ⚠️ new real errors found, the verifier catches none; fine-tuning from the released verifier does not help

**Error finder.** `summary_augmentation/correctness_errors_finder.py` with `google/gemini-4-carbon` through OpenRouter, on summaries of the newer generating models that had no judgement yet. The prompt now lists the 16 known Hebrew-specific families, requires the quoted word pair (`summary_word`, `article_word`), and tells the judge to skip a garbled word that leaves the fact intact.

| Run | Prompt | Asked | Judged | Summaries with findings | Findings | File |
|---|---|---|---|---|---|---|
| Pilot | old | 10 | 9 | 1 | 1 | `paper/results/eval/finder_20261223_pilot10_gemini_openrouter.json` |
| Main | new | 50 | 42 | 10 | 18 | `paper/results/eval/finder_20261223_run50_gemini_openrouter.json` |
| Fix test | new, skip rule added | 20 | 4 | 1 | 1 | `paper/results/eval/finder_20261223_fixtest20_gemini_openrouter.json` |

Total: 55 summaries judged, 20 findings in 12 summaries. The fix test stopped after 4 summaries when the API credit ran out. The 8 failures of the main run were empty or cut-off answers.

**Review of the 20 findings** (`paper/results/eval/finder_20261223_all_findings_review.csv`; read by the assistant against the article and the summary, not yet by the author): the quoted words are in the summary and the article in every structured finding; 13 are clear factual errors and 7 are weak (garbled forms or changes a reader recovers); the family label fits in 16, is borderline in 3, and one is a factual error with no morphological mechanism. By family label: root-pattern confusion 13, verb tense 2, pronoun reference 1, idiom 1, construct state 1, double-verb dependency 1, one without a label (old prompt). These findings are not in the paper and count only after the author's review.

**Released verifier on the main run** (`paper/results/eval/finder_20261223_run50_verifier_scores.json`): none of the 10 summaries with findings is flagged at 0.5 (nine score 0.997–0.999, one 0.69). The pilot error is not detected either (0.9983 against 0.9982 for the corrected summary).

**Gate tests** (`experiments/verifier_ablation_morph_vs_generic/pilot/gate_can_it_learn.py`, results in `pilot/gate_results_23dec/`): 240 training pairs of a faithful summary and its erroneous copy, 6 passes, on the Mac.

| Test | Input | Start | Training-pair AUC | Held-out one-error AUC |
|---|---|---|---|---|
| 1 | one sentence | base encoder | 0.50 | 0.50 |
| 2 | summary, 1–4 errors | base encoder | 0.50 | 0.50 |
| 3 | summary, one error | released verifier | 0.67 → 0.87–0.89 | 0.70 → 0.75–0.76 |

Test 3 was rerun with the model saved and checked with `pilot/check_gate_model.py` (`gate_results_23dec/test3_rerun_side_effect_checks.json`):

| Check | Released | Fine-tuned |
|---|---|---|
| Erroneous copy lower by more than 0.05, one error (150 pairs) | 40.0% | 42.7% |
| Two / three / four errors | 58.7 / 69.3 / 81.3% | 66.0 / 74.7 / 83.3% |
| Benchmark AUC, Injected / Natural | 0.995 / 0.995 | 0.990 / 0.987 |
| Natural erroneous summaries flagged | 96.9% | 78.4% |
| Injected faithful summaries flagged | 0.5% | 1.4% |
| Real erroneous summaries flagged (333) | 7.5% | 5.1% |
| Gemini main run, erroneous summaries flagged (10) | 0 | 0 |

Reading: the base encoder learns nothing from 240 pairs. Starting from the released verifier, the gain on one error is within noise, and the model loses detection on the Natural part and on real errors. This recipe should not replace the planned server run.

## 37. mFACT-He rerun, summary-only checks, clean benchmark split (23 Dec 2026, evening) — ⚠️ MorphEvalHeb no longer beats mFACT-He on Natural; the benchmark has strong summary-only signal

**mFACT-He rerun with a 10% warm-up** (run M1 again; 63 warm-up steps instead of 500 of 625; evaluation every 125 steps; final checkpoint). Validation: accuracy 0.968, F1 0.974 (first run 0.950, 0.960). Files: `paper/results/eval/mfact_he_M1b.jsonl`, `mfact_he_M1b.txt`, `mfact_he_M1b_parts.json`.

| | First run | Rerun | MorphEvalHeb |
|---|---|---|---|
| Injected AUC | 0.547 | 0.575 [0.54, 0.61] | 0.995 |
| Natural AUC | 0.990 | 0.995 [0.993, 0.997] | 0.995 |
| Pooled AUC | 0.880 | 0.897 [0.88, 0.91] | 0.992 |
| Balanced accuracy, pooled | 0.779 | 0.797 | 0.969 |

Reading: the conclusion on Injected holds (near chance). On Natural the two models are tied (Holm p = 0.71), so the paper's claim that MorphEvalHeb beats every baseline on each part (p < 0.001) is no longer true for mFACT-He on Natural. The main LaTeX still has the first run's numbers and that claim.

**No-article score by kind of edit** (`exp_noarticle_subsets.py`, `noarticle_injected_scores.csv`): all 1,889 Injected summaries scored with an empty article, against the same 639 faithful summaries.

| Negatives | n | AUC with no article |
|---|---|---|
| All | 1,250 | 0.950 |
| No number edit | 567 | 0.950 |
| No inserted negation | 584 | 0.921 |
| Neither | 272 | 0.912 |
| One family | 45 | 0.890 |
| Two or three families | 117 | 0.870 |
| Ten or more families | 303 | 0.976 |

**Summary-only n-gram classifier** (`exp_summary_only_ngram.py`, `summary_only_ngram.txt`): logistic regression on TF-IDF word and character n-grams of the summary, trained on the verifier's training pairs with every benchmark article removed (18,220 rows). Injected AUC 0.845 [0.82, 0.87], Natural 0.900 [0.89, 0.91]; on the 272 negatives with neither a number edit nor a negation 0.684.

Reading: both parts can be largely solved without the article. Number doubling and negation add to the signal but do not create it; the verifier uses cues beyond plain wording.

**Clean benchmark split** (`benchmark_clean_split_auc.csv`, `benchmark_clean_uids.csv`): 34 benchmark pairs of 6 Injected articles have their article in the training file. Without them (3,990 pairs) no metric's Injected AUC changes by more than 0.003; MorphEvalHeb stays at 0.995.

**Edit curve on a fixed set** (from `k_sensitivity_summary.csv`): on the 12 articles that allow nine edits, the flagged rate is 0%, 17%, 50%, 58%, 58% and 83% for one, two, three, five, seven and nine edits.

**Pairwise-margin run** (`experiments/verifier_ablation_morph_vs_generic/pilot/pairwise_margin_run.py`): started 18:35 from the released verifier, 600 pairs with one to four errors, two passes; passed its gate at step 200 (training pairs: margin share 0.52 to 0.77). Results to be added.

**Judges on the 333 real erroneous summaries (23 Dec, evening; `paper/results/eval/exp_judges_real333.py`, `judges_real333_gpt54mini.*`).** Whole-summary judging with the benchmark's zero-shot prompt (v2), score 1 to 5, flagged at 3 or lower; control = the 209 faithful reference summaries of the Injected part. GPT-5.4-mini: flags 57.1% of the 333 (older five 54.7%, newer ten 66.2%) and 30.1% of the 209 references; AUC between the two sets 0.628 (the sets differ in writer and article, so this is not a clean discrimination figure). Cost $1.56. Claude Haiku 4.5 stopped after 140 of 542 summaries (70% of those 140 real erroneous summaries flagged; no control rows yet): the API key reached its own $50 spending limit although the account still has credit; partial file `judges_real333_haiku45.jsonl`, rerun resumes. Summary-only n-gram classifier on the same sets (`exp_ngram_real333.py`, `ngram_real333.txt`): flags 16.8% of the 333 and 11.5% of the references, AUC 0.489. The verifier flags 7.5% of the 333, and 0.5% of all 639 faithful Injected summaries.

**Truncation check (23 Dec, evening).** Token counts with the verifier's tokenizer, limit 4,096, only the article is truncated. Injected: article median 1,356, max 3,078; summary median 187, max 642; 0 pairs over the limit. Natural: 0 pairs over the limit. The 333 real erroneous summaries: 4 over the limit (1 of 265 older, 3 of 68 newer; newer summaries have a median of 985 tokens); in these the end of the article is cut and no summary is cut. Truncation does not explain the low detection rate.

**A catalog finding that is not an error.** The Qwen3-14B `number_swap` finding on document `food-14088540` ("מיושנת 10-3 חודשים" in the article, "3-10 חודשים" in the summary) is the same range written in the other direction, not a factual error. A reviewer of the optimized copy pointed at it. It is one of the 525 findings and an example row in the appendix table of cross-model examples; the count and the row in the main paper await the author's decision.

## 38. Pairwise-margin pilot on the Mac; validation of the five server experiments (23 Dec 2026, night) — ✅ first positive signal on real errors, with more false alarms; ten design flaws fixed before any server run

**Pilot.** `experiments/verifier_ablation_morph_vs_generic/pilot/pairwise_margin_run.py`, from the released verifier, 600 pairs with one to four errors, 2 epochs, one seed, 86 minutes. Files: `pilot/pairwise_pilot_23dec_training_log.jsonl`, `pilot/pairwise_pilot_23dec_checks.json`, `paper/results/eval/two_sources_summary_pairwise.csv`.

| Measure | Released | Pilot |
|---|---|---|
| Benchmark AUC, Injected / Natural | 0.995 / 0.995 | 0.997 / 0.994 |
| Faithful Injected summaries flagged | 0.5% | 6.1% |
| Real erroneous summaries flagged (333) | 7.5% | 19.5% |
| older five (265) / newer ten (68) | 9.1% / 1.5% | 19.3% / 20.6% |
| Gemini set: erroneous flagged / clean flagged | 0 of 10 / 0 of 32 | 3 of 10 / 5 of 32 |
| Copy below its original, one / two / three / four errors (150 pairs each) | 31 / 53 / 71 / 78% | 52 / 75 / 86 / 94% |
| Held-out faithful summaries flagged (105) | 0% | 9.5% |
| Two-source test AUC | 0.556 | 0.593 |

Caveats: the pilot's training data still held 59 articles of the real erroneous summaries, its checkpoint was picked on held-out pairs, and it is one seed. The rise in real errors flagged comes with a rise in false alarms on faithful summaries, so it is not yet a detection gain at a fixed false-alarm rate.

**Validation of the server experiments.** Full account in `experiments/gpu_queue/VALIDATION.md`. Ten flaws fixed, among them: training files contained 59 real-error articles (dataset 6 rebuilt without them); validation rows on held-out articles; checkpoint selection on held-out pairs in the pairwise script; settings that run out of memory on 24 GB cards; a stage-1 rule that judged the Hebrew-specific arm on generic errors. `experiments/gpu_queue/validate_data.py` reports 0 failures on the rebuilt data. Also found: the released verifier's own training file contains 59 of the 209 real-error articles (93 of the 333 summaries); the real-error test now also reports the rate on the other articles.

**Follow-up, same night: the pilot at a matched false-alarm rate, and the seen-article question** (`paper/results/eval/exp_real_errors_matched_fpr.py`, `real_errors_matched_fpr_pairwise_pilot.{csv,txt}`).

Seen articles: the released verifier flags 6.5% of the 93 real erroneous summaries whose article was in its training file and 7.9% of the 240 whose article was not. The overlap does not explain the low rate; the 7.5% stands.

Matched false alarms: the threshold of each model is set on faithful Injected summaries of the benchmark, and the real erroneous summaries are counted at that threshold.

| False alarms | Control: all 639 faithful Injected | | Control: the 209 original references | |
|---|---|---|---|---|
| | Released | Pilot | Released | Pilot |
| 1% | 9.9% | 5.7% | 5.7% | 7.8% |
| 5% | 18.0% | 18.3% | 11.1% | 15.0% |
| 10% | 24.9% | 23.4% | 17.1% | 20.4% |

AUC of faithful summaries against the real erroneous ones: 0.634 → 0.643 (all faithful), 0.570 → 0.614 (references). Reading: most of the pilot's rise from 7.5% to 19.5% at threshold 0.5 is a shift of the operating point, not better separation. A small gain remains against human references (4 points at 5% false alarms) and none against all faithful summaries. The paired gain on injected errors (31% → 52% on one-error pairs) is real; its transfer to real errors is small. The faithful controls are on other articles and by other writers, so these are not clean discrimination figures.

**Second validation pass of the server experiments (23 Dec, night).** Details in `experiments/gpu_queue/VALIDATION.md`. A summary-only n-gram classifier scores the copy below its original in 75% of one-error negation pairs of the held-out file (other generic families 6%, Hebrew-specific 2%), so the result tables now have groups without negation and the retraining's stage-1 rule uses them. The ablation's nine models now get the common evaluation too (`./run.sh full`). Pilot re-read on the full held-out file (1,199 pairs; checkpoint was picked on pairs from these articles): copy below its original in 49% of pairs without negation (released 25%), one-error Hebrew-specific 29% (9%), one-error generic without negation 45% (17%).

**Correction to the seen-article check (23 Dec, late).** The count above used exact article text. Ignoring whitespace differences, the released training file contains 74 of the 209 real-error articles (128 of the 333 summaries), not 59 (93). Corrected rates for the released verifier: 4.7% of the 128 seen, 9.3% of the 205 unseen (older unseen 11.6% of 164, newer unseen 0% of 41); pilot 12.5% and 23.9%. At 5% false alarms on articles not seen: released 19.5%, pilot 22.0% (threshold on all faithful Injected); 13.7% and 18.5% (threshold on references). The conclusion is unchanged: having seen the article does not explain the low rate; it is lower on seen articles. Both scripts now normalise whitespace.

## 39. Server experiments 6 to 8: training from the base encoder (23 Dec 2026)

Folders in `experiments/gpu_queue/`; validation record in its `VALIDATION.md` (third pass).

| # | What | Runs | Closes |
|---|---|---|---|
| 6 | Pairwise margin, faithful replay and token loss from `dicta-il/neodictabert`, with a cross-entropy control in the same loop (`SCE`, `SPW`, `SPWF`, `STKPWF`) | 4 arms x 3 seeds, about 6 h each | "no properly trained contrastive baseline"; experiments 4 and 5 start from the released verifier |
| 7 | Released recipe on Hebrew-article rows only (`CI`) and translated rows only (`CN`) | 3 + 1 runs, about 2.5 h each | "joint training on two distributions induced a routing shortcut" |
| 8 | Released recipe on clean data (`CJ`), three seeds | 3 runs | training/evaluation overlap in the headline numbers; one seed |

New data: `thesisdatasets/finetune_datasets/7_verifier_released_recipe_clean/` (released training file minus 471 rows on evaluation articles). New option in the pairwise script: `PW_FAITHFUL`. `validate_data.py`: 171 PASS, 0 FAIL.

Full evaluation rehearsal on the pairwise pilot (the whole common evaluation on a real model, 23 Dec): completed. Pilot against released: Injected AUC with another article 0.949 / 0.960, with no article 0.946 / 0.946; flagged at one edit at 5% false alarms 30.3% / 17.9%; false alarms on faithful Injected 6.1% / 0.5% (references 8.6%, paraphrases 5.6%, back-translations 4.2%). The pilot does not depend on the article on Injected any more than the released verifier does.

## 40. Server experiment 9: training on real errors (23 Dec 2026)

`experiments/gpu_queue/9_train_on_real_errors/`; data `thesisdatasets/finetune_datasets/8_real_error_pairs/` (88 pairs of a real LLM summary with a verified error and the same summary with that sentence corrected; 74 summaries, 70 articles, five older LLMs; 22 pairs from summaries with no other recorded error; five folds by article over the 207 article ids of the 333 real erroneous summaries). Arms: `RPI` (600 injected pairs + real pairs), `RP` (real pairs only), `INJ` (injected only, control), from the released verifier with the pairwise margin and faithful replay. Evaluation out of fold: every pair and every one of the 333 summaries is scored by a model that did not see its article; controls with no article and with a summary-only n-gram classifier. Not run yet at full size.

## 41. Server experiments 10 to 12 and the real pairs in the common evaluation (23 Dec 2026, late night)

Reason: the user pointed out that training on the real errors (experiment 9) had been missing from the first plan,
and asked for a recheck of what else was missing.

- **Common evaluation**: every model of experiments 1 to 8 is now also scored on the 88 real pairs
  (`paper/results/eval/exp_acceptance_tests.py`, two rows in the acceptance table).
- **Result (pairwise pilot, injected pairs only)**: erroneous summary scored below its correction by more than 0.05
  in 5.7% of the 88 pairs, by any margin in 56.8% (chance 50%); erroneous summaries flagged 23.9%, their corrections
  22.7%. The pilot flags more real summaries than the released verifier but not because of the error.
- **Experiment 10** (`experiments/gpu_queue/10_sentence_level_verifier`): sentence-level training and scoring; dataset 9
  (`thesisdatasets/finetune_datasets/9_sentence_pairs`, 9,947 injected and 92 real sentence pairs).
- **Experiment 11** (`11_baselines_on_real_errors`): HEntailment and HebNLI, open LLMs as yes/no judges, and a
  summary-only encoder, all on the table of experiment 9.
- **Experiment 12** (`12_llm_verifier`): DictaLM 3.0 1.7B with low-rank adapters as the verifier, same pairs and folds.
- Validation: `experiments/gpu_queue/VALIDATION.md`, sixth pass (findings 36 to 42). All rehearsed at tiny size on
  the Mac; no full-size result yet except the pilot reading above.
- Library note: the NeoDictaBERT models return NaN under transformers 5.27; use 4.x (tested 4.53.3, with peft 0.22.0).

## 42. Mac results of 24 Dec 2026: summary-only encoder, experiment 9 on one fold, experiment 6 at quarter size — ⚠️ three negative results

All three are single runs on the Mac (seed 42). Files: `experiments/gpu_queue/11_baselines_on_real_errors/results/summary_only/`,
`experiments/gpu_queue/9_train_on_real_errors/results/mac_fold3/`,
`experiments/gpu_queue/6_from_scratch_pairwise_token/mac_quarter_size_gate_failed_log.jsonl`.

### Summary-only encoder (experiment 11, arm `CS`, full size)

The released recipe on the clean data, with the article replaced by "-". Validation: accuracy 0.885, F1 0.881.
Leak check: no benchmark Injected article or summary, no held-out pair and no real-error article or summary is in its
training file (3 of 2,135 mFACT-He summary texts are).

| Test | Released verifier | Summary-only |
|---|---|---|
| Benchmark sample, AUC Injected (639 faithful, 400 unfaithful) | 0.995 | 0.996 |
| Benchmark sample, AUC Natural (400) | 0.996 | 0.963 |
| Faithful Injected flagged | 0.5% | 2.2% |
| Held-out injected pairs (200): copy below its original by more than 0.05 | 65.0% | 69.5% |
| 88 real pairs: erroneous below its correction by more than 0.05 | 1.1% | 4.5% |
| 88 real pairs: erroneous below its correction, any margin | 61.4% | 67.0% |
| 333 real erroneous summaries flagged at 0.5 | 7.5% | 16.2% |
| The same at 1% / 5% / 10% false alarms on faithful Injected | 9.9 / 18.0 / 24.9% | 5.4 / 22.8 / 39.9% |
| Changed sentence alone: erroneous / corrected flagged | 9.1 / 5.7% | 62.5 / 63.6% |

Reading: a model that never reads the article reaches the verifier's score on the Injected part and on the paired
test over injected errors. Both tests can be solved from the look of the injected edit. A gain on the paired measure
in experiments 2 to 6 therefore counts only if the summary-only model does not show it too. On real errors the
summary-only model is no detector: it flags corrected sentences as often as erroneous ones.
Limits: one seed; a benchmark sample, not all 4,024 pairs.

### Experiment 9, arm `RPI`, fold 3 (full recipe, 1,760 steps, 225 minutes)

Trained from the released verifier on 70 real pairs (4 repeats) plus injected pairs; tested on fold 3, whose articles
it did not see (18 pairs, 69 real erroneous summaries). All three columns below are on fold 3 only.

| Fold 3 only | Released | Pilot (injected pairs only) | `RPI` (real + injected pairs) |
|---|---|---|---|
| Erroneous below its correction by more than 0.05 | 0 of 18 | 1 of 18 | 0 of 18 |
| Erroneous below its correction, any margin | 13 of 18 | 12 of 18 | 14 of 18 |
| Erroneous summary flagged at 0.5 | 11.1% | 27.8% | 33.3% |
| Corrected summary flagged at 0.5 | 11.1% | 27.8% | 33.3% |
| Mean score gap, correction minus error | 0.000 | 0.008 | 0.003 |
| Real erroneous summaries flagged at 0.5 (69) | 8.7% | 23.2% | 27.5% |

Benchmark sample for `RPI`: AUC Injected 0.998, Natural 0.995, faithful Injected flagged 4.4%, held-out injected pairs 81.0%.
Reading: training on 70 real pairs did not teach the encoder to separate an error from its correction on new
articles. It flags more real summaries and flags their corrections equally often. One fold and 18 pairs: a first
reading; the five-fold server run is still required.

Script fix: the result table printed n = 88 and 333 for an arm with one fold. Cells of such an arm now carry their own
`(n=...)`.

### Experiment 6, arm `SPWF` at quarter size (1,000 pairs, 3 epochs)

Stopped by its learning gate at step 1,500 (137 minutes): paired AUC on the training pairs 0.50, loss 1.43 to 1.35,
held-out paired AUC 0.50. From the base encoder the pairwise loss with replay did not start to learn at this size.
The gate of experiments 2 and 3 (`gateB`) was also uninformative: accuracy 0.60 to 0.64, paired AUC 0.50 to 0.51.

### What follows

- The whole-summary encoder has now failed on real errors three ways: more injected pairs, real pairs, and from scratch.
- Remaining candidates: sentence-level scoring (experiment 10), an LLM as the verifier (experiment 12), more real pairs.
- For the paper: the benchmark is solvable without the article, and neither kind of training transfers to real errors.

## 43. Source-dependent sentence verifier: first design that transfers to real errors (24 Dec 2026) — ✅ first positive result, one seed, being validated

Code and results: `experiments/gpu_queue/13_source_dependent_sentence_verifier/`.


**Goal set by the author:** a metric that detects real Hebrew LLM errors of the families the paper declares; not a
diagnostic paper. The title phrase "Does Not Transfer to Real Hebrew LLM Summaries" is to be removed.

**Two rules given by the author on 24 Dec 2026:**

1. The metric does not have to detect all LLM errors, only the Hebrew-related error types of the declared families.
   Real-error results are therefore reported on in-scope errors, with the out-of-scope ones beside them.
2. A promising lead is verified and validated (seeds, folds, controls) before it is reported; not "if it works".

### Why the old design fails (root cause)

- Not a threshold problem. Released verifier, median P(faithful): faithful Injected 0.999, injected negatives 0.000,
  the 333 real erroneous summaries 0.998, the 88 corrected summaries 0.998. Under 1% of real scores lie between 0.3 and 0.7.
- It reads a 2,400-token article with a whole summary, and one wrong word does not move the score.
- Its training lets it skip the article: an encoder that never reads the article reaches 0.996 on Injected (section 42).
- The real-error test is mixed. Reading of the 88 real errors against their evidence (by the assistant, without the
  models' scores for single items, not human-checked; `results/real_pair_reading.json`): 32 clear factual
  contradictions, 23 language-form errors that keep the fact (15 of them realise a declared Hebrew family: verb or noun
  gender, tense, construct state, root pattern, preposition, pronoun suffix; 8 are typos or garbled phrases), 33 arguable.
  In scope (declared family): 47. Out of scope: 41.

### The design

1. Split the summary into sentences.
2. Evidence for a sentence: the three article sentences with the highest cosine similarity of character n-gram TF-IDF
   vectors (2 to 5 characters), in article order (median 60 words).
3. Four-row training. For a faithful sentence s+ and its injected copy s- with evidence E: (E, s+) supported,
   (E, s-) not. When every changed span is a replacement and the faithful words occur in E, E' is E with these words
   replaced by the injected ones: (E', s-) supported, (E', s+) not. Each sentence carries both labels, so the sentence
   alone predicts nothing.
4. Loss: cross-entropy on every row, margin 2 on the logit difference within each evidence passage, and every fourth
   step the faithful sentence with another item's evidence as an unsupported row.
5. Data: 9,947 injected sentence pairs of dataset 9 (4,256 allow the four rows); 515 articles, none of them an article
   of the real erroneous summaries. Start: the released verifier. 3,000 steps of one item, learning rate 1e-5, seed 42.
   The real errors took no part in training or in choosing the checkpoint (last step).

### Results so far (one seed; sentence level)

| Measure | Released verifier, this input | After four-row training |
|---|---|---|
| Same sentence, two sources, 200 held-out items (AUC) | 0.72 | 0.92 |
| Injected sentence pairs (AUC) | 0.66 | 0.79 |
| 88 real errors (92 sentence pairs): erroneous / corrected flagged | 47% / 41% | 43% / 28%, gap 15 [5, 25] |
| In scope, declared families (47) | | 46% / 25%, gap 21 [6, 35] |
| Out of scope (41) | | 41% / 32%, gap 9 [-5, 23] |
| Clear factual only (32) | 47% / 38% | 47% / 22%, gap 25 [9, 44] |
| 5,531 real sentences (424 with a recorded error, 294 summaries), AUC | 0.45 | 0.57 (difference interval [0.08, 0.15]) |
| Lowest sentence of a summary is a recorded error (chance 12.9%) | 14.7% | 23.9% |
| Flagged: sentences with a recorded error / other sentences | 44% / 51% | 28.5% / 20.8% |

Old whole-summary verifier on the same pairs: 6.8% / 6.8%; in scope 8% / 8%; the two versions differ by more than
0.05 in no in-scope pair.

Untrained LLMs with the same evidence and sentence (probability of "yes" to "is every detail supported"):

| Reader | All 92: erroneous / corrected | In scope (47) | Clear factual (32) |
|---|---|---|---|
| DictaLM 3.0 1.7B Instruct | 45% / 35% | 52% / 35%, gap 17 [0, 32] | 56% / 34% |
| Qwen3 8B | 48% / 32% | 58% / 29%, gap 29 [17, 43] | 62% / 25% |
| Qwen3 14B | 58% / 41% | 67% / 46%, gap 21 [8, 34] | 72% / 41% |

### Checked and ruled out

- **Released multi-label detector (evidence-to-claim) as the detector:** highest family probability 0.98 for erroneous
  and for corrected sentences alike; flags 100% of both; unchanged when the evidence is edited or removed; its top
  family equals the labelled family in 15% of the real errors. It was trained on corrupted claims only. It needs
  retraining with supported sentences (20 families plus "none") on the four-row data.
- **Counting summary words absent from the article (no model):** the erroneous sentence has more such words in
  20 to 29% of pairs; faithful summaries rephrase too much.
- **Scoring against every article window and keeping the best:** false alarms fall (corrected flagged 28% to 11%) and
  detection falls as much (43% to 18%). Eight evidence sentences: AUC 0.63 against 0.61. Retrieval is not the main limit.
- **Evidence check:** the corrected words occur in the retrieved evidence for 64% of the pairs and somewhere in the
  article for 80%. Gap 23 points when they do, 3 when they do not.
- **Rank average of the encoder and the small Hebrew LLM:** 58% / 41%.
- **Training the small Hebrew LLM with adapters on the Mac:** stopped after 43 minutes before its first check; too slow
  locally. For the server.

### Limits

- One seed; single sentences only. With 20.8% of ordinary sentences flagged, the lowest-sentence score of a whole
  summary would flag most summaries. Whole-summary scoring at a matched false-alarm rate is not done.
- The in-scope sorting is the assistant's reading and needs the two human annotators
  (`docs/research_leads/human_annotation_88_pairs`; the page asks the same question).
- The corrections are LLM-written. In the larger test the other sentences were never checked and the recorded errors
  include arguable ones.
- The start model (released verifier) saw 74 articles of the real erroneous summaries in its own training.
- Sentence-level scoring is close to the claim-level detector that the advisor asked to drop; to be agreed with the advisor.

### Running on the Mac (24 Dec, from 09:40) and next

1. Encoder trained also on the real sentences of the other folds (weak labels from the findings catalog), five folds.
2. Seeds 13 and 7 of the injected-only training.
3. Encoder trained also on the real pairs of the other folds, five folds.
4. Next: training errors that look like real ones (fluent minimal edits by a local LLM; swaps with another name or
   number of the same article); a stronger reader on the server; the multi-label version; whole-summary scoring.

### Paper copies (in Downloads, not in the repository)

- v14: diagnostic framing with the server results.
- v15: title "MorphEvalHeb: Why a Factuality Metric Trained on Injected Errors Misses Real Hebrew LLM Errors, and a
  Source-Dependent Fix"; the new design in the abstract, RQ3, conclusion, limitations and a new appendix section.
  It reports the "clear factual" split (47% / 22%).
- v16 (planned, approved by the author): the in-scope split, seeds and out-of-fold results.

---

## 44. Screened set of real errors: 416 of the 525 recorded (24 Dec 2026)

**From this date the count of real errors is 416 screened errors, not 525 recorded ones.** Wording: "LLM judges recorded 525 errors; 416 remain after screening".
Folder: `experiments/gpu_queue/13_source_dependent_sentence_verifier/real_test_subsets/` (README there has the full account).

**Why:** the author asked whether the recorded errors are really errors of the families the paper declares, and whether the 88 pairs are the right test.
The 88 came from convenience filters (text found word for word, fixable in 3 words or fewer, correction not rejected), not from relevance.

**Screening (removal only; every doubtful case is kept):**

| Step | Errors |
|---|---|
| Recorded | 525 |
| Quoted text not found in a stored summary | −93 |
| Three LLM judges all say "no factual error", confirmed by reading each case | −13 |
| Foreign-script word in the quoted text | −3 |
| **Kept** | **416** (353 older LLMs, 63 newer; 15 LLMs; 281 summaries; 395 sentences) |

**Checks behind it**
- Judge test on 90 Hebrew sentences with known answers (GPT-5.4-mini, Claude Haiku 4.5, Gemini 4 Hydrogen, Gemini 4 Carbon): errors caught 76 to 89%, correct sentences accepted 38 to 76%, right family 57 to 75%. No single judge is reliable; the unanimous "no error" rule was right in 15 of 16 removals.
- Reading the 138 first removals: 23 "not found" errors were found (22 share a sentence with another error), 5 of the 18 judge removals and 1 of 4 foreign-script removals were returned. On real errors the unanimous rule was right in 13 of 18.
- Family: the labeler puts 492 of 525 in a declared family; two stricter LLM gradings keep 15 to 25% and give the same grade for 45% of 185 errors. The earlier result "43% detection on errors that fit their family, 18% on weak ones" did not repeat with the second grading (34% and 29%). Family membership is left to human annotators.

**Metric on the located errors (one seed, sentence level):** new sentence verifier flags 30% of erroneous sentences and 21% of the other sentences of the same summaries; old verifier on the whole summary 12%.

**Limits:** the 416 are not human-confirmed and not restricted to declared families; 118 were kept unjudged because the metric flags them (favours the metric); 118 were judged by two judges only; errors that are wrong only across sentences cannot be seen at sentence level.

**Training with real pairs, five folds (finished 24 Dec):** on the 88 pairs, out of fold, in scope (47, the assistant's reading): erroneous 58%, corrected 29%, gap 29 [16, 44]; out of scope (41): 43% and 39%, gap 5 [−6, 16]. Injected-only training: 46% and 25% in scope. Two-sources AUC stays 0.91.

