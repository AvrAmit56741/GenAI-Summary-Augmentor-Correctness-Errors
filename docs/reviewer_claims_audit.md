# Reviewer claims audit (2026-12-22)

Every claim in the two mock ACL 2027 reviews and the advisor's follow-up discussion, checked against the current
paper source (`paper/overleaf/latex/acl_latex.tex`, uncommitted working copy) and the repo's data and experiment
records. Three passes; **§7 is the current status of every claim** and overrides earlier rows where they differ.
The only paper change made during the audit is the real-error sentence in Limitations (now 7.7% of 323, 15 models).

**Sources of the claims**
- **R1**: review of an older draft (conclusion on page 12), plus the follow-up discussion with the advisor.
- **R2**: review of the v2 PDF.

**The consolidated list of everything still open is `docs/paper_gaps.md`.**

**How to read the verdicts**
- **Research gap**: the claim is correct and closing it needs a new experiment, new data, or retraining.
- **Missing result**: the claim is correct and the result exists in the repo but is not in the paper, or needs a
  file that is only on the GPU server.
- **Wording**: the claim is correct and a text edit fixes it.
- **Outdated**: correct for the draft the reviewer read, already fixed in the current source.
- **Not verified**: an external fact this audit did not check.

New evidence produced by this audit: `paper/results/eval/check_benchmark_split.py`, output in
`paper/results/eval/check_benchmark_split.txt`. All other evidence is cited by file and section.

---

## 1. The findings that matter most

1. **The verifier largely ignores the article on the Injected part.** With a *wrong* article it still reaches AUC
   0.960 and accepts 99% of faithful summaries; with no article, AUC 0.950 (`docs/experiments.md` §28). This is the
   "summary-only" ablation both reviewers ask for. It is already run, it confirms their suspicion, and it is **not in
   the paper**. On the Natural part the verifier does use the article (AUC falls 0.995 → 0.69).
2. **Real errors are missed.** 7.5% flagged on 333 real erroneous summaries from all 15 models (§6f, §7f; 9.1% of 265 for the five older models, 1.5% of 68 for the ten newer); 12–13% on one-wrong-word
   summaries (§21, §26); on 88 verified real errors the verifier gives the same score with and without the error
   (6.8% flagged in both versions, §6c). The paper states the first two in Limitations only; the abstract and
   conclusion do not.
3. **30% of the benchmark is not in the verifier's test split, and its origin cannot be checked locally.** 2,818 of
   the 4,024 pairs are in the 2,918-pair test split; 1,206 are not (new, §3 below). The headline does not depend on
   them: on the 2,818 known-held-out pairs MorphEvalHeb scores AUC 0.990 (0.995 Injected, 0.994 Natural).
4. **No human judgments on real LLM-generated summaries** (the 209 MAFAT references are human-written or
   human-reviewed, §6e), no training ablation (morphological vs. generic corruptions), mFACT-He and
   G-EVAL rows still empty. These need annotators or the GPU server.

---

## 2. Claim-by-claim table

### 2a. Evaluation validity

| # | Claim (source) | Verdict | Evidence | Action |
|---|---|---|---|---|
| 1 | Neither benchmark part has human faithfulness labels (R1 W1, R2) | **Research gap, but overstated** | True for the 430 rewrites, 1,250 negatives, 2,135 Natural pairs and all real LLM summaries. Not true for the 209 references: 77 written and 132 reviewed by a named MAFAT annotator (§6e). `docs/tasks.md` §5: human judgments unchecked. | Annotate 150–300 native LLM summaries, two annotators. Reword the Limitations sentence. |
| 2 | 132 of 209 references are LLM drafts, 43 unedited, treated as faithful (R2) | Numbers correct; "never edited by humans" is not "never seen by humans" | Paper §6.1 and Limitations; MAFAT metadata: all 132 silver records name an annotator, 89 edited and 43 accepted unchanged (§6e). | Decide: keep, or restrict to the 77 gold (open in `docs/tasks.md` §3). |
| 3 | Natural is 53% of the benchmark, machine-translated XSum, labels from four English metrics (R2) | Correct, disclosed | 2,135 / 4,024 = 53.1%. Paper §6.1, Limitations "Data and scope". | Wording only: state it next to the headline number. |
| 4 | MorphEvalHeb was never scored against the manually verified real errors of the current-model appendix (R1 W1) | **Missing result** | **Now scored (§6f, §7):** all 11 catalog findings of Qwen3.8 Flash and DeepSeek V4 Pro (10 summaries) score P(faithful) ≥ 0.993; 0 flagged. All 15 models: 25 / 323 = 7.7%. | Add one sentence to the current-model appendix. |
| 5 | Headline 0.992 overstates utility: 9.1% on real errors, 12% on single-word edits (R2 W1) | **Research gap** + wording | Paper Limitations (9.1%, 12% [8, 19], n=140). §27: 13.3% on all 203. §25: gap is uniform across families and tracks error count (5% → 12% → 19% for 1 / 2 / 3+ errors). | Abstract and conclusion must carry the limitation; fix needs retraining. Canonical number is now 7.7% of 323 summaries, 15 models (§6f). |
| 6 | The paper says "265 real errors" (R2 quotes it) | **Wording** (paper error) | §10 and §25: 265 real **summaries** containing 422 error rows. Line 382 is fixed (now 323 summaries, 15 models); line 648 still says "265 real errors". | Fix line 648: "265 real erroneous summaries from the five older models". |
| 7 | Median negative has seven error families; only 45 of 1,250 are single-family (R1 W2, R2) | Correct, disclosed | Recomputed from `scores.csv`: median 7.0, single-family 45. | None for the number. |
| 8 | The 93% on single-family negatives is not single-error sensitivity, and has no per-family breakdown (R1, R2) | Correct, disclosed; breakdown **missing** | Paper Limitations says the same. Per-kind breakdown exists: `morphbump_by_kind.csv` (§26), `sentence_level_by_kind.csv` (§27): highest on root-pattern, entity and letter-swap edits (22–25%); gender, tense, definiteness and prefix clitics 0–8% (recomputed from `morphbump_by_kind.csv`; an earlier version of this row said "only numbers and entities", which was wrong for MorphEvalHeb). | Add the per-kind table to the appendix. |
| 9 | ρ = 0.9 makes the verifier rely on accumulated multi-error signal (R2) | Correct | Paper §4 (ρ = 0.9). §26: recall 13% → 16% → 47% → 95% for 1 / 2 / 4 / all edits. §20–21: one shared direction. | Research gap: retrain with single-error or low-ρ negatives (`docs/experiments.md` "Proposed" items 4, 6). |
| 10 | K = 1…9 sensitivity analysis is needed (advisor, R1) | **Partly done** | §26 has K = 1, 2, 4, all on 64 documents (K = 2 and 4 on only 45 and 15). | Extend to more documents and K = 3, 5, 7, 9. No GPU training needed. |
| 11 | A summary-only (hypothesis-only) ablation is missing (R1 W2, R2) | **Missing result**, confirms the concern | §28, `summary_only.csv`: Injected AUC 0.960 with a wrong article, 0.950 with none; 94% of unrelated three-sentence "summaries" accepted. | Must go in the paper. Changes what the Injected AUC means. |
| 12 | Rules leave artifacts, e.g. 2010 → 4020 (R2) | Plausible, consistent with #11 | The string is in a figure, not in the source text. §16 label-fidelity audit: 84.8% of lexically checkable edits match their family. §17b covers the "impossible year" case. | Covered by #11. |
| 13 | Figure 8 localization could be a negation shortcut (R1 follow-up) | Correct | §12c: `sentence_negation` systematically masks co-injected families. Paper §7.4: top word is the family's own edit for 4 of 19 families, negation masks it for 7. | Already stated; keep. |
| 14 | Figure 8 uses gradient × input, not SHAP (R1 follow-up) | Correct | Paper appendix "Error Localization by Attribution": 73.1% top-1, 11.5% chance, AUC 0.724 — all three numbers match. | None. |
| 15 | Same summary, two different sources would rule out summary artifacts (R1 follow-up) | **Research gap**, outcome predictable | Not run in that form. §28 (wrong article accepted 99%) and §21 (patching: article tokens never carry the decision) predict failure on long sources. §29: on short sources the verifier rejects almost everything. | Run as the acceptance test after retraining (`docs/experiments.md` "Proposed" item 6). |
| 16 | Localization does not transfer to real errors | Correct, disclosed | Paper line 648: top-5 hit 12% on real errors vs. 73.1% injected. §12d, §12k. | None. |

### 2b. Data integrity and splits

| # | Claim (source) | Verdict | Evidence | Action |
|---|---|---|---|---|
| 17 | 2,918 test pairs vs. 4,024 benchmark pairs is unexplained (R1 W4, R2) | **Wording + missing check** | `check_benchmark_split.txt`: 2,818 benchmark pairs are in the test split; the test split has 100 further negatives not in the benchmark; 1,206 benchmark pairs are outside the test split. | State the mapping in §6.1. See §3 below. |
| 18 | Need a guarantee that no training or validation pair is in the benchmark (R2) | **Missing result** | `train.csv` and `validation.csv` are on the server only (`training_info.txt`). Open in `docs/tasks.md` §3. Paper has `% CHECK` comments at lines 270 and 344. | Copy both files and run an exact-match check. Until then report the 2,818-pair numbers as the safe ones. |
| 19 | The source comment says the benchmark and the test split "share only 8 pairs" | **Wrong** (our own comment) | Matching on the first 150 article characters plus the full summary gives 2,818. The released `predictions.csv` truncates the article to 200 characters, which breaks full-text matching. | Delete the comment at line 344. |
| 20 | 209 references but 430 rewrites, despite two rewrites each (R1 follow-up) | **Wording** (paper is inaccurate) | 430 rewrites come from 215 articles (2 each). 209 originals come from 192 articles. 111 rewrite articles have **no** original in the benchmark; their 221 rewrites are the Injected pairs outside the test split. | Rewrite "430 back-translations or paraphrases of them". |
| 21 | The current-model appendix calls a pool with Weizmann / Wikipedia / Knesset articles "mFACT-He" (R1 follow-up) | **Wording** (naming leftover) | Paper line 774: "the mFACT-He portion … (293 articles…)". The pool file `current_model_summaries_qwen_qwen3_8-flash_targeted_newpool.csv` has `source = Weizmann` etc. mFACT-He / Natural has no article ids. It is the MAFAT (Injected) article pool. | Fix the name. |
| 22 | Pooled AUC mixes two very different datasets; 51.1% of 3,960,528 comparisons are cross-dataset (R1 follow-up) | **Correct** | Recomputed: 3,960,528 comparisons, 51.1% across parts. Pooled AUC is unstable: FactCG is 0.562 pooled over 4,024 but 0.388 over the 2,818 in-test pairs, while its per-part AUCs barely move. §14 (Simpson's paradox for ROUGE-1). | Make per-part results primary, pooled secondary. |
| 23 | Split is by article before augmentation | Stated, not verifiable locally | Paper §6.1; `docs/augmentation_project_structure_docs.md` line 558. Needs `train.csv`. | Same check as #18, at article level. |
| 24 | 86% of the 525 catalog findings predate the strict protocol (R2) | Correct, disclosed | `all_models_all_findings_master.json`: 450 of 525 are `historical_pool`. Paper Limitations. | None. |
| 25 | Table of benchmark statistics has blank cells and "1.058" (R2) | Blank cells **correct**; "1.058" **outdated** | Current source: "1,058". Natural "Articles" and "Median article" are "--". | Fill the two Natural cells. |
| 26 | Naming switches between Injected and MAFAT-Aug (R2) | **Wording** | Still at lines 353 and 495, and inside figure images. | Replace. |

### 2c. Baselines and missing results

| # | Claim (source) | Verdict | Evidence | Action |
|---|---|---|---|---|
| 27 | mFACT-He row is empty; it is the key same-encoder comparison (R1 W3, R2) | **Research gap** | Paper table line 482: only τ = 0.529 from an earlier run. | Train or re-score on the server. |
| 28 | G-EVAL row is empty (R1, R2) | **Missing result** | Line 490: only τ = 0.242. QAFactEval also unscored (TODO at line 693). | Run (API cost only). |
| 29 | Zero-shot judge is pending (R1) | **Outdated** | Now 0.895 / 0.943 / 0.845 (§24, paper Table 1). | None. |
| 30 | Abstract omits the 0.895 zero-shot judge and FineSurE's 0.970 on Injected (R2) | **Wording** | Abstract line 122: "peer-reviewed baselines stay at or below 0.68". True for pooled AUC only; ENFS 0.677 is the top. | Report per-part numbers and the judge in the abstract. |
| 31 | FineSurE uses GPT-4o-mini, the judge GPT-5.4-mini with a prompt tuned on 66 pairs and a taxonomy checklist (R2) | Correct, disclosed | Paper appendix: tuned on 66 pairs (AUC 0.890 → 0.911), scored on the other 3,958; prompt lists names, numbers, negation, gender, number. | Optional: run FineSurE on GPT-5.4-mini. |
| 32 | Improvement over Jev is small on native Hebrew: 0.995 vs. 0.988 (R1) | Correct | Table 1; p = 0.017 on Injected. | None. |
| 33 | FineSurE is 2.5 points behind on Injected; FactCG 10.2 behind on Natural (R1 follow-up) | Correct | 0.970 vs. 0.995; 0.893 vs. 0.995. | Supports #22. |
| 34 | Summary-level error-type detector (Setup 2) has no results (R2) | **Missing result** | TODO at line 354. As served on Injected: AUC 0.844 for max family probability, family recall 0.850 recomputed (7,554 / 8,888; an older note says 0.860), but it predicts at least one family for 100% of the 639 faithful summaries (mean max probability 0.986) (`claims_audit.md` §F, §3). | Report it, including the false-alarm problem. |
| 35 | Claim-to-claim detector (F1 0.787) is not reference-free; figure shows retrieved evidence (R1 W5, R2) | First half correct and stated; figure mismatch **outdated** (current caption says "claim-to-claim error typing") | Paper §7.3: "measures error typing rather than reference-free detection". With evidence input the released model is at chance, AUC 0.517 (`claims_audit.md` §F). Per-family F1 still TODO (needs the server's `test.csv`; script `paper/results/setup3_per_family.py` is ready). | Confirm the figure image itself no longer shows retrieved evidence. |
| 36 | No training ablation: morphological vs. generic corruptions, equal budgets (R1 W2, advisor) | **Research gap** | Not run. | Server: about 3 h per run; priority pair is mFACT-He + generic vs. mFACT-He + all. |
| 37 | No leave-one-domain-out or leave-one-family-out (advisor) | **Research gap** | Not run. | Server. Lower priority. |

### 2d. Taxonomy, scope and presentation

| # | Claim (source) | Verdict | Evidence | Action |
|---|---|---|---|---|
| 38 | The 26 families are never all listed with definitions (R2) | **Wording / missing table** | Paper shows 8 in the taxonomy figure; no full table. | Add an appendix table. |
| 39 | The flagship binyan agency-reversal family is not among the 20 used for generation (R2) | Correct; also a **research gap** | Paper line 217. §25: it is the second-largest family among real errors (74 of 422 rows) and is never injected. | Say it in the text; add the family to the pipeline. |
| 40 | Appendices on representation geometry (n = 27), the post-training audit (Holm p = 0.13) and Jev are tangential (R2, advisor) | Judgment call; numbers correct | n = 27; p = 0.021, Holm 0.13. | Shorten or cut. |
| 41 | Main text exceeds 8 pages; conclusion on page 12 (R1) | **Outdated**, but currently over again | 20 Dec build: 8 pages. After adding the short example table to the intro, the main text ends about 17 lines into page 9. | Move two paragraphs to the appendix. |
| 42 | "293 summaries, 408 errors, 86%" gives 1.39 errors per summary (R1 follow-up) | **Outdated** | Not in the current source. Repo figure: 265 real erroneous summaries, 422 error rows, median 2 errors per summary, against 7 families in an injected negative (§25). | Use the §25 numbers. |
| 43 | A classifier alone is limited novelty; reframe around research questions (advisor, R1) | Judgment call | `reports/Novel research leads for MorphEvalHeb 3.md` reaches the same framing. | Authors' decision. |

### 2e. External facts

| # | Claim | Status |
|---|---|---|
| 44 | mFACT keeps only top- and bottom-ranked examples; XNLI 52.9% / mFACT 95.3% accuracy; 13 of 100 "faithful" Chinese examples contain hallucinations | **Verified in pass 2** against the locally parsed paper (`docs/parsed_papers/docling/Detecting and Mitigating Hallucinations… 2305.13632v2.md`): "k top-ranked and k bottom-ranked" pairs (line 64); Table 1 rows XNLI 52.9 / 15.0, mF-T 64.2 / 42.5, X.-mF 95.0 / 94.9, mF 95.3 / 95.2 (lines 115–118); 13 hallucinated of 100, 4 from translation and 9 from the English-metric ranking (line 428). |
| 45 | HeSum has 10,000 article–summary pairs | Consistent: the local `cache/hesum_test.csv` test split has 1,000 rows. The paper itself was not re-read. |
| 46 | ACL 2027 deadline is 4 January 2027; 8-page limit | Not verified. Check the call for papers. |
| 47 | The illustrative detection table, 1 − 0.5^K | Arithmetic is correct. |

---

## 3. New in this audit: how the 4,024 benchmark pairs relate to the 2,918 test pairs

Script: `paper/results/eval/check_benchmark_split.py`.

| Benchmark pairs | In the verifier's test split | Outside it |
|---|---|---|
| Injected negatives (1,250) | 1,250 | 0 |
| Injected original references (209) | 209 | 0 |
| Injected rewrites (430) | 209 | **221** (from 111 articles with no original in the benchmark) |
| Natural (2,135) | 1,150 | **985** (277 faithful, 708 unfaithful) |
| **Total (4,024)** | **2,818** | **1,206** |

The test split also holds 100 negatives that are not in the benchmark (2,818 + 100 = 2,918).

**What this means**
- The benchmark is not the test split, and not a subset of it. The paper should say so.
- Where the 1,206 outside pairs came from (training, validation, or unused data) cannot be determined without the
  server files. Validation was used for checkpoint selection, so either origin weakens those pairs.
- The headline does not rest on them:

| Metric | All 4,024 | 2,818 in-test | In-test Injected (1,668) | In-test Natural (1,150) | Outside-test Natural (985) |
|---|---|---|---|---|---|
| MorphEvalHeb | 0.992 | 0.990 | 0.995 | 0.994 | 0.996 |
| Jev | 0.963 | 0.978 | 0.988 | 0.941 | 0.948 |
| FineSurE | 0.614 | 0.556 | 0.973 | 0.536 | 0.536 |
| FactCG | 0.562 | 0.388 | 0.538 | 0.883 | 0.905 |
| ENFS | 0.677 | 0.648 | 0.660 | 0.754 | 0.730 |
| SummaC-ZS | 0.589 | 0.489 | 0.643 | 0.705 | 0.727 |

- MorphEvalHeb is not better on the outside pairs than every baseline is: its 0.996 vs. 0.994 is the same size of
  shift FactCG and SummaC-ZS show (they were never trained on this data). That is weak evidence against leakage,
  not proof.
- All 221 outside Injected pairs are faithful rewrites; the verifier accepts 100% of them, against 99.3% of the 418
  in-test faithful summaries.
- The pooled column moves a lot for baselines when the part mix changes (FactCG 0.562 → 0.388), which is the
  reviewer's point #22.

---

## 4. Summary by kind

**Real research gaps (new experiments, data, or training)**
1. Human faithfulness judgments on real LLM-generated summaries (#1). The MAFAT references already passed a human.
2. Source grounding and single-error sensitivity of the verifier (#5, #9, #11, #15) — needs retraining.
3. Training ablation and mFACT-He baseline (#27, #36); generalization protocols (#37).
4. Agency-reversal family not injected (#39).

**Results that exist but are not in the paper, or need a server file**
- Summary-only audit §28 (#11); real-error judge matrix §30 (#4); per-kind single-edit table (#8); Setup 2 numbers
  (#34); K-sensitivity so far (#10); split mapping (#17); leakage check (#18, #23); G-EVAL, QAFactEval (#28);
  per-family F1 (#35).

**Wording and presentation**
- "265 real errors" → summaries (#6); "430 … of them" (#20); "mFACT-He portion" (#21); "share only 8 pairs" comment
  (#19); abstract framing (#30); MAFAT-Aug leftovers (#26); empty table cells (#25); full 26-family table (#38);
  per-part results primary (#22); page limit (#41).

**Reviewer statements that no longer apply**
- Zero-shot judge pending (#29); "1.058" (#25); page 12 (#41); 293 / 408 / 86% (#42).

---

## 5. Second validation pass (2026-12-22)

Pass 1 took several numbers from the experiment notes. Pass 2 recomputed them from the raw files, checked the claims
pass 1 skipped, and verified the external facts that are available locally.

### 5a. Numbers recomputed from raw files (all match the paper or the notes)

| Number | Recomputed from | Result |
|---|---|---|
| 9.1% of real erroneous summaries flagged | `severity.csv` | 24 / 265 = 9.1%. 265 summaries from 198 articles, 422 errors. |
| Real errors per erroneous summary | `severity.csv` | Median 2, mean 1.59; 125 summaries have exactly one error. Flagged: 4.8% (1 error), 12.1% (2), 18.8% (3+). |
| Summary-only audit | `summary_only.csv` | Injected: true article 0.995, wrong article 0.960 [0.937, 0.979], no article 0.950. Faithful accepted with a wrong article: 99.0%. Natural: 0.995 / 0.688 / 0.653. |
| One-wrong-word recall at 5% false alarms | `morphbump_summary.csv` | 13.3% (203), 15.6% (K=2, n=45), 46.7% (K=4, n=15), 95.3% (all edits). Faithful rewrites flagged: 0.5%. |
| 12% [8, 19] on 140 | `docs/experiments.md` §21; cache has 140 units | 12.1%; FactCG 6.4%, SummaC-ZS 5.7%, Jev 15.0%. |
| Localization | `attribution.csv` | Top-1 73.1%, chance 11.5%, AUC 0.724, n = 171. Signed gradient × input: 55.0%, AUC 0.523. |
| AttCAT collapses | `attribution_attcat.csv` | AUC 0.500, top-1 0%. |
| Calibration | `scores.csv` | Brier 0.028, ECE 0.026, 10 pairs (0.25%) within ±0.1 of the threshold. |
| Reference provenance | MAFAT `summarization-7-heb.jsonl` joined to the benchmark | 209 references: 77 gold, 89 edited LLM drafts, 43 unedited LLM drafts. |
| Catalog | `all_models_all_findings_master.json` | 525 findings, 15 models, 450 from the historical pool (86%). |
| Injected families | `scores.csv` | 20 distinct families. |
| Real errors in never-injected families | `family_gap.json` | 131 / 422 = 31%; agency reversal 74, second after root-pattern confusion (77). |
| Multi-label detectors as served | `scores.csv` setup columns | Setup 2 AUC 0.844; Setup 3 with evidence input 0.517. |
| Year doubling 2010 → 4020 | `paper/figures_src/fig6_attribution_more_families.tex` lines 35–44 | Present in the per-family examples figure, with 13.7 → 27.4 and 46.5 → 93.0. |
| Current-model check | paper line 778 | 6 / 149 and 4 / 248 = 397 summaries, as R1 says. |
| Multi-source claims | paper line 371 | 56% of sentences multi-source; false alarms 4% (full article) → 42% (top three sentences). |
| Training time | paper line 284 | "about three hours" on one RTX 6000 Ada, as the advisor's GPU-budget estimate assumes. |

### 5b. New points found in pass 2

| # | Finding | Kind | Evidence |
|---|---|---|---|
| 48 | A negative summary has a median of **16 edited words** (mean 19.3) out of about 150, not just "seven families". The reviewer's request to count K as edits is well founded, and the contrast with real errors (median 2 per summary) is larger than the paper states. | Wording + supports the research gap | `attribution.csv`, `n_edited`, n = 171. |
| 49 | Only **11 of the 17** Hebrew-specific families are injected; the other 9 injected families are generic (6 entity swaps, negation, number, unit). "Most of our operators act on Hebrew morphology" (paper §4) holds by a narrow margin, 11 of 20. | Wording | Family list from `scores.csv`; paper line 221. |
| 50 | Paper Limitations says the one-wrong-word test covers "(140 articles)". The experiment note says 140 single-error summaries from 56 articles. | Wording, to confirm | `docs/experiments.md` §21 ("Same 140 single-error summaries (56 articles)"). The cache has 140 units but no article ids. |
| 51 | No grammar check is applied to generated summaries: `verify_transformed_summary_grammar` is defined and imported, never called. R2's "neither rewrites nor corruptions are verified for grammaticality" is correct. | Correct, disclosed | `summary_augmentation/correctness_errors_llm_helper_functions.py` line 689; imports only in two pipeline files; `docs/tasks.md` §4. |
| 52 | The catalog holds 7 Qwen3.8 Flash findings; the appendix reports 6 of 149. | To reconcile | `all_models_all_findings_master.json` (`openrouter_current_run`). Probably one finding from a later wave. |
| 53 | Advisor: "all other methods are training-free". Partly wrong: FactCG and mFACT-He are trained, and BARTScore and the NLI models are fine-tuned. None is trained on this benchmark's data, which is the point that matters. | Reviewer imprecision | Paper baseline appendix. |
| 54 | R2's summary: 17 Hebrew-specific + 3 logical + 6 entity families; 15 LLMs; 4,024 = 1,889 + 2,135; Natural 49.6% unfaithful. | All correct | Paper line 221; catalog; 1,058 / 2,135 = 49.6%. |

### 5c. Corrections to pass 1

- **#35**: the setups figure caption in the current source already says "claim-to-claim error typing". The mismatch R1
  saw is from the older draft. Only the figure image still needs a look.
- **#34**: Setup 2 family recall recomputes to 0.850, not 0.860.
- **#44, #45**: now verified (see §2e).

### 5d. Still not verifiable locally

- Whether the 1,206 benchmark pairs outside the test split were in training or validation (#18, #23): needs
  `train.csv` and `validation.csv` from the server.
- Per-family F1 of the claim-to-claim detector: needs the server's `test.csv`.
- ACL 2027 deadline and page limit (#46): check the call for papers.
- Which article count is right for the one-wrong-word test (#50).

---

## 6. Third pass: fresh model inference and label provenance (2026-12-22)

Script `paper/results/eval/exp_reviewer_recheck.py`; raw scores `reviewer_recheck.jsonl`; summary `reviewer_recheck.txt`.
Model in every test below: the released **binary NLI verifier** (`NLI-hebrew-binary-correctness-metric`), which is the
MorphEvalHeb score. The per-error-type detectors are not involved.

### 6a. Stored scores reproduce exactly

| Check | Result |
|---|---|
| 30 random benchmark pairs re-scored | Maximum difference from `scores.csv`: 0.0000 |
| 30 random real-error summaries re-scored | Maximum difference from `severity.csv`: 0.0000 |

### 6b. Wrong-article test on a new sample (seed 1; the original run used seed 0)

100 faithful + 100 unfaithful Injected summaries.

| Article given to the verifier | AUC | Faithful accepted | Unfaithful rejected |
|---|---|---|---|
| Its own article | 0.993 | 100% | 94% |
| Another document's article | 0.971 | 98% | 86% |
| None | 0.953 | 48% | 98% |

Replicates §28 (0.960 and 0.950 on the larger sample). 98% of faithful summaries are accepted against an article that
does not support them.

### 6c. Verified real errors in the verifier's native input format

The 88 audit items with verdict OK or FIX (`posttrain_audit/items.json`), each scored as article + **whole real
summary**, once with the erroneous sentence and once with the corrected sentence in its place.

| Measure | Result |
|---|---|
| Summary with the verified error flagged as unfaithful | 6 / 88 = 6.8% |
| Same summary with the error corrected, flagged | 6 / 88 = 6.8% |
| Erroneous version scored below the corrected one | 61.4% |
| Pairs whose two scores differ by less than 0.01 | 94% |
| Median P(faithful): erroneous / corrected | 0.998 / 0.998 |
| By generator | DictaLM 2.0 0/28, Gemma-3-12B 0/13, gpt-oss-20B 0/14, GPT-3.5 1/7, Qwen3-14B 5/26 |

The six flagged summaries are the same six with and without the correction, so the verifier is
reacting to something else in those summaries, not to the verified error. This test does not depend on the noisy
labels of the 265-summary set: both versions of each summary are scored, and the verifier does not separate them.

### 6d. Label provenance of each test set

| Set | What it is | Who labelled the errors | Reliability |
|---|---|---|---|
| 265 real summaries (9.1%) | `thesisdatasets/error_finder/*.csv`, 450 error rows, 5 generators (GPT-3.5, DictaLM 2.0, Gemma-3-12B, gpt-oss-20B, Qwen3-14B), Israel Hayom articles | An LLM: Gemini in 13 files, Claude in 2 | Not human-verified. This is the catalog's "historical pool". In a later re-verification of similar findings only 16 of 55 reproduced (§19). The 9.1% is therefore an upper bound on the miss-rate claim's precision, not a clean number. |
| 88 verified errors (6.8%) | Subset of the catalog with a minimal correction | LLM-written correction, independent LLM review (81 OK, 7 fixed, 6 rejected and dropped) | Better, still no native speaker. |
| 203 one-wrong-word summaries (13.3%) | Rule-based single edits on MAFAT gold references | By construction | Edits not checked by a person. |
| Injected benchmark | 209 MAFAT references, 430 LLM rewrites, 1,250 injected negatives | References: human (below). Rewrites and negatives: by construction | No grammar or faithfulness check on rewrites or negatives (#51). |

The paper says the 265 errors were "identified by Gemini"; 42 of the 450 rows come from the two Claude-finder files.

### 6e. Correction: the MAFAT references are human-written or human-reviewed

Pass 1 repeated the paper's sentence "Neither part of the benchmark is labeled by human annotators". For the
references this is too strong. From `summarization-7-heb.jsonl` metadata:

| MAFAT type | All 5,368 | The benchmark's 209 references |
|---|---|---|
| Gold: written by an annotator | 2,373 | 77 |
| Silver: LLM draft edited by a named annotator | 1,977 | 89 |
| Silver: LLM draft accepted unchanged by a named annotator | 1,018 | 43 |

Every silver record names an annotator. So all 209 references passed a human. What has no human label: the 430 LLM
rewrites, the 1,250 negatives, the 2,135 Natural pairs, and every real LLM-generated summary.

**Revised statement of gap #1:** no human has judged real LLM-generated Hebrew summaries, which is where the verifier
fails (6c). The Limitations sentence should say that references are human-written or human-reviewed and that the
unfaithful side and the rewrites are unlabelled.

### 6f. Real errors from all 15 models (2026-12-22)

The 9.1% covers the five older models only (the catalog's `historical_pool`: 450 findings in 265 summaries). The
catalog's other 75 findings come from ten newer models and were judged under the strict protocol. Script
`paper/results/eval/exp_real_errors_all_models.py`; output `real_errors_all_models.csv` / `.txt`. Binary verifier,
article + whole summary.

| Set | Models | Findings | Summaries scored | Flagged as unfaithful |
|---|---|---|---|---|
| Historical pool | GPT-3.5, DictaLM 2.0, Gemma-3-12B, gpt-oss-20B, Qwen3-14B | 450 | 265 | 24 = 9.1% |
| Newer models, strict protocol | GLM-4.7-Flash, Ministral-3-14B, Qwen3-32B, GPT-5.6-Luna, Claude Haiku 4.5, Qwen3.8-Flash, DeepSeek V4 Pro, Kimi K2.6, Kimi K3, DictaLM 3.0 | 75 | 58 (63 findings located) | 1 = 1.7% |
| **All 15 models** | | **525** | **323** | **25 = 7.7%** |

Per newer model: Qwen3-32B 1/7; every other model 0 (GLM 0/12, Ministral 0/13, Qwen3.8 0/7, GPT-5.6-Luna 0/6,
Haiku 0/4, Kimi K2.6 0/4, DeepSeek 0/3, Kimi K3 0/1, DictaLM 3.0 0/1). Median P(faithful) 0.999.

Limits: 12 of the 75 findings (ids 476–487) could not be matched to a stored summary. The newer summaries are long
(median 420–1,060 words per model, against 142 for MAFAT references), so they are further from the training
distribution than the historical ones. No clean version of each summary exists, so this measures the flag rate only;
the paired test in 6c is the one that shows the verifier does not react to the error itself.

---

## 7. Third pass: current status of every claim (2026-12-22)

Every claim was checked again against the paper source as it stands now and against the new results of §6.
Baseline numbers were recomputed from `paper/results/eval/scores.csv`.

### 7a. What changed since passes 1 and 2

| # | Earlier verdict | Verdict now | Evidence |
|---|---|---|---|
| 1 | Research gap | **Research gap, restated**: no human judgments on real LLM summaries. References are human-written or human-reviewed. | §6e |
| 2 | Correct, disclosed | Numbers correct; R2's "43 never edited by humans" hides that an annotator reviewed and accepted them. | §6e |
| 4 | Missing result | **Closed.** Verifier scored on the current-model findings: 0 of 10 summaries flagged (11 findings, all P(faithful) ≥ 0.993). | `real_errors_all_models.csv`, ids 488–497, 509 |
| 5 | 9.1% of 265 | **7.7% of 323 summaries, 15 models** (older five 24/265; newer ten 1/58). Paired test: same score with and without a verified error. | §6c, §6f |
| 6 | Two lines wrong | One line left (648). | Paper source |
| 11 | From stored file | **Replicated on a new sample**: wrong article 0.971, no article 0.953. | §6b |
| 52 | To reconcile | **Explained.** The catalog has 7 Qwen3.8 Flash findings because id 509 was added on 2026-12-17, after the appendix's 6 of 149 was written. | Catalog; `posttrain_audit/README.md` |
| — | "identified by Gemini" in Limitations | **Fixed** in the new sentence ("found by LLM judges"). | Paper line 382 |
| — | "97% of 88 missed" | **Replaced** by the whole-summary paired test (6.8% flagged in both versions); the 97% used a one-sentence input the verifier was not trained on. | §6c |

### 7b. Reviewers' numbers recomputed in this pass (all correct)

| Claim | Recomputed |
|---|---|
| R1 table: MorphEvalHeb 0.995 / 0.995 / 0.992 | 0.995 / 0.995 / 0.992 |
| Jev 0.988 / 0.942 / 0.963 | 0.988 / 0.942 / 0.963 |
| SummaC 0.645 / 0.710 / 0.589 | 0.645 / 0.710 / 0.589 |
| ENFS 0.652 / 0.739 / 0.677 | 0.652 / 0.739 / 0.677 |
| FactCG 0.534 / 0.893 / 0.562 | 0.534 / 0.893 / 0.562 |
| FineSurE 0.970 / 0.536 / 0.614 | 0.970 / 0.536 / 0.614 |
| "FineSurE only 2.5 points behind on native Hebrew" | 0.995 − 0.970 = 2.5 points, on Injected. |
| "Five document domains" (advisor) | Injected sources: Israel Hayom 864, Wikipedia 655, Weizmann 199, Knesset 141, Bagatz 30. Bagatz is too small for leave-one-domain-out. |
| Negation erasure 19–27% (R2) | Paper lines 373, 508. |
| Micro-F1 0.787 on the claim-to-claim detector (R1, R2) | Paper line 353: F1 0.787, precision 0.674, recall 0.945, 41,650 pairs. |
| Post-training audit: Holm p = 0.13 (R2) | Paper line 805: p = 0.021, Holm 0.13. |
| 26 families = 17 + 3 + 6; six not operationalized, agency reversal among them | Paper lines 217, 221. |

### 7c. Status of all claims

**Real research gaps: need annotators, new data or training (9)**

| # | Gap | What closes it |
|---|---|---|
| 1 | No human judgments on real LLM-generated Hebrew summaries | 150–300 summaries, two native annotators |
| 5, 9 | Real and single errors are missed: 7.7% of 323 real summaries; 13% of one-wrong-word summaries; no reaction to a verified error | Retrain with single-error / low-ρ negatives |
| 11, 15 | The verifier barely reads the article on Injected (wrong article: AUC 0.96–0.97) | Same retraining, plus same-summary / two-source pairs as the acceptance test |
| 27 | mFACT-He baseline row empty | Server run |
| 36 | No ablation of morphological vs. generic corruptions | Server, about 3 h per run |
| 37 | No leave-one-domain / leave-one-family tests | Server |
| 39 | Agency reversal, the abstract's example, is never injected, and is the second-largest real family | Add the family |
| 10 | K-sensitivity only partly run (K = 1, 2, 4, all) | Local, no training |
| 18, 23 | Leakage check on the 1,206 benchmark pairs outside the test split | Server files `train.csv`, `validation.csv` |

**Results that exist but are missing from the paper (7)**: summary-only audit (#11); split mapping 2,818 / 1,206
(#17); per-kind single-edit table (#8); Setup 2 numbers with its 100% false-alarm rate (#34); per-family F1 (#35,
needs server `test.csv`); G-EVAL and QAFactEval (#28); verifier on the current-model findings (#4).

**Wording only, still open in the paper source (12)**

| # | Line | Fix |
|---|---|---|
| 1 | 382 | "Neither part of the benchmark is labeled by human annotators" → references are human-written or human-reviewed; rewrites, negatives, Natural are not |
| 6 | 648 | "265 real errors" → "265 real erroneous summaries from the five older models" |
| 20 | 268, 438 | "430 back-translations or paraphrases of them": 221 of the 430 come from 111 articles with no original in the benchmark |
| 21 | 774 | "the mFACT-He portion" → the MAFAT article pool |
| 19 | 343 | Delete the comment "share only 8 pairs" (the real overlap is 2,818) |
| 26 | 353, 495 | "MAFAT-Aug" → "Injected" |
| 50 | 384 | "(140 articles)" → 140 summaries (56 articles per the experiment note) |
| 30 | 122 | Abstract: "peer-reviewed baselines stay at or below 0.68" holds for pooled AUC only; add the per-part numbers and the 0.895 judge |
| 22 | Table 1, abstract | Per-part results first, pooled second |
| 25 | Table 2 | Two empty Natural cells |
| 38 | Appendix | Full table of the 26 families |
| 41 | Main text | About 17 lines over 8 pages |

**Correct and already disclosed in the paper (no action)**: #3, #7, #8 (first half), #13, #14, #16, #24, #31, #32,
#33, #51, #54.

**Outdated (true for the draft the reviewer read, fixed since)**: #29 zero-shot judge pending; #25 "1.058";
#41 conclusion on page 12; #42 "293 / 408 / 86%"; #35 figure caption mismatch.

**Reviewer imprecision**: #14 "SHAP" (it is gradient × input); #53 "all other methods are training-free";
R2's "265 real errors" (summaries, and now 323); R2's "43 never edited by humans" (reviewed by an annotator).

**Judgment calls for the authors**: #40 cut the tangential appendices; #43 reframe around research questions.

**Not verifiable from this machine**: #18 / #23 leakage; per-family F1; #46 the ACL deadline and page limit.

### 7d. How reliable is each piece of evidence

| Evidence | Reliability |
|---|---|
| Benchmark AUCs, split mapping, summary-only test | High: recomputed from raw scores; fresh inference reproduces stored scores exactly (§6a) |
| 88-error paired test | Medium-high: paired design; corrections LLM-written and LLM-reviewed |
| 1.7% of 58 (newer models) | Medium: errors judged manually under the strict protocol by an LLM judge; long summaries; 12 of 75 findings not matched |
| 9.1% of 265 (older models) | Low-medium: LLM-found, never re-verified |
| One-wrong-word 13.3% | Medium: rule-made edits, not human-checked |
| Leakage | Unknown until the server files are checked |

### 7e. Who verified the real errors (author's statement, 2026-12-22)

Real errors in the catalog were flagged by frontier LLM judges (Gemini, Claude) and also reviewed manually by the author. This corrects "Not human-verified" in §6d and the "Low-medium" rating in §7d for the older pool: the open limits are that the older 450 findings predate the strict protocol and were not re-checked against it, and that the share covered by manual review is not recorded. The paper wording was updated accordingly.

### 7f. Totals after scoring the last 12 findings (2026-12-22)

**Updated 2026-12-22 (later the same day):** the 12 newer-model findings that were first left out (ids 476–487) are now scored from their targeted-pool summaries (`exp_real_errors_unmatched12.py`, `real_errors_all_models_complete.csv`). Canonical numbers: **25 of 333 summaries = 7.5%, all 15 models**; older five 24/265 = 9.1%; newer ten 1/68 = 1.5% (all 75 newer findings covered). 497 of the 525 catalog findings are covered; the other 28 are older findings with no stored summary text. Wherever earlier sections of this document say "7.7% of 323" or "1.7% of 58", read these numbers. How the 12 were matched: their quoted evidence is not stored in the catalog, so each was matched to the targeted-pool summary of the same model and article (the pool the finder ran on); the recorded erroneous word form is present in 11 of the 12. None is flagged (P(faithful) 0.90–0.999).


---

## 8. Fourth pass: status of every claim after the gap-closing work (2026-12-22, evening)

Every claim of both reviews and the advisor discussion was checked again against the paper source as pushed in
commit `7c02fb8` plus one wording fix made in this pass (#28b). Benchmark numbers were recomputed from
`paper/results/eval/scores.csv`; test results were re-read from their output files. **This section overrides §7.**

Kinds: **R** = real research gap (needs annotators, data or training); **M** = a result was missing from the paper;
**W** = wording or presentation only; **O** = outdated (true for the draft the reviewer read); **I** = reviewer
imprecision; **J** = the authors' judgment call; **X** = external fact, not checked.

### 8a. Recomputed in this pass (all match)

| Quantity | Recomputed | Source |
|---|---|---|
| MorphEvalHeb Injected / Natural / pooled | 0.995 / 0.995 / 0.992 | `scores.csv` |
| Jev | 0.988 / 0.942 / 0.963 | `scores.csv` |
| FineSurE | 0.970 / 0.536 / 0.614 | `scores.csv` |
| FactCG | 0.534 / 0.893 / 0.562 | `scores.csv` |
| SummaC-ZS | 0.645 / 0.710 / 0.589 | `scores.csv` |
| ENFS | 0.652 / 0.739 / 0.677 | `scores.csv` |
| Benchmark size | 1,889 Injected (33.8% faithful) + 2,135 Natural (50.4% faithful) = 4,024 | `scores.csv` |
| Positive-negative comparisons; share across parts | 3,960,528; 51.1% | `scores.csv` |
| Injected negatives: median families; single-family | 7; 45 of 1,250 | `scores.csv` |
| K-edit curve | 18 / 33 / 49 / 65 / 72 / 83% at K = 1 / 2 / 3 / 5 / 7 / 9; 98% full negatives | `k_sensitivity.txt` |
| Two sources | AUC 0.556; right source higher 70%; score moves > 0.01 in 12% | `two_sources.txt` |
| Leakage | 0 benchmark pairs in train or validation; 2,818 in test; 1,206 in none | `check_leakage_released_runs.txt` |

### 8b. Every claim

| # | Claim | Kind | Status now | Evidence |
|---|---|---|---|---|
| 1 | No human faithfulness labels on either benchmark part | R | **Open.** Stated exactly in Limitations (references human-written or human-reviewed; rewrites, negatives, Natural not; no independent annotation of real LLM summaries). Annotation package ready, annotators needed. | Paper L366; `docs/research_leads/human_annotation_package/` |
| 2 | 132 of 209 references are LLM drafts, 43 unedited | W | **Closed.** Paper: "132 LLM drafts reviewed by one [annotator], of which 43 were accepted unchanged and may still contain errors". | L263, L366 |
| 3 | Natural is 53% of the benchmark, translated XSum, labels from English metrics | W (disclosed) | **Closed as disclosure**; the data itself is unchanged. Per-part results are now primary. | L374; Table 1 |
| 4 | Verifier never scored on the manually found real errors | M | **Closed.** All 15 models scored: 25 of 333 = 7.5%. | L360, appendix "Real errors from all 15 models"; `real_errors_all_models_complete.csv` |
| 5 | Headline 0.992 overstates utility (real errors, single-word edits) | R + W | **Wording closed** (abstract, RQ3 section and conclusion now say "not yet", 7.5%). **Research gap open**: needs retraining. | L122, L360 |
| 6 | "265 real errors" | W | **Closed.** String no longer in the source. | grep |
| 7 | Median seven families; 45 single-family negatives | W (disclosed) | **Closed as disclosure.** | L360, L370 |
| 8 | 93% on single-family negatives is not single-error sensitivity; no per-kind breakdown | M | **Closed.** Limitations says so; per-kind table added. | L370; `tab:single_edit_kinds` L779-807 |
| 9 | rho = 0.9 makes the verifier rely on accumulated errors | R | **Open** (confirmed by the K curve; fix is retraining). | L234; `k_sensitivity.txt` |
| 10 | K = 1...9 sensitivity analysis | M | **Closed.** 151 articles, K = 1, 2, 3, 5, 7, 9. Limit: 29 and 12 articles at K = 7 and 9. | L807; `exp_k_sensitivity.py` |
| 11 | Summary-only ablation missing | M | **Closed, and it confirms the suspicion**: wrong article AUC 0.96, no article 0.95 on Injected. | L360, L368; `summary_only.csv` |
| 12 | Rule artifacts, e.g. 2010 -> 4020 | W | **Closed**: string not in the source. Grammaticality of injected text is still unverified (stated in Limitations). | grep; L372 |
| 13 | Localization could be a negation shortcut | W (disclosed) | **Closed as disclosure**: negation masks the own edit in 7 of 10 failed families. | L664 |
| 14 | Figure uses gradient x input, not SHAP | I | Reviewer imprecision; the paper says gradient-times-input. | L356, L618 |
| 15 | Same summary, two different sources | M | **Closed, negative result**: AUC 0.556 (0.60 on digits and entity names, where grammar cannot give the edit away). | L809; `two_sources.txt`, `two_sources_grammar_safe.txt` |
| 16 | Localization does not transfer to real errors | W (disclosed) | **Closed as disclosure**: 12% top-5 on real errors against 73.1%. | L679 |
| 17 | 2,918 test pairs vs. 4,024 benchmark pairs | M | **Closed.** 2,818 benchmark pairs are in the test split, 1,206 are unsampled rows of the same source files; results reported on each. | L714-715; `check_benchmark_split.txt` |
| 18 | Guarantee that no train/validation pair is in the benchmark | M | **Closed** with the server files (MD5-verified): 0 of 4,024 pairs in train (18,238) or validation (2,239). 6 of 303 Injected articles occur in train with other summaries (34 rows; AUC 0.995 without them). | L715; `check_leakage_released_runs.txt` |
| 19 | Source comment "share only 8 pairs" | W | **Closed**: removed. | grep |
| 20 | 209 references but 430 rewrites | W | **Closed**: "two for each of 215 articles"; 221 rewrites come from 111 articles with no original in the benchmark. | L263, L714 |
| 21 | Appendix calls a MAFAT pool "mFACT-He" | W | **Closed**: string removed. | grep |
| 22 | Pooled AUC mixes two datasets | W | **Closed**: per-part AUC first, pooled second; the 51% cross-part share is stated. | L321, L331 |
| 23 | Split is by article before augmentation | W | **Closed with a caveat now stated**: 3 of 1,352 test articles also occur in training (28 pairs). | L264; `check_leakage_released_runs.txt` |
| 24 | 86% of the 525 findings predate the strict protocol | R (new evidence) | **Open, and worse than stated.** Disclosed in Limitations, but the re-check of this pass finds 42% of a sample of 50 older findings are real errors and 8% Hebrew-specific, against 81% and 68% for all 75 newer ones. One reader, quotes only. Gap N8. | L374; `f1_recheck.txt` |
| 25 | Benchmark table: blank cells, "1.058" | O | **Closed**: cells filled (2,135 articles, 231 words), "1,058". | L462 |
| 26 | Naming Injected vs. MAFAT-Aug | W | **Closed in the text** (no "MAFAT-Aug" in the source). The names remain as internal column values in `scores.csv`. | grep |
| 27 | mFACT-He row empty | R | **Open.** Row still shows only tau = 0.529; the text now says "not yet rescored". Needs a server run. | L512, L267 |
| 28 | G-Eval row empty | M | **Closed.** Injected 0.987, Natural 0.720, pooled 0.763; same picture on GPT-5.4-mini (0.989 / 0.705, 3,905 pairs). | L300, L520, L884; `geval.txt`, `geval_strong.txt` |
| 28b | QAFactEval unscored, yet the intro said QA pipelines "degrade under Hebrew morphology" | M + W | **Wording closed in this pass** (clause removed). **Baseline open**: needs an OpenAI key or a run through OpenRouter. | L120; TODO comment in the source |
| 29 | Zero-shot judge pending | O | **Closed**: 0.943 / 0.845 / 0.895. | L297 |
| 30 | Abstract omits the 0.895 judge and FineSurE's 0.970 | W | **Closed**: abstract gives per-part numbers for the best published baselines, the zero-shot judge (0.943, 0.845) and Jev. | L122 |
| 31 | FineSurE on GPT-4o-mini, judge on GPT-5.4-mini with a tuned prompt | W (disclosed) | **Mostly closed**: disclosed, the 66 tuning pairs are excluded, and G-Eval is now reported on both models. FineSurE on GPT-5.4-mini is not run. | L525, L884 |
| 32 | Gain over Jev is small on Injected (0.995 vs. 0.988) | W (disclosed) | **Closed as disclosure**: p = 0.017. | L321, L525 |
| 33 | FineSurE 2.5 points behind on Injected; FactCG 10.2 on Natural | I / W | Numbers correct; the reviewer's "native Hebrew" is the Injected part. Paper now says no published baseline is strong on both parts. | 8a |
| 34 | Article-level error-type detector has no results | M | **Closed**: recovers 85% of family labels (precision 0.82) on unfaithful summaries, and predicts a family for every faithful summary; stated as a typing tool, not a detector. | L343 |
| 35 | Claim-to-claim detector is not reference-free; no per-family numbers | M + W | **Closed**: described as given the faithful claim; per-family F1 table added (0.99 negation to 0.40 idioms, 0 for homographic gender, n = 42). | L256, L342, `tab:setup3_family` L811 |
| 36 | No ablation: morphological vs. generic corruptions at equal budget | R | **Open.** Not run. | - |
| 37 | No leave-one-domain / leave-one-family / other-generator tests | R | **Open.** Not run. | - |
| 38 | The 26 families are never all listed | W | **Closed**: `tab:taxonomy_full`. | L217, L281 |
| 39 | Agency reversal (the abstract's example) is not injected | R | **Open**, disclosed: second most frequent real family (74 of 422); the 20 injected families cover 69% of real errors. | L213, L281, L370 |
| 40 | Tangential appendices (representation geometry, post-training audit, Jev) | J | **Decided by the author: keep.** | Decision of 22 Dec (E3) |
| 41 | Main text over 8 pages | O | **Closed**: Conclusion ends on page 8 in the current build. | build log |
| 42 | "293 summaries, 408 errors, 86%" | O | **Closed**: not in the source. Paper gives a median of two errors per real erroneous summary. | grep; L370 |
| 43 | A classifier alone is limited novelty; reframe around research questions | J | **Done**: abstract, intro, results and conclusion follow RQ1-RQ3. | L178-180, L360 |
| 44 | mFACT construction and its reported accuracies | X | Not checked against the mFACT paper in this audit. | - |
| 45 | HeSum has 10,000 pairs | X | Not checked. | - |
| 46 | ACL 2027 deadline 4 January 2027; 8-page limit | X | Not checked against the call for papers. | - |
| 47 | Illustrative table 1 - 0.5^K | I | Arithmetic is right; it is an illustration. The measured curve is #10. | - |
| 50 | "(140 articles)" | W | **Closed**: "140 summaries of 56 articles". | L370 |
| 52 | Qwen3.8 Flash: 6 of 149 in the appendix vs. 7 in the catalog | W | **Closed**: appendix says one finding was confirmed after the check. | L962-964 |
| 53 | "All other methods are training-free" (advisor) | I | Not exact: mFACT-He, FactCG, the Hebrew NLI models and Jev are trained; none is trained on this benchmark's training data. | Table 1 |
| - | R2: "9.1% of 265" as the real-error number | W | **Closed**: every mention gives 7.5% of 333 for all 15 models first. | L122, L360 |
| - | R2: FineSurE vs. judge unevenness, abstract framing | W | See #30, #31. | - |
| - | Advisor: title change to a question | J | Not done; no decision recorded. | - |

Claims #48, #49, #51 and #54 in §2 are restatements of #5, #10, #24 and #16 and carry the same status.

### 8c. What is still a real gap

| Gap | Claims | Needs |
|---|---|---|
| No independent human annotation of real LLM summaries | 1 | Two annotators, about 50 hours each |
| Real and single errors are missed; the verifier leans on accumulated errors and little on the article | 5, 9, 11, 15 | Retraining with sparse, single-error, source-dependent negatives |
| Older catalog findings may be weaker than claimed (affects RQ1's 525 and 86%) | 24 | Author's review of the two re-check sheets, then a re-count or weaker wording |
| mFACT-He baseline | 27 | Server run |
| Morphological vs. generic ablation | 36 | Server, about 3 h per run |
| Generalization tests | 37 | Server, 4-5 runs |
| Agency reversal and five other families not injected | 39 | New injection prompts, generation, retraining |
| QAFactEval baseline | 28b | API key decision, about $3-5 |

### 8d. Count

Of the 54 rows in 8b: **9 carry an open research gap** (#1, 5, 9, 24, 27, 28b, 36, 37, 39; 8 distinct gaps in 8c);
**10 are results that were missing and are now in the paper** (#4, 8, 10, 11, 15, 17, 18, 28, 34, 35);
**20 are wording or disclosure items, closed**; **4 are outdated**; **4 are reviewer imprecisions**;
**3 are judgment calls** (two decided); **3 are external facts not checked**; 1 row points to #30 and #31.

### 8e. Limits of this pass

- The paper line numbers refer to the working copy after commit `7c02fb8` and will drift.
- "Closed" for a wording item means the sentence is in the source; it was not re-read by a second person.
- The negative results (#11, #15) close the reviewers' request for the test, not the weakness the test shows.
- The re-check behind #24 has one reader and used stored quotes, not full articles.

## 9. Fifth pass: the compiled PDF, the reviewers' own numbers, and the external facts (2026-12-22, night)

Passes 1–4 checked the LaTeX source. This pass checks what a reviewer reads: the text of the compiled PDF
(37 pages, extracted with `pypdf`). It also checks every number the reviewers quote against the paper, and the
three external facts that §8 left unchecked. **§8b stays the status table; this section corrects two of its rows
and closes three.**

### 9a. Corrections to §8

| Row | §8 said | What the PDF shows | Action |
|---|---|---|---|
| #12 (2010 → 4020) | "Closed: string not in the source" | **Wrong.** The example is inside the figure `fig6_attribution_more_families.pdf` (PDF page 23), which a source search does not see. The number operator does double every value (`summary_augmentation/correctness_errors_augmentation_v2.py` lines 367–371). | Now disclosed in Limitations, with a new measurement: 683 of the 1,250 Injected negatives (54.6%) carry a number edit; Injected AUC is 0.9966 on the negatives with one and 0.9934 on the 567 without. The benchmark score does not depend on the number edits. The reviewer's wider point (shortcuts) is confirmed by #11. |
| #52 / DeepSeek rate | "Closed" | The appendix said "3 of its 248 judged summaries (1.2%)" and, two paragraphs later, "its overall 1.6% rate". Both are right (3 summaries; 4 errors) but read as a contradiction. | Second mention reworded to "4 errors in 248 summaries". |

One more wording fix: the Natural part was described as "English-translated" summaries, which reads as translated
into English; now "translated from English".

### 9b. Strings that must not appear in the PDF

| String | In the PDF | Verdict |
|---|---|---|
| "TODO", "MAFAT-Aug", "1.058", "share only 8", "severity", "SHAP", "??" (broken reference), "not human-verified", "degrade under Hebrew" | absent | OK |
| "pending", "Not yet recomputed" | once, in the mFACT-He footnote of the full table (page 20) | Honest: the row is still empty (#27, open) |
| "9.1%" | twice, each time after "7.5%" and labelled "of 265 from the five older models" | OK |
| "265 real erroneous summaries" | once (page 18), labelled "from the five older models" | OK |
| "QAFactEval" | abstract and related work only, as a description of the method family; no performance claim | OK; the baseline is still not scored (#28b) |
| "Gemini 1.5" | twice (page 4), with the sentence that its findings are not in the catalog | OK |
| "408", "293" | only as other quantities (line numbers, 293 articles in a later pool) | OK |

Layout: Conclusion and Limitations start on page 8, References on page 10.

### 9c. Numbers the reviewers quote, checked against the PDF

| Reviewer's number | Where it is in the PDF | Match |
|---|---|---|
| 26 families: 17 Hebrew-specific, 3 logical, 6 entity; 20 injected | pages 2, 4 | yes |
| 15 LLMs, 525 findings | pages 1, 4, 7 | yes |
| 4,024 = 1,889 + 2,135; 18,238 / 2,239 / 2,918 | page 6 | yes |
| 0.992 pooled; Jev 0.963; judge 0.895 | pages 7, 20 | yes |
| Top-3 retrieval raises multi-source false alarms to 42% | page 28 | yes |
| 56% of summary sentences fuse several article sentences | pages 8, 28 | yes |
| Negation erased by translation in 19–27% | page 14: 27% and 19% | yes |
| Top attribution word is an edit 73.1% of the time, chance 11.5%, AUC 0.724 | pages 8, 16 | yes |
| Claim-to-claim micro-F1 0.787 | pages 7, 28 | yes |
| 12% flagged on one-word edits (n = 140) | page 9 | yes; the larger test gives 18% (151 articles) |
| AttCAT AUC exactly 0.500 | page 17 | yes |
| Qwen3.8 Flash 6 of 149 (4.0%) | page 33 | yes |
| DeepSeek 4 of 248 (1.6%) | page 33 | now "4 errors, in 3 of 248 summaries (1.2%)"; see 9a |
| Judge prompt tuned on 66 pairs | pages 20, 29 | yes; those pairs are excluded from its score |
| 84-error post-training audit | pages 35–36 | yes |
| Five document sources | page 4 | yes |
| Median 142 and 16 words | page 6 | yes |
| About three hours of training | page 15 | yes |
| 397 summaries in the current-model check (Review 1) | 149 + 248 = 397 | yes (derived) |
| "Real errors: 9.1% of 265" (Review 2) | superseded | paper now leads with 7.5% of 333 |
| "293 summaries, 408 errors, 86%" (advisor's assistant) | not in the paper | outdated draft |

No reviewer misquotes the current paper on a number that still exists in it.

### 9d. External facts (rows #44–46 of §8, now checked)

| Claim | Check | Verdict |
|---|---|---|
| mFACT keeps the top- and bottom-ranked XSum samples by four English metrics | Paper (arXiv 2305.13632): scores of DAE, QAFactEval, ENFS% and EntFA are normalised and averaged; "the k top-ranked and k bottom-ranked document–summary pairs are then considered positive and negative". | **Correct.** Consequence for us: the Natural part contains only clear-cut cases by construction, which helps explain high scores on it. Our paper says the labels are automatic but does not say the middle was removed. |
| mFACT classifier table: XNLI 52.9 / 15.0; mFACT-Transfer 64.2 / 42.5; XNLI+mFACT 95.0 / 94.9; mFACT 95.3 / 95.2, averaged over six languages | Table 1 of that paper | **Correct** (row is named "XNLI-mFACT" there). |
| 13 of 100 "faithful" Chinese samples hallucinated, 9 from the automatic labelling | Appendix A.4: 13 found, 4 from translation, 9 from "incorrect ranking based on the four English metrics" | **Correct.** It gives a rough label-noise figure for the source of our Natural part (9%), measured on Chinese, not on our Hebrew translation. |
| mFACT languages | Chinese, Spanish, French, Hindi, Turkish, Vietnamese | Hebrew is not among them. Our paper says correctly that we translated the test split ourselves. |
| HeSum has 10,000 pairs | Findings of ACL 2024 abstract | **Correct.** |
| ACL 2027 ARR deadline 4 January 2027; 8 pages | ACL 2027 first call for papers | **Correct** (one extra page on acceptance; a Limitations section is required). |

Sources: https://ar5iv.labs.arxiv.org/html/2305.13632, https://aclanthology.org/2024.findings-acl.381,
https://www.aclweb.org/portal/content/acl-2027-first-call-papers.

### 9e. New small gap from this pass

| ID | Gap | Kind | Effort |
|---|---|---|---|
| N14 | The paper does not say that mFACT keeps only the highest- and lowest-ranked samples, so Natural holds no borderline cases, and that the mFACT authors found about 9% label noise in a "faithful" sample | W | Two sentences in the data section or Limitations |

### 9f. Open research gaps after five passes (unchanged from §8c, with progress)

| Gap | Status |
|---|---|
| Human annotation of real LLM summaries | Open. Package ready; annotators needed. |
| Real and single errors missed | Open. Training data, script and launcher built (`experiments/verifier_retrain_sparse_errors/`); training not run. |
| Older catalog findings (N8) | Open. Waits for the author's review of the two sheets. |
| mFACT-He row | Open. Server run. |
| Morphological vs. generic ablation | Open. |
| Generalization tests | Open. |
| Agency reversal and five other families not injected | Open. |
| QAFactEval | Open. |

### 9g. Limits of this pass

- PDF text extraction drops figure images that are not vector text; only text inside vector figures was seen.
- The mFACT facts were read from the arXiv HTML version, not the EMNLP camera-ready.
- The number-edit AUC uses the family labels the pipeline recorded, which match an independent lexical check
  84.8% of the time.

## 10. Sixth pass: every table row re-derived, and the praised methods checked in code (2026-12-22, night)

Earlier passes recomputed six metrics and read the paper. This pass re-derives **every row** of the two results
tables from the stored scores, checks that the statistical methods both reviewers list as strengths exist in the
code, and re-reads the reviews sentence by sentence for claims without a row in §8b.
**§8b remains the status table; §9 and this section amend it.**

### 10a. Results tables re-derived from stored scores

| What | Checked | Result |
|---|---|---|
| 16 metrics in `scores.csv` (MorphEvalHeb, Jev, FineSurE, FactCG, SummaC-ZS, ENFS, BARTScore, three BERTScores, ROUGE-1/2/L, BLEU, chrF, Token F1) | AUC on Injected, Natural and pooled; Kendall tau-b; cross-validated balanced accuracy on each part and pooled (112 numbers) | **All 112 found in the paper's table rows** at three decimals |
| G-Eval (GPT-4o-mini) | 0.987 / 0.720 / 0.763 from `geval_meta_eval.json` | in the table |
| Zero-shot judge (GPT-5.4-mini) | 0.943 / 0.845 / 0.895, n = 3,958, from `zeroshot_v2_meta_eval.json` | in the table |
| HEntailment and HebNLI, sentence-level and whole-article | four rows from `hentailment_meta_eval.json` and `hentailment_sent_meta_eval.json` | in the table |
| One-word edits: 12% [8, 19], n = 140; FactCG 6%, SummaC-ZS 6% | `single_edit_baselines_summary.csv` | match |
| Per-kind one-word table (n = 203) | `morphbump_by_kind.csv` | match |
| Calibration: Brier 0.028, expected calibration error 0.026 (10 bins) | recomputed from `scores.csv` | 0.0281, 0.0256 |
| mFACT-He row | no stored scores | still empty (#27) |
| Claim-to-claim per-family table (41,650 pairs) | scores are on the server, not local | **not re-derived**; taken from the run's report |

### 10b. Methods the reviewers credit, checked in `paper/results/eval/analyze.py`

| Claimed method | In the code |
|---|---|
| Confidence intervals from article-grouped bootstrap | `grouped_boot_idx`: resamples articles, 1,000 resamples |
| Paired bootstrap against MorphEvalHeb, Holm-corrected | same resamples for both metrics; Holm step-down at lines 87–91 |
| Tie-adjusted Kendall tau-b | `scipy.stats.kendalltau` (tau-b by default) |
| Threshold for balanced accuracy tuned out of fold | `cv_bacc`: five folds grouped by article, threshold chosen on the other four |

All four are implemented as the paper describes.

### 10c. Review sentences without a row in §8b

| Reviewer statement | Check | Verdict |
|---|---|---|
| R1 W5: "Figure 5 describes Setup 3 using retrieved evidence" | The figure (`fig4_model_setups.pdf`) now shows "Original claim / Corrupted claim" for the claim-to-claim model; no retrieved evidence. | Outdated; closed |
| R1: "the improvement over Jev is considerably smaller on native Hebrew data" | 0.995 vs. 0.988 on Injected (native Hebrew), 0.995 vs. 0.942 on Natural | Correct, and disclosed (p = 0.017); same as #32 |
| Advisor's assistant: "define K as the number of injected edits, not families" | `exp_k_sensitivity.py` counts edited words | Done as asked |
| Advisor's assistant: "30–50 verified single-edit examples per family; per-family recall at a fixed false-positive rate; macro average" | Per-kind table exists at 5% false alarms, but with 5–25 examples per kind (n = 203), not verified by a person, and no macro average | **Partly done.** Part of the open single-error gap |
| Advisor's assistant: "visualize how attribution changes between the two sources" | Not done | Optional; not a claim about the paper |
| Advisor's assistant: "reduce the agent-related motivation, shorten the Jev discussion, move representation geometry out of the main narrative" | Representation geometry is in the appendix; agent motivation is two sentences in the intro; Jev has one appendix | Judgment calls; geometry done |
| Advisor's assistant: "thresholds and checkpoints frozen before the human evaluation" | The annotation package fixes the protocol; the scoring thresholds are not yet written down | To do when annotation starts |
| R2: "curriculum schedules" as an alternative to single-error training | Not planned; the retraining experiment uses mixed sparse negatives | Reviewer suggestion, not a claim |
| R2 strength: "planned release of benchmark, code, models, raw scores and the 525-finding catalog" | The repository is public and holds code, raw scores and the catalog; the training CSV files are not in it (too large) | Mostly true; the anonymity question for submission (N9) is still open |
| R2: "the 84-error audit's main effect does not survive Holm correction" | The paper states this itself | Correct, disclosed |

### 10d. Closed in this pass

- **N14** (from §9e): Limitations now says that mFACT keeps only the highest- and lowest-ranked summaries, so
  Natural has no borderline cases, and cites the mFACT authors' own check (13 of 100, 9 from the labels).

### 10e. One new observation

| ID | Observation | Kind | Suggested action |
|---|---|---|---|
| N15 | The stored files hold three scoring variants for each Hebrew NLI baseline. The table reports the entailment-probability variant. Another variant is higher for HEntailment sentence-level pooled (0.664 against the reported 0.546) and for HebNLI whole-article pooled (0.608 against 0.495). All stay far below MorphEvalHeb. | W | One footnote: "the best of three scoring variants reaches at most 0.664 pooled". Protects against "baselines not tuned". Not yet added. |

### 10f. Where the audit stands after six passes

- Every number in the results tables that can be recomputed locally has been recomputed and matches.
- Every reviewer number matches the current paper or refers to an older draft.
- The external facts are verified.
- What remains is the same eight research gaps (§9f) and one optional footnote (N15). Further audit passes over
  the same reviews are unlikely to find more; the remaining risk is in the gaps, not in the wording.

## 11. Seventh pass: the newer experiments recomputed from raw rows; catalog, taxonomy and anonymity (2026-12-22, late)

Passes 4–6 re-read the summary files of the experiments that were added to answer the reviewers. This pass
recomputes them from their **raw per-row outputs** with newly written code, and recounts the findings catalog.
**§8b remains the status table, amended by §9–§11. Nothing changed status in this pass.**

### 11a. Recomputed from raw rows

| Claim in the paper | Raw file | Recomputed | Match |
|---|---|---|---|
| Edit-count curve: 18 / 33 / 49 / 65 / 72 / 83% flagged at 1 / 2 / 3 / 5 / 7 / 9 edited words, 98% for full negatives, 151 articles | `k_sensitivity.jsonl` (1,585 scored rows) | 18 / 33 / 49 / 65 / 72 / 83 / 98; n = 151, 139, 121, 79, 29, 12, 151 | yes |
| Same summary, two sources: AUC 0.556; right source scores higher in 70% | `two_sources.jsonl` (373 edit units, 127 articles) | 0.556; 70.0% | yes |
| Wrong article: Injected AUC 0.96; Natural 0.69; no article: 0.95 / 0.65 | `summary_only.csv` | 0.960 / 0.688; 0.950 / 0.653 | yes |
| Older five models: 24 of 265 summaries flagged (9.1%) | `severity.csv` (verifier score per summary) | 24 of 265 = 9.1% | yes |
| Newer ten models: 1 of 68 summaries flagged (1.5%) | `real_errors_all_models.csv` (63 findings, 58 summaries) + `real_errors_unmatched12.csv` (12 findings, 10 further summaries, no overlap) | 68 distinct summaries, 1 flagged | yes |
| All 15 models: 25 of 333 = 7.5% | sum of the two rows above | 25 of 333 = 7.5% | yes |
| 422 errors in the 265 stored summaries; median two errors per erroneous summary | `severity.csv` | 422; median 2, mean 1.59 | yes |
| 525 findings, 15 models, 450 (86%) from the earlier pass | `all_models_all_findings_master.json` | 525; 15 models; 450 `historical_pool` | yes |
| 26 families listed | rows of `tab:taxonomy_full` in the source | 26 | yes |

Two details worth knowing, neither an error:

- The edit-count curve uses the 151 articles whose reference the verifier accepts; 2 of 153 references are
  rejected by the verifier and dropped (`exp_k_sensitivity.py` line 72). With all 153 the curve is
  16 / 30 / 50 / 64 / 74 / 85 / 97, the same picture.
- The mean of 1.59 errors per stored erroneous summary agrees with the "about 1.62" that the advisor's assistant
  derived from the old draft's numbers (408 errors, 293 summaries, 86% with errors).

### 11b. Anonymity of the compiled PDF

| Check | Result |
|---|---|
| Author line | "Anonymous ACL submission" |
| Author name, username, university, employer, e-mail in the text | none found |
| Links to our repository or model hub | none; the only GitHub link is the MAFAT dataset's citation |

The PDF is anonymous. The repository itself is public under the author's account and holds the paper source
(gap N9, the author's decision; not a reviewer claim).

### 11c. Coverage after seven passes

| Layer | Checked in |
|---|---|
| Each reviewer claim classified (research gap / missing result / wording / outdated / imprecise) | §2, §7, §8 |
| Paper source wording | §8 |
| Compiled PDF text | §9 |
| Reviewers' quoted numbers against the paper | §9 |
| External facts (mFACT, HeSum, ACL call) | §9 |
| Every results-table row from stored scores | §10 |
| Statistical methods in code | §10 |
| Model inference rerun on fresh samples | §6 |
| Newer experiments from raw rows | §11 |
| Catalog counts, taxonomy table, anonymity | §11 |

Not verifiable locally, and therefore still taken from run reports: the claim-to-claim per-family table (scores
on the server) and the mFACT-He baseline (never rescored).

### 11d. Open items (unchanged)

Research gaps: human annotation; real and single errors missed (training files ready, runs not started); older
catalog findings (N8); mFACT-He row; morphological vs. generic ablation; generalization tests; agency reversal
and five other families not injected; QAFactEval. Optional wording: N15 (footnote on NLI scoring variants).

### 11e. Follow-up fixes after pass 7 (22 Dec)

- N15 closed: footnote on the NLI scoring variants added to the full results table.
- The evaluation protocol for the human annotation is now fixed in writing (the advisor's assistant asked for
  frozen checkpoints and thresholds): `docs/research_leads/human_annotation_package/README.md`.
- Server addresses removed from tracked files (N16); they remain in git history until N9 is decided.

## 12. Two new reviews of the revised paper (Review 3 and Review 4, received 2026-12-22)

Both reviews are of the 38-page revision (RQ framing, 7.5% of 333, validity appendix). Scores: Review 3 gives
3/5 (weak accept as a diagnostic paper, borderline reject as a metric paper); Review 4 gives 3/5, accept to
Findings, borderline reject for Main. Every claim was checked against the compiled PDF, the source and the data.

Kinds as before: **R** research gap; **M** missing result; **W** wording or presentation; **I** reviewer
imprecision; **J** judgment call.

### 12a. What the reviewers now accept as done (checked: all true in the paper)

| Statement | Reviewer | Evidence |
|---|---|---|
| RQ1–RQ3 framing; negative transfer result stated in the abstract and results | 3, 4 | abstract, RQ3 section, conclusion |
| Zero pairs of the benchmark in training or validation; 2,818 test-split pairs reported separately | 3 | validity appendix; `check_leakage_released_runs.txt` |
| Wrong-article AUC 0.960, no-article 0.950, two-sources 0.556, K = 1…9 curve | 3, 4 | `summary_only.csv`, `two_sources.jsonl`, `k_sensitivity.jsonl` (§11a) |
| All 26 families listed with real-error counts; 93% of stored older errors covered | 3 | `tab:taxonomy_full`: 393 of 422 |
| G-Eval complete, also on GPT-5.4-mini; per-part AUC primary; Simpson's paradox noted | 3 | table and footnote |
| Real erroneous summaries: 7.5% of 333; newer models 1.5% | 3, 4 | §11a |
| Injected negatives: median seven families, about 16 edited words; real errors: median two | 4 | Limitations; `severity.csv` median 2 |

### 12b. Weaknesses and new claims

| # | Claim | Reviewer | Kind | Verdict and evidence | Action |
|---|---|---|---|---|---|
| N1 | The paper diagnoses the failure but does not test the fix: no retraining on single-error and source-dependent negatives | 3 (W1), 4 (W3, Q3) | R | **True, and now the top gap.** Training files, launcher and acceptance tests are ready (`experiments/verifier_retrain_sparse_errors/`); no model trained yet. | Run it. A Mac pilot is possible (§12d). |
| N2 | No human faithfulness labels on the benchmark; real errors flagged by LLM judges, about half reviewed by the authors; no inter-annotator agreement | 3 (W2), 4 (W2, Q4) | R | **True**, stated in Limitations. Annotation package and frozen protocol are ready. | Annotators needed. |
| N3 | mFACT-He still "not yet recomputed" | 3 (W3), 4 (W3) | R | **True.** Review 3 calls the remaining 0.529 a balanced accuracy; it is Kendall's tau (third column). | Run M1 (short rows; trainable on the Mac, §12d). |
| N4 | Controlled ablation missing: mFACT only, generic only, morphological only, combined, single-error | 4 (W3, Q2) | R | **True.** The five arms map to prepared runs M1, A1, A2, A3 and R3. | Run them. |
| N5 | Agency reversal, the abstract's example and second most frequent real family (74 of 422), is not injected | 3 (W4) | R | **True**, disclosed. | Open (needs new generation). |
| N6 | **Figure 6 contradicts the text**: the figure shows the error-type detector taking article + summary at up to 4,096 tokens ("summary level"); Section 5.2 says article + one summary claim at up to 3,072 tokens | 3 (W4) | W | **True.** The released run's arguments (`2_article_level_detector_RELEASED_041225/script_arguments.json`: `max_seq_length` 3072, claim-level train file) confirm the text; the figure was wrong. | **Fixed**: figure now reads "article + one claim", "Summary claim", "≤ 3,072 tokens", "error families in the claim". |
| N7 | Table 4 uses a decimal point: "2.135", "1.058" | 3 (W4) | I | **Not true.** Source and the PDF's extracted text both read "2,135" and "1,058" (PDF page 16). The same misreading appeared in Review 2. | None. |
| N8 | **Taxonomy validity**: Figure 2 illustrates construct-state confusion by "the product's price" → "the service's price", a lexical substitution that keeps a valid construct state; some "Hebrew-specific" families are semantic errors expressed through a Hebrew construction | 4 (W4) | W + R | **True for the figure and for about half of this family's injected data.** The figure's rule said "replace a noun". The taxonomy table says "broken, merged or misattached". The injection prompt prefers deletion and forbids plain substitution, yet of 696 corrupted claims labelled only construct-state, 320 (46%) replace one word by one word, 200 (29%) delete a noun, 168 (24%) are larger rewrites. | **Fixed in part**: Figure 2's card now shows a deletion ("the city's entrance was closed" → "the city was closed") and the rule "delete or replace one noun"; the 46% / 29% split is in Limitations. **Open**: the same check for the other Hebrew-specific families, and a linguist's validation of the labels. |
| N9 | How does the verifier compare with the strongest LLM judges on the 333 real erroneous summaries and faithful counterparts? | 4 (Q1) | M | **Not available.** Baselines on the 265 older summaries exist for FactCG, SummaC-ZS, ENFS and BERTScore only; a forced-choice judge test exists on 84 corrected pairs (`docs/experiments.md` §30). No detection run of an LLM judge on the 333. | New gap; needs API credit (about $5–10) and faithful counterparts. |
| N10 | Do native annotators agree with the taxonomy and the injected labels? | 4 (Q4) | R | **Not measured.** Only an automatic lexical check (84.8% on 6 families). | Part of the annotation gap. |
| N11 | Appendix M's conclusions on post-training and quantization are stronger than the sample supports | 4 (W6) | W | **Fair.** The text said these stages "neither create nor remove" the errors, on 84 errors with non-significant tests. | **Fixed**: now "we find no evidence that… a larger sample could show effects this one cannot". |
| N12 | Appendices are sprawling (representation-geometry pilot, post-training audit) | 3 (W5), 4 (W6) | J | Author decided to keep them (22 Dec). | None. |
| N13 | Limited methodological novelty; the contribution is the taxonomy, augmentation and diagnosis | 4 (W5) | J | Agreed in the paper's own framing. | None. |
| N14 | Benchmark validity: 0.950 AUC without the article means the benchmark is largely solvable from the summary | 4 (W1) | R | **True**, measured by us and stated. A benchmark of sparse, source-dependent negatives would answer it; the held-out sparse evaluation file (1,135 rows) is a first step. | Report the retrained models on `eval_sparse_heldout.csv`. |
| N15 | "HEntailment and HebNLI trained on the exact same NeoDictaBERT backbone" | 3 (strength) | I | They use NeoDictaBERT, but they are public checkpoints by other authors, not trained by us. | None. |
| N16 | "zero causal contribution from article tokens" | 3 (strength) | — | Matches the internals appendix. | None. |

### 12c. What changed in the paper in this pass

- Figure 6 (model setups) corrected to match the text (N6).
- Figure 2: construct-state card replaced by a deletion example, rule reworded (N8).
- Limitations: one sentence on lexical substitutions inside a Hebrew construction, with the 46% / 29% split (N8).
- Post-training appendix: interpretation softened (N11).
- Build: 38 pages, Conclusion and Limitations on page 8.

### 12d. Mac GPU smoke test (same day): what can run locally

Machine: Apple M5 Pro, 48 GB. Throwaway environment with transformers 4.53.3.

| Test | Result |
|---|---|
| Released configuration (pad every row to 4,096 tokens, batch 2) | **Fails**: out of memory at 62 GB, even on short rows |
| No padding, batch 2, short Natural rows (median 328 tokens) | Works: 4.6 rows per second |
| No padding, batch 2, long MAFAT rows (median 1,581 tokens, 90th percentile 2,373) | Starts, then thrashes on a 3,050-token batch (24 GB swap); stopped |
| No padding, batch 1 with gradient accumulation 16, long rows up to 3,050 tokens | Works: 48 rows in 51 seconds (0.94 rows per second) |
| Same, the 8 longest rows (3,755–4,096 tokens) | **Thrashes**; stopped after 400 seconds |
| Same 8 rows capped at 3,072 tokens | Works: 19 seconds (2.4 seconds per row) |

Conclusion: the Mac can train with **no padding, batch 1 × accumulation 16, maximum length 3,072** (the length
the evaluation scripts already use; it truncates the article for roughly the longest 3% of MAFAT rows). Estimated
training time, before evaluation passes: M1 about 40 minutes; A1–A3 about 2.5 hours each; R1–R3 about 4.5 hours
each. These are extrapolations from 48-row tests, not measured full runs. Results from such runs differ from the
server configuration in batch size and maximum length and must be labelled as such.

### 12e. Open gaps after the two new reviews, in the reviewers' own order of weight

1. Retraining on single-error, source-dependent negatives (both reviews: the condition for a clear accept).
2. Human-annotated native Hebrew test set with agreement.
3. mFACT-He and the controlled ablation.
4. Taxonomy validation by a linguist (new, N8/N10).
5. LLM judges on the real erroneous summaries (new, N9).
6. Agency reversal not injected.

### 12f. Second pass on Reviews 3 and 4: references and counts (22 Dec)

Checked against the compiled 38-page PDF.

| Reviewer statement | Verdict |
|---|---|
| Table 3 = 26-family taxonomy; Table 4 = benchmark statistics; Table 5 = full meta-evaluation; Figure 6 = three classifiers | All correct (PDF pages 15, 16, 20, 22) |
| Appendix F attribution, G internals, H validity checks, J representation geometry (n = 27), M post-training audit | All correct |
| "Not yet recomputed… remaining columns are pending" under Table 5 | Present, page 20. It is the only "pending" result left in the paper |
| 11 Hebrew-specific families injected; rho = 0.9; median seven families; about 16 edited words; real errors median two | All in the paper (pages 5, 9, 29) |
| 43 unedited LLM drafts; 430 rewrites; 1,250 injected negatives | Table 4 caption and Section 6.1 |
| Agency reversal 74 of 422, second most frequent | Correct: root-pattern 77, agency reversal 74, construct state 42 |
| No inter-annotator agreement reported | Correct: the term does not appear in the paper |
| The real-error set cannot give precision or specificity (Review 4, W2) | Correct: all 333 summaries are erroneous, so only a flag rate can be measured. The 150-item annotation set (100 flagged, 50 unflagged) is what would supply it |
| Review 3: detector input stated in "Section 5.2 and Appendix F" | Section 5.2 yes; the appendix with classifier details is E, not F. Minor |

No new gap from this pass. Open list is unchanged from §12e.

### 12g. Follow-up fixes (22 Dec)

- **Edit kind per Hebrew-specific family** (`paper/results/eval/exp_injection_edit_kind.py`, `injection_edit_kind.csv`; 2,402 corrupted claims with exactly one Hebrew-specific family). Share that changes the form of one word / replaces one word by an unrelated word: verb gender 90 / 1 (n=146); noun gender 68 / 2 (107); pronoun reference 84 / 2 (266); verb tense 62 / 5 (194); root-pattern 92 / 4 (568); idiom 78 / 18 (99); directional preposition 51 / 9 (45); connective 18 / 45 (76; a different function word is the intended edit); specificity shift 32 / 7 (201; 53% larger rewrites); homographic gender n=4; **construct state 11 / 35 (696), plus 29% deletions**. Ten families without construct state: 73% / 7% of 1,706. So Review 4's W4 holds for construct state and not for the other families. "Related form" is a character-similarity proxy (ratio at least 0.5), not a morphological analysis. Reported in a new appendix paragraph and in Limitations. A linguist's validation is still open.
- Limitations now says the 7.5% is a detection rate and gives no precision on real summaries (Review 4, W2).
- RQ3 text now gives the Hebrew-specific vs. generic single-claim rates (21% vs. 28%).
- Appendix explains why the single-claim test (44%) and the K=1 test (18%) differ; without negation they are 24% and 18%.
- Build: 38 pages, Conclusion and Limitations on page 8.

### 12h. Consolidated status over all four reviews and the advisor discussion (22 Dec, 23:10)

Compiled PDF re-checked by string search: no "MAFAT-Aug", no "at or below 0.68", no "summary level", no "product's price"
example, no "neither create", no "not human-verified", no severity wording; 7.5% appears 6 times and 9.1% only beside
it; 2,818 and "two for each of 215" present; "pending" appears once as a result (mFACT-He footnote).

| Group | Items | Status |
|---|---|---|
| Closed by an experiment | split reconciliation and leakage (R1 W4, R2); wrong-article and no-article test (R1 W2, R2); same summary, two sources (advisor); K = 1…9 curve (advisor); per-family single-claim test (advisor, R2); G-Eval and zero-shot judge (R1 W3); Setup 2 results (R2); verifier scored on real errors, 7.5% of 333 (R1 W1, R2); number-doubling check (R2) | Done, in the paper |
| Closed by rewriting | 8-page limit; RQ framing; abstract baseline framing; per-part AUC primary; full 26-family table; naming Injected/Natural; 209 vs 430 and mFACT pool wording; Gradient x Input not SHAP; Figure 6 vs text (R3); Figure 2 construct-state example (R4); post-training appendix overstated (R4); precision caveat (R4) | Done |
| Reviewer errors | decimal points in Table 4 (R2, R3); 0.529 called balanced accuracy (R3); 397 "manually examined" summaries (R1); "9.1% recall on 265 real errors" is of summaries (R2) | No action |
| Open research gaps | retraining on sparse, source-dependent errors (R2, R3, R4); human annotation with agreement (all four); mFACT-He row (all four; training in progress on the Mac); morphological vs generic ablation (R1, advisor, R4); generalization protocols (advisor); linguist validation of taxonomy labels (R4); LLM judges on the 333 (R4); agency reversal not injected (R2, R3); human-verified single-error pairs (R1, advisor) | Open; files and launcher ready for all training runs |
| Author decisions | appendix length (kept); title (open); limited novelty (accepted as framing) | — |

### 12i. mFACT-He row closed (22 Dec, late)

Claim (all four reviews): the mFACT-He row is empty or pending. **Closed.** Run M1: pooled AUC 0.880 [0.86, 0.90],
BAcc 0.779, tau 0.531; Injected 0.547 / 0.536; Natural 0.990 / 0.951 (`docs/experiments.md` §35). The paper's
Table 5 row, footnote, main-results sentence and baseline appendix are updated; no pending result remains.

What it supports: translated supervision alone does not detect injected Hebrew errors (0.547), and Natural is easy
for any model trained on mFACT (0.990), so the verifier's 0.995 on Natural is not evidence for the method.
What it does not support: that Hebrew-specific injection helps more than generic injection (open: ablation), or
that the verifier checks the source (wrong-article AUC 0.960). One seed.

### 12j. Paper made consistent with the mFACT-He result (23 Dec)

The new row made four statements in the paper wrong or incomplete; all fixed:

| Where | Before | Now |
|---|---|---|
| Abstract | "the best one on each (0.987 and 0.893) reaches only 0.720 and 0.534 on the other" | best on Natural is now mFACT-He (0.990), which reaches 0.547 on Injected; stated |
| Main results | "the best non-LLM baseline when pooled is ENFS (0.677)" | removed: mFACT-He is 0.880 pooled |
| Main table | no mFACT-He row | row added (0.547 / 0.990 / 0.880 / 0.779) |
| Main table caption | "baselines with only tau so far" | removed: none left |

Also added: conclusion (RQ2) names the 0.547; Limitations says the Natural result shows fit to translated mFACT
data and is not evidence for the injected training data. Build: 39 pages; the Conclusion ends on page 8 and
Limitations starts page 9.


### 12k. Re-check of the compiled 39-page paper against all four reviews (23 Dec)

String check of the PDF and source after the mFACT-He update: no "Not yet recomputed", no pending result, no
"MAFAT-Aug", no "summary level", no "product's price" example, no SHAP, no severity wording, no "0.987 and 0.893"
in the abstract. Present: the mFACT-He row in both tables; "(0.990) reaches 0.547" in the abstract; 7.5% (six
places; 9.1% only beside it); 2,818; "article + one claim"; the city-entrance example; "no evidence that
post-training or quantization"; the precision caveat; 0.556; the 18% and 44% single-error results; the 73% edit-kind
figure. Conclusion ends on page 8, Limitations starts page 9.

Change since §12h: **mFACT-He moved from open to closed** (raised by all four reviews). Remaining open research
gaps: sparse-error retraining (R2 running on the server, per the author), human annotation, morphological vs.
generic ablation, generalization protocols, linguist validation of taxonomy labels, LLM judges on the 333 real
summaries, agency reversal not injected, human-verified single-error pairs.

## 13. Reviews 5 and 6: second round on the 39-page version (received 23 Dec)

Both reviewers re-read the paper after the mFACT-He row, the Figure 6 fix and the edit-kind audit. Scores rose from
3/5 to **3.5/5** (Review 5: borderline accept; Review 6: borderline Main, strong accept for Findings). Review 6
states that a single-error, source-dependent retraining evaluated on annotated summaries could move it to 4/5.

### 13a. What they now count as resolved (checked against the paper: all true)

mFACT-He baseline (0.990 / 0.547); Figure 6 aligned with the text; construct-state example; post-training
conclusions softened; the 7.5% stated as a detection rate without precision; the audit of 2,402 corrupted claims.

### 13b. New or repeated claims

| # | Claim | Reviewer | Kind | Verdict and evidence | Action |
|---|---|---|---|---|---|
| P1 | No retraining on single-error, source-contrastive negatives | 5 (W1), 6 (W3, closing) | R | **True.** R2 is running on the server (author); no result yet. | Wait for R2; run acceptance tests. |
| P2 | No human faithfulness annotation; no agreement; precision unmeasured | 5 (W2), 6 (W2) | R | **True**, stated in the paper. | Annotators. |
| P3 | mFACT-He shows the effect of the whole pipeline, not of morphology: size, source, length, density and error types all change | 6 (W3) | W + R | **True.** The paper said the baseline "isolates the effect of our training data", which is right, but did not say what it leaves confounded. | **Fixed**: baseline appendix now states this. The research part is the ablation (A1-A3), running on the Mac. |
| P4 | Ablation status: generic only, morphological only, single-error, source-dependent all missing | 6 (W3) | R | **True today.** A2, A1, A3 (seed 42) are training; single-error and source-dependent are R2 and R3. | In progress. |
| P5 | The benchmark is still not representative (dense corruption; 0.950 without the article) | 6 (W1) | R | **True**, measured by us. A sparse, source-dependent test set exists (`eval_sparse_heldout.csv`) but is not in the paper as a benchmark. | Report retrained models on it; consider presenting it as the second benchmark. |
| P6 | Taxonomy validity: 35% lexical and 29% deletion in construct state; agency reversal not injected (74 of 422) | 5 (W3), 6 (W4) | R | **True**, both from our own numbers. | Linguist validation; A2b/A1b sensitivity pair is prepared. |
| P7 | Table 4 and Table 11 use decimal points (2.135, 1.077, 1.058, 1.030) | 5 (minor) | I | **Not true.** Source and extracted PDF text have commas ("2,135", "1,077", "1,058"); "1,030" does not occur in the source at all, and Table 11 is the claim-to-claim per-family table. Third time a reviewer reports this; it is a misreading of the PDF. | None. |
| P8 | mFACT-He uses a non-standard schedule (625 steps, 500 warmup, step-500 checkpoint) | 5 (minor) | W | **True**, disclosed in the footnote. It follows from using the verifier's fixed settings on a smaller training set. | Optional: one extra run with a proportional warmup (about 35 minutes on the Mac) as a sensitivity check. |
| P9 | 86% of the real-error findings come from an earlier, less strict protocol | 6 (W2) | — | True and disclosed (450 of 525). The re-check sheets await the author's review. | Open (author). |
| P10 | How do GPT-5.4-mini, G-Eval and Jev do on the 333 real erroneous summaries? | 6 (Q1) | M | Not available. | Needs API credit. |
| P11 | Does the failure of synthetic supervision extend to another morphologically rich language? | 6 (Q5) | R | Not tested; out of scope. The paper did not say so. | **Fixed (wording)**: Limitations now says the study is Hebrew only and the question is untested. |
| P12 | "15 LLMs from nine laboratories" | 6 (S4) | I | **Corrected 23 Dec (§14 Q9):** the paper does say "9 labs" (three places); my search had looked for "nine". The claim is true. | None. |
| P13 | Appendices too long; limited modelling novelty | 5 (W4), 6 (W5, W6) | J | Author decision (kept). | None. |

### 13c. Paper changes in this pass

Baseline appendix: what the mFACT-He comparison does not separate (P3). Limitations: Hebrew only (P11).
Build: 39 pages, Conclusion ends on page 8.

### 13d. What stands between 3.5 and 4, in the reviewers' words

1. A verifier trained on single-error, source-dependent negatives, compared with the released one (R2, running).
2. Evaluation on independently annotated native Hebrew summaries, with agreement.
3. The controlled morphological vs. generic ablation (running, one seed).

## 14. Review 7 (received 23 Dec): third reader of the 39-page version, 2.5/5

Harsher than Reviews 5 and 6 (3.5/5) on the same paper. It reads the work as a metric that does not work and a
diagnosis that stops before the fix. Its path to acceptance: (1) a retrained variant, "even if a gap remains,
knowing how much closes is crucial"; (2) inject agency reversal or justify leaving it out; (3) a small
human-annotated set; (4) shorter appendices, Tables 9-10 in the main text.

| # | Claim | Kind | Verdict and evidence | Action |
|---|---|---|---|---|
| Q1 | The verifier ignores the article on Injected (0.960 wrong article, 0.556 two sources, 0% restoration) and flags 7.5% of real erroneous summaries | R | **True**, all from the paper. | Research gap (retraining). |
| Q2 | Retraining on single-error, source-contrastive negatives is a ~3-hour run and was left to future work | R | **True as written in the paper.** In fact it was tried on 22-23 Dec (six runs) and failed: the proposed model is at chance on Hebrew articles. The paper does not say so. | Author decision whether to report the failed attempt; the reviewer says a partial or negative answer would count. Second design is ready, not run. |
| Q3 | Agency reversal, the second most frequent real family (74 of 422), is excluded "without explanation" | W | **True**: the paper says the six families are "defined but not yet used for generation" and gives no reason. | Injection was dropped from the to-do list by the author (23 Dec). A one-sentence reason in the paper would answer the "justify" half; not done, needs the author's approval. |
| Q4 | No human faithfulness labels; 43 of 209 references are unedited LLM drafts; Natural is translated and labelled by four English metrics; 450 of 525 findings from the earlier pass, an LLM audit judged 6 of 94 not to be errors | R | **True**, all disclosed (dataset section; Limitations line on the 94). | Annotators. |
| Q5 | Precision on real faithful summaries is not measured | R | **True**, stated in Limitations. | Annotators. |
| Q6 | Translation erases "19-37%" of injected negations | I | **Not true**: the paper says 19-27% in both places. | None. |
| Q7 | Missing cross-reference "(Appendix )" on page 6, line 433 | I | **Not true**: the PDF line reads "(Appendix H)"; no empty reference anywhere on pages 1-9, 0 undefined references in the build. | None. |
| Q8 | Table 2 has the Injected and Natural columns inverted for the zero-shot judge, G-Eval and FactCG | I | **Not true**: Table 2 gives G-Eval 0.987 / 0.720, FactCG 0.534 / 0.893, zero-shot 0.943 / 0.845, the same as Table 5. The reviewer suspects its own text extraction. | None. |
| Q9 | "15 LLMs from 9 labs" | I | **True**: the paper says "9 labs" three times. This corrects §13 P12, where I wrote that the paper does not use the phrase (I had searched for "nine"). | Corrected here. |
| Q10 | The article-level detector predicts 4.4 families on every faithful summary | W | **True**, stated in the main text ("it types errors and cannot detect them"). | None. |
| Q11 | mFACT-He: 625 steps, 500 warm-up, step-500 checkpoint, possibly undertrained | W | **True**, disclosed in the table footnote. Stronger now: we know this schedule keeps a half-way checkpoint. Its Natural score (0.990) shows it trained; the Injected score (0.547) could move. | Rerun with the corrected schedule (35 minutes on the Mac, queued after the learning tests). |
| Q12 | Tables 9 and 10 (article dependence, one-word edits) belong in the main text | J | Reasonable; the main text cites their numbers but not the tables. No free line on page 8, so it needs an equal cut. | Author decision. |
| Q13 | Appendices J, K, M are tangential; 39 pages | J | Fourth reviewer to say so. Author decision so far: keep. | Author decision. |
| Q14 | Number doubling (2010 to 4020) and 35% lexical substitutions in construct state are surface artifacts | R | **True**, both disclosed by us. | Part of the retraining data question. |

**New compared with Reviews 5-6:** Q3 (no reason given for the six families), Q12 (tables to the main text), and a
lower score for the same content. **Reviewer errors:** Q6, Q7, Q8. **My error:** Q9.

**What it changes:** the retraining result is now the stated condition of three reviewers, and this one says that a
negative or partial answer would still count. We have a negative answer in the repo and not in the paper.

**Follow-up to Q3 (23 Dec):** the author asked for a re-check of the 74. Result and paper change: `docs/paper_gaps.md`, row "Agency reversal merged into root-pattern confusion". Single reading by the assistant, not by a linguist.
