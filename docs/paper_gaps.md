# All open gaps in the paper (2026-12-22)

One list of everything still open, from the three validation passes over the two mock ACL 2027 reviews and the
advisor discussion. Evidence and claim numbers (#) refer to `docs/reviewer_claims_audit.md`; experiment sections (§)
refer to `docs/experiments.md`. Line numbers refer to `paper/overleaf/latex/acl_latex.tex` as of this date.

Counts: 9 research gaps, 3 checks blocked on server files, 8 results missing from the paper, 14 wording fixes,
4 authors' decisions, 5 housekeeping items.

---

## Status tracker

Update this table whenever a gap is closed. Rank = planned order, easiest first. Details of each item are in the
sections below.

**Closed: 36 of 43 original gaps** (B1, E2, E3 and D14 added late on 2026-12-22), all 10 items in section G, H1, H2 and N6. Section I (below) is the current state after the training-data folder arrived and lists what is open now, ranked; it replaces section H. Last update 2026-12-22 (evening).

| Rank | ID | Gap | Tier | Status | Closed on | How it was closed |
|---|---|---|---|---|---|---|
| 1 | D5 | Wrong "share only 8 pairs" comment | 1 | ✅ Closed | 2026-12-22 | Comment replaced by the real mapping (2,818 in test, 1,206 outside) and the open server check. |
| 2 | D2 | "265 real errors" | 1 | ✅ Closed | 2026-12-22 | Now "265 real erroneous summaries from the five older models, whose errors were found by LLM judges". |
| 3 | D6 | "MAFAT-Aug" leftovers | 1 | ✅ Closed | 2026-12-22 | Both text occurrences now "Injected". All figure PDFs scanned: one title (attribution example figure) had the old name; source edited and figure rebuilt. |
| 4 | D4 | "the mFACT-He portion" | 1 | ✅ Closed | 2026-12-22 | Now "MAFAT articles that none of the earlier rounds had used". |
| 5 | D1 | "Neither part … labeled by human annotators" | 1 | ✅ Closed | 2026-12-22 | Limitations paragraph retitled "No human judgments of generated summaries"; says who wrote or reviewed the 209 references and what has no human label. Table caption fixed too. |
| 6 | D3 | "430 … paraphrases of them" | 1 | ✅ Closed | 2026-12-22 | Now "of MAFAT references, two for each of 215 articles" (text and caption). |
| 7 | D13 | 11 Hebrew-specific + 9 generic operators | 1 | ✅ Closed | 2026-12-22 | Stated in the augmentation section. |
| 8 | D7 | "(140 articles)" | 1 | ✅ Closed | 2026-12-22 | Confirmed from the caches: 140 units map to 56 articles. Now "140 summaries of 56 articles". |
| 9 | D11 | Empty Natural cells | 1 | ✅ Closed | 2026-12-22 | Computed from `combined.csv`: 2,135 articles (each pair has its own), median 231 words. |
| 10 | C5 | Verifier on the newest models' errors | 1 | ✅ Closed | 2026-12-22 | New paragraph in the current-model appendix: all ten summaries rated faithful (P ≥ 0.99). |
| 11 | F4 | Overleaf zip out of date | 1 | ✅ Closed | 2026-12-22 | Zip in Downloads rebuilt (19 files), test-compiled. Redo after any further paper edit. |
| 12 | C2 | Benchmark-to-test-split mapping in the paper | 2 | ✅ Closed | 2026-12-22 | One sentence in the Datasets section; new appendix "Validity Checks" with the mapping and a table of AUCs on the 2,818 in-test pairs. Leakage of the other 1,206 stays open (B1), marked `% CHECK` in the source. |
| 13 | C1 | Wrong-article / no-article test in the paper | 2 | ✅ Closed | 2026-12-22 | Results section (two sentences), new Limitations paragraph "Source use", appendix paragraph and table. |
| 14 | C6 | 88-error paired test in the paper | 2 | ✅ Closed | 2026-12-22 | Limitations sentence and appendix paragraph (6 of 88 flagged, the same 6 after correction). Appendix also has the all-15-model flag rate and the rate by number of errors. |
| 15 | C3 | Per-error-kind single-edit table | 2 | ✅ Closed | 2026-12-22 | Appendix table, 10 edit kinds, MorphEvalHeb vs. FactCG vs. SummaC-ZS. |
| 16 | C4 | Summary-level detector results | 2 | ✅ Closed, with a check left | 2026-12-22 | Results section: 85% family recall, precision 0.82 on unfaithful summaries, predicts a family for every faithful summary. Input format and training split still to confirm (G6). |
| 17 | D8, D9 | Abstract and conclusion framing | 2 | ✅ Closed | 2026-12-22 | Abstract gives per-part AUCs, the best peer-reviewed baseline per part, the zero-shot judge, Jev, and the 7.5% real-error limit. Conclusion states both limits and the retraining plan. |
| 18 | D10 | Per-part results primary | 2 | ✅ Closed (table and text) | 2026-12-22 | Main table columns now Injected, Natural, pooled; caption and prose lead with the parts. The baseline figure is still pooled (G7). |
| 19 | D12 | Full 26-family table | 2 | ✅ Closed | 2026-12-22 | Appendix table: 26 families, definition, injected or not, real-error count. |
| 20 | F3 | Stale root-cause notes | 2 | ✅ Closed | 2026-12-22 | `battery/RESULTS_v2_dictalm2.md` now opens with the corrected results and the CAD outcome; the bug-affected text is kept below, labelled. |
| 21 | E1 | Back to 8 pages | 2 | ✅ Closed | 2026-12-22 | Main text ends on page 8; Limitations starts at the top of page 9. Moved to the appendix: implementation details, calibration, contrastive-learning note. Removed from the main text: "Origin of real errors" paragraph (its appendix stays). Shortened: diversity filter, protocol, related work, intro. The short real-error table in the intro is kept. |
| 22 | B1, B2 | Leakage and article-level split check | 3 | Blocked: server files | | |
| 23 | B3 | Per-family F1 | 3 | Blocked: server file | | |
| 24 | F2 | 12 unmatched newer-model findings | 3 | ✅ Closed | 2026-12-22 | Scored from the targeted-pool summaries (`exp_real_errors_unmatched12.py`): 0 flagged. Totals are now 25 of 333 summaries = 7.5% (newer models 1 of 68). Paper, docs, memory and the timeline artifact updated. |
| 25 | C8 | Baselines on the verifier's test split | 3 | ✅ Closed for the 2,818 shared pairs | 2026-12-22 | Appendix table now has MorphEvalHeb and all 15 baselines scored on every pair (`check_benchmark_split_all_metrics.csv`). The 100 test-split negatives outside the benchmark have no baseline scores. |
| 26 | A9 | K-sensitivity | 3 | Open | | |
| 27 | C7 | G-EVAL, QAFactEval | 3 | Open | | |
| 28 | A4 (test) | Same-summary / two-source test set | 3 | Open | | |
| 29 | F1 | Re-verify a sample of the older 450 findings | 3 | Open | | |
| 30 | A5 | mFACT-He baseline | 4 | Open: GPU server | | |
| 31 | A6 | Morphological vs. generic ablation | 4 | Open: GPU server | | |
| 32 | A2, A3, A4 | Retraining for real / single errors and source use | 4 | **Open: first attempt failed 23 Dec** | | Six server runs done. R2 (proposed, 3 seeds) is at chance on the Injected test part (AUC 0.54–0.59; faithful and erroneous summaries get the same score, the training base rate); R3 the same (0.556); R1 partial (0.886, but 60% of faithful summaries flagged); R0 reproduces the released model (0.996). Natural part 0.99 in every run. New training recipe needed; see the ablation README, "Failed first run". |
| 33 | A7 | Leave-one-out generalization | 4 | Open: GPU server | | |
| 34 | A8 | Six missing families | 4 | Open | | |
| 35 | A1 | Human annotation | 5 | Open: needs annotators | | |
| — | D14 | Open `% CHECK` comments | — | Partly closed | 2026-12-22 | One rewritten (D5); the leakage one waits for B1. |
| — | E2, E3, E4 | Authors' decisions | — | Waiting for decision | | |
| — | F5 | Deadline / page limit not verified | — | ✅ Closed | 2026-12-22 | Official pages: ARR deadline 4 January 2027 (11:59 PM UTC−12); long papers up to 8 pages of content; Limitations section required and not counted; references and appendices not counted. Sources: 2027.aclweb.org/calls/main, aclrollingreview.org/cfp. Nothing from this work is committed yet. |

Paper backup before Tier 2: scratchpad `acl_latex.before_tier2.tex`. Build after Tier 2: 36 pages, 0 errors, 0 overfull boxes. An independent read of the edited paper found 13 inconsistencies; 10 were fixed the same day, the rest are section G.

Paper backup before Tier 1: scratchpad `acl_latex.before_tier1.tex`. Build after Tier 1: 33 pages, 0 errors,
0 overfull boxes.

---

## A. Research gaps (need annotators, new data, or training)

| ID | Gap | Evidence today | What closes it | Where it runs |
|---|---|---|---|---|
| A1 | **No human judgments on real LLM-generated Hebrew summaries.** The 209 MAFAT references are human-written (77) or human-reviewed (132); the 430 rewrites, 1,250 negatives, 2,135 Natural pairs and all real LLM summaries have no human label. | Audit §6e; `docs/tasks.md` §5 unchecked | 150–300 real summaries (about 100 unseen articles × 3 models), two native annotators, blind to model and score, binary label plus error family, agreement reported. Score MorphEvalHeb, Jev, FineSurE, mFACT-He and an LLM judge with frozen thresholds. | People |
| A2 | **Real errors are missed.** 25 of 333 real erroneous summaries from 15 models flagged (7.5%): older five models 24/265, newer ten 1/68. On 88 verified errors the score is the same with and without the error (6.8% flagged in both; 94% of pairs differ by < 0.01). | §31; audit §6c, §6f | Retrain with single-error / low-ρ negatives; re-run the same three tests as the acceptance check. | GPU server |
| A3 | **Single errors are missed.** One wrong word: 13.3% recall at 5% false alarms (203 summaries); highest on root-pattern, entity and letter-swap edits (22–25%); gender, tense, definiteness and prefix clitics 0–8%. | §21, §26, §27; `morphbump_summary.csv` | Same retraining as A2. | GPU server |
| A4 | **The verifier barely reads the article on the Injected part.** Wrong article: AUC 0.960 (0.971 on a second sample); no article: 0.950; 98–99% of faithful summaries accepted against an unrelated article. On Natural the article matters (0.995 → 0.69). | §28; audit §6b | Retraining with source-dependent negatives; then the reviewer's test: same summary, two sources (faithful to one, unfaithful to the other). | GPU server + local |
| A5 | **mFACT-He baseline row is empty.** Same encoder, so it is the comparison that isolates the augmentation's value. | Table 1, line 495 ("Not yet recomputed") | Train or re-score. | GPU server |
| A6 | **No training ablation: morphological vs. generic corruptions at equal budget.** Key pair: mFACT-He + generic vs. mFACT-He + all. | Not run (#36) | About 3 h per run; ideally 3 seeds. | GPU server |
| A7 | **No generalization tests:** leave-one-domain-out, leave-one-family-out, different corruption generator. | Not run (#37). Domains: Israel Hayom 864, Wikipedia 655, Weizmann 199, Knesset 141, Bagatz 30 (too small to hold out). | 4–5 runs. | GPU server |
| A8 | **Coverage of the taxonomy.** Only 20 of 26 families are injected, and only 11 of the 17 Hebrew-specific ones. Agency reversal, the abstract's own example, is never injected and is the second-largest family among real errors (74 of 422); 31% of real errors fall in never-injected families. | §25; `family_gap.json`; lines 217, 221 | Add the six families to the pipeline, agency reversal first. | Local + GPU |
| A9 | **Negatives are far denser than real errors.** Median 7 families and 16 edited words per negative, against a median of 2 errors per real erroneous summary. K-sensitivity exists only for K = 1, 2, 4, all (K = 2 and 4 on 45 and 15 summaries). | §26; `attribution.csv` | Extend to K = 1, 2, 3, 5, 7, 9 on more documents, K counted as edits; report recall per family at fixed false-alarm rate. No training needed. | Local |

## B. Checks blocked on files that are only on the GPU server

| ID | Check | File needed | Ready script |
|---|---|---|---|
| B1 | **Leakage.** 1,206 of the 4,024 benchmark pairs are outside the verifier's test split (221 Injected rewrites, 985 Natural). Were they in training or validation? Until checked, the safe numbers are those on the 2,818 in-test pairs (AUC 0.990; Injected 0.995, Natural 0.994). | `/home/avramit/classifier/04122025/datasets/classifier/mergearticlesummarylevel/train.csv`, `/home/avramit/classifier/01122025/datasets/classifiers/validation.csv` | Extend `paper/results/eval/check_benchmark_split.py` |
| B2 | **Article-level disjointness** of train / validation / test ("split by article before augmentation"). | Same files | Same |
| B3 | **Per-family F1 of the claim-to-claim detector.** | Server `test.csv` | `paper/results/setup3_per_family.py` |

## C. Results that exist (or are cheap) but are not in the paper

| ID | Result | Source | Note |
|---|---|---|---|
| C1 | Summary-only / wrong-article test (A4) | §28, `summary_only.csv`, `reviewer_recheck.txt` | Both reviewers ask for it; it changes what 0.995 on Injected means. |
| C2 | How the 4,024 benchmark pairs map to the 2,918-pair test split | `check_benchmark_split.txt` | Both reviewers ask for it. |
| C3 | Per-error-kind recall on single edits | `morphbump_by_kind.csv`, `sentence_level_by_kind.csv` | Answers "which families are caught in isolation". |
| C4 | Summary-level error-type detector (Setup 2) | `scores.csv`; `paper/research/claims_audit.md` §F | AUC 0.844, family recall 0.850, but predicts a family for 100% of faithful summaries. TODO at line 354. |
| C5 | Verifier on the current-model findings (Qwen3.8 Flash, DeepSeek V4 Pro) | `real_errors_all_models.csv` | 0 of 10 summaries flagged. One sentence in the appendix. |
| C6 | Paired test on 88 verified errors | `reviewer_recheck.txt` | Stronger than the flag rate alone. |
| C7 | G-EVAL row (only τ = 0.242) and QAFactEval (TODO line 693) | Not scored | API cost only. |
| C8 | Baselines on the verifier's own test split | TODO line 345 | Makes the two evaluations line up. |

## D. Wording and presentation (text edits only; none applied)

| ID | Line | Problem | Fix |
|---|---|---|---|
| D1 | 382 | "Neither part of the benchmark is labeled by human annotators" is too strong | References are human-written or human-reviewed; rewrites, negatives and Natural are not |
| D2 | 648 | "265 real errors" | "265 real erroneous summaries from the five older models" |
| D3 | 268, 438 | "430 back-translations or paraphrases of them" | 430 rewrites come from 215 articles; 221 of them from 111 articles with no original in the benchmark |
| D4 | 774 | "the mFACT-He portion … (293 articles)" | It is the MAFAT article pool |
| D5 | 343 | Comment "share only 8 pairs" is wrong | Delete; the overlap is 2,818 |
| D6 | 353, 495, figures | "MAFAT-Aug" | "Injected" |
| D7 | 384 | "(140 articles)" | 140 summaries (56 articles per the experiment note; confirm) |
| D8 | 122 | Abstract: "peer-reviewed baselines stay at or below 0.68" holds for pooled AUC only; omits the 0.895 zero-shot judge and FineSurE's 0.970 on Injected | Report per-part numbers and the judge |
| D9 | 122, conclusion | The real-error and single-error limits appear only in Limitations | State them next to the headline number |
| D10 | Table 1, abstract | Pooled AUC is primary although 51.1% of its comparisons cross the two parts (FactCG 0.562 pooled vs. 0.388 on the in-test subset) | Per-part results first, pooled second |
| D11 | Table 2 | Natural "Articles" and "Median article" cells empty | Fill |
| D12 | Appendix | The 26 families are never all listed with definitions | Add the table |
| D13 | 236 / §4 | "11 Hebrew-specific families" of 20 injected: the pipeline is 11 Hebrew-specific + 9 generic | Say so explicitly |
| D14 | 270, 333, 343 | Open `% CHECK` comments | Resolve with B1 and D1 |

## E. Decisions for the authors

| ID | Decision | Context |
|---|---|---|
| E1 | **Page limit.** Main text runs about 17 lines into page 9 since the short real-error table was added to the intro. | Move two paragraphs to the appendix (and drop one table row), or accept a ninth page if allowed. |
| E2 | **Framing.** Present the work as an investigation (what errors occur, do metrics see them, does morphology-aware supervision help, does localization emerge) instead of "we train a classifier". | Advisor and R1 (#43); `reports/Novel research leads for MorphEvalHeb 3.md` reaches the same view. |
| E3 | **Appendix scope.** Representation-geometry pilot, post-training audit (Holm p = 0.13) and Jev sections are called tangential. | R2 (#40). |
| E4 | **References.** Keep all 209, or restrict to the 77 gold. | `docs/tasks.md` §3 (#2). |

## F. Housekeeping

| ID | Item |
|---|---|
| F1 | Label quality of the older real-error pool: 450 findings found by LLM judges (Gemini in 13 files, Claude in 2), never re-verified; a later re-check of similar findings reproduced 16 of 55. Re-verify a sample, or always report the newer-model number beside it. |
| F2 | Closed 22 Dec: the 12 newer-model findings (ids 476–487) were matched and scored; the total is now 333 summaries. |
| F3 | Root-cause battery notes are stale: `RESULTS_v2_dictalm2.md`, README and CONTINUATION_PLAN in `docs/research_leads/causal_tracing_pilot/battery/` predate the corrected rerun and the CAD result. |
| F4 | The Overleaf zip in Downloads predates the Limitations edit of this date; rebuild after the next paper change. |
| F5 | Not verified: ACL 2027 deadline (said to be 4 January 2027) and page limit. Nothing from this session is committed or pushed. |

---

## G. Found while closing Tier 2 (independent consistency read, 2026-12-22)

| ID | Item | Status |
|---|---|---|
| G1 | **Who judged the newer-model errors.** The catalog marks the 75 newer findings `claude_manual_judge`: judged one by one by an LLM in a working session, not by a person. The current-model appendix says "judged manually … rather than by an automated judge model" and the full example table says "manually verified". If no person checked them, this wording overclaims. Text added on this date says "judged one by one under the stricter protocol". | ✅ Closed 2026-12-22. Author's answer: errors were flagged by frontier LLM judges (Gemini, Claude) **and reviewed manually by the author**. Paper now says so in the intro, Limitations, the validity appendix, the localization appendix and the current-model appendix. Not stated: how many findings the manual review covered. |
| G2 | Natural is described as mFACT's test split, and the verifier as trained on the training splits of both parts. Where the 985 Natural benchmark pairs outside the verifier's test split come from is not stated. | Open: same server check as B1 |
| G3 | "208 reference summaries with their faithful rewrites" (rewrite-robustness paragraph) against 104 benchmark articles that have both an original and rewrites. | ✅ Closed 2026-12-22. The experiment record says 208 faithful rewrites from 93 articles; the paper now says "208 faithful rewrites (93 articles) with their reference summaries". |
| G4 | The rank-fusion sentence combines the claim-to-claim detector with the verifier "on Injected", but that detector needs the uncorrupted claim. Say how it was run. | ✅ Closed 2026-12-22. The record (§3) shows the fusion used the article-level detector's highest family probability, not the claim-to-claim detector. The sentence was moved and reworded. |
| G5 | Significance is reported only for the pooled AUC, while the parts are now primary (one per-part p-value exists: Jev on Injected, 0.017). | ✅ Closed 2026-12-22. Per-part values were already in `meta_eval.json`: p < 0.001 for all 15 baselines on each part, except Jev on Injected (0.017). Added to the main table caption. Zero-shot judge and Hebrew NLI models: see H2. |
| G6 | Summary-level detector: confirm the input format (article + each claim, as served, against "full article and summary" in the model section) and that the Injected articles were not in its training split. | Open: author / server |
| G7 | The baseline-comparison figure still plots pooled AUC. | ✅ Closed 2026-12-22. Figure redrawn with one panel per part (`make_baseline_comparison.py`); caption rewritten. |
| G8 | 450 older catalog findings against 422 error rows in the 265 scored summaries: the 28-row difference is not explained in the paper. | ✅ Closed 2026-12-22. 28 of the 450 older findings have no stored summary text, which leaves 422 in 265 summaries. Stated in Limitations and the validity appendix. |
| G9 | "No published metric does better" on one wrong word: the earlier text said "no metric" although the commercial Jev reaches 15% against 12%. | ✅ Closed 2026-12-22 |
| G10 | Statements that contradicted the new results: "confirmed in real LLM outputs" for all 26 families (two have no real example), "gender and number agreement, the most frequent real Hebrew errors" (root-pattern and agency reversal are), "checking outputs after generation, as MorphEvalHeb does", "which reads the whole article", "We manually verified … 15 LLMs", near-chance claims that held only when pooled, and a pointer to an appendix that did not contain the cited result. | ✅ Closed 2026-12-22 |

## H. Open now, ranked from fastest to slowest (2026-12-22, after Tier A)

**Needs a short answer or a file from the author, then minutes of work**

| Rank | ID | Gap | Needed |
|---|---|---|---|
| 1 | B1, B2, G2 | Leakage: were the 1,206 benchmark pairs outside the test split (221 rewrites, 985 Natural) in training or validation? Where do the 985 Natural pairs come from? | Server files `train.csv`, `validation.csv` |
| 2 | B3 | Per-family F1 of the claim-to-claim detector | Server file `test.csv` |
| 3 | G6 | Summary-level detector: input format (article + claim or article + summary) and training split | Author's answer |
| 4 | H1 (new) | How many of the 525 findings the author's manual review covered. ✅ **Closed 2026-12-22:** author's answer is about half. Stated in the intro, the validity appendix, the localization appendix and the current-model appendix. | — |
| 5 | E3 | Trim the tangential appendices | Decision |
| 6 | E4 | Keep all 209 references or only the 77 written by annotators | Decision |
| 7 | E2 | Reframe around research questions | Decision; about a day of rewriting |

**Half a day to a day each, local compute or API**

| Rank | ID | Gap |
|---|---|---|
| 8 | H2 (new) | Per-part significance for the zero-shot judge and the two Hebrew NLI baselines. ✅ **Closed 2026-12-22:** the per-part tests were already stored (`zeroshot_v2_meta_eval.json`, `hentailment_sent_meta_eval.json`); all are p < 0.001 on each part. The main table caption now states significance pooled and per part for every baseline. |
| 9 | A9 | K-sensitivity for K = 1, 2, 3, 5, 7, 9 edits, with per-family recall |
| 10 | C7 | G-EVAL and QAFactEval rows |
| 11 | A4 (test) | "Same summary, two sources" test set, scored with the current verifier |
| 12 | F1 | Re-check a sample of the older 450 findings against the strict protocol |

**Days, GPU server**

| Rank | ID | Gap |
|---|---|---|
| 13 | A5 | mFACT-He baseline row |
| 14 | A6 | Morphological vs. generic corruption ablation |
| 15 | A2, A3, A4 | Retraining with single-error, source-dependent negatives; then re-run the real-error, one-word and wrong-article tests |
| 16 | A7 | Leave-one-domain-out and leave-one-family-out |
| 17 | A8 | Add the six missing families (agency reversal first) |

**Weeks, needs people**

| Rank | ID | Gap |
|---|---|---|
| 18 | A1 | Human judgments of 150–300 real LLM summaries by two native speakers (start now, in parallel) |

Also open, no work until then: D14 (the last `% CHECK` comments wait for ranks 1 and 3); nothing is committed.

## I. State after the training-data folder and the three local runs (2026-12-22, evening)

Source of the training data: `~/Downloads/thesis thesis data data/` (README.md and CHANGES.md inside). Scripts and
outputs are in `paper/results/eval/` unless a path is given.

### I.1 What the training records show

- **The released verifier is the run of 4 Dec 2025**: `training_info.txt` in `paper/results/hf/NLI-hebrew-binary-correctness-metric/`
  gives train 18,238 rows from `04122025/.../mergearticlesummarylevel/train.csv`, validation 2,239 and test 2,918 from
  `01122025/datasets/classifiers/`, 1 epoch, best checkpoint 1000 by validation F1. Its saved test metrics (accuracy
  0.9664, F1 0.9602) equal the released `predictions.csv` exactly. The paper already describes this run correctly.
- **That training file is not in the folder** (CHANGES.md: "exists only on the server"). The folder holds the runs of
  1–2 Dec (8,081 / 2,239 / 2,918; folder `1a_…`) and 17 Dec (24,168 / 3,904 / 4,836; folder `1b_…`). The 1a validation
  and test files are the ones the released run used (same paths; the 1a test pairs equal the released predictions).
- **The released article-level detector is the claim-level run of 4 Dec** (article + one claim, 3,072 tokens, 2 epochs,
  train file `04122025/.../articleclaimlevel/train_cleaned.csv`, server only; validation and test = folder 4). It was
  trained on corrupted claims only. The paper described it as "full article and summary, 4,096 tokens"; fixed.
- **The claim-to-claim detector** was tested on pairs built from the claim-level `mafat_test.csv` (20,825 corrupted claims
  + as many identity pairs = 41,650), not on the regenerated `5_…/test.csv` (12,192 rows).

### I.2 Closed in this round

| ID | Gap | Closed how |
|---|---|---|
| H1 | How much of the 525 findings the manual review covered | Author: about half. Stated in the intro and three appendices. Opens N1. |
| H2 | Per-part significance for zero-shot judge and Hebrew NLI | Already stored; all p < 0.001 per part. Caption now covers every baseline. |
| C7 (G-Eval) + N2 | G-EVAL row | Scored on all 4,024 pairs with the original consistency prompt (`exp_geval.py`, `geval.txt`, cost $1.06): Injected 0.987, Natural 0.720, pooled 0.763; p = 0.016 on Injected. In both tables, the figure, the in-test table, the abstract and the baselines appendix. |
| A9 + N3 | K-sensitivity | `exp_k_sensitivity.py` → `k_sensitivity.txt`: 18% / 33% / 49% / 65% / 72% / 83% flagged at K = 1 / 2 / 3 / 5 / 7 / 9 (n = 151 / 139 / 121 / 79 / 29 / 12), 98% for full negatives; 718 single edits 20%, by kind 33% (letter swap) to 2% (tense). New paragraph "Number of edits" with intervals and the shrinking n. |
| A4 (test) + N4 | Same summary, two sources | `exp_two_sources.py` → `two_sources.txt`: 373 edits, 127 articles; right source scores higher in 70% but moves > 0.01 in 12%; AUC 0.556; 90% of contradicted pairs accepted. New paragraph, with the limit that edited articles are not checked for grammaticality. |
| B2 | Benchmark pairs in validation | `check_leakage.py` → `check_leakage.txt`: none of the 4,024 pairs is in the validation file. Stated in the validity appendix. |
| B3 | Per-family F1, claim-to-claim detector | `paper/results/setup3_per_family.py` with labels from `mafat_test.csv`: reproduces micro 0.674 / 0.945 / 0.787; per family 0.993 (negation) to 0.401 (idiom), 0 for homographic gender (n = 42). New appendix table. `setup3_per_family_checks.py`: unchanged on 4,434 unique pairs from the 190 documents not shared with validation or training. |
| G6 | Article-level detector: input and split | From its `script_arguments.json` (see I.1). Paper text corrected in three places. 193 of the 303 Injected articles are in its test documents, 3 in validation, 1 in the earlier run's training documents (`check_leakage_setup2_docs.txt`). |
| G2 | Limitations wording on leakage | The appendix now states exactly what was checked and what was not. |

### I.3 Closed after the server files arrived (2026-12-22, late)

Server files: `~/Downloads/finetune_datasets_update_2026-12-22/6_server_04122025_verified/` (MD5-identical to the server
copies, per its README). Script: `paper/results/eval/check_leakage_released_runs.py` → `check_leakage_released_runs.txt`.

| ID | Gap | Result |
|---|---|---|
| B1 | Benchmark pairs in the released verifier's training file (18,238 rows) | **0 of 4,024 pairs** in train, 0 in validation. Article level: no Natural article in train; 6 of 303 Injected articles are (34 benchmark rows, other summaries); Injected AUC without them 0.9950 (all: 0.9952). Test split vs train: 0 shared pairs, 3 of 1,352 test articles shared (28 rows). Stated in the validity appendix; both CHECK comments removed. |
| N6 | Injected articles in the article-level detector's training file (43,326 rows, 615 documents) | 1 of 303 articles (2 benchmark rows). Its test and validation documents share 1 document with train. Stated in the appendix. |
| E3 | Trim the tangential appendices | Author's decision 2026-12-22: **no**, keep them. |
| E2 | Reframe around research questions | Author's decision: **yes**. Done: abstract, introduction (three RQs replace the contribution list), results (subsections "RQ2: Detection on the Benchmark" and new "RQ3: Transfer to Real LLM Errors" with the real-error rate, K-sensitivity and source-use numbers), conclusion (one answer per RQ). Main text still ends on page 8. |
| D14 | CHECK/TODO comments | Only the QAFactEval TODO is left (on hold with the author). |

### I.3b Closed 2026-12-22 (night)

| ID | Gap | Closed how |
|---|---|---|
| P1 | "Split by article" wording | Datasets section now says 3 of the 1,352 test articles also occur in training; the appendix adds the 28 test pairs. |
| P2 | RQ1 had no results of its own | New subsection "RQ1: Hebrew-Specific Errors in LLM Summaries": 525 findings from all 15 LLMs; 393 of 422 (93%) in the 26 families, 362 (86%) in the 17 Hebrew-specific ones; top families; the 20 injected families cover 291 of 422 (69%). Main text still ends on page 8. |
| P6 | Artifact behind | New section dated 22.12 in "ציר הניסויים": G-Eval, K edits, two sources, leakage, per-family F1, the RQ framing. |

Also open from the same re-think (ranked with the list below): P3 independent consistency read of the reframed paper
(about an hour, local); P4 G-Eval on GPT-5.4-mini (about $3–8); P5 verify the claim-to-claim detector's training file
against the server copy (`…/01122025/datasets/classifiers/mafat_json/parse_orgclaim_augclaim/train.csv`).

### I.4 Open now, ranked from fastest to slowest

| Rank | ID | Gap | Needed | Effort |
|---|---|---|---|---|
| 1 | N1 | Which half of the findings was reviewed manually, and how many were rejected | Author's answer | Minutes |
| 2 | E4 | Keep all 209 references or only the 77 written by annotators | Decision | Minutes |
| 3 | N7 | Two-sources test: grammaticality of the edited articles | Local subset analysis, or a native speaker reading 20 | 1 hour |
| 4 | F1 | Re-check a sample of the older 450 findings under the strict protocol | Paid judge calls + review | A day |
| 5 | C7 (rest) | QAFactEval row | Author's instructions (on hold) | A day |
| 6 | A5 | mFACT-He baseline row | Model from the server | Days |
| 7 | A6 | Morphological vs generic corruption ablation | GPU | Days |
| 8 | A2, A3, A4 (training) | Retrain with single-error, source-dependent negatives; the K and two-sources tests are its evaluation | GPU | Days |
| 9 | A7 | Leave-one-domain-out and leave-one-family-out | GPU | Days |
| 10 | A8 | Add the six missing families | LLM calls + GPU | Days |
| 11 | A1 | Human judgments of 150–300 real LLM summaries by two native speakers (also settles N1 and F1) | People | Weeks; start now |

## Suggested order

1. A1 human annotation: start now, it runs in parallel with everything else.
2. B1–B2 leakage check: one file copy, then minutes.
3. C1–C6 and all of D: text and tables from results already on disk.
4. A9 K-sensitivity: local, no training.
5. A5, A6: the two server runs reviewers name first; then A2–A4 retraining; then A7, A8.
- 2026-12-22: organized copy of all fine-tuning data with README: `thesisdatasets/finetune_datasets/`

## J. Batch of 22 Dec 2026 (later)

| Gap | Status | What was done | Where |
|---|---|---|---|
| N7 | closed 22 Dec | Two-sources test repeated on edits that cannot be caught from grammar alone: digits and entity names AUC 0.60 (n=105); word occurs once 0.55 (n=205). One sentence in the validity appendix. | `paper/results/eval/two_sources_grammar_safe.txt` |
| P3 | partly closed 22 Dec | Independent consistency read of the reframed paper, 16 items. Item 1: the reframe had deleted the main results table; restored. 13 wording fixes applied (Limitations on human review, old edit curve, G-Eval in the baselines list, internal Setup names, over-strong claims, family counts). To fit page 8 the multi-source figure and paragraph moved to the appendix and two intro sentences were cut. Still open: items 6, 9, 12 (rest), 13, 14, 15; the Figure 1 caption (other session's figure) and the "Gemini 1.5" mention wait for the author. | `paper/overleaf/latex/acl_latex.tex` |
| P4 | closed 22 Dec | G-Eval prompt on GPT-5.4-mini (integer rating, no token probabilities): 3,905 of 4,024 pairs rated ($4.68; 111 gave no rating, 8 failed with a payment error): Injected AUC 0.989, Natural 0.705. One sentence in the baselines appendix. | `paper/results/eval/geval_strong.txt` |
| A1 prep | done 22 Dec | Annotation package: 198 summaries, two annotator sheets, Hebrew guidelines, agreement script. Annotators still needed. | `docs/research_leads/human_annotation_package/` |
| F1 | run 22 Dec, **opens a new gap (N8)** | One reader (Claude), from the stored quotes, same rule for all 15 models. Newer ten: 63 judged (12 of 75 have no quotes): real error 54 = 86%, real and Hebrew-specific 45 = 71%. Older five: random 50 of 450: real error 21 = 42%, real and Hebrew-specific 4 = 8%. Caveats: quotes only, not the full article; 18 source quotes and 22 summary quotes of the older sample are not verbatim in the stored text. Awaiting the author's review of the two sheets. | `paper/results/eval/f1_recheck.txt`, `f1_recheck_sample_judged.csv`, `f1_recheck_newer_judged.csv` |
| N8 (new) | open | If the F1 sample holds, the RQ1 numbers (525 findings, 86% Hebrew-specific) overstate the older models' Hebrew-specific errors. Needs the author's review, then either a re-count or weaker wording. | |
| C7 QAFactEval | open | Needs an OpenAI key or a decision to run through OpenRouter. | |
| P3 (rest) | closed 22 Dec | Gemini 1.5: the author confirmed it was evaluated in the initial check; the paper now says so and that its findings are not in the catalog, so it is not among the 15. Figure 1 caption: "human-written or human-reviewed reference summaries", LLM judges with about half reviewed manually, steps tied to RQ1-RQ3 (author approved the edit). mFACT-He marked "not yet rescored" (A5 still open). Limitations: no longer repeats RQ3; states that an LLM audit judged 6 of 94 older findings not to be errors and counts are unadjusted. Small mismatches fixed (localization table caption, DeepSeek 3 of 248 summaries = 1.2%, "main table"). | `paper/overleaf/latex/acl_latex.tex` |
| N11 | closed 22 Dec | Quotes for the 12 newer findings without stored quotes (ids 476-487) recovered from the stored model summaries and written into the catalog. Judged with the same rule: 7 real (6 Hebrew-specific), 5 uncertain (agreement slips). All 75 newer findings: real 61/75 = 81% [71%, 89%], real and Hebrew-specific 51/75 = 68% [57%, 77%]. | `paper/results/eval/all_models_all_findings_master.json`, `f1_recheck.txt` |
| Audit pass 4 | done 22 Dec | Every reviewer claim re-checked against the pushed paper; benchmark numbers recomputed. 8 real research gaps remain; intro claim about QA pipelines removed. | `docs/reviewer_claims_audit.md` §8 |
| A2/A3/A4 prep | data built 22 Dec | Training and validation files for retraining the verifier on sparse errors, assembled from existing data (no LLM): 4,229 single-error, 972 two-error, 983 three-error, 1,500 dense and 1,000 wrong-article negatives; four runs defined; acceptance tests fixed. Training needs the GPU server. | `thesisdatasets/finetune_datasets/4_verifier_retrain_sparse_errors/README.md` Experiment folder with design, training script, settings and launcher: `experiments/verifier_retrain_sparse_errors/`. |
| Audit pass 5 | done 22 Dec | Checked the compiled PDF, every number the reviewers quote, and the external facts (mFACT, HeSum, ACL deadline): all correct. Two corrections: the 2010 → 4020 example is still in a figure (now disclosed with a measurement: Injected AUC 0.993 without number edits); DeepSeek rate stated two ways (fixed). New small gap N14: say that mFACT keeps only top- and bottom-ranked samples. `docs/reviewer_claims_audit.md` §9. |
| Audit pass 6 | done 22 Dec | Every row of the results tables re-derived from stored scores (112 numbers for 16 metrics, plus G-Eval, zero-shot judge, four NLI rows, calibration): all match. Bootstrap, Holm, tau-b and out-of-fold thresholds confirmed in `analyze.py`. N14 closed (mFACT selection and label noise now in Limitations). New optional footnote N15: best NLI scoring variant reaches 0.664 pooled. `docs/reviewer_claims_audit.md` §10. |
| Audit pass 7 | done 22 Dec | Newer experiments recomputed from raw rows (edit-count curve, two sources, wrong article, 24 of 265, 1 of 68, 25 of 333, 422 errors), catalog recounted (525, 15 models, 450 older), 26 taxonomy rows, PDF anonymity: all match, no status change. `docs/reviewer_claims_audit.md` §11. |
| N15 | closed 22 Dec | Footnote in the full results table: none of the six scoring variants of the Hebrew NLI baselines exceeds 0.664 pooled or 0.687 on Injected. |
| N16 | partly closed 22 Dec | Server addresses removed from tracked files: `.idea/` untracked, `Host IP` lines deleted from three log files and eight scripts, tunnel command in the Streamlit page made generic. **Still in git history**, and the username and `/home/...` paths remain in about 20 files; a full clean needs the N9 decision (private repo or an anonymous copy). |
| A1 protocol | fixed 22 Dec | Evaluation protocol for the human annotation written down before annotation starts (gold label rule, frozen checkpoint, two fixed thresholds, baselines, statistics): `docs/research_leads/human_annotation_package/README.md`. |
| Launcher dry run | done 22 Dec | `run_finetune.sh R2 42` on 24 rows ran end to end locally. It caught two faults that would have stopped the server run: the script waited for a y/N prompt (`trust_remote_code`), and newer transformers reject `--evaluation_strategy`. Both fixed. |
| mFACT-He prep | data built 22 Dec | Run M1: the encoder on the 10,000 Natural rows alone. Needs one server run, then scoring. |
| Ablation prep | data built 22 Dec | Runs A1 (generic only), A2 (Hebrew-specific only), A3 (both), 2,416 negatives each, same faithful and Natural rows. Three server runs. |
| Generalization prep | data built 22 Dec | Four leave-one-source-out and five leave-one-family-out train and validation files. Free result now: on the 30 benchmark pairs from the High Court source, which is not in training, the released verifier's AUC is 0.989 (4 articles). |
| Per-family single-error test | **closed 22 Dec** | 1,013 reference summaries with one corrupted claim, 129 held-out articles, 19 families (10 with n ≥ 30). Released verifier at 5% false alarms: 44% [41, 47]; negation 86%; the other 18 families 24%; Hebrew-specific 21% (macro 17%) against 28% (macro 25%) for the other generic families; two claims 55%, three 70%. Paragraph added to the validity appendix. `paper/results/eval/sparse_eval_released.txt`. Not verified by a person. |
| Reviews 3 and 4 | audited 22 Dec | Two new reviews of the revision (both 3/5). Fixed: Figure 6 contradicted the text on the error-type detector's input and length; Figure 2's construct-state example was a lexical substitution; post-training appendix overstated. Reviewer error: Table 4 has commas, not decimal points. New gaps: taxonomy validation by a linguist (46% of construct-state injections are one-word substitutions), LLM judges on the 333 real erroneous summaries. `docs/reviewer_claims_audit.md` §12. |
| Mac GPU smoke test | done 22 Dec | The released configuration does not fit (out of memory). Works with no padding, batch 1 × accumulation 16, maximum length 3,072: about 1 long row or 4.6 short rows per second. Estimates: mFACT-only 40 min, each ablation arm 2.5 h, each sparse-error run 4.5 h. `docs/reviewer_claims_audit.md` §12d. |
| Edit kind per Hebrew-specific family | closed 22 Dec (automatic part) | Construct state is the outlier: 35% unrelated-word substitutions, 29% deletions; the other ten families change one word's form in 73% of cases. Linguist validation still open. `docs/reviewer_claims_audit.md` §12g. |
| Loader bug in the training script | fixed 22 Dec | The first real run (M1) failed: `load_dataset` could not cast `doc_id` (numeric in one file, text in another). The script now reads only premise, hypothesis and label. All 34 train and validation files of the 17 runs checked: load, no empty cells, both labels. The server copy needs this commit. |
| Construct state in the ablation | prepared 22 Dec | A2b = morphological arm without construct state (1,652 negatives vs. 2,416), added before any ablation run as a sensitivity analysis. |
| mFACT-He row (first note) | superseded | M1 training on the Mac: no padding, otherwise released settings (batch 2 x 8, max length 4,096). 625 steps, so the fixed 500-step warmup covers most of training and the kept checkpoint is step 500. Scoring script `paper/results/eval/exp_mfact_he.py`. |
| Ablation experiment folder | prepared 22 Dec | `experiments/verifier_ablation_morph_vs_generic/`: design with three hypotheses fixed in advance, run list (A1-A3 with three seeds, A2b and matched control A1b), launcher, evaluation scripts, result format. Table builder tested on stand-in scores. No model trained. |
| mFACT-He row | **closed 22 Dec** | NeoDictaBERT trained only on the 10,000 translated mFACT pairs (run M1, seed 42, Mac, no padding, 625 steps, checkpoint 500). Benchmark: pooled AUC 0.880 [0.86, 0.90], BAcc 0.779, tau 0.531; Injected AUC 0.547, BAcc 0.536; Natural AUC 0.990, BAcc 0.951. The verifier's own test split: accuracy 0.691. Table 5 row filled; no "pending" result is left in the paper. Limits: one seed; warmup covers 500 of 625 steps. Files: `paper/results/eval/mfact_he_M1.jsonl`, `mfact_he_M1.txt`, `experiments/verifier_retrain_sparse_errors/logs/M1_seed42.*`. |
| Mac training: memory growth | fixed 23 Dec | First ablation run (A2) slowed from 7 to 47 s per step after ten steps (swap 15 GB): the Apple GPU allocator caches a block per input length. The training script now releases the cache after every batch (Apple GPU only). After the fix: steady at about 8 s per 16-row step, about 2 hours per ablation arm. The earlier 48-row smoke tests were too short to show this. |
| Annotation package: unflagged items scored | done 23 Dec | `score_unflagged.py` filled the verifier score for the 72 `newer_unflagged` items. Share below 0.5 / below 0.9945: newer flagged 1.5% / 13.6% (n=66); newer unflagged 6.9% / 16.7% (n=72); older flagged 15.0% / 16.7% (n=60). Medians are 0.9985 in all three groups. No human labels yet, so this is not an accuracy figure. |
| Ablation, seed 42 | running 23 Dec | A2, then A1 and A3, then the evaluation, on the Mac (batch 1 x 16, max length 3,072, no padding). |
| Reviews 5 and 6 | audited 23 Dec | Second round on the 39-page version, both 3.5/5 (up from 3). Resolved in their view: mFACT-He, Figure 6, construct-state example, post-training wording, precision caveat. Fixed now: the paper says what the mFACT-He comparison leaves confounded; Limitations says Hebrew only. Reviewer error again: decimal points in tables. Open: retraining result, human annotation, ablation, representative benchmark, linguist validation, judges on the 333. `docs/reviewer_claims_audit.md` §13. |
| Annotation README stale line | fixed 23 Dec | Now says all 198 items carry a verifier score. |
| Retraining folder: one-command evaluation | done 23 Dec | `experiments/verifier_retrain_sparse_errors/evaluate/run_evaluation.sh` runs every acceptance test on any model folder and writes `results/acceptance_summary.md` (released model beside each run, pass or fail). Scripts `exp_k_sensitivity.py` and `exp_two_sources.py` now accept a model through `VERIFIER_MODEL`; new `exp_acceptance_tests.py` (article dependence, real erroneous summaries) and `real_error_summaries.csv` (265 + 68 texts in one file). The released column reproduces the paper: 0.995 / 0.995, 0.179, 0.556, 0.960, 7.5%, 1.5%. End-to-end run on a model: queued on M1 after the ablation queue. |
| Ablation threshold rests on 118 faithful summaries | fixed 23 Dec | `collect_results.py` now reports AUC per group (threshold-free) beside the flagged rate, and every interval resamples articles and resets the threshold. Rule amended before any ablation model finished: a hypothesis is supported only if the AUC interval excludes zero and the flagged-rate difference has the same sign. Tested on simulated scores. |
| Ablation, first run | **failed 23 Dec, void** | A2 and A1 (seed 42) did not learn the edit: on their own training pairs the original summary and its one-error copy get the same score (AUC 0.500, margin above 0.05 in 0%); the article alone explains 100% of the score variance on held-out rows. Causes: saved model is step 500 of 992 (the end of warm-up), checkpoint chosen on the wrong data, training mix dominated by easy rows, no learning check before the long runs. The differences reported that morning are withdrawn (the measure compared scores across articles). Redesign with a gate test and a paired measure: `experiments/verifier_ablation_morph_vs_generic/README.md`. The server R2 run shares the settings and is at risk. |

| Linguist validation of taxonomy labels; agency reversal not injected | dropped 23 Dec | Removed from the to-do list by the author. Both stay disclosed as limitations in the paper. |
| Retraining and ablation, second design | designed 23 Dec, not run | One to four errors in equal numbers (`thesisdatasets/finetune_datasets/6_verifier_retrain_balanced_errors/`), 3 epochs, warm-up 10%, checkpoint by paired AUC, paired primary measure, one model first with an automatic stage-1 gate. Tested: data builder and leakage checks, training script (4-step run), result tables (simulated). Not validated: that the recipe learns; the small learning tests are still running. |
| Review 7 | audited 23 Dec | 2.5/5 on the same 39-page version. True and open: retraining not reported, no human labels, no reason given for the six families not injected, tables 9-10 in the appendix, appendix length. Reviewer errors: "19-37%" (paper: 19-27%), missing appendix reference on page 6 (it is there), Table 2 columns inverted (they are not). My earlier error corrected: the paper does say "9 labs". `docs/reviewer_claims_audit.md` §14. |
| Agency reversal merged into root-pattern confusion | done in the paper 23 Dec (author approved) | Manual re-read of the 74 real errors labelled as verb-template agency reversal (`paper/results/eval/family_label_recheck_verb_template_agency_reversal.csv`): 20 same-root template changes, 9 other changes of actor, 45 other or weak. The injection rule of root-pattern confusion already includes same-root template changes (active/passive). Paper now: 25 families (16 Hebrew-specific), merged row 151, five families not injected (28 real errors), coverage by label 365 of 422, caveat in Limitations and the table caption that labels are approximate. Workflow figure rebuilt. Not done: other families were labelled the same way and were not re-read; the thesis and the research-lead folders still use the old 26-family names. |
| Family labels of real errors re-read | done 23 Dec; finding is negative | Four most frequent labels, 225 errors, read against the narrow family definitions (agency: by the assistant; the other three: by sub-agents; truncated evidence, no linguist). Fit: root-pattern 23 of 77, agency reversal 20 of 74, construct state 6 of 42, pronoun reference 7 of 32 = 56 of 225. Other real error 78; weak or not shown 91. Files `paper/results/eval/family_label_recheck_*.csv`. Paper: Limitations and table caption now call the counts, the 86% Hebrew-specific share and the coverage figure upper bounds. **New open gap:** RQ1's quantitative claim (how many real errors are Hebrew-specific) is not established; needs a proper re-labelling with full evidence and a second reader. |
| Tables 9-10 in the main text (Review 7) | done 23 Dec | Condensed Table 3 in the RQ3 section (AUC with own / other / no article; one wrong word flagged). To make room, the paired rewrite test and the per-number-of-families sentence moved to the validity appendix. Main text still ends on page 8. |
| 26-family names outside the paper | noted 23 Dec | Thesis chapter 4 and two research-lead READMEs carry a note; code and data keep the 26 names. |
| Gemini error finder on newer models | run 23 Dec; awaits the author's review | 55 summaries judged, 20 findings in 12 summaries; 13 clear and 7 weak by the assistant's reading (`paper/results/eval/finder_20261223_all_findings_review.csv`). The released verifier flags none of the 10 erroneous summaries of the main run. Not in the paper. A larger pass (about 250 summaries) needs API credit. |
| Fine-tuning from the released verifier (gate test 3) | checked 23 Dec; negative | One-error pairs: 40.0% to 42.7% (150 pairs, within noise). Natural erroneous summaries flagged falls from 96.9% to 78.4%; real erroneous summaries flagged from 7.5% to 5.1%. Details in `docs/experiments.md` section 36. |
| mFACT-He rerun | done 23 Dec | 10% warm-up: Injected 0.575, Natural 0.995, pooled 0.897. Tied with MorphEvalHeb on Natural (p = 0.71). **Open:** the main LaTeX still has 0.547 / 0.990 / 0.880 and the claim "above every baseline on each part"; needs the author's approval to change. |
| "We re-read the 225 errors" | open, needs approval | The re-read was done with an LLM, not by a person. The optimized copy says so; the main LaTeX does not. |
| Summary-only signal in the benchmark | measured 23 Dec | n-gram classifier with no article: Injected 0.845, Natural 0.900. Verifier with no article on negatives without number edits or negation: 0.912. `docs/experiments.md` section 37. |
| Benchmark overlap with training | measured 23 Dec | 34 pairs of 6 articles; without them no metric moves by more than 0.003. Clean list: `paper/results/eval/benchmark_clean_uids.csv`. |
| Optimized paper version | drafts only, 23 Dec | Eight passes against reviews 8 to 15, in a copy outside the repo (29 pages, diagnostic framing, multi-label detector and four appendices removed). Scores on it: 2.5 to 3.5. Not adopted as the main file; the author decides. |
| Description of the manual review | open, author to confirm | The optimized copy says one reviewer, no rubric, no second annotator, no record of which findings were reviewed. Reviewers quote it as the main concern. |
| Contrastive training from the base encoder | ready for the server, 23 Dec | `experiments/gpu_queue/6_from_scratch_pairwise_token`: four arms, three seeds, clean data. Pilot from the released verifier: paired measure up, no gain on real errors at a matched false-alarm rate. |
| Joint training as a cause of ignoring the article | ready for the server, 23 Dec | `experiments/gpu_queue/7_single_part_training`: Hebrew-article rows only against the joint model. |
| Headline numbers on clean data, three seeds | ready for the server, 23 Dec | `experiments/gpu_queue/8_released_recipe_clean_seeds`; data in `thesisdatasets/finetune_datasets/7_verifier_released_recipe_clean`. |
| Seen-article count | corrected 23 Dec | 74 real-error articles (128 summaries) in the released training file, not 59 (93). Released verifier: 4.7% flagged on seen, 9.3% on unseen. |
| A model that detects the real errors | ready for the server, 23 Dec | `experiments/gpu_queue/9_train_on_real_errors`: the only experiment that trains on real errors (88 error/correction pairs, five folds by article). Experiments 1 to 8 train on injected errors and are not expected to produce a detector. |
| First result of training on real errors | negative, 24 Dec, one fold on the Mac | Fold 3 (18 unseen pairs): erroneous below its correction by more than 0.05 in 0 of 18; erroneous and corrected summaries flagged equally (33.3%). Five-fold server run still required. |
| From-scratch pairwise training, quarter size | gate failed, 24 Dec | Arm `SPWF` of experiment 6 on the Mac: paired AUC 0.50 after 1,500 steps. |
| Real pairs in the common evaluation | done 23 Dec, late | Every model of experiments 1 to 8 is scored on the 88 real pairs. Pairwise pilot: 5.7% of pairs by more than 0.05, 56.8% by any margin; corrections flagged as often as errors (22.7% and 23.9%). |
| Sentence-level verifier | ready for the server, 23 Dec | `experiments/gpu_queue/10_sentence_level_verifier`; data in `thesisdatasets/finetune_datasets/9_sentence_pairs`. Risk stated: lowest-sentence scoring favours long summaries. |
| Baselines, open judges and a summary-only encoder on the real errors | summary-only encoder done 24 Dec (one seed); baselines and judges ready | `experiments/gpu_queue/11_baselines_on_real_errors`. Without the article: AUC 0.996 on Injected and 0.963 on Natural (benchmark sample), 69.5% on held-out injected pairs (released 65.0%). The Injected part and the paired test are solvable from the summary alone. |
| A Hebrew LLM as the verifier | ready for the server, 23 Dec | `experiments/gpu_queue/12_llm_verifier`: DictaLM 3.0 1.7B with adapters, same pairs and folds as experiment 9. Rehearsed at tiny size only. |
| Human check of the 88 pairs | package and web page ready, 23 Dec; waiting for two annotators | `docs/research_leads/human_annotation_88_pairs`. |
| A metric that transfers to real errors (author's goal: metric paper, not diagnostic) | first positive result 24 Dec, one seed; seeds and folds running | `experiments/gpu_queue/13_source_dependent_sentence_verifier`: sentence with retrieved evidence, four-row training so that the label depends only on the source. Trained on injected errors only: two sources 0.92 (0.72 before; whole-article design 0.56); 47 real errors of declared families: 46% flagged against 25% of their corrections (gap 21 [6, 35]); old verifier 8% and 8%. Sentence level only. |
| Scope of the real-error test | rule set by the author 24 Dec | The metric is judged on real errors of the declared families. Of the 88 real errors, 47 are in scope by the assistant's reading (32 clear factual, 15 Hebrew form errors); 33 are arguable and 8 are typos. Needs the two human annotators. |
| Released multi-label detector as a detector | checked 24 Dec, does not work as released | Flags every sentence (trained on corrupted claims only) and ignores the evidence. To be retrained with supported sentences on the four-row data. |
| Threshold as the cause of the failure on real errors | ruled out 24 Dec | Median score of the 333 real erroneous summaries 0.998, as for faithful ones. |
| Count of real errors | changed 24 Dec: 416 screened, not 525 recorded | "LLM judges recorded 525; 416 remain after screening" (93 not found in a summary, 13 judged no error, 3 garbled). Not human-confirmed; family membership open. `experiments/gpu_queue/13_source_dependent_sentence_verifier/real_test_subsets`. Paper numbers to be updated in v16. |
