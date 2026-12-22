# MorphEvalHeb: full research overview

*Written 2026-12-04 from the repository: `paper/overleaf/latex/acl_latex.tex`, `docs/experiments.md`,
`docs/research_leads/README.md`, `thesis/`, and `paper/guidelines/`. Each number below is the value
recorded in those files, and the source file is named.*

**Contents**
1. One-page summary
2. The research story, step by step
3. Best practices the project follows
4. Every experiment and its result
5. Every figure and table in the paper, explained
6. Gaps between the paper and the thesis (and inside the paper)
7. Recommended next actions

---

## 1. One-page summary

**Problem.** LLMs that summarize Hebrew make factual errors that come from Hebrew morphology:
- a gender flip on a verb;
- a *binyan* change that reverses who acted (חשף → נחשף);
- a broken construct state (*smichut*);
- a one-letter prefix change (ש- → ו-, מ- → ל-).

These errors change the facts but leave almost every token in place. Overlap metrics (ROUGE, BLEU,
BERTScore) can't see them. English NLI, QA and fact-checking metrics don't understand Hebrew.
Translating to English first often erases the error.

**Paper (ACL format): MorphEvalHeb.** A Hebrew-native factuality metric that scores a summary against
its source article. It has three contributions:
1. **A taxonomy** of 26 Hebrew factual-error families, derived from errors in real LLM summaries.
2. **An augmentation pipeline** that injects 20 of these families into faithful MAFAT summaries.
   This gives labeled contrastive data: hard negatives plus faithful rewrites.
3. **NeoDictaBERT classifiers.** A binary verifier, whose probability is the MorphEvalHeb score, and
   a multi-label detector that names the error families.

On a 4,024-pair benchmark, MorphEvalHeb reaches **AUC 0.992**. Jev, an unpublished commercial model,
reaches 0.963. Every peer-reviewed baseline is at or below **0.68**.

**Thesis.** The long-form version of the paper, with research the ACL page limit can't hold:
- a re-check of whether *current* models still make these errors (they do, at about 1–4%);
- what MorphEvalHeb uses internally to decide (probing, erasure, patching);
- a key **negative**: one wrong word in an otherwise faithful summary is almost never caught, by any
  metric;
- a separate thread that diagnoses **why** generator LLMs make these errors (causal tracing on 11
  real cases) and tests **repairs** (steering, DoLa, specific prompts).

**State of the work.** The paper draft is complete except for a few pending baselines. The thesis
has not been drafted: only the template instructions are in the repo. All thesis material currently
lives in `docs/experiments.md`, `docs/research_leads/` and `thesis/research/`.

---

## 2. The research story, step by step

```
(1) Find real errors      →  (2) Build taxonomy     →  (3) Inject errors       →  (4) Train classifiers
    ~300 LLM summaries         26 families, three       20 families on MAFAT       NeoDictaBERT binary
    flagged by LLMs,           criteria, checked by     references, plus           and multi-label
    verified by a native       a linguist               faithful rewrites
    speaker
          ↓
(5) Meta-evaluate         →  (6) Stress-test         →  (7) Look inside         →  (8) Why do generators
    4,024 pairs,               edit size, rewrites,      MorphEvalHeb: probes,      err? Causal tracing
    about 15 baselines,        multi-source claims,      erasure, patching →        on 11 real cases →
    bootstrap CIs,             translation, current      "knows but doesn't use";   repair (steering,
    Holm correction            models                    misses single errors       DoLa, prompting)
```

Steps 1–6 are the **paper**. Steps 7–8 and the extended parts of 6 are **thesis material**; some of
it is already in the paper's appendices.

### 2.1 How the pipeline works (`summary_augmentation/correctness_errors_augmentation_v2.py`)
1. **Decompose** the reference summary *S* into sentence-level claims c₁…cₙ.
2. **Propose edits** for each claim. Each family uses one of three methods:
   - **LLM:** 11 Hebrew families plus negation, measurement unit, event and date. An LLM marks the
     spans where a family applies and rewrites them with few-shot prompts for that family. Gemini
     handles root-pattern, idiom, connective, directional-preposition and construct-state; GPT handles
     the rest.
   - **NER:** person, location, organization and title. DictaBERT-NER finds an entity and swaps in a
     different entity of the same type from the article. Near-identical candidates are avoided
     (normalized Levenshtein ≥ 0.57).
   - **Rule:** numbers are doubled.
3. **Combine.** With T candidate edits, use m = max(1, ⌊0.9·T⌋) of them, over up to 20,000
   allocations. At most one edit per family per claim, and a negation never shares a claim with
   another edit.
4. **Diversity filter.** Overlap is the larger of the word-unigram and word-bigram Jaccard. The
   threshold starts at 0.85 and rises by 0.0013·|E|^0.75 with each candidate. Up to 51 candidates are
   checked and up to 7 negatives are kept.
5. **Positives.** GPT produces a back-translation through English and a paraphrase. Both must keep
   every entity, number, negation, connective, gender, tense and construct-state relation.
6. **Labels.** References and their rewrites are faithful. Injected variants are unfaithful and carry
   their set of injected families.

### 2.2 The models (`models_finetune/`)
All models fine-tune `dicta-il/neodictabert` (363M parameters) with AdamW at learning rate 2e-5.

| Model | Input | Output | Training |
|---|---|---|---|
| Binary verifier | article + summary (≤ 4,096 tokens) | P(faithful) = **MorphEvalHeb score** | cross-entropy, 1 epoch, batch 16, about 3 hours on an RTX 6000 Ada |
| Multi-label, Setup 1 | article + summary (4,096) | one sigmoid per family, threshold 0.5 | positive-weighted BCE + rare-family oversampling, 2 epochs |
| Multi-label, Setup 2 | article + one claim (3,072) | same | 2 epochs |
| Multi-label, Setup 3 | claim + top-k retrieved evidence (512) | same | 1 epoch |

### 2.3 The benchmark (`combined.csv`, n = 4,024)
- **Injected (MAFAT-Aug):** 1,889 pairs from 303 long native-Hebrew articles (median 1,034 words;
  summaries median 142 words). Five sources: Israel Hayom, Wikipedia, Weizmann, Knesset, High Court.
- **Natural (mFACT-He):** 2,135 pairs. This is mFACT translated to Hebrew. Its errors occur naturally,
  but its labels come from English metrics and its summaries are short (about 16 words).

---

## 3. Best practices the project follows

### 3.1 Evaluation and statistics
| Practice | Where it is applied |
|---|---|
| **ROC AUC and balanced accuracy as the primary statistics, Kendall τ_b secondary.** τ_b handles ties, which matters because the labels are binary. | §6.3 protocol (Deutsch et al. 2023; Honovich et al. 2022) |
| **Thresholds tuned out of sample**, with 5-fold article-grouped CV for every metric | balanced-accuracy column |
| **Bootstrap over articles** (B = 1,000): all summaries of an article stay together | every CI |
| **Paired bootstrap + Holm–Bonferroni** for "ours > baseline" | Table 4 caption |
| **Trivial baseline row** (majority class = 0.5) | Table 4 |
| **Report each benchmark part separately** (Injected vs. Natural), not only the pooled number | Table 4; it also explained a Simpson's paradox (Exp. 14) |
| **Controls in every causal test**: norm-matched random vectors for steering and erasure, zero-context baselines for bias, a faithful-rewrite control for detection | Exps. 13, 20, research leads |
| **Wilson intervals** for small proportions | Fig. multisource |
| **Check calibration and selective prediction**, not only discrimination | Exps. 4, 7 |
| **Correct for multiple comparisons** before claiming a correlation | Exp. 10, follow-up 2 (11 metrics) |

### 3.2 Experiments and data
- **Recording policy** (binding from 2026-11-14): every experiment goes into `docs/experiments.md`
  with its raw data and script paths, including negative results. A claim whose script wasn't saved
  was **retracted** (Exp. 17, the "impossible year").
- **Independent verification of results from a parallel session**: numbers are re-derived from the
  raw CSVs, not copied from a summary (Exps. 13, 15, 17).
- **Smoke test before scaling**: n = 10, read by hand, then 100 → 1,000 → full (FineSurE, Jev, the
  current-model runs).
- **Calibrate LLM judges with real confirmed positives.** An uncalibrated judge said "the taxonomy
  barely fires". With 3 real anchors it re-found a known severity-5 case (Exp. 18).
- **Adversarial second judging pass.** Re-judging "zero findings" rounds with "look harder, report
  borderline cases" turned up a missed real error. Earlier, re-verifying the 72-finding list cut it
  to 16 confirmed (29%).
- **Match the generation prompt to the target corpus.** MAFAT summaries compress the article to about
  16.7% of its length (~172 words). A verbose prompt produced about 6× more errors than a
  length-matched one (Exp. 19).
- **Fresh held-out article pools**: articles never used before, sampled with a fixed seed so every
  model sees the same ones.
- **Data-quality checks**: truncated, empty and mixed-script outputs were found and either fixed with
  backups or documented.
- **Mandatory gate + English-contrast test** for every candidate error
  (`docs/error_finder_instructions_for_hebrew_llm.md`): an error counts only if a reader would believe
  something different, and only if the mechanism is tied to Hebrew.
- **Minimal pairs and token-ID splicing**: change exactly one thing to isolate a cause.

### 3.3 Paper writing (`paper/guidelines/paper_writing_guidelines.md`, rules #P001–#P033 from 18 reference papers)
Key rules:
- Title in the form "Name: subtitle".
- Abstract of 150–210 words in a fixed order.
- Name the English-only gap.
- Teaser on page 1–2.
- Argue "why Hebrew breaks standard metrics" before the method.
- An error catalogue table.
- Train/test splits grouped by source document.
- Confront the translation confound explicitly.
- Every baseline listed in Setup appears in the results table.
- Self-contained captions.
- Hebrew examples with script, transliteration, gloss and translation.
- Ablations that change one factor at a time.
- Per-family breakdowns.
- A concrete Limitations section.
- Confident headline claims with hedged explanations.
- Cite what a paper actually says.

**Project conventions from memory:**
- All error families have equal severity. No severity charts or severity text in the paper; the
  authors rank errors manually.
- Local models run through HF transformers in `~/.cache/morphevalheb_env`, not ollama.

---

## 4. Every experiment and its result

### 4.1 Main results (in the paper)
| Experiment | Result |
|---|---|
| **Meta-evaluation**, n = 4,024 | MorphEvalHeb AUC **0.992** [0.987–0.996], BAcc 0.969, τ_b 0.689. Injected 0.995 and Natural 0.995. |
| Strongest baselines | Jev 0.963 · ENFS 0.677 · FineSurE 0.614 · SummaC-ZS 0.589 · FactCG 0.562 · zero-shot GPT-4o-mini judge τ 0.599 |
| Surface and embedding metrics | AUC 0.43–0.55. Several fall below 0.5 because faithful rewrites change more tokens than corruptions do. |
| **Binary verifier on its own test split** (2,918 pairs) | Accuracy 96.6%, BAcc 96.7, AUC 0.990 |
| **Multi-label, Setup 3** (41,650 pairs) | micro-F1 0.787 (P 0.674 / R 0.945). Measures error *typing*, since the model sees the original claim. |
| **Calibration** (Exp. 4) | Brier 0.028, ECE 0.026. 93% of predictions fall outside [0.01, 0.99]. |
| **Selective prediction** (Exp. 7) | Abstaining within ±0.1 flags 10 pairs (0.25%). Accuracy on those is 30% vs. 96.9% overall. |
| **Edit size** (Exp. 13) | At ≥ 0.98 similarity (~7 words changed), MorphEvalHeb catches 99.5%. FactCG 63%, ENFS 58%, BERTScore 44%. |
| **Rewrite vs. corruption** (Exp. 13) | MorphEvalHeb ranks the corruption below the faithful rewrite **100%** of the time. ROUGE-2 0.50, BLEU 0.42. |
| **Multi-source claims** | 56–59% of summary sentences need two or more article sentences. On those, SummaC false-alarms 81% vs. 43% for single-source; MorphEvalHeb 4% vs. 4%. Restricting to retrieved evidence raises MorphEvalHeb's multi-source false alarms to 42%. |
| **Error localization** (Exp. 12, n = 171) | The word with the largest \|grad×input\| is the edited word 73.1% of the time (chance 11.5%), AUC 0.724. Trained with no span labels. |
| **FactCG mechanism** (Exp. 9) | 4.30 subwords per Hebrew word, UNK 0.001%. It runs on Hebrew but has no Hebrew vocabulary. |
| **Opposite asymmetries** | FactCG: Natural 0.893 / Injected 0.534. FineSurE: Injected 0.970 / Natural 0.536. |
| **Translate-then-check** (Exp. 17, n = 250) | FactCG: 0.58 on Hebrew → 0.80–0.81 after MT (Haiku 4.5 / Nova Micro). MorphEvalHeb 0.99. |
| **Translation erasure** (Exps. 15, 17) | Negation is lost in 19–27% of cases (whole-document MT) and 37% (sentence-by-sentence MT). Morpho-syntactic families are erased 2–3× more often than entity families. |
| **ENFS appendix** (Exp. 5) | Entities fragment *less* (1.00 vs. 1.24 subwords/word). Stripping prefixes doesn't help (AUC 0.660). |
| **Representation geometry** (thesis pilot) | 27 pairs, 7 families, DictaLM-3.0. Error directions are more similar within a family than between families (permutation p = 0.0021). A same-topic confound was ruled out. |
| **Jev** | Full benchmark for $0.62. AUC 0.963. A truncation test passed. Detection at 5% false alarms: Injected 95%, Natural 70%. |
| **Current models** | Qwen3.8 Flash 6/149 (4.0%), DeepSeek V4 Pro 4/248 (1.6%). Confirmed errors from 14 models across 9 labs. |

### 4.2 Negative, null and caveat results (in `docs/experiments.md`; mostly **not** in the paper)
| # | Experiment | Result | Status |
|---|---|---|---|
| 1 | MorphEvalHeb + ENFS fusion | Lowers AUC to 0.92 / 0.87 | rejected |
| 2 | Subword fragmentation vs. classifier error | r = 0.02, null | rejected |
| 3 | Binary + multi-label ensemble | 0.995 → 0.976, worse | one sentence recommended |
| 6 | Error rate by family group | Single-group negatives err 10–14% vs. 3% for mixed; n too small | not added |
| **10 / 31** | **Detection of real LLM errors** (333 summaries with confirmed errors, 15 models, 525 findings) | **Flags only 7.5%** (older five models 24/265 = 9.1%; ten newer models 1/68 = 1.5%). No metric tracks real errors either (11 metrics, Holm-corrected). | Limitation; not in the paper as a number |
| 11 | Contrastive-embedding probe | A frozen-embedding probe already gives AUC 0.983, so a contrastive retrain isn't needed | thesis (t-SNE figure) |
| 14 | ROUGE-1 / BERTScore sign flip | Simpson's paradox between the two parts, not a bug | resolved |
| 16 | Label-fidelity audit | An independent lexical check confirms 84.8% of injected labels (lower bound) | one sentence recommended |
| 17 | "Translator repairs impossible years from world knowledge" | Not reproducible → retracted. Redone (17b): translators "fix" the leading digit into a *different* fake year and recover the true year in only 0–10% of cases. | appendix sentence possible |
| 18 | DictaLM-3 vs. older models | 1/69 vs. 2/69. The first judge pass was miscalibrated and then fixed. | thesis methods lesson |
| 19 | Prompt-style sensitivity | Long-form prompt 5.2% vs. restricted 0.8%. The 72 findings re-verified to 16. New 50-article pool: 3/250. All 3 were Knesset articles, suggesting the rate depends on text register. | thesis |
| 20 | What MorphEvalHeb uses inside | It decides in layers ~10–16 along **one shared "unfaithful" direction**. Erasing that direction drops detection to chance. Negation and number have small type-specific parts; agreement has none. | thesis; `fig_erasure` is made but not used |
| **21** | **Single-error sensitivity** | **One wrong word is caught 4–12% of the time.** Construct state 0/15, prefix 0/23, pronoun 0/83. A morphology "attacker" makes single-word edits that go undetected 94–99% of the time. MorphEvalHeb encodes the change but its decision doesn't use it. FactCG 6%, SummaC 6%, Jev 15%: no metric handles single errors. A token-max probe fix gets to 22%. | thesis; `fig_single_error` and `fig_probe_patching` are made but not used |
| 22 | FineSurE | Injected 0.970 / Natural 0.536 | **in the paper** |

### 4.3 Why do generators err? Causal diagnosis and repair (`docs/research_leads/`, thesis only)
The plan: first diagnose (causal tracing → content isolation → token-ID splicing), then repair a
diagnosed cause with a matching fix.

| Case | Error family (erring model) | Diagnosis |
|---|---|---|
| 1 | negation deletion (DictaLM-3) | partly explained |
| 2 | gender/number agreement (Qwen3-8B) | nearly fully explained for one article; **does not generalize** to 4 more |
| 3 | root-pattern confusion (GPT-3.5) | clean negative on proxy models. GPT-3.5's tokenizer splits the *correct* root more than the wrong one, so it is a tokenizer candidate. |
| 4 | construct-state simplification | a real frequency prior toward generic subjects; can't be checked on GPT-3.5 without an API key |
| 5 | noun gender swap | cleanest negative |
| 6 | homographic gender | a context-free bias that context overrides. Two different causes in two models: GLM's tokenizer handles ם badly; Qwen3-14B shows a frequency bias. |
| 7 | binyan agency reversal (חשף → נחשף) | negative, with a mid-network wobble |
| 8 | connective ש-→ו- (DictaLM-3, the real erring model) | strongest vulnerability: margin of +0.29 log-prob |
| 9 | evidentiality collapse (Ministral-3) | negative on the trimmed article; **under the full 9-story article the preference reverses to the error** (+2.56 → −11.40). A compression/attention cause, measured and reproduced. |
| 10 | specificity shift (DictaLM-2, the real erring model) | positive: article context flips the model to the error |
| 11 | directional preposition מ/ל (Qwen3.8-Flash) | clean negative; two partial leads (a fused clitic in tokenization; the model's own inserted "בעתיד" shifts it toward the error) |

**Repairs tested:**
- **Activation steering** against the error direction: 75% of held-out gender errors repaired vs. 55%
  baseline and 55% random. Worked for gender; **failed** on case 8.
- **DoLa contrastive decoding**: fixed cases 1 and 2; **made case 8 worse** (+0.29 → −1.12).
- **Prompting**: a vague "watch the gender" does nothing. Naming the subject and the correct form
  works best, but in free generation the model avoids the verb rather than fixing it.

**Conclusion:** no universal cause, and no universal repair. Both have to match the category. The
general contribution is the diagnostic method itself.

---

## 5. Every figure and table in the paper, explained

| # | Figure or table | What it shows | How to read it / why it is there |
|---|---|---|---|
| T1 | **Cross-model examples** (6 models) | One verified real error per model, in Hebrew with translation; the changed span is underlined | Motivation: these errors are real, current, and appear across labs and years (2023–2026). The full version (13 models) is the last appendix table. |
| F1 | **LLM error analysis** (`llm_error_analysis_hebrew.png`) | The first error study: error type, the Hebrew feature behind it, source vs. summary evidence, and the model | Where the taxonomy came from (guideline #P009). ⚠ An old PNG; a vector `fig1_llm_error_analysis.pdf` is ready but not swapped in. |
| F2 | **Taxonomy cards** (`fig2_error_taxonomy_examples.pdf`) | 8 of the 26 families: the rule, a faithful claim (blue), the corrupted claim (orange), a gloss | Makes each family concrete. ⚠ It shows 3 families that the pipeline doesn't use. |
| F3 | **Augmentation pipeline** (`dataset_creation.png`) | Steps 1–5: decompose → map claims to families (LLM + NER) → transform → combine and filter → positives | Overview of the method. ⚠ An old PNG; it implies a grammar-check step the code never calls. `fig3_augmentation_pipeline.pdf` is ready. |
| Alg. 1 | **Negative generation + diversity filter** | Pseudocode for m = ⌊ρT⌋, allocations, the threshold that rises with each candidate, and the fallback | Makes the method reproducible. The `% CHECK` notes match the code (cap of 51, the cumulative threshold, the fallback). |
| F4 | **Model setups** (`fig4_model_setups.pdf`) | The binary verifier and the 3 multi-label input sizes | The binary verifier gives the score; the multi-label models give a diagnosis. |
| T2 | **Main results** (Kendall τ) | τ for every metric: the original run and the re-run with CIs | The headline ranking. "Pending" rows: zero-shot judge, mFACT, G-EVAL, QAFactEval. |
| F5 | **Baseline comparison** (`fig_baseline_comparison.pdf`) | AUC per metric, sorted, with 95% CIs; MorphEvalHeb highlighted | The main visual result: 0.992 vs. Jev 0.963 vs. peer-reviewed ≤ 0.68 |
| F6 | **Multi-source claims** (`fig_multisource.pdf`) | (a) false alarms on faithful single- vs. multi-source sentences; (b) how often the true evidence sentence ranks first | SummaC (best single sentence) breaks on fused claims, and retrieval misses evidence for *contradicted* claims. This is the argument for reading the full article. |
| F7 | **Attribution example** (`fig5_attribution_example.pdf`) | A real corrupted summary; the two words with the largest \|grad×input\| are the two injected negations | Visual evidence that the model looks at the right place without span supervision |
| T3 (app.) | **Full results** | AUC, BAcc and τ_b for all / Injected / Natural, grouped by metric family | The complete numbers; shows the FactCG and FineSurE asymmetries |
| T4 (app.) | **Translate-then-check** | FactCG on Hebrew vs. after Haiku / Nova MT vs. MorphEvalHeb | MT helps an English checker (0.58 → 0.80), but it stays well below 0.99, especially on native Hebrew text |
| F8 (app.) | **Representation geometry** (`fig_repr_geometry_pilot.png`) | (a) probe accuracy per layer; (b) cosine within vs. between families per layer; (c) PCA at layer 24 | Families have their own directions, so the taxonomy reflects real structure inside the model (pilot) |
| F9 (app.) | **Confound robustness** (`fig_confound_robustness.png`) | (a) what is being compared (shift vectors, not topics); (b) same-topic pairs are *not* the most similar | Rules out "it's just topic similarity" |
| T5 (app.) | **Full cross-model catalog** | 13 models, one verified error each | Proof of existence across 9 labs; the full 503-finding catalog is released |

**Generated but not used in the paper** (`paper/overleaf/figures/`): `fig_erasure`,
`fig_probe_patching`, `fig_single_error`, `fig_llm_detected_errors`, `hebrew_error_taxonomy.png`.
**Thesis-only**: `contrastive_embedding_tsne.png`, `real_error_severity_tracking.png` (this one stays
out of the paper under the no-severity rule).

---

## 6. Gaps between the paper and the thesis (and inside the paper)

### 6.1 Structural gap: the thesis hasn't been written
- `thesis/` holds only the template instructions, 3 thesis-facing research notes and 2 figures.
- `main.tex`, the metadata and the chapter files haven't been pulled from Overleaf.
- The paper is about 90% drafted.
- All thesis content lives in logs: `docs/experiments.md` (22 experiments),
  `docs/research_leads/README.md` (about 1,250 lines) and `thesis/research/`.

### 6.2 Content that belongs to the thesis and is missing from the paper (by design)
| Thesis material | Why it isn't in the paper |
|---|---|
| Causal diagnosis of 11 cases and repairs (steering, DoLa, prompting) | A different research question (why *generators* err) and no universal result; too long for ACL |
| What MorphEvalHeb uses inside (Exp. 20: shared direction, erasure) | Partial (4 rule-defined types, one model) |
| Prompt-style sensitivity and register dependence (Exp. 19) | Rates are unstable and depend on the prompt |
| Judge-calibration and adversarial re-judging lessons (Exp. 18) | Methods lessons |
| Contrastive t-SNE, real-error tracking | Explicitly thesis-only |
| Literature survey (68 papers on interpretability, tokenization, Hebrew) | Beyond the related-work budget |
| The Jev blog post (in progress, uncommitted) | A separate outlet |

### 6.3 ⚠ Gaps where the paper contradicts or omits the thesis evidence (the important ones)
1. **Single-error sensitivity.** The paper's Limitations say "detection stays high for single-error
   negatives", and the Analysis says 93% of *single-family* negatives are flagged. But Exp. 21 shows
   **one wrong word is flagged only 4–12%** of the time. A single-family negative still contains many
   edited sentences, so the paper's claim is technically about something else, but a reviewer will
   read it as single-error detection.
   **Fix:** state the one-wrong-word result in Limitations. Every metric fails it (FactCG 6%, SummaC
   6%, Jev 15%), which makes it a finding about the whole field. `fig_single_error` is already made.
2. **Real-error detection: 8%** (Exp. 10, 31). Only 7.5% of 333 real LLM summaries with confirmed errors, from all 15 models, are flagged (9.1% of 265 from the five older models; 1.5% of 68 from the ten newer models; errors flagged by frontier LLM judges and reviewed manually by the author). They are
   flagged. The paper says only that "injected errors need not match real ones". The number isn't
   given, and it is the strongest evidence for the synthetic-to-real gap.
3. **No human labels.** The paper's "future work" and the thesis's "planned human-labeled test set of
   real LLM summaries" are both still open. Exps. 10, 18, 19 and 21 all suggest real-world
   performance is far below 0.99.
4. **Benchmark overlap.** The verifier was trained on train splits of the same Injected and Natural
   parts. Table 1 (`combined.csv`) shares 8 pairs with the binary test split. Confirm that
   `combined.csv` wasn't in training.
5. **Natural part = translated mFACT** (53% of the benchmark), while the paper argues translation is
   unreliable (#P012). Reporting the two parts separately exists; keep it prominent.

### 6.4 Gaps inside the paper (from `paper/README.md`)
- **Pending:**
  - QAFactEval (on hold until the author decides);
  - τ_b/AUC re-runs for the zero-shot judge, mFACT-He and G-EVAL;
  - multi-label Setups 1 and 2 test results;
  - Setup 3 per-family F1 (empty `ground_truth_error_types`).
- **Code vs. paper:** grammar verification is described, or implied by Fig. 3, but never called.
  The model versions (Gemini 2.5 Pro, GPT-4.1) need confirming.
- **Figures:** swap F1 and F3 to their vector PDFs. Fix F2, which shows 3 families that aren't used.
- **Recommended one-liners not yet added:**
  - naive ensembling doesn't help (Exp. 3);
  - label fidelity 84.8% (Exp. 16);
  - the contrastive retrain isn't needed (Exp. 11);
  - the Simpson's-paradox footnote (Exp. 14);
  - the impossible-year "laundering" sentence (Exp. 17b).
- **Taxonomy coverage:** 20 of 26 families are used. Most thesis causal cases use families that *are*
  operationalized, but cases 9 and 10 (evidentiality, specificity shift) also need checking against
  the generation list.
- **Single LLM-judge backbone** (GPT-4o-mini) for G-EVAL, the zero-shot judge and FineSurE.

### 6.5 Positioning gap
- The **paper** claims: a Hebrew-native metric works (AUC 0.992) where others fail.
- The **thesis evidence** adds: it works on multi-error summaries; it and every other metric miss
  single subtle errors and most real errors. Its decision runs along one shared direction that
  ignores morphology it *does* encode. The generator errors have per-category causes and repairs.

The thesis can tell a more honest and more interesting story: a strong benchmark result, a precise
account of its limits, and the mechanism behind those limits.

---

## 7. Recommended next actions
1. **Paper:**
   - add the one-wrong-word result and the 9% real-error figure to Limitations, and reword "detection
     stays high for single-error negatives";
   - finish the pending baselines;
   - swap the figures;
   - add the one-liners from §6.4.
2. **Human evaluation:** a small native-speaker-labeled set of real LLM summaries. This is the main
   missing piece for both the paper and the thesis.
3. **Model fix (thesis):** fine-tune on single-error negatives (Exp. 21 open item d) and report the
   curve of detection vs. number of errors (1, 2, 4, 8).
4. **Thesis:** pull the template from Overleaf. A suggested chapter outline:
   1. Introduction and Hebrew background
   2. Related work (the 68-paper survey)
   3. Taxonomy
   4. Pipeline
   5. MorphEvalHeb and meta-evaluation (the paper)
   6. Stress tests and limits (Exps. 10, 13, 17, 21)
   7. Inside the metric (Exp. 20)
   8. Do current models still err? (Exps. 18–19, current-model check)
   9. Why generators err: diagnosis and repair (11 cases)
   10. Conclusion

   Appendices: Jev, representation geometry, the full catalog.
