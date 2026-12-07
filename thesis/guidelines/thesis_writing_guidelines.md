# MorphEvalHeb thesis writing guidelines

*Written 2026-12-04. Rules are numbered #T001–#T030 so drafts, reviews and commits can cite them.*

**Where these rules come from**
1. **Structure:** `thesis/Example_thesis.pdf`, a finished MSc thesis (Ben-Gurion University, Computer
   Science, 91 pages) built from the same Overleaf template. It is another student's work. Use it as a model
   of layout and chapter order only; never reuse its text.
2. **Writing and evaluation rules:** `paper/guidelines/paper_writing_guidelines.md` (#P001–#P033, drawn from
   18 reference papers). §3 below lists which of them carry over to the thesis and how they change.
3. **This project's own practices:** `thesis/README.md` (source-of-truth rules), the recording policy and
   lessons in `docs/experiments.md`, and the conventions in this repository.

**Not covered here.** The university's formal submission rules (page limits, abstract length, citation
style, binding, submission dates) come from the department's guidelines and the advisor. Check them before
the final layout and record them in §0.

**Contents**
0. Formal requirements (to fill in)
1. Thesis vs. paper: what changes
2. Structure and chapter map
3. Rules carried over from the paper guide
4. Thesis-specific rules (#T001–#T030)
5. Terminology sheet
6. Pre-submission checklist

---

## 0. Formal requirements (to fill in from the department)

| Item | Value | Source |
|---|---|---|
| Page limit (main text / total) | ? | department guidelines |
| Abstract length, English and Hebrew | ? | |
| Citation style (the example uses numbered `[44]`) | ? | |
| Language of the main text | English (as in the example) | example thesis |
| Hebrew parts required | Hebrew title, abstract, table of contents, cover and signature pages | example thesis |
| Submission month (`thesis_metadata.tex`) | ? | |
| Advisors (`thesis_metadata.tex`) | ? | |

For scale only: the example has 43 pages of main text, 22 pages of appendices and 8 pages of bibliography.

---

## 1. Thesis vs. paper: what changes

| | ACL paper (`paper/`) | Thesis (`thesis/`) |
|---|---|---|
| Length | 8 pages + appendices | about 50–90 pages; no hard limit (see §0) |
| Reader | reviewers who know the field | an examining committee that may not know Hebrew morphology or factuality metrics |
| Background | one paragraph | a full **Preliminaries** chapter |
| Related work | short, bold run-in topic heads (#P007) | a full chapter with one section per topic, ending in a research-gap section |
| Research questions | implicit, or one sentence | **explicit RQ1–RQn**, each answered in a named section |
| Negative results | mostly left out | **kept**, as evidence of what was tried and why it failed |
| Method detail | compressed | complete enough to reproduce: prompts, hyperparameters, data builders |
| Exploratory work | appendix or omitted | its own chapters (Chapters 7–9 below) |
| Voice | "we" | "we" is still fine and matches the paper; keep one voice throughout |

The thesis is not a longer copy of the paper. It tells the full story, including the limits the paper only
mentions in its Limitations section.

---

## 2. Structure and chapter map

The order follows the example thesis. Each chapter lists its sources, so nothing is recomputed (#T002).

### Front matter (template `Main_pages/`)
- Cover page (English) and cover with signature lines; titles from `thesis_metadata.tex`.
- **Abstract (English):** problem, gap, method, headline numbers, contributions. See #T020.
- Acknowledgements.
- Table of contents, list of figures, list of tables (generated).

### Chapter 1: Introduction
| Section | Content | Sources |
|---|---|---|
| 1.1 Motivation | Factuality is the hardest summary property to evaluate; LLM agents summarize as an intermediate step | paper §1 |
| 1.2 Why Hebrew breaks standard metrics | Morphology overview and the "because" → "so that" example (ROUGE-1 ≈ 0.94) | paper §1, #P006 |
| 1.3 Errors in real LLM summaries | 14 models, 9 labs, 2023–2026 | paper Table 1, `thesis/research/current_model_check.md` |
| 1.4 Research questions | RQ1–RQ6 (below) | |
| 1.5 Key results | One sentence per RQ with its headline number | |
| 1.6 Contributions | Numbered, each pointing to its chapter | paper §1 contribution list |
| 1.7 Thesis organization | One line per chapter | |

**Proposed research questions** (adjust with the advisor):
- **RQ1.** Which factual errors do LLMs make in Hebrew summaries, and which come from Hebrew morphology? → Ch. 4
- **RQ2.** Can morphology-aware error injection produce training data for a Hebrew factuality metric? → Ch. 5
- **RQ3.** How well does a Hebrew-native classifier detect unfaithful summaries compared with existing
  metrics and LLM judges? → Ch. 6
- **RQ4.** Where does it fail: single errors, real LLM errors, edit size, multi-source claims, translation?
  → Ch. 7
- **RQ5.** What does the classifier use internally to decide? → Ch. 8
- **RQ6.** Why do generator LLMs make these errors, and can the cause be repaired? → Ch. 9

### Chapter 2: Preliminaries
Explain these for a committee member who isn't an NLP-for-Hebrew specialist:
- **Hebrew morphology:** roots and templates (*binyanim*, *mishkalim*), agreement (gender, number,
  person), proclitics (ו/ב/ל/מ/ש/ה), possessive suffixes, the construct state (*smichut*), and the
  ambiguity of unvoweled text. Give one glossed example each (#T013).
- **Summarization and factual consistency:** faithfulness vs. factuality, intrinsic vs. extrinsic errors.
- **Encoders and cross-encoders:** NeoDictaBERT, the `[CLS]` head, sequence-pair input.
- **NLI formulation:** premise/hypothesis, entailment/contradiction.
- **Evaluation statistics:** ROC AUC, balanced accuracy, Kendall τ_b with ties, bootstrap over articles,
  paired bootstrap, Holm–Bonferroni.
- **Interpretability tools** used in Chapters 8–9: linear probes, activation patching, logit lens, causal
  tracing, activation steering, DoLa.

### Chapter 3: Related Work
One section per topic, each ending in one gap sentence (#P007, #P032):
- 3.1 Factual-consistency metrics (overlap, NLI, QA, trained checkers, LLM judges)
- 3.2 Synthetic error injection and error taxonomies
- 3.3 Evaluation beyond English, and the translation problem
- 3.4 Hebrew NLP resources and benchmarks
- 3.5 Interpretability of factuality and hallucination
- 3.6 Tokenization and morphology
- **3.7 Summary of the research gap:** a table of prior work × properties (Hebrew-native, morphology-aware,
  source-grounded, long documents, error typing)

Sources: paper §2; the 68-paper survey in `docs/research_leads/README.md` Part 4; `docs/parsed_papers/`.

### Chapter 4: Hebrew Correctness-Error Taxonomy (RQ1)
- 4.1 The error-collection study: about 300 summaries, LLM flagging, native-speaker verification.
- 4.2 Criteria (morphological dependency, syntactic uniqueness, morphological ambiguity) and the linguist
  review.
- 4.3 The 26 families, each with a definition and one glossed example. The full catalogue table goes here,
  not in the appendix.
- 4.4 Which 20 families are implemented and why 6 are not.
- 4.5 Persistence in current models (Qwen3.8 Flash 4.0%, DeepSeek V4 Pro 1.6%; the 3/250 held-out pool).

Sources: paper §3, `summary_augmentation/utils.py`, `docs/experiments.md` Exps. 18–19,
`thesis/research/current_model_check.md`.
**Conventions:** all families have equal severity. Don't rank families by severity in text or charts; the
authors rank manually (project convention).

### Chapter 5: Data Augmentation Pipeline (RQ2)
- 5.1 Source corpus (MAFAT: five sources, gold vs. silver references).
- 5.2 Claim decomposition.
- 5.3 The three edit mechanisms: LLM rewriting, NER swaps, number rule.
- 5.4 Combination and the diversity filter: the full Algorithm 1 and its equations, with the code's actual
  constants (#T009).
- 5.5 Faithful positives: back-translation and paraphrase.
- 5.6 Label quality: the label-fidelity audit (84.8%, lower bound, Exp. 16) and known limits.
- 5.7 Dataset statistics table (#P010).

Sources: paper §4, `summary_augmentation/correctness_errors_augmentation_v2.py`, `config.py`.

### Chapter 6: MorphEvalHeb and Meta-Evaluation (RQ3)
- 6.1 Classifiers. The binary verifier and multi-label Setups 1–3, with every hyperparameter. Describe
  Setup 3 truthfully as claim-to-claim (#T010).
- 6.2 Benchmark: the Injected and Natural parts, and the train/test split by article.
- 6.3 Baselines, grouped by family.
- 6.4 Evaluation protocol (#P013, #P014, #P017).
- 6.5 Main results: the full table, with a trivial baseline row (#P016).
- 6.6 Calibration and selective prediction (Exps. 4, 7).
- 6.7 Ablations and rejected alternatives: the ENFS fusion (Exp. 1), the two-classifier ensemble (Exp. 3),
  contrastive training (Exp. 11), and full vs. head-only fine-tuning if it is run (#T011).

Sources: paper §§5–7 and Table 3, `docs/finetune_setups_explained.md`, `paper/results/`.

### Chapter 7: Stress Tests and Limits (RQ4)
- 7.1 Detection vs. edit size, and corruption vs. faithful rewrite (Exp. 13).
- 7.2 Multi-source claims and evidence retrieval.
- 7.3 Translate-then-check and translation erasure (Exps. 15, 17, 17b).
- 7.4 **One wrong word:** 4–12% detection, and every metric fails (Exp. 21 and its baselines).
- 7.5 **Real LLM errors:** 9.1% flagged out of 265 (Exp. 10).
- 7.6 FactCG and FineSurE fail on opposite parts of the benchmark (Exps. 8, 22); the Simpson's-paradox note
  (Exp. 14).
- 7.7 Jev, a decision-model judge (`thesis/research/jev_judge_pilot.md`).

This chapter is where the thesis is more complete than the paper. Present 7.4–7.5 as main findings, not
footnotes (#T005).

### Chapter 8: What the Metric Uses (RQ5)
- 8.1 Layer-wise probing: the decision forms in layers about 10–16 (Exp. 20).
- 8.2 Concept erasure: one shared "unfaithful" direction, plus small type-specific parts (Exp. 20).
- 8.3 Word-level probing and activation patching: the model encodes the change but its decision doesn't use
  it (Exp. 21).
- 8.4 Unsupervised error localization (Exp. 12; paper Fig. 7).
- 8.5 Error-family geometry in a generator model (`thesis/research/representation_geometry_pilot.md`).

### Chapter 9: Why Generators Err: Diagnosis and Repair (RQ6)
- 9.1 Method: causal tracing → content isolation → token-ID splicing; proxy models vs. the real erring
  model.
- 9.2 Case studies 1–11 as one table (family, erring model, model tested, verdict, mechanism), then a
  short subsection for each case with a positive finding.
- 9.3 Repairs: activation steering, DoLa, specific prompting. Report the positive and the negative results
  together.
- 9.4 Synthesis: no universal cause, per-category causes and repairs.

Source: `docs/research_leads/README.md` (the source of truth; it is updated often, so re-read before
writing).

### Chapter 10: Conclusion and Future Work
- 10.1 Conclusion: answer RQ1–RQ6, one paragraph each.
- 10.2 Future work: human labels, single-error training, the 6 unused families, agent pipelines.
- 10.3 Limitations (#P027): no human labels; constructed labels; Natural is machine-translated; single-seed
  training; one judge backbone; proxy models in Ch. 9.
- 10.4 Ethics (#P028): data provenance and licences, who judged the errors, LLM assistance (#T021).

### Appendices
| | Content |
|---|---|
| A | All prompts as listings: augmentation per family, judges, FineSurE, the error finder (#P029) |
| B | Full hyperparameters for every classifier (`training_args.txt`), compute and runtime |
| C | Full meta-evaluation tables, per part and per source |
| D | Per-family results and the full error catalogue (503 findings) |
| E | Translation experiments in full |
| F | Jev method and robustness checks |
| G | Reproducibility: repository layout, scripts, data paths, released artifacts |

### Back matter
Bibliography; Hebrew abstract, Hebrew table of contents and Hebrew cover pages (template).

---

## 3. Rules carried over from the paper guide

`paper/guidelines/paper_writing_guidelines.md` has the evidence for each rule.

| Paper rule | In the thesis |
|---|---|
| #P003 Name the English-only gap | Keep, in the abstract and in Ch. 1 |
| #P004 Explicit contribution list | Keep, as Section 1.6, each item pointing to a chapter |
| #P005 Teaser on page 1–2 | Becomes **Figure 1.1** in Ch. 1 |
| #P006 Argue "why Hebrew breaks metrics" before the method | Keep (Section 1.2, expanded in Ch. 2) |
| #P007 Short related work | **Replaced** by a full chapter (Ch. 3) |
| #P008 Error catalogue table | Keep, in full, in Ch. 4 |
| #P009 Motivate error types with real outputs | Keep (Sections 1.3, 4.1) |
| #P010 Dataset statistics table | Keep (Section 5.7) |
| #P011 Group splits by source document | Keep, and state it explicitly |
| #P012 Confront the translation confound | Keep (Section 7.3) |
| #P013–#P014 AUC/balanced accuracy first, a paragraph justifying the protocol | Keep (Section 6.4) |
| #P015 Human labels need an annotation protocol | Keep, and apply it to every manual judging round (#T021) |
| #P016 Trivial and upper-bound rows | Keep |
| #P017 Bootstrap significance defined in the caption | Keep |
| #P018 Every baseline appears in the results | Keep; mark pending ones clearly, or drop them before submission |
| #P019–#P021 Table layout, bolding convention, self-contained captions | Keep |
| #P022 Hebrew examples: script, transliteration, gloss, translation | Keep, strictly (#T013) |
| #P023 Efficiency | Keep: parameters, training time, inference cost |
| #P024 One-factor ablations | Keep (Section 6.7) |
| #P025 Per-family breakdowns | Keep (Ch. 6 and Appendix D); needs the Setup 2/3 predict-only reruns |
| #P026 Qualitative error analysis with counts | Keep |
| #P027–#P028 Limitations, ethics | Keep, as Sections 10.3–10.4 |
| #P029 Prompts as listings, hyperparameters, full tables | Keep (Appendices A–C) |
| #P030 Release links | Keep (Appendix G and the abstract) |
| #P031 Confident headline claims, hedged explanations | Keep |
| #P032 Frame the gap by type, not as "nobody did X" | Keep |
| #P033 Cite what a paper actually says | Keep |
| #P038 Abstract is the blueprint for the intro and section order | Keep: Ch. 1 and the chapter order follow the abstract's topic order |
| #P039 8-page limit, overflow to the appendix | **Adapted:** no 8-page limit (see §0), but material that is not part of the main argument still goes in the appendices |
| #P040 Figure 1 is the overview of the whole work | Keep: the workflow overview is the first figure in Ch. 1, compact |
| #P041 Earlier ARR stance paper as a structural reference | Paper only; `thesis/Example_thesis.pdf` plays this role for the thesis |
| #P001–#P002 Title and abstract format | **Adapted:** the thesis title can be longer; abstract length follows §0 |

---

## 4. Thesis-specific rules

### A. Sources of truth and numbers
**#T001 One source for every number.** Each result in the thesis comes from `paper/`,
`docs/experiments.md`, `docs/research_leads/` or `thesis/research/`. When writing, put a LaTeX comment with
the source next to the number, e.g. `% src: experiments.md Exp. 21`. Remove the comments before submission.

**#T002 Change the source first.** If a result changes, update it in `paper/` or `docs/` first, then copy it
into the thesis, never the reverse (`thesis/README.md`).

**#T003 The thesis and the paper must agree.** Where the thesis reports a paper number, it must match the
paper exactly. Where they differ on purpose (e.g. a re-run with more data), say so in a footnote.

**#T004 Only what has a saved script.** A result can enter the thesis only if its script and raw output are
saved and named in `docs/experiments.md`. Example: the "impossible year" claim was retracted because no
script existed (Exp. 17).

### B. Honesty and scope
**#T005 Keep negative results.** A thesis is judged on whether the work is sound, not only on whether it
wins. Report what failed and why: the fusions, the single-error failure, the 9% on real errors, DoLa making
case 8 worse. Each negative result gets one sentence saying what it rules out.

**#T006 Separate what was measured from what is inferred.** Use "we measured" for results and "this
suggests" or "a plausible explanation is" for interpretations. Example: the reason for full fine-tuning was
never recorded, so it is a stated assumption, not a finding.

**#T007 Report the sample size every time.** Every percentage carries its n, and every comparison its CI or
p-value. Pilots (n = 27 in the geometry study) are called pilots.

**#T008 Say when the model tested isn't the model that erred.** In Ch. 9, mark every case as "real erring
model" or "proxy", as `docs/research_leads/README.md` does.

**#T009 The text must match the code.** Constants, steps and model versions in the method chapters must
match the code. Known mismatches to resolve: grammar verification is described but never called; the
epochs in `training_args.txt` disagree with the paper (`docs/finetune_setups_explained.md` §7).

**#T010 Describe each setup as it is.** Setup 3 is claim-to-claim (original vs. corrupted claim), not
claim + retrieved evidence. Its F1 measures error typing, not detection.

**#T011 Justify design choices or call them defaults.** If a choice wasn't tested (full fine-tuning, the
0.5 threshold, ρ = 0.9, θ₀ = 0.85), say it is a default or heuristic, and point to an ablation if one
exists.

**#T012 Labels are constructed, not human.** Use "reference labels", never "gold labels" or "human labels",
for the Injected part. Say that the Natural part's labels come from English metrics on translated text.

### C. Hebrew in the text
**#T013 Four-line Hebrew examples.** Every Hebrew example gets the Hebrew script, a transliteration, a
morpheme gloss and an English translation, with the changed span marked in both lines:

```
Source:   ...השר אמר כי
          ha-sar amar ki ...
          the-minister say.PST.3MS that ...
          "the minister said that ..."
Summary:  ...השר אמרה כי
          ha-sar amra ki ...
          the-minister say.PST.3FS that ...
          "the minister (she) said that ..."   ← verb_gender_swap
```

**#T014 One Hebrew typesetting method.** The paper uses `cjhebrew` (`\<...>` transliteration input). Use
the same package in the thesis, or switch both to XeLaTeX with a Hebrew font. Don't mix the two. Check that
the Hebrew parts produced by the template compile together with Hebrew examples in the body.

**#T015 Explain each Hebrew term once.** Italicize *binyan*, *smichut* and *mishkal* on first use, give a
one-line explanation, and add them to a glossary. After that, use them plainly.

### D. Figures and tables
**#T016 Make each figure once.** Shared figures are made in `paper/figures_src/` and copied in. Figures
used only in the thesis go in `thesis/figures_src/` with their script (`thesis/README.md`).

**#T017 Vector graphics.** Use PDF figures where possible, with matching fonts and a consistent color for
MorphEvalHeb across all charts. Raster PNGs only for screenshots.

**#T018 Captions stand alone.** Each caption says what is shown, the n, what the bars or intervals are, and
the main takeaway (#P021).

**#T019 Number tables and figures by chapter** (Figure 6.2, Table 4.1), as the template does. Refer to
every figure in the text before it appears.

### E. Front matter and process
**#T020 Abstract.** Write it last. Order: problem → gap → approach → headline results (AUC 0.992 vs. ≤ 0.68
for peer-reviewed baselines) → the main limitation found (single errors) → contributions. The Hebrew
abstract is a translation of the final English one, reviewed by a native speaker.

**#T021 Disclose who judged errors and what tools helped.** Several error-finding and "manual" judging
rounds were done by LLM agents (e.g. the current-model check in `thesis/research/current_model_check.md`),
not by human annotators. State for every judging round who or what judged, under which protocol
(`docs/error_finder_instructions_for_hebrew_llm.md`), and whether a human verified it. Disclose LLM
assistance with writing and code as the university requires.

**#T022 Third-party content.** The example thesis and the papers in `docs/parsed_papers/` are references.
Quote only short passages, in quotation marks, with citation.

**#T023 Commercial and unpublished systems.** Present Jev, and any model accessed only through an API, as
an exploratory comparison point, with its version snapshot and access date. Don't present it as an
established metric.

**#T024 Cite and version every model and dataset.** Give the Hugging Face ID or API name, version or
snapshot, and access date for every model used (generators, judges, translators, encoders).

### F. Writing style
**#T025 Each chapter opens with its question and closes with its answer.** First paragraph: which RQ the
chapter answers and how. Last paragraph: the answer in two or three sentences, and what the next chapter
takes from it.

**#T026 One term per concept** (see §5). Don't alternate between names for the same thing.

**#T027 Plain, specific sentences.** Prefer concrete numbers to adjectives ("detects 12% of single errors",
not "struggles with single errors"). Avoid "novel", "significant" (unless statistical) and "robust"
(unless tested).

**#T028 Define every symbol where it first appears** and keep notation consistent across chapters (ρ, θ, T,
m, E as in Algorithm 1).

**#T029 Cross-reference with `\label`/`\ref`, never "above"/"below".** Use `\citet`/`\citep` from a single
bibliography file shared with the paper (`paper/overleaf/anthology.bib.txt`).

**#T030 Compile often.** Recompile `main.tex` after each structural change until the tables of contents and
references settle. If stale entries remain, delete the auxiliary files (template guide).

---

## 5. Terminology sheet

Use the left column; the right column lists names that appear in older files and should not be used in the
thesis.

| Use | Meaning | Don't use |
|---|---|---|
| MorphEvalHeb | the metric (the binary verifier's P(faithful)) | MorphHebEval |
| binary verifier | the 2-class classifier | NLI model, binary classifier |
| multi-label detector, Setups 1–3 | the error-family classifiers | error-type model |
| Injected (part) | 1,889 pairs from MAFAT with injected errors | MAFAT-Aug |
| Natural (part) | 2,135 translated mFACT pairs | mFACT-He (except when naming the baseline) |
| mFACT-He | the baseline trained on translated mFACT | |
| error family | one of the 26 taxonomy categories | error type, error class (in prose) |
| faithful / unfaithful | the label of a summary | correct / incorrect, positive / negative (in prose) |
| reference summary | the MAFAT summary that edits start from | gold summary (unless it really is gold) |
| reference labels | labels that come from how the data was built | gold labels, human labels |
| faithful rewrite | back-translation or paraphrase positive | augmentation |
| erring model | the LLM that produced a real error | |
| proxy model | a model tested in its place | |

---

## 6. Pre-submission checklist

- [ ] §0 filled in from the department's rules; page count within the limit.
- [ ] `thesis_metadata.tex` complete in both languages.
- [ ] Every RQ answered in Section 10.1, and every contribution traced to a chapter.
- [ ] Ch. 1 and the chapter order follow the abstract, with no logical jumps (#P038).
- [ ] The workflow overview is the first figure in Ch. 1 (#P040).
- [ ] Every number has a source (#T001), an n (#T007), and matches the paper (#T003).
- [ ] No "pending" rows left in results tables (#P018).
- [ ] Every Hebrew example has the four lines (#T013); Hebrew compiles in the body and the Hebrew parts.
- [ ] Method text matches the code (#T009, #T010); the known mismatches are resolved.
- [ ] Judging rounds and LLM assistance disclosed (#T021).
- [ ] All prompts, hyperparameters and data paths in the appendices (#P029).
- [ ] Every figure referenced in the text, captions self-contained, vector where possible.
- [ ] Figure checklist of Section 7.6 passed.
- [ ] Source comments (`% src:`) removed.
- [ ] Bibliography entries checked against the papers (#P033).
- [ ] Hebrew abstract reviewed by a native speaker.
- [ ] Advisor sign-off.

## 7. Figures

These rules extend #T016–#T019. Their sources and the evidence behind them are in
`reports/Academic figure design for ML papers.md` (cited research on figure design, venue
requirements, uncertainty plots, diagrams and matplotlib production). Every thesis figure script imports
`thesis/figures_src/thesis_figstyle.py`, which implements the production rules below.

### 7.1 Message and chart choice

**#F001 One message per figure.** Write the caption's takeaway sentence before drawing. Make that
comparison the most visible element; draw references (chance, diagonals, thresholds) thin and grey.

**#F002 Encode the key comparison as position on a common scale.** Prefer dot plots and line plots to bars
when values are far from zero (AUCs of 0.5–1.0); a bar must start at 0. No pies, no 3-D, no dual y-axes.

**#F003 Show uncertainty and say what it is.** Every interval names the statistic (SD, SE, 95% CI), what
was resampled (articles, pairs, seeds), and the method (bootstrap percentile, Wilson). Bounded metrics (AUC,
BAcc, τ_b, ECE) get asymmetric intervals that stay in range. A single run is labeled as a single run.

**#F004 Compare paired systems with paired statistics.** Two metrics scored on the same pairs are
compared by the paired-bootstrap CI of their difference (Ch. 6), not by whether their separate CIs overlap.

**#F005 Show raw points when n is small.** With ≤ 10–20 values per group (seeds, folds, pilot pairs), plot
the points with the mean ± SE beside them; no bar-plus-whisker ("dynamite") plots.

**#F006 ML-specific plots.**
- Calibration: reliability diagram with the per-bin counts shown, the diagonal, and the binning stated;
  report ECE with its bin settings, together with the Brier score.
- ROC: add a precision–recall curve when classes are imbalanced, and mark the operating threshold.
- Layer probes: plot chance and a baseline model (base vs. fine-tuned); a control task or random-init model
  where available.
- t-SNE / UMAP / PCA: illustrative only. Cluster sizes and distances carry no meaning. State the method and
  settings, and back any separability claim with a number computed in the original space (probe AUC,
  silhouette, kNN accuracy).
- Attention and attribution maps: show as examples, not evidence; say what sanity check was run.

### 7.2 Color and accessibility

**#F007 Okabe–Ito colors, one per entity, everywhere.** Categorical colors come from the Okabe–Ito palette
(≤ 8 hues). Each metric has one fixed color and marker (`metric_style()` in `thesis_figstyle.py`):
MorphEvalHeb blue circle, Jev orange diamond, FactCG green square, SummaC-ZS vermilion triangle, ENFS
purple, FineSurE sky blue. Sequential data uses viridis or cividis; never jet or rainbow. Every heatmap has a
colorbar.

**#F008 Never rely on color alone.** Pair color with marker shape, line style, hatching or a direct
label, so that each figure reads in grayscale and for color-blind readers (about 8% of men).

### 7.3 Production

**#F009 Draw at the printed width.** The thesis text width is 15 cm (A4, 3 cm margins): `FULL`,
`0.75*FULL`, `0.6*FULL`, or `HALF` for one panel of a two-panel row. Include the PDF at the same width
(`width=\textwidth`, `0.75\textwidth`, …), so the fonts print at the size the script set.

**#F010 Font sizes.** Times New Roman (matches the body; it also has Hebrew), STIX for math. Figure text
9–10 pt at printed size; nothing below 8 pt.

**#F011 Vector PDF with TrueType fonts.** `pdf.fonttype = 42` (never Type 3), constrained layout, no
`bbox_inches="tight"` (it changes the printed size). Rasterize only dense layers (large scatters) with
`rasterized=True`. No JPEG. Screenshots and PNGs only where no vector source exists, at ≥ 300 dpi.

**#F012 Reproducible.** One script per figure group in `thesis/figures_src/` reads saved results only
(CSV/JSON/NPZ), prints the numbers the text quotes, and writes to `content/images/` via `save()`, which
stamps the script name and git commit in the PDF metadata. Re-run the script after any data change.

**#F013 Hebrew in figures.** On matplotlib ≥ 3.11, pass Hebrew strings in normal (logical) order; do not
call `python-bidi.get_display()`, which now draws the text backwards. Start a label with U+200F (RLM) when
it begins with Latin text or a digit, and check every Hebrew label visually.

### 7.4 Diagrams

**#F014 Method and pipeline diagrams.** Read left to right with numbered stages whose names match the
section headings. Carry one typical (not cherry-picked) Hebrew example through every stage, with an
English gloss. Use one shape and color per entity type (data, model, LLM call, human step) and one meaning
per arrow; label where arrows merge. Mark the injected error by underline or bold as well as color. Draw in
TikZ or draw.io and export vector PDF; AI-generated diagrams are drafts only.

**#F015 Teaser vs. overview.** Figure 1.1 is a teaser (real errors that motivate the work); Figure 1.2 is
the overview (the whole workflow). Do not make one figure do both jobs.

### 7.5 Captions and placement

**#F016 Self-contained captions.** Takeaway first, then: what is plotted, n, what the markers, bars and
intervals are, and the data source. Explain every color, hatch and line style used. Use
`\caption[short]{long}` when the caption is long, so the List of Figures stays readable.

**#F017 Placement.** Every figure is referenced in the text (`Figure~\ref{}`) and placed after its first
mention. Figures reused from our own ACL papers are credited (the Anthology is CC BY 4.0).

### 7.6 Figure checklist (run before submission)

- [ ] Each figure has one stated message; the key comparison is position on a common scale (#F001–F002).
- [ ] Every interval says what it is, n and resampling unit; single runs are labeled (#F003).
- [ ] Same-test-set comparisons use paired differences (#F004); small n shows raw points (#F005).
- [ ] Calibration shows bin counts; t-SNE/PCA is labeled illustrative and backed by a number (#F006).
- [ ] Okabe–Ito palette; each metric has the same color and marker in every figure (#F007).
- [ ] Readable in grayscale; color is never the only cue (#F008).
- [ ] Drawn at printed width and included at that width; text ≥ 8 pt (#F009–F010).
- [ ] Vector PDF, Type 42 fonts (check with `pdffonts`, after `brew install poppler`) (#F011).
- [ ] Every figure regenerates from its script and saved data (#F012).
- [ ] Hebrew labels in logical order and checked visually (#F013).
- [ ] Captions self-contained and match the current encoding (colors, markers, hatching) (#F016).
- [ ] Every figure referenced in the text (#F017).
