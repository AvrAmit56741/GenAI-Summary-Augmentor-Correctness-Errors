# Novelty landscape 2025–2026 for MorphEvalHeb: competitors, overlaps, open gaps

Scope note. This round adds to the Dec 8 reports ("Novel research leads for MorphEvalHeb" 1 and 2, and the RAG leads report). It does not repeat their items: HEntailment, BUMP, SummaC/TRUE aggregation, CoCo, InFi-Check, HSP, Mask-to-Correct+, Gidi et al. and the corrections table. The paper already cites Alfano et al. 2026 (multilingual self-taught faithfulness evaluators), Mujahid et al. 2026 (stress-testing long-document metrics), Scirè et al. 2026 (LLM-Oasis), Thellmann 2026 (translation errors), Doğruöz 2026 (LLM-judge for low-resource languages), Schmitt 2026 (HalleluBERT), Jumelet et al. 2026 (MultiBLiMP), Ul-Islam et al. 2025 and Barnes 2025 (BASSE). Those are not re-listed. About 20 search and fetch calls were made. Items marked [U] were seen only as a search snippet or abstract and were not verified in the body.

## Q1. Has anyone published a morphology-targeted factuality metric or benchmark for Hebrew or another Semitic language in 2025–2026?

### Takeaway
No. Six searches on Hebrew, Arabic and Semitic factuality, hallucination and NLI found no automatic, morphology-targeted factual-consistency metric or benchmark for summaries in any Semitic language. The nearest Arabic work is human-annotated (AraHalluEval) or QA-only (HalluTruthQA, Halluscoring 2026). The nearest Hebrew work concerns coreference and NLI, not summary factuality. "First morphology-typed factual-consistency verifier for a Semitic language" is still defensible, as long as it is worded as an absence claim ("we found no…").

### Cited Findings
- **AraHalluEval** (Alansari & Luqman, arXiv 2509.04656, Sep 2025; listed in the ArabicNLP 2025 proceedings per the search hit) evaluates 12 LLMs on Arabic generative QA **and summarization**, using 12 fine-grained hallucination indicators. Its main finding is that factual hallucinations are more frequent than faithfulness errors, and that the Arabic model Allam hallucinates less than the multilingual models. The abstract does not list the indicators. A search snippet says the evaluation is manual, by native speakers, with categories such as named entities, values, grammar, fabrication and inference, plus a "hallucination density" measure [U for the category list]. — [arXiv 2509.04656](https://arxiv.org/abs/2509.04656); [ACL Anthology PDF](https://aclanthology.org/2025.arabicnlp-main.12.pdf)
- **HalluTruthQA / HalluTruthQA-4K** (arXiv 2607.20219, 2608.03966): Arabic **QA** hallucination detection, localization and explanation. One snippet says the AraHalluEval protocol accepts transliteration and wording variants when the meaning is preserved [U]. — [2607.20219](https://arxiv.org/html/2607.20219v2); [2608.03966](https://arxiv.org/pdf/2608.03966)
- **Halluscoring 2026** (Alansari, Bouchekif et al., arXiv 2609.38355, Sep 2026) is the first Arabic shared task on hallucination detection and answer verification. It covers **QA only, not summarization**, and morphology is not discussed. 13 teams took part. The best Task 1 AUC-ROC was **0.7717** on unseen questions and **0.7670** on unseen LLMs. — [arXiv 2609.38355](https://arxiv.org/abs/2609.38355)
- An Arabic Islamic-QA hallucination paper (arXiv 2608.03720) states that Arabic morphology, spelling variation and alternative surface forms of named entities make claim-to-evidence matching hard. This supports the motivation, but the paper is QA, not summarization [U, snippet]. — [arXiv 2608.03720](https://arxiv.org/pdf/2608.03720)
- SemEval-2025 Task 3 system "Hallucination Detectives" reports that dependency parsing helps span-level hallucination detection in morphologically rich languages such as Arabic [U, snippet]. — [2025.semeval-1.84](https://aclanthology.org/2025.semeval-1.84.pdf)
- Arabic minimal pairs exist only for **dialect preference** (Egyptian vs Saudi, varying one phonetic, morphological, orthographic or lexical feature), not factuality [U, snippet]. — [2026.arabicnlp-main.5](https://aclanthology.org/2026.arabicnlp-main.5.pdf)
- **Hebrew**: the only 2026 Hebrew evaluation resource that surfaced is an ACL 2026 Hebrew coreference benchmark with a segmentation-aware evaluation protocol for morphologically complex text. It is relevant as a methodological precedent for "morphology changes how you must score". — [2026.acl-long.488](https://aclanthology.org/2026.acl-long.488/). A Hebrew summarization leaderboard (SOTA2) ranks systems by GPT-4o win rate, not faithfulness [U, aggregator]. — [SOTA2](https://www.sota2.com/research/sota/summarization-on-custom-hebrew-summarization-test)
- **Other morphologically rich languages**: Turkish and Finnish work in 2025 tests morphological *competence* (TurBLiMP, 16 phenomena × 1,000 pairs; IMPACT, 5 languages; the NAACL 2025 compositional-generalization study, where GPT-4 trails humans by 43–51% in Turkish and 40.8–48.9% in Finnish). None of it measures *factual* errors. — [TurBLiMP 2506.13487](https://arxiv.org/html/2506.13487v2); [IMPACT 2506.23929](https://arxiv.org/abs/2506.23929v1); [NAACL 2025](https://aclanthology.org/2025.naacl-long.59.pdf)
- **ParaWeave / "Finding the Parallels"** (Jaber, Horvitz, Deas, Shariat, McKeown; arXiv 2611.35264, 25 Nov 2026, preprint) turns sentence-parallel corpora into document-level summarization benchmarks for 10 low-resource varieties from the Afro-Asiatic, Indo-Iranian and Nilo-Saharan families. It evaluates summary faithfulness and LLM-judge faithfulness, validated by native speakers. It reports that GPT-5.5's summaries of Nilo-Saharan documents are "significantly less faithful than their English document counterparts". The abstract does not name the languages, so it is unknown whether Hebrew or Arabic are included [U]. This is the **closest new competitor on the "low-resource summary faithfulness" framing**, but it is not morphology-typed and does not offer a trained metric. — [arXiv 2611.35264](https://arxiv.org/abs/2611.35264)

### Inferences
- The Semitic gap is now *narrower in framing* but not in substance. Arabic has human-annotated summary hallucination evaluation (AraHalluEval) and an Arabic QA shared task, so "no Semitic factuality evaluation exists" would be false. What remains open: an **automatic, trained, morphology-typed** summary verifier, and a **controlled minimal-pair** benchmark.
- MorphEvalHeb should cite AraHalluEval, Halluscoring 2026 and ParaWeave in related work. This preempts "what about Arabic / low-resource faithfulness?" (ARR heuristic H10 protects non-English papers, but related-work fairness, G3, is still checked).
- The ACL 2026 Hebrew coreference paper is a useful companion citation: it is accepted ACL main-track evidence that Hebrew-specific *evaluation protocols* count as contributions.

### Gaps
- The full AraHalluEval indicator list was not read, so it is unconfirmed whether "grammar" errors include agreement or morphology. Read the PDF before claiming "no Arabic work types morphological errors".
- ParaWeave's language list is unverified.
- No Amharic, Maltese or Tigrinya 2025–2026 factuality metric was found. mFACE (2022) is the last factual-consistency work covering Amharic and Turkish. — [mFACE](https://arxiv.org/html/2212.10622)

## Q2. State of the art on the synthetic-vs-real error gap

### Takeaway
The field has moved toward (i) real LLM outputs with automatic or LLM labels (PsiloQA, TrueTeacher-style) and (ii) adversarial or self-play generators (HSP). Detectors trained on one distribution still generalize poorly. On human-annotated real summaries (FaithBench), fine-tuned small detectors sit near chance, with HHEM-2.1-Open at 52.6% balanced accuracy, while few-shot LLM judges reach about 84%. MorphEvalHeb's 9.1% recall on 265 real errors fits this documented pattern. It is a known field-wide gap, not a project-specific failure, and the paper can say so.

### Cited Findings
- **FaithBench** (arXiv 2410.13210; follow-up FaithJudge, EMNLP 2025 Industry): human-annotated summaries from 10 modern LLMs, sampled where detectors disagree. The best detector reached **58%** balanced accuracy in the original paper. Later reports give few-shot LLM judges (FaithJudge) about **84%** balanced accuracy versus about **68.8%** for the best zero-shot judges, and **HHEM-2.1-Open 52.6%** accuracy and 32.9 F1 [numbers via search summary of the EMNLP 2025 paper; verify in Table before citing]. — [FaithBench](https://arxiv.org/pdf/2410.13210); [FaithJudge, EMNLP 2025 Industry](https://aclanthology.org/2025.emnlp-industry.54.pdf); [arXiv 2505.04847](https://arxiv.org/pdf/2505.04847)
- **PsiloQA** (Findings of EMNLP 2025, arXiv 2510.04849): 14 languages, span-level hallucinations occurring **naturally** in 24 LLMs, with labels obtained automatically by aligning GPT-4o gold answers with the LLM outputs. 63,792 train / 3,355 val / 2,897 test. Fine-tuned encoders beat uncertainty baselines. Hebrew is not among the stated focal points [U whether Hebrew is one of the 14]. The task is QA, not summarization. — [ACL Anthology](https://aclanthology.org/2025.findings-emnlp.626/); [HF dataset](https://huggingface.co/datasets/s-nlp/PsiloQA)
- **Representation-based broad hallucination detectors fail to generalize** (arXiv 2509.19372): RAGTruth performance is largely driven by a spurious correlation, and OOD generalization stays hard. — [arXiv 2509.19372](https://arxiv.org/pdf/2509.19372)
- **Controlled task-specific synthetic data for hallucination detection** (arXiv 2410.12278) reports cross-generator, cross-pattern and cross-task generalization of detectors trained on synthetic data, on conversational benchmarks [U, abstract-level]. — [arXiv 2410.12278](https://arxiv.org/html/2410.12278)
- **Hallucination Self-Play** (arXiv 2607.07993): an adversarial generator is trained against an RLVR detector and evaluated on RAGTruth and LLM-AggreFact. Corrected numbers are in report 2 (72.9→73.8→74.3 vs GPT-4o CoT 74.5). — [arXiv 2607.07993](https://arxiv.org/pdf/2607.07993)
- **Classic anchor**: Yang & Bao (EACL Findings 2024) argue that synthetic inconsistencies are intractable to match with real ones. Coreference and discourse-link errors are hardest for synthetic-trained detectors. — [2024.findings-eacl.69](https://aclanthology.org/2024.findings-eacl.69.pdf)
- **Human-written text analogue** (arXiv 2606.27959): real factual corrections involve challenges beyond controlled word-level replacements [U, snippet]. — [arXiv 2606.27959](https://arxiv.org/pdf/2606.27959)
- **English ceiling**: the LLM-AggreFact leaderboard top is about **79.5 balanced accuracy** as of Nov 2026. GauntletScore (multi-reader, Bayesian contradiction rule, arXiv 2611.22027, preprint) reports 79.51 vs nimble-v4-max 79.45, with the difference within its confidence interval. A vendor blog claims "Iris" is #1 [U, unverified vendor claim]. The original MiniCheck finding (a 770M model near GPT-4 at about 400× lower cost; Bespoke-MiniCheck-7B tops among small models) is still the "small checker vs LLM judge" reference. — [GauntletScore](https://arxiv.org/abs/2611.22027); [LLM-AggreFact blog](https://llm-aggrefact.github.io/blog); [MiniCheck EMNLP 2024](https://aclanthology.org/2024.emnlp-main.499/); [Oumi Iris blog](https://oumi.ai/blog/iris-decision-model)

### Inferences
- The paper's honest numbers (AUC 0.992 on injected data; 9.1% flagged on real errors) should be framed against FaithBench, where English specialized detectors are at 52–58% balanced accuracy on hard real summaries. The real-error gap is the field's open problem. MorphEvalHeb can contribute the first **typed** measurement of it: per error family, synthetic recall minus real recall.
- English LLM-AggreFact is saturating near 80 BAcc with multi-model ensembles. That makes "a 363M encoder in a language with no LLM-AggreFact equivalent" a cleaner story than chasing English numbers.
- A cheap, defensible addition: a **PsiloQA-style "natural Hebrew" split**. Generate Hebrew summaries with several LLMs and label them by the project's existing LLM jury plus a small human sample. This directly mirrors the field's 2025 direction.

### Gaps
- No 2025–2026 paper was found that trains the *same* checker on synthetic vs real negatives and reports the head-to-head gap for summarization in a non-English language. That ablation is open.
- FaithJudge and HHEM numbers come from a search summary; confirm them in the EMNLP 2025 Industry PDF.

## Q3. 2025–2026 single-error / minimal-pair sensitivity evaluations

### Takeaway
Minimal-pair meta-evaluation is active but almost entirely English, and none of it is morphological. 2025–2026 work finds that metrics react more to benign edits than to real factual corrections (Ramprasad & Wallace), that similarity metrics give over 0.85 to subtle factual inversions (EACL 2026), and that pipeline metrics track graded corruption better than LLM judges (Gharsallah et al.). MorphEvalHeb's "12% detection with exactly one wrong word" result is in line with this literature. It is the first such measurement for a morphologically rich language, and it is also the first with typed morphological edits.

### Cited Findings
- **Ramprasad & Wallace**, "Do Automatic Factuality Metrics Measure Factuality? A Critical Evaluation" (arXiv 2411.16638, v4 Nov 2025, no venue listed). Several metrics are more sensitive to **benign fact-preserving edits than to factual corrections**. Most can be inflated by appending content-free sentences. All metrics drop sharply on "hard" examples that a shallow classifier cannot separate. Prompted ChatGPT-DA was the most robust. — [arXiv 2411.16638](https://arxiv.org/abs/2411.16638)
- **Gharsallah et al.**, "Can We Trust the Judges? Validation of Factuality Evaluation Methods via Answer Perturbation" (arXiv 2609.15561, Sep 2026; extended from EvalLLM 2025). Gold answers are corrupted at graded levels (A0–A4 per snippet [U]). **Pipeline methods (RAGAS factual correctness) track degradation better than LLM-as-judge.** — [arXiv 2609.15561](https://arxiv.org/abs/2609.15561)
- **EACL 2026 scientific-confabulation benchmark** (likely ReFACT, arXiv 2509.25868 [U on the identity match]). BERTScore-type metrics give **> 0.85** to plausible factually inverted confabulations. Across 5,826 false positives, **61%** target semantically unrelated spans and **90.6%** have zero character overlap with the true error [U, snippet]. — [2026.eacl-long.381](https://aclanthology.org/2026.eacl-long.381.pdf); [ReFACT](https://bytez.com/docs/arxiv/2509.25868/paper)
- **EACL 2026 Findings** (2026.findings-eacl.46) injects plausible factual errors with embedding- and prompt-based methods and defines "Harmful Factuality Hallucination" (a model "corrects" an accurate source) [U, snippet]. — [2026.findings-eacl.46](https://aclanthology.org/2026.findings-eacl.46.pdf)
- **Agent-as-Judge for narrative summaries** (arXiv 2501.09993): word-swap perturbations barely move ROUGE-L or BERTScore, while NarrativeFactScore drops [U, snippet]. — [arXiv 2501.09993](https://arxiv.org/pdf/2501.09993)
- **BUMP** (889 single-edit English pairs) remains the reference design and is already covered in report 2. — [arXiv 2212.09955](https://arxiv.org/pdf/2212.09955)

### Inferences
- The defensible claim is not "minimal pairs are new". It is: **typed, morphologically controlled single edits plus a faithful-rewrite (benign edit) control, in a morphologically rich language**. The project already ran §13 (detection vs edit size with a faithful-rewrite control). That control is exactly the Ramprasad & Wallace axis, benign vs harmful edits, and should be cited as such.
- Gharsallah et al. suggest one more cheap table: **graded corruption** (1, 2, 3… injected errors in the same summary), plotting monotonicity for MorphEvalHeb vs the GPT-5.4-mini judge vs Jev. The project already has error-count metadata.

### Gaps
- No 2025–2026 minimal-pair factuality study in any non-English language was found (3 searches). No study reports per-*grammatical-feature* single-edit detection.

## Q4. What ACL/ARR reviewer guidance emphasizes that MorphEvalHeb lacks

### Takeaway
The ARR reviewer guidelines explicitly protect single-language, non-English and resource papers (H9 "too niche", H10 "tested only on [not English]", H13 extra experiments, H14 closed-model comparisons). They do penalize three things: unvalidated LLM evaluators, synthetic-only evaluation without justification, and missing significance or confidence intervals. MorphEvalHeb is exposed on the first two: there are no human faithfulness labels, and the Natural labels are automatic and translated.

### Cited Findings
- Resources are in scope: "creating a high-quality resource for a language/domain that does not yet have resources of that type" can be significant. Purely synthetic language-based evaluations "may merit a low overall assessment" without good justification. — [ARR reviewer guidelines](https://aclrollingreview.org/reviewerguidelines)
- If LLMs are used as automated evaluators, reviewers check "is their reliability in this context sufficiently validated?" (M1). The sample should represent the population the claim is about (R2), there should be no overclaiming (R4), and significance information such as CIs or error bars is expected (R5). — [ARR reviewer guidelines](https://aclrollingreview.org/reviewerguidelines)
- Lazy-review heuristics reviewers are told to avoid include H10 (tested only on a non-English language), H9 (too niche), H13 (demanding extra experiments), H14 (demanding closed-model comparisons unless directly relevant) and H5 ("SOTA is neither necessary nor sufficient"). — [ARR reviewer guidelines](https://aclrollingreview.org/reviewerguidelines)
- Accepted 2025–2026 benchmark papers in this space consistently report human validation: FactVerse (ACL 2026) has 3,000 *human-verified* instances and claims "high alignment with human judgments", and ParaWeave uses native-speaker annotation to validate its judges. — [FactVerse 2026.acl-long.1323](https://aclanthology.org/2026.acl-long.1323/); [ParaWeave](https://arxiv.org/abs/2611.35264)
- ACL reviewer capacity is under pressure: about 17K May 2026 submissions, with submissions capped to reviewer capacity from Oct 2026 [U, proposal document]. — [ACL sustainable reviewing policy 2026](https://www.aclweb.org/portal/sites/default/files/ACL%20sustainable%20reviewing%20policy_2026.pdf)

### Inferences
- The single highest-value addition for acceptance is a **small native-speaker human validation**: about 200–300 items covering (a) a sample of injected negatives, (b) Natural pairs and (c) the 265 real errors. Report agreement (κ), the label-fidelity rate per family, and MorphEvalHeb AUC on the human-labeled subset. This directly answers M1 and the "purely synthetic" clause. The §16 automatic label-fidelity audit is a start but is not human.
- Report bootstrap CIs on all headline AUCs and on the 12% / 9.1% figures (R5).
- State release terms and licenses for the benchmark, models and MAFAT-derived text (T2).
- Do not add English or Arabic experiments just to pre-empt H10. Spend the space on human validation instead.

### Gaps
- No public ARR document sets *specific* criteria for metric papers, such as a required human-correlation study. The criteria above are general.

## Q5. Which 3–5 novelty claims are still open and most defensible

### Takeaway
Methods are crowded (synthetic injection, encoder checkers, minimal pairs, LLM judges). Five claims survive this round's searches. Each is an *absence* claim and should be phrased as "to our knowledge".

### Cited Findings (evidence base for the ranking)
- Semitic factuality work is human-annotated or QA-only: AraHalluEval (manual), Halluscoring 2026 (QA). — [2509.04656](https://arxiv.org/abs/2509.04656); [2609.38355](https://arxiv.org/abs/2609.38355)
- Minimal-pair factuality meta-evaluation is English-only: BUMP, Ramprasad & Wallace, Gharsallah et al. — [2212.09955](https://arxiv.org/pdf/2212.09955); [2411.16638](https://arxiv.org/abs/2411.16638); [2609.15561](https://arxiv.org/abs/2609.15561)
- Morphological minimal pairs (TurBLiMP, IMPACT, MultiBLiMP) test grammaticality, not faithfulness. — [TurBLiMP](https://arxiv.org/html/2506.13487v2); [IMPACT](https://arxiv.org/abs/2506.23929v1)
- Real-output detectors fail to generalize, and specialized English detectors are near chance on FaithBench. — [2509.19372](https://arxiv.org/pdf/2509.19372); [FaithBench](https://arxiv.org/pdf/2410.13210)
- The English checker race has saturated near 79.5 BAcc on LLM-AggreFact. — [2611.22027](https://arxiv.org/abs/2611.22027)

### Inferences: ranked open claims and modest-effort additions

| Rank | Claim still open | Closest 2025–26 work and why it does not scoop | Modest addition to make it airtight (8-page paper) |
|---|---|---|---|
| 1 | **First automatic, morphology-typed factual-consistency verifier for a Semitic language** (Hebrew), with a released 26-family taxonomy | AraHalluEval is manual and Arabic. Halluscoring is QA. ParaWeave is untyped and has no trained metric. HEntailment is generic NLI. | Add the three citations. Phrase the claim as an absence claim. Add a one-line comparison table row "typed / automatic / summary / Semitic". |
| 2 | **First morphologically controlled single-edit sensitivity study of factuality metrics**, with a benign-rewrite control, in an MRL | BUMP, Ramprasad & Wallace and Gharsallah are English and untyped. TurBLiMP and MultiBLiMP target grammaticality, not faithfulness. | Re-cast the existing §13 and the one-wrong-word test as a "MorphBUMP"-style table: per family, single-edit detection rate and benign-rewrite false-alarm rate, for MorphEvalHeb, the GPT-5.4-mini judge, Jev and HEntailment-NeoDictaBERT. Add a graded-corruption (1→k errors) monotonicity panel. |
| 3 | **Typed synthetic-to-real gap**: which morphological families transfer from injected to real LLM errors | Field-level gap is documented (FaithBench, Yang & Bao, 2509.19372) but never broken down by error family, and never in an MRL | Per-family recall: injected vs the 265 real errors (with CIs). The data exists. Frame the 9.1% against FaithBench's 52–58% BAcc for English detectors. |
| 4 | **Human-validated Hebrew faithfulness subset** (first native Hebrew summary-faithfulness human labels) | None found for Hebrew. This is the main ARR exposure (M1, the "purely synthetic" clause). | 200–300 items, 2 native annotators, κ, per-family label fidelity, AUC on the human subset. Highest acceptance value per hour. |
| 5 | **Small encoder vs LLM judge in a low-resource MRL** (363M at 0.992 vs GPT-5.4-mini at 0.895), with cost and latency | MiniCheck/Bespoke make the English case. Doğruöz 2026 and Fu & Liu 2025 question multilingual judges, but no trained small-checker-vs-judge comparison exists for Hebrew. | Add a cost/latency row and a single-error-stratified comparison so the claim is not only about pooled AUC. |

Lower-priority but still open (cite, do not claim): a PsiloQA-style "natural Hebrew" multi-LLM split (it follows the 2025 field direction, so it is a contribution of data, not of method), and Arabic transfer (a follow-up paper, not this one).

Claims to **avoid**: "first minimal-pair factuality benchmark" (BUMP), "first synthetic-negative checker" (FactCC through FactCG and InFi-Check), "first low-resource summary-faithfulness evaluation" (ParaWeave, AraHalluEval), and "small checkers beat LLM judges" in general (MiniCheck).

### Gaps
- Whether ParaWeave or PsiloQA include Hebrew is unverified. If either does, claim 4 narrows to "morphology-typed human labels".
- OpenReview ARR submissions were not searched systematically. A blind ARR submission on Arabic or Hebrew morphological factuality could exist and not be indexed.
- Several 2026 numbers (FaithJudge 84%, HHEM 52.6%, ReFACT 0.85 / 61% / 90.6%) come from search summaries and should be checked against the PDFs before citation.
