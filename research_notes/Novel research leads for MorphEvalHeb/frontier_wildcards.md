# Frontier wildcards: faithfulness/hallucination evaluation 2025-Dec 2026, low-resource and morphologically rich languages (MRLs)

Scope: wildcard directions *outside* the already-planned areas (agents/RL, explainability, metric formulation via graph/correlation, evidence extraction, activation steering, tokenizer optimization). Budget: ~20 search/fetch calls, so coverage is broad, not exhaustive. Several items are arXiv preprints dated 2026 that I could only read as abstracts or snippets. Those are marked.

## Q1. Hottest 2025-2026 topics in faithfulness evaluation, and what remains open for non-English languages

### Takeaway
The 2025-2026 frontier has moved away from new metrics. The current topics are (a) **meta-evaluation critiques of human labels**, (b) **small encoder detectors trained on LLM-labeled data**, (c) **reasoning/test-time compute hurting grounded faithfulness**, and (d) **multilingual span-level hallucination shared tasks**, which are almost all QA, not summarization. Morphology-driven summarization faithfulness in non-English languages is still nearly empty, and no Hebrew summarization faithfulness benchmark turned up.

### Cited Findings
- LLM-AggreFact is still the reference leaderboard: 11 grounded-factuality datasets. Top entries are around 79-80 average (nimble-v4-max 79.5, Decido-1 Grounding 79.2), and the CNN column is around 64-70. Third-party mirrors list Dec 2025 entries (FaithLens on Llama-3.1-8B, DeepSeek-V3.2 thinking, FactCG 435M) — [LLM-AggreFact leaderboard](https://llm-aggrefact.github.io/); [SOTA2 mirror](https://www.sota2.com/research/sota/faithfulness-hallucination-detection-on-llm-aggrefact-refined)
- **Meta-evaluation critique, Jul 2026 ("Averaging Bias"):** human global faithfulness labels track the *mean* of sentence-level judgments, not the *minimum* (the conjunctive definition). Among human-"faithful" summaries, 2% (AggreFact-CNN), 40% (AggreFact-Other), 7% (DiverSumm) and 14% (HaluEval) are suspicious. Manual review confirmed 77/79/50/89% of the flagged sentences as truly unfaithful. Implication from the paper: ranking evaluators by agreement with global labels can reward averaging over strict checking — [Zhang, Feng, Zhou 2026, arXiv 2608.00205](https://arxiv.org/html/2608.00205v1)
- **Reasoning hurts grounding (ACL Findings 2026):** explicit reasoning strategies improve fluency at the cost of factual grounding. Raising a large reasoning model's internal reasoning budget does not improve factual consistency and can hurt it. LLM-as-judge overestimates faithfulness compared with humans — [Yuan & Zhang, arXiv 2512.03503 / 2026.findings-acl.859](https://aclanthology.org/2026.findings-acl.859/)
- **Position effect (AACL 2026):** in long-document summarization, faithfulness consistently declines toward the end of long outputs, across models, datasets and decoding strategies — [2026.aacl-long.173](https://aclanthology.org/2026.aacl-long.173.pdf) (snippet only)
- **Mu-SHROOM (SemEval-2025 Task 3):** span-level hallucination detection in 14 languages, 43 teams, 2,618 submissions. Key findings: hallucination rates vary by language, and annotators disagree strongly on span boundaries. Task format is QA outputs, not summaries — [Vázquez et al. 2025, arXiv 2504.11975](https://arxiv.org/abs/2504.11975v2)
- **Halluscoring 2026:** the first Arabic shared task on hallucination detection plus answer verification, with 13 teams. Best binary-detection AUC was only 0.77 (unseen questions) and 0.767 (unseen LLMs). Task is QA, not summarization — [arXiv 2609.38355](https://arxiv.org/abs/2609.38355)
- **Small encoder detectors are now the strong baseline:** PsiloQA (Oct 2025) built a 14-language span-level dataset labeled by GPT-4o and found that fine-tuned encoders beat uncertainty methods and LLM taggers — [arXiv 2510.04849](https://arxiv.org/html/2510.04849v1). The DeepPavlov 1.1 EACL 2026 demo ships such detectors — [2026.eacl-demo.2](https://preview.aclanthology.org/ingest-eacl/2026.eacl-demo.2.pdf). OmniScore (Apr 2026) distills a frontier LLM judge into encoders under 1B parameters for multilingual multi-dimension scoring, but not factual consistency specifically — [arXiv 2604.05083](https://arxiv.org/html/2604.05083v1)
- **Low-resource effect on detectors (EACL 2026):** detector accuracy drops in low-resource languages (Bengali vs English) are several times smaller than task-accuracy drops. However, detectors **do not transfer cross-lingually without in-language supervision** — [Datta et al., arXiv 2601.16766](https://arxiv.org/abs/2601.16766)
- **Multilingual hallucination rates:** across 30 languages and 11 LLMs (QA), **Hebrew had the highest estimated hallucination rate, 16.81% of tokens**. The detector was also weakest on Hebrew (recall 32.97%, F1 44.19), so the estimate leans heavily on the correction step. The detector was translate-train (FAVA translated with NLLB). Rates did not correlate with resource level — [Islam, Lauscher, Glavaš, arXiv 2502.12769v4](https://arxiv.org/html/2502.12769). Conflicting: MultiWikiQHalluA (2026, 30 European languages, QA) reports higher rates in lower-resource languages such as Icelandic — [arXiv 2605.02504](https://arxiv.org/abs/2605.02504)
- **Multilingual summarization faithfulness benchmarks are few:** HalluVerse-M3 covers English, Arabic, Hindi and Turkish with QA and *dialogue* summarization. Detection degrades in lower-resource languages, and Hindi is worst — [arXiv 2602.06920](https://arxiv.org/html/2602.06920). AraHalluEval (ArabicNLP 2025) gives human-annotated summarization factuality for 12 LLMs with indicators that include "grammar", but no span localization — [2025.arabicnlp-main.12](https://aclanthology.org/2025.arabicnlp-main.12). BanglaSummEval (2026) is a QA-based reference-free metric for Bangla — [arXiv 2602.16843](https://arxiv.org/pdf/2602.16843). Multilingual Self-Taught Faithfulness Evaluators (Jul 2025) train on synthetic multilingual data without human labels — [arXiv 2507.20752](https://arxiv.org/abs/2507.20752v1)
- **Conformal factuality** (Mohri & Hashimoto 2024, background) and its 2025-2026 extensions (multi-group UQ; adaptive conformal, arXiv 2604.13991) are English-only in what I found — [arXiv 2402.10978](https://arxiv.org/html/2402.10978v1); [arXiv 2407.21057](https://arxiv.org/html/2407.21057v2); [arXiv 2604.13991](https://arxiv.org/pdf/2604.13991)

### Inferences
- **Crowded areas:** English summarization metrics (AggreFact-style), generic multilingual QA hallucination span detection (Mu-SHROOM, PsiloQA, Halluscoring, MultiWikiQHalluA), and encoder-vs-LLM-judge comparisons. A paper whose main claim is "a small encoder beats GPT on language X" is no longer novel by itself.
- **Open areas:** (i) *summarization* faithfulness with **linguistically typed** errors in MRLs. Every multilingual benchmark found uses semantic categories (entity, number, fabrication), never morphology. (ii) **Conjunctive vs averaging labels** in a non-English language. (iii) **Reasoning budget x morphology**: does thinking increase or decrease binyan/gender errors? (iv) **Conformal guarantees for non-English verifiers**, which turned up no prior work.
- Islam et al.'s finding that Hebrew is the worst language in a 30-language study is a strong motivating citation for MorphEvalHeb. Their weak Hebrew detector (F1 44) is a direct opening: a Hebrew-native verifier could re-estimate Hebrew hallucination rates.

### Gaps
- I could not open per-language Mu-SHROOM numbers, or check whether Hebrew was among the 14 languages. The overview paper needs a direct read.
- The vendor "hallucination rate 2026" numbers (HHEM ~1-4%) come from non-peer-reviewed blogs and are excluded as evidence.
- I did not find a named "LLM-AggreFact successor" for 2026. Activity seems to have shifted to label-quality critiques (Averaging Bias) and refined splits on SOTA2.

## Q2. Cross-lingual transfer: porting a morphology-aware injection pipeline to Arabic, Amharic, Maltese, Turkish, Finnish

### Takeaway
I found **no multilingual, morphology-aware factual-consistency benchmark**. Morphology benchmarks (MultiBLiMP, IMPACT, MORPHOGEN) test grammaticality or gender generation. Multilingual factuality benchmarks test semantic hallucinations. Joining the two, so that a morphological change counts as a *factual* change and not a grammatical one, appears genuinely open. Hebrew to Arabic (shared Semitic root-and-pattern system) is the most defensible first port.

### Cited Findings
- MultiBLiMP 1.0 (TACL 2026): 101 languages, over 128k minimal pairs for subject-verb agreement (number, person, gender), generated automatically from UD + UniMorph. 42 LLMs were tested. Size and training-data share predict performance, and agreement competence **can weaken after post-training**. A later paper notes it covers agreement only — [arXiv 2504.02768](https://arxiv.org/abs/2504.02768v3); [TACL 2026.tacl-1.10](https://preview.aclanthology.org/credits/2026.tacl-1.10); [arXiv 2610.00540](https://arxiv.org/pdf/2610.00540)
- IMPACT (Jun 2025): unit-test-style inflectional morphology probes for **Arabic, Russian, Finnish, Turkish, Hebrew**, including Arabic reverse gender agreement for numerals and Finnish/Turkish vowel harmony. The 8 LLMs tested struggle outside English, especially at judging ungrammatical examples, and CoT/thinking models can degrade. It is grammaticality judgment, not factuality — [arXiv 2506.23929](https://arxiv.org/abs/2506.23929)
- MORPHOGEN (2026): gender-aware morphological generation in French, Arabic and Hindi. Arabic scores lowest, with a persistent masculine bias in plurals, and models sometimes change the gender of other words to match the speaker — [arXiv 2604.18914](https://arxiv.org/html/2604.18914v1)
- Turkish summarization evaluation with morphosyntactic tokenization (2023, background) correlates better with humans than plain ROUGE, but measures content overlap, not factuality — [Baykara & Güngör, Springer](https://link.springer.com/chapter/10.1007/978-3-031-35320-8_14)
- A cross-language sentiment study found summary-fidelity drops are largest for morphologically complex languages (Finnish and Arabic, 8-12%). This is only a proxy for factuality — [PeerJ CS 3406](https://peerj.com/articles/cs-3406/)
- AraHalluEval includes a "grammar" indicator in summarization factuality but no span localization and no morphology-to-meaning mapping — [arXiv 2509.04656](https://arxiv.org/html/2509.04656v2)

### Inferences
- **Lead W1: "MorphFact-X", a typologically controlled cross-lingual extension.**
  - **Idea:** define a language-independent schema of **meaning-bearing morphological features** (voice/valency, causative, gender/number referent, definiteness/construct, case-role, clitic connectives, evidentiality, negation suffix). Instantiate it in Hebrew, Arabic (Semitic templatic), Turkish/Finnish (agglutinative case/possessive suffixes; Finnish partitive vs accusative changes aspect), and optionally Maltese (Semitic with Latin script, a neat control for script vs morphology).
  - **Reuse:** the UniMorph/UD generator style of MultiBLiMP, but flip the label: a *grammatical* edit that changes *who did what* = unfaithful.
  - **Experiment:** inject into faithful summaries (XL-Sum ar/tr/fi), then evaluate SummaC/FactCG/LLM judges/multilingual encoders per feature. Test whether a Hebrew-trained verifier transfers zero-shot to Arabic (Semitic transfer) vs Turkish.
  - **Ratings:** novelty high; feasibility medium (needs native checkers for about 200 items per language); ACL fit high (a typology + benchmark paper). Effort is 2-4 months.
  - **Risks:** reviewers may call it "MultiBLiMP with a factual label". Defuse this by showing that grammatical-but-unfaithful edits are where NLI detectors fail, unlike ungrammatical edits.
- The MultiBLiMP finding that post-training erodes agreement competence is a hypothesis generator for W3 below: are instruction-tuned summarizers *more* prone to morphology-driven factual errors than base models?

### Gaps
- Amharic and Maltese: I found no factuality or summarization-faithfulness resources in this budget. Feasibility there is unverified (UniMorph covers both, but I did not confirm).
- I did not verify whether IMPACT reports Hebrew-specific numbers. The abstract does not.

## Q3. Human evaluation design: a cheap human-labeled real-error Hebrew test set

### Takeaway
The 2025-2026 norm is **span + category + reason** annotation, scored with span-overlap metrics rather than kappa. Sentence-level fact agreement reaches Krippendorff's alpha of about 0.6. LLM pre-annotation plus human verification is accepted practice, but LLMs over-annotate. Averaging Bias argues that the test set must collect **local (sentence/span) labels and aggregate conjunctively**, not a single global label.

### Cited Findings
- Kasner et al., "LLMs as Span Annotators" (2025, ACL Anthology 2026 listing): each annotation = span + error category + reason. LLMs reach moderate agreement with humans, can match qualified crowdworkers, and cost a fraction as much. Span-matching metrics are used instead of kappa — [arXiv 2504.08697](https://arxiv.org/html/2504.08697v4)
- "Real-World Summarization: When Evaluation Reaches Its Limits": GPT-4o heavily over-annotates summary errors, often with nonsensical reasons, and no LLM reaches human-human agreement — [arXiv 2507.11508](https://arxiv.org/pdf/2507.11508)
- IAA norms: UniSumEval sentence-level fact verification alpha = 0.60, compared with FRANK 0.63 and TofuEval 0.40 as cited there — [arXiv 2409.19898](https://arxiv.org/pdf/2409.19898). A dialogue-summary fine-grained inconsistency study reports pairwise F1 agreement of 66.94% — [arXiv 2406.03487](https://arxiv.org/pdf/2406.03487)
- Mu-SHROOM: strong disagreement on span boundaries is a central finding — [arXiv 2504.11975](https://arxiv.org/abs/2504.11975v2)
- Averaging Bias: global labels are not conjunctive, so local labels are needed — [arXiv 2608.00205](https://arxiv.org/html/2608.00205v1)

### Inferences
- **Lead W2: "HebFaith-Real", a conjunctive, morphology-typed human test set**, built as a contribution in its own right.
  - **Protocol:** sample about 300-500 real summaries from the 14 LLMs on native Hebrew news (HeSum sources) to avoid the machine-translation issue. Pre-annotate with the existing pipeline plus an LLM judge (high recall). Two native annotators then *verify or reject* candidate spans and add misses, labeling span + 26-family type + "meaning changed? y/n".
  - **Analysis:** report token-level span F1 and sentence-level alpha, aiming for at least 0.6 (UniSumEval norm). Report both mean- and min-aggregated document labels, and replicate the Averaging Bias diagnostic in Hebrew.
  - **Cost estimate:** about 40-60 annotator-hours. This is an inference; I found no Hebrew-specific cost source.
  - **Ratings:** novelty medium alone, high when coupled with the conjunctive-vs-averaging analysis in a non-English MRL. Feasibility high. ACL fit high, and it directly fixes the project's weakest point (no human real-error test set).
  - **Risk:** pre-annotation anchoring bias. Mitigate by having a subset annotated blind.

### Gaps
- No published Hebrew span-annotation IAA figures turned up.
- No sources were found on annotator cost or time per summary for Hebrew.

## Q4. Error frequency and generalization: do newer/larger models still make morphology-driven factual errors? Factual minimal-pair benchmarks

### Takeaway
Evidence is indirect but consistent. Morphological competence scales with size and data share but **can regress with post-training** (MultiBLiMP). Thinking/CoT can *hurt* morphology judgments (IMPACT) and grounded faithfulness (Yuan & Zhang). Masculine-default bias persists in Arabic generation (MORPHOGEN). I found **no "BLiMP for factual consistency"**, meaning minimal pairs where the contrast is faithful vs unfaithful to a source and both sides are grammatical.

### Cited Findings
- Size and language data share predict agreement competence, and post-training can weaken it — [MultiBLiMP, arXiv 2504.02768](https://arxiv.org/pdf/2504.02768v2)
- CoT/thinking models can degrade on inflectional morphology probes — [IMPACT, arXiv 2506.23929](https://arxiv.org/abs/2506.23929)
- A larger reasoning budget does not improve, and can hurt, summary factual consistency — [arXiv 2512.03503](https://arxiv.org/abs/2512.03503v2)
- Masculine over-application persists across models in Arabic — [MORPHOGEN](https://arxiv.org/html/2604.18914v1)
- Smaller models hallucinate more, and models supporting more languages hallucinate more (QA, 30 languages) — [arXiv 2502.12769](https://arxiv.org/html/2502.12769)

### Inferences
- **Lead W3: "Scaling and post-training laws of morphology-driven factual errors."**
  - **Experiment:** using the 525 confirmed findings as seeds, generate Hebrew summaries with controlled model families covering sizes, base vs instruct, and thinking on/off with budget sweeps (e.g., Qwen3 0.6B-32B, Gemma 3, DictaLM 3.0). Measure per-family error rates with the verifier plus human spot-check from W2. Fit error rate against log-params and against reasoning budget.
  - **Hypotheses:** (a) a non-monotonic post-training effect, following MultiBLiMP; (b) thinking increases binyan/connective errors, following IMPACT and Yuan & Zhang.
  - **Ratings:** novelty high (no one has done scaling of *morphological factual* errors); feasibility medium (needs local GPU or API budget; the CrowdStrike/ollama constraint means using HF transformers); ACL fit high.
  - **Risk:** the low verifier recall on real errors (9.1%) would contaminate measurements. It must be paired with W2 or with LLM-judge plus human audit.
- **Lead W4: "FactBLiMP-He", factual minimal pairs.**
  - **Idea:** for each source sentence, pair a faithful paraphrase with a minimally edited unfaithful paraphrase (one morpheme changed, still grammatical). Score LLMs by (i) generation log-prob preference conditioned on the source, and (ii) judge accuracy. This separates "the model knows Hebrew morphology" from "the model maps morphology to meaning faithfully". It also gives a cheap, contamination-resistant robustness probe for every new model.
  - **Ratings:** novelty high (BLiMP-style probes exist for grammaticality only); feasibility high (the injection pipeline already produces it); ACL fit medium-high (short paper or resource track).
  - **Risk:** overlap with the existing 4,024-pair benchmark. The framing must emphasize log-prob probing of *generators*, not detectors.

### Gaps
- No direct 2025-2026 measurement of morphology-driven *factual* error rates across model scale was found in any language.
- The Hebrew-specific IMPACT results were not visible.

## Q5. Data-centric novelty: single vs multi-error training, hard negatives, counterfactual augmentation, synthetic-to-real gap

### Takeaway
A sizeable gap between synthetic and real errors is a recurring 2025-2026 finding across factual error detection, self-correction and probing. Injected errors sit in random places, while natural errors sit where models struggle. That is exactly MorphEvalHeb's symptom: AUC 0.992 synthetic vs 9.1% recall on real errors. A *measured, explained* synthetic-to-real gap with a fix such as model-sampled "natural" negatives is a timely contribution.

### Cited Findings
- On real human-text factual corrections, GPT-5.4 reached only 10.6% sentence-level F1, far below its score on synthetic sets. The cause is attributed to implicit knowledge and complex editorial patterns — [arXiv 2606.27959](https://arxiv.org/pdf/2606.27959) (snippet; not fully read)
- Synthetic error injection for self-correction does not transfer to a model's own mistakes, because injected errors are random while natural ones occur where the model struggles — [Lacuna summary](https://lacuna.tiptreesystems.com/work/synthetic-error-injection-fails-to-elicit-self-correction-in-language-models/wrk_52ffe9fd3fc1a7cc3d795fe48d264220) (secondary source; original not verified)
- Truthfulness probes trained on synthetic true/false data generalize poorly to model-generated facts — [arXiv 2505.16520](https://arxiv.org/pdf/2505.16520)
- CECOR (2026) builds correction-oriented synthetic data for factual error correction — [arXiv 2605.02277](https://arxiv.org/html/2605.02277)
- Translationese: over a third of sampled multilingual SFT instances show translationese (ACL 2025). Translated benchmarks can inflate or distort scores — [2025.acl-long.630](https://preview.aclanthology.org/landing_page/2025.acl-long.630.pdf); [arXiv 2610.38788](https://arxiv.org/pdf/2610.38788)

### Inferences
- **Lead W5: "Where do models err? Model-sampled negatives to close the synthetic-to-real gap."**
  - **Idea:** instead of uniformly injecting errors, sample them **where generators are uncertain**: take token positions in real Hebrew summaries where a generator's top-2 alternatives differ only morphologically (e.g., binyan or gender variants), then realize the alternative as the negative. These are "natural-distribution" hard negatives.
  - **Experiment:** compare four training sets (uniform injection; LLM-rewritten hard negatives; model-uncertainty negatives; a mix) on the W2 real test set. Quantify the gap with a domain-classifier / MMD measure between synthetic and real error contexts.
  - **Ratings:** novelty high (no morphology-specific uncertainty-guided negative mining turned up); feasibility medium-high; ACL fit high because it explains the headline weakness.
  - **Risk:** the overlap with planned "activation steering" and "tokenizer" work is small, since this uses only output distributions, but say so explicitly in the paper.
- **Lead W6: single-error curriculum to fix "~12% at 5% FPR".** Order training from multi-error to single-error, or use margin/contrastive losses on minimal pairs (faithful vs one-morpheme edit).
  - **Ratings:** novelty medium (curriculum is common), feasibility high, fit medium. Best as an ablation inside W5, not as a standalone paper.
- **Lead W7: native vs translated test sets as an explicit factor.** Train/test on native Hebrew vs machine-translated "Natural" data and report the translationese gap.
  - **Ratings:** novelty medium (no factuality-detector-specific study was found, but translationese effects are well known), feasibility high, fit medium. Good as a section, not a paper.

### Gaps
- The original paper behind the self-correction claim was not verified (only a secondary summary).
- No study specific to *morphological* synthetic-to-real gaps was found.

## Q6. Applications, and anything surprising in late 2026 to exploit

### Takeaway
The application niches are open largely because Hebrew resources are thin. I found no Hebrew legal or medical summarization benchmark. Hebrew medical NLP exists (HeMed), and DictaLM 3.0 includes legal pretraining data. The most surprising exploitable late-2026 results are **Averaging Bias** (July 2026), **reasoning-budget harm** (ACL Findings 2026), the **end-of-output faithfulness decay** (AACL 2026), and Hebrew ranking worst in a 30-language hallucination-rate study.

### Cited Findings
- No 2025-2026 Hebrew legal/medical summarization dataset was found. HeMed (Dec 2025) is a Hebrew clinical encoder on DictaBERT 2.0 for temporal relations. DictaLM 3.0 (Feb 2026) includes legal and Knesset data. Mevaker (2024) offers audit-report summarization. HeSum (2024) shows ROUGE correlates *negatively* with human judgments in Hebrew — [HeMed arXiv 2512.11502](https://arxiv.org/pdf/2512.11502v1); [DictaLM 3.0 arXiv 2602.02104](https://www.arxiv.org/pdf/2602.02104); [Mevaker arXiv 2403.09719](https://arxiv.org/pdf/2403.09719); [HeSum arXiv 2406.03897](https://arxiv.org/html/2406.03897v3)
- Cross-lingual NLI with premise and hypothesis in different languages stays competitive with monolingual settings for faithfulness checking (2024, background) — [arXiv 2408.00675](https://arxiv.org/html/2408.00675v1)
- Retrieval-based detectors struggle in languages with limited online coverage (Mu-SHROOM participant) — [REFIND / HalluSearch, arXiv 2504.10168](https://arxiv.org/pdf/2504.10168)
- Faithfulness declines toward the end of long outputs — [2026.aacl-long.173](https://aclanthology.org/2026.aacl-long.173.pdf)

### Inferences
Ranked wildcard leads, including the ones above. Ratings: N = novelty, F = feasibility, A = ACL/EMNLP 2027 fit, each 1-5.

| # | Lead | N | F | A | Crowded? |
|---|------|---|---|---|----------|
| W3 | Scaling / post-training / reasoning-budget laws of morphology-driven factual errors | 5 | 3 | 5 | Open |
| W1 | MorphFact-X: typology-controlled cross-lingual morphological factuality (He→Ar→Tr/Fi, Maltese as control) | 5 | 3 | 5 | Open |
| W5 | Uncertainty-guided "natural" morphological negatives to close the synthetic-to-real gap | 4 | 4 | 5 | Partly open (the generic gap is known) |
| W2 | HebFaith-Real: conjunctive span-typed human test set + Averaging Bias replication in an MRL | 3-4 | 5 | 5 | Open for Hebrew; the protocol is standard |
| W4 | FactBLiMP-He: factual minimal pairs to probe *generators* via log-prob | 4 | 5 | 4 | Open |
| W8 | Conformal Hebrew verifier: per-error-family conformal thresholds with coverage guarantees (claim filtering on summaries) | 4 | 4 | 3-4 | Open for non-English; English conformal factuality is busy |
| W9 | Position x morphology: do morphology errors concentrate late in long Hebrew outputs (AACL 2026 decay)? | 4 | 4 | 3 | Open; best as an analysis section |
| W10 | Cross-lingual RAG faithfulness: English/Arabic sources, Hebrew answers; morphology errors introduced by *translation inside generation* | 4 | 3 | 4 | Mostly open; cross-lingual NLI exists |
| W11 | Re-estimating Hebrew hallucination rates with a Hebrew-native verifier vs translate-train detectors (challenging Islam et al.'s 16.81%) | 3 | 4 | 3 | Open; the result could be a striking headline |
| W12 | Domain shift: legal (court rulings/Knesset) and clinical Hebrew summaries, where construct-state and binyan errors flip liability or agency | 4 | 2 | 3 | Open, but data access is the main risk |
| W13 | Speech/OCR pipelines: ASR or OCR errors in Hebrew (missing niqqud, prefix clitics) that create *spurious* morphology-based factual errors; the verifier must not confuse noise with faithfulness errors | 4 | 2 | 3 | Open; costly |
| W6/W7 | Single-error curriculum; native vs translated test factor | 2-3 | 5 | 3 | Crowded as standalone; use as ablations |

Notes:
- **Strongest combined paper:** W2 + W3 + W5. A human-labeled real-error set supports scaling laws over models, and the "natural negatives" fix explains why synthetic training under-detects. This addresses all three listed weaknesses at once.
- **Strongest standalone wildcard:** W1 (typology), if native annotators for Arabic and Turkish are available. Otherwise use W3.
- W8 differentiates the verifier from LLM judges by giving deployable guarantees. Its main risk is that conformal calibration requires the human set from W2.

### Gaps
- I found no Hebrew RAG faithfulness benchmark, no Hebrew ASR/OCR-to-summary factuality study, and no legal/medical Hebrew summarization datasets. Feasibility of W10, W12 and W13 rests on unverified data availability.
- I did not survey NeurIPS/ICLR 2025-2026 datasets and benchmarks tracks systematically, or the MRL/GEM/Eval4NLP 2025-2026 proceedings individually. A targeted Anthology pass may surface overlapping work, especially for W1 and W4.
- Many 2026 arXiv items (2605.*, 2606.*, 2608.*, 2609.*, 2610.*) were read only as abstracts or snippets. Verify the details before citing them in the paper.
