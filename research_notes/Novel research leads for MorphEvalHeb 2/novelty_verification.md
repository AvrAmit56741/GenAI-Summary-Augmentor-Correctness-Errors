# Adversarial novelty check of MorphEvalHeb research leads and verification of flagged sources

Scope note: run on 2026-12-08, with about 40 search and fetch calls in total. About 20 were web searches, several in "extended" mode, and about 18 were full-page fetches (arXiv abs/HTML, ACL Anthology, NeurIPS virtual). The web-search tool summarizes results, so negative findings ("no prior found") mean the searches below did not surface prior work. They do not prove that none exists. Google Scholar and Semantic Scholar were not queried directly. For each lead, "N searches" counts the targeted queries made in this round only.

## Verification of flagged sources

### Takeaway
Of 15 flagged sources, 7 are confirmed as cited. 6 have wrong or overstated details that must be fixed before citing: 2610.18415, 2608.22483, 2511.07689, 2607.07993, 2601.06666 and 2603.15773. Partial checks: 2608.00205 has one number set confirmed and one unverifiable, and Gidi et al. is confirmed but does not include Hebrew. The biggest problems are with **2608.22483**, which does not support the "mean dilutes the critical claim" framing as used, and **2610.18415**, which mainly documents *irrelevant* claims (not "non-claims") being credited as supported.

### Cited Findings

**arXiv 2610.18415: NUMBERS/CLAIM DIFFER.**
- Title: "Do Factuality Methods Make LLMs More Factual? Reproducibility and Fair Comparison". Authors: Pratuat Amatya, Vinay Setty, V Venktesh, Avishek Anand. arXiv preprint submitted 13 Oct 2026; no venue listed. The paper reproduces PPO, GRPO, Dr. GRPO, DPO and KTO factuality methods, and finds that none reproduces in full and none significantly beats the base model. — [arXiv abs](https://arxiv.org/abs/2610.18415)
- What it actually says (full HTML): the FactGRPO reward "counts a claim as correct whenever evidence supports it, even if it is irrelevant to the prompt", and 36% of biography responses contain such claims (§1). "VeriScore credits supported claims even when they are irrelevant or repeated" (§6). In a human audit, annotators judged 24 extracted items "not to be claims at all" (§6), but the paper does not say a reward scored those as supported. The report's wording, "counted non-claims and repeated claims as supported", overstates this. The correct wording is "credited irrelevant (and, for VeriScore, repeated) supported claims". — [arXiv HTML](https://arxiv.org/html/2610.18415)
- Key numbers: FactGRPO biography precision was published as 25.9→47.1 (base→method) but reproduced as 35.8→36.9 (Table 1). Biography F1@K: Base 0.370, FactGRPO 0.383 (Table 3). TruthfulQA accuracy: Base 0.416, FactGRPO 0.231 (Table 2). — [arXiv HTML](https://arxiv.org/html/2610.18415)

**arXiv 2608.22483: CLAIM DIFFERS (does not support the report's use).**
- Title: "Claim-Level Confidence Calibration for Reliable Decision Making with Large Language Models". Authors: Toghrul Abbasli, Kentaroh Toyoda, Yuan Wang, Li Chen. Venue: 5th Workshop on Uncertainty Reasoning and Quantification in Decision Making, at ACM SIGKDD 2026. Submitted 23 Aug 2026. Task: TriviaQA/TruthfulQA calibration, not summarization. — [arXiv abs](https://arxiv.org/abs/2608.22483)
- The only dilution statement is "Mean aggregation dilutes the final-answer signal; restricting extraction to the final answer segment is a practical fix". It is about DeepSeek-R1 chain-of-thought traces (§3 and App. C.6). The paper makes no mean-vs-min comparison and reports no numbers for aggregation. Mean or min is mentioned only as "aggregate ... via mean (or min) when needed" (§2). — [arXiv HTML](https://arxiv.org/html/2608.22483)

**arXiv 2608.00205 ("Averaging Bias"): MAINLY CONFIRMED, with caveats.**
- Title: "Averaging Bias: Human Faithfulness Annotations are not Locally Faithful". Authors: Huajian Zhang, Yiyang Feng, Jiawei Zhou (Stony Brook). arXiv preprint, 31 Jul 2026; no venue. — [arXiv HTML](https://arxiv.org/html/2608.00205v1)
- Mean beats min for all 5 judges on AggreFact-Other and HaluEval, but for only 3 of 5 on AggreFact-CNN and DiverSumm. The AggreFact-CNN 8B judge ties (0.27 vs 0.27), and DiverSumm's 4B judge favors min (0.46 vs 0.41) (Table 2). — [arXiv HTML](https://arxiv.org/html/2608.00205v1)
- Manual-confirmation rates of 77/79/50/89% match Table 4 counts of 10/13, 22/28, 5/10 and 24/27. The "suspicious" percentages (2/40/7/14%) appear only in the text about Figure 4, and their denominators are not given, so they could not be verified. The review covers only summaries flagged by all 5 judges, and the Limitations section says 20 cases per benchmark while §6 says "up to 25". The report's phrase "up to 40% of human-faithful summaries ... were suspicious" is the paper's own text claim and should be cited as such. — [arXiv HTML](https://arxiv.org/html/2608.00205v1)

**arXiv 2609.32407: CONFIRMED (qualify the numbers).**
- Title: "Opening LLM Judges: Recovering Preference Signals Beyond the Final Verdict". Authors: Sourabrata Mukherjee, Sunayana Sitaram. arXiv preprint, 26 Sep 2026. — [arXiv abs](https://arxiv.org/abs/2609.32407)
- The study covers 64 open-weight evaluators and 14 datasets. On LLMBar, for 50 judges, verdicts agreed with humans 0.456 of the time. The probe reached 0.846, and 0.686 after residualizing out surface features (0.507 with shuffled labels). The gain depends on how predictive surface features are (Spearman rho = 0.90), and rubric tasks showed no gain. — [arXiv abs](https://arxiv.org/abs/2609.32407)

**arXiv 2602.18693: CONFIRMED (no numbers available on the abstract page).**
- Title: "Contradiction to Consensus: Dual Perspective, Multi Source Retrieval Based Claim Verification with Source Level Disagreement using LLM". Authors: Md Badsha Biswas, Ozlem Uzuner. arXiv, 21 Feb 2026. It retrieves evidence "for both the original and the negated forms of a claim" from Wikipedia, PubMed and Google, and is evaluated on 4 datasets with 5 LLMs. It is open-domain claim verification, not summaries. — [arXiv abs](https://arxiv.org/abs/2602.18693)

**arXiv 2511.07689: NUMBERS DIFFER SLIGHTLY; quote not found.**
- Title: "Stress Testing Factual Consistency Metrics for Long-Document Summarization". Authors: Zain Muhammad Mujahid, Dustin Wright, Isabelle Augenstein (Copenhagen). arXiv Nov 2025, now published at ACL 2026 (2026.acl-long.1472). — [arXiv HTML](https://arxiv.org/html/2511.07689v1); [ACL 2026 PDF](https://aclanthology.org/2026.acl-long.1472.pdf)
- MiniCheck on LexAbSumm scores **0.84** on Original (not 0.85) and 0.40 on Negated (Table 2). The phrase "assumes a single snippet can support the claim" was **not found** in v1 HTML; the method takes the max over K snippets, and K is never reported. The call for multi-span reasoning is confirmed: "Future work should explore multi-span reasoning..." (§6). Internal inconsistencies are confirmed: Table 1 gives MiniCheck 0.17/0.47 on ScholarQABench/SQuALITY, while Tables 3/4 give 0.32/0.56. — [arXiv HTML](https://arxiv.org/html/2511.07689v1)

**arXiv 2607.07993 (Hallucination Self-Play): NUMBERS DIFFER IN FRAMING.**
- Title: "Hallucination Self-Play: Bootstrapping Reinforced Detector via Evolved Generator". Authors: Shiping Yang, Shining Liang, Weihao Liu, Wenbiao Ding, Linjun Shou, Lu Cheng, Angel X. Chang (SFU, Microsoft, UIC). arXiv, 8 Jul 2026; no venue. — [arXiv HTML](https://arxiv.org/html/2607.07993v1)
- 70.1 is the **RLVR baseline**, not round 0 of self-play. The HSP rounds go 72.9 → 73.8 → 74.3 RAGTruth F1 (+0.5 in round 3), and GPT-4o with CoT scores 74.5. The ablation without gating gives 0% hallucination at reward 1.000 (Table 3), confirmed. Training alternates: each role is frozen while the other trains, rather than both training together. The gate is string-match **plus an LLM alias check** plus spaCy NER. The generator's reward is 1 minus the detector success rate, set to 0 when the detector never succeeds. — [arXiv HTML](https://arxiv.org/html/2607.07993v1)

**arXiv 2601.06666 (InFi-Check): NUMBERS CONFIRMED; description needs fixing.**
- Title: "InFi-Check: Interpretable and Fine-Grained Fact-Checking of LLMs". Authors: Yuzhuo Bai, Shuzheng Si, Kangyang Luo, Qingyi Wang, Wenhao Li, Gang Chen, Fanchao Qi, Maosong Sun (Tsinghua, Fudan, DeepLang AI). arXiv, 10 Jan 2026. — [arXiv HTML](https://arxiv.org/html/2601.06666v1)
- 92.34 (InFi-Checker-Qwen) vs 64.69 (GPT-4o one-shot) is BAcc on the authors' **own InFi-Check-FG benchmark**. On FRANK it is 77.20 vs GPT-4o 74.37 (0-shot) or 74.75 (1-shot). The backbones are Llama-3.1-8B and Qwen3-8B. The typology has 6 categories adapted from FRANK and excludes grammatical errors; FRANK is used as an out-of-distribution test, not as training data. The Sentence Alignment Ratio is strict accuracy divided by normal accuracy, per error type. The report should state the benchmark and that the 92.34 is in-domain. — [arXiv HTML](https://arxiv.org/html/2601.06666v1)

**Gidi et al. (COLM 2026), arXiv 2608.18545: CONFIRMED; Hebrew NOT included.**
- Title: "Shared Circuits for Shared Grammar: Tracing Subject-Verb Agreement Across Languages". Authors: Isabella Gidi, Antonio Almudévar, Core Francisco Park, Naomi Saphra, Ricard Marxer. Accepted to COLM 2026; arXiv 19 Aug 2026. — [arXiv abs](https://arxiv.org/abs/2608.18545)
- The study covers 29 languages and 5 families (BLOOM, Gemma, Llama, Mistral, Qwen). **Neither Hebrew nor Arabic is included**; Turkish and Finnish are. It covers present-tense person/number only, with **no gender agreement**. This strengthens the novelty of a Semitic gender-agreement circuit. — [arXiv HTML](https://arxiv.org/html/2608.18545)

**Morphemes Without Borders, arXiv 2603.15773: CONFIRMED (one detail unsupported).**
- Title: "Morphemes Without Borders: Evaluating Root-Pattern Morphology in Arabic Tokenizers and LLMs". Authors: Yara Alakeel, Chatrine Qwaider, Hanan Aldarmaki, Sawsan Alqahtani. "Accepted at LREC 2026"; arXiv 16 Mar 2026. It covers 7 Arabic-centric and multilingual LLMs, and the abstract says "tokenizer morphological alignment is not necessary nor sufficient for morphological generation" verbatim. The abstract does **not** say the models are "instruction-tuned", and it gives no per-model numbers. — [arXiv abs](https://arxiv.org/abs/2603.15773)

**arXiv 2603.20172: CONFIRMED.**
- Title: "Measuring Faithfulness Depends on How You Measure: Classifier Sensitivity in LLM Chain-of-Thought Evaluation". Author: Richard J. Young (UNLV / DeepNeuro AI). arXiv, 20 Mar 2026. On the same 10,276 influenced cases: regex 74.4%, regex+LLM pipeline 82.6%, and Claude Sonnet 4 judge 69.7% (a stricter criterion). This is about CoT faithfulness to hints, not summary faithfulness. — [arXiv HTML](https://arxiv.org/html/2603.20172v1)

**arXiv 2610.00406: CONFIRMED (add the judge and method).**
- Title: "LLM-as-a-Judge for Low-Resource Languages: Adapting Ragas and Comparative Ranking for Romanian". Authors: Claudiu Creanga, Liviu P. Dinu. arXiv, 30 Sep 2026. The 94%→84% is **Gemini 3 Pro** with the Ragas-style granular decomposition, Faithfulness, in English vs Romanian (Table 1; §7). Gemini 2.5 Pro reaches 96% on Romanian Faithfulness, so the drop is judge-specific. The setting is RAG, not summarization. — [arXiv HTML](https://arxiv.org/html/2610.00406)

**NeurIPS 2026 decodability-vs-use (virtual/2026/162668): CONFIRMED, but it is an affinity-workshop poster.**
- Title: "Decodable Is Not Necessarily Used: Probe Regularization Controls the Causal Relevance of Belief-State Representations in Transformers". Author: Prasanth K. **Poster at the GlobalSouthAI Affinity Event** (7 Dec 2026), not the main track. Setting: toy transformers on HMM processes (Mess3, Even Process). Belief is decodable at R² ≈ 0.99 from many subspaces, but causal efficacy β ranges from ≈0 to ≈0.85 ("two orders of magnitude"). Ridge regularization shifts probes toward functional directions. The report should not call it a "NeurIPS 2026 paper" without qualification. — [NeurIPS virtual](https://neurips.cc/virtual/2026/162668)

**MAFEX (SIGTURK 2026): CONFIRMED.**
- Title: "Beyond the Token: Correcting the Tokenization Bias in XAI via Morphologically-Aligned Projection". Authors: Muhammet Anil Yagiz, Fahrettin Horasan. Second Workshop on NLP for Turkic Languages (SIGTURK 2026), Rabat, March 2026, pp. 228–235, DOI 10.18653/v1/2026.sigturk-1.19. The paper names TMM and frames attribution as a linear projection from token to morpheme basis. It reports average F1@1 of 91.25% vs 13.75% for IG/SHAP/DeepLIFT on an N=20 benchmark, with Turkish models (BERTurk, BERTurk-Sentiment, Cosmos-BERT, Kumru-2B). — [ACL Anthology](https://aclanthology.org/2026.sigturk-1.19)

### Inferences
- The two snippet-only sources used to motivate worst-claim aggregation (2608.22483, and 2610.18415 for the "non-claims" phrasing) are weaker than the report implies. For aggregation, cite SummaC, TRUE and Averaging Bias instead (see Lead 2).
- Several "2026 papers" are workshop or affinity posters or unreviewed preprints. Venue status should be stated in the paper.

### Gaps
- The 2/40/7/14% figures in Averaging Bias could not be checked because the Figure 4 data was not readable.
- The Morphemes Without Borders per-model numbers and the 2602.18693 accuracy numbers were not read (the PDFs were not fetched).
- The final ~27–37k characters of the 2608.00205 and 2610.18415 HTML were not read.

## Lead 1: Morphological-counterfactual margin / contrast-set scoring with an encoder verifier

### Takeaway
**Partially done** (cite BUMP, SummEdits, CoCo and the FFLM-style probability-change work; differentiate by using automatically generated, language-specific morphological neighbors as an *inference-time scoring rule* for an encoder verifier, rather than as a meta-evaluation set). No paper scoring f(A,S) − max_k f(A,S′_k) was found after 4 searches.

### Cited Findings
- BUMP has 889 human-written unfaithful minimal pairs (one error each) on CNN/DM for meta-evaluating faithfulness metrics. ROC AUC is 50–70%, vs 70–84% on prior benchmarks. This is meta-evaluation, not a scoring rule. — [BUMP, ACL 2023](https://arxiv.org/pdf/2212.09955)
- "Do Automatic Factuality Metrics Measure Factuality?" pairs inconsistent summaries with minimally edited corrections, and shows that metrics can be gamed and react to superficial edits. — [arXiv 2411.16638](https://arxiv.org/html/2411.16638v4)
- CoCo scores consistency through counterfactual estimation: it compares generation probability with and without key source information, for generative LMs. — [CoCo, Findings EMNLP 2021](https://aclanthology.org/2021.findings-emnlp.10.pdf)
- A 2026 counterfactual-prompting paper argues that perturbation effects should be compared with a null distribution from meaning-preserving perturbations. This supports random-edit controls for the margin. — [arXiv 2605.01048](https://arxiv.org/pdf/2605.01048)

### Inferences
- The idea of minimal pairs of summaries is established for meta-evaluation (BUMP, SummEdits). The new parts are (a) using the verifier's ranking of S among its own morphological neighbors as the score, and (b) morphology-typed neighbors in an MRL. The paper must cite BUMP and SummEdits explicitly to avoid a "not novel" review.

### Gaps
- OpenReview, Semantic Scholar and Google Scholar were not queried directly.

## Lead 2: Worst-claim aggregation (min / soft-min / noisy-OR / MIL) compared on the same verifier for single-error sensitivity

### Takeaway
**Partially done** (cite SummaC and TRUE; differentiate by adding soft-min, noisy-OR and learned MIL, and by stratifying by number of injected errors with a single-error headline). The basic min-vs-mean operator comparison on one NLI model already exists in SummaC. Nobody was found to have evaluated it for single-error sensitivity or with noisy-OR or MIL, after 3 searches.

### Cited Findings
- SummaC-ZS compares min, mean and max operators over the NLI pair matrix on the same model. Max for operator 1 with mean for operator 2 was best, and min variants scored lowest in its table. — [SummaC, TACL 2022](https://direct.mit.edu/tacl/article/doi/10.1162/tacl_a_00453/109470/SummaC-Re-Visiting-NLI-based-Models-for)
- TRUE notes that taking the minimum instead of the average could remedy missed contradictions in a small part of the text, "with the price of having more false-negatives". — [TRUE, NAACL 2022](https://aclanthology.org/2022.naacl-main.287.pdf)
- A factuality-evaluation paper (EMNLP 2023) found mean-max correlated better with humans than min-max, because averaging removes alignment-estimator noise. — [aclanthology 2023.emnlp-main.390](https://aclanthology.org/2023.emnlp-main.390.pdf)
- Averaging Bias shows that human global labels track the mean, so mean-aggregation's advantage in human correlation may be an artifact of the labels. — [arXiv 2608.00205](https://arxiv.org/html/2608.00205v1)
- Max vs noisy-OR pooling in MIL: noisy-OR failed to localize in sequence tasks with correlated instances. This is a risk for noisy-OR over summary sentences. — [arXiv 1804.01146](https://arxiv.org/pdf/1804.01146)

### Inferences
- The report's claim that no paper compares mean, min, noisy-OR, soft-min and MIL on the same verifier holds for the full set. But SummaC (min/mean/max) and TRUE (min) must be cited as partial prior. The defensible novelty is the single-error-stratified evaluation, combined with Averaging Bias's argument that human-correlation benchmarks are biased toward mean.

### Gaps
- No search covered MIL applied specifically to summary factual consistency beyond HaMI (from the first round).

## Lead 3: Mask-then-retrieve evidence for contradicted claims; minimal evidence sets for fused summary sentences

### Takeaway
Mask-then-retrieve: **partially done** (cite Mask-to-Correct+ at ACL 2026 and SuCEA; differentiate by masking for *retrieval and verification* of contradicted summary claims, using lemma anchors in an MRL with oracle pre-edit evidence). Minimal evidence sets: **partially done** (cite InFusE; differentiate by greedy lemma-coverage sets scored by set-F1 against pipeline gold). 2 searches.

### Cited Findings
- Mask-to-Correct+ (Santra, Sharma, Ghosh, Basuchowdhuri; ACL 2026 long, pp. 3808–3825) uses diversity-aware masking to find erroneous claim spans, then corrects them with retrieved evidence, reporting up to 14% SARI improvement. It is a correction method; the abstract does not say whether the masked claim is the retrieval query. — [ACL 2026](https://aclanthology.org/2026.acl-long.175/)
- SuCEA decomposes and edits adversarial claims to improve retrieval. — [arXiv 2506.04583](https://arxiv.org/html/2506.04583v1)
- InFusE (fine-grained NLI for summary faithfulness) uses a variable premise size, because "one document sentence will not contain enough content to entail a summary sentence" in fused sentences. This is the direct prior for minimal evidence sets. — [arXiv 2402.17630](https://ar5iv.labs.arxiv.org/html/2402.17630)
- Summary-source alignment work reports that 60–85% of summary sentences fuse one or two source sentences. — [The Power of Summary-Source Alignments](https://arxiv.org/html/2406.00842v1)
- Contradiction to Consensus retrieves for the claim and its negation. — [arXiv 2602.18693](https://arxiv.org/abs/2602.18693)

### Inferences
- The report's evidence section must add InFusE (which is missing) and Mask-to-Correct+. Without them, a reviewer could reasonably say "already done".

### Gaps
- The Mask-to-Correct+ full text was not read, so whether its retrieval uses the masked claim is unconfirmed.

## Lead 4: "Encoded but not used" causal analysis of a factual-consistency / NLI encoder classifier

### Takeaway
**Partially done in general (causal NLI analysis); novel for factual-consistency verifiers** (no mechanistic study of FactCC/AlignScore/MiniCheck-style classifiers found after 2 searches). Cite Geiger et al., amnesic and interventional probing, Rozanova et al., and Mukherjee & Sitaram.

### Cited Findings
- Causal-abstraction analysis of a BERT NLI model on MQNLI argues that probes can find information with no effect on output. — [Geiger et al. 2021](https://ar5iv.labs.arxiv.org/html/2106.02997)
- Interventional probing on NLI (2023) and "How Reliable are Causal Probing Interventions?" (2024) are methods to cite for amnesic/LEACE caveats. — [arXiv 2304.10346](https://ar5iv.labs.arxiv.org/html/2304.10346); [arXiv 2408.15510](https://arxiv.org/pdf/2408.15510)
- Rozanova et al. (2024) estimate causal effects of heuristics vs intended reasoning in BERT-like NLI models. — [arXiv 2404.02622](https://arxiv.org/html/2404.02622v1)
- The AlignScore authors state that the metric "is hard to interpret" and name span-level interpretability as future work. No mechanistic follow-up was found. — [AlignScore](https://arxiv.org/pdf/2305.16739)
- LLM judges: verdicts wrong while probes recover signal (0.456 vs 0.846 on LLMBar). — [arXiv 2609.32407](https://arxiv.org/abs/2609.32407)

### Inferences
- The gap holds specifically for summary factual-consistency encoder classifiers and for single-error misses. Causal NLI analysis is not new, so frame the contribution as the target model and the minimal-pair-driven failure mode, not the method.

### Gaps
- No ACL Anthology full-text search on "FactCC probing" or "SummaC interpretability" was done.

## Lead 5: RMSNorm / pre-norm zero-attribution degeneracy for activation×gradient methods

### Takeaway
**Partially done** (cite Ali et al., ICML 2022, which shows LayerNorm and attention break Gradient×Input conservation and cause "relevance collapse"; differentiate by the exact degree-0 homogeneity / Euler argument for RMSNorm at the norm input). Folklore risk is high. 2 searches.

### Cited Findings
- Ali et al. name attention heads and LayerNorm as the main reasons Gradient×Input explanations are unreliable. Conservation "is never satisfied" and breaks strongly when ε is small relative to Var[x]. They fix it with LRP rules that detach the normalization. — [XAI for Transformers, ICML 2022](https://arxiv.org/abs/2202.07304)
- The RMSNorm paper states the gradient is invariant to input scaling. — [Zhang & Sennrich 2019](https://arxiv.org/pdf/1910.07467)
- The scale-invariance with ε>0 is only approximate. — [rmsnorm gradient note](https://yueyiming2009.github.io/ai-learning/rmsnorm-gradient.html)
- HiLRP (2026) uses a LayerNorm identity rule with a detached denominator in ViTs (snippet only). — [arXiv 2609.01282](https://arxiv.org/pdf/2609.01282)

### Inferences
- Euler's identity gives Σᵢ xᵢ ∂f/∂xᵢ = 0 only for the *sum* over coordinates, at ε=0. Per-coordinate attributions need not be zero. The proposition in the paper must be stated for the summed (total) attribution at the norm input, with the ε caveat. Otherwise it is wrong.

### Gaps
- No source states the RMSNorm Euler result explicitly. It remains the authors' derivation.

## Lead 6: Tokenization segmentation interventions on factual / morphological generation errors

### Takeaway
**Partially done** (cite "Improbable Bigrams", where alternative tokenization cut hallucinations by about 90% for specific phrases in Llama 3.1, plus Broken Tokens and Morphemes Without Borders; differentiate by decision-point log-prob interventions on *morphological factual* errors with non-decisive-split controls). 2 searches.

### Cited Findings
- Using alternative tokenization for improbable byte-level bigrams reduced hallucinations by about 90% in Llama 3.1. This is a direct segmentation intervention on hallucination, but for glitch-like incomplete tokens, not morphology. — [arXiv 2410.23684](https://arxiv.org/html/2410.23684v2)
- Broken Tokens: random 50% non-canonical splits cause only about 5–15% degradation; robustness arises in instruction tuning. — [arXiv 2506.19004](https://arxiv.org/pdf/2506.19004)
- Non-canonical robustness varies by language and is worse with higher fragmentation. — [arXiv 2607.26831](https://arxiv.org/pdf/2607.26831)
- In Arabic, alignment metrics (Morpheme F1, MCR) show zero or weak negative correlation with generation (search summary of Morphemes Without Borders). — [arXiv 2603.15773](https://arxiv.org/pdf/2603.15773)
- "The Alignment Paradox" argues that BPE splitting of rare entities steers decoding onto wrong paths (snippet only; hypothesis). — [arXiv 2609.32617](https://arxiv.org/pdf/2609.32617)

### Inferences
- "None was found" in the report should be softened: tokenization interventions on hallucinations exist (2410.23684). The open part is morphological *factual* errors and the within-verifier isolated-vs-fused comparison.

### Gaps
- 2609.32617 was not fetched.

## Lead 7: Probe-gated steering for grammatical agreement

### Takeaway
**Partially done; the most at-risk lead.** Token-level conditional and gated steering exists (GAPS, DSAS), and one paper flips a subject-verb-agreement axis during generation (ACE, NeurIPS 2026). Differentiate by Semitic *gender* agreement, gating by an *error* probe, and a powered side-effect audit. 1 search plus 2 fetches.

### Cited Findings
- GAPS: dimension-level gates for token-level conditional activation steering, a scalar gate in [0,1] per step; tested on toxicity and concept removal. — [arXiv 2609.01878](https://arxiv.org/pdf/2609.01878)
- DSAS (Ferrando, Suau, Gonzàlez, Rodriguez; v2 Jul 2026) computes context-dependent per-token scaling and intervenes "strongly only when undesired behavior is detected"; tested on toxicity and diffusion. The abstract does not say a probe is used. — [arXiv 2512.03661](https://arxiv.org/abs/2512.03661)
- "Transformers converge to invariant algorithmic cores" (Schiffman; NeurIPS 2026): one steerable axis for subject-verb agreement in six LMs; "Flipping this axis inverts grammatical number throughout open-ended generation". Gating was not mentioned in the abstract. A search summary claimed a per-token gate based on the probability mass on agreement verbs, but the fetched abstract did not confirm it. — [arXiv 2602.22600](https://arxiv.org/abs/2602.22600)
- A medical-LLM study found that a probe trained on last-token states was poorly calibrated on intermediate tokens, so probe-gated steering partly collapsed into always-on steering. This is a direct risk for the proposed design. — [arXiv 2605.05715](https://arxiv.org/pdf/2605.05715)
- Tense and aspect steering applied at every token risked degeneration. — [arXiv 2509.12065](https://arxiv.org/pdf/2509.12065)
- Gidi et al. exclude Hebrew, Arabic and gender. — [arXiv 2608.18545](https://arxiv.org/html/2608.18545)

### Inferences
- The report's claim that "token-level gating by an agreement-error probe was not found" is narrowly true, but GAPS, DSAS and 2602.22600 make the method incremental. The novelty must rest on Hebrew gender, binyan and construct state, and on the side-effect audit.

### Gaps
- The 2602.22600 full text was not read to confirm or rule out per-token gating.

## Lead 8: Self-play / adversarial RL generator of linguistically verified minimal errors

### Takeaway
**Partially done** (cite HSP 2607.07993, RADAR 2601.03981 and FactEdit; differentiate by a morphological-analyzer-verified reward, single-feature edits, an encoder detector and an MRL). No morphology-verifiable adversarial generator was found after 1 search plus the HSP fetch.

### Cited Findings
- HSP: an alternating generator and detector for RAG hallucination with gating, with numbers as verified above. — [arXiv 2607.07993](https://arxiv.org/html/2607.07993v1)
- RADAR: a generator rewrites articles with factual perturbations against a retrieval-augmented detector, using natural-language critiques instead of scalar rewards because SeqGAN-style RL is unstable. — [arXiv 2601.03981](https://arxiv.org/html/2601.03981v1)
- FactEdit: adversarial infilling-LM error generation for post-editor training, with about +11 (CNN/DM) and +31 (XSum) factuality. — [arXiv 2210.12378](https://arxiv.org/pdf/2210.12378)
- Chen et al. 2021: adversarial transformations for meta-evaluating summary factuality metrics. — [Findings EMNLP 2021](https://aclweb.org/anthology/2021.findings-emnlp.179.pdf)

### Inferences
- The report must cite RADAR and FactEdit in addition to HSP.

### Gaps
- No search covered "red-teaming hallucination detectors" specifically.

## Lead 9: Scaling laws for morphological factual errors

### Takeaway
**Novel as framed** (no study of *factual* morphological error rates vs scale, post-training or reasoning budget after 2 searches). Adjacent work: agreement accuracy improves with scale but errors persist (SCiL 2023); post-training amplifies confident hallucinations (2609.32617, snippet); reasoning budget vs summary factuality (Yuan & Zhang, from the first round).

### Cited Findings
- Agreement accuracy rises with model size, but even the largest models err, with non-human error patterns. — [SCiL 2023](https://aclanthology.org/2023.scil-1.24.pdf)
- Morphological performance depends on architecture, size and instruction tuning, across 10 languages (EMNLP 2025). — [2025.emnlp-main.1384](https://aclanthology.org/anthology-files/pdf/emnlp/2025.emnlp-main.1384.pdf)
- Turkish and Finnish accuracy drops sharply with morphological complexity. — [arXiv 2410.12656](https://arxiv.org/pdf/2410.12656v1)
- An ACL 2026 paper reports errors in gender-inflected verbs in Hindi and gender-agreement gaps in Arabic. — [2026.acl-long.105](https://aclanthology.org/2026.acl-long.105.pdf)
- Post-training amplifies confident hallucinations (title and snippet only). — [arXiv 2609.32617](https://arxiv.org/pdf/2609.32617)

### Inferences
- These cover grammaticality vs scale, not faithfulness, so the "first scaling study of morphological factual errors" claim survives this check.

### Gaps
- 2026.acl-long.105 and 2609.32617 were not read in full.

## Lead 10: Cross-lingual morphology-aware factuality benchmark (Arabic / Turkish / Finnish)

### Takeaway
**Novel as framed** (no benchmark with morphology-typed factual error categories found after 2 searches). Multilingual hallucination benchmarks covering Arabic and Turkish exist but use semantic categories. Cite HalluVerse25, HalluVerse-M3, AraHalluEval and PerHalluEval.

### Cited Findings
- HalluVerse25: fine-grained hallucination types for English, Arabic and Turkish; Turkish weakest, attributed to morphological richness and resources. — [arXiv 2503.07833](https://www.alphaxiv.org/abs/2503.07833v1)
- HalluVerse-M3: English, Arabic, Turkish and Hindi. — [arXiv 2602.06920](https://arxiv.org/html/2602.06920)
- AraHalluEval: Arabic summarization and QA with categories such as entity, value, fabrication and inference, using native-speaker annotation. — [arXiv 2509.04656](https://arxiv.org/pdf/2509.04656)
- PerHalluEval (Persian) includes a summarization detection task. — [arXiv 2509.21104](https://arxiv.org/pdf/2509.21104)
- In HalluBench's Turkish analysis, F1 and embedding scores stay high while exact match drops in Turkish. — [HalluBench](https://cdn.techscience.cn/files/cmc/2026/TSP_CMC-88-3/TSP_CMC_81260/TSP_CMC_81260.pdf)

### Inferences
- AraHalluEval is the closest Arabic summarization competitor and must be cited. Its categories are semantic, not morphological.

### Gaps
- No Finnish factuality benchmark was found. Maltese was not searched.

## Lead 11: Hebrew summarization factuality benchmarks or metrics of any kind

### Takeaway
**Novel (no Hebrew summarization factuality benchmark or metric found after 4 searches).** Hebrew summarization resources exist but evaluate with ROUGE, BERTScore, overall human ratings or a GPT-4 judge, not faithfulness-specific labels.

### Cited Findings
- HeSum (Mondshine, Paz-Argaman, Achi Mordechai, Tsarfaty; Findings ACL 2024 / LoResMT 2024): about 10k Hebrew news article-summary pairs, evaluated with ROUGE and BERTScore plus human evaluation of 186 summaries by 7 experts. ROUGE correlates negatively with human scores. — [HeSum](https://arxiv.org/html/2406.03897v1); [ACL Anthology](https://aclanthology.org/2024.findings-acl.381)
- DictaLM 2.0: summarization evaluated on 75 Hebrew news documents with GPT-4 as judge. — [arXiv 2407.07080](https://arxiv.org/pdf/2407.07080)
- Dicta-LM 3.0 includes summarization in its chat benchmark suite. The summarization metric could not be confirmed. — [arXiv 2602.02104](https://arxiv.org/abs/2602.02104)
- Multilingual NLI hallucination metrics fail on single-fact hallucinations and in lower-resource languages. — [Comparing Hallucination Detection Metrics for Multilingual Generation](https://api.semanticscholar.org/CorpusID:267740651)
- Hebrew had the highest estimated hallucination rate in a 30-language QA study (first round, not re-verified here). — [arXiv 2502.12769](https://arxiv.org/pdf/2502.12769)

### Inferences
- MorphEvalHeb's claim to be the first Hebrew summary factual-consistency metric and benchmark survives this check. HeSum and the DictaLM evals must be cited as the closest Hebrew work.

### Gaps
- The Dicta-LM 3.0 summarization metric was not read. Hebrew-language venues (ISCOL) and the Hebrew LLM leaderboard were not searched.
