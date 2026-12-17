# Scaling single-case mechanistic studies of Hebrew summary errors to population-level claims

Scope: how to get from 11 single-case causal studies (plus an 84-item, 8-checkpoint minimal-pair audit) to general, statistically valid claims about why LLMs make morphologically carried factual errors. The target setup is a single Mac running 1.7B-8B open models.

Source-status note: items marked [verified] were checked by search or fetch in this session. Items marked [memory] are well-known primary papers cited from prior knowledge with their canonical URLs, and their specific numbers were not re-fetched. The report writer should treat [memory] numbers as needing a spot check before they go into a paper.

---

## Q1. Harvesting many naturally occurring errors from the model that actually erred (no proxy)

### Takeaway
The standard recipe has four steps:
1. Have the open models themselves generate many summaries per article.
2. Flag candidate errors automatically with an NLI or LLM judge.
3. Keep only human-verified, span-level errors.
4. Run every causal analysis on the generating model, with the exact prompt, prefix and decoding settings.

RAGTruth and FaithBench show this is feasible at the scale of thousands of responses. They also show that automatic detectors are weak on the hard cases (about 50% accuracy on FaithBench), so human verification stays necessary.

### Cited Findings
- RAGTruth (Niu et al., ACL 2024) contains about 18,000 naturally generated RAG responses (summarization, QA and data-to-text) from open and closed LLMs. Each was hand-annotated at the case and word/span level, including hallucination intensity. A Llama-2-13B detector fine-tuned on it was competitive with prompted GPT-4 detection. Span-level detection is still described as hard. [verified] — [RAGTruth, arXiv 2401.00396](https://arxiv.org/abs/2401.00396); [ACL Anthology](https://aclanthology.org/2024.acl-long.585)
- FaithBench (Bao et al., NAACL 2025) has summaries from 10 LLMs in 8 families, taken from the Vectara Hallucination Leaderboard and expert-annotated at span level with reasons. Its labels include gray-area classes ("questionable", "benign"), on which inter-annotator agreement is low. The authors kept only samples where popular detectors disagreed. On those, detectors score about 50% accuracy, and the best F1-macro is 55%. [verified] — [FaithBench, arXiv 2410.13210](https://arxiv.org/abs/2410.13210); [ACL Anthology](https://aclanthology.org/2025.naacl-short.38)
- Lookback Lens (Chuang et al., EMNLP 2024) detects contextual hallucinations from attention maps alone. Each head computes the ratio of attention on the context to attention on newly generated tokens, and a linear classifier is trained on those ratios. It matches detectors that use hidden states or text entailment. Classifier-guided decoding cut hallucination on XSum by 9.6% (LLaMA-2-7B-Chat), and a detector trained on 7B transfers to 13B without retraining. This is a cheap white-box signal for screening many generations from your own open models. [verified] — [arXiv 2407.07071](https://arxiv.org/abs/2407.07071)
- Self-consistency-based detection (SelfCheckGPT: sample N responses and check whether a claim is supported across them) and semantic entropy (Farquhar et al., Nature 2024: cluster sampled answers by bidirectional entailment, then compute entropy) are the standard repeated-sampling detectors. [memory] — [SelfCheckGPT, arXiv 2303.08896](https://arxiv.org/abs/2303.08896); [Farquhar et al. 2024, Nature](https://www.nature.com/articles/s41586-024-07421-0)

### Inferences
- A harvest pipeline that fits a Mac:
  1. Take M Hebrew articles (for example 300-500) and generate K summaries each from DictaLM-3.0-1.7B and Qwen3-8B. Use temperature 0.7 for diversity plus one greedy run, and log the seed, sampling parameters and exact token IDs.
  2. Align each summary sentence to source sentences.
  3. Run a Hebrew-capable NLI or LLM judge, using the project's existing correctness-error finder, to flag spans.
  4. Filter cheaply for minimal-pair-able errors: the flagged span differs from an aligned source span by one morpheme or function word (negation, preposition, verb lemma, agreement feature).
  5. Have a human verify the surviving candidates.
- Because each error comes from the model you can run, store the full prefix token IDs. The teacher-forced margin, logit lens, ablation and patching then run on the actual erring forward pass, which removes the proxy problem behind 7 of the 11 current cases.
- Given FaithBench's roughly 50% detector accuracy on hard cases, budget human verification for every candidate that enters the causal set. The judge is a recall filter, not ground truth.

### Gaps
- I found no published harvest of naturally occurring Hebrew summarization errors from open models, and no published Hebrew NLI/LLM-judge accuracy for summarization faithfulness.
- I could not find published base rates for how often 1.7B-8B models make morphologically carried factual errors per summary. This needs a pilot to set M and K.

---

## Q2. Counterfactual source and article editing designs for testing hypotheses at scale

### Takeaway
Four families of designs translate directly to this project:
1. Rule-based semantic perturbations of summaries or sources: FactCC transformations (entity swap, negation, pronoun swap) and SummEdits-style edits.
2. Counterfactual context-conflict datasets: CounterFact, entity substitution in contexts, and the in-context counterfactuals in "Competition of Mechanisms."
3. Templated minimal pairs with controlled attractors (SyntaxGym, CLAMS, MultiBLiMP).
4. Generation-mode decomposition via source ablation (Xu & Durrett 2021) and prior versus posterior controls (Cao et al. 2022).

Each design turns one hypothesis into a factorial manipulation applied to many articles.

### Cited Findings
- Xu & Durrett (ACL 2021) ablate the input to sort each decoder decision into a generation mode (language-model-like versus input-reliant), then apply attribution only to the input-dependent decisions. They compare attribution methods by content selection and by whether the predicted token is reconstructed under input perturbation. This is the closest published precedent for the project's source-ablation and zero-context controls, run over many tokens rather than one case. [verified] — [Xu & Durrett 2021](https://aclanthology.org/2021.acl-long.539); code: jiacheng-xu/sum-interpret
- Cao, Dong & Cheung (ACL 2022) classify hallucinated entities with an entity's prior probability (a pretrained LM without the source) and posterior probability (a fine-tuned summarizer with the source). This is the population-level version of the project's zero-context prior control. [verified] — [Cao et al. 2022](https://aclanthology.org/2022.acl-long.236)
- Ortu et al. (ACL 2024) put counterfactual statements in context and trace how a "factual" (memorized) mechanism competes with an in-context "counterfactual" mechanism, using logit inspection and attention modification. A few attention-head positions control the strength of the factual mechanism. A 2025 reproducibility study confirms that attention blocks drive the competition, with patterns that persist from GPT-2 small to Pythia-6.9B. [verified] — [Ortu et al. 2024](https://aclanthology.org/2024.acl-long.458/); [reproduction, arXiv 2506.22977](https://arxiv.org/pdf/2506.22977)
- Zhang & Nanda (ICLR 2024) find that the corruption method changes localization. Gaussian-noise corruption (as in ROME causal tracing) and symmetric token replacement (STR, in-distribution minimal-pair counterfactual prompts) can give inconsistent localization and circuit results. They recommend STR, and their experiments use models up to 6B. Heimersheim & Nanda recommend at least one metric that is continuous and roughly linear in logits (logit difference or log-prob). [verified] — [arXiv 2309.16042](https://arxiv.org/abs/2309.16042); [arXiv 2404.15255](https://arxiv.org/abs/2404.15255)
- MultiBLiMP 1.0 has over 128,000 minimal pairs in 101 languages for subject-verb agreement (person, number, gender), built automatically from Universal Dependencies and UniMorph (TACL 2026). Its related-work section states that CLAMS covers Hebrew subject-verb agreement, along with English, German, Italian and Russian. [verified] Whether MultiBLiMP itself includes Hebrew was not confirmed: the Hugging Face page did not render. — [MultiBLiMP, arXiv 2504.02768](https://arxiv.org/abs/2504.02768); [TACL](https://aclanthology.org/2026.tacl-1.10)
- CLAMS (Mueller et al., ACL 2020) adapts the Marvin & Linzen agreement templates, including attractor configurations, to Hebrew among other languages. [memory] — [arXiv 2005.04588](https://arxiv.org/abs/2005.04588)
- SyntaxGym (Gauthier et al., ACL 2020 demos) formalizes targeted evaluation as "test suites": controlled items crossed with conditions, scored by surprisal at a critical region, with a success criterion that must hold per item. [memory] — [SyntaxGym](https://aclanthology.org/2020.acl-demos.10)
- FactCC (Kryscinski et al., EMNLP 2020) builds synthetic inconsistent claims with rule-based transformations: entity, number and pronoun swap, sentence negation, paraphrase and noise. These map onto the project's negation-drop and agreement error types. SummEdits (Laban et al., EMNLP 2023) makes cheap, high-agreement factual-consistency benchmarks from minimal edits to seed summaries. [memory] — [FactCC, arXiv 1910.12840](https://arxiv.org/abs/1910.12840); [SummEdits, arXiv 2305.14540](https://arxiv.org/abs/2305.14540)
- CounterFact / ROME (Meng et al., NeurIPS 2022) is a templated dataset of counterfactual subject-relation-object assertions, with paraphrase and neighborhood prompts for testing generalization and specificity. Longpre et al. (EMNLP 2021) substitute answer entities in the context to create knowledge conflicts and measure whether models follow the context or their memory. Hase et al. (NeurIPS 2023) find that causal-tracing localization does not predict which layer is best to edit. This is a caution against reading single-case tracing peaks as "the mechanism." [memory] — [ROME, arXiv 2202.05262](https://arxiv.org/abs/2202.05262); [Longpre et al., arXiv 2109.05052](https://arxiv.org/abs/2109.05052); [Hase et al., arXiv 2301.04213](https://arxiv.org/abs/2301.04213)
- Agreement attraction in LMs is graded and depends on configuration. Arehalli & Linzen found that LSTMs reproduce human attraction in only 3 of 6 classic experiments. A 2023 study finds attraction effects only with plural attractors, matching human markedness. A 2026 study finds that transformers fit human attraction for prepositional-phrase configurations but degrade on object-extracted relative clauses. Human Hebrew data (Cartner, Dillon, Meltzer-Asscher, Keshev) shows gender and number attraction at similar rates. [verified] — [Arehalli & Linzen](https://escholarship.org/content/qt7782c9vz/qt7782c9vz.pdf); [arXiv 2311.16978](https://arxiv.org/pdf/2311.16978); [arXiv 2603.16574](https://arxiv.org/html/2603.16574v1); [TAU poster](https://en-humanities.tau.ac.il/linguistics/allnews/cartneretal_poster)

### Inferences
Concrete designs for the project's hypotheses:
- **H-attract ("a distractor entity near the subject causes agreement errors").** Start from real article sentences that contain the subject. Insert or remove a distractor noun of the opposite gender or number, either in the source sentence or in the summary prefix. Cross distractor presence × distractor feature (gender/number) × distance (adjacent, PP, relative clause). Score the teacher-forced margin log P(correct agreement) − log P(attracted form) at the verb or pronoun, on the same model that generates. Also sample free generations to measure the error rate itself. This is the SyntaxGym/CLAMS design moved into a summarization context.
- **H-hedge ("long-input compression drops hedges and reporting verbs").** Hold one target sentence fixed ("X reported that…", "allegedly", a negation). Vary the length of the surrounding article (pad with neutral, topically matched paragraphs) and the target's position (beginning, middle, end). Measure P(hedge preserved) by sampling and the teacher-forced margin for hedged versus unhedged continuations. Ravaut et al. (Q5) predict worse retention in the middle.
- **H-prior ("the error is a language-model prior that overrides the source").** For every harvested error, compute (a) the zero-context prior margin, (b) the full-context margin, and (c) the margin with the source paragraph ablated. Classify each error into Xu & Durrett-style modes. The population claim becomes "x% of negation-drop errors are prior-dominated (95% CI…)".
- Use STR-style minimal edits (one morpheme) rather than noise corruption for every patching or ablation experiment, per Zhang & Nanda.
- Each real error can seed a counterfactual family: the original article, an article with the trigger removed, and an article with the trigger added elsewhere. This turns 11 anecdotes into 11 templates × N articles.

### Gaps
- I found no Hebrew counterfactual-summary dataset and no Hebrew SyntaxGym-style suite beyond CLAMS's Hebrew agreement templates.
- Hebrew coverage in MultiBLiMP needs a manual check of the dataset card (huggingface.co/datasets/jumelet/multiblimp).

---

## Q3. Statistical practice: mixed models, paired tests, effect sizes, power, multiple comparisons, variance in mechanistic interpretability

### Takeaway
Treat items (errors or articles) as the unit of replication and report item-level paired differences. Use clustered standard errors or mixed models with crossed random effects for article and template (and model, if it is not a fixed factor). Run an a priori power analysis. Report bootstrap stability of every mechanistic quantity, because recent work shows circuit and attribution results vary heavily across inputs and hyperparameters.

### Cited Findings
- Miller (2024) recommends standard errors of the mean, clustered standard errors when questions share a source (passages, articles), paired question-level differences when comparing models, variance reduction (for example, averaging multiple samples per question), and power analysis. On popular evals, the clustered SE was over three times the naive SE. [verified] — [Miller 2024, arXiv 2411.00640](https://arxiv.org/abs/2411.00640); [Anthropic summary](https://www.anthropic.com/engineering/statistical-approach-to-model-evals)
- A 2025 position paper argues that CLT-based intervals are unreliable for LLM evals with fewer than a few hundred datapoints, and recommends Bayesian or exact alternatives (for example Wilson or Beta intervals for binary outcomes). [verified] — [arXiv 2503.01747](https://arxiv.org/pdf/2503.01747)
- Card et al. (EMNLP 2020) find, by meta-analysis, that underpowered experiments are common in NLP. Several GLUE test sets are too small for most state-of-the-art comparisons, about 2,000 MT sentences give roughly 75% power to detect a 1-BLEU difference, and typical human-rating designs are underpowered. They give simulation-based power notebooks. [verified] — [Card et al. 2020](https://aclanthology.org/2020.emnlp-main.745); [code](https://www.github.com/dallascard/NLP-power-analysis)
- Dror et al. (ACL 2018) is a guide to significance-test choice in NLP. It recommends paired, non-parametric or bootstrap/permutation tests when normality is doubtful. [memory] — [Dror et al. 2018](https://aclanthology.org/P18-1128)
- Barr et al. (2013) recommend the "maximal random-effects structure justified by the design" for confirmatory mixed models with crossed subjects and items. This is the psycholinguistic standard that LM-as-subject agreement studies inherit. [memory] — [Barr et al. 2013, JML](https://doi.org/10.1016/j.jml.2012.11.001)
- Méloux, Portet & Peyrard (2025-26) treat circuit discovery as statistical estimation. Exact causal-mediation scores already vary across inputs from the same distribution, the EAP-IG approximation amplifies this, and the coefficient of variation is often above 1. They recommend bootstrap resampling and routine stability reporting, with tests over input resampling, paraphrasing, hyperparameters and noise. [verified] — [arXiv 2510.00845](https://arxiv.org/abs/2510.00845)
- Wu, Tonin & Cevher separate resampling variance from rephrasing variance in circuit discovery. They argue that different prompt templates activate different circuits, and propose CEAP to reduce resampling variance. [verified via search snippet] — [arXiv 2606.16920](https://arxiv.org/pdf/2606.16920)
- Shi et al. (NeurIPS 2024) formalize criteria for a circuit (preserves behavior, localized, minimal) as hypothesis tests. Synthetic circuits pass, but circuits discovered in real transformers do not strictly meet the ideal properties. Code: blei-lab/circuitry. [verified] — [arXiv 2410.13032](https://arxiv.org/abs/2410.13032)
- Miller, Chughtai & Saunders (2024) show that circuit faithfulness scores are sensitive to ablation type and other method details, so results must be reported with the exact ablation choice. [memory] — [arXiv 2407.08734](https://arxiv.org/abs/2407.08734)

### Inferences
These are computed or derived here, not taken from a source.

**Unit of analysis.** Use one row per (error item × condition × model checkpoint), with the outcome being the teacher-forced margin Δ = log P(correct form) − log P(erroneous form). For the 84-item audit across 8 checkpoints, a natural mixed model is:

`Δ ~ checkpoint * error_type + (1 + checkpoint | item) + (1 | article)`

Here checkpoint is a fixed effect because the 8 checkpoints are chosen, not sampled. Fit it with lme4 or statsmodels. If the random-slope model is singular, simplify, and report that you did. As a robustness check, keep the per-checkpoint sign tests and add Wilcoxon signed-rank tests and the median paired Δ with a bootstrap CI clustered by article.

**Exact sign-test floors.** These matter for "one error per type" designs:
- All-positive items reach two-sided p < .05 only from n ≥ 6 (2 × 0.5^6 = .031).
- With Holm across 11 error types, the smallest step needs α/11 ≈ .0045, which requires n ≥ 9 all-positive items (2 × 0.5^9 = .0039).
- A single case can never be significant on its own.

**Approximate power for a one-sample sign test** (two-sided α = .05, power .80), where p is the true share of items showing the effect:
- p = 0.70: n ≈ 47
- p = 0.65: n ≈ 85
- p = 0.60: n ≈ 194

Formula: n ≈ [(z_{α/2}·0.5 + z_β·√(p(1−p)))/(p − 0.5)]².

With Holm or Bonferroni over 11 types (α ≈ .0045), p = 0.70 needs n ≈ 81. Practical target: **about 50 verified items per error type** for large effects, and about 100 if per-type claims must survive correction over 11 types. For the "distractor present vs absent" contrast on continuous paired margins, a paired t or Wilcoxon test with d_z = 0.4 needs about 52 pairs (80% power, α = .05). Fine-grained factorial designs (distance × feature) should be powered by simulation, following Card et al.

**Multiple comparisons.** Pre-register a small number of confirmatory hypotheses, one per mechanism hypothesis, and apply Holm within that family. Report the rest as exploratory with Benjamini-Hochberg FDR.

**Mechanistic quantities.** Logit-lens layer of emergence, ablation effect and patching effect should be estimated per item and reported as distributions (median, IQR, bootstrap CI), not single heatmaps. Also report the share of items for which the "same mechanism" criterion holds, with a Wilson CI. Use STR corruption and logit-difference metrics throughout (Zhang & Nanda; Heimersheim & Nanda).

### Gaps
- I did not find a published mixed-effects analysis of minimal-pair margins across checkpoints of the same model family. The design above adapts psycholinguistic practice.
- The Wu/Tonin/Cevher paper (arXiv 2606.16920) was seen only as a search snippet, so its details are unverified.

---

## Q4. Reproducibility of generation errors and estimating a per-error "reproduction rate"

### Takeaway
A single generation is one draw from a distribution, and greedy decoding is not bit-reproducible across batch sizes or hardware. Define each error's reproduction rate as a probability under stated decoding settings. You can estimate it two ways:
- **Exactly at the error token**, from teacher-forced next-token probabilities given the logged prefix.
- **End to end**, by repeated sampling from the prompt with K draws and a Wilson CI.

The 4 non-reproducing cases among the 11 most likely reflect low-probability, prefix-dependent events. They are not necessarily spurious.

### Cited Findings
- Yuan et al. (2025) show that system configuration (evaluation batch size, GPU count and GPU version) changes generated responses even under nominally deterministic decoding, because of floating-point non-associativity. [verified] — [arXiv 2506.09501](https://arxiv.org/abs/2506.09501)
- Thinking Machines Lab (2025) traces temperature-0 nondeterminism mainly to kernels that are not batch-invariant, and proposes batch-invariant kernels. A widely repeated figure is 80 unique completions from 1,000 temperature-0 runs of Qwen3-235B. That figure was not confirmed against the original post in this session. — [Thinking Machines blog (not fetched)](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/); secondary: [OpenAI forum thread](https://community.openai.com/t/defeating-nondeterminism-in-llm-inference/1358623)
- A 2026 paper argues that token probabilities expose nondeterminism and that it can significantly affect generated text when temperature is above 0. [verified via snippet] — [arXiv 2601.06118](https://arxiv.org/abs/2601.06118)
- Semantic entropy and SelfCheckGPT treat hallucination as a property of the output distribution, estimated by sampling (Q1). [memory] — [Farquhar et al. 2024](https://www.nature.com/articles/s41586-024-07421-0); [SelfCheckGPT](https://arxiv.org/abs/2303.08896)

### Inferences
Report three quantities per error:
1. **Token-level conditional error probability.** p_tok = P_T(error token | source, exact generated prefix), computed exactly from logits at the decoding temperature T, with top-p/top-k truncation applied. This needs no sampling and is deterministic up to floating-point noise on a single Mac (fix the dtype and batch size 1).
2. **Prefix-conditional rate.** Sample K continuations from the prefix up to the sentence start, and count how often the same error (same span, judged automatically and spot-checked) appears.
3. **Unconditional rate.** Sample K full summaries from the original prompt.

The gap between rates 1-2 and rate 3 measures how much the error depends on an earlier stochastic choice of path.

**Choosing K:**
- With 0 errors in K draws, the 95% upper bound on the rate is about 3/K (rule of three): K = 30 bounds it at about 10%, and K = 100 at about 3%.
- To estimate a rate near 20% to within ±10 points, K ≈ 60.
- Use Wilson or Beta-posterior intervals, not CLT intervals (see the 2025 position paper in Q3).

**Logging and controls:**
- Log the model hash, dtype (fp16, bf16 or fp32), MPS/CPU backend, batch size, seed, and full sampling configuration.
- Run causal analyses in fp32 at batch size 1 where feasible, to remove batch-invariance noise.
- Report as a robustness check whether margins change between fp16 and fp32.

**For the closed-model errors.** "Did not reproduce on retry" should be reported as "reproduction rate < x% (95% upper bound) at K = …". Separately report p_tok on open stand-ins, labeled as a proxy.

### Gaps
- I found no paper that formally defines a per-error "reproduction rate" for summarization errors. The three-level decomposition above is a proposed design, not a cited standard.
- I found no measurements of MPS (Apple Silicon) nondeterminism specifically.

---

## Q5. Population-level analyses of hallucination causes in summarization (position, length, frequency, extractiveness)

### Takeaway
Population-level predictors with good support are source position (a U-shaped "lost in the middle" effect, with strong lead bias in summarization), entity frequency in pretraining (long-tail facts are less reliable), and the prior-versus-context balance (memorized priors compete with the source). The project should regress per-item error probability on these covariates rather than argue from single cases.

### Cited Findings
- Ravaut et al. (ACL 2024) study 6 LLMs, 10 datasets and 5 metrics. They find a pronounced bias toward introductory content (and to a lesser extent final content), giving a U-shaped curve over source position (the "middle curse"). They release the MiddleSum benchmark. Hierarchical and incremental summarization partly mitigate the effect. [verified] — [arXiv 2310.10570](https://arxiv.org/abs/2310.10570)
- Wan et al. (2024/2025) find that LLMs faithfully summarize the beginning and end of long documents but neglect middle content. [verified] — [On Positional Bias of Faithfulness for Long-form Summarization, arXiv 2410.23609](https://arxiv.org/abs/2410.23609)
- Liu et al. ("Lost in the Middle", TACL 2024) find U-shaped accuracy over the position of the relevant passage in long-context QA. [memory] — [arXiv 2307.03172](https://arxiv.org/abs/2307.03172)
- Kandpal et al. (ICML 2023) find that QA accuracy tracks the number of pretraining documents containing the question's entities. Retrieval reduces this dependence but does not remove it. [verified] — [arXiv 2211.08411](https://arxiv.org/abs/2211.08411)
- Cao et al. 2022 (prior/posterior) and Ortu et al. 2024 (competition of mechanisms) give population-level evidence that factual output reflects competition between a memorized prior and the in-context source (see Q2). [verified] — [Cao et al.](https://aclanthology.org/2022.acl-long.236); [Ortu et al.](https://aclanthology.org/2024.acl-long.458/)
- Lookback Lens shows that the share of attention going to the context versus already-generated tokens predicts contextual hallucination across many examples (see Q1). [verified] — [arXiv 2407.07071](https://arxiv.org/abs/2407.07071)

### Inferences
For each harvested error and a matched set of correct tokens of the same category (for example, all negations, prepositions and reporting verbs in the source), record these covariates:
- relative position in the source
- article length
- distance in tokens between the source evidence and the generation point
- local extractiveness (copy versus abstract)
- Hebrew word frequency of the correct and erroneous forms (a Hebrew corpus can proxy pretraining frequency)
- zero-context prior margin
- Lookback ratio

Then fit a mixed-effects logistic model:

`error ~ covariates + (1 | article) + (1 | model)`

This turns "the negation was dropped" into "negations in the middle third of long articles are dropped at X× the rate of lead negations." A matched-control (case-control) design is essential: errors alone cannot reveal causes.

### Gaps
- I found no study that gives position or length effects for Hebrew summarization specifically, and none that breaks these effects down by morphological error type (negation, preposition, agreement). This is a genuine opening for the project.
- Numbers for hedge or negation dropping as a function of input length were not found in this session.

---

## Q6. Agreement and morphology errors at scale in generation, in morphologically rich languages

### Takeaway
Agreement has been studied at scale mainly through acceptability scoring of minimal pairs (CLAMS with Hebrew, MultiBLiMP with 101 languages). Generation-side, at-scale evidence for Hebrew is mostly from machine-translation gender studies. I found no peer-reviewed measurement of agreement error rates in LLM-generated Hebrew summaries, which leaves a gap the project could fill.

### Cited Findings
- MultiBLiMP 1.0 covers subject-verb agreement in person, number and gender across 101 languages, with more than 128k pairs (acceptability scoring, not generation). [verified] — [arXiv 2504.02768](https://arxiv.org/abs/2504.02768)
- CLAMS covers Hebrew agreement, including attractor templates (acceptability). [verified as mentioned in MultiBLiMP related work] — [CLAMS, arXiv 2005.04588](https://arxiv.org/abs/2005.04588)
- WinoMT (Stanovsky et al., ACL 2019) measures gender-agreement errors at scale in MT output, including Hebrew as a target language, by automatically extracting the morphological gender of translated entities. It finds systematic stereotype-driven errors. This is the closest published template for automatic, generation-side morphological-error measurement in Hebrew. [memory] — [Stanovsky et al. 2019](https://aclanthology.org/P19-1164)
- A 2023 coreference-in-MT study reports more alignment errors for Arabic and Hebrew. [verified via snippet] — [arXiv 2302.08464](https://arxiv.org/pdf/2302.08464)
- A 2026 paper notes that LLMs often struggle with gender agreement across languages and default to masculine in French. Hebrew was not covered in the excerpt. [verified via snippet] — [arXiv 2604.18914](https://arxiv.org/html/2604.18914)
- Claims that LLMs default to masculine Hebrew forms and break agreement across sentences currently rest on practitioner sources, not measurements. — [humanizer-he skill page](https://skills.sh/othmanadi/humanizer-semitic/humanizer-he) (low-quality source, included only to flag the evidence gap)

### Inferences
- Adapting WinoMT, the project can morphologically analyze every generated Hebrew summary with a Hebrew morphological tagger (for example a DictaBERT-based morphology/lemmatization model). It can then check agreement between subjects (resolved to source entities with known gender and number) and verbs, adjectives and pronouns. This gives an automatic, scalable agreement-error detector for generation, to be human-verified on a sample.
- Each detected agreement error can be tied back to the source context (Q2's H-attract design) to test the attraction hypothesis on natural data, alongside the controlled counterfactual data.

### Gaps
- I found no peer-reviewed, generation-based study of Hebrew (or Arabic) agreement-error rates in LLM summarization or open-ended generation.
- Hebrew inclusion in MultiBLiMP is unverified.
