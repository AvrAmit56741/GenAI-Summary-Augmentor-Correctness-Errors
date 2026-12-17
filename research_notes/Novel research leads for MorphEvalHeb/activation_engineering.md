# Activation Engineering and Representation Engineering for Hebrew Morphological Factuality

Scope: (a) detecting unfaithful content from model internals, (b) steering or editing generator LLMs to avoid morphological and agreement errors. Each lead is mapped to an experiment on DictaLM-3.0-1.7B (generator, Qwen3 architecture) and NeoDictaBERT (MorphEvalHeb verifier). Search date: 2026-12-08. Work before 2024 is marked [background].

Pilot results used below come from the project's own pilots, as given in the assignment: a layer-24 family-direction permutation test (p=0.002, n=27); a gender steering vector (75% repair vs 55% for baseline and random; side effects 40% vs 15% vs 5% at n=10, not significant); a failed one-example connective vector and DoLa; causal tracing of 11 errors; and a single "unfaithful" direction in the verifier.

## Detection from internals: can the generator's own hidden states flag morphological errors at generation time, more cheaply than an external verifier?

### Takeaway
This area is crowded for English entity and fact hallucination: hidden-state probes, semantic entropy probes, Lookback Lens, ReDeEP and streaming token-level probes all exist. It is open for token-level detection of morphological or agreement errors, and for any non-English, morphologically rich language. The strongest novel angle is a streaming token-level probe on DictaLM trained with labels from MorphEvalHeb or the injected-error pipeline, compared head-to-head with the external verifier on cost and AUC. The literature also warns that representation-based detectors often fail out of distribution and can rest on spurious dataset correlations, so cross-family and cross-source generalization must be tested.

### Cited Findings
- Semantic Entropy Probes (Kossen et al., 2024) train linear probes on hidden states to approximate semantic entropy from a single forward pass. They avoid the 5-10x sampling cost of semantic entropy, generalize out of distribution better than probes that predict accuracy directly, peak in mid-to-late layers, and can predict semantic entropy from the last input token before generation. — [arXiv 2406.15927](https://arxiv.org/abs/2406.15927); [OATML page](https://oatml.cs.ox.ac.uk/publications/20240621_KossenSemantic.html)
- Lookback Lens (Chuang et al., 2024) uses per-head ratios of attention to the context versus to newly generated tokens. A linear classifier on these features performs about as well as hidden-state or NLI detectors. Lookback-guided decoding cut contextual hallucinations by 9.6% for LLaMA-2-7B-Chat on XSum summarization. — [arXiv 2407.07071](https://arxiv.org/abs/2407.07071)
- ReDeEP (Sun et al., ICLR 2025) separates reliance on external context from reliance on parametric knowledge (copying heads vs knowledge FFNs) to detect RAG hallucination, and reports state of the art on RAGTruth and Dolly(AC). — [ICLR 2025 paper](https://proceedings.iclr.cc/paper_files/paper/2025/file/7daf60e805e596c3bd1e843e72ea5560-Paper-Conference.pdf); [arXiv 2410.11414](https://arxiv.org/pdf/2410.11414v2)
- A critical 2025 paper argues that representation-based "broad" hallucination detectors fail to generalize out of distribution, that performance on RAGTruth is largely driven by a spurious correlation in the data, and that SAPLMA (a simple hidden-state probe) performs on par with ReDeEP. — [arXiv 2509.19372](https://arxiv.org/html/2509.19372v1)
- Real-Time Detection of Hallucinated Entities (Obeso et al., 2025, revised Feb 2026) frames detection as token labeling. Token-level linear probes, supervised by entity-level annotations and aggregated with max, enable streaming detection. They beat semantic entropy on long-form text (AUC 0.90 vs 0.71 on Llama-3.3-70B in v2; v1 reported 0.87). Long-form training transfers to short-form QA but not the reverse. A proof of concept uses the probe to abstain in real time. — [arXiv 2509.03531](https://arxiv.org/abs/2509.03531)
- A 2026 follow-up notes that such probes classify each token independently, without modeling dependencies between neighboring positions, and proposes temporal multi-signal fusion. — [arXiv 2608.18115](https://arxiv.org/pdf/2608.18115)
- ICR Probe (2025) detects hallucination from how hidden states change across layers rather than from a single layer. — [arXiv 2507.16488](https://arxiv.org/pdf/2507.16488)
- Peng et al. (ACL Findings 2025) argue that LLMs internally capture information about grammatical errors in their internal states. They build a representation from those states to retrieve in-context examples for multilingual grammatical error correction, including low-resource languages. — [ACL Findings 2025.1090](https://preview.aclanthology.org/display_plenaries/2025.findings-acl.1090.pdf)
- Morphology probing across 16 models and six languages (none Semitic) finds inflectional morphology linearly accessible across layers and languages, while lexical identity is concentrated early and becomes increasingly non-linear deeper in the network. — [arXiv 2506.02132](https://arxiv.org/html/2506.02132v4)
- [background] SAPLMA (Azaria and Mitchell, 2023) trains hidden-state probes for statement truthfulness; it is used as the baseline in the critique above. — [arXiv 2509.19372](https://arxiv.org/html/2509.19372v1)

### Inferences
- **Lead D1: streaming morphological-error probe on DictaLM ("self-verifier").**
  - Core idea: a token-level linear probe (following Obeso et al.) on DictaLM layer about 20-24 residual states fires on tokens where the generator is producing a binyan, gender, construct-state, connective or prefix error relative to the source.
  - Labels come from (i) the injected-error pipeline (force-decode the corrupted summary and label the corrupted tokens) and (ii) real errors flagged by MorphEvalHeb.
  - Why novel: no prior work found on generation-time detection of morphological or agreement factual errors, or on Hebrew. It reuses the pilot finding that family directions are separable at layer 24 (p=0.002).
  - Experiment: (1) extract per-token states for gold, injected and real-error summaries (teacher-forced); (2) train logistic regression per layer; (3) report token AUC and span AUC by error family; (4) compare with MorphEvalHeb in AUC and wall-clock cost per summary (the probe is about one dot product per token on activations already computed, the verifier is an extra encoder pass); (5) test out of distribution: train on injected errors and test on real errors, and hold out one error family at a time.
  - Compute: forward passes of a 1.7B model on a few thousand summaries; feasible on Apple silicon (MPS or CPU fp16/bf16) or one consumer GPU in hours.
  - Risks: the out-of-distribution failures reported in arXiv 2509.19372; teacher-forced injected errors may be "surprising" text that the probe detects through perplexity rather than unfaithfulness. A perplexity-only baseline is mandatory.
- **Lead D2: Hebrew Lookback Lens.** Many of the project's errors (connective swaps, construct-state confusion) involve misreading the source. Attention-to-source ratios are cheap and transfer across models in the original paper. Experiment: compute per-head lookback ratios at the erroneous token vs matched correct tokens and compare a linear classifier on them with D1. Novelty: moderate (method port), but morphology-specific and Hebrew evidence is new. Risk: errors driven by tokenizer fragmentation or frequency priors (causal tracing pilot) may not show attention signatures.
- **Lead D3: semantic-entropy-style "pre-generation risk" probe.** Probe the last source token to predict whether the summary will contain a morphological error (Kossen-style). This is useful for routing (only run the verifier, or steer, when risk is high). Novelty: low to moderate.
- Overall novelty ranking for detection: D1 > D2 > D3. Detection in general is crowded; the defensible claims are (i) the morphological-error family as a target, (ii) a Semitic language, and (iii) a direct comparison between the generator's own probe and a fine-tuned external verifier.

### Gaps
- No paper found that detects morphological or agreement errors (rather than entities or facts) from generator internals; this absence is the novelty claim, but the search was not exhaustive.
- No Hebrew or Arabic hidden-state hallucination-detection work was found.
- Latency numbers for streaming probes vs external verifiers were not found in the sources.

## Steering methods beyond diff-of-means (ITI, CAA, ACT, ReFT, SAE, conditional steering, LEACE, angular steering, reliability and side effects)

### Takeaway
Plain steering is a crowded and increasingly skeptical field. AxBench shows prompting and finetuning beat representation steering. Reliability work shows steering fails when the behavior is not a single coherent direction, which fits the project's failed one-example connective vector. Side-effect papers show that off-target changes are the norm. The open and defensible direction is *conditional, probe-gated, token-local* steering for morphological agreement, with a rigorous side-effect audit. This turns the pilot's weakness (40% unrelated edits) into the paper's contribution. Angular steering, ReFT and LEACE-style projection are good secondary comparisons, not standalone contributions.

### Cited Findings
- AxBench (Wu et al., ICML 2025): for steering, prompting beats all representation methods, followed by finetuning. SAEs trail both ReFT-r1 and difference-in-means on steering and detection. Difference-in-means is best for concept detection. ReFT-r1 (weakly supervised) was the only representation method competitive with the prompting and finetuning baselines. Experiments used Gemma-2-2B and 9B. — [arXiv 2501.17148](https://arxiv.org/abs/2501.17148v2); [PMLR v267](https://proceedings.mlr.press/v267/wu25a.html)
- Rebuttals: selecting SAE features by an "output score" makes SAE steering top among representation methods at one layer (L31) and reach 90.7% of the best method at L20. However, a May 2026 follow-up concludes that SAE steering is still not competitive with prompting on AxBench. — [arXiv 2505.20063](https://arxiv.org/pdf/2505.20063); [arXiv 2605.31183](https://arxiv.org/html/2605.31183)
- Braun et al. (2025): steering works better when training activation differences have high cosine similarity and when positive and negative activations are more separable. Steering often had the opposite of the intended effect on individual samples. "Vector steering is unreliable when the target behavior is not represented by a coherent direction." — [arXiv 2505.22637](https://arxiv.org/abs/2505.22637)
- CAST (Lee et al., ICLR 2025): conditional activation steering computes the cosine similarity between the current hidden state and a "condition vector". It adds the behavior vector only when the similarity exceeds a threshold, so the intervention applies selectively. Code: github.com/IBM/activation-steering. — [arXiv 2409.05907](https://arxiv.org/html/2409.05907v3)
- Adaptive Activation Steering ("ACT", 2024): clusters hallucination types, builds a per-cluster steering vector from probe-selected heads, and scales steering by (1 - similarity) so activations far from the "truthful" state get a larger shift. — [arXiv 2406.00034](https://arxiv.org/pdf/2406.00034)
- [background] ITI (Li et al., 2023): probe-selected sparse attention heads, shifted along truthful directions; Alpaca TruthfulQA truthfulness 32.5% -> 65.1%, with a truthfulness-helpfulness tradeoff. — [arXiv 2306.03341](https://arxiv.org/abs/2306.03341)
- LITO (2024) argues that a single fixed intervention strength does not generalize across contexts and learns the strength per context. DEAL (2025) reports +20% average relative improvement over ITI. — [arXiv 2405.00301](https://arxiv.org/pdf/2405.00301v2); [arXiv 2506.08359](https://arxiv.org/html/2506.08359v1)
- Angular Steering (Vu and Nguyen, NeurIPS 2025 spotlight) rotates activations in a fixed 2D plane. It unifies activation addition and directional ablation, gives continuous angle control, and has an adaptive variant that only rotates activations aligned with the target feature. Code: github.com/lone17/angular-steering. A 2026 paper argues that steering should separate angle and norm components. — [arXiv 2510.26243](https://arxiv.org/abs/2510.26243); [arXiv 2606.06735](https://arxiv.org/html/2606.06735)
- ReFT / LoReFT (Wu et al., NeurIPS 2024): the base model is frozen and a low-rank subspace intervention on hidden states is learned. The paper reports 15x-65x better parameter efficiency than LoRA (v3 abstract; v1 said 10x-50x vs prior PEFTs). Library: pyreft, built on pyvene. — [arXiv 2404.03592](https://arxiv.org/abs/2404.03592v3); [NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/75008a0fba53bf13b0bb3b7bff986e0e-Abstract.html)
- Side effects:
  - SteeringSafety/SteeringControl (2025) separates primary (targeted) behaviors from secondary behaviors that shift as side effects, for example steering hallucination changes sycophancy. — [arXiv 2509.13450](https://arxiv.org/html/2509.13450v2)
  - "The Rogue Scalpel" shows that even benign steering vectors can erode refusal. — [arXiv 2509.22067](https://arxiv.org/html/2509.22067v2)
  - "Steering Externalities" (2026) shows that utility-oriented steering raises jailbreak risk. — [arXiv 2602.04896](https://arxiv.org/html/2602.04896)
  - The ICML 2025 "Intervention Fidelity" paper argues that aggregate metrics hide unintended side effects. — [ICML 2025](https://icml.cc/virtual/2025/50956)
  - A June 2026 preprint reports that small, meaning-preserving input changes substantially alter how well steering works. — [arXiv 2606.07696](https://arxiv.org/html/2606.07696)
- "Don't Lose Focus" (2026) proposes steering via key-orthogonal projections; only the title and URL were retrieved, so the details are unverified. — [arXiv 2605.06342](https://arxiv.org/pdf/2605.06342)
- Unsupervised projection-based gender concept vectors correlate with gender bias in LLM outputs better than difference-in-means; this is semantic or stereotype gender, not grammatical agreement. — [arXiv 2502.19721](https://arxiv.org/html/2502.19721v3)

### Inferences
- **Lead S1 (top recommendation): probe-gated, token-local agreement steering ("steer only when the D1 probe fires").**
  - Combine D1 as the condition with the existing gender vector as the behavior (CAST-style), applied only at the current decoding position and only when the probe score exceeds a threshold.
  - Prediction: it keeps most of the 75% repair while pushing unrelated-word changes from 40% toward the 5% baseline.
  - Why novel: CAST gates on prompt-level conditions (refusal categories); token-level gating by an error-detection probe for grammatical agreement has not been reported in the sources found. It also directly addresses the side-effect literature.
  - Experiment:
    - Conditions: 4 arms (no steering; always-on gender vector; random-gated; probe-gated) x scales {2, 4, 6}.
    - Data: held-out injected gender errors (enlarged from 20 to at least 100 so the side-effect comparison is powered; at n=10, 40% vs 5% is not significant).
    - Metrics: repair rate; side-effect rate (unrelated token edits, measured by alignment plus a morphological analyzer); MorphEvalHeb score; perplexity.
    - Statistics: Fisher or McNemar tests with bootstrap confidence intervals.
  - Compute: inference only; 1.7B; hours on a laptop.
  - Risks: probe false negatives cap repair; gating on teacher-forced injected errors differs from free generation.
- **Lead S2: coherence diagnostic before steering (Braun et al. applied to morphology).** For each error family, compute the cosine similarity distribution of per-example activation differences and the separability. Predict which families are steerable (gender: coherent; connectives: probably not, which explains pilot 3). Cheap, explanatory, and it turns a negative result into a principled one. Novelty: moderate (an application of a known diagnostic), but it gives the paper a falsifiable prediction.
- **Lead S3: angular vs additive steering for gender.** Gender is binary, so a 2D rotation between the masculine and feminine means is a natural fit. Angle control may reduce norm blow-up and the off-target edits. Experiment: the same protocol as S1, comparing additive, angular and adaptive-angular steering. Risk: incremental.
- **Lead S4: LoReFT/ReFT-r1 trained on the 84/44 edits.** A rank-1 to rank-4 intervention at layers 20-24, trained with pyreft to output the correctly agreeing form. This is the representation method AxBench found competitive. Compare it with diff-of-means and with LoRA at matched data size. Compute: training a rank-4 intervention on a 1.7B model is feasible on one consumer GPU and likely on MPS (pyvene/MPS compatibility unverified). Risk: with only about 128 examples it may overfit; it is more a strong baseline than a headline.
- **Lead S5: LEACE-style projection.** Erase the "wrong-gender given subject" direction rather than adding a vector. No 2024-2026 LEACE-steering source was retrieved in this session, so treat it as [background] (Belrose et al., 2023) and verify before citing.
- Crowdedness: generic steering methods (ITI, CAA, SAE vs diff-of-means) are crowded, and AxBench shows prompting is a strong baseline. **The paper must include a prompting baseline** (for example "ensure gender agreement with the source") or reviewers will cite AxBench. Grammatical-agreement steering with side-effect accounting in a Semitic language appears open.

### Gaps
- No paper found that applies steering vectors to grammatical (morphological) gender agreement or to verb templates in any language; the closest are semantic or stereotype gender vectors (arXiv 2502.19721) and the English-to-Spanish subject-number direction (below).
- SAE availability for Qwen3-1.7B or DictaLM was not checked; SAE-feature steering would require training an SAE, which is likely beyond laptop budget for a full-width SAE.
- Details of the CAST threshold calibration and of "Don't Lose Focus" were not verified.

## Model editing and neuron-level interventions for grammar and agreement (ROME/MEMIT/AlphaEdit, linguistic neurons, agreement circuits)

### Takeaway
Locate-and-edit methods (MEMIT, AlphaEdit) are built for factual subject-relation-object associations. No work was found that applies them to grammar, morphology or agreement, so this is open but high-risk because agreement is a computation, not a stored fact. Agreement circuits are an active 2024-2026 area: subject-number is a language-independent residual direction in Gemma, agreement types share units, and agreement heads are shared across 29 languages. Semitic gender agreement and binyan are not covered. Language-specific neuron interventions do not improve downstream tasks. The most novel, feasible editing lead is circuit-level: localize Hebrew gender agreement heads in DictaLM, then test cross-lingual transfer of the direction and head-level ablation or patching.

### Cited Findings
- Ferrando and Costa-jussà (EMNLP Findings 2024), Gemma 2B: English and Spanish subject-verb agreement circuits are highly consistent. Subject number is represented as a language-independent residual-stream direction, and adding a direction derived from English flips the predicted verb number in Spanish. — [arXiv 2410.06496](https://arxiv.org/pdf/2410.06496); [ACL Anthology](https://aclanthology.org/2024.findings-emnlp.591.pdf)
- Gidi et al. (COLM 2026): across 29 languages and five model families, languages with overt person or number inflection share more agreement circuitry, especially when the analysis isolates recovery of the inflectional contrast. Implicated heads show similar attention patterns across languages. The paper covers present-tense subject-verb agreement only; gender and steering are not tested; Hebrew and Arabic inclusion was not confirmed from the abstract page. — [arXiv 2608.18545](https://arxiv.org/abs/2608.18545)
- ACL 2026 (long paper 7): functional localization finds overlapping units for subject-verb, anaphor and determiner-noun agreement in English, Russian and Chinese. Across 57 languages, structurally closer languages share more subject-verb agreement units. — [ACL 2026.acl-long.7](https://aclanthology.org/2026.acl-long.7.pdf)
- Typologically organized syntactic mechanisms in multilingual LMs (2026) appear in causal interventions, including anaphoric pronoun gender agreement in French and Russian; only the abstract-level snippet was seen. — [arXiv 2608.28924](https://arxiv.org/pdf/2608.28924)
- [background] Sparse Feature Circuits (Marks et al., 2024) found small SAE-feature circuits for subject-verb agreement in Pythia-70M, with two pathways, and edited them. — [arXiv 2403.19647](https://arxiv.org/pdf/2403.19647)
- Language-specific neurons (Tang et al., ACL 2024, LAPE): a small set of neurons, mostly in the top and bottom layers, drives proficiency in each language; deactivating them hurts that language and can switch output to English. — [ACL 2024.acl-long.309](https://aclanthology.org/2024.acl-long.309)
- However, Mondal et al. (2025) find that manipulating language-specific neurons, by activation or fine-tuning, does not significantly improve downstream cross-lingual performance. — [arXiv 2503.17456](https://www.arxiv.org/pdf/2503.17456)
- MEMIT edits up to about 10,000 factual associations. AlphaEdit projects the update into the null space of preserved knowledge to reduce disruption. Commonsense editing with direct MEMIT is sub-par without changing edit tokens and layer selection. — [AlphaEdit arXiv 2410.02355](https://arxiv.org/html/2410.02355v4); [Editing Common Sense arXiv 2305.14956](https://arxiv.org/pdf/2305.14956v3.pdf)
- Robustness tests often expose editing failures (2024). — [arXiv 2410.09338](https://arxiv.org/html/2410.09338v2)

### Inferences
- **Lead E1 (recommended): Hebrew gender-agreement circuit in DictaLM, and whether it shares the language-independent "number" machinery.**
  - Protocol: build minimal pairs (masculine vs feminine subject, same verb root) and use activation patching per head and per MLP (the Ferrando or Gidi protocol) to find gender-agreement heads.
  - Test 1: is the gender direction orthogonal to the number direction?
  - Test 2: does an English-derived or Arabic-derived gender direction (if DictaLM handles Arabic) transfer?
  - Test 3: does patching or ablating the found heads reproduce the real gender-flip errors?
  - Novelty: gender agreement in a Semitic language with verb-subject gender marking is not covered by the 29-language subject-verb agreement work, which tests person and number. This also gives a mechanistic explanation of why the pilot's gender vector works.
  - Compute: patching on a 1.7B model over a few hundred minimal pairs is feasible on a laptop (TransformerLens or nnsight support for Qwen3 needs to be checked).
  - Risk: DictaLM is mostly Hebrew/English, so the cross-lingual angle may be thin. Treat English to Hebrew transfer as the main contrast.
- **Lead E2: binyan as a "lexical-morphological fact" for locate-and-edit.** Binyan errors (for example the wrong verb template for a source root) are the closest of the project's error families to a stored association (root -> template in context). An AlphaEdit-style edit of a few root-template pairs, measuring generalization to paraphrased contexts and preservation of other roots, would be the first test of knowledge editing on morphology. Risk: high; the error is probably contextual (the causal tracing pilot found frequency priors and near-tied decisions), so the edit may overfit. It is novel but should be framed as exploratory or a negative-result probe.
- **Lead E3: Hebrew "morphology neurons" via LAPE-style selectivity.** Find MLP neurons selective for feminine vs masculine verb forms or for specific binyanim, then deactivate or amplify them. Given Mondal et al.'s null result for language neurons, expect weak downstream gains. Useful only as an interpretability finding; lower priority.
- Crowdedness: subject-verb number agreement circuits are now crowded (2024-2026, 29- and 57-language studies). Gender agreement, binyan and construct-state in Semitic languages remain open. Grammar-targeted knowledge editing appears unexplored.

### Gaps
- No paper found that applies ROME, MEMIT or AlphaEdit to grammatical or morphological behavior.
- Whether Hebrew or Arabic are in the 29-language set (arXiv 2608.18545) or in CLaS-Bench was not confirmed.
- No neuron-level grammatical error correction work for low-resource languages was found; the "linguistic neurons for GEC" premise in the assignment could not be sourced.

## Decoding-time alternatives (contrastive decoding, CAD, constrained decoding with a morphological analyzer, verifier-guided decoding)

### Takeaway
Context-aware decoding and its adaptive versions (AdaCAD, CoCoA) are established and effective for summary faithfulness in English. They target context-vs-prior conflicts, which matches the "frequency prior" root cause found in causal tracing, so they are a must-have baseline rather than a novelty. Lookback-Lens-guided decoding already shows that detector-guided decoding works. The novel combination is decoding guided by the morphological-error probe or by the verifier (MorphEvalHeb as a chunk-level reranker). Constraining candidates with a Hebrew morphological analyzer is an open, Hebrew-specific idea.

### Cited Findings
- CAD (Shi et al., NAACL 2024) contrasts output distributions with and without the context, without training, and improves summarization factuality across OPT, GPT, LLaMA and FLAN-T5 (for example +14.3% for LLaMA on factuality metrics). — [arXiv 2305.14739](https://arxiv.org/pdf/2305.14739.pdf); [NAACL 2024](https://aclanthology.org/2024.naacl-short.69.pdf)
- AdaCAD (2024/2025) replaces CAD's fixed alpha with a per-token signal that measures the conflict between context and parametric knowledge. On summarization it reports average AlignScore gains of 4.16 over greedy decoding and 2.19 over CAD (version-dependent; another version reports +6.19 or +5.59 factuality). — [arXiv 2409.07394](https://www.arxiv.org/pdf/2409.07394)
- CoCoA (2025) uses token-level confidence and context signals to avoid AdaCAD's warm-up heuristics. — [arXiv 2508.17670](https://arxiv.org/html/2508.17670v1)
- Lookback-Lens-guided decoding reduces contextual hallucination by 9.6% on XSum (LLaMA-2-7B-Chat). — [arXiv 2407.07071](https://arxiv.org/abs/2407.07071)
- FECS adds context-aware regularization to contrastive search for faithfulness. — [arXiv 2310.14981](https://arxiv.org/pdf/2310.14981)

### Inferences
- **Lead C1: CAD/AdaCAD baseline on real error cases.** Since DoLa failed on the connective case, test whether source-contrastive decoding (CAD) fixes it. DoLa contrasts layers, not context vs no-context, so a CAD success would be informative and consistent with the frequency-prior diagnosis. Cheap (2 forward passes per token).
- **Lead C2 (novel): probe-guided or verifier-guided decoding.**
  - Variant (a), token level: at each step, if the D1 probe fires, re-rank the top-k candidate tokens by probe score (Lookback-Lens style).
  - Variant (b), chunk level: generate N candidate continuations per clause and score them with MorphEvalHeb (a step-level verifier).
  - Comparison: (a) vs (b) vs CAD vs steering (S1), on repair rate, side effects and latency.
  - Why novel: no source found using a fine-tuned morphological factual-consistency encoder as a step-level decoding scorer. This also gives the paper an "application" of MorphEvalHeb beyond evaluation.
  - Risk: Goodhart effects (the generator exploits verifier blind spots). Evaluate with a held-out judge or with human annotation.
- **Lead C3: analyzer-constrained decoding.** Use a Hebrew morphological analyzer (for example a Dicta/YAP-style analyzer; tool availability unverified) to find the source entity's gender and number. At subject-verb agreement positions, mask candidate verb forms that disagree. This is a hard-constraint upper bound against which to compare steering. Risk: Hebrew ambiguity (unvocalized homographs; see arXiv 2405.07099) makes constraints noisy.

### Gaps
- No Hebrew or Semitic evaluation of CAD, AdaCAD or CoCoA was found.
- No prior work on using a factual-consistency encoder as a per-step decoding scorer for morphology was found (this absence supports novelty but is not proof).

## Steering the verifier itself (amplifying a token-level error direction in NeoDictaBERT)

### Takeaway
No sources were found on activation steering inside encoder-based factual-consistency classifiers. The project's own finding (one shared "unfaithful" direction; ablating it drops detection to chance) resembles the single-direction phenomena in decoder LLMs. Amplifying a token-level error direction to raise single-error recall is a low-cost, plausibly novel experiment, but it is closer to classifier calibration than to a headline contribution.

### Cited Findings
- Difference-in-means is the best concept-detection method in AxBench, which supports using a diff-of-means direction as the token-level error detector inside the verifier. — [arXiv 2501.17148](https://arxiv.org/abs/2501.17148v2)
- Steering reliability depends on the coherence and separability of activation differences, which also applies to choosing which verifier direction to amplify. — [arXiv 2505.22637](https://arxiv.org/abs/2505.22637)

### Inferences
- **Lead V1: token-level error direction amplification.**
  - Compute a diff-of-means direction between NeoDictaBERT token states at injected-error tokens and matched correct tokens.
  - At inference, add alpha times that direction to tokens whose projection exceeds a threshold (CAST-style gating), and measure single-error recall, the false-positive rate on gold summaries, and AUC.
  - Compare with simply lowering the decision threshold. If amplification is no better than threshold moving, report it as a negative and honest result.
  - Compute: trivial (encoder inference).
- **Lead V2: localization as a free output.** The per-token projection onto the shared "unfaithful" direction gives error localization (which tokens are wrong) without training. Evaluate with token-level F1 against injected-error spans. This could also make MorphEvalHeb explainable. Novelty: moderate; it is cheap and useful.
- Risk: amplification may only move the decision threshold (an affine shift), which reviewers will point out. The threshold baseline is essential.

### Gaps
- No literature found on steering encoder-only faithfulness classifiers; I cannot confirm whether this is open or merely unsearched.

## Multilingual and cross-lingual steering: language-specific vs shared directions; Semitic languages

### Takeaway
Language steering (output-language vectors, language confusion) is an active and somewhat crowded 2025-2026 topic. Grammatical directions (subject number) appear language-independent in Gemma. Semitic languages are barely covered: Arabic appears only as a low-performing language in a vision-language steering study, and nothing was found on Hebrew. A Hebrew/English test of whether morphological-error directions are shared would fill a clear gap.

### Cited Findings
- Language steering vectors from parallel QA pairs shift the output language without training. Middle layers steer best, vectors transfer across tasks, and closely related languages yield similar vectors. — [arXiv 2602.02326](https://arxiv.org/html/2602.02326v1)
- ReCoVeR isolates language-specific steering vectors over 18 languages by subtracting content vectors, to fix language confusion. — [arXiv 2509.14814](https://arxiv.org/html/2509.14814v1)
- CLaS-Bench (ACL Findings 2026) evaluates cross-lingual steering across 32 languages, including low-resource and non-Latin scripts (Hebrew and Arabic inclusion not confirmed). — [arXiv 2601.08331](https://arxiv.org/pdf/2601.08331v1)
- A multilingual vision-language model steering study (EMNLP Findings 2026) lists Arabic among the low-performing languages for direction transfer. — [ACL 2026.findings-emnlp.1280](https://aclanthology.org/2026.findings-emnlp.1280.pdf)
- Subject number is a language-independent direction in Gemma 2B (English to Spanish transfer). — [arXiv 2410.06496](https://arxiv.org/pdf/2410.06496)
- Inflectional morphology is linearly accessible across layers in six non-Semitic languages. — [arXiv 2506.02132](https://arxiv.org/html/2506.02132v4)

### Inferences
- **Lead X1: shared vs Hebrew-specific error directions.**
  - Build the gender-agreement direction from English pairs (subject pronoun and verb, or adjective agreement where English shows none, using he/she pronoun agreement) and from Hebrew pairs in DictaLM.
  - Measure the cosine between the two directions and the cross-application repair rate.
  - Repeat for number (where English has agreement) as a positive control replicating Ferrando and Costa-jussà.
  - Novelty: first Semitic data point on whether agreement directions are shared. Cheap.
  - Risk: English lacks verb gender agreement, so the "English gender direction" may be semantic gender (as in arXiv 2502.19721), not grammatical gender. That contrast is itself an interesting finding: semantic vs grammatical gender directions.
- **Lead X2: prefix-clitic misparsing as a tokenizer/representation problem.** Combine the tokenizer-fragmentation root cause with the finding that lexical identity is concentrated in early layers and becomes increasingly non-linear deeper. Probe whether DictaLM represents the clitic boundary (ו/ה/ב/ל/מ/ש + stem) linearly in early layers, and whether errors occur when that probe is uncertain. Novel for Hebrew; it bridges the causal-tracing results and detection.

### Gaps
- No Hebrew-specific steering or representation-engineering paper was found.
- Language coverage of CLaS-Bench and of arXiv 2608.18545 was not verified.

## Cross-cutting ranking (novelty x feasibility, critical view)

### Takeaway
Recommended priority:
1. S1, probe-gated token-local agreement steering with a powered side-effect audit (fixes the pilot's main weakness; open).
2. D1, streaming morphological-error probe on the generator vs MorphEvalHeb (open target in a crowded method space; must address out-of-distribution failure).
3. E1, Hebrew gender-agreement circuit, plus X1 cross-lingual sharing (open; extends the 2024-2026 subject-verb agreement circuit work to gender and Semitic languages).
4. C2, verifier- or probe-guided decoding (an application of MorphEvalHeb).
5. S2, the coherence diagnostic explaining why connective steering fails.

Lower priority: SAE steering (needs SAE training; AxBench shows weak results), LAPE neurons (null downstream results), MEMIT/AlphaEdit for binyan (novel but likely to fail).

### Cited Findings
- Prompting beats representation steering on AxBench, so any steering claim needs a prompting baseline. — [arXiv 2501.17148](https://arxiv.org/abs/2501.17148v2)
- Steering side effects and fragility are now a primary review concern (2025-2026). — [arXiv 2509.13450](https://arxiv.org/html/2509.13450v2); [arXiv 2606.07696](https://arxiv.org/html/2606.07696); [ICML 2025 Intervention Fidelity](https://icml.cc/virtual/2025/50956)
- Representation-based detectors can fail out of distribution. — [arXiv 2509.19372](https://arxiv.org/html/2509.19372v1)

### Inferences
- Minimum rigor for any steering result in the paper: at least 100 held-out cases; baselines for random vector, prompting and CAD; side effects measured with a morphological diff and a statistical test; held-out error families; and real (not only injected) errors.
- The 1.7B model size is an asset for feasibility (laptop-scale patching and probing), but reviewers may ask whether the findings scale. A single replication on a larger Hebrew-capable model (if one fits in memory) would strengthen the claims.

### Gaps
- Exact memory and runtime on Apple silicon for pyvene, pyreft and nnsight with Qwen3 were not verified.
- The search covered about 15 queries; some 2026 venues (EMNLP 2026, NeurIPS 2026 full papers) may hold directly competing work that was not found.
