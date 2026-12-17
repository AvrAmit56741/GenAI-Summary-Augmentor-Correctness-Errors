# Explainability / interpretability leads for MorphEvalHeb (Hebrew factual-consistency verifier)

Scope note: about 20 search and fetch calls. Most findings come from search-result abstracts and snippets. Only the MAFEX page was fetched in full. Papers marked "background" are pre-2024. I cite them from known arXiv IDs, and I did not re-fetch them in this session. Several 2026 arXiv IDs that surfaced (for example 2609.xxxxx and 2611.xxxxx) are recent preprints that I did not read in full; verify them before citing in the paper.

Each lead uses this format: core idea / closest prior work / why novel here / experiment / effort / risks. Leads sit under the key question they belong to and are labelled **LEAD-n**.

---

## Q1. State of the art in attribution for encoders/LLMs, faithfulness evaluation, and failures in pre-norm/RMSNorm models

### Takeaway
AttnLRP (ICML 2024) is the current reference for conservative, single-backward-pass attribution through attention, softmax and normalization. EAP-IG and its 2025 successors carry the integrated-gradients idea to component and edge level. Evaluating attribution faithfulness has moved away from raw ERASER comprehensiveness and sufficiency toward OOD-controlled protocols (F-Fidelity, soft perturbations, ICE with statistical tests and random baselines). I found no paper that analyzes why activation×gradient attribution vanishes in pre-norm RMSNorm encoders with CLS pooling. The project's existing AttCAT-is-zero result therefore looks like a genuinely undocumented failure mode.

### Cited Findings
- AttnLRP derives Deep-Taylor-based LRP rules for softmax, the bilinear query-key product and layer normalization. It attributes both inputs and latent representations at roughly the cost of one backward pass, and it was tested on LLaMA-2, Mixtral 8x7b, Flan-T5 and ViTs. Code: github.com/rachtibat/LRP-eXplains-Transformers. — [AttnLRP, ICML 2024](https://proceedings.mlr.press/v235/achtibat24a.html); [arXiv 2402.05602](https://arxiv.org/abs/2402.05602)
- The AttnLRP authors argue that standard LRP rules do not fit softmax, bilinear attention or LayerNorm, and they report that attention-rollout baselines produce checkerboard artifacts on ViTs. — [arXiv 2402.05602v2](https://arxiv.org/html/2402.05602v2)
- One paper finds LayerNorm makes component attribution hard because every component's effect passes through the residual-dependent normalization scale. Removing LayerNorm cut direct-logit-attribution error from 50% to 0%, but attribution patching did not improve. — [arXiv 2507.02559](https://arxiv.org/html/2507.02559v1)
- Some modified-backprop attribution methods use a straight-through estimator to skip LayerNorm in transformers. This works in practice, but the reasons are "not well understood". — [arXiv 2310.08215](https://arxiv.org/pdf/2310.08215)
- RMSNorm is equivalent to LayerNorm on zero-mean inputs, since it rescales without re-centering. — [Pre-RMSNorm paper, arXiv 2305.14858](https://arxiv.org/pdf/2305.14858)
- LibraGrad (2024) rebalances gradient flow through ViT components to improve gradient attributions. It is the closest "fix the gradient path" analogue, but it is vision-only. — [arXiv 2411.16760](https://arxiv.org/pdf/2411.16760)
- A 2026 preprint (MambaLIFT) states a local conservation identity for backpropagated relevance. It notes that the LayerNorm gradient matters in the small-perturbation limit and that completeness alone does not establish faithfulness. — [arXiv 2611.25644](https://arxiv.org/pdf/2611.25644)
- EAP-IG (Hanna, Pezzelle, Belinkov 2024) takes gradients at points interpolated between clean and corrupted activations. Plain EAP can give near-zero scores where the loss is locally flat. The paper argues for judging circuits by faithfulness, meaning ablating everything outside the circuit preserves behaviour, rather than by overlap. Code: github.com/hannamw/eap-ig. — [arXiv 2403.17806](https://arxiv.org/abs/2403.17806)
- EAP-GP (2025) reports that EAP-IG suffers a saturation effect and proposes an adaptive "GradPath" integration path. — [arXiv 2502.06852](https://arxiv.org/html/2502.06852v1)
- A 2026 anchoring-pathways paper finds EAP-IG to be the most consistently faithful localization method in its setting. — [arXiv 2606.12818](https://arxiv.org/pdf/2606.12818)
- ROAR critique: an explainer with no information about the model can score better on ROAR ("blurriness bias"), so the authors warn against using it indiscriminately. — [arXiv 2304.13836](https://arxiv.org/html/2304.13836)
- F-Fidelity fine-tunes the model on random masks so that deletion metrics stop measuring OOD degradation. It validates on explainers degraded from a known-good one, so the true faithfulness ranking is known in advance. — [arXiv 2410.02970](https://arxiv.org/html/2410.02970v2)
- ICE (2026) criticizes ERASER for reporting raw scores without significance tests, using a single deletion operator that conflates faithfulness with OOD effects, and lacking random baselines. It proposes intervention-consistent evaluation. — [arXiv 2603.18579](https://arxiv.org/html/2603.18579v1)
- Soft-NC and Soft-NS (Zhao & Shan 2024) replace hard token deletion with soft perturbation to reduce the OOD problem. — cited in [arXiv 2601.03089](https://arxiv.org/html/2601.03089)
- Background (pre-2024): Integrated Gradients [arXiv 1703.01365](https://arxiv.org/abs/1703.01365); ERASER comprehensiveness and sufficiency [arXiv 1911.03429](https://arxiv.org/abs/1911.03429); attention rollout and flow [arXiv 2005.00928](https://arxiv.org/abs/2005.00928); contrastive explanations for LMs (Yin & Neubig 2022) [arXiv 2202.10419](https://arxiv.org/abs/2202.10419).

### Inferences
- Why the project's AttCAT result is zero (my derivation, not from a source): RMSNorm(x) = g ⊙ x/rms(x) is scale-invariant, being homogeneous of degree 0 in x. By Euler's identity, x · ∇ₓRMSNorm(x)ᵀv = 0 for any upstream v. Any attribution of the form ⟨activation, gradient⟩ taken on the input to an RMSNorm therefore has zero total projection along the activation direction at that point. With CLS pooling, the final-layer non-CLS states also have no direct path to the head. Together these predict the zero the project observed. This is a short, provable observation that I did not find in the literature (closest are [2507.02559](https://arxiv.org/html/2507.02559v1) and [2310.08215](https://arxiv.org/pdf/2310.08215)). It is worth a boxed proposition plus a figure in the paper.

**LEAD-1: Normalization-aware attribution audit for a pre-norm RMSNorm CLS-pooled encoder.**
- Core idea: formalize which attribution families are provably degenerate under scale-invariant normalization with CLS pooling (activation×gradient, AttCAT, and Grad×Input on post-norm states), then show that conservative alternatives recover signal on the same model: AttnLRP with identity or epsilon rules through RMSNorm, IG, and a stop-gradient-on-rms variant.
- Closest prior work: AttnLRP; LibraGrad (vision); [2507.02559](https://arxiv.org/html/2507.02559v1) (LayerNorm removal).
- Why novel: the existing analyses cover LayerNorm in decoders or ViTs. NeoBERT-style pre-RMSNorm encoders are new (2025), and nobody has documented this failure for them.
- Experiment: (a) a proposition and proof sketch, with a numerical check that ⟨h, ∂y/∂h⟩ ≈ 0 at each RMSNorm input. (b) Run Grad×Input, IG (50 steps, PAD/MASK baseline), AttnLRP (port the LXT rules to NeoBERT modules), Occlusion, and attention rollout. (c) Report the project's 73% top-word-hit metric for each method. (d) Measure faithfulness with ICE- or F-Fidelity-style OOD-controlled deletion, with random baselines and bootstrap CIs.
- Effort: about 1 week. Compute is small (363M-parameter model, inference plus backward, on CPU or MPS for a few thousand examples).
- Risks: porting AttnLRP rules to rotary embeddings and NeoBERT's SwiGLU needs care. The theoretical point may be judged "known folklore", so the paper should present it as a short, useful note rather than a headline claim.

---

## Q2. Mechanistic interpretability for classifiers/verifiers: SAEs, transcoders, crosscoders, circuits, truth directions

### Takeaway
SAEs have been used for classification, but mostly on decoder LLMs such as Pythia and Gemma. I found no SAE study of a BERT-style or ModernBERT-style encoder's internal features for interpretability; the closest is a retrieval SAE on ModernBERT. Crosscoder "model diffing" between base and fine-tuned models is now an established 2025 method, with known artifacts and a fix (Latent Scaling). The "truth direction" literature is contested: one universal direction versus several polarity- or domain-specific ones. Negation polarity is the classic confound, which maps directly onto the project's negation-dominance finding.

### Cited Findings
- ClassifSAE (2025) is an SAE with a classifier head and an activation-rate sparsity loss, evaluated on four fine-tuned Pythia models. — [arXiv 2506.23951](https://www.arxiv.org/abs/2506.23951)
- Gallifant et al. (EMNLP 2025) find SAE features used for classification reach macro-F1 > 0.8, beating hidden-state and BoW baselines. They study layer choice, width, pooling and binarization. — [arXiv 2502.11367](https://arxiv.org/abs/2502.11367)
- SlideOn-SAE is a 32,768-latent SAE on DenseOn token representations, with a ModernBERT-base backbone. It is used to initialize sparse retrieval, not for interpretability. — [Hugging Face, lightonai/SlideOn-SAE](https://huggingface.co/lightonai/SlideOn-SAE)
- SAEs on a bidirectional masked genomics encoder (Nucleotide Transformer) found features learned during pretraining, checked against a randomly initialized control. — [Oxford ORA](https://ora.ox.ac.uk/objects/uuid:62a5fd92-5bb6-48ca-89bf-f70c0325778e/files/scn69m660q)
- Crosscoder diffing: the standard L1 crosscoder can falsely label shared concepts as fine-tune-exclusive. "Latent Scaling" corrects this (Gemma-2-2B base vs chat). — [arXiv 2504.02922](https://arxiv.org/abs/2504.02922v2)
- Anthropic's crosscoder-diffing update: model-exclusive features tend to be denser and more polysemantic, and shared features with low decoder cosine are often single-token and context-specific. — [Transformer Circuits 2025](https://transformer-circuits.pub/2025/crosscoder-diffing-update/)
- Cross-architecture crosscoders (2026) extend diffing beyond base-vs-fine-tune. — [arXiv 2602.11729](https://arxiv.org/pdf/2602.11729)
- Sparse Feature Circuits / SHIFT (Marks et al.) removes a classifier's sensitivity to unintended signals by ablating human-judged SAE features. — [arXiv 2403.19647](https://arxiv.org/html/2403.19647v3)
- SAEBench (Karvonen et al.) automates SHIFT into a spurious-correlation-removal (SCR) metric. It ranks SAE features by probe attribution and zero-ablates the top L. — [arXiv 2411.18895](https://arxiv.org/abs/2411.18895)
- A 2026 audit warns that an SAE decoder atom can sit in the right place geometrically while the encoder never fires on the concept. It recommends checking ablation specificity. — [arXiv 2607.12166](https://arxiv.org/pdf/2607.12166)
- Truth is Universal (Bürger et al. 2024): the affirmative-only truth direction is a mix of a general direction t_G and a polarity-sensitive direction t_P, which explains why probes fail on negated statements. Reported across several LLMs. — [arXiv 2407.12831](https://arxiv.org/abs/2407.12831)
- Bao et al. (Findings ACL 2025): not every LLM has a consistent truth direction, and consistency tracks capability. — [arXiv 2506.00823](https://arxiv.org/pdf/2506.00823)
- 2026 preprints: truth probes generalize across five "truth types" but fail on sycophantic or expectation-inverted lies [arXiv 2602.20273](https://arxiv.org/pdf/2602.20273). Truth directions are reliable mainly for factual recall and break down when intermediate computation is needed [arXiv 2604.03754](https://arxiv.org/html/2604.03754v1).
- EAP-IG and the faithfulness-over-overlap criterion for circuits — [arXiv 2403.17806](https://arxiv.org/abs/2403.17806). Background: ACDC [arXiv 2304.14997](https://arxiv.org/abs/2304.14997); Geometry of Truth [arXiv 2310.06824](https://arxiv.org/abs/2310.06824).

### Inferences
**LEAD-2: Minimal-pair circuit discovery across 20 Hebrew error families (EAP-IG on the verifier).**
- Core idea: the augmentation pipeline already produces exact clean/corrupt pairs, such as a summary with and without a binyan swap. That is the ideal input for activation patching and EAP-IG, which normally need hand-built corrupted prompts. Find per-family circuits (heads and MLPs) and measure overlap: is there one shared "inconsistency detector" with family-specific feeders?
- Closest prior work: EAP-IG [2403.17806](https://arxiv.org/abs/2403.17806); EAP-GP [2502.06852](https://arxiv.org/html/2502.06852v1); circuit work on IOI-style tasks in decoders.
- Why novel: I found no circuit analysis of an encoder fact-verifier, of a fine-tuned NLI-style classifier, or of Hebrew morphology. The 20-family taxonomy produces a family × circuit matrix, which is a distinctive figure.
- Experiment: for each family, take about 100 pairs and use the metric logit(unfaithful) on corrupt minus clean. Run EAP-IG (handling RoPE and pre-norm by patching residual and head outputs), keep the top-k edges, and plot a faithfulness curve against k. Validate with full activation patching on the top 20 components. Cross-family Jaccard over edges. Then link to the probe: does the shared "unfaithful" direction get written by the shared circuit components?
- Effort: 2–3 weeks. Compute is light (28 layers, 4,096 context, but summary-plus-article pairs can be truncated). TransformerLens does not support NeoBERT natively; nnsight works on arbitrary HF modules.
- Risks: long source articles make edge counts very large, so node-level patching may be needed first. Single-error pairs where the model doesn't flip have a near-zero logit difference, which makes circuits noisy. That noise is itself a finding (see LEAD-4).

**LEAD-3: SAE plus crosscoder diffing of NeoDictaBERT base vs MorphEvalHeb (fine-tuned).**
- Core idea: train a TopK SAE on the middle-layer residual where the decision forms, and a crosscoder across base and fine-tuned at that layer. Ask which features fine-tuning created (verifier features such as "number mismatch with source") versus re-weighted (morphology features already present in DictaBERT). Then run SHIFT-style ablation of negation features to test whether this un-masks co-occurring errors.
- Closest prior work: [2504.02922](https://arxiv.org/abs/2504.02922v2); [Transformer Circuits diffing](https://transformer-circuits.pub/2025/crosscoder-diffing-update/); SHIFT [2403.19647](https://arxiv.org/html/2403.19647v3); classification SAEs [2502.11367](https://arxiv.org/abs/2502.11367).
- Why novel: as far as these searches show, SAEs and crosscoders have not been applied as interpretability tools to an encoder, to a Hebrew model, or to base-vs-fine-tuned diffing of a verifier. The "what did fine-tuning add" framing is clean and paper-friendly.
- Experiment: collect about 20–50M token activations from Hebrew news plus summaries at layers around 14–18. Train a TopK SAE (width 16k–32k) using SAELens or dictionary_learning, then a crosscoder. Auto-label features with an LLM over top-activating Hebrew contexts. Report which features align with the 20 families (AUROC per family), check that each feature is causally used by ablating it (following [2607.12166](https://arxiv.org/pdf/2607.12166)), and report the negation-ablation effect on co-occurring-error recall.
- Effort: 3–4 weeks. Compute: 1 GPU for about 1–2 days, or a large Apple-silicon machine. The CrowdStrike/ollama constraint does not apply because this is plain HF and PyTorch.
- Risks: SAE features for Hebrew may be hard to label. Exclusive-feature artifacts call for Latent Scaling. Encoder SAE quality is less proven than decoder SAE quality, which is an open risk.

**LEAD-7: The "unfaithful direction" versus the truth-direction literature.**
- Core idea: test whether the project's single shared direction is t_G-like, meaning general, or mixed with a polarity component that would explain negation dominance (Bürger et al.). Also check whether the generator LLM's error-family directions align with the verifier's after a learned linear map.
- Closest prior work: [2407.12831](https://arxiv.org/abs/2407.12831); [2506.00823](https://arxiv.org/pdf/2506.00823).
- Why novel: the truth-direction work studies decoders on true/false statements, not encoders on source–summary consistency, and not morphology errors.
- Experiment: fit directions separately on negation-only and non-negation errors, then decompose into general and polarity parts as in Bürger et al. Remove the polarity part and test whether masking of co-occurring errors drops.
- Effort: about 1 week on existing probe code. Risk: a crowded framing. It reads best as a sub-section of the probe story, not a headline.

### Gaps
- I found no published SAE interpretability study on BERT, ModernBERT or NeoBERT internals. That is good news for novelty, but it should be confirmed with one more targeted check (for example "sparse dictionary learning BERT" on ACL Anthology).
- NeoBERT support in TransformerLens, SAELens and nnsight was not verified.

---

## Q3. Interpretability of NLI / fact-checking / hallucination detectors; explaining misses; shortcuts

### Takeaway
Interpretability for hallucination and consistency detection in 2025–2026 is mostly probe-based detectors built inside generator LLMs. It is not interpretation of a trained verifier. I found no mechanistic study of an NLI-style factual-consistency classifier. The literature also says outright that probe decodability ≠ causal use, which is exactly the project's "encodes the changed word, but doesn't use it" finding. That turns the result into a contribution, provided it is tested causally.

### Cited Findings
- A linear residual probe on an observer model flags contextual hallucinations and can steer them. The paper also releases ContraTales (2,000 contradiction examples). — [arXiv 2507.23221](https://arxiv.org/html/2507.23221v1)
- InterpDetect uses mechanistic external-context and parametric-knowledge scores for RAG hallucination detection (NeurIPS 2025 workshop). — [arXiv 2510.21538](https://arxiv.org/html/2510.21538v1)
- LAFaCT (ACL 2026) localizes fact-critical tokens and analyzes only their hidden states. — [ACL 2026 long.312](https://aclanthology.org/2026.acl-long.312.pdf)
- Representation-based broad hallucination detectors fail to generalize out of distribution. The authors recommend comparing against naive and linear baselines on shifted data. — [arXiv 2509.19372](https://arxiv.org/pdf/2509.19372)
- Decodability vs causality: in counting ViTs, middle-layer tokens are causally strong but weakly decodable, while final-layer tokens are decodable but inert. — [arXiv 2510.09794](https://arxiv.org/pdf/2510.09794)
- A NeurIPS 2026 paper finds probe subspaces with identical R² can differ in causal effect by about 100×, and which subspace a probe finds depends on its regularization. — [NeurIPS 2026 virtual 162668](https://neurips.cc/virtual/2026/162668)
- Amnesic probing (Elazar et al. 2021, background) is the standard causal test, and is used for grammatical number. — [arXiv 2204.08831](https://arxiv.org/pdf/2204.08831); background [arXiv 2006.00995](https://arxiv.org/abs/2006.00995)
- Negation shortcut: late-layer heads push positive answers on negated prompts, ablating them improves accuracy, and they trace back to pretraining (ICML 2026). — [arXiv 2605.03052](https://arxiv.org/abs/2605.03052)
- Mid-layer heads (layers 4–6) carry negation sensitivity in GPT-2 small. — [arXiv 2603.12423](https://arxiv.org/html/2603.12423v1)
- "Short-circuiting Shortcuts" finds attention heads that commit to a label before processing the full input in text classification. — [arXiv 2505.06032](https://arxiv.org/html/2505.06032v1)
- Background: MNLI negation-word annotation artifacts. — [arXiv 2103.06922](https://arxiv.org/pdf/2103.06922)

### Inferences
**LEAD-4: "Encoded but not used" — causal explanation of single-error misses (the strongest lead).**
- Core idea: on missed single-error cases, show that (i) the edit is linearly decodable at the edited token, (ii) the information does not reach the CLS decision subspace, and (iii) one can localize where it is dropped (which layer, which attention route) and whether there is a threshold that accumulating errors cross.
- Closest prior work: decodability ≠ causality [2510.09794](https://arxiv.org/pdf/2510.09794), [NeurIPS 2026](https://neurips.cc/virtual/2026/162668); amnesic probing; "Opening LLM judges", where the verdict is wrong but a probe recovers the signal ([arXiv 2609.32407](https://arxiv.org/pdf/2609.32407)).
- Why novel: this is the first "knows-but-doesn't-say" analysis for a trained factual-consistency verifier. It gives a mechanistic explanation of the weak single-error recall reported by FactCC/AlignScore-type metrics, which is a widely recognized but unexplained weakness of the genre.
- Experiment: (1) per-token probes for "this token was edited" at each layer. (2) Path patching: patch the edited-token residual from a multi-error example into a single-error one and measure the CLS logit. (3) Attention-to-edit mass from CLS by layer, missed vs caught. (4) Dose–response curve of logit vs number of errors, with the projection on the "unfaithful" direction. (5) LEACE or INLP removal of the edit-probe direction (amnesic). If removal does not change the verdict on single errors, the information is unused.
- Effort: 1–2 weeks, building on existing probe and attribution code.
- Risks: needs careful controls (random-direction ablations, regularization sweeps per the NeurIPS 2026 paper).

**LEAD-5: Negation as an attribution/decision "masker".** Map the negation-dominance result onto negation-head findings ([2605.03052](https://arxiv.org/abs/2605.03052)). Find which heads route negation to CLS, ablate them, and measure whether co-occurring errors become detectable. Effort is about 1 week. This lead is moderately crowded but cheap, and it pairs well with LEAD-2.

### Gaps
- I found no 2024–2026 mechanistic study of an NLI or factual-consistency classifier (encoder) specifically. This is either open or missed by search; it is worth a quick ACL Anthology check for "AlignScore interpretability" or "SummaC attribution".

---

## Q4. Explainability for morphologically rich languages; subword→morpheme aggregation; Hebrew/Arabic

### Takeaway
This is the least crowded area and the most natural fit. A 2026 SIGTURK paper (MAFEX) shows that projecting token attributions onto morphemes dramatically improves localization in Turkish. A 2026 Arabic XAI survey explicitly calls for morpheme- and clitic-level explanation evaluation but reports no experiments. I found nothing for Hebrew.

### Cited Findings
- MAFEX (Yagiz & Horasan, SIGTURK 2026), "Beyond the Token: Correcting the Tokenization Bias in XAI via Morphologically-Aligned Projection", names Tokenization–Morphology Misalignment (TMM). It treats attribution as a linear projection from the token basis to the morpheme basis and reports F1@1 of 91.25% vs 13.75% for token-level IG, SHAP and DeepLIFT on a 20-item benchmark. Models: BERTurk, BERTurk-Sentiment, Cosmos-BERT, Kumru-2B. — [ACL Anthology 2026.sigturk-1.19](https://aclanthology.org/2026.sigturk-1.19)
- An Arabic XAI survey argues token heatmaps are insufficient when decisions depend on morphology or orthography. It calls for evaluation at the morpheme, clitic, stem, lemma and diacritic level and for surface-form perturbation tests such as varying clitic segmentation. It is a position paper with no experiments. — [arXiv 2608.26144](https://arxiv.org/pdf/2608.26144)
- Subword tokenization does not severely harm morphological learning in MRLs. The problem is worst for non-concatenative root-and-pattern morphology (Hebrew, Arabic). — [Breaking Character, arXiv 2204.04748](https://arxiv.org/abs/2204.04748)
- Dialectal Arabic BERT probing: morphology is learned in lower and middle layers, syntax in higher layers. — [BlackboxNLP 2022](https://aclanthology.org/2022.blackboxnlp-1.8)

### Inferences
**LEAD-6: Morpheme-level and template-level attribution for Hebrew (MorphAttr-Heb).**
- Core idea: Hebrew errors such as binyan swaps (root kept, template changed), prefix clitics (ו/ה/ב/ל/ש/מ/כ), construct state and gender suffixes live below the word and often below or across the token. Project token attributions onto (a) Dicta morphological segments (prefix, host, suffix) and (b) a root-versus-template decomposition. Evaluate localization at the level where the injected error actually lives. A further novel step goes beyond MAFEX: for non-concatenative binyan errors, the "morpheme" is discontinuous. Define attribution to the template through counterfactual substitution (swap the binyan while keeping the root, and vice versa) rather than through spans.
- Closest prior work: MAFEX ([2026.sigturk-1.19](https://aclanthology.org/2026.sigturk-1.19)), which is Turkish and concatenative; the Arabic survey ([2608.26144](https://arxiv.org/pdf/2608.26144)), which has no experiments.
- Why novel: this would be the first Hebrew explanation evaluation and the first treatment of non-concatenative (root/template) attribution. It also makes the existing 73% word-hit result finer-grained: does the model attend to the clitic ב- or to the host noun?
- Experiment: segment with DictaBERT-seg or the joint morph model. Build a token→morpheme projection matrix from character offsets. Compare Hit@1 at token, word and morpheme level for each of the 20 families and each attribution method from LEAD-1. Add a template-counterfactual occlusion score. Report which families are "sub-token" (attribution mass split across tokens) and whether those are exactly the low-recall families.
- Effort: about 1–2 weeks. Compute is minimal.
- Risks: segmenter errors on generated text. A reviewer may see it as an incremental port of MAFEX. The non-concatenative angle and the link to recall are what make it more than a port.

### Gaps
- I found no Hebrew-specific interpretability or attribution paper. It is unclear how MAFEX computes its projection weights, since the abstract page did not say.

---

## Q5. Using explanations to improve the model (explanation-guided training, RRR, rationale supervision)

### Takeaway
Rationale supervision for NLI continues (JEDI 2025; "learning from sufficient rationales", 2025). Prior work notes it can leave models brittle. SAE-feature ablation (SHIFT/SCR) and orthogonality regularizers are the 2025 "interpretability → fix" tools. The project has free, exact span labels from augmentation, which most rationale work lacks.

### Cited Findings
- JEDI (2025) is an extractive fact-decomposition NLI model in one forward pass. It reports better OOD and adversarial robustness than models trained only on extractive rationale supervision, and notes prior evidence that rationale supervision leaves models open to superficial pattern matching. — [arXiv 2509.18901](https://arxiv.org/html/2509.18901v1)
- Kamp et al. (IJCNLP-AACL 2025), "Learning from Sufficient Rationales", studies how explanation faithfulness relates to token-level rationale regularization. I saw only the metadata. — [ACL Anthology 2025.ijcnlp-long.162](https://aclanthology.org/2025.ijcnlp-long.162)
- Human NLI highlight rationales are ambiguous as supervision, because the same span can be highlighted for different reasons. — search result in [arXiv 2510.25497](https://arxiv.org/abs/2510.25497v2) (snippet only; attribution not confirmed)
- Wu et al. (KDD 2025) regularize classifier weights to be dissimilar to an identified unintended feature instead of ablating. — [arXiv 2502.14133](https://arxiv.org/html/2502.14133v2)
- SHIFT/SCR feature ablation for debiasing classifiers. — [arXiv 2403.19647](https://arxiv.org/html/2403.19647v3); [arXiv 2411.18895](https://arxiv.org/abs/2411.18895)
- Background: Right for the Right Reasons (Ross et al. 2017) penalizes input gradients outside allowed regions. — [arXiv 1703.03717](https://arxiv.org/abs/1703.03717)

### Inferences
**LEAD-8: Mechanism-guided fine-tuning to fix single-error recall.**
- Core idea: use the diagnosed mechanism, not human rationales, as the training signal. Three variants: (a) an attribution-alignment loss that pushes IG or Grad×Input mass onto the known edit span (RRR-style, with free gold spans); (b) a "use-it" loss that encourages the CLS decision-direction projection to respond to single edits, contrasting clean/corrupt pairs with a margin on the logit difference; (c) adding an auxiliary token-level edit-detection head that feeds CLS. Test whether single-error recall improves without hurting AUC, and whether attribution faithfulness improves (ICE-style).
- Closest prior work: RRR (2017), JEDI ([2509.18901](https://arxiv.org/html/2509.18901v1)), SHIFT.
- Why novel: this closes the loop. The interpretability finding ("encoded but unused", LEAD-4) motivates an intervention that measurably fixes a known metric weakness. Reviewers value that loop.
- Effort: 2–3 weeks. Each run fully fine-tunes 363M parameters on 1 GPU (hours per run).
- Risks: (a) is the most-explored variant, and gradients in losses are expensive (double backprop). Gains may come from better data balance rather than the mechanism, so it needs a control that matches the extra single-error data. It should be weighed against the "no severity ranking" constraint, since this lead does not rank errors.

---

## Q6. Self-explanations from LLM judges vs post-hoc explanations; CoT faithfulness for factuality verdicts

### Takeaway
CoT faithfulness measurement is active (FaithCoT-Bench, C2-Faith) and known to depend strongly on the measuring method. "Latent judges", meaning probes on judge activations, are an active 2025–2026 line that shows verdicts can be wrong while hidden states hold the right signal. The intersection of injected-edit ground truth, Hebrew, and checking whether the judge's cited span matches the true edit and its internals looks open, but it is closer to crowded territory than the encoder leads.

### Cited Findings
- FaithCoT-Bench frames instance-level CoT unfaithfulness detection as a discriminative task and releases FINE-CoT, with expert annotation over 4 LLMs × 4 domains. — [arXiv 2510.04040](https://arxiv.org/html/2510.04040v1)
- C2-Faith (GEM 2026) tests whether LLM judges can assess causal and coverage faithfulness of CoT, using controlled perturbations of PRM800K. — [ACL Anthology 2026.gem-main.62](https://aclanthology.org/2026.gem-main.62/)
- Measured faithfulness depends on the measuring classifier: 74.4% with regex only, 82.6% with a pipeline, and 69.7% with a Sonnet judge, on the same data. — [arXiv 2603.20172](https://arxiv.org/html/2603.20172v1)
- Judges are misled by fluent but wrong reasoning chains (ACL 2026). — [ACL 2026 long.2082](https://aclanthology.org/2026.acl-long.2082.pdf)
- In fact-checking explanation work, faithfulness to evidence is distinct from factuality, and common metrics correlate poorly with human judgments. — [TU Delft repository](https://repository.tudelft.nl/file/File_433b295c-6956-4bce-a61a-b6c221d9d1aa)
- Probes on judge activations can extract judgments more accurately or cheaply than logit or generation-based judging. — [arXiv 2503.17755](https://web3.arxiv.org/pdf/2503.17755); [arXiv 2509.24678](https://arxiv.org/html/2509.24678v1)
- Across 64 open-weight evaluators, the final verdict can be wrong while a probe on frozen activations recovers the preference. Whether judges use that information is unresolved. — [arXiv 2609.32407](https://arxiv.org/pdf/2609.32407)
- "What LLM Forecasters Know but Don't Say" probes internals for calibration and CoT faithfulness using causal perturbations. — [arXiv 2607.08046](https://arxiv.org/pdf/2607.08046)
- I found no paper probing an LLM judge's hidden states for summary faithfulness specifically.

### Inferences
**LEAD-9: Verifier and judge — do self-explanations point at the real edit?**
- Core idea: because injected edits give the true error location, the same items can be scored with (i) the encoder's post-hoc attribution, (ii) an LLM judge's self-explanation (the span it quotes), (iii) a counterfactual test (does reverting the quoted span flip the judge's verdict?), and (iv) a probe on the judge's hidden states (latent judge). The question is how often each explanation is right and faithful, and whether the latent judge "knows" errors that the verbal judge misses. This parallels LEAD-4 for the encoder.
- Closest prior work: [2609.32407](https://arxiv.org/pdf/2609.32407), [2510.04040](https://arxiv.org/html/2510.04040v1), [2603.20172](https://arxiv.org/html/2603.20172v1).
- Why novel: ground-truth error locations make "is the explanation correct" measurable without human annotation. The study is Hebrew and morphology-specific, and it puts an encoder and a judge side by side under the same localization metric.
- Experiment: about 500 single-error and multi-error items. An open-weight judge (for example a Qwen or DictaLM-class model via HF transformers, per the project's no-ollama constraint) produces a verdict plus a quoted span. Metrics: span Hit@1 against the gold edit, counterfactual sufficiency (reverting the span flips the verdict), and latent-judge AUROC by layer. Compare with MorphEvalHeb attribution Hit@1.
- Effort: 1–2 weeks. Compute: a 7–12B model on 1 GPU.
- Risks: CoT-faithfulness is crowded and depends on how it is measured ([2603.20172](https://arxiv.org/html/2603.20172v1)). Keep this as a supporting comparison rather than the main novelty.

### Gaps
- I did not verify which open Hebrew-capable LLM judges have accessible hidden states with acceptable Hebrew factuality accuracy.

---

## Ranking (crowded vs open), my judgement
1. LEAD-4 "encoded but unused" causal analysis: **open**, high impact, builds directly on existing results, cheap.
2. LEAD-6 Hebrew morpheme/template attribution: **open** (only MAFEX for Turkish; the Arabic survey has no experiments), cheap, uniquely Hebrew.
3. LEAD-2 minimal-pair EAP-IG circuits per error family: **open** for encoder verifiers, medium effort, distinctive figure.
4. LEAD-1 RMSNorm/CLS attribution degeneracy proposition plus AttnLRP: **semi-open**, cheap, good methods note.
5. LEAD-3 SAE/crosscoder diffing base vs fine-tuned: **open for encoders** but highest effort and risk.
6. LEAD-8 mechanism-guided fine-tuning: semi-crowded (RRR, rationales), but it closes the loop and is valuable if LEAD-4 succeeds.
7. LEAD-5 negation heads and LEAD-7 truth-direction decomposition: **crowded** framings, cheap sub-analyses.
8. LEAD-9 judge self-explanations: **crowded**; use as a comparison only.
