# Causal rigor for "why did the LLM say X" claims, and cause -> repair mapping for context-unfaithful generation

Scope note: sources verified this session by fetching the arXiv abstract (and for Zhang & Nanda and CAA, the full HTML) are marked [verified]. Sources cited from prior knowledge, not re-fetched, are marked [not re-verified]. The report writer should treat the second group as lower confidence on exact numbers.

## A1. Pitfalls of activation patching / causal tracing (corruption, metrics, localization vs editing, subspace illusions)

### Takeaway
Patching results depend heavily on choices of corruption method, metric, window size and ablation type. Default to in-distribution corruption (symmetric token replacement, i.e. a real minimal-pair counterfactual), logit difference as the metric, single-layer patching first, and report sensitivity to alternatives. A clean localization does not show that the location is where a fix should go.

### Cited Findings
- Changing methodological details (metric, corruption method) in activation patching "can lead to disparate interpretability results" across localization and circuit-discovery settings — [Zhang & Nanda 2024, ICLR, arXiv 2309.16042](https://arxiv.org/abs/2309.16042) [verified]
- Zhang & Nanda recommend symmetric token replacement (STR) over Gaussian noise (GN): "We advocate for STR, as it supplies in-distribution corrupted prompts." They are "concerned that GN corruption puts the model off distribution by introducing noise never seen during training." GN is a fallback "when token alignment or lack of analogous tokens makes STR unsuitable." GN is the ROME-style causal-tracing corruption — [Zhang & Nanda 2024 (full text)](https://arxiv.org/html/2309.16042) [verified]
- Metrics: "We generally recommend avoiding using probability as the metric", because probability is non-negative and misses components that push in the negative direction. Logit difference is preferred ("a convincing metric for localization"). KL divergence is reasonable for circuit discovery — [Zhang & Nanda 2024](https://arxiv.org/html/2309.16042) [verified]
- Sliding-window (multi-layer) patching can inflate localization through non-linear joint effects. Recommendation: "experimenting with single-layer patching first". Read window results as joint effects — [Zhang & Nanda 2024](https://arxiv.org/html/2309.16042) [verified]
- Try different corrupted token positions: corrupting different tokens recovered different components in IOI — [Zhang & Nanda 2024](https://arxiv.org/html/2309.16042) [verified]
- Heimersheim & Nanda's tutorial covers the "many subtleties" of applying and interpreting patching, including the different ways to patch and metric pitfalls. From memory of the full text, not re-verified: denoising (clean->corrupt patching) tests sufficiency, noising (corrupt->clean) tests necessity, and the two can disagree when the circuit has AND/OR structure or backup components — [Heimersheim & Nanda 2024, arXiv 2404.15255](https://arxiv.org/abs/2404.15255) (abstract verified; details [not re-verified])
- Circuit faithfulness scores "are not robust": they change substantially with small differences in how components are ablated (e.g. zero vs mean vs resample, which positions), so a score reflects methodological choices as much as the circuit. The authors released the auto-circuit library — [Miller, Chughtai & Saunders 2024, arXiv 2407.08734](https://arxiv.org/abs/2407.08734) [verified]
- Interpretability illusion: a subspace patch can change the output by "activating a dormant parallel pathway" that is causally disconnected from the model's normal computation. Shown in IOI and factual recall, and linked to rank-1 fact editing, which may explain localization/editing disagreement — [Makelov, Lange & Nanda 2023/ICLR 2024, arXiv 2311.17030](https://arxiv.org/abs/2311.17030) [verified]
- Localization does not inform editing: causal-tracing localization (mid-layer MLPs) did not predict which layer is best to edit. Layer choice predicted editing success much better than tracing did. "Better mechanistic understanding … doesn't necessarily lead to better ways of changing behavior" — [Hase et al. 2023, NeurIPS, arXiv 2301.04213](https://arxiv.org/abs/2301.04213) [verified]

### Inferences
- For this project, minimal-pair log-prob margins with a counterfactual source (e.g. source paragraph with corrected gender/number) are the STR-style, in-distribution design that Zhang & Nanda favour. Source-paragraph ablation by deletion is closer to zero ablation and changes length and position, so it is OOD-ish. Prefer replacement with a neutral or counterfactual paragraph of similar length, and report both.
- Use logit difference (correct form minus erroneous form) as the primary metric. This is already the "margin". Avoid reporting only p(correct).
- Hase et al. and Makelov et al. both warn against "we localized it at layer L, therefore steering/editing at L will fix it". A failed steering repair does not refute a localization, and a successful patch does not show the mechanism is real. Keep diagnosis claims and repair claims separate.
- All of these methods (single-layer residual/attention/MLP patching with TransformerLens or nnsight, or plain PyTorch hooks) run on a Mac with MPS for 1.7B models. 8B fp16 needs about 16 GB plus activations, so it is feasible on 32 GB+ unified memory; per-layer sweeps are slow but practical.

### Gaps
- Exact Heimersheim & Nanda guidance on denoising vs noising was not re-fetched.
- I found no patching best-practice study on non-English or morphologically rich languages. Multi-token Hebrew forms (prefix clitics plus inflection) make STR token alignment harder, which is exactly the case where Zhang & Nanda allow GN as a fallback.

## A2. Logit lens vs tuned lens vs Patchscopes; reliability in early/mid layers and in multilingual models

### Takeaway
The raw logit lens is "often brittle", especially in early layers, and is biased toward the model's output basis. The tuned lens (trained per-layer affine probes) is more reliable. In multilingual models, mid-layer decoding often surfaces English (or the dominant language) rather than the target language, so a "wrong Hebrew form appears at layer L" reading needs care.

### Cited Findings
- The tuned lens trains an affine probe per block of a frozen model. Tested on autoregressive LMs up to 20B parameters, it is "more predictive, reliable, and unbiased than the logit lens", which is "often brittle" — [Belrose et al. 2023, arXiv 2303.08112](https://arxiv.org/abs/2303.08112) [verified]; code at [github.com/AlignmentResearch/tuned-lens](https://github.com/AlignmentResearch/tuned-lens) [not re-verified]
- Multilingual Llama-2 decoded across layers shows three phases: early layers far from output embeddings, middle layers where the correct concept decodes but the English version gets higher probability ("concept space" closer to English), and final layers moving into the input-language-specific "output space". Evidence comes from Llama-2 only, with constrained single-token prompts — [Wendler et al. 2024, ACL, arXiv 2402.10588](https://arxiv.org/abs/2402.10588) [verified]
- Patchscopes uses the model itself to verbalize hidden states by patching them into an inspection prompt. It unifies vocabulary-projection methods as special cases and claims to mitigate their failure to inspect early layers. It also enables cross-model inspection (a larger model explaining a smaller model's states) — [Ghandeharioun et al. 2024, ICML, arXiv 2401.06102](https://arxiv.org/abs/2401.06102) [verified]

### Inferences
- Logit-lens evidence should be reported only for mid-to-late layers and only as a comparison between the two competing Hebrew forms (logit difference per layer). Absolute "top-1 at layer L" readings are unreliable. If both forms are multi-token, compare first differing tokens and state that.
- Training a tuned lens for DictaLM-3.0-1.7B on Hebrew text is feasible on a Mac: one affine map per layer, a few hundred MB of Hebrew text, hours on MPS. For Qwen3-8B, check whether a pretrained lens exists before training one.
- A Hebrew-specific risk: under the latent-English picture, gender/number morphology may only be resolved in late "output-space" layers. An early-layer null is then expected and is not evidence that the context was ignored.

### Gaps
- I found no published tuned-lens or logit-lens validation on Hebrew or on Qwen3/DictaLM. Transfer of the Wendler finding to Qwen3 (Chinese/English-heavy) and DictaLM (Hebrew-continued-pretraining) was not established.

## A3. Proxy-model validity: inferring a closed model's error cause from an open stand-in

### Takeaway
Universality is partial at best: algorithms and component types can recur across scale and training, but specific neurons and heads mostly do not. Proxy analysis can support "this cause is sufficient to produce this error in a model like X". It cannot support "this is why the closed model erred", unless the proxy reproduces the same error on the same input and the cause is a model-independent property (source text, tokenizer).

### Cited Findings
- Only about 1-5% of neurons are "universal" (consistently correlated) across five GPT-2 models that differ only in random seed. Neural mechanisms are at most partly universal — [Gurnee et al. 2024, arXiv 2401.12181](https://arxiv.org/abs/2401.12181) [verified]
- Across Pythia models from 70M to 2.8B and 300B tokens, task abilities and their supporting component types emerge at similar token counts. Circuit algorithms persist even when the specific heads implementing them change. No claims are made beyond 2.8B or across model families — [Tigges et al. 2024, NeurIPS, arXiv 2407.10827](https://arxiv.org/abs/2407.10827) [verified]
- Non-identifiability: even in fully enumerable small networks, multiple circuits reproduce the same behaviour, one circuit admits several interpretations, and one algorithm aligns with different subspaces — [Méloux et al. 2025, ICLR, arXiv 2502.20914](https://arxiv.org/abs/2502.20914) [verified]
- Circuit analysis on a 70B model (Chinchilla) found that known techniques scaled, but the identified features only partly explained behaviour on held-out variants — [Lieberum et al. 2023, arXiv 2307.09458](https://arxiv.org/abs/2307.09458) [not re-verified]

### Inferences
- Proposed tiered evidence standard for the 7 closed-model errors:
  - (T1) Model-independent causes (a misleading source sentence, or an ambiguity present in the source) can be claimed for the closed model when the closed model is re-queried and the error reappears (or disappears) with the source edited. This needs only API access and is the strongest test available.
  - (T2) Tokenizer-cost causes transfer only if the closed model's tokenizer is known (e.g. via tiktoken for OpenAI models) or measurable (e.g. token counts in usage metadata). Otherwise state that they are proxy-only.
  - (T3) Prior-over-context claims made on a proxy show only that "an open Hebrew model of similar size has the same prior". Label them as "consistent with". Strengthen with ≥2 proxies from different families agreeing (DictaLM and Qwen3 qualify), and by checking that the proxy actually reproduces the error in free generation on the same source.
- The 4 errors that did not reproduce on retry are evidence of sampling stochasticity. Estimate the error rate with N samples per item (e.g. 20-50 at the original temperature) before calling any cause. An error produced 1 time in 50 needs a different explanation (a sampling tail) than one produced 45 times in 50 (a systematic preference).

### Gaps
- I found no published study validating proxy-model root-cause analysis for closed-model errors specifically. This appears to be an open methodological question; say so explicitly in the paper.

## A4. Teacher-forced scoring vs free generation

### Takeaway
Probability-based (forced-choice) scores and generated outputs often disagree. A forced-choice margin shows a preference conditional on the forced prefix; it does not show that the model would produce the error, or the fix, when sampling. Every repair or diagnosis should be confirmed in sampled generation.

### Cited Findings
- On multiple-choice tasks, "the prevalent probability-based evaluation method inadequately aligns with generation-based prediction" — [Lyu, Wu & Aji 2024, arXiv 2402.13887](https://arxiv.org/abs/2402.13887) [verified; abstract gives no numeric agreement rates]
- Decoding strategy alone changes faithfulness: large-beam beam search gave the most faithful summaries and nucleus sampling the least, across two datasets, four automatic metrics and human evaluation — [Wan et al. 2023, EACL, arXiv 2303.03278](https://arxiv.org/abs/2303.03278) [verified]
- Generator-validator inconsistency: models often "validate" answers inconsistent with what they generate — [Li et al. 2023, "Benchmarking and Improving Generator-Validator Consistency", arXiv 2310.01846](https://arxiv.org/abs/2310.01846) [not re-verified]

### Inferences
- Validation protocol:
  1. Report the forced-choice margin on the exact prefix that the original summary had up to the error token. The prefix matters because of exposure bias: the erroneous form may be conditioned on the model's own earlier tokens.
  2. Also score with a model-generated prefix, if the proxy's prefix differs.
  3. Sample N continuations from that prefix, and N full summaries, at the deployment temperature, and count the error rate with and without the repair. Report a binomial CI or Fisher test.
  4. Treat a repair as working only if the sampled error rate drops and an off-target check (fluency, other facts) does not degrade.
- DoLa "fixed 2 cases in forced scoring but made a third worse" is a forced-choice result. It must be re-run in generation before any claim is made.

### Gaps
- I found no study quantifying forced-vs-generated disagreement specifically for morphological agreement or summarization token-level errors.

## A5. Faithfulness, completeness and minimality criteria; causal abstraction; pre-registration

### Takeaway
Use the IOI triad (faithfulness, completeness, minimality) and interchange-intervention / causal-abstraction tests to state what a causal claim covers. Because explanations are non-identifiable and metrics are fragile, fix the hypotheses, metric, corruption and success thresholds before running the analysis, and report every variant tried.

### Cited Findings
- IOI introduced three criteria for circuit explanations: faithfulness (the circuit alone reproduces the behaviour), completeness (no missing components, tested by knocking out subsets) and minimality (no unnecessary components) — [Wang et al. 2023, ICLR, arXiv 2211.00593](https://arxiv.org/abs/2211.00593) [not re-verified]
- Causal scrubbing tests a hypothesis by resample-ablating everything the hypothesis says does not matter and measuring how much of the behaviour survives. This is a falsification test for informal explanations — [Chan et al. 2022, Alignment Forum](https://www.alignmentforum.org/posts/JvZhhzycHu2Yd57RN/causal-scrubbing-a-method-for-rigorously-testing) [not re-verified]
- Causal abstraction gives a formal basis for interchange interventions. A high-level causal model is a faithful abstraction if swapping a variable's value between inputs in the network has the same effect as in the high-level model — [Geiger et al. 2023, "Causal Abstraction: A Theoretical Foundation for Mechanistic Interpretability", arXiv 2301.04709](https://arxiv.org/abs/2301.04709) [not re-verified]
- Faithfulness scores depend on ablation choices, so the claim must specify the ablation — [Miller et al. 2024](https://arxiv.org/abs/2407.08734) [verified]
- Multiple explanations can fit equally well (non-identifiability) — [Méloux et al. 2025](https://arxiv.org/abs/2502.20914) [verified]

### Inferences
Actionable rules for this project (synthesis, not from a single source):
1. State each cause as an interchange claim, e.g. "replacing paragraph P with P' (same length, corrected gender) flips the margin sign in k/N samples on model M". Do not use "P causes the error".
2. Pre-register per error: hypothesis set {context, prior, tokenization, other}, the primary metric (logit difference on the first differing token), the corruption (STR counterfactual), the success threshold (e.g. a sign flip plus a ≥X nats change), and the models. Commit the plan to git before running. The repo already uses git, so a timestamped commit works as pre-registration.
3. Report every variant tried: all layers, all repair settings, including the DoLa case that got worse. Use a fixed held-out item set for repairs, not the items used to choose hyperparameters.
4. Controls: a random-direction baseline for steering (already done, and it was decisive); a zero-context prior; a shuffled or irrelevant context of the same length; and a correct-item control where the model got it right, to check that a repair does not break it.
5. Multiple causes can co-occur. Report effect sizes per factor (e.g. the margin change from context ablation vs the margin under zero context) instead of a single label.
6. With 11 errors, frame results as case studies with explicit N, not population claims.

### Gaps
- I found no interpretability-specific pre-registration template paper to cite. The recommendation draws on general open-science practice plus the robustness findings above.

## B1. Cause -> repair mapping (inference-time)

### Takeaway
Match the repair to the diagnosed cause:
- **Prior overrides context:** use context-contrastive decoding (CAD, or adaptive AdaCAD) or head-level knowledge-conflict interventions (JuICE).
- **Context is attended but misused:** use attention steering on the relevant span (PASTA/AutoPASTA) or attention-ratio-guided decoding (Lookback Lens).
- **Parametric factual hallucination:** DoLa-type layer-contrast decoding. It is not designed for context faithfulness.
- **Misleading source context:** no decoding method fixes a source that itself licenses the wrong reading. Use input-side fixes or post-hoc verification.
- **Tokenization cost:** constrained or lookahead decoding, or reranking.

### Cited Findings
- CAD contrasts output distributions with and without the context, amplifying the context's contribution, with no training. It improved summarization faithfulness across OPT, GPT, LLaMA and FLAN-T5, with "14.3% gain in factuality metrics for LLaMA", and is "especially effective" when prior knowledge contradicts the context — [Shi et al. 2024, NAACL, arXiv 2305.14739](https://arxiv.org/abs/2305.14739) [verified]
- Fixed-strength contrastive decoding "over-adjusts" when no conflict is present. AdaCAD sets the strength per instance by the Jensen-Shannon divergence between the contextual and parametric distributions: +14.21 points average QA accuracy over static CAD and +6.19 AlignScore summary factuality, over 4 LLMs, 6 QA datasets and 3 summarization datasets — [Wang et al. 2024, arXiv 2409.07394](https://arxiv.org/abs/2409.07394) [verified]
- DoLa contrasts late-layer and early-layer logits projected to the vocabulary, targeting hallucinations that depart from pretraining knowledge. It gave +12-17 absolute points on TruthfulQA for LLaMA models — [Chuang et al. 2024, ICLR, arXiv 2309.03883](https://arxiv.org/abs/2309.03883) [verified]
- PASTA reweights attention on a small, profiled subset of heads toward user-marked text, at inference time. Average accuracy improvement of 22% for LLaMA-7B across tasks — [Zhang et al. 2024, ICLR, arXiv 2311.02262](https://arxiv.org/abs/2311.02262) [verified]. AutoPASTA automatically identifies the key context to emphasize — [arXiv 2409.10790](https://arxiv.org/abs/2409.10790) [not re-verified]
- Lookback Lens is a linear classifier on per-head ratios of attention to the context versus to the model's own generated tokens. It matches hidden-state and NLI detectors, transfers 7B->13B without retraining, and as guided decoding it reduced hallucinations on XSum by 9.6% — [Chuang et al. 2024, EMNLP, arXiv 2407.07071](https://arxiv.org/abs/2407.07071) [verified]
- JuICE (Just Run Twice) is a test-time attention-head intervention for knowledge conflicts. It finds that influential heads carry a superposition of contextual and parametric signal, contradicting the clean "memory head vs context head" split, and uses a dual run to steer toward context or memory without fine-tuning. Reported SOTA on 11 datasets and 6 architectures — [Li et al. 2025, ICML, arXiv 2503.10996](https://arxiv.org/abs/2503.10996) [verified]
- Retrieval heads (a sparse set of heads that copy from context) are causally implicated: masking them causes models to hallucinate instead of retrieving — [Wu et al. 2024, arXiv 2404.15574](https://arxiv.org/abs/2404.15574) [not re-verified]
- Other contrastive variants: Induce-then-Contrast Decoding (ICD) contrasts against a deliberately hallucination-induced model — [Zhang et al. 2023, arXiv 2312.15710](https://arxiv.org/abs/2312.15710) [not re-verified]; activation decoding uses in-context "sharpness"/entropy of hidden states as a factuality signal — [Chen et al. 2024, arXiv 2403.01548](https://arxiv.org/abs/2403.01548) [not re-verified]
- Faithfulness-aware beam reranking and lookahead (scoring a candidate's future summary with faithfulness metrics) improved faithfulness on two datasets with four metrics and human evaluation — [Wan et al. 2023, arXiv 2303.03278](https://arxiv.org/abs/2303.03278) [verified]

### Inferences
| Diagnosed cause (project) | Best-fit repair(s) | Why | Mac feasibility (1.7B-8B) |
|---|---|---|---|
| Prior favours the wrong form; context barely overrides (small positive or negative margin with context, strongly negative at zero context) | AdaCAD (or CAD with α tuned on held-out items); JuICE | Directly amplifies the context-minus-prior difference. Adaptive strength avoids damaging the no-conflict tokens, which is a likely explanation for the DoLa-style "made one worse" | Yes: 2 forward passes per token, simple logits arithmetic in HF transformers on MPS |
| Context present but the relevant span (subject NP, antecedent) is under-attended | PASTA on the subject span; Lookback-Lens-guided decoding | Targets attention to a known span. This matches the observation that a prompt naming the subject and the correct form worked while a generic one did not | PASTA: needs attention-weight hooks (eager attention, not SDPA), so it is slower but feasible. Lookback Lens: needs per-head attention ratios plus a small labelled set |
| Misleading source context (the source itself supports the wrong reading) | None of the decoding repairs. Use post-hoc verification (NLI or QA-based check of the specific entity/gender claim), constrained regeneration, or flagging | Amplifying context amplifies the misleading cue. CAD may make it worse | Yes, if the verifier is an LLM-as-judge or a small Hebrew NLI model |
| Tokenization cost (the correct form needs more or rarer tokens) | Reranking or lookahead over complete words (score whole-word log-prob, length-normalized), beam search, morphology-constrained decoding (restrict the next word to inflections of the lemma that agree with the subject) | The per-token greedy choice penalizes the multi-token correct form. Word-level scoring removes this | Yes. Constrained decoding needs a Hebrew morphological analyzer (e.g. a DictaBERT-based analyzer or YAP) to enumerate inflections [not verified for tooling] |
| Parametric hallucination unrelated to context | DoLa | Designed for pretraining-knowledge factuality, not context conflicts. This fits the mixed DoLa results | Yes, via HF `generate(dola_layers=...)` [HF support not re-verified] |

- The project's prompt result (specific instruction worked, generic "pay attention to gender" did nothing) is consistent with PASTA's premise: steering attention to a specific span helps; diffuse instructions do not. A cheap analogue is to auto-extract the subject NP and inject it, or apply PASTA to it.

### Gaps
- I found no reported results of CAD, AdaCAD, PASTA, Lookback Lens or JuICE on Hebrew, or on morphological-agreement errors specifically. No multilingual summarization faithfulness benchmark results for these methods were found in this session.
- I found no dedicated "morphology-constrained decoding for faithfulness" paper. This is a proposal, not an established method.
- FRANK and AggreFact numbers for these repairs were not found. The verified effect sizes use FactKB/AlignScore (CAD, AdaCAD) and XSum hallucination rate (Lookback Lens).

## B2. Activation steering best practice and why single-example vectors fail

### Takeaway
Reliable steering vectors come from mean differences over many (≈50-1000) diverse contrast pairs, a layer sweep, and a check of side effects. They work only when the target behaviour is a coherent direction. A single-example vector is mostly noise and example-specific content, so being indistinguishable from a random vector is the expected outcome.

### Cited Findings
- CAA computes the mean difference of residual activations at the answer-letter token between positive and negative completions, over hundreds of pairs: 290-1000 per behaviour (e.g. Hallucination 1000, Sycophancy 1000, Corrigibility 290). "Using hundreds of diverse contrast pairs reduces noise in the steering vector." Layers were chosen by sweeping all layers with multipliers ±1, with optimum around layer 13 of 32 in Llama-2-7B-Chat and 14-15 in 13B. MMLU was largely unaffected (13B layer 14: baseline 0.63, steered 0.57-0.65). The paper has no ablation on the number of pairs — [Rimsky/Panickssery et al. 2024, ACL, arXiv 2312.06681](https://arxiv.org/html/2312.06681) [verified]
- Steering effectiveness varies widely across inputs even in-distribution. For some concepts, much of the effect is driven by spurious biases, and steering can fail under reasonable prompt changes — [Tan et al. 2024, NeurIPS, arXiv 2407.12404](https://arxiv.org/abs/2407.12404) [verified]
- Steering is unreliable "when the target behavior is not represented by a coherent direction". Higher cosine similarity among training activation differences, and better separability of positive and negative activations, predict steerability. Results sometimes push in the opposite direction — [Braun et al. 2025, arXiv 2505.22637](https://arxiv.org/abs/2505.22637) [verified]
- Sample-size ablations in later papers report saturation at roughly 50-200 pairs: about 100-200 samples sufficed in TARDIS ([arXiv 2503.18693](https://arxiv.org/pdf/2503.18693)); returns diminish at about 80-100 samples ([arXiv 2505.03189](https://arxiv.org/html/2505.03189v1)); "prioritize collecting more contrastive examples rather than seeking maximally distinct pairs" ([arXiv 2511.18284](https://arxiv.org/pdf/2511.18284)) — [from search snippets, not individually fetched; setups not comparable]

### Inferences
- Why the single-example vector failed: with one pair, the difference vector contains the specific lexical/positional content of that example plus noise. The behaviour-relevant component (e.g. "agree with the subject's gender") is a small fraction of it, so its projection is comparable to a random vector of equal norm. Braun et al.'s coherence criterion can be checked directly: build a vector from ≥50-100 Hebrew minimal pairs (masc/fem or sg/pl agreement, varied subjects and contexts), measure the pairwise cosine of per-pair differences, and steer only if they are coherent.
- Protocol: hold out pairs; sweep layers (expect mid layers); sweep the multiplier; compare against a norm-matched random vector and a shuffled-label vector; measure side effects on fluency, perplexity on correct Hebrew text, and other agreement features (the repo already has a discourse side-effect audit with Fisher tests, which fits this). Evaluate in sampled generation, not only forced margins.
- Hase et al. imply that the best steering layer need not be the layer where tracing localized the error.
- Mac feasibility: extracting the vector is one forward pass per pair. 100-500 pairs on DictaLM-1.7B take minutes on MPS. Steering at generation is a single hook.

### Gaps
- I found no steering study on grammatical-agreement directions in Hebrew or other morphologically rich languages.
- The "number of pairs" ablations came from search snippets of 2025-2026 preprints and were not individually verified.

## B3. Reported effect sizes on summarization faithfulness benchmarks

### Takeaway
Verified summarization numbers are sparse and use heterogeneous metrics: CAD +14.3% factuality (LLaMA), AdaCAD +6.19 AlignScore over static CAD, Lookback Lens -9.6% hallucination on XSum. DoLa's headline numbers are on TruthfulQA (parametric), not summarization. PASTA's +22% is on general tasks.

### Cited Findings
- CAD: +14.3% in factuality metrics for LLaMA on summarization; the abstract does not specify the metric (the paper uses CNN-DM/XSum with FactKB/AlignScore-type metrics) — [arXiv 2305.14739](https://arxiv.org/abs/2305.14739) [verified number; metric/dataset detail not re-verified]
- AdaCAD: +6.19 AlignScore on summary factuality across 3 summarization datasets — [arXiv 2409.07394](https://arxiv.org/abs/2409.07394) [verified]
- Lookback Lens guided decoding: 9.6% fewer hallucinations on XSum — [arXiv 2407.07071](https://arxiv.org/abs/2407.07071) [verified]
- DoLa: +12-17 absolute points on TruthfulQA — [arXiv 2309.03883](https://arxiv.org/abs/2309.03883) [verified]
- PASTA: +22% average accuracy on LLaMA-7B, not summarization-specific — [arXiv 2311.02262](https://arxiv.org/abs/2311.02262) [verified]
- Faithfulness-aware beam reranking and lookahead: improvements on two datasets, but no numeric effect sizes in the abstract — [arXiv 2303.03278](https://arxiv.org/abs/2303.03278) [verified]

### Inferences
- These gains come from English benchmarks with automatic NLI/QA-based metrics, which are weak at morphological agreement errors. For this paper, the honest comparison is per-error sampled error rate before vs after the repair, on the project's own Hebrew items plus correct-item controls.

### Gaps
- No FRANK or AggreFact-scored repair results were found. No Hebrew or multilingual summarization faithfulness results for any of these decoding methods were found.
