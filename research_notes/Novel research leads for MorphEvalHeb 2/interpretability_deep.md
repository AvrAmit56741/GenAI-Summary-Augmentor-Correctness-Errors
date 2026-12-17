# Interpretability and activation engineering, round 2: tooling feasibility and new leads (NeoDictaBERT verifier, DictaLM-3.0-1.7B generator)

Scope note. Round 1 (`research_notes/Novel research leads for MorphEvalHeb/explainability.md`, `activation_engineering.md`) covered: AttnLRP/RMSNorm degeneracy (LEAD-1), EAP-IG circuits per family (LEAD-2), SAEs/crosscoders (LEAD-3), "encoded but unused" (LEAD-4), negation heads (LEAD-5), morpheme-level attribution (LEAD-6), truth-direction decomposition (LEAD-7), mechanism-guided fine-tuning (LEAD-8), judge self-explanations (LEAD-9), and on the generator side D1-D3, S1-S5, E1-E3, C1-C3, V1-V2, X1-X2. Each lead below is marked **[NEW]**, **[EXTENDS round-1 X]** or **[OVERLAPS round-1 X]**.

Method note. The tooling section mixes web sources with a **local smoke test I ran on 2026-12-08** on this machine (Apple silicon, MPS backend, torch 2.15.0, transformers 4.53.3, the project env `~/.cache/morphevalheb_env`). The libraries went into a scratch directory, not the project env: nnsight 0.8.4, captum 0.9.0, lxt 2.1, pyvene 0.1.8, inseq 0.7.1. Models: the cached `dicta-il/neodictabert` (with a randomly initialized 2-label head, so only mechanics were tested, not the fine-tuned verifier) and `dicta-il/DictaLM-3.0-1.7B-Instruct`. The scripts are in `/private/tmp/claude-502/s/963377836516/scratchpad/scripts/` (t2.py, t3.py, t4.py). These are first-hand observations, labelled "[local test]", and have no URL.

## Tooling: what actually works for NeoBERT-style encoders and Qwen3 (incl. Apple silicon / MPS)

### Takeaway
For the NeoDictaBERT verifier, the working path is **nnsight's generic `NNsight(model)` wrapper, or plain PyTorch hooks, plus Captum**. Both ran on MPS in my test, with reads, activation patching and gradients all working. pyvene also works once the custom class is registered by hand. TransformerLens, EAP-IG (built on TransformerLens) and LXT have **no NeoBERT/ModernBERT-encoder support**, so they need ports. For DictaLM (Qwen3) almost every tool has a path: TransformerLens has a Qwen3 adapter, LXT lists Qwen3 as "experimental", and nnsight's generic wrapper worked on MPS. One important pitfall surfaced: NeoDictaBERT's remote-code **eager attention path (used whenever `output_attentions=True`) masks padding incorrectly**. Any attention-weight-based explanation must therefore run unpadded (batch of 1) or patch that line.

### Cited Findings
**Per-tool support matrix**

| Tool | NeoBERT / NeoDictaBERT (remote code, encoder classifier) | ModernBERT-style encoders generally | Qwen3 / DictaLM-3.0-1.7B | MPS |
|---|---|---|---|---|
| nnsight (0.8.4) | **Yes**, generic `NNsight(m)` wrapper [local test] | Yes (any torch module) | **Yes** via `NNsight(m)` [local test]; `LanguageModel(m_obj, tokenizer=tok)` failed in my env (see below) | **Yes** [local test] |
| Captum (0.9.0) | **Yes**: `LayerIntegratedGradients` on `m.model.encoder` (embedding) [local test] | Yes (model-agnostic) | Yes (model-agnostic; not run) | **Yes** [local test] |
| pyvene (0.1.8) | **Yes, after manual registration** of `type_to_module_mapping` / `type_to_dimension_mapping` [local test]; out of the box it raises `KeyError` on the class | Needs the same registration | Unknown (not tested) | **Yes** [local test] |
| pyreft | Unknown: it builds on pyvene, so the same registration should apply (inference, not tested) | Unknown | Unknown | Unknown |
| TransformerLens (3.x/4.x TransformerBridge) | **No** NeoBERT adapter; there is a `bert` adapter and a `roberta` adapter, and only a `modernbert_decoder` adapter — [TL supported_architectures](https://transformerlensorg.github.io/TransformerLens/generated/code/transformer_lens.model_bridge.supported_architectures.html) | No ModernBERT encoder adapter (same source) | **Yes**: `qwen3` adapter — [TL qwen3 adapter](https://transformerlensorg.github.io/TransformerLens/generated/code/transformer_lens.model_bridge.supported_architectures.qwen3.html) | Not verified |
| EAP-IG (hannamw/EAP-IG) | **No**: built on TransformerLens for "autoregressive transformer LMs"; requires pre-LN; GQA needs `ungroup_grouped_query_attention=True` — [EAP-IG repo](https://github.com/hannamw/EAP-IG) | No | Partial: "Qwen" listed in the FAQ; Qwen3 specifically unverified — [EAP-IG repo](https://github.com/hannamw/EAP-IG) | Not stated |
| LXT / AttnLRP (2.1, Jul 2025) | **No**: only BERT, LLaMA 2/3, Gemma 3, Qwen 2, Qwen 3, GPT-2 and ViT are listed; new models need a patch map — [PyPI lxt](https://pypi.org/project/lxt/) | No ModernBERT entry | **Experimental**: "Attribution skewed toward first token" — [PyPI lxt](https://pypi.org/project/lxt/) | Not mentioned on PyPI; **runs on MPS** [local test] |
| SAELens (v6) | Inference "works with any PyTorch-based model" through hooks plus `sae.encode()`; training uses TransformerLens-style hook names — [PyPI sae-lens](https://pypi.org/project/sae-lens/6.46.1/) | Same | Same | Not verified |
| inseq (0.7.1) | No sequence-classification encoder support known; it needs extra deps (`treescope`, `jaxtyping`) and was not run | — | Decoder-only HF models (not run here) | Not verified |

**Local test details [local test]**
- nnsight on NeoDictaBERT, MPS: read the layer-14 block output `[1,6,768]` and the per-head concatenated input to `wo` (`transformer_encoder[14].wo.input`, `[1,6,768]`, reshapable to 12 heads × 64). Patching the full layer-14 output from clean into corrupt reproduced the clean logits exactly. A `.grad` read inside `with logit.backward():` worked.
- nnsight 0.8.x ordering rule: inside one trace, modules must be accessed in forward-execution order. Asking for `wo.input` after `block.output` raised `OutOfOrderError ... the model already ran past it`. Python lists created inside the `with` block are not visible after it, so create them before the trace. The trace must run from a real `.py` file; `exec()`-ed code raises `WithBlockNotFoundError`.
- nnsight `LanguageModel(model_obj, tokenizer=tok)` with nnsight 0.8.4 / transformers 4.53.3 tried to load `AutoFeatureExtractor` for DictaLM and crashed (no `preprocessor_config.json`). The generic `NNsight(m)` with explicit `input_ids` worked, and a full 28-layer logit lens took about 3.2 s on MPS.
- Captum `LayerIntegratedGradients` (32 steps, PAD baseline) on NeoDictaBERT ran in about 0.7 s on MPS. The convergence delta was large (|δ|≈1.7–1.8 on a 2-logit random head), so use 100+ steps and report δ.
- The RMSNorm scale-invariance zero reproduces exactly. Σ(x·∂logit/∂x) at the input of the **final** `model.layer_norm` was exactly 0.0 for every token. At an intermediate block output (layer 14) it was nonzero (−0.14), because later residual additions break exact invariance. This sharpens round-1 LEAD-1: degeneracy is exact only at the last pre-norm residual, which is where AttCAT-style scores are usually taken.
- **NeoDictaBERT eager-attention mask bug.** In `modeling_neobert.py`, the eager branch, taken when `output_attentions=True`, computes `attn_weights = attn_weights * attention_mask` *before* softmax. Padded keys therefore get logit 0 rather than −∞ and still receive attention. The default SDPA branch uses a correct boolean mask. On a padded 2-item batch, logits for the shorter item differed by **0.76** between the two paths. Also note that `output_hidden_states` returns the 28 block outputs without the embedding layer, and all of them are before the final RMSNorm.
- LXT on DictaLM (Qwen3), MPS, eager attention: it ran after stubbing a hard `torchvision` import that lxt 2.1 needs at import time. Input relevance summed to 2.53 against a target logit of 28.56, so relevance was **not conserved**. That fits the "experimental" label, but the cause was not diagnosed.
- Logit lens via nnsight on DictaLM, prompt "המנהלת אמרה שהיא" ("the (female) manager said that she"): layer 20 decoded the English token " will", and the final layer decoded " לא". This is a single anecdote of an English intermediate (see the generator section).

### Inferences
- **Minimal code path for the verifier.** Load with `trust_remote_code=True` in float32 on MPS. Wrap with `nnsight.NNsight(model)` and address `model.model.transformer_encoder[i].output[0]` (residual), `.wo.input` (per-head outputs before the output projection, which are the natural head-level patch site because `qkv` is one fused linear), and `.ffn.input/.output`. Patch and read in execution order. Use Captum LIG on `model.model.encoder` for IG. Never use `output_attentions=True` with padding.
- **EAP-IG for the encoder (round-1 LEAD-2)** is not available off the shelf. The cheapest route is to reimplement edge or node attribution patching in nnsight: node-level attribution patching (a gradient × (clean − corrupt) activation difference at the head and MLP outputs) is about 30 lines, and an IG version loops over α. A TransformerLens port of NeoBERT is more work, because of the fused qkv, rotary embeddings and the custom SwiGLU.
- **AttnLRP for NeoBERT** needs a custom LXT patch map: RMSNorm → identity rule (the docs example maps RMSNorm to `IdentityRule`), SwiGLU → the gated-MLP rule used for Qwen3/LLaMA, and attention through the eager branch, which needs the mask fixed. Check conservation (Σ relevance ≈ logit) per example before trusting it, since the Qwen3 test shows conservation can fail silently.
- MPS was not a blocker for any of the tools that ran. Use float32, because bf16 gradients on MPS were not tested.

### Gaps
- pyreft, inseq and SAELens training were not run; their status for NeoBERT and Qwen3 is inferred, not verified.
- The LXT non-conservation on Qwen3 was not diagnosed. My untested hypothesis is that the per-head `q_norm`/`k_norm` RMSNorms are rule-mapped like ordinary RMSNorms.
- TransformerLens on MPS was not checked.
- No public NDIF (remote nnsight) model list including Qwen3 was found — [nnsight about](https://nnsight.net/about/).

## Concept-based explanations: TCAV / CAVs for Hebrew morphological concepts, concept-bottleneck verifiers, "explanations as error families"

### Takeaway
No TCAV-style study of *morphological* concepts (gender, binyan, construct state) inside a *verifier* was found. The closest work shows LLMs share grammatical-concept features (number, gender, tense) across languages via SAEs, and uses CAVs for grammatical categories in decoders. NLP concept-bottleneck models exist (CB-LLM, TBM, CT-CBM), but none use linguistic error types as the bottleneck. The project's 20 error families plus multi-label head make "error family as concept bottleneck" almost free to build. **[NEW; partly EXTENDS round-1 LEAD-7]**

### Cited Findings
- Brinkmann et al. (NAACL 2025) find SAE features for grammatical number, gender and tense that overlap up to about 50% across typologically diverse languages. One feature is among the most influential for gender in all 15 gender-inflecting languages studied — [arXiv 2501.06346](https://arxiv.org/html/2501.06346v1); [ACL Anthology 2025.naacl-long.312](https://aclanthology.org/2025.naacl-long.312.pdf).
- A 2025 study uses CAVs and Concept Activation Regions (linear SVM) to test whether grammatical categories are linearly represented in key neurons of LLMs (next-word category prediction, not gender-specific) — [arXiv 2511.06519](https://arxiv.org/pdf/2511.06519).
- CB-LLM turns a pretrained LM into a concept-bottleneck model, with concept scores from sentence-embedding similarity. It is competitive with black-box classifiers on text classification — [arXiv 2412.07992](https://arxiv.org/html/2412.07992v3).
- Text Bottleneck Models use GPT-4 to propose and score concepts, which needs multiple GPT-4 calls per sample — [arXiv 2310.19660](https://arxiv.org/html/2310.19660v2).
- CT-CBM (2025) targets incomplete concept sets and leakage. It notes that adding a residual non-interpretable path, the common fix, reduces interpretability — [arXiv 2502.11100](https://arxiv.org/html/2502.11100v3).
- Background: DictaBERT-morph predicts POS, gender, number, person and tense, so it can label concept sets automatically — [arXiv 2308.16687](https://arxiv.org/abs/2308.16687v2).

### Inferences
**Lead C-1 [NEW]: Morphological TCAV for the verifier ("does the unfaithful logit move along the gender direction?").**
- Core idea: learn CAVs in NeoDictaBERT for morphological concepts at the edited token: feminine vs masculine, singular vs plural, each binyan vs the others, construct vs absolute state, definite vs indefinite. Labels come from DictaBERT-morph/joint on faithful summaries, plus random-concept controls. TCAV score = fraction of examples where ∂logit_unfaithful/∂h · v_concept > 0. Compute it per error family and for missed vs caught examples.
- Prior work: TCAV (Kim et al. 2018, background); grammatical SAE features [2501.06346](https://arxiv.org/html/2501.06346v1); CAVs for grammar [2511.06519](https://arxiv.org/pdf/2511.06519).
- Novelty: **open**. No TCAV for morphology in a verifier or classifier was found, and none for Hebrew. The useful question is whether the verifier is sensitive to the concept the family edits. Example: is the gender-swap family's unfaithful logit sensitive to the gender CAV? Low TCAV on gender plus high probe accuracy is a concept-level version of "encoded but unused".
- RMSNorm caveat: TCAV is a directional derivative along a fixed v, not along h, so it does **not** suffer the activation×gradient zero, except for v ≈ h/‖h‖ at the final norm input. State this explicitly. It also explains why TCAV works where AttCAT did not.
- Experiment: about 2k faithful summaries tagged by DictaBERT-joint, giving token-level concept sets. Use layers 8/14/20/26, 50 random-concept CAVs for significance, and nnsight gradients (verified above).
- Compute: minutes on MPS.
- Risks: CAVs are confounded by lexical identity, so control with matched-lemma pairs. Concept labels from a tagger on generated text are noisy.
- Overlap: round-1 LEAD-7 (truth-direction decomposition) and V1/X1 use directions. TCAV adds the concept-to-decision sensitivity test.

**Lead C-2 [NEW]: Error-family concept-bottleneck verifier ("explanations as error families").**
- Core idea: force the binary verdict to be a monotone function (for example noisy-OR or max) of the 20 family logits and the span. Each "unfaithful" verdict is then explained by construction: "unfaithful because the gender-agreement family fired on span X". Compare with the current free binary head on accuracy, on single-error recall, and on how often the explanation names the correct family (gold is free).
- Prior work: CB-LLM [2412.07992](https://arxiv.org/html/2412.07992v3), TBM [2310.19660](https://arxiv.org/html/2310.19660v2), CT-CBM [2502.11100](https://arxiv.org/html/2502.11100v3). None use a linguistic error taxonomy as concepts, and none target factual consistency.
- Novelty: **semi-open**. CBMs are known, but a taxonomy-grounded bottleneck for factuality with exact concept gold is new. It also tests whether the max-aggregation bottleneck fixes single-error recall, since one strong family signal is enough.
- Experiment: reuse the multi-label head and train variants (a) a hard bottleneck, (b) a bottleneck plus a residual, (c) the current model. Report concept leakage with the CT-CBM test.
- Compute: 3 fine-tunes of 363M params (hours each, GPU).
- Risks: real errors outside the 20 families hurt completeness. An "other" concept is needed, which reintroduces opacity. Error families must not be turned into severity (per project rule: all errors equal severity).
- Overlap: close to round-1's "evidence-grounded verdict (span + family + source sentence)" in the main report. The difference is that C-2 makes the family the *causal* path to the verdict, not just a side output.

### Gaps
- No TCAV study of morphological concepts in any encoder classifier was found. I cannot rule out BlackboxNLP workshop papers that the search missed.

## Counterfactual explanations: automatically finding the minimal edit that flips the verifier (MiCE / Polyjuice style), as explanations and as test sets

### Takeaway
General text-counterfactual generators exist: MiCE, Polyjuice, LLM-guided FIZLE and 2025 classifier-guided LLM editors. Comparisons show Polyjuice drifts and MiCE is minimal but costly. No work applies *morphology-constrained* minimal counterfactuals to a factual-consistency verifier. SummExecEdit shows minimal edits are much harder for detectors and that explanations often point to the wrong place. The injection pipeline already is a constrained edit generator, so verifier-guided search is a small step. **[NEW]**

### Cited Findings
- MiCE produces minimal contrastive edits that flip a classifier and frames them as contrastive explanations — [arXiv 2012.13985](https://arxiv.org/pdf/2012.13985).
- FIZLE (zero-shot LLM-guided counterfactuals, 2024) finds Polyjuice often flips labels but with poor textual similarity — [arXiv 2405.04793](https://arxiv.org/html/2405.04793v1).
- A 2024 comparison on SST-2/QNLI reports Polyjuice falls short on both label flipping and similarity — [arXiv 2411.02643](https://arxiv.org/pdf/2411.02643).
- A GNN-based editor beats MiCE and Polyjuice on minimality, fluency and closeness — [arXiv 2408.01969](https://arxiv.org/pdf/2408.01969).
- LLM counterfactual generation guided by classifier information (2025) is reported to beat prior counterfactual generators — [arXiv 2503.04463](https://arxiv.org/html/2503.04463v1).
- SummExecEdit (Dec 2024) builds factual-consistency tests from executable minimal edits. The best model (Claude 3 Opus) scored only 0.49 on joint detection plus explanation, and 45.4% of explanation errors pointed at unrelated parts of the summary — [arXiv 2412.13378](https://arxiv.org/html/2412.13378v1).
- An NLI spurious-correlation paper (Dec 2025) uses LLM-generated counterfactuals plus balanced sampling and reports a challenge set rising from 63.5% to 81.0% with 88.4% in-domain — [arXiv 2512.18462](https://arxiv.org/pdf/2512.18462).

### Inferences
**Lead CF-1 [NEW]: Verifier-guided morphological counterfactual search ("MorphMiCE").**
- Core idea: two directions. (a) Discovery: from a faithful summary, search over the pipeline's typed morphological edit operators (gender, number, binyan, clitic, construct, negation, ...), guided by gradient×input, which already has 73% top-1 localization. The search looks for the minimal edit set the verifier does *not* flag. That yields a per-family "blind-spot" map and an adversarial test set. (b) Explanation: for a flagged unfaithful summary, find the minimal *repair* that flips it back to faithful. If the repair equals the gold edit, the explanation is right. If not, the verifier relied on something else, such as negation (round-1 shortcut).
- Prior work: MiCE [2012.13985](https://arxiv.org/pdf/2012.13985), FIZLE [2405.04793](https://arxiv.org/html/2405.04793v1), [2503.04463](https://arxiv.org/html/2503.04463v1), SummExecEdit [2412.13378](https://arxiv.org/html/2412.13378v1).
- Novelty: **open**. Edits are restricted to grammatical Hebrew morphological operators, so they stay fluent by construction, unlike the drift seen with Polyjuice. Repair-equals-gold is a free, exact metric for explanation correctness. The search gives a quantitative "minimal flip distance" per family.
- Experiment: 500 faithful and 500 single-error summaries; beam search (width 5, depth ≤3) over operators at the top-k attributed tokens. Metrics: flip rate, edit count, family histogram of misses, and repair == gold rate.
- Compute: each candidate costs one forward pass (about 10 ms on MPS for a short pair), so roughly 50k forwards, under 1 hour.
- Risks: overlaps with the existing augmentation work, so frame it as verifier-*adaptive* rather than random injection. Some operators can produce ungrammatical forms; filter with DictaBERT-joint.
- Overlap: complements round-1 LEAD-9 (span correctness for judges) and the metric-formulation "morphological counterfactual metric" in the main report. CF-1 is the *adaptive, adversarial* version.

### Gaps
- No paper was found that applies counterfactual search to a summarization factual-consistency classifier specifically. This is probably open, but BlackboxNLP 2025-2026 was not searched exhaustively.

## Natural-language explanations from a small encoder and evaluating usefulness with humans (simulatability, 2024-2026)

### Takeaway
Counterfactual simulatability (Chen et al.) is the main 2024-2026 framework for judging explanation usefulness, and it has been extended to generation tasks including summarization (INLG 2025). A 2026 paper warns that LLM simulators can bypass explanations, so human simulators remain the reference. A template explanation (span + family + source evidence) from a small encoder has not been evaluated this way, especially in Hebrew. **[NEW]**

### Cited Findings
- Chen et al. ("Do Models Explain Themselves?", ICML 2024) define counterfactual simulatability, with precision and generality. Human-written explanations reach about 91.5% simulation precision versus about 82.8% for GPT-4's best — [arXiv 2307.08678](https://ar5iv.labs.arxiv.org/html/2307.08678); [ACM DL](https://dl.acm.org/doi/10.5555/3692070.3692380).
- Limpijankit et al. (INLG 2025) apply counterfactual simulatability to generation tasks, including summarization, and check GPT-4-Turbo annotators against humans — [ACL Anthology 2025.inlg-main.38](https://aclanthology.org/2025.inlg-main.38.pdf); [arXiv 2505.21740](https://arxiv.org/html/2505.21740v3).
- A 2026 human study finds that self-explanations help users predict model behavior, with effects that depend on how counterfactuals are built and on the evaluator. The sample is small — [arXiv 2601.03775](https://arxiv.org/html/2601.03775).
- "LLM simulators can bypass explanations": automated simulatability with LLM explainees can be invalid — [arXiv 2609.08585](https://arxiv.org/pdf/2609.08585).
- SummaCoz (Findings EMNLP 2024) adds NL explanations to factual-consistency labels and reports that training with explanations improves accuracy — [ACL Anthology 2024.findings-emnlp.210](https://aclanthology.org/2024.findings-emnlp.210.pdf).

### Inferences
**Lead NL-1 [NEW]: Template explanations from the encoder, and a Hebrew simulatability study.**
- Core idea: generate deterministic Hebrew explanations from the verifier's outputs, of the form "In the summary, «span» (family: gender agreement) contradicts the source sentence «s» (where the form is feminine)". The span comes from gradient×input or the V2 projection, the family from the multi-label head, and the source sentence from evidence extraction. Compare four conditions on human forward and counterfactual simulatability: (i) label only, (ii) token heatmap, (iii) template NL, (iv) LLM-judge free-text explanation. Participants predict the verifier's verdict on counterfactual variants (CF-1 supplies these).
- Prior work: [2307.08678](https://ar5iv.labs.arxiv.org/html/2307.08678), [2505.21740](https://arxiv.org/html/2505.21740v3), [2601.03775](https://arxiv.org/html/2601.03775), [2609.08585](https://arxiv.org/pdf/2609.08585).
- Novelty: **open**. The study pits a small encoder's template explanation against an LLM's free text, in Hebrew, for morphological errors, with exact gold for explanation correctness. A side result is whether *wrong* explanations (wrong span) reduce simulatability more than no explanation.
- Experiment: 8-12 Hebrew-speaking annotators, 60 items × 4 conditions (Latin square), 3 counterfactuals per item. Run an LLM-simulator replica alongside to test the bypass claim.
- Compute: negligible. The cost is annotator time (about 2-3 h each).
- Risks: low power with few annotators; ethics/IRB may be needed. The study measures explanation usefulness, not verifier quality, so position it as an evaluation contribution.
- Overlap: round-1 LEAD-9 compares judge spans against gold automatically. NL-1 adds the *human-usefulness* axis.

### Gaps
- No 2024-2026 simulatability study for Hebrew, or for any morphologically rich language, was found.

## Training-data attribution (influence functions, TracIn, TRAK, datamodels): which training pairs cause single-error misses or the negation shortcut

### Takeaway
TDA tooling is now practical at BERT/QNLI scale (EK-FAC via `kronfluence`, TRAK, the `quanda` evaluation toolkit). But benchmarks show simple representation similarity often wins on class-level tasks, and 2025-2026 work stresses causal validation by retraining. No TDA study of a factual-consistency verifier, or of the negation shortcut, was found. With 363M params, retrain-based validation is feasible. **[NEW]**

### Cited Findings
- quanda (2024) is a toolkit for evaluating TDA methods. RepSim dominates on class detection and mixed-dataset tasks, while influence-function methods win on fact tracing — [arXiv 2410.07158](https://arxiv.org/html/2410.07158).
- A 2025-2026 causal-validation paper uses EK-FAC influence (via `kronfluence`) on QNLI and WikiText-2 and proposes efficient causal validation of TDA — [arXiv 2611.19451](https://arxiv.org/pdf/2611.19451).
- Source Approximate Unrolling (NeurIPS 2024) is a TDA method accounting for training dynamics — [NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/file/7af60ccb99c7a434a0d9d9c1fb00ca94-Paper-Conference.pdf).
- A 2026 paper compares representational vs functional alignment of TDA methods for LMs — [arXiv 2611.19286](https://arxiv.org/pdf/2611.19286). A second compares selection vs projection for gradient compression in LLM TDA — [arXiv 2601.16651](https://arxiv.org/pdf/2601.16651).
- Earlier work: instance attribution and "training-feature attribution" can surface dataset artifacts, for example a toxicity classifier relying on punctuation — [arXiv 2107.00323](https://arxiv.org/pdf/2107.00323v2.pdf). Grammar induction finds SNLI shortcuts — [EMNLP 2022](https://aclanthology.org/2022.emnlp-main.293.pdf).

### Inferences
**Lead TDA-1 [NEW]: Tracing the negation shortcut and the single-error blind spot to training pairs.**
- Core idea: queries are (a) missed single-error test items and (b) items where negation dominates attribution. Use TRAK or EK-FAC, with RepSim as a baseline per quanda, to rank training pairs. Then **validate causally**: retrain without the top-k (k = 1-5%) pairs versus random-k, and measure the change in single-error recall and negation attribution share. Expected story: the training pairs most responsible for misses are multi-error unfaithful examples whose label is carried by an easy cue (negation). The model then learns "unfaithful = salient cue", consistent with "edit encoded but unused".
- Prior work: [2410.07158](https://arxiv.org/html/2410.07158), [2611.19451](https://arxiv.org/pdf/2611.19451), [2107.00323](https://arxiv.org/pdf/2107.00323v2.pdf).
- Novelty: **open** for factuality verifiers. The data-side explanation complements the mechanism-side LEAD-4, and the augmentation pipeline makes counterfactual retraining sets easy, for example replacing removed pairs with single-error pairs of the same family.
- Experiment: TRAK with a last-layers or LoRA-gradient projection (d≈4k) over the training set. Run 3 seeds × {top-k removed, random-k removed} retrains.
- Compute: gradient featurization costs about one epoch, plus about 6 fine-tunes (GPU hours each). Apple silicon is feasible for featurization but slow for retraining.
- Risks: TDA on fine-tuned transformers is noisy, and RepSim may match it, which would itself be a finding. The confound is data-mixture effects, so match removal by label and family. Note that `kronfluence` targets nn.Linear/Conv2d modules and so should cover NeoBERT's fused-qkv Linear layers, but this was not verified.
- Overlap: round-1 LEAD-8 (mechanism-guided fine-tuning) needs a data-balance control. TDA-1 supplies the principled version of that control.

### Gaps
- No study was found that applies TDA to shortcut learning in NLI or factual-consistency classifiers in 2024-2026. That is the closest gap, so this is likely open.
- `kronfluence` and TRAK support for remote-code models on MPS was not tested.

## Cross-lingual activation patching and representation comparison (does the verifier reuse cross-lingual NLI directions? NeoDictaBERT vs multilingual encoders: CKA, model diffing)

### Takeaway
Evidence for shared cross-lingual grammatical and agreement mechanisms is strong in multilingual *decoders*: a Spanish/English agreement direction transfers, and agreement circuits are shared across 29 languages. Gender features overlap across languages. For encoders, CKA comparisons mostly predate 2023, and CKA is criticized for cross-lingual analysis. NeoDictaBERT is a Hebrew-focused model, so "reuse of cross-lingual NLI directions" is best tested by comparison with a multilingual verifier trained on the same data. Expected payoff is moderate. **[EXTENDS round-1 X1]**

### Cited Findings
- Ferrando & Costa-jussà (Findings EMNLP 2024): Gemma-2B subject-verb agreement circuits for English and Spanish are highly consistent. A head writes a language-independent subject-number direction that late MLP neurons read, and the English direction flips Spanish verb number — [ACL Anthology 2024.findings-emnlp.591](https://aclanthology.org/2024.findings-emnlp.591/); [arXiv 2410.06496](https://arxiv.org/abs/2410.06496v1).
- Gidi et al. (COLM 2026): activation patching across 29 languages and five model families. Languages with overt person/number inflection share more agreement circuitry, and English is a bridge case. The language list was not visible in the abstract, so Hebrew/Arabic inclusion is unverified — [arXiv 2608.18545](https://arxiv.org/pdf/2608.18545).
- Shared grammatical-concept SAE features, up to about 50% overlap — [arXiv 2501.06346](https://arxiv.org/html/2501.06346v1).
- CKA critique: CKA/CCA assumptions align poorly with explaining zero-shot cross-lingual transfer. The paper proposes average neuron-wise correlation — [arXiv 2212.01924](https://arxiv.org/pdf/2212.01924).
- Older encoder evidence: bilingual models show slightly higher CKA similarity than monolingual ones, and the gap shrinks for distant pairs — [arXiv 2207.05737](https://arxiv.org/pdf/2207.05737). Most languages in mBERT share a joint space while some do not — [arXiv 2310.15513](https://ar5iv.labs.arxiv.org/html/2310.15513).
- Crosscoder diffing pitfall: L1 crosscoders mislabel shared concepts as model-exclusive, and "Latent Scaling" fixes this (from round 1) — [arXiv 2504.02922](https://arxiv.org/abs/2504.02922v2).

### Inferences
**Lead XL-1 [EXTENDS round-1 X1]: Is the "unfaithful" direction language-general? A transfer test with translated minimal pairs.**
- Core idea: (1) Train the same verifier recipe on a multilingual encoder (mmBERT or XLM-R-class; availability to be checked) with the same Hebrew data. (2) Extract each model's "unfaithful" direction (diff-of-means). Test whether the multilingual model's direction, learned on Hebrew, detects errors in English pairs from an existing English factual-consistency set with minimal edits (zero-shot), and the reverse. (3) Compare NeoDictaBERT and the multilingual verifier layer by layer with CKA *and* neuron-wise correlation (per the critique), on identical Hebrew inputs.
- Novelty: **semi-open**. Cross-lingual NLI transfer is old, but direction-level transfer for *factual-consistency* detection with typed morphological errors is new. The interesting negative case: English has no grammatical gender on verbs, so a gender-family direction *should not* transfer, while negation should.
- Experiment: 1 extra fine-tune; about 1k Hebrew minimal pairs plus about 1k English minimal pairs (for example built in the SummExecEdit style); direction AUROC per family.
- Compute: 1 GPU fine-tune plus minutes of analysis.
- Risks: a weak multilingual verifier confounds the comparison, so match its in-domain accuracy first. CKA results are hard to interpret.

### Gaps
- No 2024-2026 CKA or representation comparison between a monolingual Hebrew encoder and multilingual encoders was found.
- I did not verify whether Hebrew is among the 29 languages in [2608.18545](https://arxiv.org/pdf/2608.18545).

## Generator side: interpreting morphology and agreement in Semitic-language LLMs; logit lens / tuned lens on Hebrew; head attribution for agreement errors

### Takeaway
No 2025-2026 mechanistic study of Hebrew morphology or agreement in an LLM was found. Arabic appears only in latent-language and logit-lens studies (English pivot; an EMNLP 2026 paper on MSA vs dialects warns that logit-lens English dominance may be misleading) and in a cross-layer-transcoder study. Tuned lenses are being re-fit for non-English languages because the standard lens is English-biased. My one-prompt local logit lens on DictaLM showed an English intermediate (" will") before the Hebrew output. That motivates a specific, open hypothesis: **Hebrew gender and agreement errors arise at the late "translation" stage out of an English-like latent, where gender is unmarked.** **[NEW; head attribution part OVERLAPS round-1 E1]**

### Cited Findings
- Wendler et al. (2024): Llama-2's logit lens decodes English versions of target tokens in middle layers before the target language — [arXiv 2402.10588](https://arxiv.org/pdf/2402.10588.pdf).
- The translation barrier hypothesis (2025): intermediate representations are partly multilingual and English-dominated, and poor multilingual generation is attributed to failure in the final translation step — [arXiv 2506.22724](https://arxiv.org/html/2506.22724v2).
- Schut et al. (2025): LLMs emit English-close representations for semantically loaded words before translating (French, German, Dutch, Mandarin) — [arXiv 2502.15603](https://arxiv.org/html/2502.15603v1).
- Models with non-English-heavy training can have different or multiple pivot languages — [arXiv 2408.10811](https://arxiv.org/pdf/2408.10811).
- Indic-TunedLens (2026) argues the standard tuned lens is biased toward English representation space and re-fits it for Indic languages — [arXiv 2602.15038](https://arxiv.org/html/2602.15038).
- Logit-lens studies including Arabic models report routing through English — [ACL Findings 2025.findings-acl.1350](https://preview.aclanthology.org/ingestion-acl-25/2025.findings-acl.1350.pdf). An EMNLP 2026 MSA-vs-dialect paper cautions that logit-lens English dominance may mislead and separates output bias from internal geometry — [ACL Anthology 2026.emnlp-main.2178](https://aclanthology.org/2026.emnlp-main.2178.pdf).
- Cross-layer transcoders traced multilingual representations in English, German, French, Arabic and Chinese, linking non-English underperformance to tokenizer bias — [arXiv 2511.10840](https://arxiv.org/html/2511.10840v2).
- A 2026 mechanistic study of pronoun fidelity in LLMs exists (English, not Semitic) — [arXiv 2606.16407](https://arxiv.org/pdf/2606.16407).
- Agreement circuits and head-level activation patching: [2410.06496](https://arxiv.org/abs/2410.06496v1); [2608.18545](https://arxiv.org/pdf/2608.18545).

### Inferences
**Lead G-1 [NEW]: "Gender is decided after the English pivot." Lens analysis of Hebrew agreement in DictaLM.**
- Core idea: for each generation position where Hebrew needs gender or number agreement (verb, adjective, pronoun after a source entity), track across layers (a) the rank and probability of the correct-gender vs wrong-gender Hebrew form, (b) the probability of the English lemma, and (c) the "decision layer" where the correct gender overtakes. Compare real error cases with matched correct cases. Hypothesis: errors are cases where the gender decision is late, near the final translation layers, and driven by frequency priors. That links to round-1's "frequency prior" root cause and the translation-barrier hypothesis.
- Tools: nnsight generic wrapper (verified, about 3 s per 28-layer lens on MPS). Fit a tuned lens per layer on Hebrew text (about 10-50M tokens; tuned-lens training is cheap at 1.7B). Report both lenses, because logit-lens reliability is disputed (EMNLP 2026 caution above).
- Novelty: **open**. No Hebrew lens study, and no lens study of *gender agreement* in any Semitic language, was found. DictaLM's Hebrew-heavy continued pretraining is a good test of whether the pivot shifts toward Hebrew (cf. [2408.10811](https://arxiv.org/pdf/2408.10811)).
- Experiment: about 500 agreement sites from MorphEvalHeb generations (with the 84/44 gender-edit cases) plus a Qwen3-1.7B base comparison (same architecture, not Hebrew-adapted). That comparison isolates the effect of Hebrew continued pretraining on the pivot and on decision depth.
- Compute: laptop. The tuned-lens fit takes about 1-3 h on MPS (estimate).
- Risks: the single-prompt English observation is anecdotal. With Hebrew-specialized pretraining the pivot may be Hebrew, which would also be a reportable result. Multi-token Hebrew words complicate per-token lens readouts, so use the first sub-token or summed log-probs.
- Overlap: round-1 E1 (agreement circuit) and S1/S3 (steering) assume a layer to intervene at. G-1 supplies that layer per family and explains *why* steering at layers 20-24 worked.

**Lead G-2 [OVERLAPS round-1 E1; adds gender + MPS-feasible path]: Head attribution for Hebrew gender agreement.**
- Round-1 E1 already proposes a Hebrew gender-agreement circuit. New here: (i) prior agreement-circuit work covers *number*/person, not gender ([2410.06496](https://arxiv.org/abs/2410.06496v1), [2608.18545](https://arxiv.org/pdf/2608.18545)), so the gender angle remains open. (ii) A concrete tool path: TransformerLens has a Qwen3 adapter, so EAP-IG could run on DictaLM. EAP-IG needs GQA ungrouping. nnsight head patching at `self_attn.o_proj.input` works on MPS without porting. (iii) Test whether the English subject-number direction from [2410.06496] affects Hebrew *number* but not *gender*.
- Compute: about 1-2 days on laptop for 28 layers × 16 heads × a few hundred pairs with attribution patching. Exact head count for DictaLM-1.7B was not checked.

### Gaps
- No Hebrew or Arabic mechanistic study of morphological agreement in LLMs (2023-2026) was found. This is likely open, but non-arXiv venues (for example the ArabicNLP workshop, ISCOL) were not searched.
- Whether DictaLM-3.0's logit-lens pivot is English, Hebrew or mixed is unknown beyond one prompt.
- Whether the tuned-lens library supports Qwen3 out of the box was not checked.
