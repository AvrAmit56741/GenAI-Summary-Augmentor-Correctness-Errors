# Mechanistic and attribution methods for diagnosing why an LLM writes a source-unfaithful fact

Scope: methods that diagnose the cause of a context-unfaithful token (summaries, RAG, context-grounded QA), 2023-2026, with notes on how each applies to one erroneous token in a Hebrew summary and whether it runs on an M-series Mac with 1.7B-8B HF models.

Verification legend: [V] = claim checked against the arXiv abstract, HTML, or repo page during this session. [U] = from prior knowledge; the URL is given but the page was NOT fetched in this session, so check it before citing in the paper.

---

## Q1. Context vs parametric knowledge: how do papers measure whether a token came from the context or from model memory?

### Takeaway
There are three families of method. (1) Behavioural contrasts compare the output with and without the context, or with clean and conflicting context (CAD, CK-PLUG, the project's own zero-context prior control). (2) Component-level methods find "memory heads" and "context heads" or knowledge FFNs, then prune them or patch them (PH3, JUICE, ReDeEP, the NeurIPS 2025 reconciliation study). (3) Surveys group the cases into context-memory, inter-context and intra-memory conflict. The 2025 work warns that heads are **not** cleanly context-only or memory-only (they superpose), so head-level labels should be treated as tendencies, not as identities.

### Cited Findings
- **Knowledge-conflict taxonomy.** The survey splits conflicts into *context-memory* (the given context disagrees with parametric knowledge), *inter-context* (parts of the context disagree with each other) and *intra-memory* (the model's own knowledge is inconsistent). It covers causes, behaviours and solutions. Xu et al., "Knowledge Conflicts for LLMs: A Survey", arXiv 2403.08319 (EMNLP 2024 [U]). [V] — [arXiv](https://arxiv.org/abs/2403.08319)
- **PH3, "Cutting Off the Head Ends the Conflict"** (Jin et al., 2024). Some later-layer attention heads have opposite roles: *memory heads* recall knowledge from the parameters and *context heads* retrieve it from the context. The paper says conflicts arise "where memory heads and context heads integrate their inconsistent information flows." PH3 (Pruning Head via PatH PatcHing) finds these heads with path patching and prunes them without updating weights. Across 8 LMs this raised reliance on internal memory by 44.0% or on external context by 38.5%. The arXiv page gives no code link. Venue reported as ACL 2024 [U]. [V] — [arXiv 2402.18154](https://arxiv.org/abs/2402.18154)
- **JUICE, "Taming Knowledge Conflicts in Language Models"** (Li, Chen, Tong; ICML 2025). The paper disputes the idea that a head promotes only memory or only context, and gives a theoretical account of context and memory *superposing* inside one head. JUICE ("Just Run Twice") is a test-time attention intervention: it first finds reliable heads, then uses two forward passes to steer the model toward parametric or contextual knowledge without fine-tuning. Evaluated on 6 factual-recall conflict datasets; it beat CAD on context reliance. Code: github.com/GaotangLi/JUICE. [V via search results] — [arXiv 2503.10996](https://arxiv.org/abs/2503.10996), [PMLR](https://proceedings.mlr.press/v267/li25c.html)
- **Follow-up on intra-memory conflict.** Reports that JUICE works with only a small subset of heads, while other head-level methods need more heads on some models. [V via snippet only] — [arXiv 2601.09445](https://arxiv.org/pdf/2601.09445)
- **"Understanding Parametric and Contextual Knowledge Reconciliation within LLMs"** (NeurIPS 2025 spotlight):
  - Contextual and parametric knowledge are routed through *distinct sets of attention heads*.
  - Ablating context heads lowered contextual influence from 54.6% to 43.6% and raised parametric reliance from 22.7% to 34.9%.
  - Contextual knowledge appears abruptly in early layers, while parametric knowledge builds up gradually through MLPs.
  - Conflicting signals both stay present in the residual stream across layers; one does not simply suppress the other.
  - [V via search snippet; PDF not opened] — [NeurIPS PDF](https://proceedings.neurips.cc/paper_files/paper/2025/file/94f7c80260eea8d52a5c0ec7b1637c04-Paper-Conference.pdf)
- **Competition of Mechanisms** (Ortu et al., ACL 2024). Traces how a factual-recall mechanism competes with an in-context counterfactual mechanism, and which one wins the final prediction. Uses *logit inspection* (projecting component outputs to the vocabulary) and *attention modification* at specific positions. Finds traces of both mechanisms across components, plus attention positions that control the strength of each. [V] — [arXiv 2402.11655](https://arxiv.org/abs/2402.11655)
- **Context-aware decoding, CAD** (Shi et al., 2023; NAACL 2024 [U]). A contrastive distribution that amplifies the gap between output probabilities *with* and *without* context. It is the decoding-time counterpart of a pointwise-mutual-information "context reliance" score. Reports a 14.3% factuality gain for LLaMA on summarization and helps override priors that contradict the context. [V] — [arXiv 2305.14739](https://arxiv.org/abs/2305.14739)
- **CK-PLUG** (2025). Detects knowledge conflicts at the token level from the *entropy shift* in the token distribution after the context is inserted ("confidence gain"). Gives fine-grained control of reliance on parameters vs context. [V via snippet] — [arXiv 2503.15888](https://arxiv.org/html/2503.15888v1)
- **Context-Parametric Inversion** (ICLR 2025). During instruction tuning, context reliance first rises and then *falls* as fine-tuning continues. So instruct and chat models can lean on parametric knowledge more than the training objective suggests. [V via snippet] — [arXiv 2410.10796](https://arxiv.org/pdf/2410.10796)
- **"Three Regimes of Context-Parametric Conflict"** (2026). Argues that the mere presence of context suppresses parametric knowledge, and partly blames "copying-head failure." Status unverified. — [arXiv 2605.11574](https://arxiv.org/pdf/2605.11574)

### Inferences
- The project's *zero-context prior control* is the behavioural core of CAD and CK-PLUG: log p(token | source) − log p(token | no source). A natural extension is to report, per erroneous token, both the PMI and the entropy shift (CK-PLUG style). Reading them together:
  - Large positive PMI for the *erroneous* token → the context pushed the error, which suggests cause (c), misleading or ambiguous source.
  - Error preferred even with no context, and the context barely shifts it → cause (b), the prior overrides the context.
  - Correct token has high PMI but loses on absolute score → (a) or (b); localise further with heads.
- Head-level conflict methods (PH3, JUICE) were built and validated on **single-token entity-attribute conflicts** (e.g. capital cities), not on morphological or inflection errors in long summaries. Transferring them to "from the city" vs "to the city" or dropped negation in Hebrew is untested and novel. The superposition result (JUICE) suggests reporting head effects as signed contributions, not binary labels.
- The context-parametric inversion result fits the project's base vs instruct vs thinking checkpoint audit: an instruction-tuned checkpoint may lean more on priors.

### Gaps
- No paper found that applies memory-head/context-head analysis to *morphosyntactic* (non-entity) errors or to summarization specifically.
- The PH3 code repo was not confirmed. The JUICE repo was confirmed only via search results.
- Exact numbers and the method of the NeurIPS 2025 reconciliation paper were taken from a snippet, not the full PDF.

---

## Q2. Attention heads: retrieval and copy heads, Lookback Lens, ReDeEP, attention sinks, faithfulness-detecting heads

### Takeaway
ReDeEP (ICLR 2025) is the closest ready-made tool for causes (a) vs (b). For every token it computes an **External Context Score** (are copying heads actually bringing context into the representation?) and a **Parametric Knowledge Score** (how much do late FFNs rewrite the residual stream?). Lookback Lens offers a cheap per-head "context vs generated-text attention ratio" that was validated on summarization (XSum, CNN/DM). Retrieval heads (fewer than 5% of heads) are causally needed for copying from long context.

### Cited Findings
- **ReDeEP** (Sun et al.; ICLR 2025, confirmed in the ICLR proceedings listing). Hallucinations in RAG occur when "Knowledge FFNs overemphasize parametric knowledge in the residual stream" and "Copying Heads fail to effectively retain or integrate external knowledge from retrieved content." [V] — [arXiv 2410.11414](https://arxiv.org/abs/2410.11414), [ICLR proceedings PDF](https://proceedings.iclr.cc/paper_files/paper/2025/file/7daf60e805e596c3bd1e843e72ea5560-Paper-Conference.pdf)
  - **External Context Score (ECS)**, per head and per token. Take the top 10% of context tokens by attention weight, mean-pool their *last-layer* hidden states, and compute the cosine similarity with the current token's last-layer hidden state. [V, HTML]
  - **Parametric Knowledge Score (PKS)**, per FFN layer and per token. The Jensen-Shannon divergence between logit-lens vocabulary distributions of the residual stream *before* and *after* the FFN. [V, HTML]
  - **Copying heads** are ranked by an OV-circuit copying score: the share of positive eigenvalues, estimated via the matrix trace with Gershgorin and IQR refinements. **Knowledge FFNs** are later-layer FFNs whose PKS correlates positively with hallucination labels. [V, HTML]
  - There are token-level and chunk-level variants; chunk-level is generally better. [V, HTML]
  - Models: LLaMA2-7B/13B-Chat and LLaMA3-8B. Data: RAGTruth (which includes a *summarization* subset [U]) and Dolly-AC. [V, HTML]
  - Related baselines are grouped by causal framing: Parametric Confounded by External (PCE), External Confounded by Parametric (ECP), and Mixed (MPE). [V, HTML]
  - **AARF** mitigates by re-weighting Knowledge FFN and Copying Head contributions. [V]
  - Code: reportedly github.com/Jeryi-Sun/ReDEeP-ICLR [U — no link on the arXiv page].
- **Lookback Lens** (Chuang et al., EMNLP 2024). The *lookback ratio* is computed per head at each step: attention on context tokens ÷ (attention on context + attention on newly generated tokens). A linear classifier on these per-head features matches hidden-state probes and an NLI detector. Classifier-guided decoding cut hallucination on XSum by 9.6%. Transfers across tasks, and from 7B to 13B without retraining. Code: [github.com/voidism/Lookback-Lens](https://github.com/voidism/Lookback-Lens). [V] — [arXiv 2407.07071](https://arxiv.org/abs/2407.07071)
- **Retrieval heads** (Wu et al., 2024; ICLR 2025 [U]). A sparse set of heads (fewer than 5%) is "largely responsible for retrieving information" from long context. Pruning them makes the model fail to retrieve and hallucinate; pruning random heads does not. [V] — [arXiv 2404.15574](https://arxiv.org/abs/2404.15574)
  - Retrieval score [U]: during needle-in-a-haystack copying, the fraction of steps where the head's top-attended token is the needle token being copied. Code: github.com/nightdessert/Retrieval_Head [U].
- **Information Flow Routes** (Ferrando & Voita, 2024). Builds per-prediction graphs of important nodes and edges with *attribution* instead of activation patching, in a single forward pass. Finds previous-token and subword-merging heads are generally important. It is useful for a morphologically rich, subword-split language like Hebrew. Implemented in Meta's LLM-Transparency-Tool [U]. [V] — [arXiv 2403.00824](https://arxiv.org/abs/2403.00824)
- **Attention sinks** (Xiao et al., StreamingLLM, ICLR 2024 [U]): a large share of attention goes to the first or BOS token regardless of content. — [arXiv 2309.17453](https://arxiv.org/abs/2309.17453) [U]
- **Baan et al.** found relative-position heads stay important after pruning in a summarization model (older, pre-LLM work). [V snippet] — [PDF](https://maartjeth.github.io/assets/documents/interpretability_mha_abstractive_summarization.pdf)

### Inferences
- **For one erroneous token:**
  - Compute ECS for the top copying or retrieval heads, plus PKS for each late FFN, at that position. Compare the minimal-pair alternatives under teacher forcing: run the erroneous and the corrected summary prefix.
  - Low ECS together with high late-layer PKS is evidence for (a) or (b).
  - High ECS on the *wrong* source span is evidence for (c), misleading source content, or a mis-copy.
  - Lookback ratio at the error token is cheaper but coarser. Normalise or exclude attention-sink positions before computing ratios.
- **Hebrew-specific risk.** ReDeEP's copying-head score is about OV circuits that copy *the same token*. Morphological errors ("he threatened" → "he was convicted", "from" → "to") are often *non-copy* substitutions. Low copying-head use may therefore be the expected signature of a substitution (a "re-generation" rather than a copy), not proof that the model ignored the source.

### Gaps
- No evaluation of ReDeEP or Lookback Lens on Hebrew or on Qwen3 or DictaLM was found.
- ReDeEP's repo URL and RAGTruth summarization-subset details were not verified this session.

---

## Q3. Context attribution: which source sentence caused the token?

### Takeaway
The standard for "which source sentence caused this span" is **ablation-based**: leave-one-out (LOO), ContextCite's random-ablation sparse linear surrogate, and AttriBoT's fast LOO approximations. Attention and gradients are cheaper but unreliable across models. These directly test cause (c) (a misleading sentence) and cause (d) (whether the relevant sentence even carries weight).

### Cited Findings
- **ContextCite** (Cohen-Wang, Shah, Georgiev, Madry, 2024; NeurIPS 2024 [U]). [V, HTML] — [arXiv 2409.00729](https://arxiv.org/abs/2409.00729), [code](https://github.com/MadryLab/context-cite), installed with `pip install context_cite`.
  - **Units.** Sources are context sentences (words in the appendix).
  - **Ablations.** Each source is kept with probability 0.5; tested with 32, 64, 128 and 256 ablations. Each ablation is one forward pass.
  - **Target and surrogate.** The target is the *logit-scaled probability* of the response span under the ablated context. A Lasso linear surrogate (α = 0.01) is fit, and its weights are the attributions.
  - **Metrics.** Top-k log-prob drop, and the Linear Datamodeling Score (LDS, a Spearman correlation).
  - **Results.** With only 32 ablations it matched or beat LOO, attention, gradient-norm and embedding-similarity baselines on Llama-3-8B and Phi-3-mini. Attention was competitive on Llama-3-8B but poor on Phi-3-mini.
  - **API.** Attributes an arbitrary response span via `start_idx`/`end_idx`, so a single erroneous word can be targeted. The README example uses `device="cuda"`.
- **AttriBoT** (Liu, Kandpal, Raffel; ICLR 2025). Approximates LOO (the change in response likelihood when a span is removed) using cached activations, hierarchical attribution, and smaller proxy models. Reports more than 300× speedup and is more faithful to the target model's LOO than prior methods. Code: [github.com/r-three/AttriBoT](https://github.com/r-three/AttriBoT). [V via search results] — [arXiv 2411.15102](https://arxiv.org/abs/2411.15102)
- **SelfCite** (Chuang et al.; ICML 2025). Uses context ablation to reward citations. *Necessity*: removing the cited sentence should change the response. *Sufficiency*: keeping only the cited text should preserve it. Used for best-of-N and preference optimisation; up to +5.3 citation F1 on LongBench-Cite. Code: github.com/facebookresearch/SelfCite. [V] — [arXiv 2502.09604](https://arxiv.org/abs/2502.09604)
- **PECoRe** (Sarti et al.; ICLR 2024). A two-step framework:
  - *CTI* contrastively finds which generated tokens are context-sensitive, by comparing with-context and without-context predictions.
  - *CCI* links each such token to the context cues behind it.
  - Code: github.com/gsarti/pecore. It is also integrated in the `inseq` library as `inseq attribute-context` [U].
  - Built for MT, but the method is task-agnostic. MIRAGE (Qi et al., EMNLP 2024 [U]) applies it to RAG answer attribution.
  - [V] — [arXiv 2310.01188](https://arxiv.org/abs/2310.01188)

### Inferences
- **For an erroneous token,** run ContextCite or LOO with the *teacher-forced erroneous token* as the target, and again with the *corrected token*. The source sentence with the largest positive weight on the erroneous token is the "culprit."
  - If that sentence contains a lexically similar but semantically different form (e.g. a nearby "convicted" said of another person, or "to the city" in another clause), this is evidence for (c) or for cross-sentence binding errors.
  - If no sentence carries weight for either token (attributions near zero), the token is context-insensitive. That points to (b), consistent with the zero-context control.
- The project's "source-paragraph ablation" is LOO at paragraph granularity. ContextCite at sentence granularity with 32–64 ablations is the cheap upgrade and adds LDS as a check that the attribution is faithful.
- PECoRe's CTI is essentially the zero-context contrast plus a significance threshold, so it gives a citable framing for the existing control.

### Gaps
- No context-attribution method was found that was evaluated on Hebrew. Sentence splitting for Hebrew must be handled separately.
- The ContextCite compute-cost section was truncated in fetch.

---

## Q4. Causal mediation, activation and attribution patching, path patching, SAEs, transcoders, attribution graphs: what applies to one generated token, and is it available for Qwen3?

### Takeaway
For one token, the workhorse is **activation patching** between a clean run and a corrupted run (e.g. source with the relevant sentence vs a counterfactual source, or erroneous vs correct prefix). The metric is the logit difference between the correct and erroneous continuation — exactly the project's minimal-pair margin. **AtP/AtP\*** gives a gradient approximation in one forward and one backward pass. For feature-level explanations, Anthropic-style attribution graphs via the open-source **circuit-tracer** support Qwen3-4B (not 8B or 1.7B per what was found). Official **Qwen-Scope SAEs** (2026) cover Qwen3 and Qwen3.5 backbones, mostly *base* models.

### Cited Findings
- **AtP\*** (Kramár, Lieberum, Shah, Nanda, 2024). Activation patching gives causal attributions but a full sweep is "prohibitively expensive" because cost scales with the number of components. Attribution patching (AtP) is a gradient-based approximation. Two classes of AtP failure cause significant false negatives; AtP\* fixes them and gives a bound on remaining false negatives. [V] — [arXiv 2403.00745](https://arxiv.org/abs/2403.00745)
- **Yu et al.**, "Mechanistic Understanding and Mitigation of LM Non-Factual Hallucinations" (2024; EMNLP 2024 Findings [U]). Finds two internal causes, shared across Llama-2, Pythia and GPT-J:
  - (i) *knowledge enrichment* failure: lower-layer MLPs lack knowledge of the subject's attributes;
  - (ii) *answer extraction* failure: upper-layer attention heads fail to select the right attribute.
  - Mitigation restores the fact-recall pipeline. The methods were not visible in the abstract ([U]: logit lens and causal mediation analysis).
  - [V] — [arXiv 2403.18167](https://arxiv.org/abs/2403.18167)
- **Anthropic circuit tracing**: attribution graphs built on cross-layer transcoders. [V via search] — [Methods](https://transformer-circuits.pub/2025/attribution-graphs/methods.html)
  - Open-sourced in May 2025 as the `circuit-tracer` library: it finds, visualises and intervenes on feature circuits. Neuronpedia hosts a no-install frontend with more than 7,000 graphs. [V via search] — [Anthropic announcement](https://anthropic.com/research/open-source-circuit-tracing), [Neuronpedia](https://neuronpedia.org/graph/info)
  - Model support: initially Gemma-2-2B and Llama-3.2-1B, now also **Qwen3-4B**. A BlackboxNLP 2025 paper says it was tested on models up to 14B. [V via search snippets] — [BlackboxNLP 2025](https://preview.aclanthology.org/ingest-emnlp/2025.blackboxnlp-1.14.pdf)
  - Caveat: transcoder graphs "have significant limitations." A third-party PyPI fork exists; use the official safety-research or decoderesearch repo.
  - The "Biology of a LLM" companion paper describes a hallucination circuit: a default "can't answer" pathway that is suppressed by "known entity" features, and misfires produce hallucinations [U]. — [link](https://transformer-circuits.pub/2025/attribution-graphs/biology.html) [U]
- **Qwen-Scope** (Alibaba, 2026). Official SAEs: 14 SAE groups across 7 Qwen3/Qwen3.5 backbones (dense and MoE), covering all layers. Mostly trained on *base* models (Qwen3.5-27B is the exception, trained on instruct). Weights are on HF under the Qwen org (e.g. `Qwen/SAE-Res-Qwen3-30B-A3B-Base-W128K-L0_100`). No transcoders found. A third-party Qwen3-Instruct SAE project also exists (arXiv 2606.26620). [V via search] — [arXiv 2605.11887](https://arxiv.org/pdf/2605.11887), [blog](https://ai-beat.github.io/news/2026/05/qwen-scope-saes/)
- **Ferrando et al.**, "Do I Know This Entity?" (ICLR 2025). SAE directions encode whether the model *recognises* an entity, and they are causal: steering them causes refusals on known entities or hallucinated attributes for unknown ones. Base-model SAEs transfer to the chat model's refusal behaviour. Mechanistically they disrupt attention heads that move entity attributes to the final token. Uses Gemma 2 + Gemma Scope [U]. [V] — [arXiv 2411.14257](https://arxiv.org/abs/2411.14257)
- **Gemma Scope** (DeepMind, 2024): open SAEs for Gemma 2 2B/9B [U]. — [arXiv 2408.05147](https://arxiv.org/abs/2408.05147) [U]

### Inferences
- **For one token, set up patching like this:**
  - *Clean* run: source + summary prefix, with the metric logit(correct) − logit(erroneous).
  - *Corrupted* run: either (i) the source with the key sentence removed or replaced (tests context routing), or (ii) the zero-context prompt (tests the prior).
  - Patch head outputs, MLP outputs or residual streams at the error position and at the source-span positions. Heads whose patching restores the margin are the "context heads" for that error. Late MLPs whose patching flips it toward the error are "prior" carriers.
  - Path patching (as in PH3) separates direct head→logit effects from indirect ones.
- AtP\* makes a full head and MLP sweep feasible on 8B on a Mac: one forward plus one backward per pair. Use exact activation patching only for the top-k candidates.
- **Feature-level options:**
  - Qwen-Scope SAEs are for Qwen3 *base* backbones (exact sizes not verified; 8B base status unknown). Applying them to Qwen3-8B *instruct* is a transfer assumption; Ferrando et al. show base→chat transfer can work.
  - circuit-tracer supports Qwen3-4B, not 8B or 1.7B. A replication would need to swap in Qwen3-4B or train transcoders.
  - No SAEs or transcoders exist for DictaLM. Hebrew coverage in Qwen SAE training data is unknown.

### Gaps
- Exact Qwen-Scope backbone list (which of Qwen3-1.7B, 4B, 8B are included) was not confirmed.
- circuit-tracer's Qwen3 transcoder repository name and whether it runs on MPS were not confirmed.
- Yu et al.'s exact methods were not visible in the abstract.

---

## Q5. Summarization-specific studies, probes, and uncertainty at error tokens

### Takeaway
Summarization-specific *mechanistic* work is thin. Most evidence comes from:
- RAG and QA mechanism papers (ReDeEP, which evaluates on RAGTruth);
- attention-ratio detectors validated on XSum and CNN/DM (Lookback Lens);
- hidden-state probes on grounded generation, including summarization-like tasks (CH-Wang et al.);
- uncertainty methods such as semantic entropy, which are mostly response-level.

### Cited Findings
- **CH-Wang, Van Durme, Eisner, Kedzie**, "Do Androids Know They're Only Dreaming of Electric Sheep?" (ACL 2024 Findings). Trains probes on internal states to predict hallucination in 3 grounded generation tasks, using organic and synthetic hallucinations annotated at the *span level*. In-domain probes reach 95% of peak performance by layer 4. They beat an expert annotator on response-level F1, but generalise poorly across tasks and from synthetic to organic. [V] — [arXiv 2312.17249](https://arxiv.org/abs/2312.17249)
- **Lookback Lens** was validated on summarization (see Q2). [V]
- **CAD** improved summarization factuality (see Q1). [V]
- "Mechanistic Interpretability of GPT-like Models on Summarization Tasks" (2025) exists, but only its reference list was retrieved; findings unknown. — [arXiv 2505.17073](https://arxiv.org/pdf/2505.17073)
- **Semantic entropy** (Farquhar et al., Nature 2024) detects confabulations from entropy over meaning clusters of sampled answers. It is response-level and needs multiple samples [U]. — [Nature](https://www.nature.com/articles/s41586-024-07421-0) [U]
- **Token-level entropy shift** with vs without context (CK-PLUG) is the token-level uncertainty analogue for conflicts (see Q1). [V snippet]

### Inferences
- For the Hebrew errors, token-level signals at the error position can be computed from runs already done:
  - entropy and top-1 margin;
  - PMI with vs without the source;
  - the logit-lens layer at which the erroneous token overtakes the correct one.
- A known pattern from the literature [U, not verified here] is that some errors are made with *high* confidence (prior-driven), while others occur at high-entropy "forks." High confidence plus context-insensitivity points to (b); high entropy plus context-sensitivity points to (c) or binding errors.
- CH-Wang et al.'s finding that synthetic hallucinations do not generalise to organic ones warns against validating mechanism claims only on edited (augmented) errors. Keep organic and augmented errors separate.

### Gaps
- No verified mechanistic study of *intrinsic vs extrinsic* summarization hallucinations, or of entity hallucination in summaries, was retrieved this session.
- The cross-lingual and Hebrew literature on mechanisms of summary errors was not found.

---

## Q6. Cause taxonomies used in these papers, and how they assign a cause to a given error

### Takeaway
Papers assign causes **operationally**, by which intervention flips the output:
- **Parametric override** (b): the error persists or is preferred without the context, *and* late-FFN or memory-head contributions dominate (high PKS; patching memory heads restores the correct answer).
- **Context under-use** (a): low copying-head or context-head contribution (low ECS or low lookback ratio), and restoring context-head activations fixes it.
- **Misleading or conflicting context** (c): ablation-based attribution puts positive weight on a specific source sentence for the *wrong* token. This corresponds to "inter-context conflict" in Xu et al.
- **Compression or long input** (d): retrieval-head failure, or sensitivity to the target sentence's position and the input length.

### Cited Findings
- Xu et al.'s three conflict types: context-memory, inter-context, intra-memory. — [arXiv 2403.08319](https://arxiv.org/abs/2403.08319) [V]
- ReDeEP's two-cause model (copying heads under-integrate external knowledge, and/or knowledge FFNs over-inject parametric knowledge), plus its PCE/ECP/MPE framing. — [arXiv 2410.11414](https://arxiv.org/html/2410.11414v2) [V]
- Yu et al.'s two internal causes: knowledge enrichment failure (lower MLPs) vs answer extraction failure (upper attention). — [arXiv 2403.18167](https://arxiv.org/abs/2403.18167) [V]
- Jin et al.'s memory heads vs context heads, which conflict where their flows integrate. — [arXiv 2402.18154](https://arxiv.org/abs/2402.18154) [V]. This is refined by JUICE's superposition view — [arXiv 2503.10996](https://arxiv.org/abs/2503.10996) [V]
- Retrieval-head failure as a cause of long-context hallucination. — [arXiv 2404.15574](https://arxiv.org/abs/2404.15574) [V]
- Ferrando et al.: failed entity recognition or knowledge awareness leads to hallucinated attributes. — [arXiv 2411.14257](https://arxiv.org/abs/2411.14257) [V]
- Context-parametric inversion: training-stage cause (instruction tuning lowers context reliance). — [arXiv 2410.10796](https://arxiv.org/pdf/2410.10796) [V snippet]

### Inferences
**Suggested per-error decision procedure.** Each step is a published method:
1. **PMI / CTI** (CAD, PECoRe): is the erroneous token context-sensitive?
2. **ContextCite or LOO**: which source sentence drives it, if any? Positive weight on a misleading sentence → (c).
3. **ECS and PKS at the token** (ReDeEP) and **lookback ratio** (Lookback Lens): low context integration → (a); high late-FFN rewrite → (b).
4. **AtP\*, then activation patching** of the top heads and MLPs: confirm causally which components restore the correct margin.
5. **Length or position controls**: truncate the source to the relevant paragraph. If the error disappears → (d) compression or long-input. This is a retrieval-head-style test.

Caveat: these causes are not mutually exclusive. ReDeEP's MPE category and the NeurIPS 2025 finding that both signals persist both support labelling errors as mixed when evidence is split.

### Gaps
- No paper was found with a validated cause taxonomy for *morphological or inflectional* factual errors (tense or modality "reported/threatened" → "convicted", prepositions, negation, number or gender agreement). This appears to be an open niche.

---

## Q7. Feasibility on an M-series Mac (no CUDA, HF transformers, 1.7B–8B models)

### Takeaway
Everything behavioural or ablation-based, plus head and FFN scoring and patching, is feasible with HF transformers on MPS or CPU (attention via `output_attentions=True` with eager attention, plus hooks). SAE or transcoder attribution graphs are feasible only for Qwen3-4B (circuit-tracer) or for Qwen-Scope base backbones, and are heavier.

### Cited Findings
- ContextCite needs only about 32 forward passes per response span, i.e. one inference pass per ablation. — [arXiv HTML 2409.00729](https://arxiv.org/html/2409.00729v2) [V]
- AttriBoT reports attributing faster than generating, with more than 300× speedup over naive LOO. — [arXiv 2411.15102](https://arxiv.org/abs/2411.15102) [V]
- Lookback Lens needs only attention maps and a linear classifier. — [arXiv 2407.07071](https://arxiv.org/abs/2407.07071) [V]
- AtP is gradient-based and far cheaper than a full activation-patching sweep. — [arXiv 2403.00745](https://arxiv.org/abs/2403.00745) [V]
- Information Flow Routes needs a single forward pass. — [arXiv 2403.00824](https://arxiv.org/abs/2403.00824) [V]
- ReDeEP needs logit lens (unembedding of the residual before and after each FFN) and attention weights, i.e. one forward pass with hooks. — [arXiv HTML 2410.11414](https://arxiv.org/html/2410.11414v2) [V]
- circuit-tracer supports Qwen3-4B and was tested up to 14B. — [BlackboxNLP 2025](https://preview.aclanthology.org/ingest-emnlp/2025.blackboxnlp-1.14.pdf) [V snippet]

### Inferences
**Feasibility ranking** (cost per erroneous token with 1–2k-token sources):

| Method | Cost | Feasibility | Notes |
|---|---|---|---|
| Zero-context PMI, entropy, logit lens | Already done | Trivial | — |
| Lookback ratio, ECS/PKS | 1 forward pass with eager attention | Trivial on 1.7B; fine on 8B at fp16 | About 16 GB for Qwen3-8B weights; attention maps for long inputs add memory, so stream per layer |
| ContextCite (32–64 passes), LOO per sentence | — | Minutes per error on 8B | — |
| AtP\* | 1 forward + 1 backward | Fine on 1.7B; 8B tight on 32 GB unified memory, comfortable at 64 GB+ | Gradient memory is the constraint |
| Exact activation or path patching | — | Feasible on 1.7B; 8B only for top-k components | — |
| circuit-tracer or SAE graphs | Heavy | Only for Qwen3-4B (circuit-tracer) or Qwen-Scope base models | Not available for DictaLM; MPS support unverified |
| Library route | — | — | `ContextCite` uses HF and can be pointed to `device="mps"` (unverified). `inseq` supports HF models on CPU/MPS [U]. TransformerLens or nnsight support Qwen-family models [U]. |

(Per user memory: use HF transformers, not ollama, because CrowdStrike kills ollama.)

### Gaps
- MPS compatibility of context-cite, circuit-tracer and AttriBoT was not tested or confirmed.
- Memory figures above are estimates (fp16 parameter count × 2 bytes), not measured.
