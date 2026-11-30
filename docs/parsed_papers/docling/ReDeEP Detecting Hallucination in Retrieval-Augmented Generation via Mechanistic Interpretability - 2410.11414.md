## ReDeEP: Detecting Hallucination in Retrieval-Augmented Generation via Mechanistic Interpretability

## Zhongxiang Sun, Xiaoxue Zang, Kai Zheng, Jun Xu, Xiao Zhang, Weijie Yu, Yang Song, Han Li

Renmin University of China; Kuaishou Technology. ICLR 2025, arXiv:2410.11414 (v2, 21 Jan 2025). Code: github.com/Jeryi-Sun/ReDEeP-ICLR.

## Abstract

Retrieval-Augmented Generation (RAG) is meant to reduce hallucinations by supplying external knowledge, but models can still hallucinate even when the retrieved content is accurate and relevant — generating output that conflicts with it anyway. Detecting this requires disentangling how the LLM uses external vs. parametric (internally memorized) knowledge; most prior detection methods conflate the two. This paper finds hallucinations occur specifically when **Knowledge FFNs** (feed-forward modules in later layers) overemphasize parametric knowledge in the residual stream, while **Copying Heads** (attention heads with a copying function) fail to retain/integrate the external retrieved content. Based on this, the authors propose **ReDeEP**, which detects hallucination by decoupling and regressing these two signals, and **AARF**, which mitigates hallucination by reweighting the contribution of Knowledge FFNs and Copying Heads at inference time.

## Motivating examples (Figure 1)

Two real LLaMA2-70B RAG cases with accurate retrieved context: (1) asked how many grams of lunar sample the Chang'e-6 mission returned, the model correctly answers "1935.3 grams" matching the retrieved document — **correct, context used**. (2) asked about optimal weeks for 3D ultrasound pictures, the retrieved document says "24 and 30 weeks" but the model answers "24 and 32 weeks" — **hallucination**, where the wrong number (32) is argued to come from the model's own parametric prior rather than the retrieved text. The paper frames this second case — correct context present, wrong answer anyway — as mechanistically distinct from simple "knowledge conflict" (where retrieved and parametric knowledge actually disagree): here the retrieved context was right, and the model simply failed to rely on it properly.

## Key mechanistic background

- **Copying Heads**: attention heads that copy information from one token position to another via their OV (output-value) circuit; identifiable by positive eigenvalues of the OV matrix. These heads are what carries retrieved external content forward in the residual stream.
- **Knowledge FFNs**: feed-forward layers that function as parametric knowledge storage (per Geva et al. 2021's key-value-memory view of FFNs) — they transform the hidden state by combining stored key-value pairs, where keys encode specific facts and values are their outputs.
- Three competing causal framings for how prior hallucination-detection methods treat external (E) vs. parametric (P) knowledge: (i) **P confounded by E** — hidden-state-based methods (e.g. SAPLMA, EigenScore, ITI, perplexity/energy-based methods) where E is a hidden confounder; (ii) **E confounded by P** — context-and-response-based methods where P confounds the relationship; (iii) **mixed, undecoupled** (e.g. token-probability/sampling-based methods). ReDeEP's contribution is to explicitly **decouple** E and P as separate, measured covariates, rather than letting either confound the other.

## The two metrics (computed per response, from real model internals)

**External Context Score (ECS)**: for the last generated token, identify the top-10%-attention-weighted context tokens per attention head ("attended tokens"), mean-pool their *final-layer* hidden states into a vector e, then compute cosine similarity between e and the final-layer hidden state of the token actually generated. High ECS = the generated token's representation closely resembles what was actually attended to in the retrieved context.

**Parametric Knowledge Score (PKS)**: for each FFN layer, use the logit lens to decode the residual-stream vocabulary distribution *before* vs. *after* that FFN's contribution is added, and measure the Jensen-Shannon divergence between the two distributions. High PKS = that FFN layer injected a large shift in predicted-next-token distribution from its own stored (parametric) knowledge.

## Empirical findings (LLaMA2-7B-chat, RAGTruth dataset)

1. **ECS is lower for hallucinated responses**: 1,006 of 1,024 attention heads show higher ECS on truthful responses than hallucinated ones; ECS correlates negatively with the hallucination label across most heads.
2. **The heads most correlated with hallucination are Copying Heads specifically** (Pearson r = 0.41–0.46 between "being a copying head" and "ECS correlating with hallucination"). Deeper analysis (their Appendix C) attributes this mainly to the model **losing** information the Copying Heads already attended to during generation, rather than the heads simply failing to attend to the right context in the first place — i.e. the failure is more often in *retention/use* downstream of attention than in attention itself.
3. **PKS is higher for hallucinated responses, specifically in later-layer FFNs** ("Knowledge FFNs") — more parametric knowledge gets injected into the residual stream exactly when the model is about to hallucinate. This is consistent with prior early-exit literature: when external context is sufficient, shallow layers already produce the truthful answer; over-reliance on deeper, parametric-knowledge-heavy layers introduces confusion.
4. **Causal validation**: directly intervening — adding noise to Copying Heads' attention scores, and amplifying Knowledge FFNs' contribution to the residual stream — produces a significantly larger negative-log-likelihood change on truthful data than equivalent interventions on a random control group of other heads/FFNs, confirming these specific components (not an arbitrary subset) are causally responsible.
5. When the model actually *knows* the correct answer (vs. when it doesn't and hallucinates), Copying Heads show higher ECS and Knowledge FFNs show lower PKS — the same pattern holds comparing "known" vs. "hallucinated," not just "truthful" vs. "hallucinated" in general.

## The method

**ReDeEP (token-level)**: for each generated token, regress a weighted combination of per-layer PKS (from the identified Knowledge FFN set F) minus per-head-layer ECS (from the identified Copying Head set A): `H_t(t) = Σ_{l∈F} α·P_t^l − Σ_{l,h∈A} β·E_t^{l,h}`, with α, β > 0 fit via the empirically observed correlations. Response-level score is the mean over tokens.

**ReDeEP (chunk-level)**: a cheaper, more RAG-realistic variant that operates on retrieved/generated text chunks instead of every token — computes chunk-level attention-weighted context similarity and summed parametric-knowledge-score per chunk, trading some granularity for efficiency and better use of surrounding context.

**AARF (Add Attention, Reduce FFN)**: an inference-time intervention requiring no retraining. During generation of each token, first compute its ReDeEP hallucination score H_t. If below a threshold τ, generate normally. **If above τ**, reweight the residual-stream contributions — amplify the Copying Heads' attention contribution and dampen the Knowledge FFNs' contribution — shifting the model toward relying on retrieved context over parametric memory for that specific token. This is a crucial design detail: the intervention is **per-token, gated by the detection score**, not applied uniformly across the whole generation — i.e. the diagnosis step is used to decide *where* to intervene, not just *whether* a method works in aggregate.

**Results** (RAGTruth and Dolly-AC benchmarks, summarized qualitatively from the paper): ReDeEP significantly outperforms prior hallucination-detection baselines (including SAPLMA, EigenScore, ITI, perplexity/entropy-based, and LLM-judge-based methods like RefCheck/LMvLM/ChainPoll), and AARF measurably improves the truthfulness of LLaMA-family models at inference time without any parameter updates.

## Relevance note (not from the paper)

This is the single most directly transferable template for the MorphEvalHeb root-cause question. ReDeEP's core question — "did the model rely on the correct external signal, or did it default to internal/parametric knowledge instead?" — maps almost exactly onto our entity-swap and gender/number-agreement error families: does a wrong `אותה` vs. `אותי` or a wrong entity substitution reflect a Copying-Head failure to retain the correct antecedent from the source article (an "External Context" failure, directly analogous to RAG's retrieved-context), vs. a Knowledge-FFN-driven default to a more frequent/parametric-plausible alternative (directly testing hypothesis H1/frequency-bias mechanistically, not just correlationally)? The per-token, threshold-gated intervention design in AARF is also a concrete, reusable pattern for any future repair-oriented experiment (ACT-style steering), rather than applying a global steering vector uniformly. One caveat to carry over: ReDeEP's ECS/PKS metrics are intuitive proxies the authors themselves flag as "not exact given the complexity of LLMs" — they are useful, validated-by-correlation-and-causal-intervention signals, not a provably complete mechanistic account.
