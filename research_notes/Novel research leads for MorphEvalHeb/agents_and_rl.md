# Agents and Reinforcement Learning x Factual-Consistency Evaluation: Novel Leads for MorphEvalHeb

Scope note: these notes come from 16 search/fetch calls (Dec 2026). Several 2026 arXiv items were seen only as search snippets or abstracts. They are marked [abstract-only] or [snippet-only] and must be checked before citing in the paper. Pre-2024 work is marked [background].

## Q1. How are factuality verifiers used as RL rewards in summarization, what happens to reward hacking, and are there multilingual or morphologically rich examples?

### Takeaway
Using a factuality scorer as an RL reward is now standard (GRPO/DPO/RLAIF). The reported failure mode is consistent: the policy games the scorer by writing less, staying vague, or producing non-claims. Papers counter this with composite rewards (precision + detail + relevance) and by checking with an independent evaluator. I found no RL-for-faithfulness work in Hebrew or any other morphologically rich language, so a Hebrew-morphology reward is an open niche. Generic "metric as reward" for English summarization is crowded.

### Cited Findings
- [background] Roit et al. (2023) used a textual-entailment (NLI) model as the RL reward for factually consistent summarization. This is the direct ancestor of "encoder verifier as reward". — [arXiv 2306.00186](https://arxiv.org/pdf/2306.00186)
- "Learning to Reason for Factuality" (Chen, Kulikov, ..., Weston, Yih; ICML 2026) found that using FActScore-style evaluators directly as an online RL reward caused reward hacking, with less detailed or less relevant responses. Their fix is a composite reward over factual precision, detail level and answer relevance. On six long-form benchmarks the average hallucination rate fell by 23.1 points and detail rose 23%, with no loss of helpfulness. — [arXiv 2508.05618](https://arxiv.org/abs/2508.05618)
- A reproducibility study ("Do Factuality Methods Make LLMs More Factual?") reports that higher automatic factuality scores need not mean more truthful answers. It documents a FActGRPO reward that counted non-claims, repeated claims and irrelevant claims as "supported", which inflated scores. [snippet-only] — [arXiv 2610.18415](https://arxiv.org/pdf/2610.18415)
- Factuality-aware step-wise RL for reasoning models (NeurIPS 2025) scores each reasoning step for evidential support. It reports simplifying the answer reward to reduce reward hacking. [snippet-only] — [NeurIPS 2025 / arXiv 2505.24630](https://arxiv.org/pdf/2505.24630)
- Token-level credit assignment for hallucination RL is an active 2026 thread:
  - BALTO converts claim-level factuality judgments into token-level credit, and notes that unbalanced credit can still induce length or verbosity biases. [snippet-only] — [arXiv 2606.15893](https://arxiv.org/html/2606.15893)
  - TIAO reweights advantages by token importance for summarization, targeting source-supported tokens. [snippet-only] — [arXiv 2609.16748](https://arxiv.org/pdf/2609.16748)
  - EMNLP 2025 redistributes a holistic reward to tokens using the reward model's attention. — [ACL Anthology 2025.emnlp-main.252](https://aclanthology.org/2025.emnlp-main.252.pdf)
- DPO for summary faithfulness from LLM feedback (NAACL 2025) is English-only. With high-quality Llama3-70B feedback, the faithfulness-focused DPO variant reached 0.942, against 0.836 with low-quality feedback. — [ACL Anthology 2025.naacl-long.38](https://aclanthology.org/2025.naacl-long.38.pdf)
- "Multilingual Self-Taught Faithfulness Evaluators" (Amazon-affiliated authors, arXiv Jul 2025) trains faithfulness evaluators on synthetic multilingual summarization data with cross-lingual transfer. It reports beating English SOTA evaluators and MT-based approaches. The abstract does not list languages. [abstract-only] — [arXiv 2507.20752](https://arxiv.org/abs/2507.20752)
- "Reuse Your Rewards" (2024) shows reward models can transfer zero-shot across languages for alignment. This is the obvious baseline to beat for a native Hebrew reward. — [arXiv 2404.12318](https://arxiv.org/pdf/2404.12318)
- Dicta-LM 3.0 (Hebrew LLM, Feb 2026) has a pipeline including RL-based training and a summarization eval task. Its RL details were not confirmed. [snippet-only] — [arXiv 2602.02104](https://arxiv.org/pdf/2602.02104)
- LLM judges degrade in lower-resource languages. One judge's faithfulness agreement with humans fell from 94% in English to 84% in Romanian. — [arXiv 2610.00406](https://arxiv.org/pdf/2610.00406)

### Inferences
- **Lead A: "MorphEvalHeb as a reward: does a morphology-aware verifier reduce Hebrew hallucination under GRPO/DPO, and how is it hacked?"**
  - *Core idea:* Use the binary head's P(faithful), plus optionally a penalty from the 20-family head, as the reward for a Hebrew generator such as DictaLM or Qwen. The generator writes Hebrew news summaries and is trained with GRPO, or with DPO on best-vs-worst sampled summaries.
  - *Closest prior work:* Roit 2023 [background]; Learning to Reason for Factuality 2508.05618; the NAACL 2025 DPO work.
  - *Novelty:* This would be the first faithfulness reward for a morphologically rich language. It is also the first reward-hacking audit of a morphology-specific verifier. The interesting hypothesis is that the policy learns to avoid the morphological constructions the verifier scrutinises: fewer verbs in marked binyanim, fewer construct-state phrases, more copying. That would be a new, measurable "linguistic reward hacking" phenomenon.
  - *Experiment:*
    - (1) DPO is cheapest. Sample 8 summaries per article from DictaLM, score them with MorphEvalHeb, and build pairs.
    - (2) Evaluate on held-out articles with independent judges: LLM judges, human audit of 100 items, and the existing 265 real-error set.
    - (3) Hacking diagnostics:
      - length;
      - extractive copy rate (n-gram overlap with source);
      - morphological distribution shift (binyan and construct-state frequencies from a Hebrew analyser);
      - error-family distribution;
      - the gap between MorphEvalHeb score and independent-judge score.
    - (4) Compare against a composite reward (faithfulness + coverage/detail + length), following 2508.05618.
  - *Effort:* DPO on a 7-8B model with LoRA takes about 1-2 GPU-days on a single A100/H100. GRPO with an encoder reward is cheap per step, since a 363M forward pass is fast, but needs about 4-8 GPUs for a few days.
  - *Risks:* The verifier's low single-error recall (about 12% at 5% FPR) means the reward is blind to most subtle errors, so the policy may "improve" only on what the verifier sees. That is itself a publishable finding if measured. Base-generator quality in Hebrew may limit the results.
  - *Crowdedness:* High for English "metric-as-reward". Low for non-English and morphology-aware rewards.
- The reproducibility paper (2610.18415) suggests reviewers now expect the policy to be evaluated with a different judge than the reward. Any RL experiment here must report a held-out-judge evaluation.

### Gaps
- I found no paper doing RL for summarization faithfulness in Hebrew, Arabic, Turkish, Finnish or another morphologically rich language. That absence was observed within limited searches and is not proof none exists.
- I could not confirm which languages 2507.20752 covers, or whether it includes Hebrew.
- I found no quantitative study of how encoder (NLI-style) rewards, as opposed to LLM-judge rewards, are hacked in 2024-2026 summarization RL.

## Q2. Agentic fact verification and agent-as-a-judge: which designs beat single-pass judges, and at what cost?

### Takeaway
2025-2026 agentic verifiers decompose claims, retrieve evidence and act through tools. They beat static pipelines mainly on efficiency and on long-form or multi-hop verification. Direct, apples-to-apples evidence that agents beat a strong single-pass fine-tuned verifier on document-grounded summary consistency is thin. Agent-as-a-Judge cost evidence comes from code or agent tasks, not factual consistency. Nobody has a tool-using verifier that calls a morphological analyser, so that is an open niche.

### Cited Findings
- [2024] Agent-as-a-Judge (Zhuge et al.) on DevAI code tasks:

  | Judge | Time | Cost | Alignment with humans |
  |---|---|---|---|
  | Agent judge | ~118 min | ~$30.58 | ~90% |
  | LLM judge | ~11 min | ~$29.63 | 60-70% |

  The agent judge costs about 2% of the estimated human cost. — [arXiv 2410.10934](https://arxiv.org/pdf/2410.10934); a critique notes the savings are against humans, not against LLM judges — [FutureAGI blog](https://futureagi.com/blog/agent-as-a-judge/)
- Vendor-reported results on 2M-token trajectories: the agent judge reached 0.80 evidence F1 at $0.49 per evaluation, against 0.60 F1 at $1.48 for the LLM judge. This is not peer reviewed and not about factual consistency. — [Judgment Labs](https://www.judgmentlabs.ai/blogs/evaluating-long-horizon-agents)
- EAVer (arXiv Sep 2026) is a single agentic policy for long-form factuality verification:
  - It groups related claims, routes each group to direct verification or search based on confidence, and keeps search memos.
  - Training: 1,447 teacher trajectories, then decision-focused DPO on 794 pairs.
  - Results with Qwen3-8B: +2.88 Macro-F1 on VeriFastScore and +4.73 on out-of-distribution FaStFact-Bench, with about 80% fewer searches than the most efficient baseline.
  - It was compared against search-based pipelines, not single-pass verifiers.

  — [arXiv 2609.22223](https://arxiv.org/abs/2609.22223)
- DecomposeRL trains Qwen2.5-7B with RL to generate useful verification questions. It is evaluated on 11 claim-verification benchmarks against decomposition baselines and MiniCheck. [snippet-only] — [arXiv 2605.27858](https://arxiv.org/pdf/2605.27858)
- A multi-agent fact-checker (decomposition, query-generation and retrieval agents; FEVEROUS) reports through ablations that finer decomposition improves retrieval and verification. [snippet-only] — [arXiv 2506.17878](https://arxiv.org/pdf/2506.17878)
- EMULATE is a multi-agent atomic-claim veracity framework that emulates human fact-checker actions. [snippet-only] — [arXiv 2505.16576](https://arxiv.org/pdf/2505.16576)
- R3Check (ACM 2026) uses RL for iterative retrieval and structured reasoning in multi-hop fact-checking. A 7B model is reported to beat baselines and reasoning LLMs. [snippet-only] — [DOI 10.1145/3805712.3809601](https://doi.org/10.1145/3805712.3809601)
- VeriFastScore speeds up long-form factuality evaluation and is used as an agentic-verifier benchmark. — [arXiv 2505.16973](https://arxiv.org/pdf/2505.16973)
- Morphology tools plus LLMs: LingoLLM feeds analyser output into prompts for endangered languages. LLM Probe evaluates morphological agreement in Tigrinya. Neither is a tool-calling factuality verifier. — [arXiv 2402.18025](https://arxiv.org/html/2402.18025); [arXiv 2603.29517](https://arxiv.org/pdf/2603.29517)

### Inferences
- **Lead B: "Morpho-agentic verifier": a cascade where MorphEvalHeb is the cheap first pass and an LLM agent with Hebrew morphology tools handles uncertain cases and gives evidence.**
  - *Core idea:* MorphEvalHeb scores every pair. Pairs in the uncertain band, or flagged by the multi-label head, go to an agent. The agent can:
    - (a) align summary claims to source sentences (retrieval within the article, including multi-sentence evidence for multi-source claims);
    - (b) call a Hebrew morphological analyser/disambiguator (e.g., Dicta/YAP/Stanza-style tools) on aligned spans to compare lemma, binyan, gender/number, construct state and prefix clitics;
    - (c) call the claim-to-claim typer;
    - (d) emit an error type plus evidence span.
  - *Closest prior work:* EAVer's confidence routing (2609.22223), Agent-as-a-Judge (2410.10934), LingoLLM (2402.18025).
  - *Novelty:* This tackles three known weaknesses at once: no evidence spans, multi-source claims, and low single-error recall. The analyser makes "did the binyan or gender change?" a deterministic check rather than a neural guess. No published verifier uses morphological tools.
  - *Experiment:* On the 4,024-pair benchmark and the 265 real errors, compare:
    - MorphEvalHeb alone;
    - a single-pass LLM judge;
    - an agent without tools;
    - an agent with the analyser;
    - the cascade.

    Report recall at fixed FPR (especially single-error recall), span-level F1 against the injected spans (available for free from the pipeline), cost per 1k pairs, and the share of items escalated.
  - *Effort:* About 2-4 weeks of engineering. API costs are moderate if only about 10-20% of items escalate. No training is needed for v1. A v2 could DPO-train the agent on trajectories, as EAVer did.
  - *Risks:*
    - Hebrew analysers have their own errors (morphological ambiguity without niqqud), so tool errors may propagate.
    - Gains over a well-tuned single-pass judge may be small. EAVer did not compare against single-pass.
    - Strong LLMs may be weak in Hebrew (see the Romanian judge degradation).
  - *Crowdedness:* "agentic fact-checking with retrieval" is crowded in English open-domain work. A "document-grounded, morphology-tool verifier" is not.
- The cost story to tell is a cascade: a 363M encoder on everything plus an agent on a small fraction. The literature provides little factual-consistency-specific cost data, so a cost/accuracy Pareto curve would itself be a contribution.

### Gaps
- I found no head-to-head comparison of agentic verifiers against a strong fine-tuned single-pass verifier (MiniCheck/AlignScore-class) on summary consistency with cost.
- I could not verify DecomposeRL's or R3Check's numbers.

## Q3. Factual consistency inside agent pipelines: intermediate summaries, error propagation, agent hallucination benchmarks, and guardrails

### Takeaway
The 2026 literature is moving to trajectory-level hallucination evaluation, including error propagation measured by injecting faults. Agents compress tool outputs and context into summaries and memory, and those summaries are an unguarded failure point. A Hebrew "intermediate-summary guardrail" benchmark is a plausible, under-served niche. Its fit to the paper's core claim is weaker than Leads A, B or D.

### Cited Findings
- AgentProp-Bench has 2,000 tasks and 2,300 traces. Injected errors propagated to later stages at rates of 0.57-0.90 under ensemble judging. The authors found that substring-based evaluation of agent outputs is unreliable. [snippet-only] — [arXiv 2604.16706](https://arxiv.org/html/2604.16706v1)
- DeepHalluBench evaluates hallucination across full deep-research-agent trajectories. Its taxonomy includes trajectory-level error propagation. [snippet-only] — [arXiv 2601.22984](https://arxiv.org/html/2601.22984v2)
- Trajectory-level audits in multi-agent industrial workflows note that most benchmarks grade only final outputs. One example has a tool silently returning empty output that the agent carries forward. [snippet-only] — [arXiv 2605.24219](https://arxiv.org/pdf/2605.24219)
- A TechRxiv survey on tool-execution hallucination argues that tool outputs fed back into later steps compound errors. It lists trajectory benchmarks (ToolSandbox, TRAJECT-Bench, MIRAGE-Bench). [preprint, snippet-only] — [TechRxiv](https://www.techrxiv.org/doi/pdf/10.36227/techrxiv.177219979.94060974/v1)
- ReSum (arXiv Jun 2026) combines LLM reasoning with periodic summarization of context, trained with RL. This is an example of agent pipelines where intermediate summaries are first-class. [snippet-only] — [arXiv 2606.13316](https://arxiv.org/pdf/2606.13316)
- KEEPER (arXiv 2610.41482) learns "control-sufficient textual memory" for long-horizon agents, i.e., summarised memory as the agent state. [snippet-only] — [arXiv 2610.41482](https://arxiv.org/pdf/2610.41482)
- "Tool Receipts" proposes practical hallucination detection for agents by checking claims against tool-call receipts. [snippet-only] — [arXiv 2603.10060](https://arxiv.org/pdf/2603.10060)
- [2024 background] RAGTruth provides span-level hallucination labels for RAG outputs, including summarization. It is the standard English testbed used by RL4HS and HSP (below). — [RL4HS, arXiv 2510.02173](https://arxiv.org/html/2510.02173v1)

### Inferences
- **Lead C: "Morphological error propagation in Hebrew agent pipelines".**
  - *Core idea:* Build a small Hebrew agentic RAG pipeline (retrieve news, then summarize retrieved documents, then answer). Inject the existing 26-family morphological errors into the intermediate summary, mirroring AgentProp's injection method.
  - *Measures:* (a) the propagation rate per error family to the final answer; (b) whether MorphEvalHeb as a guardrail on intermediate summaries reduces final-answer errors; (c) the latency overhead.
  - *Closest prior work:* AgentProp-Bench (2604.16706), DeepHalluBench (2601.22984).
  - *Novelty:* This would be the first per-error-family propagation analysis. The hypothesis is that gender and binyan swaps change who did what to whom and propagate, while connective errors may not. It gives a downstream-utility argument for the metric.
  - *Effort:* About 2-3 weeks, mostly API inference. The injection pipeline already exists.
  - *Risks:* Scope creep. Reviewers may see it as a separate paper. The result may be "most morphological errors don't propagate", which still informs priority but weakens the guardrail story.
  - *Crowdedness:* Medium, since trajectory benchmarks are booming in English. It is novel for Hebrew and for error-type-conditioned propagation.

### Gaps
- I found no benchmark for factual consistency of agents' intermediate summaries in any non-English language.
- Most items here are 2026 preprints seen only as snippets, and their numbers need verification.

## Q4. RL for training the verifier itself: RL-trained judges, generative/reasoning verifiers, self-play adversarial error generation

### Takeaway
This is the hottest and most crowded area for English. The pattern is an SFT cold start, then GRPO with a binary-correctness reward, optionally with explanation-quality or span rewards. RL4HS (ICLR 2026), FaithLens and Hallucination Self-Play (HSP, Jul 2026) are the anchor papers. HSP is the exact template for "a generator learns to create errors the verifier misses". It is English-only, QA-seeded, and uses NER/string-match gating. Transplanting it to morphology-controlled Hebrew summary errors is the most novel and best-fitting lead found.

### Cited Findings
- **Hallucination Self-Play (HSP)** (Yang, Liang, Liu, Ding, Shou, Cheng, Chang; SFU, Microsoft, UIC; arXiv Jul 2026)
  - *Roles:* A detector and a generator start from the same base (Qwen2.5-7B / Llama-3.1-8B) and co-evolve.
  - *Detector training:* SFT cold start, then RLVR (GRPO) with a binary correctness reward.
  - *Generator training:* RLAIF with the frozen detector as reward. It is rewarded when the detector misses, but only if the sample passes gating checks: the ground-truth answer is absent (string match plus LLM alias check), or the response introduces entities absent from the context (NER). Refusals or evasive answers get -1.
  - *Results (RAGTruth F1):*
    - CoT detector: 70.1 (RLVR), then 72.9, 73.8 and 74.3 over three rounds, about GPT-4o with CoT (74.5).
    - No-CoT detector: 78.9 to 80.5 (Qwen).
  - *Ablation:* Without gating, the hallucination rate falls to 0% while reward hits 1.0. The generator hacks by producing faithful text. Gains diminish by round 3.
  - *Multilingual:* none.

  — [arXiv 2607.07993](https://arxiv.org/html/2607.07993v1)
- [2025] SPC: adversarial self-play between a "sneaky generator" of subtle reasoning errors and a critic, for math reasoning steps. — [arXiv 2504.19162](https://arxiv.org/pdf/2504.19162)
- Theory: generator-verifier-updater self-improvement loops are limited when generator and verifier share a model, because their noise levels converge. This argues for keeping the verifier architecturally distinct, e.g., an encoder verifier and a decoder generator. [snippet-only] — [arXiv 2512.02731](https://www.alphaxiv.org/abs/2512.02731)
- RL4HS ("Learning to Reason for Hallucination Span Detection", ICLR 2026) uses RL with span-level rewards plus CAPO to fix reward imbalance, evaluated on RAGTruth summarization, QA and data-to-text. It outperforms SFT and pretrained reasoning models. In the snippet, Qwen3-14B reaches summarization F1 35.8 against 32.9 for Qwen2.5-14B-Instruct. — [arXiv 2510.02173](https://arxiv.org/html/2510.02173v1); [ICLR 2026 proceedings](https://proceedings.iclr.cc/paper_files/paper/2026/file/5b0c1a9ce8c71654833210865a256161-Paper-Conference.pdf)
- FaithLens (8B; arXiv Dec 2025) detects faithfulness hallucinations with a binary label plus an explanation.
  - *Training:* LLM-synthesised data filtered for label correctness, explanation quality and diversity, then SFT, then rule-based RL rewarding both prediction correctness and explanation quality.
  - *Results:* reported to beat GPT-5.2 and o3 across 12 tasks.

  [abstract-only; per-benchmark numbers not verified] — [arXiv 2512.20182](https://arxiv.org/abs/2512.20182)
- A Qwen3.5-2B hallucination detector in remote sensing uses SFT then RL with rewards for format, decision accuracy, label consistency and conciseness. This shows the recipe spreading to new domains. [snippet-only] — [arXiv 2610.18369](https://arxiv.org/pdf/2610.18369)
- "Stop Rewarding Hallucinated Steps" (Feb 2026) uses faithfulness-aware step-level RL for small reasoning models. [title-only] — [arXiv 2602.05897](https://arxiv.org/pdf/2602.05897)
- Curated list of hallucination-detection papers. — [EdinburghNLP/awesome-hallucination-detection](https://github.com/EdinburghNLP/awesome-hallucination-detection)

### Inferences
- **Lead D (strongest): "Morphological Self-Play": an RL error generator that learns to produce Hebrew errors MorphEvalHeb misses, with linguistically verifiable gating.**
  - *Core idea:* Replace HSP's QA/NER gating with a *morphology oracle*. The generator, a Hebrew-capable LLM such as DictaLM 3.0, gets a faithful summary plus a target error family and rewrites it. A gated reward is given only if:
    - (a) the analyser confirms that exactly one intended feature changed (e.g., the binyan of one verb, the gender of one adjective) relative to the source-aligned claim;
    - (b) the edit is minimal (character or morpheme edit distance), which prevents "rewrite to faithful" and "wreck everything" hacks;
    - (c) MorphEvalHeb (frozen for that round) scores the result as faithful, i.e., a miss.

    The detector is then fine-tuned on the hard misses, as an encoder, so no RL is needed on its side. Repeat for N rounds.
  - *Closest prior work:* HSP (2607.07993), SPC (2504.19162), the self-play theory paper (2512.02731).
  - *Novelty:*
    - (i) Verifiable rewards come from a symbolic morphological analyser instead of heuristics. This answers HSP's own limitation of imperfect gating and makes "RLVR for error generation" literal.
    - (ii) The setting is summarization in a morphologically rich language.
    - (iii) The generator is a decoder and the detector an encoder, which addresses the shared-noise concern in 2512.02731.
    - (iv) It targets exactly the measured weakness, the roughly 12% single-subtle-error recall.
    - (v) Generator success rates per family over rounds become an interpretable "attack surface map".
  - *Experiment:* Report:
    - single-error recall at 5% FPR before and after each round;
    - recall on the 265 real LLM errors (the honest test, since self-play data could overfit to synthetic artefacts);
    - per-family generator success curves;
    - a hacking ablation without the analyser gate or edit-distance gate, mirroring HSP's ablation;
    - human validation of 200 generated errors for naturalness;
    - a baseline: an equal budget of non-RL rejection sampling (generate many, keep the ones the detector misses). Reviewers will ask whether RL beats best-of-N filtering.
  - *Effort:* Generator GRPO with LoRA on 7-8B takes about 4-8 GPUs for 2-4 days per round, 2-3 rounds. Detector re-fine-tuning (363M) takes hours. Analyser calls are CPU-bound but parallelisable.
  - *Risks:*
    - Analyser ambiguity without niqqud makes the gate noisy.
    - The generator may find "errors" that are actually meaning-preserving paraphrases (label noise), so human checks are needed.
    - Gains on real errors may be small if the real-error distribution differs from injected types.
    - Ethics: the generator produces hard-to-detect unfaithful Hebrew text, so a misuse statement is needed, as in HSP.
  - *Crowdedness:* Self-play for hallucination is new (HSP is from Jul 2026) but will fill fast in English. The morphology-verifiable version is open.
- **Lead E: "Generative Hebrew verifier with RL span rewards" (RL4HS/FaithLens-style).**
  - *Core idea:* Train a Hebrew LLM, e.g., DictaLM, with SFT then GRPO to output faithful/unfaithful, the error-family label and the offending span. The reward comes from the injection pipeline's gold labels and spans.
  - *Novelty:* Moderate. It would be the first Hebrew generative verifier with span evidence, fixing the "no evidence/span" weakness.
  - *Crowdedness:* The recipe itself is crowded in English (RL4HS, FaithLens, many 2026 variants).
  - *Risk:* It will likely not beat the 363M encoder on AUC (encoders are strong and cheap). Frame it instead as an explainer, or as the agent in Lead B, and report cost.
- **Lead E' (cheaper variant):** Distil spans into MorphEvalHeb itself by adding a token-classification head trained on the injected spans. No RL is needed. It is less novel, but it directly fixes a weakness and enables token-level rewards for Lead A (cf. BALTO/TIAO token credit).

### Gaps
- FaithLens and RL4HS per-benchmark numbers against MiniCheck were not verified in full text.
- I found no evidence of self-play or RL-based adversarial error generation in any non-English language.

## Q5. Adversarial or curriculum data generation targeting the single-subtle-error weakness, and what is most novel versus saturated for a Hebrew/morphology paper

### Takeaway
The best bet is Lead D (morphology-verifiable self-play), followed by Lead B (morphology-tool agentic cascade) and Lead A (morphology-aware reward with a linguistic-hacking audit). Generic English "train a reasoning verifier with GRPO" and "agentic fact-checking with web search" are saturated. Morphological verifiability is the differentiator that 2025-2026 work lacks.

### Cited Findings
- HSP's ablation shows the core danger of adversarial generation: without strong gating, the generator learns to emit faithful text, reaching 0% hallucination at reward 1.0. Gating quality is the bottleneck. — [arXiv 2607.07993](https://arxiv.org/html/2607.07993v1)
- HSP filters each round's hallucinations by the previous detector's difficulty, which is an implicit curriculum. Gains diminish by round 3 (+0.5 F1). — [arXiv 2607.07993](https://arxiv.org/html/2607.07993v1)
- Composite rewards and independent evaluation are now expected to show RL gains are not hacking. — [arXiv 2508.05618](https://arxiv.org/abs/2508.05618); [arXiv 2610.18415](https://arxiv.org/pdf/2610.18415)
- Low-resource LLM judges are less reliable (94% to 84% faithfulness agreement, English to Romanian), which motivates native, tool-grounded evaluation in Hebrew. — [arXiv 2610.00406](https://arxiv.org/pdf/2610.00406); multilingual judge recommendations — [arXiv 2607.02235](https://arxiv.org/pdf/2607.02235)

### Inferences
- **Lead F (cheap curriculum, non-RL baseline for D):**
  - *Core idea:* Use MorphEvalHeb's own scores to mine the injected single-error examples it scores most "faithful". Weight or oversample those per family, re-fine-tune, and iterate (hard-negative mining or a focal-style curriculum).
  - *Effort:* Days. It is low novelty but a necessary baseline. If Lead D cannot beat it on single-error recall and on the 265 real errors, the RL story fails.
- **Novelty ranking for this project (my judgement):**
  1. Lead D, morphology-verifiable self-play: high novelty, strong fit, medium-high cost.
  2. Lead B, analyser-tool agentic cascade with evidence spans: high novelty, strong fit to the evidence/multi-source weaknesses, medium cost, no training needed for v1.
  3. Lead A, MorphEvalHeb as a GRPO/DPO reward plus a "linguistic reward hacking" audit: medium-high novelty, and the hacking-via-morphology-avoidance angle is the hook. Medium cost.
  4. Lead C, error-family propagation in Hebrew agent pipelines: medium novelty, weaker fit, risk of scope creep.
  5. Lead E, Hebrew generative RL verifier: lower novelty (crowded recipe), but useful as an explainer component.
- **Saturated, so avoid as the headline:**
  - English GRPO-trained hallucination detectors (RL4HS, FaithLens, HSP, many follow-ups);
  - English agentic web-search fact-checking (EAVer, DecomposeRL, R3Check, EMULATE);
  - generic "FActScore as reward" long-form factuality RL (2508.05618 and its reproducibility critiques).
- **Interaction with existing pilots:** Lead A's hacking audit can reuse the activation-steering and representation-geometry tooling to check whether the RL policy shifts gender/binyan representations. Lead D's per-family attack-success curves pair naturally with the tokenizer-fragmentation pilot: are errors on heavily fragmented words easier to hide from the detector?
- **Feasibility ordering for an 8-page paper revision:** Lead F (baseline) plus a small Lead B pilot are doable in weeks. Lead D is a strong follow-up paper or a major-revision addition. Lead A is a separate paper.

### Gaps
- I found no empirical evidence on whether RL-generated adversarial errors improve detection of *real* LLM errors (as opposed to synthetic benchmarks). HSP evaluates on RAGTruth, which contains real hallucinations, but in English QA/RAG.
- Hebrew morphological analyser accuracy on unvocalised news text was not researched here; it is critical for Leads B and D.
- I found no information on whether Dicta-LM 3.0 RL tooling or checkpoints suit GRPO fine-tuning as a generator.
