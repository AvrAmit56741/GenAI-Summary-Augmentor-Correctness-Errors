# Agents and RL for Factual Consistency, Second Pass: Feasible Small-Compute Leads for MorphEvalHeb

Scope note: this pass used about 19 search and fetch calls (Dec 2026). I read three primary sources in full text: the multi-round post-editing paper (2501.11273), TrueBrief (2601.04212) and CHARM (2606.04435). I also read the Unsloth RL guide. Everything else comes from search snippets or abstracts and is marked [snippet-only].

Items marked [background, not re-fetched] are well-known pre-2024 papers cited from memory with stable arXiv IDs. Check them before citing in the paper.

Round-1 leads are referred to as R1-A to R1-F:

| Lead | Topic |
|---|---|
| R1-A | MorphEvalHeb as reward, plus a linguistic reward-hacking audit |
| R1-B | Analyser-tool agentic cascade |
| R1-C | Error-family propagation in Hebrew agent pipelines |
| R1-D | Morphological self-play |
| R1-E / E' | Generative RL verifier / span head |
| R1-F | Hard-negative curriculum |

Compute assumption: one consumer GPU (24 GB) or an Apple-silicon laptop, plus paid APIs.

## Q1. Verifier-guided generation without RL: best-of-N reranking, refine-with-feedback, post-hoc correction

### Takeaway
LLM post-editing driven by a critic, with span and type feedback, is the best-evidenced, cheapest and most project-aligned design. Telling the editor *where* the error is helps more than telling it *what type* the error is. Combining the two gives the most consistent summaries under human/GPT-4 evaluation.

MorphEvalHeb already produces gold spans and 20 error-family labels, so it can be the critic in a closed loop.

Faithfulness reranking (best-of-N) is an old idea (2023) with mixed results. It is a cheap baseline, not a headline.

### Cited Findings
- **Multi-round, chain-of-thought post-editing for unfaithful summaries** (arXiv Jan 2025) uses the same LLM as critic (1-5 Likert) and as editor, for up to 5 rounds.
  - *Editor prompts compared:* Editor, EditorSpan (find the inconsistent span, then edit), EditorType (find error types, then edit) and EditorSpan+Type.
  - *Models:* text-bison, gemini-pro, Mixtral 8x7B and Llama 3.3 70B.
  - *Results:*

    | Setting | Result |
    |---|---|
    | FRANK, EditorSpan, Llama 3.3 70B | QAFactEval 2.434 → 3.642 |
    | XSum, Mixtral | EditorSpan 2.707 vs plain Editor 2.549 vs EditorType 2.456 |
    | Human/GPT-4 eval of 292 summaries: consistent outputs | EditorSpan+Type 203; EditorSpan 191; EditorType 160 |

  - Most summaries stopped after about 4 rounds, with a reported ~50% improvement from the first to the last round.
  - Failure mode: the critic sometimes accepted an unfaithful summary.
  - Type information helped most for predicate, entity and out-of-article errors.

  — [arXiv 2501.11273](https://arxiv.org/html/2501.11273v1)
- **Critic quality bottleneck:** the Llama 3.3 70B critic reached Pearson 0.66 (CNN/DM) and 0.47 (XSum) with humans, against 0.65 and 0.31 for QAFactEval. Balanced accuracy was about 0.74-0.79. — [arXiv 2501.11273](https://arxiv.org/html/2501.11273v1)
- **FactCorrector** (ACL 2026) does post-hoc long-form correction using structured feedback from a critic model. It introduces VELI5, a benchmark of injected factual errors with ground-truth corrections, and reports better factual precision while preserving relevance. [snippet-only] — [arXiv 2601.11232](https://arxiv.org/abs/2601.11232); [ACL 2026.acl-long.2147](https://aclanthology.org/2026.acl-long.2147/)
- A June 2025 study of self-correcting LLM methods with external knowledge for news-summary hallucinations notes that post-hoc correction is under-studied for news compared with biographies and lists. [snippet-only] — [arXiv 2506.19607](https://arxiv.org/html/2506.19607v1)
- [background, not re-fetched]
  - RARR does research-and-revise attribution editing — [arXiv 2210.08726](https://arxiv.org/abs/2210.08726)
  - Zero-shot faithful factual error correction (Huang et al., ACL 2023) — [arXiv 2305.07982](https://arxiv.org/abs/2305.07982)
  - Self-Refine runs an iterative feedback-and-refine loop — [arXiv 2303.17651](https://arxiv.org/abs/2303.17651)
  - Cao et al. 2020 built a summary post-editing corrector — [arXiv 2010.08712](https://arxiv.org/abs/2010.08712)
- **Reranking:**
  - Wan et al. 2023 reranked beam candidates by a faithfulness metric. NLI accuracy did not reliably translate into better faithfulness after reranking. [background] — [arXiv 2303.03278](https://arxiv.org/pdf/2303.03278)
  - ConSUM (ACL Findings 2026) argues that source-only reranking overfits one metric and adds a cross-candidate consensus score. [snippet-only] — [ACL 2026.findings-acl.2071](https://aclanthology.org/2026.findings-acl.2071.pdf)
  - FADCO (preprint, not peer-reviewed) reports 5.8% fewer contradictions at a 0.69 ROUGE-1 cost. It warns that under beam collapse, reranking degenerates to greedy. [snippet-only] — [Preprints.org 202605.1381](https://www.preprints.org/manuscript/202605.1381/v1)
- **PrefixNLI** (Nov 2025) trains a prefix-level entailment model (MiniTruePrefixes) for controlled decoding. It reports +5.5 faithfulness points on abstractive summarization. [snippet-only] — [arXiv 2511.01359](https://arxiv.org/html/2511.01359v1)
- **Cost warning for verifier-based selection (math, not summarization):** when verification compute is counted, expensive verifiers can need up to 8x more compute to match self-consistency. A 363M encoder makes this concern almost vanish. [snippet-only] — [arXiv 2510.14913](https://arxiv.org/html/2510.14913v1)

### Inferences
- **Lead G (top feasibility pick): "Morphology-informed critique-and-revise loop", with MorphEvalHeb as critic and a Hebrew LLM as editor.**
  - *Core idea:* MorphEvalHeb scores the summary.
    - If it is flagged, pass the editor (a) the flagged span, (b) the predicted error family in Hebrew grammatical terms (e.g., "verb binyan changed from pa'al to nif'al: agent/patient may be inverted"), and (c) the aligned source sentence.
    - Ask for a minimal edit.
    - Re-score, and loop for at most 3 rounds.
  - *Ablation:* (1) no feedback, (2) binary flag only, (3) span only, (4) type only, (5) span+type. This mirrors 2501.11273's design, but here the span and type come from a calibrated encoder rather than the LLM itself. That removes the weak-critic failure mode the paper reports.
  - *Closest prior work:* 2501.11273, FactCorrector (2601.11232), RARR, Zero-shot FEC.
  - *Novelty:* medium-high. Critique-and-revise is crowded in English, but nothing I found uses (i) a *non-LLM encoder* critic with an error-family taxonomy, (ii) morphology-grounded feedback, or (iii) Hebrew.
  - *Key measurable hypothesis:* morphological-family feedback helps on agreement, binyan and construct-state errors, where the LLM must know *which feature* to change. Plain span feedback is enough for entity and number errors. This is the Hebrew analogue of 2501.11273's finding that type information helps predicate errors.
  - *Small-compute experiment:*
    - Use the existing injected minimal pairs. The gold original summary is the free correction target, which works like VELI5's gold corrections.
    - Metrics:
      - exact-restore rate (edit returns the gold faithful summary or a morphologically equivalent one);
      - over-edit rate (edit distance beyond the span);
      - MorphEvalHeb post-score;
      - independent LLM-judge score;
      - per-family success.
    - Editors: DictaLM-3.0-1.7B locally (fits a laptop) and one API model.
    - Also run on the 265 real errors, where there is no gold target, using a human audit of about 100 items.
  - *Effort:* about 1-2 weeks. No training. API cost scales with flagged items only.
  - *Risks:*
    - Goodharting the critic: the editor learns to rephrase so the encoder passes. Mitigate with an independent judge and an edit-distance cap.
    - Low encoder recall (about 12% single-error recall at 5% FPR) bounds how many errors get fixed. Report that bound explicitly.
    - The 1.7B editor may lack Hebrew grammatical meta-knowledge. Test whether a Hebrew grammatical explanation helps more than a bare label.
  - *Overlap:* new. Round 1 had no generation-side, non-RL lead. It pairs with R1-E' (span head), because the loop needs token spans at inference on real summaries, where no gold spans exist.
- **Lead G' (cheap baseline): best-of-N with MorphEvalHeb reranking for DictaLM/Qwen3/Gemma summaries.**
  - Sample N in {1, 4, 8, 16}. Pick by MorphEvalHeb, by MorphEvalHeb plus a coverage term, and by ConSUM-style consensus.
  - Evaluate with an independent judge.
  - The interesting output is a **"Goodhart curve"**: the encoder score keeps rising with N while the independent-judge faithfulness plateaus or falls.
  - Effort: days. It is also the required non-RL baseline for R1-A and Lead H. If best-of-16 matches DPO, the RL story weakens.

### Gaps
- I found no 2024-2026 paper using a small fine-tuned classifier as the critic in a revise loop with error-type feedback. Its absence is from limited search.
- I did not read FactCorrector's full text, so its numbers and the VELI5 construction are unverified.
- I found no non-English post-editing study for summarization.

## Q2. Small-scale RL that fits one GPU: GRPO/DPO with LoRA on 1-2B models

### Takeaway
At 1-2B scale, **offline DPO on injected-error preference pairs** is the proven, cheap recipe. TrueBrief does exactly this for small Qwen2.5 models with LoRA r=16. Gains are modest (0.5B faithfulness 0.64 → 0.66), and they shrink as models get larger.

GRPO with LoRA on about 1.5B models fits in single-GPU memory (Unsloth claims about 5 GB for ≤1.5B). Practitioners report it needs 300-1000+ steps before reward rises. One paper found that vanilla full-token GRPO under LoRA gave no meaningful gain at 1.5B. GRPO is therefore feasible but riskier than DPO.

Length/faithfulness confounding is the dominant pitfall. Shorter summaries look more faithful.

### Cited Findings
- **TrueBrief** (arXiv Dec 2025/Jan 2026) trains small models for faithful summarization.
  - *Models:* Qwen2.5 at 0.5B, 1.5B and 3B (plus one 7B run).
  - *Preference data:*
    - Chosen: the reference summary.
    - Rejected: versions with injected hallucinations.
      - Intrinsic: spaCy NER entities swapped by an LLM.
      - Extrinsic: Llama-3.1-8B paraphrases one sentence up to the whole summary, adding unsupported content.
  - *DPO settings:* β=0.5, LoRA r=16 on all projection layers, dropout 0.05, lr 1e-4, effective batch 4, 10 epochs, cosine schedule. Hardware: 8×A10G (23 GB each).
  - *Results:* 0.5B faithfulness 0.64 → 0.66. The 7B DPO reached faithfulness 0.71 and a balanced score of 0.86.
  - *Pitfalls reported:*
    - Uncontrolled injection makes DPO learn style instead of faithfulness.
    - Multiple rejected responses per chosen response did not help ("less is more").
    - Gains shrink with model size.
    - Faithfulness is negatively correlated with length, so the authors added a completeness-balanced metric.

  — [arXiv 2601.04212](https://arxiv.org/html/2601.04212v1)
- TrueBrief's self-detection classifier (built on the model's activations) reached F1 0.81 at 0.5B but 0.56 at 3B. On RAGTruth the best variant reached F1 about 0.45, against 0.67 for RAG-HAT. Internal-activation detectors at small scale are weak, compared with a dedicated encoder. — [arXiv 2601.04212](https://arxiv.org/html/2601.04212v1)
- **Unsloth RL guide:**
  - GRPO for models ≤1.5B "just 5GB VRAM".
  - QLoRA rule of thumb: VRAM ≈ parameter count in GB.
  - Examples use 8 generations per prompt (try 16).
  - Wait at least 300 steps for reward to rise, sometimes 1000+ (12+ hours).
  - About 500 prompts is advised.
  - Use ≥1.5B instruction-tuned models.
  - RL fails if the correct behaviour has near-zero probability.
  - Use a rubric of smaller verifiable rewards rather than one all-or-nothing reward.
  - Custom reward functions are supported.

  — [Unsloth RL guide](https://unsloth.ai/docs/get-started/reinforcement-learning-rl-guide)
- "RL for LLM Reasoning Under Memory Constraints": LoRA-based GRPO variants raised Qwen2-1.5B SVAMP accuracy from 46% to above 70% on a single 40 GB GPU. A full-token GRPO baseline under LoRA did not give meaningful gains. [snippet-only] — [arXiv 2504.20834](https://arxiv.org/html/2504.20834v1)
- RSAT used per-step NLI faithfulness scores as a GRPO reward for small table-reasoning models on a single H100. It reports that GRPO time is dominated by candidate generation and scoring. [snippet-only] — [arXiv 2605.00199](https://arxiv.org/pdf/2605.00199)
- Dialogue summarization: GRPO with a principle reward enforcing factual consistency and structure, on Qwen2.5-3B/7B, compared against ROUGE/BERTScore rewards. [snippet-only] — [arXiv 2604.17188](https://arxiv.org/pdf/2604.17188)
- A single metric used directly as a scalar RL reward can make training unstable. Aggregating several weak metrics is proposed instead. [snippet-only] — [arXiv 2605.26840](https://arxiv.org/pdf/2605.26840.pdf)
- Hybrid-DPO (4.5B model) found that DPO trained on such signals "reinforces stylistic fluency at the expense of factual NLI entailment probability". [snippet-only] — [arXiv 2605.04539](https://arxiv.org/html/2605.04539)
- On-policy (iterative) DPO with a trained binary hallucination classifier labelling samples works for vision-language models. This is the online-DPO-with-classifier-reward recipe, outside summarization. [snippet-only] — [arXiv 2512.00706](https://arxiv.org/html/2512.00706v1)
- **Sentence and span granularity:**
  - Span-level faithfulness labels for LLM summaries were used with unlikelihood training, which beat gradient ascent and task-vector negation. This is supervised, not RL. [snippet-only] — [arXiv 2510.09915](https://arxiv.org/html/2510.09915v1)
  - The LESSON dataset gives sentence-level consistency labels. Its authors argue NLI struggles on LLM hallucinations. [snippet-only] — [EMNLP Findings 2024.findings-emnlp.648](https://aclanthology.org/2024.findings-emnlp.648.pdf)
- [background, not re-fetched] TRL provides `DPOTrainer`, `OnlineDPOTrainer` (with a judge or reward model scoring on-policy samples) and `GRPOTrainer`, which accepts arbitrary Python reward functions. — [TRL Online DPO docs](https://huggingface.co/docs/trl/main/en/online_dpo_trainer); [TRL GRPO docs](https://huggingface.co/docs/trl/main/en/grpo_trainer)

### Inferences
- **Lead H (feasible version of R1-A): "Minimal-pair DPO plus a span-unlikelihood baseline on DictaLM-3.0-1.7B, single GPU".**
  - *Core idea:* MorphEvalHeb's injection pipeline already produces exactly TrueBrief's preference data, but morphologically controlled. The chosen faithful summary and the rejected one differ by one morphological edit with a gold span. This fixes TrueBrief's main pitfall: uncontrolled injections teach style.
  - *Variants:*
    - (a) offline DPO on minimal pairs;
    - (b) span-masked DPO / unlikelihood restricted to the gold span tokens (cf. 2510.09915). Because pairs are minimal, the DPO gradient is already concentrated on differing tokens, which is a testable claim;
    - (c) a cheap on-policy round: sample 4 summaries per article from the DPO policy, score them with MorphEvalHeb plus a length/coverage term, build best-vs-worst pairs, and DPO again (TRL `OnlineDPOTrainer`, or manual iterative DPO).
  - *Closest prior work:* TrueBrief (2601.04212), NAACL 2025 faithfulness DPO (round 1), 2510.09915.
  - *Novelty:* medium. DPO-for-faithfulness exists. Morphologically minimal pairs as preference data, a per-family "which errors does DPO unlearn" analysis, and a Hebrew setting are new.
  - *Experiment:*
    - QLoRA r=16, β around 0.1-0.5, 1-3 epochs on about 5-20k pairs. Feasible on one 24 GB GPU for 1.7B. Apple MLX also works for DPO at this size but is slower.
    - Evaluate generation faithfulness with an independent LLM judge plus MorphEvalHeb, and the per-family error rate in generated summaries (detected by the family head plus a human audit sample).
    - Track length, copy rate and morphological distribution shift (R1-A's hacking diagnostics).
    - Compare against best-of-N (Lead G') at matched inference cost.
  - *Effort:* about 1-2 weeks, with a few GPU-hours per run.
  - *Risks:*
    - Gains are small at 1.7B (TrueBrief saw +0.02 at 0.5B).
    - Synthetic-pair DPO may not transfer to the generator's *natural* errors. Report on natural generations, not on injected test pairs.
    - Policy may collapse towards extractive copying.
  - *Overlap:* the scaled-down, concrete version of R1-A. R1-A estimated 7-8B on an A100. This targets 1.7B on a consumer GPU.
- **Lead H' (GRPO only if H works):** GRPO via Unsloth on DictaLM-1.7B (Qwen3 architecture, which Unsloth/vLLM support), with 8 generations per prompt and about 500-1,000 Hebrew articles.
  - *Composite reward:* P(faithful) from MorphEvalHeb, minus a family-head penalty, plus a coverage term (e.g., source-salient-entity recall), plus a length band.
  - *Sentence-level variant:* score each summary sentence separately with MorphEvalHeb and use the *minimum* (worst-claim) as reward, or as per-sentence advantages. This is a cheap "process reward" with no PRM training.
  - *Budget:* expect 300-1000 steps, about 12+ hours on one GPU.
  - *Risks:* the LoRA-GRPO no-gain result at 1.5B (2504.20834), and reward hacking via length.

### Gaps
- I found no published recipe for GRPO with an encoder-classifier faithfulness reward on a ≤2B summarizer. Hyperparameters must be found empirically.
- I found no evidence that DictaLM-3.0 checkpoints have been fine-tuned with TRL/Unsloth RL. Architecture compatibility (Qwen3) is inferred, not confirmed.
- I found no token-level/process reward-model study specific to summarization faithfulness. Round-1 snippets (BALTO, TIAO) remain unverified.

## Q3. Multi-agent verification: debate, juries, role-specialized checkers vs a single judge

### Takeaway
There is evidence that **panels of diverse small judges beat one large judge at about 7-8x lower cost** (PoLL, 2024). Debate for summary faithfulness (MADISSE, 2025) reports gains over single- and multi-LLM baselines and adds an "ambiguous" label.

I found no direct 2025-2026 evidence that *role-specialized* checkers (entity / number / morphology agents) beat one generalist judge on summary consistency, with cost. This is an open, cheap experiment, and MorphEvalHeb's 20 families give a natural role split.

### Cited Findings
- **PoLL** (Cohere, 2024): a panel of 3 smaller models from different families (Command R, Claude 3 Haiku, GPT-3.5) outperformed a single GPT-4 judge across 3 judge settings and 6 datasets. It shows less intra-model bias and is 7-8x cheaper. Panel selection was left to future work. — [arXiv 2404.18796](https://arxiv.org/abs/2404.18796v2)
- **MADISSE** (Feb 2025): multi-agent debate in which agents get *assigned initial stances* (faithful/unfaithful) and debate in rounds. It is reported to beat single-LLM and multi-LLM setups on summary faithfulness and introduces an "ambiguous" category. [snippet-only] — [arXiv 2502.08514](https://arxiv.org/html/2502.08514v2)
- **MSumBench** (2025, English+Chinese) uses multi-agent debate to *assist human annotators* on summary faithfulness, not to replace them. [snippet-only] — [arXiv 2506.00549](https://ar5iv.labs.arxiv.org/html/2506.00549)
- **MAD-Fact** (Oct 2025) uses Clerk/Jury/Judge modules for long-form factuality and argues that single-model verification is a limitation. [snippet-only] — [arXiv 2510.22967](https://arxiv.org/html/2510.22967v1)
- **Adaptive debate for judges** (Oct 2025) adds stability detection to stop debate rounds early. It argues that debate beats static ensembles only under certain assumptions. [snippet-only] — [arXiv 2510.12697](https://arxiv.org/pdf/2510.12697v1)
- **MAJ-EVAL** (Jul 2025) builds persona-based evaluator agents for general NLG. [snippet-only] — [arXiv 2507.21028](https://arxiv.org/pdf/2507.21028v1)
- **DEBATE** (2024; Commander/Scorer/Critic) reported SOTA on summarization-consistency meta-evaluation. [snippet-only] — [arXiv 2405.09935](https://arxiv.org/html/2405.09935v1)
- Round-1 context: LLM-judge faithfulness agreement dropped from 94% (English) to 84% (Romanian), so lower-resource-language judges are less reliable. — [arXiv 2610.00406](https://arxiv.org/pdf/2610.00406)

### Inferences
- **Lead I: "Specialist jury vs generalist judge vs encoder" for Hebrew consistency, a cost-accuracy Pareto study.**
  - *Core idea:* Run four kinds of evaluator and compare them.
    - (1) A single API judge.
    - (2) A PoLL-style jury of 3 cheap judges from different families. Hebrew-capable candidates: DictaLM-3.0 locally, a Gemma-3 model, and one cheap API model.
    - (3) Role-specialized agents, each prompted with a checklist for a family group:
      - an entity/number agent;
      - a morphology agent covering gender/number agreement, binyan, tense and construct state;
      - a discourse/connective agent.

      An aggregator ORs the flags or votes on them.
    - (4) MADISSE-style stance debate, run only on items the encoder marks uncertain.
  - *Measures:* single-error recall at fixed FPR, per-family recall, span accuracy against gold spans, and $ per 1k pairs.
  - *Closest prior work:* PoLL, MADISSE, DEBATE.
  - *Novelty:* medium-high. The specialist-versus-generalist question is untested for summary consistency in my search, and Hebrew judges are unstudied. The taxonomy-to-role mapping is natural and reusable.
  - *Hypothesis:* the specialist morphology agent improves recall specifically on the families where the encoder is weakest (single subtle errors), at about 3x the tokens of a single judge.
  - *Effort:* about 1 week. API only, about 4,024 pairs times a few judges. Cache prompts.
  - *Risks:* Hebrew grammatical competence of cheap judges may be poor. Debate can amplify confident errors. Specialists raise false positives (an OR-aggregation FPR blow-up), so calibrate the aggregator on a dev split.
  - *Overlap:* complements R1-B, which is a single tool-using agent. Lead I is a no-tools, multi-agent alternative and a natural baseline for R1-B. If combined, the morphology specialist calls the analyser.

### Gaps
- I found no head-to-head paper on role-specialized checkers versus a single judge for summary factual consistency with cost data.
- MADISSE's and MAD-Fact's numbers were not verified in full text.
- I found no multi-agent judge study in Hebrew or Semitic languages.

## Q4. Agent pipelines that summarize intermediate content in non-English languages: benchmarks, guardrails, and measuring propagation

### Takeaway
2026 work now measures **stage-level verification** in agentic RAG. CHARM wraps each stage with a small cross-encoder NLI checker (DeBERTa-v3-base) and reports 82.1% error-propagation reduction, against 18.5% for an output-only detector. It adds about 215 ms per stage and makes no extra LLM calls.

This is direct precedent for a cheap encoder as an in-the-loop guardrail. It is English-only and uses synthetic cascade injections.

For non-English work, encoder detectors are reported strongest across languages (PsiloQA, 14 languages), and Turkish encoder detectors of 135-305M params give good efficiency/accuracy. Hebrew is not covered.

### Cited Findings
- **CHARM** (Jun 2026, single author, preprint):
  - *Components:*
    - Stage-Level Fact Verifier: cross-encoder/nli-deberta-v3-base, entailment threshold 0.72, checks each intermediate output against the retrieved evidence.
    - Cross-stage drift tracker: mpnet embeddings, threshold 0.18.
    - Confidence-propagation monitor.
    - Weighted trigger: 0.4/0.4/0.2, threshold 0.55, which halts or remediates.
  - *Data:* HotpotQA, MuSiQue and 2WikiMultiHopQA with injected cascades, plus 200 synthetic adversarial trajectories.
  - *Results:*

    | Metric | Value |
    |---|---|
    | Cascade detection | 89.4% |
    | FPR | 5.3% |
    | Error-propagation reduction (CHARM) | 82.1% |
    | Error-propagation reduction (SelfCheckGPT, output-only) | 18.5% |
    | Mean cascade depth at detection | 2.1 |
    | Overhead | about 215 ms ± 18 per stage |

  - *Limitations:*
    - injection-based evaluation;
    - a natural pilot of only 50 trajectories (38 flagged);
    - per-dataset thresholds;
    - English only;
    - embedding-proximal distractors cut detection by about 7 points.
  - It also reports that self-review of the final answer reinforces cascades.

  — [arXiv 2606.04435](https://arxiv.org/html/2606.04435)
- **DeepHalluBench** (Jan 2026) traces which intermediate hallucinations in deep-research agents cause final failures. No tested agent was robustly reliable. [snippet-only] — [arXiv 2601.22984](https://arxiv.org/pdf/2601.22984)
- **PsiloQA** (Oct 2025): multilingual span-level hallucination detection across 14 languages. Fine-tuned encoders (e.g., mmBERT-base) gave the strongest performance across languages, beating uncertainty methods and LLM tagging. [snippet-only] — [arXiv 2510.04849](https://arxiv.org/html/2510.04849v1)
- **Turk-LettuceDetect** (Sep 2025): Turkish RAG hallucination detectors (Turkish ModernBERT, TurkEmbed4STS, EuroBERT; 135M-305M) trained on machine-translated RAGTruth (17,790 instances). Reports a favourable efficiency/accuracy trade-off. This is the closest morphologically-rich-language precedent for an encoder guardrail. [snippet-only] — [arXiv 2509.17671](https://arxiv.org/html/2509.17671)
- Other benchmarks:
  - Bi'an: an EN/ZH RAG hallucination benchmark with lightweight judges [snippet-only] — [arXiv 2502.19209](https://arxiv.org/pdf/2502.19209)
  - HalluSearch (Mu-SHROOM, 14 languages): retrieval-based checking is weaker for languages with little online coverage [snippet-only] — [arXiv 2504.10168](https://arxiv.org/pdf/2504.10168)
  - NyayaVerifyBench: 1,800 agent-output scenarios in EN/HI/ZH/ES, inside the Tool Receipts paper [snippet-only] — [arXiv 2603.10060](https://arxiv.org/pdf/2603.10060)

### Inferences
- **Lead J (feasible version of R1-C): "MorphEvalHeb as a CHARM-style stage gate in a Hebrew RAG→summarize→answer pipeline".**
  - *Core idea:* Replace CHARM's English NLI checker with MorphEvalHeb on the *intermediate summary* stage of a small Hebrew pipeline:
    - retrieve Hebrew news articles;
    - DictaLM/Qwen3 summarizes each article;
    - an answerer LLM answers questions from the summaries.

    Inject the existing morphological errors into the intermediate summaries (the pipeline already exists).
  - *Measure:*
    - (a) per-family propagation probability to the final answer, with CHARM's edge-weight estimator reused;
    - (b) error-propagation reduction when the gate triggers re-summarization (or Lead G's revise loop) on flagged summaries;
    - (c) gate latency per stage and FPR on clean trajectories;
    - (d) a baseline comparison with mmBERT/multilingual NLI as the gate, to show what Hebrew-native morphology awareness adds.
  - *Closest prior work:* CHARM (2606.04435), AgentProp-Bench and DeepHalluBench (round 1), Turk-LettuceDetect.
  - *Novelty:* medium-high. It would be the first non-English stage-level guardrail and the first error-*family*-conditioned propagation analysis.
  - *Small-compute design:*
    - 200-500 Hebrew questions over about 100 articles.
    - The answerer can be an API model.
    - The 363M gate runs on a laptop.
  - *Effort:* about 2 weeks.
  - *Risks:*
    - The result may be that morphology errors rarely change answers (low propagation). That is still informative, but it weakens the guardrail claim.
    - QA construction cost: use an LLM to generate questions targeting injected facts, which ties to Q5.
  - *Overlap:* this is R1-C made concrete, with a citable 2026 template (CHARM) and a cost argument. It is not a new idea relative to round 1.

### Gaps
- I found no Hebrew or Semitic agentic-RAG hallucination benchmark.
- CHARM is a single-author preprint with injection-heavy evaluation, so its numbers should be treated as indicative.
- I found no study of whether intermediate-summary verification *by type* changes downstream outcomes.

## Q5. LLM agents for building data: realistic error generation, span annotation, benchmark audits (label noise)

### Takeaway
The best-evidenced, cheapest lead here is an **LLM-ensemble label audit**.

Nahum et al. (EMNLP 2025) re-labelled four TRUE factual-consistency datasets with an LLM ensemble. They estimated 6-21% label errors, found that most high-confidence (>95%) disagreements were human mistakes, and showed that correcting labels can shift reported scores by up to 15%.

For error generation, the field contrasts *realistic* LLM errors (TrueTeacher-style natural outputs) with *controllable* LLM-injected subtle errors (PrefixNLI's GPT-4 data). MorphEvalHeb's rule-plus-LLM injection sits on the controllable side. An agentic "realism" check is the missing piece.

### Cited Findings
- **"Are LLMs Better than Reported?"** (Nahum et al., EMNLP 2025): an LLM-ensemble re-labelling of 4 binary factual-consistency datasets from TRUE.
  - Estimated label errors: 6%-21%.
  - Flag precision rises with confidence. Above 95% confidence, most flags were human errors.
  - Correcting labels raised reported model scores by up to 15%.
  - Framed as a cheaper alternative to expert re-annotation.

  — [ACL 2025.emnlp-main.1360](https://aclanthology.org/2025.emnlp-main.1360); [arXiv 2410.18889](https://arxiv.org/abs/2410.18889)
- An LLM judge found likely label errors in SemEval-2016 stance data, with error rates up to 22.7% in one category. [snippet-only] — [arXiv 2502.13297](https://export.arxiv.org/pdf/2502.13297)
- **Trivia+** (ACL 2026) is a RAG hallucination benchmark with four sets of realistic label noise. *Sample-dependent* label noise hurts detector training significantly more than random noise. [snippet-only] — [ACL 2026.acl-long.680](https://aclanthology.org/2026.acl-long.680.pdf)
- Hallucination-detection benchmarks may underestimate LLM performance; the paper proposes LLM-first, human-adjudicated assessment. [snippet-only, title-level] — [arXiv 2605.08462](https://arxiv.org/pdf/2605.08462)
- **Realistic vs controlled errors:**
  - TrueTeacher labels real model summaries with an LLM, producing 1.4M examples. [background] — [arXiv 2305.11171](https://arxiv.org/html/2305.11171v3)
  - PrefixNLI pairs TrueTeacher (realistic distribution) with GPT-4-generated fine-grained subtle hallucinations (controllable coverage). [snippet-only] — [arXiv 2511.01359](https://arxiv.org/pdf/2511.01359)
  - Llama-3-8B fine-tuned on large LLM-generated feedback with error types and reasoning beat training on smaller human-annotated data when tested on human test sets (Dec 2024). [snippet-only] — [arXiv 2412.10689](https://arxiv.org/html/2412.10689v1)
- AuthenHallu (Oct 2025) is a hallucination benchmark built entirely from authentic LLM-human interactions. HaluCheck injects controllable perturbations and supports root-turn tracing. [snippet-only] — [arXiv 2510.10539](https://arxiv.org/html/2510.10539); [arXiv 2605.11330](https://arxiv.org/html/2605.11330v1)

### Inferences
- **Lead K (cheapest high-value pick): "Agentic audit of MorphEvalHeb's minimal pairs and the 265 real errors".**
  - *Core idea:* Apply Nahum et al.'s recipe to MorphEvalHeb's 4,024 pairs plus the real-error set.
    - A jury of 3 Hebrew-capable LLMs re-labels each pair as faithful, unfaithful or ambiguous.
    - It also checks whether the injected edit actually changes meaning (some morphological edits can be meaning-preserving, e.g., agreement errors that are ungrammatical but recoverable).
    - It verifies that the gold span covers the edit.
    - High-confidence disagreements go to the authors for adjudication.
  - *Outputs:* an estimated label-noise rate per error family; a cleaned test set; and re-scored results for all metrics (encoder, LLM judges), checking whether metric rankings change.
  - *Closest prior work:* Nahum et al. 2025; Trivia+ (noise effects).
  - *Novelty:* medium. The audit method exists, but it has not been applied to synthetic minimal-pair benchmarks or to Hebrew. The per-family "meaning-preserving injection" rate is new and directly answers the reviewer worry that "some injected errors aren't really errors".
  - *Effort:* about 3-5 days. API cost is small: about 4k pairs × 3 judges.
  - *Risks:*
    - LLM judges are weaker in Hebrew, so the jury may flag correct labels.
    - Keep humans as final adjudicators and report flag precision.
    - Per the user's rules, no severity ranking: the audit reports noise rates, not severities.
  - *Overlap:* new. Round 1 had no data-quality or agentic-annotation lead.
- **Lead L: "Realism critic for injected errors" (agentic generation, non-RL counterpart to R1-D).**
  - *Core idea:* An LLM agent generates candidate morphological errors for a target family. A Hebrew analyser (or MorphEvalHeb's family head) verifies that the family is correct. A second LLM acts as a "realism critic", rating whether a real LLM summarizer would plausibly produce the error, calibrated against the 265 real errors.
  - Keep only errors that pass all three checks and are missed by the current encoder.
  - This is rejection sampling with agents, which is the budget baseline R1-D needs. It can also produce RAG-style QA for Lead J.
  - *Novelty:* medium. *Effort:* about 1 week. *Risk:* the realism critic has no ground truth beyond the 265 real errors.
  - *Overlap:* the non-RL baseline for R1-D. It overlaps R1-F (hard-negative mining) but adds generation.

### Gaps
- I found no paper that runs an LLM label-noise audit on a *synthetic* error-injection benchmark.
- I found no head-to-head study isolating LLM-realistic versus rule-based perturbations for detector training under identical conditions (2024-2025).

## Q6. Bandits / active learning and cascades with abstention: which summaries to send to expensive judges or humans

### Takeaway
There is a mature, citable toolkit:
- **Cascaded Selective Evaluation** (Trust or Escalate, ICLR 2025 oral) gives a provable human-agreement guarantee by escalating from a cheap judge to a strong judge only when confidence is low, and abstaining otherwise. Calibration uses a small human set.
- **Prediction-powered inference** (PPI) gives unbiased metric estimates from about 100 human labels plus thousands of judge labels.
- **Cost-optimal active evaluation** chooses per item between a weak and a strong rater under a budget.

No one has used a small *encoder* as the first tier of such a guaranteed cascade for factual consistency, and no one has done it in Hebrew. Bandit-specific judge-routing work did not surface.

### Cited Findings
- **Trust or Escalate** (Jung, Brahman, Choi; ICLR 2025):
  - It estimates the confidence that humans would agree with a judge, using "Simulated Annotators" for calibration.
  - It calibrates thresholds with fixed-sequence testing on a small set, so that agreement with humans is at least 1-α on non-abstained items.
  - It cascades from a weaker, cheaper judge (Mistral-7B) to a stronger one (GPT-3.5/GPT-4) only when confidence is low.
  - Reported metrics are coverage and guaranteed agreement, tested on summarization and chatbot preference data.

  — [arXiv 2407.18370](https://arxiv.org/abs/2407.18370); [ICLR 2025 oral](https://iclr.cc/virtual/2025/oral/31838)
- **Cascaded LMs for human-AI decision-making** (2025) defer to a larger model or abstain to a human, with online threshold updates from feedback. [snippet-only] — [arXiv 2506.11887](https://arxiv.org/html/2506.11887v3)
- **Cost-optimal active evaluation** (Google DeepMind, 2025) chooses per item whether to query a strong or a weak rater under a total budget. [snippet-only] — [arXiv 2506.07949](https://arxiv.org/pdf/2506.07949v1)
- **Active evaluation with LLM judges** treats test-set labelling as estimation, using unbiased reduced-variance estimators (Farquhar et al.). [snippet-only] — [arXiv 2603.21840](https://arxiv.org/html/2603.21840)
- **"How many human reviews?"** (2026) gives sample-size formulas when an LLM rater is available. [snippet-only] — [arXiv 2605.16354](https://arxiv.org/pdf/2605.16354)
- **Metric Match** (2026) selects items for human annotation so that judge-human agreement estimates are accurate. [snippet-only] — [arXiv 2606.15029](https://arxiv.org/pdf/2606.15029)
- **PPI for LLM judges:**
  - PRECISE (AAAI) is unbiased for any tuning weight and needs about 100 human-labelled queries plus about 10k unlabelled examples. [snippet-only] — [arXiv 2601.18777](https://arxiv.org/html/2601.18777); [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/41427)
  - Chen et al. (2026) benchmark PPI against Rogan-Gladen-style corrections, with code at github.com/yiqunchen/debias-llm-as-a-judge. [snippet-only] — [arXiv 2601.05420](https://arxiv.org/html/2601.05420v1)
  - Filtered PPI reports judge-human pairwise agreement of about 68%. [snippet-only] — [arXiv 2602.10464](https://arxiv.org/pdf/2602.10464)
- LARA uses an LLM's relevance probabilities to choose which items humans annotate, and calibrates the LLM. It beats alternatives under almost any budget on TREC. [snippet-only] — [arXiv 2411.06877](https://arxiv.org/html/2411.06877v4)

### Inferences
- **Lead M: "Guaranteed three-tier cascade: MorphEvalHeb → API LLM judge → human, with risk control".**
  - *Core idea:* Make the cascade in R1-B *statistically guaranteed* and cost-measured.
    - Tier 1 is the 363M encoder with a calibrated confidence: P(faithful) margin, or a conformal score.
    - Tier 2 is an LLM judge, or the Lead I jury.
    - Tier 3 is human abstention.
    - Calibrate each tier's trust threshold with Trust-or-Escalate's fixed-sequence testing on a small human/gold split. The injected pairs provide free gold labels, but the guarantee must be validated on the real-error set.
  - *Report:* coverage per tier, guaranteed error rate α, and $ per 1k summaries.
  - *Companion:* use PPI to estimate each generator's (DictaLM, Qwen3, Gemma, Ministral) true hallucination rate from encoder labels on all outputs plus about 100-200 human labels, with CIs. This gives cheap, unbiased model comparisons for the paper.
  - *Closest prior work:* Trust or Escalate (2407.18370), PRECISE/PPI (2601.18777), cost-optimal active evaluation (2506.07949).
  - *Novelty:* medium-high. Encoder-first guaranteed cascades for factual consistency appear unexplored in my search, and Hebrew is new. PPI-based per-generator hallucination rates are a practical evaluation contribution.
  - *Effort:* about 1 week. CPU/laptop plus modest API. The statistics are a few hundred lines of code.
  - *Risks:*
    - The guarantee requires exchangeability between calibration and test data. Synthetic-to-real shift breaks it, so calibrate on real outputs.
    - The encoder's low single-error recall means many errors are confidently mislabelled faithful. The cascade will show low coverage at strict α, which is honest but unflattering.
  - *Overlap:* the formal, cost-guaranteed version of R1-B's cascade. Round 1 had the cascade idea but no abstention guarantee or PPI.
- Bandit variant (optional): treat the choice of judge per error family as a contextual bandit, with the context being the encoder's family-head output. This is lower priority: I found no 2025-2026 bandit-judge precedent, and the fixed-threshold cascade is simpler and certifiable.

### Gaps
- I found no bandit-based judge-routing paper for factual consistency in this pass; one more targeted search may find one.
- Trust or Escalate's exact coverage numbers on summarization were not extracted.
- I found no conformal or risk-controlled cascade that uses an encoder (non-LLM) first tier for consistency.
- **Feasibility ranking across the new leads (my judgement, small compute):**

  | Rank | Lead | Effort | Novelty | Training |
  |---|---|---|---|---|
  | 1 | K: agentic label audit | days | medium | none |
  | 2 | M: guaranteed cascade + PPI generator rates | ~1 week | medium-high | none |
  | 3 | G: morphology-feedback revise loop (+ G' best-of-N) | 1-2 weeks | medium-high | none |
  | 4 | I: specialist jury vs generalist judge | ~1 week | API only | none |
  | 5 | H: minimal-pair DPO on DictaLM-1.7B | 1-2 weeks | single GPU | yes |
  | 6 | J: CHARM-style Hebrew stage gate | ~2 weeks | — | — |
  | 7 | H' / L: GRPO; realism-critic generation | — | — | — |

  - K and M are paper-strengthening additions to the current submission.
  - G, I and H form a coherent follow-up: "using a morphology-aware verifier to improve Hebrew generation".
  - H' and L are only worth doing if H, or R1-D, is pursued.
