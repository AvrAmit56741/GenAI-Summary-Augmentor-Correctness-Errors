# How the nrt_chatbot post-training knowledge base maps onto MorphEvalHeb, and what it is missing

Scope and provenance conventions used throughout:
- **[DOC]** = stated in `/Users/amit.avraham/PycharmProjects/nrt_explorer/nrt_chatbot/docs/post_training/` (abbreviated `PT/` below). The docs carry their own verification markers, kept here as **tested here** (run on the M5 Pro 48 GB Mac), **installed, not run**, **read in full**, **abstract only**, **secondary**, **untested sample**. The only training ever executed in that project is a 60-step Qwen3-4B QLoRA smoke test (`PT/02`), plus one later QLoRA triage fine-tune analysed in `PT/reports/Grounded QA fine tuning practice.md`.
- **[MEH]** = stated in the MorphEvalHeb repo (paper `paper/overleaf/latex/acl_latex.tex`, `docs/research_leads/README.md`, `docs/research_leads/activation_steering_pilot/README.md`).
- **[EXT]** = found externally in this session (arXiv / ACL Anthology); "snippet" means only the search result or abstract was seen, "fetched" means the page was opened.
- No error-family ranking is proposed anywhere in this note (project rule: all error types are equal).
- Docs inventory read: README + files 01–18 (3,919 lines), 2 reports, 10 research notes (3,864 lines). The docs were written for a local English domain-QA/triage chatbot on Qwen3-4B; a grep for Hebrew / DictaLM / summarization / NLI / AlignScore / MiniCheck / morphology finds only two incidental mentions (Hebrew as one forgetting probe in `PT/12`; DictaLM 3.0 1.7B as one row of a small-model table in `PT/17`) and one secondary-marked TrueBrief mention in a research note.

---

## Q1. What do the post-training docs say, file by file?

### Takeaway
The knowledge base is a carefully audited, decoder-only, Qwen3-4B-on-MLX playbook: retrieval first, QLoRA SFT for behaviour, DPO only for style/edge behaviour, GRPO only with code-verifiable rewards, steering only for detection, measured forgetting/quantization losses, and strong evaluation statistics. Its most transferable intellectual content for MorphEvalHeb is not the hyperparameters but three lessons: (i) fine-tuned models learn surface cues of synthetic data instead of content (the "adapter learned layouts, not evidence" report), (ii) evaluation must be paired, clustered and sized, and (iii) preference/RL stages drift and reward-hack unless both-sided gates and negative terms exist.

### Cited Findings
**README (conclusions 1–19, verification status)**
- Order of work: prompt → RAG → SFT (QLoRA) → DPO → GRPO; each step kept only if it beats the previous by more than the paired-difference interval; CPT is not a step. Unsloth (MLX backend, AGPL-headed files) is the training framework, `mlx-lm` (MIT) for SFT fallback/quantization/serving; "No Ollama, no cloud" [DOC] — [PT/README.md](/Users/amit.avraham/PycharmProjects/nrt_explorer/nrt_chatbot/docs/post_training/README.md)
- Fifth-pass audit corrected ~60 claims; everything except the smoke test is "untested sample" or "installed, not run"; "Still unverified" list includes: no study of LoRA on 4B with 300–3,000 rows, no DPO minimum pair count, no GRPO time/memory on Apple Silicon, no steering/ReFT result on quantized models [DOC] — same

**01 Methods overview** — method × data × what-it-changes table; decision guide ("model misreads domain words → SFT with paraphrased definitions, not LoRA-CPT"; "correct but wrong style → DPO"; "checkable multi-step → GRPO"). RAFT (arXiv 2403.10131, read in full): gains are vs Llama-2-7B baselines and uneven (PubMed 73.30 vs 71.6; HotpotQA 35.28 vs 4.41 but below GPT-3.5+RAG 41.5); oracle-free rows keep the true answer (memorisation, not refusal). Independent small-model RAFT results: ALoFTRAG 2501.11929 (+3.0 answer, +8.3 citation acc.), Deußer et al. 2609.30009 (+0.04–0.07; few-shot prompt tied on Qwen2.5-7B; adapter did not transfer corpora), Finetune-RAG 2505.10792 (76.97 → 98.18 %), Yoran et al. 2310.01558 ("1,000 examples suffice") [DOC] — [PT/01](/Users/amit.avraham/PycharmProjects/nrt_explorer/nrt_chatbot/docs/post_training/01_methods_overview.md)

**02 SFT/LoRA/QLoRA** — recommended start: r 16, alpha 32, all 7 projections, dropout 0, LR sweep 5e-5/1e-4/2e-4, 1–3 epochs, effective batch 8 (≤16), weight decay 0.01 set explicitly (MLX default 0.001), answer-only loss. **Tested here**: Unsloth 2026.12.6 MLX, Qwen3-4B 4-bit, 60 steps/60 s, peak 3.4 GB; val loss 0.84 (step 45) → 0.88 (step 60) = overfitting. `mlx_lm.lora` defaults differ (LR 1e-5, rank 8, scale 20, last 16 layers). Merging into 4-bit base re-quantizes (fused ≠ evaluated model). Riemer et al. 2512.22337 (read in full): LoRA SFT on 1,000 rows/task lost 15.4 general-benchmark points on Qwen2.5. Sources: LoRA Without Regret (Thinking Machines), Biderman et al. 2405.09673, QLoRA 2305.14314 [DOC] — [PT/02](/Users/amit.avraham/PycharmProjects/nrt_explorer/nrt_chatbot/docs/post_training/02_sft_lora.md)

**03 Continued pretraining** — "Use LoRA for instruction finetuning, not continued pretraining" (Biderman: code CPT 20B tokens, HumanEval full 0.263 vs LoRA r16 0.162); Ovadia et al. 2312.05934 (RAG beats fine-tuning; paraphrase count drives fact learning); Pletenev et al. 2502.14502 (MMLU 0.677 → 0.615 after 10 facts; refusals vanish). Unsloth CPT settings kept for reference only: add `embed_tokens`+`lm_head`, embedding LR 2–10× lower (5e-6) — vendor guidance, untested [DOC] — [PT/03](/Users/amit.avraham/PycharmProjects/nrt_explorer/nrt_chatbot/docs/post_training/03_continued_pretraining.md)

**04 Training data (QA pairs)** — 10-step pipeline (generate → validate by re-answering from chunk → optional judge → dedupe → split by fact → hard negatives from bge-m3). ALoFTRAG ablation: removing the 0–10 quality-score filter *raised* accuracy (78.7 vs 78.0; citation 82.9 vs 77.7). ChatQA 2401.10225: ~1.5k unanswerable turns on 7k dialogues best (77.25), 2.5k worse (75.87); human-written unanswerable rows beat synthetic. Gekhman et al. 2405.05904: relabelling unknown-fact rows "I don't know" raised accuracy 43.0 → 61.8. synthetic-data-kit's judge does not see the source [DOC] — [PT/04](/Users/amit.avraham/PycharmProjects/nrt_explorer/nrt_chatbot/docs/post_training/04_training_data_qa_pairs.md)

**05 Evaluation** — 150–250 items to detect 10 points; paired differences; cluster SEs by source (up to 3× naive; Miller 2411.00640). Ragas claim-level faithfulness best judge agreement (0.95 vs 0.78/0.70, 2309.15217); rationale-before-score raised judge–human correlation 0.567 → 0.843 (HF cookbook); Cohen's kappa; judge both orders; same-family judge independence untested; RAGChecker best metric 0.62 vs human–human 0.70. Ground-GRPO 2506.15522: report correctness/citation/refusal separately [DOC] — [PT/05](/Users/amit.avraham/PycharmProjects/nrt_explorer/nrt_chatbot/docs/post_training/05_evaluation.md)

**06 DPO/PPO/GRPO** — DPO β 0.1, LR 1e-6 (paper/TRL) or ~1e-5 for adapters; installed `MLXDPOConfig` inherits 2e-4 → set explicitly. Failure modes: suppression not learning; **likelihood displacement** (Razin et al. 2410.08847: training Llama-3-8B to refuse lowered refusal 74.4 → 33.4 % from near-identical pairs — "never build a pair that differs in one number only"); length exploitation (Park et al. 2403.19159); weak DPO/GRPO deltas rounded away on 4-bit merge. GRPO: installed defaults `num_generations` 8, `max_completion_length` 256, loss `dapo`, β 0; Ground-GRPO (Qwen3-4B/8B, read in full): SFT→DPO→GRPO best, distil-before-GRPO beats reverse by ~15 %, **GRPO −9.7 % on short-form answers**, +4.2 % long-form, removing wrong-citation penalty collapsed grounded-refusal F1 67.96 → 22.78. Reward rubric of small verifiable rewards; reward must require expected content, not only forbid wrong content. Only MLX GRPO speed figure: ~0.02 steps/s on Qwen3-0.6B (secondary) [DOC] — [PT/06](/Users/amit.avraham/PycharmProjects/nrt_explorer/nrt_chatbot/docs/post_training/06_rl_dpo_ppo_grpo.md)

**07 Activation engineering** — AxBench 2501.17148 (read in full): steering score prompt 0.894, LoReFT 0.741, SFT 0.676, LoRA 0.615, diff-of-means 0.239, SAE 0.165; but for *detection* diff-of-means AUROC 0.942 ≈ linear probe 0.940. SteeringSafety 2509.13450 (side effects up to 76 %), FaithSteer-BENCH 2603.18329, Tan et al. 2407.12404 (brittle), persona vectors 2507.21509 (steering during fine-tuning preserves capability better). Verdict: detection/monitoring and data screening only. Sample code reads `hidden_states[LAYER+1]`, PyTorch on MPS; `repeng`/`pyreft` are PyTorch; MLX vectors would need manual porting [DOC] — [PT/07](/Users/amit.avraham/PycharmProjects/nrt_explorer/nrt_chatbot/docs/post_training/07_activation_engineering.md)

**08, 14, 15 Agents/tools/skills** — Qwen3 Hermes-style tool calls; one training row per assistant turn (rendered-template mismatch otherwise); ~10 % "no tool applies" rows (Hammer 2410.04587, APIGen 2406.18518); Agent Distillation (Kang et al. 2505.17612): 0.5B–3B students on ~2k filtered teacher transcripts; "Small Models Struggle to Learn from Strong Reasoners" 2502.12143: long traces hurt ≤3B, 1:4 long:short best at 3B; reasoning before JSON (JSONSchemaBench 2501.10868 vs "Let Me Speak Freely" 2408.02442); agent-RL training stacks need CUDA; pass^k reporting [DOC] — [PT/08](/Users/amit.avraham/PycharmProjects/nrt_explorer/nrt_chatbot/docs/post_training/08_agents.md), [PT/14](/Users/amit.avraham/PycharmProjects/nrt_explorer/nrt_chatbot/docs/post_training/14_agent_training_and_data_structures.md), [PT/15](/Users/amit.avraham/PycharmProjects/nrt_explorer/nrt_chatbot/docs/post_training/15_tools_and_skills.md)

**09 Quantization** — from mlx-lm BENCHMARKS.md (Qwen3-4B-Instruct-2507, MMLU-Pro, M4 Max): bf16 64.05; 8-bit −0.20; 6-bit −0.52; 4-bit g32 −2.59; 4-bit −3.33 (30B loses 1.91 at 4-bit). bitsandbytes NF4 not on MPS; MLX formats are the only trainable+servable quantized formats on Apple silicon; DWQ/AWQ/GPTQ/dynamic in `mlx_lm` installed, not run; QAT MLX constraints (plain LoRA, dropout 0) [DOC] — [PT/09](/Users/amit.avraham/PycharmProjects/nrt_explorer/nrt_chatbot/docs/post_training/09_quantization.md)

**10 Frameworks** — Unsloth MLX: SFT tested; DPO/ORPO/KTO/CPO-SimPO/GRPO/QAT/GKD distillation installed, not run; TRL+PEFT on MPS runs without bitsandbytes (speed unmeasured); torchtune stopped 2025-07-15; AutoTrain unmaintained; licence caution (26/27 MLX backend files AGPL-3.0) [DOC] — [PT/10](/Users/amit.avraham/PycharmProjects/nrt_explorer/nrt_chatbot/docs/post_training/10_frameworks.md)

**11 Data formats/templates** — TRL row schemas per method; `SFTConfig` default `max_length` 1024 truncates; Qwen3 empty-think-block rule; split by fact (group split), dedupe before split, split first-generate after, distractors can leak; SemHash threshold by inspection [DOC] — [PT/11](/Users/amit.avraham/PycharmProjects/nrt_explorer/nrt_chatbot/docs/post_training/11_data_formats_and_templates.md)

**12 Overfitting/forgetting** — strongest measured mitigation: replay of raw general text at ~1× task data (Riemer: ~3× less forgetting; + KL 0.001 → 2.0 points; KL 0.1 blocks learning); forgetting grows with rank and duration (Biderman); chat-row replay at 5–20 % unsupported; general-ability check must be several hundred items, paired. "Other languages (Hebrew)" listed as a forgettable ability [DOC] — [PT/12](/Users/amit.avraham/PycharmProjects/nrt_explorer/nrt_chatbot/docs/post_training/12_overfitting_and_forgetting.md)

**13 Biases** — data biases (generator style, low variety, topic imbalance, shortcut learning, position, always-answerable), inference biases, judge biases (position, verbosity, self-preference; Ye et al. 2410.02736), preference/reward biases (length: R-DPO; reward hacking; substitution), agent biases; Wei et al. 2308.03958 synthetic anti-sycophancy data with a filter; pre-training checklist [DOC] — [PT/13](/Users/amit.avraham/PycharmProjects/nrt_explorer/nrt_chatbot/docs/post_training/13_biases.md)

**16 LoRA variants** — variants within 1–2 % of tuned LoRA (2602.04998, abstract); order: baseline r16/α32 → LR sweep → r32 → DoRA → LoRA+ → QAT; PiSSA/LoftQ/EVA/CorDA are PEFT-only (PyTorch) [DOC] — [PT/16](/Users/amit.avraham/PycharmProjects/nrt_explorer/nrt_chatbot/docs/post_training/16_lora_variants.md)

**17 Small models** — failure patterns (fact blending, template lock-in, quantization loss larger at small size; 4-bit NF4 raised Qwen3-1.7B missed tool calls 6.0 → 17.3 %, abstract only); full fine-tuning viable under ~500M; replay 1×; constrained decoding absent in `mlx_lm.server`; newer small models table includes **DictaLM 3.0 1.7B (Hebrew, built on Qwen3-1.7B; secondary)** [DOC] — [PT/17](/Users/amit.avraham/PycharmProjects/nrt_explorer/nrt_chatbot/docs/post_training/17_small_models.md)

**18 Refusal/robustness** — benign fine-tuning erodes safety (Qi et al. 2023; higher LR and smaller batch worse; epochs not); shallow alignment (first tokens); Meta-SecAlign DPO on Qwen3-4B (100 % → 1.0 % static ASR; 96 % under adaptive attack); scope SFT failed on Qwen3-4B (OffTopicEval: 59.57 → 2.91 %); contrast rows ≈1 per 10 refusal rows; refusal is a single activation direction (Arditi et al.) [DOC] — [PT/18](/Users/amit.avraham/PycharmProjects/nrt_explorer/nrt_chatbot/docs/post_training/18_refusal_and_attack_robustness.md)

**Report: "The adapter learned layouts, not evidence"** (Grounded QA fine-tuning practice) — a QLoRA triage fine-tune scored 97–100 % on trained layouts but over-refused 0.2 % → 7.8 % on an unseen layout and invented numbers; cause = eight surface shortcuts in synthetic construction (refusal rows shorter, fixed field names, 2–4 answer templates, refusal rows never paired with answerable twins, fixed large perturbation offsets). Literature: CRaFT 2410.06913 (static conflict), Zhou et al. 2509.01476 (negative-only refusal training over-refused 17.1 % vs 0.0 % mixed), Sufficient Context 2411.06037 (fine-tuning on gold answers raised hallucination 59.4 → 68.6 %), PAFT 2502.12859, ProMoT 2211.00635, Trust-Align 2409.11242 (DPO beat SFT 26/27; self-generated negatives beat critic-written by 1.29–4.12), FalseQA 2307.02394 (256 minimal pairs with true-premise twins), Ashok & May 2410.13098 (125 human rows ≈ order of magnitude more synthetic), LLM2LLM 2403.15042 (augment from originals, not generated rows), LIMA (choose checkpoints by generation, not val loss). Prescription: fix scorers → factorial held-out grid → baselines → move rules to code → rebuild data around minimal contrast pairs/near-misses → DPO with two-sided gate → GRPO with negative term [DOC] — [PT/reports/Grounded QA fine tuning practice.md](/Users/amit.avraham/PycharmProjects/nrt_explorer/nrt_chatbot/docs/post_training/reports/Grounded%20QA%20fine%20tuning%20practice.md)

**Report: "Retrieval carries facts; tuning teaches reading"** (LLM agent post-training review) — seven plan-changing audit findings (test-set power, forgetting/replay, fused ≠ evaluated, 4-bit cost, template mismatch for tool turns, scope SFT failure, RAFT misdescription); per-file corrections; "what remains unverified" [DOC] — [PT/reports/LLM agent post training review.md](/Users/amit.avraham/PycharmProjects/nrt_explorer/nrt_chatbot/docs/post_training/reports/LLM%20agent%20post%20training%20review.md)

**Research notes** (10 files; primary/abstract/secondary/local labels [P]/[A]/[S]/[L]) — six audit notes behind the review report; four notes behind the grounded-QA report: abstention/false-premise (Ground-GRPO reward: +0.5 EM, +0.5 correct citation, **−0.5 wrong citation**, format gate; GRACE 2601.04525 on Qwen3-4B: lr 2e-6, group 8, 400 steps, evidence-extraction step; F-DPO 2601.03027 abstract: Qwen3-8B hallucination 0.424 → 0.084; AbstentionBench 2506.09038: reasoning fine-tuning degrades abstention 24 %; **TrueBrief 2601.04212 marked [S]**), synthetic targets/distillation (Distilling step-by-step 2305.02301; Fine-tune-CoT 2212.10071: 27.6 % of answer-matched kept samples still had wrong rationale; subliminal learning 2507.14805 needs shared initialisation; generator 8B vs 70B gap small 2506.12158), format robustness, alert-triage practice [DOC] — [PT/research_notes/](/Users/amit.avraham/PycharmProjects/nrt_explorer/nrt_chatbot/docs/post_training/research_notes)

### Inferences
- The docs' strongest epistemic habit — separating "measured here", "measured elsewhere", and "inferred" — matches MorphEvalHeb's own pilot-reporting style; the content is decoder-generation-centric and English/QA-centric.
- The grounded-QA report's diagnosis is structurally the same failure MorphEvalHeb's paper admits in Limitations (synthetic-trained classifier near-perfect in-distribution, weak on real/subtle errors): see Q2.

### Gaps
- The docs contain no measurement on any encoder classifier, any Hebrew model, any summarization task, or any non-English data. Most numbers outside the smoke test are from other models (Llama-2/3, Qwen2.5) and GPU stacks.

---

## Q2. For each method, what is the concrete MorphEvalHeb use: (a) post-train a Hebrew summarizer to make fewer morphological errors, (b) post-train the verifier/judge, (c) study how post-training creates/removes these errors?

### Takeaway
The docs' richest direct mapping is to (b), via their shortcut-learning diagnosis: MorphEvalHeb's verifier reaches AUC 0.992 on its benchmark but flags only 9.1 % of 265 real LLM errors and only 12 % of single minimally-edited summaries at 5 % FAR [MEH], which is the "learned layouts, not evidence" pattern [DOC]; minimal contrast pairs, near-miss negatives, held-out-factor grids and human-written test rows are the transferable fixes. For (a), the usable path is SFT → DPO on morphology-minimal preference pairs (with the docs' likelihood-displacement warning taken seriously), optionally GRPO with the verifier as a reward under a negative-term/overoptimization guard. For (c), the docs supply the knobs (rank, LR, replay, quantization, steering-for-detection) but MorphEvalHeb must run the experiments itself.

### Cited Findings
Project facts used for mapping:
- Verifier: NeoDictaBERT (363M) sequence-pair classifier, article+summary ≤4,096 tokens, LR 2e-5, AdamW, 1 epoch, eff. batch 16, trained on 18,238 pairs on an RTX 6000 Ada (~3 h); multi-label detector BCE with per-family positive weighting; claim-to-claim micro-F1 0.787 [MEH] — [paper](/Users/amit.avraham/PycharmProjects/GenAI-Summary-Augmentor-Correctness-Errors/paper/overleaf/latex/acl_latex.tex)
- Limitations: verifier flags 9.1 % of 265 real Gemini-identified errors; 12 % [8, 19] single-word-edit detection at 5 % FAR vs 100 % for multi-error versions; negatives combine a median of seven families; labels from construction, no human labels [MEH] — same
- Diagnosis/repair pilots: DoLa flipped cases 1–2 but worsened case 8; error-family steering vectors on DictaLM-3.0-1.7B layer 24 causally induce gender errors (p=0.0021 geometry; f2m 6/10 flips) and the opposite vector repairs 75 % vs 55 % baseline at ×4, with discourse side effects (m2f 40 % unrelated changes at ×4 vs 5 % baseline) [MEH] — [research_leads README](/Users/amit.avraham/PycharmProjects/GenAI-Summary-Augmentor-Correctness-Errors/docs/research_leads/README.md), [activation_steering_pilot](/Users/amit.avraham/PycharmProjects/GenAI-Summary-Augmentor-Correctness-Errors/docs/research_leads/activation_steering_pilot/README.md)

Method-by-method mapping (doc content → use):

| Method (doc) | (a) Summarizer | (b) Verifier / judge | (c) Study of post-training effects |
|---|---|---|---|
| SFT / LoRA / QLoRA (02, 16) | LoRA-SFT DictaLM-3.0-1.7B or Qwen3-4B on faithful MAFAT gold/edited summaries; use answer-only loss (article in prompt ≫ summary), group split by article (already the paper's rule) | Encoder verifier is full fine-tuning, not LoRA; doc settings don't apply. A *generative* Hebrew judge (LoRA on DictaLM/Qwen3 producing verdict+family+evidence span) is a new option | Measure morphological error rate before/after SFT using MorphEvalHeb as the instrument; rank and LR are the doc's forgetting knobs (Biderman; Riemer) |
| CPT (03) | Doc says no LoRA-CPT on small corpora; for Hebrew this is already done upstream (DictaLM 3.0 was continued-pretrained on Hebrew) | — | Compare Qwen3-1.7B vs DictaLM-3.0-1.7B (same base, + Hebrew CPT) on the same articles: a natural "does Hebrew CPT remove morphology errors" experiment |
| Data pipeline (04, 11, 13, grounded-QA report) | Teacher-written, verifier-checked summaries for SFT (distillation) | **Primary transfer**: minimal pairs (faithful ↔ single-edit corrupted, same article, same split), near-miss negatives, "true-premise twins", break length/position/Jaccard-diversity cues, held-out families/sources/generators; human-written test set; dedupe across splits | Shortcut audit: hypothesis-only / summary-only baseline on the training set to measure artifact leakage |
| Evaluation stats (05) | 150–250 paired items, clustered SE by article | Already uses article-clustered bootstrap + Holm; add kappa vs human labels when they exist | Paired before/after error counts per family on fixed article set |
| DPO / ORPO / KTO (06) | DPO with chosen = faithful summary, rejected = same summary with one injected morphological edit — but Razin et al. warns that near-identical pairs cause likelihood displacement; use self-generated real errors (Trust-Align) and monitor `logps/chosen` | DPO/GRPO-trained generative judge possible; KTO fits single labelled outputs (faithful/unfaithful) | Does DPO on English preference data (as DictaLM 2.0 did) change Hebrew morphological error rates? |
| GRPO (06) | Reward = MorphEvalHeb P(faithful) + length/coverage term; doc rules: rubric of small rewards, require content (coverage) not only forbid errors, negative term per detected error | RL-trained span detector (see Q4) | Reward hacking against an encoder reward is itself a study object (extractive copying would maximize P(faithful)) |
| Activation engineering / ReFT (07) | Doc: steering loses to prompting for control; project pilot shows +15–25 pt repair with side effects — consistent with doc's warnings | Doc's supported use: diff-of-means *detection* (AUROC 0.942 on AxBench) → a cheap internal-state error detector beside the verifier | Steering vectors as measurement of how post-training moves the error direction (e.g., cosine of family vector before/after SFT) |
| Quantization (09, 17) | Serve 6/8-bit, not 4-bit, for a Hebrew summarizer; measure per-family error rates per precision | Encoder verifier is small; no need | Quantization × morphology error rate is an unstudied, cheap experiment (see Q4 Marchisio) |
| Synthetic data / distillation (04, notes) | Distill a frontier model's Hebrew summaries into a 1.7B–4B model, filtered by MorphEvalHeb + LLM judge | TrueTeacher-style labelling of *real* summaries (paper already cites TrueTeacher) instead of only injected ones | — |
| Abstention / faithfulness training (grounded-QA notes) | Ground-GRPO's lesson: penalty term for unsupported content is essential (67.96 → 22.78 without it) | Paper's selective prediction (±0.1 band → 0.25 % to human) is the abstention analogue | — |
| Forgetting (12) | Replay raw Hebrew text ~1× when SFT-ing; check general Hebrew ability | Not relevant to the encoder (single task) | Hebrew is listed as a forgettable ability in the docs: test whether English-domain fine-tuning of a multilingual model raises Hebrew morphology errors |
| Biases (13) | Length bias in DPO (shorter summaries drop content) | Judge biases relevant to the LLM-judge baselines (G-Eval, FineSurE) | — |
| Agents/tools (08, 14, 15) | Low relevance; paper's future-work mentions summaries inside agent pipelines | — | — |
| Refusal/robustness (18) | Low relevance; general fact: benign fine-tuning shifts behaviour, measure at every checkpoint | — | — |

Supporting doc findings for the (b) mapping:
- Readers trained on SQuAD 2.0 decide answerability from lexical overlap; a distractor sentence flips ~20 % of answerable questions [DOC citing Tran et al. 2302.00094] — [PT/reports/Grounded QA…](/Users/amit.avraham/PycharmProjects/nrt_explorer/nrt_chatbot/docs/post_training/reports/Grounded%20QA%20fine%20tuning%20practice.md)
- Every unanswerable row should be one half of a minimal pair in the same split, with a near-miss of equal length replacing the removed evidence (Trust-Align, GRACE, ChatQA) [DOC] — same
- Augment from original items, not generated rows (LLM2LLM 18.32 vs 23.75) [DOC] — same

### Inferences
- MorphEvalHeb's negatives carry likely shortcuts analogous to the triage dataset's: multi-family density (median 7 families), Jaccard-diversity filter thresholds, back-translation/paraphrase as the *only* faithful-rewrite sources (a "rewritten-by-GPT" style cue could correlate with label in either direction), doubled numbers as the only number rule. The 12 % single-edit result is consistent with the classifier keying on edit density. A single-edit minimal-pair training slice is the most direct test.
- Because likelihood displacement is triggered by chosen/rejected pairs that are near-identical *in representation*, a morphological minimal pair (one binyan or gender letter) is exactly the risky case for summarizer DPO; the grounded-QA report's rule ("minimal pairs in SFT inputs, not as DPO pairs differing in one token") applies, unless a token-level DPO variant is used (Q4).
- The project's diagnosis-before-repair principle [MEH] aligns with the docs' "move what code can decide into code, train only measured residual behaviours" [DOC].

### Gaps
- No doc source measures any of these on an encoder verifier or on Hebrew; all transfers above are by analogy.

---

## Q3. Which recommendations and measured settings transfer directly (same Mac, Unsloth/MLX/TRL), and which do not?

### Takeaway
Transfer cleanly: evaluation statistics, data-hygiene rules, DPO/GRPO failure-mode guards, quantization-precision guidance for decoder summarizers, and the activation-steering verdict. Do not transfer: the Unsloth-MLX training path for the verifier (encoder, PyTorch, trained on CUDA), MLX-based steering/hooks (project uses HF transformers on MPS), Qwen3-4B-specific template/thinking rules for DictaLM pilots unless checked, and any numeric hyperparameter as "measured" for Hebrew.

### Cited Findings
- Training run measured on the Mac only for Qwen3-4B 4-bit MLX SFT (60 s, 3.4 GB); everything else installed-not-run [DOC] — [PT/02](/Users/amit.avraham/PycharmProjects/nrt_explorer/nrt_chatbot/docs/post_training/02_sft_lora.md), [PT/10](/Users/amit.avraham/PycharmProjects/nrt_explorer/nrt_chatbot/docs/post_training/10_frameworks.md)
- `repeng`/`pyreft` are PyTorch; MPS untested; vectors found in PyTorch must be re-applied by hand in MLX [DOC] — [PT/07](/Users/amit.avraham/PycharmProjects/nrt_explorer/nrt_chatbot/docs/post_training/07_activation_engineering.md)
- bitsandbytes not on MPS; quantized PyTorch training on MPS only via Quanto; PiSSA/LoftQ/EVA/CorDA PEFT-only [DOC] — [PT/09](/Users/amit.avraham/PycharmProjects/nrt_explorer/nrt_chatbot/docs/post_training/09_quantization.md), [PT/16](/Users/amit.avraham/PycharmProjects/nrt_explorer/nrt_chatbot/docs/post_training/16_lora_variants.md)
- Agent-RL training stacks (ART, NeMo Gym training) need CUDA; MLX GRPO unmeasured [DOC] — [PT/08](/Users/amit.avraham/PycharmProjects/nrt_explorer/nrt_chatbot/docs/post_training/08_agents.md)
- MorphEvalHeb runs its pilots on Apple-silicon MPS with HF transformers (no ollama), and trained the verifier on a single RTX 6000 Ada [MEH] — paper §Implementation; project memory note
- DictaLM 3.0 1.7B is built on Qwen3-1.7B [EXT fetched abstract] — [arXiv 2602.02104](https://arxiv.org/abs/2602.02104)

| Item | Transfer? | Why |
|---|---|---|
| Paired differences, clustered SE, 150–250 items for 10-pt effects, judge kappa/both orders (05) | Yes, directly | Statistics are task-agnostic; paper already does article-clustered bootstrap |
| Group split by fact/article, split-first-generate-after, cross-split dedupe (11) | Yes | Paper already splits by article before augmentation |
| Shortcut/minimal-pair/near-miss dataset design (grounded-QA report) | Yes, by analogy | Same failure pattern; mechanics differ (summaries, not records) |
| LoRA r16/α32/all-linear/LR sweep (02, 16) | Partly: for decoder summarizer SFT on DictaLM/Qwen3 | Not for the 363M encoder (full FT, 2e-5 already) |
| Unsloth MLX trainers (SFT/DPO/GRPO) | Only if the summarizer is trained in MLX; inference: not for encoder classification | Project pilots use PyTorch hooks; MLX weights would need conversion for causal tracing/steering |
| TRL + PEFT on MPS | Yes for small-scale DPO/KTO/SFT on 1.7B in bf16 | Matches project stack; speed unmeasured in docs |
| `mlx_lm` 6/8-bit vs 4-bit measured losses (09) | Directionally; numbers are English MMLU-Pro | Hebrew likely worse (see Q4, Marchisio) |
| DPO β 0.1, LR ~1e-5 adapters, `logps/chosen` watch, explicit LR on MLX (06) | Yes as starting values | Pair-design warning matters more for minimal pairs |
| GRPO defaults (8 gens, dapo, β 0) and reward-rubric rules (06) | Yes as starting values; wall-clock on Mac unknown | 4,096-token Hebrew articles make rollouts expensive (inference) |
| Qwen3 template/thinking rules (02, 11) | Only for Qwen3 pilots; check DictaLM chat template separately | DictaLM shares the Qwen3-1.7B base but its chat template was not checked in the docs |
| Steering-for-detection verdict (07) | Yes; consistent with project's steering side-effect audit | — |
| Replay ~1× raw text (12) | Yes in principle, with Hebrew raw text | Riemer measured English benchmarks |
| Refusal/injection (18), tools/MCP/skills (15) | Not relevant | — |

### Inferences
- Running summarizer post-training and causal/steering analysis in the same PyTorch-MPS stack avoids MLX↔PyTorch weight/vector porting; MLX is attractive only for fast SFT/serving sweeps.
- A 4,096-token article prompt is far above the docs' tested 512-token smoke test; `SFTConfig` default `max_length` 1024 and `mlx_lm` 2048 truncation would silently cut the summary target [DOC rule applied].

### Gaps
- No measured MPS throughput for DPO/GRPO on a 1.7B model with 4k-token prompts in either the docs or the project.
- Whether Unsloth MLX supports encoder classification heads was not checked (docs only cover causal LMs).

---

## Q4. What is missing for MorphEvalHeb, and which papers fill each gap?

### Takeaway
The docs miss everything specific to summarization faithfulness, to verifier/reward-model training, and to Hebrew/multilingual post-training. The external literature provides direct anchors: NLI/verifier-reward RL for summarization (Roit et al. 2023), injected-hallucination DPO for small summarizers (TrueBrief 2026), reward overoptimization (Gao et al. 2022), synthetic-negative artifacts (Falsesum), RL-trained span-level hallucination detectors (RL4HS, FaithLens, HDM-4B-RL), cross-lingual reward transfer (Wu et al. 2024), multilingual preference optimization, quantization damage concentrated in non-Latin scripts (Marchisio et al. 2024), token/edit-level DPO (TDPO, EPO), and DictaLM 2.0/3.0 as the Hebrew post-training references.

### Cited Findings
**Gap 1 — Faithfulness-reward RL for summarization (summarizer, use a)**
- Roit et al., ACL 2023: summarizer fine-tuned with RL using an NLI (source ⇒ summary) reward improves faithfulness, salience and conciseness in automatic and human evaluation; the paper notes the tradeoff that consistency gains can come with less informative / more extractive summaries [EXT snippet] — [arXiv 2306.00186](https://arxiv.org/abs/2306.00186), [ACL 2023.acl-long.344](https://aclanthology.org/2023.acl-long.344)
- Pasunuru & Bansal 2018: entailment reward length-normalised to stop very short outputs getting high entailment scores [EXT snippet] — [arXiv 1804.06451](https://arxiv.org/abs/1804.06451)
- Gao et al., ICML 2023: optimizing a proxy reward model past a point lowers the gold score (Goodhart); KL penalty does not measurably improve gold score at fixed KL [EXT snippet] — [arXiv 2210.10760](https://arxiv.org/abs/2210.10760)

**Gap 2 — Morphology-aware preference data / small-model faithfulness DPO (use a)**
- TrueBrief: chosen = ground-truth summary, rejected = injected hallucinations (spaCy-entity swaps by an LLM, Llama-3.1-8B extrinsic additions at 1 sentence / 50 % / 100 % of sentences), 3 rejected per chosen; Qwen2.5 0.5B–7B; DPO β 0.5 (ablated 0.2–0.8), LR 1e-4, LoRA r16 dropout 0.05 all projections, cosine, 10 epochs; F_score SFT→DPO 0.73→0.77 (0.5B), 0.84→0.86 (1.5B), 0.93→0.93 (3B), 0.96→0.96 (7B): benefit shrinks to zero by 3B; English only [EXT fetched] — [arXiv 2601.04212](https://arxiv.org/abs/2601.04212)
- Related: MPO (self-generated pairs, no human feedback, summarization) [EXT snippet] — [arXiv 2409.18618](https://arxiv.org/abs/2409.18618); VERI-DPO (claim verifier mines pairs, clinical summarization) [EXT snippet] — [arXiv 2603.10494](https://arxiv.org/abs/2603.10494)
- Token/edit-level DPO for minimal edits: TDPO (per-token KL control) [EXT snippet] — [arXiv 2404.11999](https://arxiv.org/abs/2404.11999); EPO, edit-wise preference optimization for grammatical error correction, argues standard DPO weights all tokens equally which misses minimal-edit importance [EXT snippet] — [COLING 2025.coling-main.229](https://aclanthology.org/2025.coling-main.229.pdf). No paper found combining token-level DPO with morphological agreement minimal pairs [EXT, search negative]

**Gap 3 — Training/robustifying the verifier against synthetic artifacts (use b)**
- Falsesum: hypothesis-only RoBERTa reaches 82.15 % on FactCC data, 78.46 % on DocNLI, 69.38 % on Falsesum — rule-based negatives carry label-revealing artifacts; Falsesum's controllable, diverse errors reduce but do not remove them [EXT snippet] — [arXiv 2205.06009](https://arxiv.org/abs/2205.06009)
- MiniCheck: 770M Flan-T5 trained on GPT-4-synthesized multi-fact, multi-sentence examples reaches GPT-4-level accuracy on LLM-AggreFact at ~400× lower cost [EXT snippet] — [arXiv 2404.10774](https://arxiv.org/abs/2404.10774)
- TrueTeacher (LLM-labelled *real* model summaries) is already cited in the MorphEvalHeb paper as the alternative to injection [MEH] — [arXiv 2305.11171](https://arxiv.org/abs/2305.11171)

**Gap 4 — RL-trained generative/span-level detectors (use b)**
- RL4HS (Apple, ICLR 2026): span-level hallucination detector trained with RL; span-F1 reward over-rewards "no hallucination" under GRPO normalization, fixed by class-aware GRPO; reported to beat SFT on RAGTruth (summarization + QA) [EXT snippet] — [arXiv 2510.02173](https://arxiv.org/abs/2510.02173)
- FaithLens: SFT then rule-based GRPO, rewards for verdict correctness and explanation quality [EXT snippet] — [arXiv 2512.20182](https://arxiv.org/abs/2512.20182)
- HDM-4B-RL (AAAI 2026): 4B GRPO detector with structural, accuracy and localization rewards [EXT snippet] — [arXiv 2601.09734](https://arxiv.org/abs/2601.09734)

**Gap 5 — Multilingual / low-resource alignment and reward transfer (uses a, c)**
- Wu et al., EMNLP 2024: a reward model trained in one language aligns models in other languages, sometimes better than a same-language RM; tested on summarization and dialog; human raters preferred cross-lingually aligned models in up to >70 % of cases [EXT snippet] — [arXiv 2404.12318](https://arxiv.org/abs/2404.12318)
- "RLHF Can Speak Many Languages": adding more languages to preference data consistently improves multilingual performance over English-only; translation artifacts suspected in weak prior results [EXT snippet] — [arXiv 2407.02552](https://arxiv.org/abs/2407.02552)
- Implicit cross-lingual rewarding checks the alignment tax on multilingual MMLU/HellaSwag/ARC/TruthfulQA [EXT snippet] — [arXiv 2503.04647](https://arxiv.org/abs/2503.04647)

**Gap 6 — Quantization effects on Hebrew-like scripts (use c, and serving of a)**
- Marchisio et al., Findings EMNLP 2024: non-Latin-script languages are hurt most by quantization (103B model: ~0.7 % Latin vs ~1.9 % non-Latin drop); automatic metrics understate harm (Japanese −1.7 % automatic vs −16.0 % human) [EXT snippet] — [arXiv 2407.03211](https://arxiv.org/abs/2407.03211)
- Calibrating GPTQ/AWQ on non-English or mixed data lowers perplexity vs English-only calibration [EXT snippet] — [arXiv 2601.18306](https://arxiv.org/abs/2601.18306)

**Gap 7 — Hebrew LLM post-training references (uses a, c)**
- DictaLM 3.0: 24B (Mistral-Small-3.1), 12B (Nemotron Nano V2), 1.7B (Qwen3-1.7B), base + chat with tool calling, 65k context; Hebrew chat benchmark incl. summarization; abstract does not describe SFT/DPO details [EXT fetched abstract] — [arXiv 2602.02104](https://arxiv.org/abs/2602.02104). A search snippet states ~100B Hebrew + 30B English CPT tokens (not confirmed on the abstract page) [EXT snippet]
- DictaLM 2.0: Hebrew-extended vocabulary; DPO on UltraFeedback-binarized translated into Hebrew by the base model plus English, with ~10 % sampled SFT entries [EXT snippet] — [arXiv 2407.07080](https://arxiv.org/abs/2407.07080)

**Gap 8 — Decoding-time faithfulness (not post-training, absent from docs, used by project)**
- DoLa (arXiv 2309.03883) is already a project repair candidate [MEH]; context-aware decoding (Shi et al., arXiv 2305.14739) is the standard source-amplifying alternative [EXT, from background knowledge, not re-fetched this session]

### Inferences
- Gap 1 + Gao et al.: using MorphEvalHeb P(faithful) as a GRPO reward is plausible but a 363M classifier with documented single-edit blindness (12 %) is an exploitable proxy; pair it with a coverage/length term (Roit/Pasunuru lesson), a held-out second judge, and the docs' "require content, penalize each unsupported item" rule.
- Gap 2: TrueBrief's injection-DPO is the closest published template to "MorphEvalHeb's augmentation pipeline as a DPO data generator"; its gains vanish by 3B in English, so the hypothesis worth testing is whether Hebrew morphology keeps a gap open at 1.7B–4B. Its 1-sentence vs 100 % injection levels map onto the project's corruption-rate ρ.
- Gap 3: a hypothesis-only (summary-only, no article) NeoDictaBERT baseline on the training data is a cheap, published-protocol test of artifact leakage, directly parallel to the docs' shortcut audit.
- Gap 5/6: the docs' 4-bit recommendation (−3.3 points on English MMLU-Pro) should be expected to understate Hebrew morphology damage; quantization × error-family rates on DictaLM-3.0-1.7B is a cheap (c) experiment on the Mac.
- Gap 7: DictaLM 2.0's DPO on machine-translated preference data is a concrete case where post-training could have introduced or failed to remove Hebrew morphological errors — a candidate object for (c).

### Gaps
- No paper found that post-trains a summarizer against morphology-specific (agreement, binyan, construct-state, clitic) errors in any language.
- No published study of DPO likelihood displacement on single-morpheme minimal pairs.
- DictaLM 3.0's post-training recipe (SFT/DPO/RL data and settings) was not found in the abstract; the full PDF was not read.
- Most external items above were read at snippet/abstract level only (except TrueBrief and the DictaLM 3.0 abstract); numbers should be checked against the papers before citing in the paper.
- No source found on multilingual alignment tax specifically for Hebrew or for morphological accuracy.
