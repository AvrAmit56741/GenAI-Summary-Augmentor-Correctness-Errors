# Post-training the verifier: a generative Hebrew judge alongside the MorphEvalHeb encoder

Date of notes: December 2026. Scope covers the verifier/judge itself, not the summarizer. Error severity is deliberately not discussed (project rule: all error families are treated as equal).

Source legend: "fetched" means I read the page in this session (abstract, HTML or model card). "Search snippet" means only the search-result summary was seen. "Prior knowledge, not re-read" means the arXiv id comes from memory and should be checked before citing in the paper.

---

## 1. Small trained factuality checkers and judges: sizes, data, recipes, results, multilingual variants

### Takeaway
Small grounded fact-checkers are trained almost entirely on **synthetic error data**: MiniCheck uses GPT-4-made errors, FactCG uses graph-derived multi-hop claims, Bespoke-MiniCheck uses 35K Llama-3.1-405B-made examples, and STEMF uses LLM error injection by error type. Several of these models (MiniCheck-FT5 at 770M, HHEM at about 110M) are encoder or encoder-decoder models in the same size class as MorphEvalHeb's 363M encoder. Generative 7B–14B judges are trained with SFT, LoRA or RL on the same kind of data. Only STEMF and M-Prometheus are multilingual, and **neither covers Hebrew**.

### Cited Findings
- **MiniCheck** (Tang, Laban, Durrett; arXiv 2404.10774, Apr 2024, EMNLP 2024). The best system, MiniCheck-FT5 (770M), "outperforms all systems of comparable size and reaches GPT-4 accuracy". Its training data are GPT-4-generated "realistic yet challenging instances of factual errors". The paper also releases the LLM-AggreFact benchmark. — [arXiv 2404.10774](https://arxiv.org/abs/2404.10774) (search snippet); [ACL Anthology](https://aclanthology.org/2024.emnlp-main.499)
- **Bespoke-MiniCheck-7B** is fine-tuned from internlm2_5-7b-chat on about 35K data points, using synthetic data from Llama-3.1-405B. The vendor reports 77.4% on LLM-AggreFact, against 71.8% for HHEM-2.1. The licence is non-commercial. — [HF model card](https://huggingface.co/bespokelabs/Bespoke-MiniCheck-7B); [LLM-AggreFact blog](https://llm-aggrefact.github.io/blog); [Bespoke page](https://bespokelabs.ai/bespoke-minicheck)
- **HHEM-2.1-open** (Vectara) has about 110M parameters and was trained on RAGTruth among other data. Its full recipe is not public. — [FaithJudge / Vectara leaderboard paper, arXiv 2505.04847](https://arxiv.org/abs/2505.04847) (search snippet)
- **Leaderboard numbers do not agree across sources.** In Vectara's own tables, Bespoke-MiniCheck averages 67.3 or 70.8 and HHEM-2.1-open averages 59.6 or 62.7, depending on the column set. These are not comparable with the 77.4 / 71.8 figures above. — [arXiv 2505.04847](https://arxiv.org/html/2505.04847v2) (search snippet)
- **FactCG** (Lei et al., NAACL 2025; arXiv 2501.17144). Its CG2C method builds context graphs from documents and generates multi-hop claims from sub-graphs. Labels come from the graph structure, not from an LLM. The paper reports better document-level hallucination detection. One aggregator says FactCG uses a GNN, which the primary sources do not support. — [ACL Anthology](https://aclanthology.org/2025.naacl-long.258/); [arXiv 2501.17144](https://arxiv.org/abs/2501.17144); [code](https://github.com/derenlei/FactCG)
- **Lynx** (Patronus AI, Jul 2024; v1.1 Aug 2024) comes in 8B and 70B sizes, built on Llama-3 and tuned for RAG faithfulness. It ships with HaluBench (about 15k samples). The claim that the 70B model beats GPT-4o is vendor-reported. The 70B licence is CC BY-NC 4.0. — [HF model card](https://huggingface.co/PatronusAI/Llama-3-Patronus-Lynx-70B-Instruct); [Patronus blog](https://www.patronus.ai/blog/lynx-state-of-the-art-open-source-hallucination-detection-model). The paper is arXiv 2407.08488 (prior knowledge, not re-read).
- **M-Prometheus** (arXiv 2504.04953, Apr 2025) is a family of open multilingual judges from 3B to 14B, fine-tuned from Qwen2.5-Instruct (secondary source). It supports direct scoring and pairwise comparison, and beats open judges on multilingual reward benchmarks in more than 20 languages. Its ablations favour **natively multilingual training data over translated data**. — [OpenReview](https://openreview.net/forum?id=Atyk8lnIQQ); [HF papers](https://huggingface.co/papers/2504.04953) (search snippet)
- **STEMF, "Multilingual Self-Taught Faithfulness Evaluators"** (Alfano et al., Amazon; arXiv 2507.20752, Jul 2025). This is the closest precedent to MorphEvalHeb (fetched HTML).
  - **Base models:** Qwen2.5-3B/7B-Instruct, gemma-2-2b/9b-it, Mistral-Nemo.
  - **Data:** WikiLingua documents. An auxiliary LLM writes faithful summaries and also **injects a specified error type (predicate, entity, circumstantial, linking, out-of-context) into each summary sentence**. Labels come from the generation process (pseudo-labels).
  - **Training:** a self-taught loop. The model judges each sentence with an explanation, keeps only judgments that agree with the pseudo-label (up to two resamples), then runs LoRA SFT (r = 128, 1 epoch, 1,000 documents per iteration).
  - **Languages:** en, fr, de, hi, es, ar, it. No Hebrew.
  - **Results:** Qwen2.5-7B balanced accuracy rises from 65.1 to 77.4, and gemma-2-9b from 75.6 to 78.5. MiniCheck-7B scores 76.1 and Qwen2.5-72B scores 80.0. The mean gain across models is about 6.9 points.
  - **Training language:** English-only training gave the largest gain (7.8), mixed-language 6.2, Hindi-only 4.4. The differences were not significant. Gains scale with the base model's ability in the training language. Translating inputs to English mostly hurt.
  - [arXiv 2507.20752](https://arxiv.org/html/2507.20752)
- **DecisionScore** (arXiv 2612.15773, Dec 2026) fine-tunes a decision model jointly for faithfulness and coverage. Faithfulness agreement rises from 0.811 to 0.850. It is English-focused as far as I could see. — [arXiv 2612.15773](https://arxiv.org/html/2612.15773v1) (search snippet)
- Other judge or checker models I did not re-read this session (prior knowledge; verify the ids):
  - AlignScore (arXiv 2305.16739): RoBERTa-based, trained on a unified alignment function over many tasks.
  - Prometheus (arXiv 2310.08491) and Prometheus 2 (arXiv 2405.01535): rubric-conditioned 7B–8x7B judges trained on GPT-4 feedback.
  - JudgeLM (arXiv 2310.17631) and Auto-J (arXiv 2310.05470).

### Inferences
- MorphEvalHeb's data recipe (LLM error injection by error family, plus the edited span) is the same family of recipe as MiniCheck, Bespoke-MiniCheck and STEMF. The novelty claim therefore has to rest on **Hebrew, the morphology-specific error families, and span plus family supervision**, not on synthetic data as such.
- STEMF's result that gains scale with the base model's ability in the language suggests **DictaLM-3.0-1.7B, a Hebrew-adapted Qwen3-1.7B, should benefit more than plain Qwen3-1.7B** from Hebrew judge SFT. This can be tested directly.
- The encoder sizes in this list (MiniCheck-FT5 770M, HHEM about 110M) make the 363M encoder a standard choice. The paper can say so.

### Gaps
- I found no Hebrew or Semitic-specific trained factuality judge. Arabic is in STEMF's evaluation, but STEMF has no morphology-specific error types.
- I did not fetch the live LLM-AggreFact leaderboard, so the current top models in December 2026 are unknown.
- The HHEM training recipe is not public.

---

## 2. Generative verifiers, reasoning or RL-trained judges, and the order of explanation and verdict

### Takeaway
Generative verifiers (GenRM) treat the verdict as the next token and score it by P("Yes"). Adding a CoT rationale before the verdict helps when rationales are good. For **span-level hallucination detection**, the strongest recent result comes from RL (GRPO) with a span-F1 reward: RL4HS-7B/14B beats SFT and frontier reasoning models on RAGTruth. Plain CoT gives little gain from a single sample. I found **no clean ablation of explain-then-verdict versus verdict-then-explain** for a fine-tuned factuality judge.

### Cited Findings
- **GenRM** (Zhang, Hosseini et al., ICLR 2025; arXiv 2408.15240). The verifier is SFT'd to answer Yes/No, and the score is P("Yes"). GenRM beats discriminative verifiers, DPO verifiers and LLM-as-a-judge (Best-of-N on GSM8K: 73% to 93.4%). **GenRM-CoT**, which writes a verification rationale before the Yes/No, improves further. Its rationales were programmatic for algorithmic tasks and model-generated for math. — [arXiv 2408.15240](https://arxiv.org/abs/2408.15240) (search snippet)
- **RL4HS** (Su et al., NTU and Apple; arXiv 2510.02173 v2, Oct 2025; fetched).
  - **Setup:** Qwen2.5-7B/14B-Instruct trained on RAGTruth spans (summarization, QA, data-to-text) with GRPO and a span-F1 reward (reward 1 if there is no hallucination and none is predicted).
  - **Reward bias:** GRPO normalization over-rewards "no hallucination" predictions, which gives high precision and low recall. **Class-Aware Policy Optimization** scales advantages on non-hallucination samples by 0.5 to correct this.
  - **Results (average F1):** RL4HS-7B 55.9 vs SFT-7B 50.1. RL4HS-14B 58.3 vs SFT-14B 55.4. Qwen3-14B 33.7, QwQ-32B 15.3, GPT-5/o3 51.2.
  - **CoT:** CoT gives little or no gain with K = 1 sample. The gain grows with K, and RL turns that potential into better single-sample predictions.
  - [arXiv 2510.02173](https://arxiv.org/html/2510.02173v2)
- **Other RL hallucination and factuality work, 2025–26** (search snippets only):
  - RLSeek (ACL 2026): an evidence-grounded reward that requires quoting source evidence; gains on RAGTruth. — [ACL 2026.acl-long.1492](https://aclanthology.org/2026.acl-long.1492.pdf)
  - GRPO with step-level reasoning-score reward shaping. — [arXiv 2505.12886](https://arxiv.org/abs/2505.12886)
  - Meta FAIR factual-reasoning GRPO: −23.1 points of hallucination rate across six long-form benchmarks. — [arXiv 2508.05618](https://arxiv.org/abs/2508.05618)
  - FaithRL with process rewards. — [arXiv 2602.05897](https://arxiv.org/abs/2602.05897)
  - EvidenceRL with NLI and judge rewards. — [AACL 2026.aacl-long.43](https://aclanthology.org/2026.aacl-long.43.pdf)
- **Self-rationalization** (Trivedi et al., arXiv 2410.05495): the judge writes a rationale and then a score conditioned on it. Iterative preference training on its own rationales improves fine-grained judging. — [arXiv 2410.05495](https://arxiv.org/pdf/2410.05495) (search snippet)
- **Caution that rationale-first is not free:** in a text-simplification study, asking for a rationale first changed scores (a 70B model dropped from near-perfect to 4.52/5). — [arXiv 2504.09394](https://arxiv.org/pdf/2504.09394) (search snippet)
- **Reasoning-aware judge tuning:** a judge can be "right for the wrong reason". A label-only tuning loop degraded a rubric that a reasoning-aware loop kept stable. — [Netflix tech blog / arXiv 2608.18300](https://arxiv.org/html/2608.18300) (search snippet)
- Reasoning reward models I did not re-read (prior knowledge; verify the ids): DeepSeek-GRM / inference-time scaling for generalist RMs (arXiv 2504.02495), RM-R1 (arXiv 2505.02387), J1 (arXiv 2505.10320). All three train judges to reason before giving a verdict, using RL with verifiable preference labels.

### Inferences
- MorphEvalHeb already has **verifiable targets**: a binary label, an error family, and the gold edited span. That is exactly the reward needed for RL4HS-style GRPO, with reward = span-F1 + family-match + verdict. Doing this for Hebrew morphological error families would be new. Expect the same "predict nothing" reward bias, so a CAPO-style advantage rescaling is needed.
- For explain-then-verdict versus verdict-then-explain, the practical recipe is:
  - For **AUC**, use GenRM-style scoring: read P(faithful) from the verdict token. If the verdict comes first, the score is not affected by rationale sampling, and AUC is directly comparable with the encoder's 0.992 and GPT-5.4-mini's 0.895.
  - For **explanations and localization**, train with span → family → correction → verdict, and also measure P(verdict) after the rationale.
  - Report both orders as an ablation. No published Hebrew evidence exists either way.

### Gaps
- I found no paper that directly measures whether rationale training improves **span localization**, as opposed to verdict accuracy. RL4HS reports span F1 but compares RL with SFT, not rationale with no rationale under SFT.
- I did not re-read Distilling step-by-step (Hsieh et al., arXiv 2305.02301, prior knowledge). Its finding that small models trained on LLM rationales plus labels in a multi-task setup beat label-only training at less data should be verified before citing.

---

## 3. SFT on injected-error data to produce structured error reports (family, span, correction)

### Takeaway
There are direct precedents for LLMs trained to output tagged error spans with types and edits. FAVA uses a six-type taxonomy, about 35k synthetic examples and span tags with edits. RAGTruth-trained Llama-2-13B matched prompt-based GPT-4. LettuceDetect and RL4HS do span-level detection. None of these are morphology-aware, and none are in Hebrew.

### Cited Findings
- **FAVA** (Mishra et al., arXiv 2401.06855).
  - **Taxonomy:** six fine-grained hallucination types.
  - **Model:** retrieval-augmented, trained on about 35k synthetic examples made by inserting errors of each type. It marks hallucinations at span level with a unified tag syntax and proposes edits.
  - **Results:** it beats ChatGPT on fine-grained detection by a wide margin, and its edits improve FActScore by 5–10%.
  - [arXiv 2401.06855](https://arxiv.org/abs/2401.06855)
- **RAGTruth** (arXiv 2401.00396) has response-level and character-overlap span-level labels. A fine-tuned Llama-2-13B on its training split is "competitive with prompt-based approaches using GPT-4". — [arXiv 2401.00396](https://arxiv.org/abs/2401.00396)
- **LettuceDetect** (arXiv 2502.17125) is an encoder-based token classifier for RAG hallucination spans, benchmarked on RAGTruth. — [arXiv 2502.17125](https://arxiv.org/abs/2502.17125) (search snippet)
- Span-level detection over code, tool output and documents (2026) reports 81.8 RAGTruth example-F1 and 0.724 PsiloQA IoU. — [HF papers 2607.00895](https://huggingface.co/papers/2607.00895) (search snippet)
- STEMF's injected error types (predicate, entity, circumstantial, linking, out-of-context) are FRANK-style semantic types, not morphological ones. — [arXiv 2507.20752](https://arxiv.org/html/2507.20752)

### Inferences
- MorphEvalHeb's training rows already hold everything a FAVA-style tagged target needs:

  `<error family="gender_agreement">span</error> → correction`

  The correction is the original pre-injection span, so it costs nothing to obtain. That makes **"Hebrew FAVA for morphology"** a straightforward SFT target: no teacher is needed for the span, family or correction, and a teacher is needed only for free-text rationales.
- Grammatical error correction LLMs are the closest neighbours for the correction field. Morphological agreement errors (gender, number, person, definiteness, construct state) sit between GEC and factuality. The novelty is that a grammatical-looking change alters **who did what**, which is factual. The paper should frame the generative judge around this point.

### Gaps
- I did not search specifically for Hebrew GEC LLMs this session.
- I found no paper that trains a judge on morphology-typed factual errors in any language.

---

## 4. Hybrid: encoder filter plus generative explainer, and calibration after fine-tuning

### Takeaway
No published system pairs a fast trained encoder verifier with a post-trained small generative explainer for faithfulness in a non-English language. Both parts exist separately: encoder checkers (HHEM, MiniCheck-FT5, LettuceDetect) and generative judges (Lynx, Bespoke-MiniCheck, STEMF). Calibration of fine-tuned judges was not covered by the sources I reached.

### Cited Findings
- The size gap that makes a cascade attractive: HHEM-2.1-open has about 110M parameters, while generative checkers have 7B–70B. — [arXiv 2505.04847](https://arxiv.org/abs/2505.04847); [Lynx card](https://huggingface.co/PatronusAI/Llama-3-Patronus-Lynx-70B-Instruct)
- GenRM reads the verifier score from P("Yes"), which gives a continuous score that can be calibrated and compared by AUC. — [arXiv 2408.15240](https://arxiv.org/abs/2408.15240)
- Judges disagree strongly on hallucination detection in low-resource summarization, which supports multi-judge or hybrid checking. — [arXiv 2604.03192](https://arxiv.org/pdf/2604.03192) (search snippet)
- Judges can show a language preference ("Does the judge prefer English?" language-switching invariance). — [arXiv 2606.14278](https://arxiv.org/pdf/2606.14278) (search snippet)

### Inferences
- **Cascade design:**
  1. NeoDictaBERT (363M) scores every pair. It is cheap and has AUC 0.992.
  2. Only pairs flagged unfaithful, or with a score in an uncertain band, go to the generative judge, which writes the error report: span, family, correction and Hebrew rationale.
  3. The encoder's multi-label family head can be passed to the LLM as a hint in the prompt ("candidate families: …"), and the LLM picks the span.
- **Agreement metrics:** report encoder–judge agreement, how often the judge's span overlaps the gold edited span, and whether its family matches the encoder's head. This turns the "attribution only localizes some types" weakness into a measurable gain from the generative judge.
- **Calibration:** compute ECE and reliability diagrams for P(faithful) from the judge before and after SFT, and apply temperature scaling on a held-out split. These are standard; I found no fine-tuned-judge-specific evidence.

### Gaps
- I found no source on how LLM-judge calibration changes after fine-tuning. My search returned nothing on this topic.

---

## 5. Continued pretraining and vocabulary adaptation for Hebrew; does LoRA CPT help morphology?

### Takeaway
Dicta's own Hebrew adaptation combines **full-parameter CPT at about 200B tokens with tokenizer extension** (DictaLM 2.0: 1,000 added Hebrew tokens, 5.78 → 2.76 tokens/word). DictaLM 3.0 adapts Mistral-Small-3.1 (24B), Nemotron Nano V2 (12B) and Qwen3-1.7B. The best controlled study of LoRA CPT (Biderman et al.) finds that LoRA underperforms full fine-tuning in every CPT configuration but forgets less. **For a judge on one Mac, CPT is not worth doing. Start from DictaLM-3.0-1.7B, which already has Hebrew CPT, and spend compute on task SFT/RL.**

### Cited Findings
- **DictaLM 2.0** (Shmidman et al.; arXiv 2407.07080, Jul 2024). Base: Mistral-7B-v0.1.
  - **Tokenizer:** 1,000 Hebrew tokens added, reducing Hebrew cost from 5.78 to 2.76 tokens/word.
  - **CPT:** more than 190B tokens per the model card (about 200B per the abstract), 50% Hebrew and 50% English.
  - **Compute:** 48 Gaudi-2 chips for about 15 days.
  - [arXiv 2407.07080](https://arxiv.org/abs/2407.07080); [HF card](https://huggingface.co/dicta-il/dictalm2.0)
- **DictaLM 3.0** (arXiv 2602.02104, Feb 2026).
  - **Sizes and bases:** 24B (Mistral-Small-3.1), 12B (Nemotron Nano V2), 1.7B (Qwen3-1.7B).
  - **Variants:** base, chat and "thinking", with a 65k context and tool calling. Quantized releases include 1.7B W4A16 and 24B FP8.
  - **Benchmark:** a new Hebrew benchmark covering translation, summarization, Winograd, trivia and nikud.
  - **Not given in the abstract:** CPT token counts, the Hebrew share, whether the tokenizer was extended, and post-training details.
  - [arXiv 2602.02104](https://arxiv.org/abs/2602.02104); [technical report PDF](https://dicta.org.il/publications/DictaLM_3_0___Techincal_Report.pdf); [1.7B W4A16 card](https://huggingface.co/dicta-il/DictaLM-3.0-1.7B-Base-W4A16)
- **LoRA versus full fine-tuning for CPT** (Biderman et al., "LoRA Learns Less and Forgets Less", TMLR 2024; arXiv 2405.09673). On code CPT at 20B tokens, HumanEval scores were: full fine-tuning 0.263, LoRA r = 256 0.224, r = 64 0.196, r = 16 0.162. LoRA forgot less (forgetting score 0.617 vs 0.545). This confirms the user's background doc (03_continued_pretraining.md, which read the paper in full). — [arXiv 2405.09673](https://arxiv.org/abs/2405.09673)

### Inferences
- The background docs' claim that "LoRA CPT learned little and forgot more" is **half right**. Biderman et al. find that LoRA CPT *learns less*, but it *forgets less* than full CPT, not more.
- A small LoRA CPT on tens of millions of Hebrew news tokens would not plausibly improve morphological competence beyond what DictaLM-3.0's large-scale CPT already gives.
- One cheap, novel experiment is worth running instead. Fine-tune the **same judge recipe on Qwen3-1.7B and on DictaLM-3.0-1.7B**, which share an architecture and one is Hebrew-adapted. Compare per-family F1. This isolates the effect of Hebrew CPT on morphological judgment without doing any CPT yourself.

### Gaps
- I did not reach the DictaLM 3.0 full report's section on the tokenizer and CPT data. The abstract page does not say whether the Qwen3 tokenizer was extended for the 1.7B model.
- I found no study that measures LoRA-CPT effects on **morphology** specifically, in any language.

---

## 6. Quantization and LoRA rank effects on fine-grained, low-resource, morphological judgment

### Takeaway
There is direct evidence that quantization hurts **non-Latin-script languages most**, and that automatic metrics understate the damage (Marchisio et al.). I found no study on quantization and morphological agreement specifically. Rank matters for forgetting more than for task gain at this data size.

### Cited Findings
- **Marchisio et al.**, "How Does Quantization Affect Multilingual LLMs?" (Cohere; arXiv 2407.03211, Findings of EMNLP 2024).
  - **Setup:** four models from 8B to 103B, up to 23 languages.
  - **Main finding:** non-Latin-script languages are hurt most.
  - **Hidden damage:** Japanese dropped only 1.7% on automatic tasks but 16.0% in human evaluation.
  - **Exception:** W8A8 sometimes helped (+1.3% on one 35B model).
  - [arXiv 2407.03211](https://arxiv.org/abs/2407.03211)
- The user's own measurements (09_quantization.md, read-only) show 4-bit costing −3.3 points plain and −2.6 with group size 32 on their task. They also note that `mlx_lm.fuse` re-quantizes and can round away part of a small adapter update, and that `--dequantize` avoids this. Background doc only, not an external source.
- Biderman et al.: forgetting is "controlled by rank", and LoRA at low rank forgets less. — [arXiv 2405.09673](https://arxiv.org/abs/2405.09673)
- QLoRA matched 16-bit fine-tuning with the adapter kept unmerged. — [arXiv 2305.14314](https://arxiv.org/abs/2305.14314) (prior knowledge, cited in the user's 16_lora_variants.md)
- Quantization affects output-language consistency in reasoning models. — [arXiv 2608.08447](https://arxiv.org/pdf/2608.08447) (search snippet)

### Inferences
- Hebrew is a non-Latin script, and agreement errors often turn on a single prefix or suffix letter (ה/ת/ו/י/ים/ות). So **4-bit is the riskiest setting for exactly these families**.
- Recommendation: train in bf16 (1.7B fits easily in 48 GB) and evaluate bf16, 8-bit and 4-bit per error family. A "quantization × morphological family" table would be a small, novel contribution, because no source measures it.

### Gaps
- I found no paper measuring quantization effects on morphological agreement or on Hebrew specifically.

---

## 7. What is genuinely novel, and concrete designs with costs on one 48 GB Mac

### Takeaway
After searching for Hebrew-, Semitic- and morphology-specific trained judges, I found **none**. The nearest neighbours are:
- STEMF: multilingual, LLM-injected FRANK-style errors, no Hebrew.
- M-Prometheus: multilingual general judge.
- FAVA and RL4HS: English span-tagging and RL span detection.

The novel combination is a **post-trained Hebrew generative judge that outputs morphological error family, span and correction**, supervised by MorphEvalHeb's own injection metadata, optionally RL-trained with a verifiable span and family reward, and deployed behind the 0.992-AUC encoder.

### Cited Findings
- No Hebrew trained faithfulness judge turned up in an extended search. The Hebrew-specific hits were DictaLM 2.0's 75-document summarization test judged by GPT-4, which is not a trained faithfulness judge. — [arXiv 2407.07080](https://arxiv.org/html/2407.07080v1)
- STEMF's languages exclude Hebrew, and its error types are not morphological. — [arXiv 2507.20752](https://arxiv.org/html/2507.20752)
- RL with span-F1 rewards beats SFT on span detection (+5.8 F1 at 7B). — [arXiv 2510.02173](https://arxiv.org/html/2510.02173v2)

### Inferences: concrete designs, in order of cost

**D1. SFT error-report judge, with no teacher needed.**
- **Base:** DictaLM-3.0-1.7B-Instruct (Qwen3-based), with Qwen3-1.7B as the control.
- **Input:** source document + summary.
- **Target:** JSON with `verdict`, then `errors: [{family, span, correction}]`. Use `[]` for faithful pairs.
- **Data:** all labels come from the injection metadata.
- **Training:** LoRA r = 16–64 on all projection layers, 1–3 epochs, in bf16. Use MLX-LM LoRA or TRL on MPS; Unsloth is mainly CUDA.
- **Metrics:** AUC from P(verdict token), span exact/overlap F1, per-family F1, and correction exact match.
- **Cost (rough estimate, not measured):** tens of thousands of rows at about 1k tokens each with a 1.7B model on an M-series Mac is likely hours, not days.

**D2. Distilled explain-then-verdict.**
- Use a strong teacher (GPT-5.4-mini or a larger model via API) to write a short Hebrew rationale **conditioned on the gold span and family**. This is rationalization, not free judgment, so rationales are always consistent with the labels.
- Train two variants:
  - (a) span → family → rationale → verdict
  - (b) verdict → span → family → rationale
- Compare AUC and span F1. This answers the open question in Section 2.
- **Cost:** API spend only for rationales, roughly $10–50 for 10–20k rows at mini-model prices (estimate).

**D3. Self-taught loop (STEMF-style).**
- Sample the D1/D2 model's judgments on unlabeled or new injected pairs, keep only those that agree with the injection labels, and re-SFT.
- No teacher is needed after the first round.

**D4. GRPO with a verifiable reward (RL4HS-style).**
- **Reward:** span-F1 + family-match + correct verdict, with CAPO-style down-weighting of faithful samples so the model does not collapse to "no error".
- **Setup:** 1.7B with a group size of 4–8 is feasible on MLX or TRL on MPS but slow, because generation dominates.
- **Cost:** likely days for a few thousand prompts (estimate). This is the most novel option, but the riskiest engineering on MPS.

**D5. Ablations that are novel in their own right:**
- (i) Hebrew-adapted versus non-adapted base (DictaLM-3.0-1.7B vs Qwen3-1.7B).
- (ii) bf16 vs 8-bit vs 4-bit, per error family.
- (iii) LoRA rank 8 / 32 / 128, per family.
- (iv) Generative judge span localization versus gradient×input attribution from the encoder, per family. This directly addresses the paper's current weakness that attribution localizes only some types.

**Hybrid deployment.** The encoder screens every pair, and the generative judge explains only flagged pairs. Report how often the judge's span overlaps the gold edited span, and its family agreement with the encoder.

**Do not:**
- run LoRA CPT (Section 5);
- add a severity field to the error report (project rule).

### Gaps
- Wall-clock costs above are estimates from model size, not measured on the user's Mac. A short timing run (100 steps) on D1 is needed.
- My search coverage was limited to about 15 tool calls. The live LLM-AggreFact leaderboard, the full DictaLM 3.0 report, Hebrew GEC LLMs and calibration-after-fine-tuning literature were not fetched.
