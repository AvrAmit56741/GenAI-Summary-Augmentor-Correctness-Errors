# Post-training as a cause of Hebrew morphology/agreement errors, and MorphEvalHeb as the instrument to measure it

Research pass dated 2026-12-12. Verification markers:
- **[V]**: read or confirmed in this pass (page fetched, PDF text extracted, or search snippet with the specific claim).
- **[M]**: well-known paper cited from memory. The arXiv id and headline claim were not re-fetched in this pass, so check them before putting them in the paper.

Project rule: all error families are treated as equal severity. Nothing below ranks or weights them. Every design reports per-family counts and rates only.

---

## 1. Does instruction tuning / RLHF / DPO change grammatical accuracy or factual consistency in non-English output?

### Takeaway
The best controlled evidence points one way. On matched base/instruct pairs, post-training slightly **lowers** grammatical minimal-pair accuracy in non-English languages, Hebrew included. It **raises** the model's ability to follow a task and stay faithful to a supplied context. So base vs instruct is a real tradeoff, not a simple improvement. No study measures this on Hebrew *generation* errors per error type. That is the gap MorphEvalHeb can fill.

### Cited Findings
- **MultiBLiMP 1.0** (Jumelet, Weissweiler, Bisazza, arXiv 2504.02768, Apr 2025; TACL 2026) tests subject-verb agreement minimal pairs (number, person, gender) in 101 languages. Hebrew has 2,330 items. Authors: "instruction tuning has a detrimental effect on performance, which is especially prevalent for the Gemma3 models." Average accuracy, base → instruct: Llama3-8B 86.9 → 85.6 (Tülu3 from base 84.9); Gemma3-4B 85.8 → 77.1; Gemma3-12B 88.8 → 82.9; Gemma3-27B 90.2 → 85.8; OLMo2-32B 82.7 → 81.5. **Hebrew**: Gemma3-27B base 90.7 → instruct 84.1. No Hebrew split by gender/number/person is reported. [V] — [arXiv 2504.02768](https://arxiv.org/abs/2504.02768)
- **Ukrainian grammatical competence** (Babarytskyi et al., arXiv 2611.34016, CITI-2026, Nov 2026) uses 1,444 minimal pairs (adjective agreement, numeral-noun agreement, vocative, government, calques). Under probability scoring, base checkpoints average 0.702 and instruct checkpoints 0.672. Five of six matched base/instruct pairs decline after tuning: Llama-3.2-1B 0.684 → 0.578, Llama-3.2-3B 0.717 → 0.640. Only Qwen2.5-3B improves, and only marginally (0.628 → 0.640). Yet instruction tuning, not scale, decides whether a model can answer prompted grammaticality questions consistently. Authors: tuning "improves a model's ability to answer questions about the norm without improving its internal representation of the norm." Ukrainian-adapted models (continued pretraining) take the top 3 places, ahead of a 12B multilingual model. [V, PDF text extracted] — [arXiv 2611.34016](https://arxiv.org/pdf/2611.34016)
- **Mechanistic counterpoint.** "Shared Circuits for Shared Grammar: Tracing Subject-Verb Agreement Across Languages" (arXiv 2608.18545, COLM 2026) covers 29 languages. Instruction tuning causes no consistent shift in cross-lingual circuit similarity; the agreement circuitry is already present in base models. [V, snippet only] — [arXiv 2608.18545](https://arxiv.org/abs/2608.18545)
- **Alignment tax.** RLHF reduces performance on pre-existing NLP abilities, and weight averaging of pre- and post-RLHF models gives the best tradeoff (Lin et al., "Mitigating the Alignment Tax of RLHF", arXiv 2309.06256, 2023). [M] — [arXiv 2309.06256](https://arxiv.org/abs/2309.06256)
- **RLHF reduces output diversity** relative to SFT (Kirk et al., arXiv 2310.06452, ICLR 2024). This matters because lower diversity means more mode-seeking toward high-frequency forms, and the project's case 4 / case 8 frequency priors fit that pattern. [M] — [arXiv 2310.06452](https://arxiv.org/abs/2310.06452)
- **Instruction tuning moves LMs away from human-like next-word statistics.** Kuribayashi et al. (arXiv 2311.07484, 2023/24) find that instruction-tuned models predict human reading times worse than their base models. [M] — [arXiv 2311.07484](https://arxiv.org/abs/2311.07484)
- **Language confusion** (answering in the wrong language) is worst for English-centric instruct models and low-resource languages (Marchisio et al., "Understanding and Mitigating Language Confusion in LLMs", arXiv 2406.20052, EMNLP 2024 [M]). Preference optimization that penalizes undesired languages suppresses it (arXiv 2505.19116, 2025 [V snippet]). Token-level PO variant: TLPO (arXiv 2604.26553, 2026 [V title only]). — [2406.20052](https://arxiv.org/abs/2406.20052); [2505.19116](https://arxiv.org/abs/2505.19116); [2604.26553](https://arxiv.org/abs/2604.26553)
- **Multilingual SFT/RLHF data volume.**
  - A "pinch" of multilingual data in instruction tuning gives large cross-lingual gains (Shaham et al., arXiv 2401.01854, Findings ACL 2024). [M/V via ACL Anthology hit] — [2401.01854](https://arxiv.org/abs/2401.01854)
  - Kew et al., "Turning English-centric LLMs into polyglots" (arXiv 2312.12683, 2023). [M] — [2312.12683](https://arxiv.org/abs/2312.12683)
  - Multilingual preference optimization over 23 languages lifts Aya-23-8B's win-rate by +54.4 points over its SFT baseline ("RLHF Can Speak Many Languages", Dang et al., arXiv 2407.02552, EMNLP 2024). [V via survey snippet / M for id] — [2407.02552](https://arxiv.org/abs/2407.02552)
  - Okapi: RLHF in 26 languages generally beats SFT; low-resource languages remain hard (arXiv 2307.16039, EMNLP demo 2023). [V snippet] — [2307.16039](https://arxiv.org/abs/2307.16039)
  - Interference between languages in joint preference training: CONGRAD (arXiv 2503.23777). [V snippet] — [2503.23777](https://arxiv.org/abs/2503.23777)
- **Translationese from SFT.**
  - "Lost in Literalism" (arXiv 2503.04369, ACL 2025): supervised training biases LLMs toward literal, translationese output. Polishing SFT references reduces it; re-translating with GPT-4 does not. [V snippet] — [2503.04369](https://arxiv.org/abs/2503.04369)
  - "Do LLMs have an English accent?" (arXiv 2410.15956): multilingual LLM output is measurably less natural, with English-centric lexical/syntactic patterns. [V snippet] — [2410.15956](https://arxiv.org/abs/2410.15956)
  - Translationese appears in LLM generations in every language tested and is higher in non-English ones (arXiv 2608.17399, 2026). [V snippet] — [2608.17399](https://arxiv.org/abs/2608.17399)
  - Instruction tuning on translated data weakens preference for natural, idiomatic language ("Dialects of Translationese", arXiv 2602.16469, 2026). [V snippet] — [2602.16469](https://arxiv.org/abs/2602.16469)
  - Native vs translated instruction data differ notably on generative benchmarks (Chen et al., arXiv 2406.12822, EMNLP 2024). [V snippet] — [2406.12822](https://arxiv.org/abs/2406.12822)
- **Hebrew-specific.**
  - HeCLiMP (in the TafBERTa paper, BabyLM 2025) is a Hebrew determiner-noun number/gender agreement minimal-pair set. [V] — [ACL Anthology 2025.babylm-main.6](https://aclanthology.org/2025.babylm-main.6.pdf)
  - One search summary reported DictaLM 2.0 at 83.7 on number agreement vs 47.5 on gender agreement on HeCLiMP. A second search could **not** confirm that number from the paper. Treat it as unverified until checked against the paper's table.
  - IMPACT (arXiv 2506.23929) probes inflectional morphology in five morphologically rich languages, Hebrew included. It reports a model whose reasoning chain names the need for reverse gender agreement on cardinal numbers but still produces the wrong form. That is a "knows the rule, fails to generate it" pattern. [V snippet] — [2506.23929](https://arxiv.org/abs/2506.23929)
- **DictaLM 3.0** (Shmidman, Shmidman, Cohen, Koppel; arXiv 2602.02104, 2 Feb 2026) releases open weights in three sizes: 24B from Mistral-Small-3.1, 12B from NVIDIA Nemotron Nano V2, and 1.7B from Qwen3-1.7B. It releases base and chat variants with 65k context. Its Hebrew chat benchmark covers translation, summarization, Winograd, Israeli trivia and nikud. The abstract page shows no agreement-specific evaluation and no per-stage morphology analysis. [V abstract page] — [arXiv 2602.02104](https://arxiv.org/abs/2602.02104)
- DictaLM 2.0 (arXiv 2407.07080, 2024) adapts Mistral-7B with an extended Hebrew vocabulary and releases base and instruct. [V title] — [2407.07080](https://arxiv.org/abs/2407.07080)

### Inferences
- Minimal-pair studies measure the model's *probability preference*. MorphEvalHeb measures *errors in generated text*. These can disagree. Post-training may lower the probability gap on agreement minimal pairs (MultiBLiMP, the Ukrainian study) while also making generation more fluent and more extractive. The net effect on generated errors is unknown and must be measured directly. That makes this a real open question, not an obvious one.
- Gemma3's large IT drop on MultiBLiMP (−6 to −9 points), including Hebrew (−6.6 points at 27B), makes Gemma3 base/IT the most promising pair for finding a post-training effect in Hebrew.
- The Ukrainian result ("instruction tuning improves answering *about* the norm, not the norm itself") predicts a specific pattern. Post-training should shift MorphEvalHeb error rates less than it shifts task-format compliance. Agreement-family errors may even rise slightly.
- The DictaLM chat models' parents were themselves post-trained on English-centric data, and DictaLM's Hebrew SFT data likely includes translated material (not verified). So the translationese literature predicts calque-like and construct-state errors from SFT. The project already has a construct-state family (case 4), which is a natural target.

### Gaps
- No paper found that measures base vs instruct vs RL differences in **generated** Hebrew (or Arabic/Semitic) agreement errors. No paper found on how DPO/RLHF affects agreement specifically.
- DictaLM 3.0's post-training recipe (SFT/DPO/RL stages, share of translated vs native Hebrew data) was not visible on the abstract page. The full PDF needs reading.
- The HeCLiMP figures for DictaLM 2.0 (83.7 / 47.5) are unconfirmed.

---

## 2. Quantization, pruning and distillation effects on non-English text and morphology

### Takeaway
Quantization hurts non-Latin-script languages more than Latin-script ones. Automatic metrics understate the damage, and English-only calibration makes it worse. Pruning hurts typologically distant languages more than quantization does. No study isolates the effect on morphological agreement in generation. Hebrew, being non-Latin-script and morphologically rich, is the predicted worst case and is untested.

### Cited Findings
- **Marchisio et al., "How Does Quantization Affect Multilingual LLMs?"** (arXiv 2407.03211, Findings EMNLP 2024) [V]:
  - Non-Latin-script languages are harmed more. On a 103B model, Latin-script languages drop about 0.7% vs FP16, non-Latin-script about 1.9%.
  - Automatic metrics hide the damage: Japanese automatic −1.7% vs human-judged −16.0%; French −0.3% vs −16.6%.
  - Math −13.1%, human-judged hard prompts −10.5%, LLM-as-judge −25.9%.
  - W8A8 sometimes *helps*: +1.3% average for a 35B model.
  - [arXiv 2407.03211](https://arxiv.org/abs/2407.03211)
- **Calibration language** (arXiv 2601.18306, Jan 2026): post-training quantization usually calibrates on English only. Prior work shows the damage is worst for low-resource and non-Latin-script languages, and non-English calibration gives better perplexity. [V snippet] — [arXiv 2601.18306](https://arxiv.org/abs/2601.18306)
- Calibration data matters for both quantization and pruning (Williams & Aletras, arXiv 2311.09755). [V title] — [2311.09755](https://arxiv.org/abs/2311.09755)
- **Pruning vs quantization for small LMs** (Findings EMNLP 2025): pruning disproportionately hurts long-tail and typologically distant languages (Arabic, Thai, Chinese). The authors recommend quantization over pruning for SLMs. [V snippet] — [ACL Anthology 2025.findings-emnlp.645](https://aclanthology.org/2025.findings-emnlp.645.pdf)
- **Compressed multilingual transformers, Arabic + Indic** (Alshehhi et al., arXiv 2507.19699, 2025):
  - 4/8-bit quantization costs little accuracy on ArabicMMLU.
  - The paper warns that aggressive quantization introduces errors in morphologically complex languages like Arabic.
  - Low-resource cross-lingual representations are less redundantly encoded, so they are more sensitive to weight removal.
  - It cites (second-hand; underlying source not verified) higher hallucination and weaker syntax in 4-bit Arabic models.
  - [V snippet] — [arXiv 2507.19699](https://arxiv.org/abs/2507.19699)
- Arabic legal LLMs: adaptation vs quantization vs distillation compared (arXiv 2611.07988, 2026). [V title/snippet only] — [2611.07988](https://arxiv.org/abs/2611.07988)
- User's background doc `09_quantization.md` lists QLoRA (2305.14314), AWQ (2306.00978) and GPTQ (2210.17323). It also cites a NeurIPS 2026 poster: "quantization increases missed tool calls in small LMs". This shows behavioral degradation that accuracy benchmarks miss. [V from the local doc] — [GPTQ 2210.17323](https://arxiv.org/abs/2210.17323), [AWQ 2306.00978](https://arxiv.org/abs/2306.00978)

### Inferences
- The "automatic metrics understate, humans see 16%" gap is exactly what a fine-grained error metric is built to close. MorphEvalHeb can show whether 4-bit damage concentrates in specific families, for example bound-clitic letters (ם/ל/מ cases 6, 8, 11) or gender suffixes, where one token decides the outcome.
- Case 8 (DictaLM-3.0 margin +0.29 log-prob) and the other thin-margin decisions are the decisions that quantization noise is most likely to flip. That is a testable, mechanistic prediction: the thinner the bf16 margin on a confirmed error pair, the more often 4-bit flips it.
- Distillation: DictaLM-3.0-1.7B is a *continued pretrain + post-train* of Qwen3-1.7B, and Qwen3's small models were trained by strong-to-weak distillation (per the Qwen3 report [M], [arXiv 2505.09388](https://arxiv.org/abs/2505.09388)). So "small = distilled" is a confound in any size comparison within Qwen3.

### Gaps
- No paper found that measures quantization damage on Hebrew specifically, or on agreement/morphology in generated text for any language.
- The effect of MLX's quantization (group-wise affine, round-to-nearest by default) vs GGUF k-quants vs AWQ on non-English text has not been compared in the literature found.
- Effect of distillation on morphology: no source found.

---

## 3. Base vs instruct faithfulness in summarization; does English-centric summarization SFT harm Hebrew?

### Takeaway
In English summarization, instruction tuning improves faithfulness and makes output more extractive, and model family matters more than base vs tuned. Whether English-dominant SFT harms Hebrew morphology in summaries is untested. The minimal-pair evidence in §1 suggests a small grammatical cost.

### Cited Findings
- **Hallucinations Leaderboard** (arXiv 2404.05904, 2024) [V snippet]:
  - Instruction-tuned variants score higher on faithfulness (XSum, CNN/DM included) than their base models.
  - Factuality results are mixed.
  - Llama-2 base answers from parametric memory instead of the supplied context; the chat model follows the context.
  - Model family matters more than base vs tuned.
  - [arXiv 2404.05904](https://arxiv.org/abs/2404.05904)
- Instruction-tuned small LLMs produce more extractive summaries (fewer novel n-grams), which the authors tie to fewer hallucinations (arXiv 2311.18041). [V snippet] — [2311.18041](https://arxiv.org/abs/2311.18041)
- Zhang et al., "Benchmarking LLMs for News Summarization" (arXiv 2301.13848, TACL 2024): instruction tuning, not model size, drives zero-shot summarization quality. [M] — [2301.13848](https://arxiv.org/abs/2301.13848)
- **Superficial alignment hypothesis.** Most of alignment's effect is on the style of a small set of tokens. URIAL in-context prompts let base models match aligned ones (Lin et al., "The Unlocking Spell on Base LLMs", arXiv 2312.01552 [M]; LIMA, arXiv 2305.11206 [M]). This is the standard way to get a base model to summarize without SFT. — [2312.01552](https://arxiv.org/abs/2312.01552); [2305.11206](https://arxiv.org/abs/2305.11206)
- Running RL directly on a base model can increase "instruction hallucination" (arXiv 2512.20061, content moderation, not summarization). [V snippet] — [2512.20061](https://arxiv.org/abs/2512.20061)
- In small multilingual models, instruction-tuned variants have fewer critical failures (infinite generation, spurious code) in non-English languages than zero-shot base prompting (arXiv 2503.01611). [V snippet] — [2503.01611](https://arxiv.org/abs/2503.01611)

### Inferences
- **Extractiveness confounds every base vs instruct comparison.** Instruct models copy more, and copied spans cannot carry agreement errors. A naive "instruct has fewer Hebrew errors" result could be pure copying. Every design below must normalize by *abstractive* tokens (novel n-grams vs the source) and/or control the compression ratio.
- Project evidence that compression is causal (case 9: −11.40 margin swing under the full 9-story article) suggests post-training's length and brevity preferences may themselves cause errors. That can be tested by fixing summary length across checkpoints.

### Gaps
- No study found that compares base vs instruct summary faithfulness in Hebrew, Arabic, or any morphologically rich language.
- No direct test found of "SFT on English summaries harms Hebrew morphology".

---

## 4. Repairs: merging, task/language vectors, ReFT, steering, constrained decoding

### Takeaway
Weight-space merging (chat vectors, task arithmetic, layer swapping, WiSE-FT-style interpolation) is the best-supported cheap way to trade language competence against instruction following. Results are inconsistent across sizes. Language-neuron steering reliably changes *which* language comes out but rarely improves *quality*. No precedent was found for constraining decoding with a morphological analyzer to enforce agreement in an LLM. That is an open niche, with an old Hebrew-parsing precedent for using agreement as a filter.

### Cited Findings
- **Chat vector** (Huang et al., arXiv 2310.04799, ACL 2024): add (instruct − base) weights to a continually pretrained model to give it instruction following without instruction data. [V snippet / M id] — [2310.04799](https://arxiv.org/abs/2310.04799)
- **Recent language-adaptation merging work** [V snippets]:
  - ElChat (Hu et al., arXiv 2412.11704, TMLR 2025): adapting a *chat* model on target-language text damages chat ability; merging with the source chat model recovers much of it.
  - EstLLM (arXiv 2603.02041): a chat vector restores English instruction following and reasoning after Estonian adaptation, with some regression.
  - Merge and Conquer (arXiv 2603.28263): linear and task-arithmetic merges work best for Basque, Galician, Catalan and Spanish.
  - DIPLomA (Findings EMNLP 2025): adapt the base model, then delta-merge to add instruction following.
  - CantoneseLLM v2 (arXiv 2609.06970): a chat-vector merge helped at 8B but hurt a 30B-A3B MoE.
  - Links: [2412.11704](https://arxiv.org/abs/2412.11704), [2603.02041](https://arxiv.org/abs/2603.02041), [2603.28263](https://arxiv.org/abs/2603.28263), [DIPLomA](https://aclanthology.org/2025.findings-emnlp.1355.pdf), [2609.06970](https://arxiv.org/abs/2609.06970)
- **Layer swapping** for cross-lingual transfer: swap the top/bottom layers of a language expert into a task expert (Bandarkar et al., arXiv 2410.01335, ICLR 2025). [M] — [2410.01335](https://arxiv.org/abs/2410.01335)
- **Alignment-tax mitigation by weight averaging** of pre- and post-RLHF models (arXiv 2309.06256). [M]
- **Language-neuron and representation steering** [V snippets]:
  - "Language Arithmetics" (arXiv 2507.22608): neuron steering improves translation by up to 10%.
  - Sparse-dimension language control (arXiv 2510.07213).
  - Neural FOXP2 (arXiv 2602.00945): steering makes Hindi/Spanish the default output.
  - Against: activating or fine-tuning LAPE language neurons gives no significant downstream gain, under 1 point for low-resource languages (arXiv 2503.17456).
  - Links: [2507.22608](https://arxiv.org/abs/2507.22608), [2510.07213](https://arxiv.org/abs/2510.07213), [2602.00945](https://arxiv.org/abs/2602.00945), [2503.17456](https://arxiv.org/abs/2503.17456)
- **ReFT** (Wu et al., arXiv 2404.03592, 2024): low-rank interventions on hidden representations, 15–65× more parameter-efficient than LoRA. Cited in the user's `07_activation_engineering.md`. [V local doc / M] — [2404.03592](https://arxiv.org/abs/2404.03592)
- **Steering side effects.** The project's own pilot (2026-12-08) found that unrelated-word changes rise with steering scale. At x4, the m2f repair vector changed an unrelated word in 40% of sentences, vs 5% at baseline. The two papers that motivated that audit are cited in `cross_model_root_cause/README.md` §3. [V local] — `docs/research_leads/activation_steering_pilot/README.md`
- **Constrained decoding and morphology** [V snippets]:
  - Lexically constrained MT into Czech: 46% of baseline constrained-model errors are agreement errors, because forcing a term breaks agreement with its context (arXiv 2106.12398).
  - Hebrew parsing: agreement information used as a filter fixed the parser's agreement errors (Goldberg & Elhadad, Computational Linguistics 2013, J13-1007).
  - Grammar-constrained decoding (arXiv 2502.05111) masks tokens via an automaton. It is a plausible host for agreement constraints but has no morphology work. Reported cost: up to 37.5% added latency.
  - MorphBPE builds morphology into tokenization, not decoding.
  - Links: [2106.12398](https://arxiv.org/abs/2106.12398), [J13-1007](https://aclanthology.org/J13-1007.pdf), [2502.05111](https://arxiv.org/abs/2502.05111), [MorphBPE](https://openreview.net/pdf?id=d8WDMqDdky)
- **Fine-grained RLHF** (Wu et al., arXiv 2306.01693, NeurIPS 2023): one reward model per error category gives per-category gains, and reweighting the rewards shifts behavior predictably. This is a precedent for training against an error-typed signal such as MorphEvalHeb's 26 families. [V snippet] — [2306.01693](https://arxiv.org/abs/2306.01693)
- **DoLa** (Chuang et al., arXiv 2309.03883): contrastive decoding across layers. The project's own result: it fixed cases 1 and 2 and worsened case 8. [M id; V local]

### Inferences
- **Interpolating between base and instruct weights** (λ·instruct + (1−λ)·base) is a training-free repair and a diagnostic at once. The λ that minimizes per-family error, if it lies strictly inside (0, 1), would show post-training adds an error family that interpolation can dilute. This is the alignment-tax averaging result transplanted to Hebrew morphology.
- **DictaLM-3.0-1.7B gives a natural 2×2 merge design.** Qwen3-1.7B-Base, Qwen3-1.7B (post-trained), DictaLM-3.0-1.7B-Base and DictaLM-3.0-1.7B-Instruct are all public (verify exact HF repo names). So "DictaLM base + Qwen3 chat vector" can be built and compared against the official DictaLM instruct model. This separates "Hebrew continued pretraining" from "post-training" as error sources.
- **MorphEvalHeb could serve as a per-family reward or rejection-sampling filter.** Best-of-N with the 363M verifier as the scorer is training-free and runs on the Mac. It is the inference-time version of Fine-Grained RLHF. A constrained-decoding variant could use Dicta's morphological tagger (DictaBERT-joint) to check gender/number agreement between subject and verb at each token boundary and backtrack. No precedent was found, so it is novel but engineering-heavy.

### Gaps
- No published use of a morphological analyzer as an online decoding constraint for agreement in LLM generation.
- No ReFT application to morphology or agreement found.
- Merging results have not been evaluated on morphological correctness. Every paper found used task benchmarks (MMLU, IFEval, translation).

---

## 5. Has anyone used a fine-grained, error-typed metric to audit post-training stages? Novelty claim + concrete study designs

### Takeaway
I found no work that audits which post-training stage introduces which typed generation error, in any language, let alone Hebrew morphology. The closest pieces are:
- per-category reward models (Fine-Grained RLHF);
- base vs instruct minimal-pair comparisons (MultiBLiMP, the Ukrainian study);
- quantization studies with coarse human ratings (Marchisio).

"Which post-training stage introduces which Hebrew morphology error family" therefore looks novel. Searches on per-error-type checkpoint audits returned nothing direct, so this is absence of evidence, not proof. Every design below fits one 48 GB Apple-silicon Mac.

### Cited Findings
- A targeted search for per-error-type audits across SFT/RLHF checkpoints returned only adjacent work: Fine-Grained RLHF, Okapi, and a multilingual counterfactual-generation error taxonomy (arXiv 2601.00263) with no checkpoint comparison. [V] — [2306.01693](https://arxiv.org/abs/2306.01693), [2601.00263](https://arxiv.org/abs/2601.00263)
- **Public stage-separated checkpoints exist.**
  - Tülu 3 (Lambert et al., arXiv 2411.15124 [M]) releases Llama-3.1-8B → Tülu-3-SFT → Tülu-3-DPO → Tülu-3 (RLVR). OLMo-2 releases the same SFT/DPO/Instruct chain.
  - MultiBLiMP already evaluated Tülu3-from-base (84.9 vs Llama3-8B base 86.9) [V].
  - This is the only family with *separate SFT, DPO and RL* checkpoints. Llama 3.1's Hebrew is weaker than Qwen3's or DictaLM's (not measured here).
  - [2411.15124](https://arxiv.org/abs/2411.15124)
- Gemma3 base vs IT shows the largest post-training drop on Hebrew agreement minimal pairs (−6.6 points at 27B) [V MultiBLiMP].

### Concrete study designs (ordered from cheapest)

**Shared protocol for all designs** (all numbers are planning estimates, not measurements):
- **Articles.** 150–200 Hebrew news articles disjoint from MorphEvalHeb training/calibration data. Reuse the benchmark articles behind the 525 confirmed errors only for Design A.
- **Prompt.**
  - Instruct checkpoints: the same Hebrew summarization prompt the benchmark used.
  - Base checkpoints: a URIAL-style 3-shot Hebrew prompt (article → summary). Apply it to the instruct checkpoints too, as a second condition, so that prompt format does not confound the stage effect.
- **Decoding.** Greedy, plus 3 samples at T=0.7. Fix summary length (max_new_tokens and an instruction such as "3 sentences"), because compression is a known cause (case 9).
- **Metrics.**
  - MorphEvalHeb verifier score.
  - 26-family detector counts, normalized per 1,000 **abstractive** tokens. Tokens are abstractive when they fall in n-grams not in the source; this controls for instruct models' extractiveness.
  - Novel-bigram ratio, compression ratio, language-confusion rate (non-Hebrew script share).
  - Human/LLM spot-confirmation of a stratified sample of detector hits per family, to estimate detector precision per checkpoint (the detector may be miscalibrated on base-model style).
- **Statistics.** Paired by article.
  - Per family: a mixed-effects Poisson/negative-binomial model with checkpoint as the fixed effect and article as the random effect, or a paired Wilcoxon test on per-article counts.
  - Holm correction across the 26 families.
  - Report every family with equal weight, with no severity ranking or weighting.

**Design A — Error-pair likelihood audit (teacher-forced, no generation; cheapest, most direct).** For each of the 525 confirmed errors:
- Take the real article, the summary prefix up to the error, and the (correct, erroneous) continuation pair.
- Compute the log-prob margin Δ = log p(correct) − log p(error) under each checkpoint of a family:
  - Qwen3-1.7B-Base / Qwen3-1.7B / DictaLM-3.0-1.7B-Base / DictaLM-3.0-1.7B-Instruct;
  - Qwen3-8B-Base / Qwen3-8B (thinking off).
- Precision variants for each: bf16, MLX 8-bit, MLX 4-bit, and 4-bit with group size 32 vs 64.
- Outputs:
  - per-family mean ΔΔ (instruct − base) and (4-bit − bf16), with bootstrap CIs;
  - the share of errors whose sign flips;
  - a test of the prediction that thin bf16 margins flip under quantization.
- Reuses the project's existing causal-tracing scoring code.
- Cost: about 525 × ~2k-token forward passes per checkpoint, roughly 10–20 min per 1.7B checkpoint and 1–2 h per 8B checkpoint on MPS/MLX. Under a day for about 12 checkpoint × precision cells.
- Caveat: most confirmed errors came from *other* models (GPT, Gemini, Ministral, etc.). This measures each checkpoint's *susceptibility* to known error forms, not the errors it would make itself.

**Design B — 2×2 "Hebrew pretraining × post-training" factorial at 1.7B (the novelty centerpiece).**
- Cells: {Qwen3-1.7B-Base, Qwen3-1.7B} × {no Hebrew continued pretraining, DictaLM-3.0 continued pretraining}, i.e. Qwen3 base, Qwen3 post-trained, DictaLM base, DictaLM instruct.
- Plus two merged cells:
  - DictaLM-Base + (Qwen3-1.7B − Qwen3-1.7B-Base), the chat vector;
  - λ-interpolation DictaLM-Base↔DictaLM-Instruct at λ ∈ {0, .25, .5, .75, 1}.
- Generation: 200 articles × 4 samples × about 9 checkpoints. That is about 7,200 summaries of ~150 tokens, roughly 1.1M tokens. At about 40–60 tok/s for 1.7B on MLX, about 5–8 h.
- Answers, per family:
  - Is the error introduced by Hebrew continued pretraining (main effect of row), by post-training (main effect of column), or by their interaction?
  - Does the instruct-vs-base error-rate curve over λ have an interior minimum (alignment tax)?
  - Does the chat vector reproduce Dicta's own instruct model's error profile?

**Design C — Stage-separated SFT → DPO → RL audit (Tülu 3 / OLMo-2).**
- Checkpoints: Llama-3.1-8B base → Tülu-3-8B-SFT → -DPO → final RLVR.
- MLX 8-bit to save time; also run 1 cell in bf16 to confirm 8-bit is harmless.
- 150 articles × 2 samples × 4 checkpoints, about 1,200 summaries, about 6–10 h at 8B.
- Answers which stage moves which family. The predictions come from §1–3, for example: SFT raises extractiveness, DPO/RL lowers diversity and strengthens frequency priors, so construct-state simplification (case 4) and morphological connective (case 8) families should rise.
- Caveat: these models' Hebrew ability may be too weak, and summaries may contain too many non-Hebrew tokens. Pilot on 20 articles first.
- A Gemma3-4B pt/it pair (largest MultiBLiMP IT drop) is a cheaper second family for a base/IT-only comparison.

**Design D — Quantization dose-response on the instruct model actually used.**
- Model: DictaLM-3.0-1.7B-Instruct and Qwen3-8B.
- Precisions: bf16 → MLX 8-bit → 6-bit → 4-bit (gs 64) → 4-bit (gs 32) → 3-bit; optionally GGUF Q4_K_M via llama.cpp.
- If an AWQ/GPTQ path runs on the Mac: Hebrew vs English calibration set, testing the 2601.18306 calibration-language finding on morphology.
- 150 articles × greedy only, so differences come only from the weights.
- Analysis:
  - the paired per-family error-count difference vs bf16, per precision step;
  - a per-article "first divergence token" analysis: where the quantized summary first departs from bf16, and whether it departs at morphologically loaded tokens (suffixes, bound clitics) more often than chance, checked with the Dicta tagger.
- Cost: under 1 day.

**Design E — Repairs evaluated with the same instrument.** On the checkpoint/precision cells with the most errors from B–D, compare per-family rates and side-effect rates under three repairs:
- (i) the best λ-interpolation;
- (ii) the project's gender steering vector at x4 (with its known side effects measured as in the discourse audit);
- (iii) Best-of-N (N=4–8) reranking by the MorphEvalHeb verifier.

Measure side effects with ROUGE/novel-n-gram drift vs the unrepaired summary, and unrelated-word change rate.

Caveat for (iii): Best-of-N with the same verifier as the judge is circular. Judge with held-out human/LLM confirmation, or with a different checker (HEntailment/HebNLI baselines already in the paper).

### Inferences
- **Recommended order: A (1 day), then B (2–3 days), then D (1 day).** C is conditional on a 20-article Hebrew-competence pilot.
- Design B's 2×2 is the strongest novel contribution. It is the only setup with public weights that separates "Hebrew-specific continued pretraining" from "English-centric post-training", and DictaLM is itself the model that produced the strongest confirmed case (case 8).
- What would count as a finding:
  - a family whose rate rises base → instruct with CI excluding 0 after Holm correction;
  - the same direction in Design A's ΔΔ, i.e. convergence across ≥2 tiers, as the project's own triangulation protocol requires.
- Null results are publishable too. "Post-training does not change Hebrew agreement error rates in generation, despite lowering minimal-pair accuracy (MultiBLiMP)" would itself contradict the minimal-pair literature.

### Gaps
- Exact Hugging Face repo names and the availability of DictaLM-3.0-1.7B **Base** were not verified in this pass. The arXiv abstract says base and chat variants exist.
- No measured throughput numbers for these models on this Mac. The cost estimates above are planning assumptions.
- Detector validity on base-model output (different style and length) is unknown. Per-checkpoint precision checks are needed before any per-family claim.
- Tülu 3 / OLMo-2 Hebrew competence is unknown. Without a pilot, Design C may be infeasible.
