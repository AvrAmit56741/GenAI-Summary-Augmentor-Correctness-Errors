# Post-training summarizers with factual-consistency rewards (2022–2026), and a Hebrew / MorphEvalHeb version

Scope note: compiled 2026-12-12. "Read" means more than the abstract was read (full HTML or PDF); "abstract" means only the abstract or a search snippet was seen. Some arXiv ids carry 2026 dates (26xx.xxxxx). They were taken from arXiv pages or search results and are reported as found. Items marked "from prior knowledge" were not re-fetched in this session; their arXiv ids should be spot-checked before they go into the paper.

## 1. Which papers use NLI / QA / factuality metrics as RL rewards or DPO preference signals for summarization faithfulness, and what did they gain?

### Takeaway
The approach is well established in English. Three main families exist: (a) on-policy RL with a learned entailment reward, where RLEF (ACL 2023) is the reference result; (b) DPO on pairs ranked by a factuality metric, an LLM judge or decoding strategy (MPO, FeedSum/SummLlama, multi-metric DPO, TrueBrief, CPO); (c) contrastive or unlikelihood training on synthetic or annotated negatives (CLIFF, FactPEGASUS, span-level unlikelihood). GRPO with a faithfulness reward has been applied to summarization only marginally (dialogue summarization, blog-level ablations). The recent GRPO + faithfulness work is mostly in RAG, QA and reasoning. Reported gains are large on the metric used for training and smaller on held-out judges. The cost is usually informativeness, extractiveness or length.

### Cited Findings
**On-policy RL with an entailment reward**
- RLEF (Roit et al., Google, ACL 2023; read). PPO-style RL on T5-Base/Large/XXL. The reward is the log-probability of "entailment" from a T5-XXL NLI classifier (Honovich et al. 2022, ANLI-trained), with the document as premise and the summary as hypothesis. It is given only at EOS. A sequence-level KL to the SFT anchor is used, and the reward is (1−α)·r_NLI + α·r_KL with α swept over 0.1–0.8. XSum, T5-XXL: NLI 63.9 (SFT) → 94.7 (RLEF_L, α=0.1) and 83.2 (RLEF_H, α=0.2). Q² rose from 41.1 to 54.8. ROUGE-1 fell from 45.3 to 41.8. Length fell from 21.7 to 17.7 tokens. Density (extractiveness) rose from 0.79 to 0.98. Human attribution rose from 27.3% to 56.6% (100 samples × 3 raters). The T5-Base policy "hacked" the reward by writing summaries about half the reference length; Large and XXL changed length only slightly — [arXiv 2306.00186](https://arxiv.org/abs/2306.00186), [HTML](https://arxiv.org/html/2306.00186v1)
- RLEF's own trade-off statement: "improved consistency may come at the cost of less informative or more extractive summaries". Lower α and higher temperature both gave higher NLI and lower ROUGE — [arXiv 2306.00186](https://arxiv.org/abs/2306.00186)
- Precedents for this setup: learning to summarize from human feedback ([Stiennon et al. 2020, arXiv 2009.01325](https://arxiv.org/abs/2009.01325), from prior knowledge) and RLAIF, which uses AI preference labels and includes summarization ([Lee et al. 2023, arXiv 2309.00267](https://arxiv.org/abs/2309.00267), from prior knowledge). An earlier line used entailment rewards in RL summarization and combined NLI with ROUGE rewards, as described in the faithfulness survey — [arXiv 2203.05227](https://arxiv.org/pdf/2203.05227)

**DPO / preference optimization with metric- or model-derived pairs**
- MPO (Choi et al., EMNLP 2024). No human labels and no external metric. Chosen = beam-search (deterministic) summary, rejected = temperature-sampled summary of the same model. The stated rationale is that deterministic decoding stays closer to the source. The authors report that it beats models trained on human preferences — [arXiv 2409.18618](https://arxiv.org/abs/2409.18618), [ACL](https://aclanthology.org/2024.emnlp-main.1048)
- Multi-metric preference learning (Ye, Santos-Rodriguez, Simpson; listed as Findings EMNLP 2025, arXiv v1 dated May 2026). Summary pairs come from different decoding strategies and are scored by several "weak" factuality metrics. Pairs on which the metrics disagree strongly are dropped. DPO on the rest gives "consistent factuality gains" from encoder-decoder models to modern LLMs, and smaller models approach larger ones (abstract) — [arXiv 2605.26840](https://arxiv.org/abs/2605.26840), [ACL PDF](https://aclanthology.org/2025.findings-emnlp.940.pdf)
- FeedSum / SummLlama3-8B (Song et al., NAACL 2025). Multi-dimensional LLM feedback (faithfulness, completeness, conciseness). SFT and DPO are compared. Feedback quality, dimensionality and granularity all matter. The DPO-trained 8B model is preferred over Llama3-70B-Instruct (abstract) — [arXiv 2410.13116](https://arxiv.org/abs/2410.13116)
- TrueBrief (Lakara, Shi, Silavong, JPMorgan; Dec 2025; read). Qwen2.5 at 0.5B/1.5B/3B (one 7B run). Chosen = gold summary. Rejected = injected hallucinations: an LLM swaps a spaCy named entity (intrinsic), or Llama-3.1-8B paraphrases 1 sentence, 50% or 100% of the text with unsupported content (extrinsic). DPO settings: β=0.5, LoRA r=16, lr 1e-4, 10 epochs, best checkpoint by validation faithfulness. Gains are small: at 0.5B, faithfulness 0.64→0.66; at 3B, SFT 0.71 vs DPO 0.70; the DPO advantage over SFT shrinks as models grow. One rejected response per prompt beat multi-negative variants (Add-DPO, PL-DPO, Sep-DPO). Uncontrolled injection can teach style instead of faithfulness. Faithfulness falls as summaries get longer, so a balanced score combines faithfulness with completeness — [arXiv 2601.04212](https://arxiv.org/html/2601.04212)
- Contrastive Preference Optimization with probing-based training on the LESSON dataset, news summarization: significant factual-consistency gains in automatic and human evaluation (snippet) — [ACL Findings EMNLP 2024](https://aclanthology.org/2024.findings-emnlp.648.pdf)
- Detector-guided preference optimization for clinical summarization: a hallucination detector drives revision, and (original, revised) becomes the DPO pair (snippet) — [arXiv 2605.28910](https://arxiv.org/pdf/2605.28910)
- F-DPO: flips misordered pairs so the chosen answer is never less factual, and adds a margin for factual-vs-hallucinated pairs (snippet) — [arXiv 2601.03027](https://arxiv.org/abs/2601.03027)
- DPO on HaluEval (reference answer chosen, hallucinated rejected), 21K pairs, Qwen2.5-0.5B-Instruct: held-out hallucination rate 85.5% → 37.7% (snippet; QA, not summarization) — [arXiv 2609.11878](https://arxiv.org/pdf/2609.11878)
- Factuality DPO outside summarization (from prior knowledge): FactTune, DPO with FActScore-based or confidence-based preferences for long-form factuality ([Tian et al., arXiv 2311.08401](https://arxiv.org/abs/2311.08401)); FLAME, factuality-aware alignment ([arXiv 2405.01525](https://arxiv.org/abs/2405.01525)); FactAlign, sentence-level fKTO for long-form factuality ([arXiv 2410.01691](https://arxiv.org/abs/2410.01691))

**Contrastive / unlikelihood on negatives**
- CLIFF (Cao & Wang, EMNLP 2021): contrastive learning against synthetic negatives made by entity swap, mask-and-regenerate and source-conditioned regeneration — [arXiv 2109.09209](https://arxiv.org/abs/2109.09209) (from prior knowledge)
- FactPEGASUS (Wan & Bansal, NAACL 2022): factuality-oriented pre-training objective plus contrastive fine-tuning with perturbed negatives — [arXiv 2205.07830](https://arxiv.org/abs/2205.07830) (from prior knowledge)
- Span-level fine-tuning (Huang et al., Oct 2025): GPT-4o annotates hallucinated spans in LLM summaries. Gradient ascent, unlikelihood training and task-vector negation are compared on those spans; unlikelihood training was the most effective (abstract; no numbers on the abstract page) — [arXiv 2510.09915](https://arxiv.org/abs/2510.09915)

**GRPO / "verifier reward" era (2025–2026)**
- GRPO for multi-role dialogue summarization, with a reward mixing ROUGE, BERTScore, model-based factual-consistency and preference proxies: factual faithfulness gains on SAMSum (snippet) — [arXiv 2604.17188](https://arxiv.org/abs/2604.17188)
- RSAT (table reasoning, 1–8B): SFT then GRPO on a composite reward built around NLI faithfulness. Removing the faithfulness reward drops faithfulness from 0.97 to 0.03 (snippet) — [arXiv 2605.00199](https://arxiv.org/abs/2605.00199)
- TruthRL: GRPO with a ternary reward (+1 correct, 0 abstain, −1 hallucination) (snippet) — [arXiv 2509.25760](https://arxiv.org/abs/2509.25760)
- FaithRL: outcome-only GRPO can reinforce unfaithful reasoning steps. It adds step-level faithfulness rewards plus information-gain and repetition penalties against hacking (snippet) — [arXiv 2602.05897](https://arxiv.org/abs/2602.05897)
- Grounded answers with verifiable rewards on Qwen3-4B/8B: SFT→DPO before GRPO beat the reverse order. GRPO hurt short-form answers (about −9.7%) and helped long-form ones (about +4.2%) (read, via the user's background doc) — [arXiv 2506.15522](https://arxiv.org/abs/2506.15522)
- Blog-level GRPO ablation on Reddit TL;DR with Qwen2.5-0.5B: faithfulness terms raised faithfulness but made outputs longer (not peer-reviewed) — [yuvrajsingh.io](https://yuvrajsingh.io/posts/reddit-summarization-posts-grpo/)

### Inferences
- The strongest evidence for "metric as reward works" is RLEF: about +31 NLI points and about 2× human attribution. It used an 11B policy and an 11B NLI reward. At small scale (T5-Base) the same recipe hacked length. A 1.7B Hebrew policy sits closer to the small-model regime, so length and extractiveness guards are mandatory, not optional.
- Small-model DPO with injected negatives (TrueBrief) gave small gains (about +2 points) that vanished by 3B. The likely reason is that injected errors are easy to tell from model-natural errors. This favors MorphEvalHeb's real error pairs and on-policy sampled pairs over purely injected pairs.
- Filtering pairs by agreement across several metrics (2605.26840) is a cheap way to make the preference signal robust. MorphEvalHeb plus the project's existing HEntailment/HebNLI/BERTScore baselines could serve as the "multiple imperfect metrics".

### Gaps
- Per-paper numbers for MPO, FeedSum, CPO, 2605.26840 and 2510.09915 were not read (abstracts only).
- No head-to-head comparison of PPO vs DPO vs GRPO on the same faithfulness reward in summarization was found.

## 2. Has anyone done this for Hebrew or another morphologically rich / non-English language, or for morphology/agreement errors specifically?

### Takeaway
No published work was found that post-trains a summarizer (RL or preference optimization) with a faithfulness reward in Hebrew. None was found for any language that uses a morphology-error-family verifier as reward, or that targets agreement, binyan, construct-state or clitic errors with DPO or RL in generation. The closest neighbors are: Hebrew agreement-error injection for translation QE (classifiers only, no RL); multilingual NLI-based faithfulness without a confirmed RL component; and token-weighted DPO for English/Chinese grammatical error correction. Novelty therefore looks strong, but "not found" in about 20 searches is not proof of absence.

### Cited Findings
- HeSum: the Hebrew abstractive summarization benchmark (10K professional summaries). It fine-tunes mLongT5 only, with no RL or preference training. The fine-tuned model showed repetition and copying; GPT models were more abstractive — [arXiv 2406.03897](https://arxiv.org/abs/2406.03897), [ACL Findings 2024](https://aclanthology.org/2024.findings-acl.381/)
- DictaLM 2.0: DPO on UltraFeedback translated to Hebrew. Noted language switching mid-conversation. Alignment is general, not faithfulness or morphology — [arXiv 2407.07080](https://arxiv.org/abs/2407.07080)
- DictaLM 3.0: its DPO stage mixes English and Hebrew preference data, with the Hebrew part translated from English. The pairs target response language and model identity, not agreement or faithfulness (snippet) — [arXiv 2602.02104](https://arxiv.org/abs/2602.02104)
- Hebrew translation QE (Siani, Kernerman, Kernerman, Mar 2026): injects controlled gender/number agreement errors into English→Hebrew MT output to train BERT/XLM-R QE classifiers. No RL or DPO — [arXiv 2603.11743](https://arxiv.org/abs/2603.11743)
- Multilingual faithfulness (45 languages; Findings ACL 2023): uses a multilingual NLI signal to improve faithfulness. In the snippet RL appears only as a cited alternative, so its method is filtering/control, not RL (unconfirmed) — [ACL Findings 2023](https://aclanthology.org/2023.findings-acl.220.pdf)
- Other non-English RL for summarization found: a sentiment-consistency composite reward over 10 languages (not factuality) ([arXiv 2606.08940](https://arxiv.org/pdf/2606.08940)); a fine-grained RL reward for Chinese–Vietnamese cross-lingual summarization based on word correlation, not faithfulness ([Springer FITEE](https://link.springer.com/article/10.1631/FITEE.2300296))
- Edit-wise Preference Optimization (EPO; Liang et al., COLING 2025; read): for GEC in English and Chinese. Pairs differ in a few tokens (minimal edits), and plain DPO "assumes all tokens contribute equally", which fails here. EPO puts higher reward weight on edit-span tokens and even more on the first ("pivot") token of each span. Negatives are the sampled correction with the largest edit distance from gold. A simulation where the pivot token alone was corrected and the rest regenerated gave +6.7 / +5.2 F0.5 over plain token replacement — [ACL Anthology](https://aclanthology.org/2025.coling-main.229.pdf)
- Fine-grained MT reward from xCOMET error spans (token-level RL) beat sentence-level rewards and trained more stably (abstract; TACL 2026) — [arXiv 2411.05986](https://arxiv.org/abs/2411.05986), [TACL](https://aclanthology.org/2026.tacl-1.33.pdf)

### Inferences
- A defensible novelty claim: "first preference/RL post-training of a Hebrew summarizer for factual consistency, and first to use a morphology-aware, error-family-resolved verifier as reward". Secondary claim: first DPO on real (not injected) model errors that are minimal morphological edits in a morphologically rich language.
- The DictaLM reports show that the Hebrew model makers ran only general, translated preference alignment. A Hebrew-native factuality preference set built from real errors would add to that, and could be released.

### Gaps
- Arabic-, Turkish-, Finnish- and Czech-specific searches gave nothing relevant. Searches were not exhaustive on Semantic Scholar or ACL Anthology full text.
- Workshop papers (for example ISCOL, SIGMORPHON, the MRL workshop) were not searched one by one; a final check there before claiming "first" is advised.

## 3. Reward hacking with learned faithfulness rewards: failure modes and mitigations

### Takeaway
There are three documented hacks: (1) shortening or emptying the summary; (2) copying from the source (extractiveness), which every entailment-style verifier rewards; (3) exploiting the reward model off-distribution. KL to the SFT anchor slows these hacks but does not remove them. The 2026 evidence is that copy and KL penalties only move the hack to short or empty answers. The best-supported fixes are: sentence-level credit for authored (non-copied) supported content; a completeness or coverage term next to faithfulness; agreement across several metrics; and held-out evaluators the policy never trains against.

### Cited Findings
- Shortening: a summarizer RL-trained against a summary-article faithfulness classifier learned very short outputs that the classifier scored well — Pang et al., "Reward Gaming in Conditional Text Generation", [ACL 2023](https://aclanthology.org/2023.acl-long.262.pdf) ([arXiv 2211.08714](https://arxiv.org/abs/2211.08714))
- Shortening and extractiveness in RLEF: T5-Base halved summary length. Density rose 0.79→0.98 even in the XXL model. α (KL weight) and temperature trade NLI against ROUGE — [arXiv 2306.00186](https://arxiv.org/html/2306.00186v1)
- Copying: "Copying Is Not Grounding" (Pham et al., Oct 2026). Copied sentences are nearly always "supported", so faithfulness rewards are hacked by copying. GRPO makes this worse because every sentence in an answer shares one advantage. A KL penalty and a copy penalty "either leave copying in place or push models toward shorter, emptier answers and refusals". Their fix, Authored-Sentence Credit (ASC), moves reward and advantage to sentence level. A sentence is credited only if it is authored (not copied), adds something beyond the question, and is supported. The authors report the only consistent improvement across 4 models and 5 corpora — [arXiv 2610.18442](https://arxiv.org/abs/2610.18442)
- Length in DPO: preference data with a small length skew still produced outputs about twice the data length. R-DPO adds a length-difference penalty (coefficient 0.01–0.05) — [Park et al., arXiv 2403.19159](https://arxiv.org/abs/2403.19159) (read, via the user's background doc 13)
- Faithfulness–length tension in small summarizers, handled with a balanced faithfulness + completeness score — [TrueBrief, arXiv 2601.04212](https://arxiv.org/html/2601.04212)
- Likelihood displacement: DPO on pairs whose two answers are very similar inside the model can lower the chosen answer's probability and move mass to a third, sometimes opposite, answer — [Razin et al., arXiv 2410.08847](https://arxiv.org/abs/2410.08847) (abstract, via the user's background doc 06). Directly relevant to minimal morphological pairs.
- Difficult or small-margin pairs can destabilize preference losses. One proposal: DPO on easy pairs, SFT on hard ones (snippet) — [arXiv 2602.00954](https://arxiv.org/html/2602.00954v1)
- Neural reward models invite hacking. DeepSeek-R1 avoided them for reasoning for that reason (background doc 06) — [arXiv 2501.12948](https://arxiv.org/abs/2501.12948)
- Reward-model overoptimization follows predictable curves against KL or best-of-n distance ([Gao et al., arXiv 2210.10760](https://arxiv.org/abs/2210.10760), from prior knowledge). Reward-model ensembles reduce overoptimization ([Coste et al., arXiv 2310.02743](https://arxiv.org/abs/2310.02743), from prior knowledge).
- Group-RL collapse diagnostics in TRL logs: `reward_std`, `frac_reward_zero_std`, entropy, mean completion length. With nearly binary rewards use ≥8 generations per prompt (background doc 06; [TRL GRPO docs](https://huggingface.co/docs/trl/en/grpo_trainer))

### Inferences (specific to MorphEvalHeb)
- **The verifier's blind spots are the attack surface.** The verifier was trained largely on morphology-aware augmented errors. A policy can drift into error kinds outside the 26 families (omission, entity swaps it never saw, hedged non-claims) or into copying. Expect a high P(faithful) on copied sentences, since copied text is entailed by construction.
- **Specific hacks to test for:** (a) copying sentences verbatim from the article; (b) very short, generic summaries; (c) avoiding risky morphology (dropping verbs and connectives, choosing forms that do not show gender or number, such as infinitives or nominalizations), which lowers the detector's error rate without making summaries more faithful; (d) leaving out content (P(faithful) does not measure coverage).
- **Mitigation stack:**
  - KL β>0, which unlike the GRPO default of 0 is needed here.
  - A length window penalty relative to the SFT length.
  - A novel n-gram or copy-rate floor, or better, ASC-style sentence credit.
  - A coverage or completeness term, for example a QA-based or LLM-judge check that a reference's key facts appear.
  - A min- or ensemble-aggregate over verifier seeds or folds.
  - Evaluation with metrics the policy never sees (HEntailment and HebNLI NeoDictaBERT baselines, a GPT judge, humans).
  - All 26 families keep equal weight in any per-family term, per the project rule.
- Because the verifier is learned, the right term is "RL from a learned verifier", not RLVR. A rule-checkable subset (for example gender/number agreement checked against a morphological analyzer of the source entity) could make part of the reward truly verifiable.

### Gaps
- No study was found that measures reward hacking of a morphology- or grammar-oriented verifier in particular. The "avoid risky morphology" hack is a hypothesis.
- No AlignScore-as-reward hacking study was found.

## 4. Error-type-targeted preference data: span / minimal-pair DPO, contrastive, unlikelihood. Which is closest to using the 525 real error pairs plus injected errors?

### Takeaway
The closest published analogues are EPO (token-weighted DPO on minimal edits, GEC) and span-level unlikelihood on annotated hallucination spans (2510.09915, where unlikelihood was best). The 525 pairs are minimal pairs, so plain sequence-level DPO is risky (likelihood displacement, weak gradient on a one-token difference). Use edit-weighted DPO or token-level DPO, keep a chosen-side NLL/SFT term, and mix in on-policy pairs that differ by more.

### Cited Findings
- EPO: higher weight on edit-span tokens and higher still on the pivot token; it outperforms DPO on English and Chinese GEC — [COLING 2025](https://aclanthology.org/2025.coling-main.229.pdf)
- Span-level unlikelihood beat gradient ascent and task-vector negation for summary faithfulness with span annotations — [arXiv 2510.09915](https://arxiv.org/abs/2510.09915)
- Unlikelihood training, the original formulation — [Welleck et al., arXiv 1908.04319](https://arxiv.org/abs/1908.04319) (from prior knowledge)
- Token-level DPO (TDPO) — [Zeng et al., arXiv 2404.11999](https://arxiv.org/abs/2404.11999) (from prior knowledge)
- CLIFF contrastive negatives (entity swap, mask-regenerate) — [arXiv 2109.09209](https://arxiv.org/abs/2109.09209) (from prior knowledge)
- Injected negatives are sensitive to how they are built: uncontrolled injection teaches style; a single rejected response per prompt worked best — [TrueBrief, arXiv 2601.04212](https://arxiv.org/html/2601.04212)
- The cheapest good DPO pair is an edited, approved answer (chosen) against the model's original (rejected). DPO mostly lowers the rejected answer's probability, so the chosen behavior must already exist after SFT (background doc 06, citing [TRL DPO docs](https://huggingface.co/docs/trl/en/dpo_trainer))
- Likelihood displacement with near-identical pairs — [arXiv 2410.08847](https://arxiv.org/abs/2410.08847)

### Inferences
- **Mapping to project assets.** Each of the 525 confirmed errors gives a full-summary pair if the source document and the full summary are stored: rejected = original LLM summary; chosen = the same summary with the erroneous form replaced by the correct form. This is the "human correction" pair type, and it is real model-natural error, not injection. The morphology augmentation pipeline can multiply pairs by applying family-specific edits to faithful summaries of new documents.
- **Loss choice.** EPO-style edit-weighted DPO is the closest fit. The edit span is known exactly (the erroneous token vs the corrected one), and the "pivot" is the first differing subword. Add a chosen-side NLL term (DPO+NLL / RPO-style) against displacement. A cheap control is unlikelihood on the erroneous span alone, per 2510.09915.
- **Off-policy caution.** The 525 errors come from about 14 other LLMs, so they are off-policy for DictaLM-3.0. DPO on off-policy rejects mostly suppresses strings the policy may never produce. Use real pairs to seed the method and to evaluate, and build the bulk of training data from the policy's own samples, with corrected versions as chosen.
- **Equal severity.** All 26 families are weighted equally in pair sampling, for example stratified to equal counts per family where data allow. No severity-weighted margins. Note that the fine-grained MT paper (2411.05986) uses severity mappings; that part should not be copied.

### Gaps
- How many minimal pairs DPO needs to move a specific error family is unknown; no source gives a minimum.
- EPO's exact weight values and margin over DPO were not extracted (only the first pages were read).

## 5. Can the multi-label detector give a dense, per-error-family reward (fine-grained RL)? Precedents?

### Takeaway
Yes, with clear precedents for dense or fine-grained rewards: FineGrainedRLHF (per-sentence or per-segment rewards for different error categories), token-level MT rewards from xCOMET spans, sentence-level credit in ASC, span-level pseudo-rewards for DPO/PPO (ICLR 2026), and step-level faithfulness rewards in FaithRL. No precedent was found for a per-morphological-family reward. The detector is summary-level multi-label, so at first it gives a reward vector (one component per family), not token-dense credit. Token density needs span localization: sentence-level scoring, or a span-tagging head.

### Cited Findings
- Fine-Grained RLHF (Wu et al., NeurIPS 2023): separate reward models for error categories (irrelevance, factual error, incompleteness) at sub-sentence or sentence density, combined in PPO — [arXiv 2306.01693](https://arxiv.org/abs/2306.01693) (from prior knowledge)
- Token-level MT rewards from xCOMET error spans beat sentence-level rewards and trained more stably — [arXiv 2411.05986](https://arxiv.org/abs/2411.05986)
- Span-level reward maps from natural-language critiques, converted into token-level pseudo-rewards for DPO and PPO (ICLR 2026) — [OpenReview PDF](https://openreview.net/pdf/a9821c721f942c1437ced59f36bcffafdc8774f1.pdf); related Text2Grad — [arXiv 2505.22338](https://arxiv.org/abs/2505.22338)
- Sentence-level reward and advantage for faithfulness (ASC) — [arXiv 2610.18442](https://arxiv.org/abs/2610.18442)
- Step-level faithfulness rewards for small reasoning models — [arXiv 2602.05897](https://arxiv.org/abs/2602.05897)
- Unsloth / TRL guidance: a rubric of small verifiable rewards rather than one all-in-one score (background doc 06; [Unsloth RL guide](https://unsloth.ai/docs/get-started/reinforcement-learning-rl-guide))

### Inferences
- **Simplest per-family dense signal.** Split the summary into sentences and run verifier + detector per (document, sentence). Reward = mean over sentences of P(faithful), minus a constant penalty per flagged family per sentence, with the same constant for all families. This gives sentence-level credit like ASC and FineGrainedRLHF without a new model.
- **True token density.** Train a token-classification head on NeoDictaBERT using the augmentation pipeline's known edit positions. Spans are free, because the pipeline knows where it edited. Then use the edit-weighted DPO or token-level PPO advantage. This head would itself be a contribution.
- **GRPO aggregation.** Sum the components with equal weights. Do not use multi-objective weighting that prioritizes families. Log per-family flag rates as diagnostics, not as weights.

### Gaps
- Whether the current detector is calibrated at sentence level, given it was trained at summary level, is unknown; it must be checked before using it per sentence.
- No source on the stability of vector-valued rewards with many sparse components (26 families, mostly zero) in GRPO.

## 6. Concrete experiment designs for one 48 GB Apple-silicon Mac and a 1.7B–4B Hebrew model

### Takeaway
Run the experiments in order of cost. First, best-of-N reranking with MorphEvalHeb (no training; measures how much the reward can buy and where it is hackable). Second, on-policy DPO with verifier-ranked pairs (cheap and stable). Third, edit-weighted minimal-pair DPO on the real plus injected morphology pairs (the most novel). Last and optional, short GRPO with a guarded composite reward (most expensive, hackable). Evaluate every arm with held-out judges never used in training.

### Cited Findings (inputs that set the design)
- MLX DPO trap: the installed `MLXDPOConfig` inherits lr **2e-4** from the base config unless set explicitly. DPO papers and TRL use 1e-6, and about 1e-5 for adapters. Set beta=0.1 and set every parameter explicitly, because three MLX implementations have different defaults. Serve the adapter unmerged, or merge at 16-bit: a DPO update merged into a 4-bit base can be rounded away (background doc 06, source: `/Users/amit.avraham/PycharmProjects/nrt_explorer/nrt_chatbot/docs/post_training/06_rl_dpo_ppo_grpo.md`)
- GRPO settings from that doc: `num_generations` 8; `loss_type="dapo"` or `dr_grpo` (they remove length bias); lr 1e-6 to 1e-5; usually ≥300 steps before the reward rises. The only MLX speed figure found (secondary) was about 0.02 GRPO steps/s on Qwen3-0.6B, against 4.7 steps/s for SFT. Plan for overnight to multi-day runs (background doc 06; [Unsloth guide](https://unsloth.ai/docs/get-started/reinforcement-learning-rl-guide), [mlx-lm-lora](https://github.com/Goekdeniz-Guelmez/mlx-lm-lora))
- Order SFT → DPO → GRPO beat the alternatives on Qwen3-4B. GRPO hurt short answers. Summaries are mid-length, which is in between — [arXiv 2506.15522](https://arxiv.org/abs/2506.15522)
- Hebrew summarization data: HeSum, 10K pairs (news, professional summaries) — [arXiv 2406.03897](https://arxiv.org/abs/2406.03897), [GitHub](https://github.com/OnlpLab/HeSum)
- Pair-construction recipes: decoding-strategy pairs (MPO, [2409.18618](https://arxiv.org/abs/2409.18618)); multi-metric agreement filter ([2605.26840](https://arxiv.org/abs/2605.26840)); one rejected per prompt ([2601.04212](https://arxiv.org/html/2601.04212))

### Inferences: experiment plan (all cost figures are unmeasured estimates)

**Common setup**
- **Policy:** DictaLM-3.0 1.7B instruct, 4-bit or bf16 with LoRA r=16. Replicate on Qwen3-1.7B or 4B to show the method is not tied to one model.
- **Data:** HeSum train documents for training prompts; HeSum test plus a second-domain set (if any Hebrew non-news documents are available) for evaluation. Exclude every document that appears in MorphEvalHeb's 4,024-pair benchmark or the verifier's training data, to avoid leakage.
- **Reward:** verifier P(faithful), plus the detector's per-family flags at equal weights, plus guards (length ratio to the SFT output, within [0.7, 1.3]; novel bigram rate ≥ the SFT model's 10th percentile).
- **Held-out evaluation:**
  - (a) HEntailment and HebNLI NeoDictaBERT baselines, already in the repo; note they share the encoder, so their independence is partial.
  - (b) The GPT-5.4-mini zero-shot judge from the paper's prompt appendix.
  - (c) A blind human A/B test on 100–150 summary pairs (base vs trained), labeling every error by family with equal weight.
  - (d) ROUGE/BERTScore against references, coverage/density/novel n-grams (Grusky-style), length.
  - (e) A per-family error count from human annotation, compared with the detector's counts. This measures whether the detector is being gamed.
- **Report:** a reward-vs-held-out curve (Gao-style) across checkpoints.

**E1: Best-of-N reranking (no training).** N=8 samples for 500 test documents; pick the argmax of the reward.
- **Cost:** about 4K generations with a 1.7B model plus 4K verifier passes. Roughly a few hours on MPS/MLX (unmeasured).
- **Outputs:** the reward ceiling, the human-judged gain, and whether argmax picks shorter or more extractive summaries. If it does, the reward is hackable before any RL.

**E2: On-policy verifier-ranked DPO.**
- **Pairs:** for 2–4K training documents, sample 4–8 summaries. Chosen = highest reward, rejected = lowest. Keep a pair only if: the margin in P(faithful) is ≥0.3; HEntailment agrees on the order (multi-metric filter); the length ratio is in [0.8, 1.25] (length balance, R-DPO as a fallback); and density is not higher in the chosen summary than in the rejected one (anti-copy filter).
- **Training:** DPO with β=0.1, lr 5e-6 to 1e-5 (LoRA), 1–3 epochs.
- **Cost:** generation dominates, roughly 16–32K samples, overnight-scale; DPO itself takes hours.
- **Arm 2b:** MPO-style beam-vs-sampled pairs with no verifier. This control asks whether the verifier adds anything over decoding-based self-preference.

**E3: Morphology minimal-pair DPO (the most novel arm).**
- **Data:** the 525 real pairs turned into full-summary pairs where source and summary are available, plus N_inj injected pairs per family on the policy's own faithful outputs (equal count per family, for example 50–100 per family, about 1.3–2.6K in total).
- **Arms:**
  - (i) vanilla DPO;
  - (ii) EPO-style edit-weighted DPO (weight the edit span and its first subword);
  - (iii) DPO + chosen NLL;
  - (iv) unlikelihood on the erroneous span only;
  - (v) SFT on the corrected summaries only.
- **Split:** hold out the real pairs by source model and by document (for example 20%) as the test set for "does it fix real error families". Report the per-family error rate on held-out policy samples, human-checked.
- **Watch:** chosen log-prob (displacement), and global fluency (perplexity on held-out Hebrew text).
- **Cost:** small data, so training takes minutes to an hour per arm. Evaluation sampling dominates.

**E4: GRPO with a guarded composite reward (optional).**
- **Settings:** 300–500 steps, 8 generations, max 200 completion tokens, `dr_grpo` or `dapo` loss, KL β around 0.02–0.05 (not 0), starting from the E2 checkpoint.
- **Reward:** sentence-level verifier credit; copied sentences (above a high n-gram overlap) get 0 credit (ASC-like); per-family penalty at equal weight; length window; a coverage term (for example an LLM-judge or QA check against the reference's key facts on a subset, or a cheap embedding recall of reference sentences).
- **Cost:** at the cited secondary rate (0.02 steps/s at 0.6B) a 1.7B model may need about 1+ day for 300 steps. Measure on 10 steps first.
- **Ablation:** remove each guard in turn to document the hack it prevents, giving a reward-hacking table for the paper.

**E5 (stretch): Token-level family tagger.** Train a span head on augmentation edit positions and use it for token-weighted DPO or GRPO advantages. This gives a dense per-family reward, which has no precedent found.

**Success criteria**
- On held-out judges, not on MorphEvalHeb: human-judged errors per summary go down; completeness is not lower; density and length stay within ±10% of the base model; general Hebrew quality is preserved (a small Hebrew benchmark or a perplexity check).
- MorphEvalHeb gains without held-out gains count as evidence of hacking, and are themselves a reportable finding.

**Circularity safeguards**
- The training reward uses verifier seed A. The evaluation uses verifier seed B (a different fold or seed) plus non-MorphEvalHeb judges.
- The human annotators do not see which system wrote which summary.

### Gaps
- No measured throughput on this Mac for DictaLM-3.0-1.7B generation or for MLX DPO/GRPO. All time estimates above are unmeasured. Run a 10-step pilot first.
- Whether the 525 real errors come with stored full summaries and source documents (needed for full-summary pairs) was not checked in the repo.
- Which DictaLM-3.0 sizes have instruct checkpoints that load in MLX-LM was not verified.
