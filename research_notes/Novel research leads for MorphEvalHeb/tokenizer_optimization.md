# Tokenizer optimization for morphologically rich (Semitic) languages and its effect on factual errors and factuality evaluation

Scope note: research done 2026-12-08 with about 16 search/fetch calls. Items marked "(background, not re-verified this session)" are well-known papers whose URLs come from prior knowledge and were not opened in this session. Everything else was found in this session.

## Q1. Morphology-aware tokenization methods and measured effects on morphological correctness / downstream quality for Semitic languages

### Takeaway
Morphology-aware tokenizers for Hebrew and Arabic exist and give small, consistent gains on language modeling and understanding tasks (SPLINTER, MorphBPE). But the only direct test of morphological *generation* in Arabic (Morphemes Without Borders, LREC 2026) finds tokenizer-morphology alignment "not necessary nor sufficient". No paper found measures the effect of any tokenizer on *factual* or morphological errors in generated summaries. That gap is open.

### Cited Findings
- **SPLINTER** (Gazit, Shmidman, Shmidman, Pinter; Findings of ACL 2025). A reversible pre-tokenization step that linearizes non-concatenative Hebrew/Arabic words by repeatedly removing single letters, so BPE or UnigramLM can find root/template units. A Splinter Hebrew BERT-base trained on DictaBERT's corpus vs DictaBERT: QA F1 72.9 → 74.4, EM 63.6 → 65.4, syntax LAS 89.0 → 89.0 (no change), prefix segmentation 99.1 → 99.3 (">20% error reduction"). Compression is slightly worse (BPE-128K Hebrew tokens per word 1.146 → 1.165). Code: github.com/MeLeLBGU/Splintering — [arXiv 2503.14433](https://arxiv.org/html/2503.14433v2)
- **MorphBPE** (Asgari et al.; arXiv Feb 2025, Findings of ACL 2026). Limits BPE merges to within morpheme boundaries at training time and leaves inference unchanged. Tested on English, Russian, Hungarian and Arabic with 300M/1B models: lower cross-entropy and better morphological alignment. Introduces the Morphological Consistency F1 and Morphological Edit Distance metrics. Used in the Fanar Arabic LLM. Provisionally patented — [arXiv 2502.00894](https://arxiv.org/html/2502.00894v1); [ACL Anthology 2026.findings-acl.2068](https://aclanthology.org/2026.findings-acl.2068.pdf); [Fanar](https://arxiv.org/pdf/2501.13944)
- **Morphemes Without Borders** (Alakeel, Qwaider, Aldarmaki, Alqahtani; LREC 2026). Scores Arabic and multilingual tokenizers against gold morpheme boundaries, then tests 7 instruction-tuned LLMs on generating new root-pattern forms. Finds that tokenizer morphological alignment is "not necessary nor sufficient for morphological generation". Dataset and code released. (The abstract page gives no per-model numbers.) — [arXiv 2603.15773](https://arxiv.org/abs/2603.15773); [LREC 2026.lrec-1.923](https://aclanthology.org/2026.lrec-1.923/)
- **Samo & Merlo (Feb 2026)**. Studies tokenization of Turkish and Modern Hebrew verb paradigms. A multilingual model with character-level tokenization fails to capture Hebrew non-concatenative morphology. A monolingual model with morpheme-aware segmentation does well — [arXiv 2602.05648](https://arxiv.org/html/2602.05648v1)
- **Unigram vs BPE**. "Rethinking Tokenization for Rich Morphology: The Dominance of Unigram over BPE and Morphological Alignment" (2025) reports Unigram beating BPE for morphologically rich languages — [arXiv 2508.08424](https://arxiv.org/pdf/2508.08424)
- **Why do LMs perform worse for morphologically complex languages?** (COLING 2025). Tokenization quality explains part of the cross-language gap across 22 languages. Morphological alignment is higher for agglutinative than for fusional languages — [ACL Anthology 2025.coling-main.441](https://aclanthology.org/2025.coling-main.441.pdf)
- **Evaluating Morphological Alignment of Tokenizers in 70 Languages** (2025) — [arXiv 2507.06378](https://arxiv.org/html/2507.06378v1)
- **H-Net** (Hwang, Wang, Gu, 2025). A byte-level model with learned dynamic chunking that matches or beats a BPE Transformer when compute and data are matched, with much better character-level robustness (English pretraining) — [arXiv 2507.07955](https://arxiv.org/html/2507.07955v2). **H-Net++** applies it to Persian (Arabic script): 0.159 BPB reduction vs a BPE GPT-2-fa, and learned chunks align with morphology without supervision — [arXiv 2508.05628](https://arxiv.org/abs/2508.05628). No Hebrew or Arabic H-Net result was found.
- **TokSuite** (Altıntaş, …, Raffel; ICML 2026). 14 pretrained models that differ *only* in their off-the-shelf tokenizer (same data, architecture, budget and initialization), plus a multilingual robustness benchmark of real-world perturbations (English, Chinese, Farsi, Italian, Turkish; no Hebrew or Arabic) — [arXiv 2512.20757](https://arxiv.org/abs/2512.20757)
- Background (2023): Gueta, Goldman, Tsarfaty show morphologically driven tokenization improves Hebrew pretraining — [arXiv 2311.00658](https://export.arxiv.org/pdf/2311.00658)
- Background, not re-verified this session: ByT5 ([arXiv 2105.13626](https://arxiv.org/abs/2105.13626)), MEGABYTE ([arXiv 2305.07185](https://arxiv.org/abs/2305.07185)), Byte Latent Transformer ([arXiv 2412.09871](https://arxiv.org/abs/2412.09871)), SuperBPE ([arXiv 2503.13423](https://arxiv.org/abs/2503.13423)), BoundlessBPE ([arXiv 2504.00178](https://arxiv.org/abs/2504.00178)). In this session I found no Hebrew- or Arabic-specific results on morphological correctness for any of them.

### Inferences
- **Crowded:** proposing yet another morphology-aware tokenizer for Hebrew or Arabic (SPLINTER, MorphBPE, Unigram studies, 70-language alignment benchmarks). Pretraining a new LM is also out of reach on a consumer GPU. Do not pursue as a contribution.
- **Open:** every paper above measures perplexity, NLU tasks or intrinsic alignment. None measures factual or morphological errors in *generated summaries*. The project's finding (~57% of decisive letters fused into a larger token; "contributing factor, not sufficient cause") is in line with Morphemes Without Borders. It would be the first Hebrew replication of that finding on a generation/factuality task. Frame it as "Hebrew replication and extension to factual-error generation", not as a new tokenizer.
- **Lead A (cheap, about 1 day on CPU):** "Tokenizer-alignment vs error-rate" correlation across the project's generator models.
  - For each generator, compute on the error corpus: fertility, MorphBPE's Morphological Consistency F1 against a Hebrew gold segmenter (Dicta/YAP prefix segmentation), and the fraction of decisive letters isolated vs fused.
  - Correlate these with each model's rate of morphological factual errors (gender suffix ה, clitics ש/ו/ה/ב/ל/מ/כ).
  - Expect a weak or no correlation, matching Morphemes Without Borders. Either outcome is reportable.
  - Risk: few models (low n), confounded by model size and Hebrew training data.
- **Lead B (stretch, likely beyond budget):** fine-tune SPLINTER-tokenized vs vanilla Hebrew BERT as a MorphEvalHeb backbone, to test whether the metric itself benefits. The SPLINTER Hebrew BERT is the comparison point if its weights are released (not verified).

### Gaps
- Whether any Hebrew byte-level or H-Net model exists (none found).
- Per-model numbers for Morphemes Without Borders: the abstract page lacks them, and the PDF was not read.
- Whether the SPLINTER Hebrew BERT checkpoint is public (only the code repo was confirmed).

## Q2. Tokenizer adaptation / vocabulary expansion / transplantation, and evidence on error reduction

### Takeaway
Vocabulary expansion and zero-shot tokenizer transfer are mature (ZeTT, DictaLM 2.0). The evidence is about efficiency and benchmark parity, not error reduction. ZeTT provides a ready-made way to run the *same* model weights under a different tokenizer, a controlled intervention this project could use.

### Cited Findings
- **ZeTT, Zero-Shot Tokenizer Transfer** (Minixhofer, Ponti, Vulić; NeurIPS 2024). A hypernetwork predicts embeddings for any new tokenizer. Prior heuristic initializations often perform at chance in the zero-shot setting. Works for XLM-R and Mistral-7B, and the remaining gap closes with fewer than 1B tokens of continued training. Hypernetworks are released for XLM-R, Mistral-7B and TinyLlama. A hypernetwork trained for a base model also transfers to its fine-tunes — [arXiv 2405.07883](https://arxiv.org/html/2405.07883v2); [code](https://github.com/bminixhofer/zett)
- **DictaLM 2.0** (2024). Extends the Mistral tokenizer with Hebrew tokens and uses embedding distillation. 35B Hebrew words → about 95B tokens with the extended tokenizer — [arXiv 2407.07080](https://arxiv.org/html/2407.07080v1)
- **DictaLM (2023), background:** a new 56K BPE tokenizer at about 1.3 tokens/word for Hebrew, vs GPT-3's tokenizer at about 1.1 tokens per *character* — [arXiv 2309.14568](https://arxiv.org/pdf/2309.14568)
- **Dicta-LM 3.0** (Feb 2026). Hebrew/English family; the 24B model is built on Mistral-Small-3.1. Continued pretraining on about 100B Hebrew + 30B English tokens. Base models were chosen partly for a better Hebrew compression ratio. The search snippets do not show whether the tokenizer was extended — [arXiv 2602.02104](https://arxiv.org/abs/2602.02104)
- Background, not re-verified this session: WECHSEL ([arXiv 2112.06598](https://arxiv.org/abs/2112.06598)) and FOCUS ([arXiv 2305.14481](https://arxiv.org/abs/2305.14481)) are embedding-initialization methods for vocabulary transfer.

### Inferences
- **Natural experiment already in the project:** Dicta-LM 3.0 24B and Ministral/Mistral-Small share a Tekken-family lineage, but continued Hebrew pretraining changes the weights. If 3.0 kept Tekken unchanged, then the *tokenizer is held fixed while Hebrew exposure varies*. Do errors that persist under heavy Hebrew training point to tokenization rather than data scarcity? That needs the 3.0 tokenizer to be verified first (see Gaps). The project's exp48/exp49 DictaLM scripts appear to be heading this way.
- **Lead C (ZeTT swap, medium cost):** take TinyLlama or Mistral-7B with the released ZeTT hypernetwork and swap in a Hebrew-native tokenizer (for example the DictaLM-2 or NeoDictaBERT vocabulary). Re-score the project's minimal pairs (correct vs morphologically wrong word in context) under both tokenizers and check whether the preference for the correct form changes.
  - Same backbone, only the segmentation changes: this is a fairly clean causal manipulation.
  - Compute: Mistral-7B scoring in 4-bit on Apple silicon is feasible. Do not generate; scoring only.
  - Risk: the zero-shot embeddings add noise, so a null result may only mean poor transfer. Control by reporting perplexity parity on held-out Hebrew text first.

### Gaps
- Whether Dicta-LM 3.0 extended the Mistral/Tekken vocabulary: not confirmed. Check the HF tokenizer config locally.
- No paper found measuring factual or morphological *error rates* before and after vocabulary expansion for Hebrew or Arabic.
- Jais and ALLaM tokenizer papers were not searched this session.

## Q3. Causal estimates of tokenization bias, under-trained tokens, token tax / fertility vs accuracy

### Takeaway
There are now validated tools to (a) estimate causally how much having a subword in the vocabulary raises a string's probability (a regression-discontinuity design, RDD, Lesci et al., ACL 2025), (b) detect under-trained "glitch" tokens (Magikarp, EMNLP 2024), and (c) show that fertility predicts accuracy (Token Tax). None has been applied to Hebrew morphological minimal pairs or to factual errors. That is the most novel and feasible gap for this paper.

### Cited Findings
- **Causal Estimation of Tokenisation Bias** (Lesci, Meister, Hofmann, Vlachos, Pimentel; ACL 2025). Defines tokenization bias as the change in a string's log-probability when its subword is or is not in the vocabulary.
  - Method: an RDD on the subword rank around the vocabulary cutoff K. This is valid for bottom-up tokenizers with a fixed vocabulary size, and the estimate is local to subwords near the cutoff.
  - Result: in-vocabulary status can raise the probability of a string's characters by up to 17x in small models.
  - Code: github.com/pietrolesci/tokenisation-bias — [arXiv 2506.03149](https://arxiv.org/html/2506.03149v1); [ACL 2025.acl-long.1374](https://aclanthology.org/2025.acl-long.1374)
- **Fishing for Magikarp** (Land & Bartolo, Cohere; EMNLP 2024). Detects under-trained tokens with tokenizer analysis (excluding partial UTF-8 and unreachable tokens), weight indicators (unembedding cosine, embedding norm) and prompt verification. Verification on the top ~2% of candidates confirms most highly under-trained tokens. Code: github.com/cohere-ai/magikarp — [arXiv 2405.05417](https://arxiv.org/abs/2405.05417); [EMNLP 2024.emnlp-main.649](https://aclanthology.org/2024.emnlp-main.649)
- **The Token Tax** (Lundin et al.; AfricaNLP 2026). Across 10 LLMs on AfriMMLU (16 African languages), fertility predicts accuracy: each extra token per word costs about 8–18 pp of accuracy. Reasoning models shrink the gap — [arXiv 2509.05486](https://arxiv.org/html/2509.05486)
- Fertility has blind spots; the Single Token Retention Rate is proposed as an alternative — [arXiv 2510.09947](https://arxiv.org/pdf/2510.09947v2)
- **Exact byte-level probabilities** (Phan et al.; ICLR 2025). A tokenized LM and its byte-level equivalent can give substantially different next-byte predictions ("tokenization bias"). The Byte-Token Representation Lemma removes the bias at inference with no training and O(1) model runs. Code from facebookresearch — [arXiv 2410.09303](https://arxiv.org/abs/2410.09303v2). Follow-up on cross-tokenizer likelihoods for distillation (ICLR 2026) — [arXiv 2512.14954](https://arxiv.org/pdf/2512.14954)

### Inferences
- **Lead D (highest novelty-to-cost; the main recommendation): "Magikarp meets Hebrew morphology."** Directly tests the project's Tekken/נבגדים under-trained-token hypothesis.
  - For each generator tokenizer (Tekken/Ministral, Llama-3, Qwen, Gemma, DictaLM), run Magikarp's indicators over all Hebrew-containing tokens and byte-fallback pieces.
  - For each error pair, record whether the correct form's tokens are under-trained (low embedding norm or high indicator score) compared with the wrong form's.
  - Test across the whole error set, not one case: are correct forms systematically more under-trained than the substituted wrong forms, compared with matched control words the model got right?
  - Compute: weight-only indicators, minutes per model on CPU or MPS. Only loading the embedding/unembedding matrices is needed, which avoids the CrowdStrike/ollama issue.
  - Risk: Hebrew tokens in Tekken may simply be rare rather than glitchy, and with ~14 pairs the statistical power is low, so the analysis must be scaled to the full error set.
- **Lead E (Hebrew RDD replication, medium cost):** apply Lesci et al.'s code to Hebrew. Take Hebrew subwords near the vocabulary cutoff of a model with a published merge list (BPE), and estimate how vocabulary membership shifts the probability of inflected forms (for example the feminine form with ה vs the masculine form).
  - This turns "contributing factor" into a causal effect size for Hebrew.
  - Caveat: RDD needs many models or checkpoints trained with known vocabulary ranks. Lesci et al. trained their own small models, so feasibility depends on reusing their released checkpoints, which are probably English-only (unverified). Likely too heavy unless their setup includes multilingual data.
- **Lead F (Token Tax inside a summarization error audit):** regress each model's Hebrew morphological-error rate on its Hebrew fertility. The project already has the fertility numbers. Cheap, but n is about the number of generator models, so it is descriptive only.

### Gaps
- Whether Lesci et al. released multilingual checkpoints suitable for a Hebrew RDD (not checked).
- No Magikarp results published for Hebrew tokens specifically (none found).

## Q4. Tokenization effects on evaluation metrics: does a metric's tokenizer fertility predict its failure on morphological errors?

### Takeaway
There is partial prior work for n-gram metrics: a Tsarfaty-lab ACL 2025 paper shows that proper tokenization repairs metric–human correlation for fusional languages, and ROUGE correlates *negatively* in Hebrew. No work found ties the tokenizer fertility of a *neural fact checker* to its failure on morphological factual errors. This is the most natural novelty claim for MorphEvalHeb (4.30 vs 1.00–1.24 tokens/word).

### Cited Findings
- **Beyond N-Grams: Rethinking Evaluation Metrics and Strategies** (Mondshine, Paz-Argaman, Tsarfaty; ACL 2025 main). Across 8 languages from 4 typological families, n-gram metrics correlate less with human judgments for fusional languages. "Proper tokenization can significantly mitigate this issue for morphologically rich fusional languages, sometimes even reversing negative trends." The paper cites Paz-Argaman et al. (2024) finding negative ROUGE–human correlation for Hebrew — [arXiv 2507.08342](https://arxiv.org/abs/2507.08342v1)
- **SemEval-2025 Task 3 (span hallucination detection):** a system paper attributes harder Arabic detection to morphological complexity and reports gains from dependency parsing. It does not test tokenization — [arXiv 2504.18639](https://arxiv.org/html/2504.18639)
- **Robustness of models to non-canonical tokenization is language-dependent** (Ghosh & Jyothi, July 2026). 27 languages; average relative drops of 23.7% (Llama-3.1-8B), 11.4% (Qwen3-8B), 9.9% (Gemma-3-12B). Higher-fragmentation languages are significantly more affected — [arXiv 2607.26831](https://arxiv.org/abs/2607.26831)

### Inferences
- **Lead G (core novelty for the metric section, cheap):** a controlled "metric tokenizer ablation".
  - Build the fact checker under 2–4 tokenizers of varying Hebrew fertility while holding the training data fixed. Two routes: (i) NeoDictaBERT vs mDeBERTa vs XLM-R, all fine-tuned on the same MorphEvalHeb data; or (ii) more causally, ZeTT-swap the XLM-R tokenizer (a hypernetwork exists) to a Hebrew-native vocabulary.
  - Report the detection rate on morphological error types as a function of (a) fertility and (b) whether the decisive letter is isolated in the metric's segmentation.
  - Key analysis: within one metric, compare detection when the decisive letter is a separate token vs fused. This is a *within-model* comparison that controls for the backbone.
  - Compute: base-size encoders fine-tune on MPS in hours.
  - Risk: fertility is confounded with pretraining-data language mix. Route (ii) reduces that confound.
- **Character-level baseline:** add chrF and a character-level edit check as a "morphology-blind-free" floor. If chrF already catches ה-suffix flips but misses meaning-level errors, that separates surface sensitivity from semantic understanding.
- **Crowdedness:** low. The n-gram side has been done (Mondshine et al.); the neural-fact-checker side has not.

### Gaps
- Per-language numbers in Mondshine et al. (full text not read; it is unclear whether Hebrew is among the 8 languages).
- No study found on BERTScore/AlignScore/SummaC tokenizer sensitivity for Hebrew or Arabic.

## Q5. Tokenizer-level interventions at inference (alternative segmentations, marginalization, token healing) as a fix

### Takeaway
LMs largely tolerate non-canonical tokenizations in English, but not equally across languages (Hebrew-type high-fragmentation languages are hit harder). Exact byte-level probability conversion removes tokenization bias at inference without training. Both give a usable *intervention* for a causal test: re-segment the correct word and see whether the model's preference for it changes.

### Cited Findings
- **Broken Tokens?** (Zheng et al.; NeurIPS 2025). Instruction-tuned models keep up to 93.4% of performance under random tokenizations and 90.8% under character-level tokenization across 20 benchmarks. Robustness falls with distance from canonical and is traced to instruction tuning. Character-level segmentation *helps* some string tasks (up to +14–15%, depending on version) — [arXiv 2506.19004](https://arxiv.org/abs/2506.19004v1)
- **Adversarial Tokenization** (2025). The true string probability should marginalize over all tokenizations. Approximated by sampling 128 tokenizations per edit distance; accuracy declines smoothly as tokenizations move away from canonical — [arXiv 2503.02174](https://arxiv.org/pdf/2503.02174)
- **Ghosh & Jyothi (2026).** Multilingual non-canonical sensitivity is large and fragmentation-dependent. LoRA training on diverse sampled tokenizations reduces it — [arXiv 2607.26831](https://arxiv.org/abs/2607.26831)
- **Phan et al. (ICLR 2025).** Byte-level conversion removes tokenization bias, and byte-level ensembling gives up to +3.7% — [arXiv 2410.09303](https://arxiv.org/abs/2410.09303v2). TokSuite notes this evaluation is much slower than standard evaluation — [arXiv 2512.20757](https://arxiv.org/pdf/2512.20757)

### Inferences
- **Lead H (segmentation intervention on minimal pairs; strongest causal design within budget):**
  - For each error case, take the generation context up to the decision point. Score log P(correct word) vs log P(wrong word) under (1) canonical tokenization, (2) a *morpheme-aligned* forced segmentation that isolates the decisive letter (for example ש as its own token, or the ה suffix split off), and (3) byte-level marginal probability via Phan et al.
  - If isolating the letter, or marginalizing, flips or substantially narrows the preference toward the correct form, tokenization is causally implicated. If preferences are unchanged, tokenization is ruled out as sufficient. That would confirm the "contributing factor, not sufficient cause" claim with an intervention rather than a correlation.
  - The "Sh-" name-prefix misparse is ideal: force the name as one unit (or a different split) and test whether the "that" reading disappears.
  - Compute: forward passes only, feasible for 7–24B in 4-bit with HF transformers on Apple silicon.
  - Risks: non-canonical inputs are themselves out of distribution (Ghosh & Jyothi), so a drop can reflect distribution shift. Include a control: random non-canonical splits of *non-decisive* letters, which should not change the preference.

### Gaps
- No published token-healing or marginalization study on Hebrew or Arabic generation errors (none found).

## Q6. Hebrew-specific resources (2024–2026)

### Takeaway
Hebrew has strong tokenization and segmentation resources (the Dicta family, SPLINTER code, DictaLM 2.0/3.0 tokenizers) that can serve as gold segmenters and as Hebrew-native vocabularies for swaps.

### Cited Findings
- SPLINTER code and Hebrew BERT comparison with DictaBERT — [arXiv 2503.14433](https://arxiv.org/html/2503.14433v2)
- DictaLM 2.0 extended tokenizer — [arXiv 2407.07080](https://arxiv.org/html/2407.07080v1); Dicta-LM 3.0 — [arXiv 2602.02104](https://arxiv.org/abs/2602.02104)
- Hebrew verb-paradigm tokenization study — [arXiv 2602.05648](https://arxiv.org/html/2602.05648v1)
- AlephBERT (background) — [arXiv 2104.04052](https://arxiv.org/pdf/2104.04052)

### Inferences
- Use DictaBERT/Dicta prefix segmentation (99%+ accuracy per the SPLINTER comparison) as the gold boundary for "is the decisive letter isolated?", replacing manual annotation of the 14 pairs. This lets the ~57% fused statistic be scaled to the full error set.

### Gaps
- YAP, HeBERT and NeoDictaBERT tokenizer details were not re-checked this session.

## Q7. What experiment would most convincingly show (or rule out) a causal tokenizer → factual error link?

### Takeaway
Use a two-part design. (1) A *within-model segmentation intervention* on minimal pairs (Lead H) for causality. (2) A *weight-based under-trained-token audit* (Lead D) for mechanism. Optionally add (3) a ZeTT tokenizer swap (Lead C) as a same-weights, different-vocabulary check. All are forward-pass or weight-only, so they fit one consumer GPU or Apple silicon.

### Cited Findings
- Interventional tooling exists: non-canonical tokenization robustness and marginalization ([arXiv 2506.19004](https://arxiv.org/abs/2506.19004v1), [arXiv 2503.02174](https://arxiv.org/pdf/2503.02174)), exact byte-level probabilities ([arXiv 2410.09303](https://arxiv.org/abs/2410.09303v2)), tokenizer swap ([arXiv 2405.07883](https://arxiv.org/html/2405.07883v2)), under-trained token detection ([arXiv 2405.05417](https://arxiv.org/abs/2405.05417)), and causal RDD estimation ([arXiv 2506.03149](https://arxiv.org/html/2506.03149v1)).
- The prior expectation is a weak link: Arabic alignment is "not necessary nor sufficient" ([arXiv 2603.15773](https://arxiv.org/abs/2603.15773)), while the multilingual fragmentation penalty is real ([arXiv 2607.26831](https://arxiv.org/abs/2607.26831); [arXiv 2509.05486](https://arxiv.org/html/2509.05486)).

### Inferences
- **Ranked leads (novelty × feasibility):**
  1. **H**: segmentation intervention + byte-level marginal on error minimal pairs, with a non-decisive-split control. Open, cheap, and directly causal.
  2. **D**: Magikarp under-trained audit of correct vs wrong forms across all generator tokenizers. Open and very cheap, and it generalizes the single Tekken/נבגדים case.
  3. **G**: metric-side tokenizer ablation, including within-metric isolated-vs-fused detection rates. Open and supports the MorphEvalHeb thesis directly.
  4. **C**: ZeTT swap on Mistral-7B. Medium cost; embedding-noise risk.
  5. **A / F**: correlational fertility and alignment vs error rate. Cheap but low-n and confounded; report as descriptive.
  6. **E**: Hebrew RDD. Most rigorous, but probably infeasible without suitable checkpoints.
- **Crowded / avoid:** new morphology-aware tokenizers (SPLINTER, MorphBPE, Unigram studies), fertility-only "token tax" papers, and pretraining byte-level models.
- **Writing framing:** "We provide the first interventional evidence on whether tokenization contributes to Hebrew morphological factual errors, and show that metric tokenization predicts evaluator blindness." Hedge either way. A null on H strengthens the "not sufficient" claim and matches Morphemes Without Borders.

### Gaps
- No existing paper links tokenization to factual errors or hallucination in morphologically rich languages (an extended search found none). This is good for novelty but means there are no direct baselines.
- Statistical power with ~14 annotated pairs is insufficient; the full error set is needed.
