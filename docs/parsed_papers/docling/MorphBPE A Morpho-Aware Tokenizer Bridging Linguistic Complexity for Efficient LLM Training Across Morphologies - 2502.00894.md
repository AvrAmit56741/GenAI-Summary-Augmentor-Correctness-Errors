## MorphBPE: A Morpho-Aware Tokenizer Bridging Linguistic Complexity for Efficient LLM Training Across Morphologies

## Ehsaneddin Asgari, Yassine El Kheir, Mohammad Ali Sadraei Javaheri

Qatar Computing Research Institute (QCRI), Doha; German Research Center for Artificial Intelligence (DFKI), Berlin; Technical University of Berlin. arXiv:2502.00894 (submitted 2 Feb 2025). Code: github.com/llm-lab-org/MorphBPE; tokenizer playground: tokenizer.llm-lab.org. MorphBPE is provisionally patented (U.S. Provisional Patent Application No. 63/679,403) and is reported as already deployed in Fanar, an Arabic-centric multimodal generative AI platform (FanarTeam et al., 2025).

## Abstract

Byte Pair Encoding (BPE) is the de facto tokenization method for LLMs but disregards morpheme boundaries, producing suboptimal segmentation especially in morphologically rich languages. The paper introduces MorphBPE, a morphology-aware extension of BPE that integrates linguistic structure into subword tokenization while preserving statistical efficiency. It also proposes two morphology-based evaluation metrics: (i) Morphological Consistency F1-Score, quantifying whether morpheme sharing and token sharing agree (relevant to LLM convergence), and (ii) Morphological Edit Distance, measuring alignment between morphemes and tokens (relevant to interpretability). Experiments on English, Russian, Hungarian, and Arabic, across 300M- and 1B-parameter LLMs, show MorphBPE consistently reduces cross-entropy loss, accelerates convergence, and improves morphological alignment scores. The authors describe it as fully compatible with existing LLM pipelines, requiring "minimal modifications for integration."

## 1 Introduction / Motivation

BPE's additive, greedy merge strategy suits concatenative morphology (e.g. English, where morphemes are linearly appended) but struggles with (a) non-concatenative/templatic root-and-pattern morphology (Arabic, Hebrew — meaning encoded via non-linear infixation) and (b) agglutinative languages with highly productive affixation (Turkish, Hungarian, Korean). The paper's running example: Arabic الرحمن (Al-Rahman, "The Merciful") can be mis-segmented by vanilla BPE into من (min, "whom") + ال (al, "the") + رح (an incomplete fragment) — a semantically unrelated frequent token (من) ends up standing in for part of a different word, increasing the burden on the model to reconstruct meaning.

Contributions, as stated by the authors:
1. **MorphBPE**, a morphology-aware LLM tokenizer extending BPE while remaining compatible with existing LLM training/inference pipelines (no architecture changes needed).
2. **Two linguistically informed evaluation metrics**: Morph.-Edit Distance Score (segmentation accuracy against morpheme boundaries) and Morph.-Consistency F1-Score (whether words sharing morphemes also share tokens, and vice versa — inspired by Marco and Fraser, 2024).
3. **Empirical LLM training evaluation**: MorphBPE vs. vanilla BPE on 300M- and 1B-parameter decoder LLMs across English, Russian, Hungarian, Arabic, showing lower training loss and faster convergence.

## 2 Method — the MorphBPE algorithm

**Core mechanism (Algorithm 1):** MorphBPE is vanilla BPE with one added constraint applied during *tokenizer training* (vocabulary construction), not at inference:

1. Initialize vocabulary with individual characters.
2. Segment the training corpus using (externally supplied) morphological segmentation.
3. While the number of merges < desired vocabulary size:
   a. Compute byte-pair frequencies (as in vanilla BPE).
   b. **Morph-aware step**: merge the most frequent byte pair *only if it does not cross a morpheme boundary* (i.e., candidate merges that would span two different morphemes are skipped/blocked, even if they are the single most frequent pair in the corpus).
   c. Update the vocabulary with the merged symbol.

This is the entire algorithmic difference from vanilla BPE: the merge-selection step is gated by morpheme-boundary information derived from a morphologically segmented corpus. Everything else (greedy frequency-based merging, resulting vocabulary format, downstream model-facing tokenizer API) is unchanged — which the paper states is exactly why it integrates into existing LLM pipelines "without modifications" at the *model* level. However, note this constrains which merges are *learned into the vocabulary* — the resulting MorphBPE vocabulary is a different set of tokens/merges than a vanilla-BPE vocabulary trained on the same corpus (the paper does not report vocabulary overlap numbers the way the SPLINTER paper does, but by construction many cross-morpheme merges that vanilla BPE would learn are excluded).

## 3 Datasets

**Morphological segmentation data** (four languages, chosen for distinct morphological typologies per Ge and Comrie, 2022):
- English — Fusional, low complexity
- Russian — Fusional, moderate complexity
- Hungarian — Agglutinative, high complexity
- Arabic — Root-based (Templatic), high complexity — included specifically to cover non-concatenative/root-and-pattern morphology, the same typological family as Hebrew.

English, Russian, and Hungarian segmentations come from the SIGMORPHON 2022 Shared Task on Morpheme Segmentation (Batsuren et al., 2022). Arabic segmentation is assembled from the Arabic Treebank (ATB), the Dialectal Segmentation Dataset, Quranic morphology data, plus 1M high-confidence segmentations of frequent Arabic surface forms produced with Farasa. All data cleaned/standardized; manually annotated segmentations split 80% train / 10% val / 10% test.

*Table 1 (dataset composition):*

| Language | Morphology type | # words | Avg. morphemes/word |
|---|---|---|---|
| Hungarian | Agglutinative | 930,312 | 3.22 |
| Russian | Fusional (moderate) | 784,212 | 3.84 |
| English | Fusional (low) | 571,495 | 2.33 |
| Arabic | Root-based (Templatic) | 1,395,835 | 2.50 |

**LLM training data**: FineWeb2 (Penedo et al., 2024), a multilingual corpus covering 1,000+ languages, chosen to guarantee enough tokens per language for Chinchilla-scaling-compliant training.

## 4 Evaluation metrics (intrinsic only — no downstream/extrinsic tasks run)

The paper explicitly scopes itself to *intrinsic* tokenizer evaluation, stating extrinsic (downstream-task) evaluation "is beyond the scope of this work."

1. **Fertility (φ)** — tokens generated relative to a whitespace baseline; compared against a strong multilingual baseline tokenizer, Bloomz (256K vocab). Lower fertility is conventionally read as "more efficient," but the paper explicitly argues this assumption is unreliable for agglutinative languages, where more tokens may be needed to represent morphological structure faithfully.
2. **Morph.-Edit Distance Score (μₑ)** — a new metric introduced in this paper: dynamic-programming pairwise alignment between a word's tokenization and its gold morpheme segmentation, order-preserving. Reported in raw (unnormalized) form as "average number of edits required."
3. **Morph.-Consistency F1-Score (μc)** — also new: precision = do words sharing tokens also share morphemes; recall = do words sharing morphemes also share tokens; F1 = harmonic mean. Computed with k-means clustering (k=100) of morphologically similar words, C=50 word pairs sampled per cluster, N=10 bootstrap resamples, reported as mean ± std.
4. **Cross-entropy loss of language modeling (l_c)** — standard LM training loss, used only to compare tokenizer/model pairs sharing identical vocabulary size (since vocab size affects the branching factor and thus raw cross-entropy comparability).

No downstream NLP task (QA, parsing, agreement classification, etc.) is evaluated anywhere in the paper — extrinsic evaluation is explicitly deferred to future work (see Limitations below).

## 5 Vocabulary size selection

Vocabulary sizes 8K–96K (8K increments) were swept per language, selecting the smallest size beyond which further increases produced no statistically significant improvement in morphological alignment (μₑ, via t-test on dev-set vocabularies). Result: Hungarian 24K, Russian 64K (diminishing returns beyond these), English and Arabic 96K (μₑ kept improving with larger vocabulary up to the tested ceiling).

## 6 Language model training setup

Two model sizes — 300M (small) and 1B (large) — decoder architectures, trained within the LLaMA-Factory framework. For each language, both vanilla BPE and MorphBPE tokenizers (same vocabulary size per language) were used to train models at both sizes, i.e. 4 models per language (2 tokenizers × 2 model sizes), all trained **from scratch** (tokenizer + model together, not fine-tuned from an existing checkpoint). Token budgets followed Chinchilla scaling: ≈6B tokens for the 300M model, ≈20B tokens for the 1B model. Training-loss curves reported in the paper (Figure 3) are shown over a ≈14B-token training window for clarity (trend reported as consistent throughout full training).

## 7 Results

**7.1 Morphological metrics and fertility.** MorphBPE achieves lower μₑ (morphological edit distance) and higher μc (morphological consistency) than vanilla BPE in every language tested, with a slight fertility increase. The gap is larger for Hungarian and Arabic (the more morphologically complex languages) than for English/Russian.

*Table 2 (Morph.-Consistency F1, mean ± std over bootstrap resamples):*

| Model | Precision | Recall | Morph.-Consistency F1 (μc) |
|---|---|---|---|
| English BPE (96K) | 0.00 ± 0.00 | 0.03 ± 0.02 | 0.00 |
| English MorphBPE (96K) | 0.20 ± 0.42 | 0.30 ± 0.06 | **0.24** |
| Russian BPE (64K) | 0.10 ± 0.32 | 0.06 ± 0.01 | 0.07 |
| Russian MorphBPE (64K) | 0.69 ± 0.48 | 0.33 ± 0.06 | **0.45** |
| Hungarian BPE (24K) | 0.08 ± 0.25 | 0.29 ± 0.04 | 0.13 |
| Hungarian MorphBPE (24K) | 0.98 ± 0.03 | 0.78 ± 0.07 | **0.87** |
| Arabic BPE (96K) | 0.00 ± 0.00 | 0.08 ± 0.03 | 0.00 |
| Arabic MorphBPE (96K) | 0.89 ± 0.31 | 0.53 ± 0.05 | **0.66** |

Vanilla BPE's consistency F1 is essentially 0 for English and Arabic at these vocab sizes — i.e. vanilla BPE almost never assigns consistent tokens to words sharing a morpheme at these settings. MorphBPE's gain is largest, in absolute and relative terms, for Hungarian (agglutinative) and Arabic (templatic) — the two higher-complexity typologies.

**7.2 Training cross-entropy loss.** MorphBPE produces consistently lower training cross-entropy loss than vanilla BPE across all four languages and both model sizes (300M and 1B), including English (the lowest-complexity language in the set). The improvement is described as more pronounced for morphologically richer languages. No numeric final-loss table is given — results are presented only as Figure 3 training curves (log-scale cross-entropy vs. training steps, 300M and 1B panels), with MorphBPE's curve visibly below vanilla BPE's for each language pair throughout training.

**7.3 Takeaway on fertility.** Despite MorphBPE having consistently *higher* fertility (more tokens per word) than vanilla BPE, it still yields lower training loss, better morphological consistency, and better interpretability — the paper's stated conclusion is that fertility is not a reliable standalone indicator of tokenizer quality for LLM training efficiency.

## Limitations (paper's own)

Stated in a dedicated Limitations section (§6):
- Evaluated on only four languages/typologies; the authors note future work should extend to more languages.
- **MorphBPE depends on the availability of morphological segmentation data for the target language**, which "is not yet accessible for all languages." The paper cites UniMorph and MorphyNet as partial, ongoing efforts to close this gap — Hebrew is not mentioned as covered or tested.
- **No extrinsic/downstream evaluation was performed in this paper.** The authors explicitly flag "the extrinsic evaluation of LLMs trained with MorphBPE, assessing their impact on higher-level capabilities" as "an important next step," i.e., not yet done. This means the paper reports no accuracy numbers on any downstream task — including no morphological-agreement-specific accuracy (gender, number, or otherwise) anywhere in the paper; all reported gains are intrinsic tokenizer-quality metrics (μₑ, μc, fertility) and LM training cross-entropy/convergence speed.

## Relevance note (not from the paper)

MorphBPE tested English, Russian, Hungarian, and Arabic — never Hebrew — so its gains for Arabic (same root-and-pattern/templatic morphology family as Hebrew) are the closest available evidence, not a direct result. Critically for this project, MorphBPE reports **no morphological-agreement-specific accuracy at all**; its own Limitations section explicitly defers extrinsic/downstream evaluation (which would include something like gender/number agreement accuracy) to future work, leaving only intrinsic metrics (μₑ, μc, fertility, training cross-entropy) as evidence. On the drop-in question central to `docs/research_leads/causal_tracing_pilot/README.md`'s next planned step: MorphBPE's one algorithmic change (Algorithm 1) gates the BPE *merge step during vocabulary training* on morpheme boundaries from a morphologically segmented corpus, meaning it produces a different trained vocabulary from vanilla BPE and, like SPLINTER, every experiment in the paper trains tokenizer and LM together from scratch — it is **not** demonstrated or usable as an inference-time retrofit onto DictaLM-3.0's or Qwen3-8B's existing fixed vocabulary/embeddings. Testing "does a real morphology-aware tokenizer repair more of the causally-confirmed cases (`exp25_tokenization_causal_test.py`) than the hand-forced splits did" with MorphBPE specifically would therefore require (a) Hebrew morphological segmentation training data, whose availability the paper itself flags as a general gap, and (b) retraining a tokenizer and at least a small model from scratch — the same structural cost SPLINTER carries, not a cheaper alternative to it.
