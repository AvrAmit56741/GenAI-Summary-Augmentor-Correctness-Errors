## Unpacking Tokenization: Evaluating Text Compression and its Correlation with Model Performance

## Omer Goldman, Avi Caciularu, Matan Eyal, Kris Cao, Idan Szpektor, Reut Tsarfaty

Bar-Ilan University; Google Research; Google DeepMind. ACL Findings 2024 (pages 2274–2286), arXiv:2403.06265 (submitted March 2024, revised 22 Jun 2024).

## Abstract

Despite it being the cornerstone of BPE, the most common tokenization algorithm, the importance of compression in the tokenization process is still unclear. This paper argues for the theoretical importance of compression — viewable as 0-gram language modeling where equal probability is assigned to all tokens — and demonstrates its empirical importance for downstream success of pre-trained language models. The authors control the compression ability of several BPE tokenizers by varying the amount of documents available during training, from 1 million documents down to a character-based tokenizer (equivalent to no training data at all), then pre-train English language models on those tokenizers and fine-tune on several tasks. There is a correlation between tokenizers' compression and models' downstream performance, suggesting compression is a reliable intrinsic indicator of tokenization quality. The correlation is more pronounced for generation tasks (over classification) and for smaller models (over large ones). Results replicate on Turkish, confirming they hold for languages typologically dissimilar to English.

## 1 Introduction

Tokenization is usually treated with less scrutiny than other parts of the LM pipeline, despite forming its foundation. It's unclear whether tokenization is even needed at all, and how much poor tokenization hurts performance, especially for non-English languages. Directly measuring tokenizer quality via extrinsic downstream performance requires expensive full pretraining runs for every tokenizer tested, which motivates finding a cheap *intrinsic* indicator. Prior intrinsic indicators include text compression (Sennrich et al. 2016, the original BPE paper) and segmentation overlap with a morphologically-segmented reference (Bostrom & Durrett 2020). This paper explicitly tests how well compression — as an intrinsic measure — predicts downstream (extrinsic) success, rather than treating the two as separately-used, uncompared evaluation styles as prior work had.

**Method**: control the tokenizer's compression ability directly by limiting its training-corpus *support* (amount of data it was trained on) — from 1 million supporting documents down to a single document, down to a character-level tokenizer (zero support/zero compression ability) — then pretrain decoder-only transformer LMs from scratch on each tokenizer and fine-tune on downstream tasks, holding everything else (architecture, data, model size) fixed. Tested 3 model sizes × 6 tokenizer-support levels × 2 languages (English, Turkish).

## 2 Theoretical Framing: Compression as 0-gram Language Modeling

Standard n-gram language modeling approximates P(xₖ|context) via n-gram frequency counts in a training corpus. A compressor can be viewed as a "0-gram" language model: the relevant context length is 0, and the probability of each token is not even a function of its own frequency — it's set uniformly to P(xᵢ) = |V|⁻¹ (inverse vocabulary size). Since BPE optimizes an approximation (albeit crude) of the actual downstream language-modeling objective by minimizing sequence length for a given vocabulary budget, doing better on this approximated objective should translate to better downstream performance. Shannon's source coding theorem further links achievable compression to the entropy of the data source; since LMs aim to decrease the entropy of the text distribution they model, the authors hypothesize this relationship is symmetric — BPE tokenizers that compress text well may also be inadvertently increasing its modelability (log-likelihood) under the eventual LM.

## 3 Experimental Setup

**Tokenizers**: 6 BPE tokenizers (32K vocab) trained with varying support: 1M-DOC, 1K-DOC, 100-DOC, 10-DOC, 1-DOC, and CHAR (character-level, zero support). Each initialized with the relevant alphabet/punctuation/foreign characters present in its respective documents.

**Models**: decoder-only transformer LMs at 3 sizes (1B, 128M, 10M parameters, excluding embedding-layer parameters since embedding size differs by tokenizer vocabulary).

**Data**: English models pretrained on the C4 train split. Turkish models (an agglutinative language with a higher morphemes-per-word ratio, chosen specifically to rule out an English-specific effect) pretrained on the Turkish portion of mC4, with only 3 tokenizer-support levels tested for cost reasons (1M-DOC, 10-DOC, CHAR).

**Tasks**: English — two classification tasks (QQP: duplicate-question detection; MultiNLI: natural language inference on an out-of-domain test split) and two generation tasks (XSum: single-sentence news summarization; QG-QA: question generation over SQuAD context+answer pairs). Turkish — one classification task (XNLI) and two generation tasks (XL-Sum; question generation over TQuAD).

**Illustrative example** (Figure 2, same sentence tokenized by all 6 English tokenizers): "This is about compressing tokenizers" — CHAR splits every letter; 1-DOC gives "_Th is _is _a b ou t _comp re ss ing _to k en i z ers"; 10-DOC improves slightly; ...; 1M-DOC compresses it to "_This _is _about _compress ing _token izers" — visibly fewer, longer, more linguistically coherent tokens as support increases.

## 4 Results

**Intrinsic (compression)**: reducing tokenizer support severely and *non-linearly* impairs compression. Measuring accumulated token length over all downstream dev sets relative to the 1M-DOC tokenizer (Table 1): 1K-DOC is only +2% longer, 100-DOC +12%, but 10-DOC is already +62% longer, 1-DOC +121%, and CHAR +323% longer. Most of the damage concentrates at the low-support end — reducing support by 3 orders of magnitude from 1M→1K barely hurts, but another 3 orders of magnitude (1K→1-DOC-equivalent territory) hurts dramatically.

**Extrinsic (downstream), English — full results (Table 2), all four tasks across three model sizes:**

| Tokenizer | 1B: QQP F1 | 1B: MultiNLI Acc | 1B: XSum RougeL | 1B: QG-QA RougeL | 128M: QQP F1 | 128M: MultiNLI Acc | 128M: XSum RougeL | 128M: QG-QA RougeL | 10M: QQP F1 | 10M: MultiNLI Acc | 10M: XSum RougeL | 10M: QG-QA RougeL |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1M-DOC | 88.02 | 88.24 | 47.71 | 33.09 | 82.13 | 85.33 | 45.68 | 27.66 | 71.65 | 78.62 | 40.92 | 22.43 |
| 1K-DOC | 87.38 | 88.32 | 47.53 | 32.95 | 82.29 | 85.45 | 45.83 | 27.37 | 69.97 | 79.94 | 40.69 | 22.13 |
| 100-DOC | 88.30 | 88.75 | 47.69 | 32.99 | 81.75 | 85.07 | 45.53 | 26.97 | 71.26 | 78.57 | 41.05 | 21.59 |
| 10-DOC | 87.44 | 88.27 | 47.07 | 30.51 | 80.14 | 83.76 | 45.08 | 24.99 | 66.51 | 75.95 | 39.00 | 19.73 |
| 1-DOC | 86.07 | 86.67 | 46.33 | 28.42 | 78.71 | 82.30 | 44.43 | 23.9 | — | — | — | — |
| CHAR | 83.13 | 84.59 | 44.69 | 24.91 | 76.27 | 82.10 | 43.19 | 21.81 | — | — | — | — |

Generation-task scores (XSum, QG-QA) degrade more sharply and more consistently with reduced tokenizer support than the classification scores (QQP, MultiNLI), and the smallest model (10M) shows the steepest relative drops. Turkish results (reported separately) show the same qualitative pattern, most pronounced for generation tasks — confirming the finding is not an English-specific artifact.

**Intrinsic-extrinsic correlation**: Spearman's ρ computed per task per model size between tokenizer support and task performance. The correlation is statistically significant and generally strong, with the clear exception of classification tasks at the largest (1B) model size — i.e. the compression-quality effect is real but is most visible for generation and for smaller models, exactly where tokenization has the most "surface area" to affect many sequential decoding steps rather than a single classification decision.

## Conclusion

Compression is a theoretically motivated, empirically validated intrinsic indicator of tokenization quality — it correlates with downstream performance, especially for generation tasks and smaller models, and this holds across two typologically distinct languages (English, Turkish). Building better-compressing tokenizers is therefore a fruitful avenue for improving overall LM performance, with the authors noting this conclusion may extend to other modalities as well.

## Relevance note (not from the paper)

This paper's core finding — that compression quality matters *most* for generation tasks specifically — directly informs how to read SPLINTER (Gazit et al. 2025): SPLINTER *reduces* compression (more tokens per word) in nearly every setting tested, in exchange for morphological transparency, but was only evaluated on BERT-style encoder tasks (QA, parsing, segmentation), never on generation. Whether SPLINTER's morphological-transparency gain outweighs its compression cost specifically for *generative* Hebrew tasks — which is exactly where this paper's finding says the compression penalty should bite hardest — is an open, untested question.
