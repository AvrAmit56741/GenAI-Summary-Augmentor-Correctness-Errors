## Exploring morphology-aware tokenization: A case study on Spanish language modeling

## Alba Táboas García, Piotr Przybyła, Leo Wanner

TALN Group, Universitat Pompeu Fabra, Barcelona; Institute of Computer Science, Polish Academy of Sciences, Warsaw; Barcelona Supercomputing Center (BSC); Catalan Institute for Research and Advanced Studies (ICREA). EMNLP 2025 (pages 30505–30518), Anthology ID 2025.emnlp-main.1552. Code/resources: github.com/Albalbalba/morphtokenizer (Apache-2.0).

## Abstract

This paper investigates to what extent integrating morphological information can improve subword tokenization and thus language modeling performance. The authors focus on Spanish, a language with fusional morphology, where subword segmentation can benefit from linguistic structure. Instead of relying on purely data-driven strategies like BPE, they explore a linguistically grounded approach: training a tokenizer on morphologically segmented data. They develop a semi-supervised segmentation model for Spanish, build gold-standard datasets to guide and evaluate it, then use the resulting tokenizer to pre-train a masked language model and assess performance on several downstream tasks. Results show improvements over a standard-BPE baseline, supporting the hypothesis that morphology-aware tokenization is a viable, principled alternative for improving language modeling.

## 1 Introduction / motivation

Subword tokenizers (BPE, WordPiece, Unigram, SentencePiece) are purely statistical/frequency-driven and are agnostic to internal word structure, so resulting subwords are frequently misaligned with morphological boundaries (Church, 2020). Prior work is split: some studies (Hofmann et al. 2020/2021, Klein & Tsarfaty 2020 on Hebrew BERT, Bostrom & Durrett 2020, Tan et al. 2020) show this misalignment hurts downstream performance on morphology-sensitive tasks; others (Saleva & Lignos 2021, Truong et al. 2024, Arnett et al. 2024, Arnett & Bergen 2025) report only marginal gains or no benefit from morphology-aware tokenization. The authors note that several of the "no benefit" studies test only narrow phenomena (e.g., Truong et al. 2024 look only at affixal negation in English; **Arnett et al. 2024 analyze only Spanish noun plural agreement** specifically) or compare across languages of different morphological typologies rather than across tokenization strategies within one language (Arnett & Bergen 2025).

Existing morphology-aware tokenization work is typically either limited to a single language with a static vocabulary that struggles with unseen forms (MorphPiece, Jabbar 2024, English), or requires an extra rule-based preprocessing step at inference time (Toraman et al. 2023, Turkish; Park et al. 2020, Korean; Westhelle et al. 2022, Brazilian Portuguese, using Morfessor). Spanish — fusional, like Portuguese, and so far little studied from this angle — is the paper's test case. The authors' approach injects morphological knowledge only at the **tokenizer-training stage**: no change to the tokenization algorithm, no runtime preprocessing, no static/closed vocabulary, and no model-architecture change.

## 2 Method: morphology-aware tokenization for Spanish

The approach is a two-stage pipeline: (1) morphologically segment a training corpus, inserting morph-boundary markers; (2) train a standard BPE tokenizer on top of that pre-segmented corpus. After training, the resulting BPE tokenizer is applied to raw text exactly like any ordinary tokenizer — the morphological segmentation step is needed only once, during tokenizer construction, not at model inference time.

**2.1 Morphological segmentation model.** Built by adapting **MorphAGram** (Eskander et al., 2016/2018/2020), which the authors picked over Morfessor (used by the closest prior work, Westhelle et al. 2022 on Portuguese) because their preliminary experiments showed MorphAGram producing markedly higher-quality segmentations. MorphAGram is based on **Adaptor Grammars** — non-parametric Bayesian extensions of PCFGs (Johnson et al., 2007) — which learn a grammar and a set of frequent morphs from an input lexicon plus an initial grammar specifying word-internal structure (Prefix→PrefixMorph(s), Stem, Suffix→SuffixMorph(s), each further broken into sub-morphs "SM"). The paper always uses **surface** segmentation (morph-based, directly reconstructible to the original word), not **canonical** (morpheme-based, linguistically normalized) segmentation.

- **Lexicon**: a 50,000-word Spanish lexicon combining frequency counts from the CREA corpus (Corpus de Referencia del Español Actual) with the full Real Academia Española (RAE) dictionary; words absent from the RAE dictionary were filtered out. The lexicon includes plurals, clitic-attached verb forms, feminine participles, diminutives, superlatives, and *-mente* adverbs (e.g., *claramente*), since RAE lists only base forms for these.
- **Semi-supervised variant (AGSS)**: seeds the PCFG with a curated affix list (verb conjugation paradigms, gender/number suffixes, derivational affixes from RAE's own compendium of compositional elements) plus a list of invariable words (prepositions, conjunctions, frequent adverbs/interjections) that must never be segmented.
- An **unsupervised variant (AGUS)** was trained in parallel for comparison, with the same hyperparameters recommended in the original MorphAGram paper. Each model took ~5.5h to train on a 24-core/96GB HPC node.
- Important granularity choice: segmentation deliberately does **not** split gender/number markers on nouns, or tense/aspect/mood/person/number markers on verbs — the authors judged maximal morphological granularity likely to hurt downstream language modeling.

**2.2 Tokenizer construction (Section 3.2).** The semi-supervised MorphAGram model is applied to a Spanish corpus (10% random subset of the Spanish OSCAR corpus) so every word is segmented into morphs with a special boundary symbol inserted between them (registered as a special token in the tokenizer spec); segmenting this subset took 12.4h on an 8-core/16GB machine. A standard BPE tokenizer (HuggingFace Transformers, 50K vocabulary) is then trained on this pre-segmented text (7.7h), versus a second BPE tokenizer trained the normal way directly on raw (unsegmented) text (9.4h) as the baseline — all other training settings (initial alphabet, pre-tokenizer, post-processor) held identical.

The authors explicitly argue *against* using the segmentation model itself as the tokenizer at inference time, for three reasons: (1) running inductive segmentation on every word at runtime would be computationally wasteful at scale; (2) the segmenter generalizes to unseen words only imperfectly (it relies on a finite set of learned prefix–suffix combinations and silently leaves unrecognized novel words unsegmented); (3) some linguistically valid but very rare morphs it identifies would bloat/weaken a vocabulary built directly from them. Training BPE *on top of* the segmented data is meant to balance linguistic informativeness against statistical efficiency, while keeping a standard tokenizer interface compatible with HuggingFace pipelines.

## 3 Segmentation-quality and tokenizer-quality evaluation (intrinsic, Section 4)

**Gold data**: no public Spanish surface-segmentation reference existed, so the authors manually annotated two gold sets: 1,200 unique CREA words (disjoint from the training lexicon) and ~5,400 words drawn from short AnCora Universal Dependencies texts, following RAE-grammar criteria.

**Segmentation accuracy (Table 3)** — Boundary Precision/Recall (BPR) F1 and EMMA-2 F1 (morph-level matching), word-level and text-level, against gold:

| Model | Words BPR | Words EMMA2 | Texts BPR | Texts EMMA2 |
|---|---|---|---|---|
| Morfessor 2.0 (baseline) | 0.29 | 0.72 | 0.64 | 0.74 |
| MorphAGram unsupervised (AGUS) | 0.68 | 0.78 | 0.84 | 0.84 |
| MorphAGram semi-supervised (AGSS) | **0.77** | **0.88** | **0.89** | **0.89** |

AGSS wins on every metric by a wide margin, confirming the value of injecting the affix-list prior. Table 1 in the paper gives qualitative examples (e.g. gold *im-pre-vis-ible*: Morfessor gives *impre-visible*, AGUS gives *im-pre-vis-ible*, AGSS gives *im-pre-vis-ible* — matching gold exactly in several cases where Morfessor badly undersegments).

**Tokenizer-level evaluation (Table 4)** — same BPR/EMMA-2 metrics plus subword fertility (avg. tokens/word), comparing the trained morphology-aware BPE tokenizer vs. the standard BPE tokenizer against the same gold data:

| Tokenizer | Words BPR | Words EMMA2 | Texts BPR | Texts EMMA2 | Fertility |
|---|---|---|---|---|---|
| Morph-aware | **0.67** | **0.84** | **0.83** | **0.84** | 1.45 |
| Standard BPE | 0.39 | 0.74 | 0.70 | 0.68 | 1.12 |

The morphology-aware tokenizer substantially outperforms standard BPE on segmentation-quality metrics but at the cost of higher subword fertility (finer-grained, more tokens per word) — the same compression/linguistic-alignment trade-off reported in other morphology-aware tokenization papers (e.g., SPLINTER for Hebrew/Arabic/Malay). Figure 2 in the paper visualizes subword-length alignment with gold: morph-aware shares more gold-matching subwords exclusively (teal) and the two tokenizers overlap substantially (green) but standard BPE alone (purple) contributes comparatively few gold-aligned subwords, especially at the "Missing" category.

## 4 Language modeling experiments (Section 5)

**Setup**: both a "morphology-aware" and a "vanilla" model are standard RoBERTa-base masked LMs (12 layers, 768 hidden, 12 heads), pretrained from scratch on the same randomly selected 16GB subset of FineWeb-2 (Spanish). The only difference between the two models is the tokenizer. Three masking strategies were tried during pretraining: **naive** (RoBERTa's original random 15% token masking), **left-to-right (L2R)** (12% of tokens chosen as targets, all subsequent tokens in the same word also masked, but loss computed only on the originally-selected tokens), and **whole-word (WW)** (10% of tokens chosen, all tokens of the same word masked). L2R/WW are designed to preserve word-internal coherence, which matters more once words are split into multiple morph-aligned subwords. Training: 5 epochs, 2×NVIDIA H100, 53h (vanilla) vs. 91h (morph-aware, due to higher fertility).

**4.1 Perplexity / bits-per-byte (Tables 5–6).** Best configuration per tokenizer family: Standard BPE does best with **naive** masking (perplexity 10.11, BPB 0.657); morph-aware does best with **L2R** masking (perplexity 7.61, BPB 0.781). BPB (a tokenizer-agnostic normalization) gives the same qualitative conclusion as raw perplexity. Based on this, only the best configuration per family (vanilla-naive and morph-aware-L2R) is carried forward to the remaining experiments — though morph-aware-WW is still reported in Table 7 for comparison.

**4.2 LAMBADA word prediction (Table 7).** Spanish machine-translated LAMBADA, evaluated on both the task's final-word target and an added randomly-selected non-final word (to reduce bias from untranslated proper nouns). Since the models are bidirectional, a greedy left-to-right/right-to-left joint-probability prediction strategy was used; accuracy = exact match.

| Task | Vanilla | Morph-L2R | Morph-WW |
|---|---|---|---|
| Final word | 0.338 | **0.400** | 0.370 |
| Random word | 0.393 | **0.434** | 0.381 |

**4.3 Morpho-syntactic agreement tests — the key result (Table 7).** Drawn from **SyntaxGym ES** (Pérez-Mayos et al., 2021), a Spanish adaptation of the SyntaxGym targeted-syntactic-evaluation methodology (Hu et al. 2020; Gauthier et al. 2020). The model is shown near-identical sentence pairs/triples differing only in the agreement features (gender, number, person) of one target word relative to its controller; exactly one variant is grammatical. The model is scored correct if it assigns **lower surprisal** (higher probability) to the grammatical variant than to every ungrammatical variant. Test contexts span nominal agreement inside noun phrases (noun–article, noun–adjective), clause-level agreement between subject nouns and predicative attributes/complements, and verbal agreement between subject nouns/pronouns and finite verbs.

**Exact agreement-test accuracy numbers:**

| Model | Agreement accuracy |
|---|---|
| Vanilla (standard BPE) | **0.864** |
| Morph-aware, left-to-right masking (Morph-L2R) | **0.926** |
| Morph-aware, whole-word masking (Morph-WW) | **0.745** |

This is a **+6.2 percentage-point absolute gain** for the best morphology-aware configuration over the vanilla baseline (the paper's own text frames it as "a 7-point accuracy boost," rounding). Notably, whole-word masking paired with the morphology-aware tokenizer actually **underperforms** the vanilla baseline (0.745 vs 0.864) — the agreement gain is specific to the morph-aware tokenizer *combined with* left-to-right masking, not an automatic consequence of using a morphology-aware vocabulary. Based jointly on the LAMBADA and agreement results, the rest of the paper (downstream fine-tuning) uses only Morph-L2R vs. vanilla.

**4.4 Downstream fine-tuning (Table 8, Section 5.2).** Three tasks via a small hyperparameter sweep (batch size 8/16, LR {1e-5, 3e-5, 5e-5}, weight decay {0.1, 0.01}, 5 or 10 epochs):

| Task | Metric | Vanilla | Morph-aware |
|---|---|---|---|
| XNLI (Spanish) | Accuracy | 0.733 | **0.742** |
| InferES | Accuracy | 0.656 | **0.666** |
| PAWS-X (Spanish) | F1 | 0.841 | **0.845** |
| STS (EvalES, combined SemEval-2014/2015) | Combined score | 0.776 | **0.801** |

Gains are consistent but modest (0.4–2.5 points) on tasks that don't explicitly target morphology, versus the much larger (6–7 point) gains on the morphology-targeted LAMBADA and SyntaxGym-ES agreement evaluations.

**4.5 Reference comparison to existing pretrained Spanish/multilingual models (Appendix Table 9).** Not a controlled ablation (different training data/scale/architecture details), but included "for context":

| Model | XNLI (Acc.) | PAWS-X (F1) | STS (Comb.) | Agreement (Acc.) |
|---|---|---|---|---|
| Morph-aware (this paper) | 0.742 | 0.845 | 0.801 | **0.926** |
| Vanilla (this paper) | 0.733 | 0.841 | 0.776 | 0.864 |
| BETO | **0.813** | **0.893** | **0.816** | 0.913 |
| mBERT | 0.771 | 0.886 | 0.807 | 0.795 |

BETO and mBERT (both larger-scale/better-resourced pretrained models) beat the paper's own models on the three general downstream tasks, but the paper's morph-aware model has the **highest agreement-test accuracy of all four models** (0.926, ahead of BETO's 0.913 and well ahead of mBERT's 0.795) — the authors' strongest evidence that morphology-aware tokenization specifically targets morpho-syntactic competence rather than general task performance.

## 5 Discussion / concluding remarks (Section 6)

The authors summarize: incorporating linguistic knowledge (the semi-supervised affix-seeded setup) measurably improves segmentation quality over both an unsupervised Adaptor-Grammar variant and a Morfessor baseline; this segmentation quality propagates into a tokenizer that, despite higher subword fertility, produces consistent LM-quality gains across every evaluated task, with the largest gains concentrated in morphology-sensitive evaluations (word prediction, agreement). They frame the approach as architecture- and algorithm-agnostic (BPE and RoBERTa are both used completely unmodified; only the BPE *training corpus* is morphologically pre-segmented), and as "easily extendable to other languages, provided a morphological segmenter is available, or in its absence, a language-agnostic option."

## Limitations (paper's own)

- The resulting tokenization is **not fully morphological**: the authors intentionally avoided maximal segmentation granularity (gender/number/tense/aspect/mood/person markers are left unsplit) because they judged it likely to hurt LM performance; additionally, because they influence BPE only indirectly (via pre-segmented training data) rather than modifying the tokenization algorithm itself, BPE sometimes re-merges morphs the segmenter had separated (e.g., verb inflections and clitics). They note concurrent work (Asgari et al., 2025, MorphBPE) injects morphological information directly into the BPE algorithm instead, but they "reserve judgment until implementation details become available."
- **Single language, Spanish** — fusional, "morphologically richer than English, but arguably not at the most complex end of the typological spectrum." The authors explicitly state: **"We expect our method to yield stronger benefits in agglutinative or polysynthetic languages."** This sentence is the paper's only forward-looking typological claim, and it does not mention non-concatenative/templatic (root-and-pattern) morphology at all — see Relevance note below.
- The approach is **language-specific**, while modern LLMs are multilingual; adapting morphology-aware tokenization to multilingual models is called "a challenging and open problem," citing MYTE (Limisiewicz et al., 2024) as one multilingual morphological-segmentation-based byte-encoding approach already attracting attention in this space.
- Only **one architecture (RoBERTa)** and relatively small model sizes were tested; the authors flag that gains could diminish at larger scale where models have more capacity to compensate for suboptimal tokenization — but counter that even very large models have shown poor underlying morphological competence (citing Ismayilzada et al., 2025), so they consider the question open.
- Evaluation scope is mostly **sentence-level**; the authors suggest morphology-aware tokenization may show clearer benefits on **token-level** tasks such as POS tagging, parsing, or semantic role labeling — none of which were tested here.
- High pretraining compute cost limited their ability to explore larger models or systematically vary vocabulary size / masking strategy as independent factors.
- They note existing pretrained Spanish/multilingual models (BETO, mBERT) outperform their own models on general downstream tasks (e.g. PAWS-X F1 0.89/0.886 vs. their 0.845), while their morph-aware model has the best agreement-test score among all four (0.926 vs BETO 0.913, mBERT 0.795) — framed as evidence the morphological gain is real but narrow in scope, not a general superiority claim.
- They close by noting that word/subword-level tokenization itself is an assumed-fixed pipeline component that newer approaches (byte-level tokenization-free models like CANINE, Clark et al. 2022; sentence-representation-space "Large Concept Models," LCM team 2024) are starting to challenge, and suggest comparing such alternatives to their approach as future work.

## Relevance note (not from the paper)

**The "closest existing evidence" claim verifies as true, and the full paper makes the case for it more strongly than an abstract snippet would suggest.** On the one dedicated morpho-syntactic-agreement benchmark in this paper (SyntaxGym ES — a targeted minimal-pair surprisal test over noun-article, noun-adjective, subject-predicate, and subject-verb agreement), the morphology-aware tokenizer paired with left-to-right masking scores 0.926 vs. 0.864 for the standard-BPE vanilla baseline (+6.2 points absolute, the paper's own largest reported gain of any evaluation), and even beats the larger, better-resourced BETO model (0.913) on this specific test despite losing to BETO on every general-purpose downstream task. This is a controlled, same-architecture, same-data, tokenizer-only ablation — about as clean a causal claim as this literature offers — which is stronger support than a bare abstract mention would convey, though it is worth noting the gain is not monolithic: the same morphology-aware tokenizer with whole-word masking instead actually *underperforms* vanilla on this test (0.745 vs 0.864), so the effect is tokenizer+masking-strategy-specific, not an automatic property of morphology-aware vocabularies alone.

**However, the transfer question to Hebrew is explicitly unaddressed and the method's mechanism is concatenative by construction, which is a serious caveat for citing this as evidence for Hebrew specifically.** Spanish is fusional/concatenative — morphemes are realized as contiguous substrings that can be segmented by cutting a word into linear pieces (prefix–stem–suffix), which is exactly what MorphAGram's Adaptor-Grammar framework and the paper's surface-segmentation definition assume and require ("surface... allows for easy reconstruction of the original word" via contiguous morph concatenation). Hebrew's root-and-pattern morphology is non-concatenative: the consonantal root is interleaved discontinuously with a templatic pattern (the same situation the SPLINTER paper, 2503.14433, was built specifically to address via a reversible linearization pre-processing step, precisely because standard linear/contiguous segmentation tools cannot represent templatic morphology at all). The Spanish paper's own Limitations section only speculates forward to **agglutinative or polysynthetic** languages ("We expect our method to yield stronger benefits in agglutinative or polysynthetic languages") — it does not mention non-concatenative/templatic morphology anywhere in the paper, and its method (contiguous-morph segmentation feeding standard BPE) has no obvious extension to discontinuous root-template structures without a SPLINTER-like linearization step first. So: use this paper as evidence that morphology-aware tokenization *can* produce agreement-accuracy gains when morphology is concatenative, but do not extrapolate the mechanism to Hebrew without bridging it through non-concatenative-specific work (e.g. SPLINTER) — the Spanish paper itself offers no claim, evidence, or even speculation about non-concatenative transfer.
