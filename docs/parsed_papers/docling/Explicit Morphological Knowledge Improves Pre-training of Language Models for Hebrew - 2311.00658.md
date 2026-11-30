## Explicit Morphological Knowledge Improves Pre-training of Language Models for Hebrew

## Eylon Gueta, Omer Goldman, Reut Tsarfaty

Computer Science Department, Bar Ilan University. arXiv preprint, arXiv:2311.00658 (submitted 1 Nov 2023). No peer-reviewed venue found (not accepted at a conference/journal as of the latest indexed version; appears only as an arXiv cs.CL preprint on paperswithcode/Emergent Mind/papers.cool aggregators).

## Abstract

Pre-trained language models (PLMs) learn a wide range of linguistic knowledge from self-supervised training on raw text, but this language-agnostic approach has repeatedly underperformed on morphologically-rich languages (MRLs). The paper investigates whether incorporating *explicit* morphological knowledge into the pre-training phase — specifically via the tokenization step — improves PLM performance for Hebrew, a language with complex, highly ambiguous (fusional, non-concatenative) morphology. They propose morphologically-driven tokenization methods that let the model leverage morphological cues beyond raw text, pre-train multiple BERT-based models with each method, and evaluate on a benchmark mixing semantic and morphologic tasks. Morphologically-driven tokenization improves results over standard language-agnostic (WordPiece) tokenization on most tasks, suggesting morphological knowledge has further potential for improving PLMs for MRLs.

## 1 Introduction / Motivation

In MRLs, grammatical information is encoded by modifying word *forms* (prefixes/suffixes glued onto a host) rather than by adding separate function words, as in English. E.g., Hebrew "and when I loved her" is the single space-delimited token וכשאהבתיה, built from root אהב ("love") inflected to 1st-person-past אהבתי ("I loved"), prefixed with ו) and)+כש) when), and suffixed with יה) her). This productivity means Hebrew words occur in enormous numbers of surface forms, so standard frequency-based subword tokenizers (WordPiece/BPE) frequently split words into subwords that carry no morphological meaning, especially for rare/OOV words — these are then poorly represented by the PLM. Prior work (Tsarfaty et al. 2019) identified tokenization itself as a root cause; increasing vocabulary size helps but hits a ceiling for rare/OOV words (Guetta et al. 2022 — their 128K-vocab Hebrew PLM is this paper's baseline tokenizer scheme); character-level models (Keren et al. 2022; Clark et al. 2022, CANINE) avoid the problem in theory but are computationally heavy and empirically underperform on semantic tasks like NER; morphologically-informed tokenization has previously only been applied at *fine-tuning* time (Klein and Tsarfaty 2020; Seker et al. 2022), not at pre-training time for a contextualized PLM — this paper's gap.

Hypothesis: morphologically-based subwords let the model (i) learn more effective shared representations across morphologically-related word forms despite surface differences, and (ii) better handle rare/unseen words via morphological composition. To isolate the effect, the only change made is to tokenization — no architecture changes — and the scope is restricted to the single morphological phenomenon of joining/separating prefixes and suffixes around a lexical host (not root-and-template/non-concatenative derivation, which is left as future work).

## 2 Method: Morphologically-Driven Tokenization

Three tokenization schemes are compared, each then followed by standard WordPiece subword tokenization on the pre-processed text (illustrated in the paper's Table 1 on the word שחרור, "liberation", combined with various prefix/suffix combinations):

1. **Baseline — WordPiece tokenization** (Schuster and Nakajima 2012): the standard, purely statistical, non-morphologically-aware method applied directly to raw text. This follows prior successful Hebrew BERT pre-training (HeBERT, AlephBERT, Guetta et al. 2022's 128K-vocab model).

2. **Morphological Segmentation Tokenization**: the dataset is pre-processed with a dedicated Hebrew morphological segmentation tool that disambiguates each word form into prefix(es)-host-suffix *based on context*, before WordPiece is applied. Because this correctly resolves ambiguity (e.g., which letters are functional prefixes vs. part of the host), words sharing the same lexical host but different prefixes/suffixes end up tokenized to similar/overlapping subwords for that host. Tool selection: the paper compares 4 Hebrew segmenters (YAP — lexicon-based; RFTokenizer — character-based, assumes concatenative morphology; Trankit; Brusilovsky & Tsarfaty 2022 — PLM-based). Trankit was excluded for being limited to a single non-ambiguous segmentation per word; the state-of-the-art PLM-based segmenter was excluded because it hallucinates on names (common in free pre-training text). On a manual comparison of YAP vs. RFTokenizer over 128 sentences (~3K words) of the pre-training corpus, they agreed on 92% of words; on disagreements, RFTokenizer's error rate was 4% vs. YAP's 52%, and RFTokenizer was also fast enough to parallelize over the full corpus — so RFTokenizer (Zeldes 2018) was selected. Downside (noted as a limitation): this introduces a dependency on an external, error-prone segmentation tool at both pre-training and inference time.

3. **Prefix-Suffix Separation Tokenization**: a lighter-weight, deterministic alternative that always splits off *potential* valid prefix/suffix character sequences from a word using regular expressions (not context-dependent disambiguation), then applies WordPiece. It does not require an external model, but because it is not context-aware it introduces extra ambiguity — words that don't actually share a lexical host can end up tokenized into the same subwords. The paper restricts this to 55 valid prefix combinations and single suffixes (grounded in actual Hebrew grammar — e.g. prefixes ב/ל/כ/ו/ה/ש/מ/כש/מש combine into 55+ valid forms; only one suffix can attach per word) rather than the full combinatorial space (>3K possible prefix mixtures), reasoning that allowing all combinations would degrade toward a character-level approach and obscure the actual effect of morphological knowledge. Special-cased ambiguity handling: prefixes/suffixes are marked with p+ / +s to prevent cross-word confusion (since WordPiece's pre-tokenizer ignores whitespace, and ו/ה are legal as both prefix and suffix depending on word); and overlapping prefix pairs (מש/מ, כש/כ) and suffix pairs (נו/ו) are further split to maximize subword overlap across forms.

Each of the 3 tokenization methods is trained/evaluated at 3 vocabulary sizes — 16K, 32K (BERT standard, Devlin et al. 2019), and 64K — to disentangle the effect of vocabulary size from the effect of tokenization method, giving 9 pre-trained models total.

**Pre-training setup**: BERT-base-architecture models (Izsak et al. 2021's academic-budget-bert framework — "How to train BERT with an academic budget"), trained on Hebrew Wikipedia (1.4GB) + HeDC4 corpus (Shalumov and Haskey 2023, 47.5GB de-duplicated cleaned text), pre-masked with 5 copies (~100GB total), 1% held out for eval, 23K steps at 4K batch size (~96M samples). Tokenization methods are applied as dataset pre-processing (not integrated into the PLM's own tokenizer class).

## 3 Benchmark Tasks and Results

Downstream benchmark tasks and metrics (Section 4.2): Named Entity Recognition (NER), both word-/token-level and morpheme-level (F1; NEMO2 — Bareket and Tsarfaty 2021; BMC — Mordecai and Elhadad 2005); Question Answering (QA) (EM and F1; ParaShoot — Keren and Levy 2021; HeQ — Cohen et al.); Word-Sense Disambiguation of Hebrew homographs (Macro F1; Shmidman et al. 2023); Morphological segmentation, part-of-speech (POS) tagging, and morphological-features tagging (Aligned Multiset F1, on UD-HTB and UD-IAHLTwiki treebanks); and Dependency Parsing (UAS/LAS, via DiaParser, gold segmentation provided; Sade et al. 2018; Zeldes et al. 2022).

**Main results table (vocab size = 32K, the paper's Table 2):**

| Task / Dataset | Baseline (WordPiece) | Morphological Segmentation | Prefix-Suffix Separation |
|---|---|---|---|
| NER NEMO (token F1) | 82.99 | **86.43** | 85.71 |
| NER NEMO (morph F1) | 78.87 | **81.54** | 80.71 |
| NER BMC (F1) | 90.98 | **91.09** | 90.47 |
| Homographs WSD (Macro F1) | 96.04 | **96.10** | 95.56 |
| HTB POS (F1) | 96.24 | **96.39** | 96.26 |
| HTB morph. Features (F1) | 95.95 | **96.10** | 95.92 |
| HTB Dependency Parsing (F1) | 88.34 | **89.31** | 87.3 |
| ParaShoot QA (EM) | 15.02 | **17.95** | 9.53 |
| ParaShoot QA (F1) | 35.86 | **38.36** | 24.03 |
| HeQ QA (EM) | **47.31** | 37.72 | 29.22 |
| HeQ QA (F1) | **58.55** | 54.69 | 44.66 |

Bold = best per task, as marked in the paper. Full results across all 3 vocabulary sizes are in the paper's Appendix E (Tables 3–6).

**Key findings:**
- Both morphologically-driven methods beat the WordPiece baseline on NER (NEMO) by up to 3 F1 points at both token and morpheme level — attributed to named entities frequently being OOV at pre-training time and naturally prefixed with functional letters (ו/ש/מ/ל), so correctly isolating the host from the prefix helps most here.
- **Morphological Segmentation** is the best-performing method overall: +1 F1 on dependency parsing (HTB), plus modest gains on homographs, POS, and morphological-features prediction, in addition to the NER gains above.
- **Prefix-Suffix Separation** underperforms the baseline on every task except NER (NEMO) and is negligibly better on HTB POS — attributed to its context-independent splitting introducing more ambiguity in regular (non-entity) words and producing a higher subword-split count per word, which prior work (Keren et al. 2022; Guetta et al. 2022; Shmidman et al. 2023) has linked to worse PLM performance.
- QA results are "weak" for all models/methods and the trend flips between the two QA datasets (ParaShoot favors Morphological Segmentation; HeQ favors the Baseline) — the authors explicitly decline to draw a tokenization-method conclusion for QA and flag it for future work, citing issues specific to QA observed previously by Keren and Levy (2021).
- **Vocabulary size**: increasing vocab size helps essentially all methods/tasks (most visible in NER-token and QA), consistent with prior Hebrew PLM scaling work (Seker et al. 2022; Guetta et al. 2022). Notably, where Morphological Segmentation shows its biggest edge over baseline at 32K vocab (NER-NEMO token-level, HTB dependency parsing), going to 64K vocab largely closes that gap — the authors interpret this as the baseline catching up via memorization of more surface forms rather than true generalization, and flag open-vocabulary/larger-vocabulary approaches and morphological-generalization measurement as future directions.

## 4 Conclusion

The paper concludes that incorporating explicit morphological knowledge at the pre-training phase (not just fine-tuning) benefits Hebrew PLMs, with Morphological Segmentation tokenization in particular helping the model generalize to rare/unseen words via morphological composition, improving multiple downstream tasks while also reconfirming the separate benefit of larger vocabularies. They call for further research into better tokenization methods for morphologically-rich languages generally.

## Limitations (paper's own)

- Only a single pre-training setup was explored (BERT-base architecture, Izsak et al. 2021's academic-budget framework, one model size, fixed hyperparameters) — described as the first "apples-to-apples" comparison of Hebrew PLM tokenization but possibly insufficient for optimal performance.
- Morphological Segmentation tokenization depends on an automatic external segmentation tool (RFTokenizer) that is itself error-prone (4% disagreement-case error rate reported), so segmentation errors can propagate into the learned representations and at inference time.
- Both morphologically-driven tokenizations increase the number of subwords per word relative to WordPiece, which prior work (Guetta et al. 2022; Shmidman et al. 2023) has argued can itself hurt model performance — a confound the paper does not fully disentangle from the benefit of morphological awareness.
- Scope is explicitly restricted to prefix/suffix (concatenative-looking) morphology; Hebrew's genuinely non-concatenative processes (root-and-template derivation/inflection, Binyan verb structures) are not addressed, and the paper states existing Hebrew tools/datasets don't even support the needed root-level granularity — left for future research.
- Diacritics, which would disambiguate much of Hebrew's morphology, cannot be exploited because the vast majority of available natural text is non-diacritized.

## Relevance note (not from the paper)

This paper's benchmark does **not** measure gender/number agreement directly: there is no subject-verb or noun-adjective agreement task. The closest proxy is "morphological features tagging" (F1 on UD-HTB/UD-IAHLTwiki, Table 4), which is per-token prediction of a word's own morphological feature bundle (which in Hebrew UD schemes includes Gender and Number among other attributes) — but this is single-token feature *tagging* accuracy, not an *agreement*-between-tokens metric, so it cannot directly validate or refute the hypothesis that tokenizer fragmentation of a gender/number suffix causes cross-word agreement errors in generation. For the research context of diagnosing why Qwen3-8B/DictaLM-3.0 produce morphological agreement errors, and having already shown causally that forcing alternate token-ID segmentations changes some (not all) of these errors, this paper is useful corroborating evidence only at one remove: it shows that giving a Hebrew encoder access to explicit prefix/suffix morpheme boundaries during pre-training measurably improves morphology-adjacent tasks (NER, POS, morphological-features F1, dependency parsing) over frequency-driven WordPiece, which is consistent with the general claim that better tokenization of Hebrew's affixal morphology helps a model's morphological competence. But because no task here isolates agreement specifically, and because the architecture/task (BERT encoder, discriminative tagging/parsing/QA) differs sharply from the decoder-only generative summarization setting under study, this paper should be cited as support for "tokenization quality affects Hebrew morphological competence generally," not as direct evidence that better tokenization reduces generation-time gender/number agreement errors — that gap is exactly what the project's own forced-segmentation causal experiment is filling.
