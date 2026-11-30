## What's Wrong with Hebrew NLP? And How to Make it Right

## Reut Tsarfaty, Amit Seker, Shoval Sadde, Stav Klein

Open University of Israel. EMNLP-IJCNLP 2019 system demonstration (pages 259–264), DOI 10.18653/v1/D19-3044, arXiv:1908.05453 (15 Aug 2019).

## Abstract

For languages with simple morphology such as English, automatic annotation pipelines like spaCy or Stanford's CoreNLP successfully serve AI/data-science projects. For many morphologically-rich languages (MRLs), similar pipelines show sub-optimal performance that limits their applicability. The sub-optimal performance is mainly due to errors in early morphological disambiguation decisions, which cannot be recovered later in the pipeline, yielding incoherent annotations overall. This paper describes the ONLP suite, a joint morpho-syntactic parsing framework for processing Modern Hebrew texts. The joint inference over morphology and syntax substantially limits error propagation and leads to high accuracy.

## 1 Introduction

Universal processing pipelines (UDPipe, CoreNLP) perform far worse on morphologically rich languages, and particularly Semitic languages, than on English. The main reason is that the *pipeline* design itself — process morphology first, then feed the result to syntax — is inappropriate for languages with extreme morphological ambiguity in the input stream: errors made in morphological segmentation/disambiguation early on jeopardize accuracy for the rest of the pipeline, and cannot be corrected downstream.

## 2 The Linguistic Challenge

In MRLs, a single input token may bundle multiple morphemes, each with its own grammatical role. Hebrew example: the single token וכשמהמעבדה corresponds to 5 English word-tokens, each with a distinct role — ו ("and", CC), כש ("when", REL), מ ("from", IN), ה ("the", DT), מעבדה ("lab", NN). Hebrew tokens are also highly ambiguous: הקפה can be read as הקפה ("orbit", NN), ה+קפה ("the+coffee", DT+NN), or היקפה-של ("perimeter of her", NN+POSS+PRP) — and because standard Hebrew text lacks diacritics (vowel marks), no reading is a-priori more likely without context.

This creates an apparent circularity in pipeline design: syntactic parsing requires morphological disambiguation, but morphological disambiguation itself requires syntactic context to resolve. This is exactly why *joint* systems (rather than strict pipelines) have been developed for Semitic-language processing.

## 3 The Architectural Design

**YAP** (Yet Another Parser) is the core of ONLP — a morpho-syntactic parser re-implementing and extending the structure-prediction framework of Zhang & Clark (2011). YAP does **not** resolve morphological ambiguity via pre-processing. Instead, its input is the complete Morphological Analysis (MA) of a sentence — a **lattice structure** containing every possible morphological analysis of the sentence, where each arc specifies a start-index, end-index, segment form, part-of-speech, lemma, features, and the source raw-token index. Each contiguous path through the lattice is one valid morphological segmentation; for each path, an exponential number of dependency trees are potentially applicable.

- **Morphological Disambiguation (MD)**: selecting the single most-likely lattice path. A transition-based parser that accepts the sentence lattice and outputs a selected arc sequence, using beam search (K-best paths kept at each step) over morpheme-level and token-level features, structured-perceptron weighted.
- **Dependency Parsing (DEP)**: selecting the most-likely dependency tree for a given path. A re-implementation of Zhang & Nivre (2011)'s English parser adapted for Hebrew — Arc-Eager transition system, beam-search decoding, structured-perceptron feature weights, with features reflecting Hebrew's rich morphological paradigms, flexible word order, and agreement.
- **Joint model**: because MD and DEP share the same formal structure-prediction framework, they're unified into a single objective — the transition systems are combined and the beam-search decoder *interleaves* morphological and syntactic decisions, so morphological decisions can now be affected by syntactic context and vice versa, breaking the pipeline's one-way error-propagation problem.

## 4 The Annotation Scheme

Based on the SPMRL Hebrew dependency treebank scheme (POS/morphology labels from Sima'an et al. 2001; dependency labels from Tsarfaty 2013's Unified-SD scheme), with a conversion tool to Universal Dependencies also provided. Output layers:

- **Morphological Segmentation**: splits raw tokens into meaning-bearing morphemes, recovering *covert* morphemes too (not just visible ones) — e.g. בבית ("in the house") segments to ב + ה + בית.
- **Part-of-Speech tags**: one per morphological segment, from an SPMRL-derived tagset (~45 tags, e.g. NNT = construct-state noun, BNT = participle in construct-state form, S_PRN = pronoun attached to a preposition as a pronominal suffix, DEF = the definite-marker ה itself as its own tag).
- **Morphological features**: Number (Singular/Plural/Dual), Gender (Female/Male/both), Person (1/2/3/All), Tense (Past/Present/Future/Imperative/Infinitive).
- **Lemmas**: canonical uninflected form per segment (Masculine-Singular for nouns/adjectives; Masculine-Singular-3rd-person-Past for verbs). Simple surface stemming does not suffice given Hebrew's high morphological fusion.
- **Dependency tree**: labeled binary relations over all morphological segments plus an artificial root; uses *functional* heads (not lexical heads, unlike UD).
- **Lattices**: the full set of possible segmentations/analyses is exposed alongside the final parse, useful for debugging and checking lexical coverage on new domains.

**Worked example (Table 2 in the paper)**: the 3-token sentence "הבן שנם בצל" ("the boy who was napping in the shade") produces **22 possible lattice arcs** from just 3 raw tokens — illustrating the scale of morphological ambiguity a joint system must search over simultaneously.

## 5 Technical Details

YAP is implemented in Go (for multi-threading), requires ~6GB RAM, uses a 3-step installation (clone repo, unzip models, build), and outputs CoNLL-X format. Trained on the Hebrew SPMRL shared-task data plus the broad-coverage lexicon of Itai & Wintner (2008, 500K+ entries); out-of-vocabulary tokens get the 10 most-likely analyses observed during training as a fallback heuristic. Available as a command-line tool or a RESTful API server. An online demo (onlp.openu.ac.il) lets users type a Hebrew sentence and see segmentation, POS, and dependencies live — used for both research and public Hebrew-NLP education.

**Minimal-pair illustration from the demo**: "הבן שכב בצל" ("the boy was lying in the shade") vs. "הבן שנם בצל" ("the boy that was napping in the shade") — differ by only two characters but produce entirely different syntactic structures, which ONLP annotates correctly.

**Out-of-domain handling**: when the general-purpose lexicon lacks a domain term (e.g. לימפה, "lymph", in medical texts), the parser mis-analyzes it (e.g. misreading the first ל as the preposition "to"); adding the missing lexicon entry and restarting the server fixes the lattice, and — crucially, due to joint inference — this single lexical fix also improves the *syntactic* analysis of sentences containing that word, since morphology and syntax are resolved together.

## 6 Related and Future Work

Hebrew NLP has long been under-studied due to data scarcity and the small research community. Prior morphological taggers (Adler & Elhadad 2006; Bar-haim et al. 2008) underperformed relative to English tools. Prior Hebrew dependency parsing (Goldberg & Elhadad 2009) only produced *unlabeled* dependencies and relied on a separate, inaccurate morphological tagger — a strict pipeline, with exactly the error-propagation problem this paper addresses. General frameworks trained on the Hebrew UD treebank (UDPipe, CoreNLP) — including neural, word-embedding-based ones — "still lag behind" and "make very basic mistakes, even with the simplest sentence," which the authors attribute to their inherent pipeline assumption. ONLP's task coverage matches international-standard tools (UDPipe, CoreNLP) while exceeding their accuracy on Hebrew specifically (per the companion paper, More et al. 2019, TACL).

## Relevance note (not from the paper)

This paper is about a classical statistical morpho-syntactic *parsing* pipeline (lattice + transition-based parser), not a modern LLM and not BPE-style tokenization — it predates the LLM era. Its direct relevance to root-causing generative LLM morphological errors is conceptual, not methodological: the paper's central empirical argument — that **early, irrecoverable disambiguation commitments propagate into incoherent downstream output**, and that this is specifically why pipeline architectures underperform joint ones on Hebrew — motivates a hypothesis for generative transformers (H6 in the MorphEvalHeb root-cause research thread): if a generative model implicitly commits to a morphological reading early in its forward pass, and that commitment is wrong, later layers may be unable to revise it even given correct downstream context. This is a structural hypothesis, by analogy, not a claim the paper itself makes about neural generation.
