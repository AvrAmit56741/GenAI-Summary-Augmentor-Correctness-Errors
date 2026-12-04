# MorphEvalHeb: proposed method (summary)

*Written 2026-12-04 from `paper/overleaf/latex/acl_latex.tex`, `docs/research_overview_report.md`,
`docs/classifier_models_docs.md`, `models_finetune/`, `thesisdatasets/` and `thesis/`. Step order follows
the author's description of how the work was done.*

## Method in five steps

**Step 1. Define Hebrew factual errors with a linguist.**
A Hebrew linguist helped us define which factual errors in a summary come from Hebrew's
structure, and how they differ from errors in morphologically simpler languages such as English. An error
counts as Hebrew-specific only if its mechanism is tied to Hebrew morpho-syntax and it occurs much
more often than in English. Three criteria guided the taxonomy:
- **Morphological dependency:** the error comes from inflection (gender, number, binyan, prefixes,
  suffixes).
- **Syntactic uniqueness:** the error involves Hebrew-specific constructions such as the construct state
  (smichut).
- **Morphological ambiguity:** the error comes from unclear word boundaries caused by attached prefixes
  and suffixes.

The result is a taxonomy of 26 error families:
- 17 Hebrew morpho-syntactic families, for example verb gender swap, construct-state confusion,
  root-pattern (binyan) confusion and connective-prefix confusion;
- 3 cross-linguistic logical families: negation, number and measurement unit;
- 6 entity substitutions: person, location, organization, title, event and date.

**Step 2. Check that these errors occur in the wild.**
We checked that real summarization models produce these errors by generating Hebrew summaries
of MAFAT articles with several models of different types, sizes and architectures:
- closed models: GPT-3.5 and Gemini 1.5;
- a Hebrew-adapted model: DictaLM 2.0;
- open models: Gemma 3 12B, Qwen3 14B, and gpt-oss 20B (mixture-of-experts).

LLM error finders (Claude 4 Sonnet, Gemini 2.5 Pro) flagged candidate errors, and a native Hebrew
speaker verified them. Verified errors were later collected from 14 models across 9 labs. A re-check
on models released after the original collection still finds them: Qwen3.8 Flash 4.0%, DeepSeek V4
Pro 1.6%.

**Step 3. Motivation for a dedicated metric.**
These errors change the facts while leaving almost every token in place, so surface and embedding
metrics (ROUGE, BLEU, BERTScore) cannot see them. English NLI and fact-checking models do not read
Hebrew well: FactCG splits each Hebrew word into 4.3 subwords on average. Translating to English first
often erases the error itself: 19 to 27% of injected negations disappear in translation. We therefore
build a Hebrew-native classifier that scores a summary against its source article.

**Step 4. Augmentation pipeline: semi-synthetic summaries from real faithful summaries.**
We start from MAFAT, which pairs long, fact-rich Hebrew documents with real reference summaries.
- **Sources:** five (Israel Hayom news, Wikipedia, Weizmann Institute, Knesset, High Court rulings).
- **Size:** median article length 1,034 words.
- **References:** written by annotators (gold), or drafted by an LLM and then reviewed and usually
  edited by an annotator (silver).

*Negatives.* Each reference summary is split into sentence-level claims. Candidate edits are proposed for
20 of the 26 families by one of three mechanisms:
- LLM few-shot rewrites, for 15 families;
- DictaBERT-NER entity swaps, which replace an entity with a different entity of the same type taken
  from the article;
- a deterministic rule, for numbers.

A negative combines m = max(1, ⌊0.9·T⌋) of the T candidate edits. It applies at most one edit per family
per claim, and never pairs negation with another edit on the same claim. A Jaccard-based diversity
filter keeps up to 7 negatives per summary. Each negative carries the set of families injected into it.
The negatives stay grammatical but contradict the source.

*Positives.* Back-translation and paraphrase of the reference produce faithful rewrites. They must
preserve every entity, number, negation, connective, gender, tense and construct-state relation. These
rewrites act as hard faithful examples, so the classifier cannot rely on surface change.

**Step 5. Fine-tune NeoDictaBERT with three classifier setups on one encoder.**
NeoDictaBERT is a BERT-style encoder pretrained on Hebrew (363M parameters). We fine-tune the whole
model (encoder and head) with AdamW at learning rate 2e-5, in three setups. Each one encodes a pair of
texts jointly:

| Setup | Input pair | Output | Loss |
|---|---|---|---|
| NLI-based faithfulness detection (binary verifier) | source article ⟷ summary (≤ 4,096 tokens) | P(faithful) = the **MorphEvalHeb score** | cross-entropy |
| Error-type detection (multi-label) | source article ⟷ summary | one sigmoid per error family (threshold 0.5) | BCE weighted by each family's negative-to-positive ratio, plus oversampling of rare families |
| Claim-to-claim error typing (multi-label) | original claim ⟷ corrupted claim | the family that was injected | same as above |

Code:
- `models_finetune/bertencoderclassifiers/binaryclassifiers/mfact_original_binary_classifier.py`
- `.../multillabelclassifier/article_summary_errortypes/`
- `.../multillabelclassifier/articleEvidence_summaryClaim_errorTypes/parse_evidence_claim_level.py`,
  which builds (original_claim, transformed_claim) pairs.

## Results
- **Benchmark (4,024 pairs):** MorphEvalHeb reaches ROC AUC 0.992. Every peer-reviewed baseline is at
  or below 0.68, and the commercial decision model Jev reaches 0.963.
- **Binary verifier test split:** 96.6% accuracy, AUC 0.990.
- **Claim-to-claim error typing:** micro-F1 0.787.

## Where the paper text differs from this description (to resolve)
1. **Step order.** Paper §3 describes collecting real errors first and deriving the taxonomy from them,
   after which the linguist evaluates each candidate family. The order above, linguist first and
   then the in-the-wild check, needs to match what is written.
2. **Classifier setups.** Paper §4.2 and Fig. 4 describe three multi-label input sizes:
   article+summary, article+claim, and claim+retrieved evidence. The code and the classifier docs show
   the claim-level data is original claim ⟷ corrupted claim. The open `% CHECK (audit D)` note in the
   paper flags the same mismatch.
3. **Models in the wild check.** The paper names only DictaLM 2.0, GPT-3.5 and Gemini 1.5. The repo's
   error-finder runs (`thesisdatasets/error_finder/`) also cover Gemma 3 12B, Qwen3 14B and gpt-oss
   20B.
