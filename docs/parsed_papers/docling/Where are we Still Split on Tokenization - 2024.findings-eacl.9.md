## Where are we Still Split on Tokenization?

## Rob van der Goot

IT University of Copenhagen. Findings of the Association for Computational Linguistics: EACL 2024, pages 118–137. Code: bitbucket.org/robvanderg/tok (also in the MaChAmp toolkit).

## Abstract

Many NLP tasks are labeled at the token level, so identifying tokens (tokenization) is the first required step — and because this step is often considered solved, gold tokenization is commonly assumed. This paper investigates whether that assumption holds for supervised tokenizers. The authors propose an efficient multi-task tokenization model performing on par with the state of the art, and use it to evaluate across 122 languages in 20 scripts. Tokenization performance mainly depends on the amount/consistency of annotated data and the difficulty of the writing system. Conclusion: besides data inconsistencies and exceptional cases, the task can be considered solved for Latin languages in in-dataset settings (>99.5 F1); performance is 0.75 F1 points lower on average for other scripts, and deteriorates further in cross-dataset setups.

## Important terminology note

This paper uses "tokenization" in its **traditional, pre-LLM sense**: identifying token/word boundaries in raw text (e.g. separating "ain't" into "ai" + "n't", or splitting off punctuation) — the task defined by the Universal Dependencies (UD) project. This is a **different** task from the subword/BPE vocabulary-construction sense used in the other tokenization papers in this collection (Splinter, Unpacking Tokenization, One Tokenizer to Rule Them All). UD tokenization and "multiword expansion" (splitting clitics, undoing contractions) are explicitly treated as separate tasks here — only the former is evaluated. The paper explicitly excludes subword segmentation from its definition of "tokenization," reserving that term for what it calls the traditional usage.

## 1–3: Task, Method

Tokenization was traditionally rule-based, then reframed as character-level sequence labeling, then as subword-level sequence labeling (B/I tags on subword units) — shown by prior work (Nguyen et al. 2021) to reach the highest performance, but that prior work didn't extend to multilingual settings and was computationally expensive to train. This paper instead frames tokenization as one task trained **jointly** with POS tagging, lemmatization, morphological tagging, and dependency parsing inside a single multi-task, multilingual fine-tuned encoder (implemented in the MaChAmp toolkit), since tokenization must run before (and therefore can't trivially parallelize with) downstream tasks, and training/serving separate models per task per language is inefficient.

Because subword-level labeling has a theoretical accuracy ceiling (splits can't occur mid-subword), the authors first apply a rule-based BasicTokenizer (splitting off punctuation) before subword labeling, pushing the achievable ceiling above 99% F1 for 122 of 123 treebanks tested (only Japanese GSD, using a different reference tokenization scheme, scores lower at 80.4% ceiling). Hiragana/Katakana characters are additionally treated as single subwords (as CJK characters already are in standard BERT tokenizers) to raise this ceiling further.

Three training configurations compared: **ST** (single-task, tokenization only — best-performing but impractically expensive to deploy per-task), **MT** (multi-task, all 5 tasks jointly, monolingual), **ML+MT** (multilingual + multi-task, trained jointly across all treebanks' training splits).

## 4 Results

**Main tokenization F1 results (Table 2, test data, UD versions 2.2/2.5/2.10):**

| Model | v2.2 (train-set treebanks) | v2.5 | v2.10 | v2.2 (all treebanks) | v2.5 | v2.10 |
|---|---|---|---|---|---|---|
| Rule-based (RB) | 95.98 | 94.99 | 94.40 | 91.67 | 91.67 | 92.71 |
| Prior SOTA | 99.53 | 99.32 | — | — | — | — |
| ST (single-task) | 99.42 | 99.41 | 99.39 | — | — | — |
| ML+MT (this paper's main model) | 99.33 | 99.31 | 99.09 | 97.59 | 97.18 | 95.64 |

The multi-task, multilingual model performs on par with prior single-treebank SOTA, with a small, consistent cost from multi-tasking/multilinguality (ST > ML+MT). Performance on treebanks *without* a training split (test-only) is substantially lower, especially on UD v2.10 which has more low-resource treebanks.

**Script and script-transfer breakdown (Table 3, test-only treebanks):**

| Setting | Tokenization F1 | Dependency-parsing LAS | # treebanks |
|---|---|---|---|
| All | 93.23 | 38.72 | 90 |
| In-language (training data exists for this exact language) | 95.11 | 68.20 | 34 |
| In-script (same script seen, but not this language) | 94.16 | 40.45 | 84 |
| New-script (script never seen in training) | **80.11** | **14.41** | 6 |

Even the worst case (entirely unseen script) still achieves 80.11 tokenization F1 — degraded but functional — while downstream dependency-parsing accuracy collapses far more severely (14.41 LAS), driven mainly by high rates of unknown subwords and poor language/script coverage in the underlying multilingual encoder (mBERT). Correlation between % unknown subword tokens and performance: −0.19 for tokenization F1, −0.64 for parsing LAS — i.e. unknown-token rate hurts downstream parsing much more than it hurts raw word-boundary identification itself.

**Qualitative error analysis**: for Latin-script languages, remaining errors are overwhelmingly annotation-inconsistency artifacts (e.g. inconsistent splitting of "f/2" vs. "f/2.7", merged datasets with incompatible preprocessing conventions) rather than genuine model failures — supported by the fact that even in-language test-only treebanks only reach 95.11 F1, implicating annotation inconsistency (not domain shift) as the dominant error source. For non-Latin scripts, main failure modes are unknown subwords from special characters/emojis, and for whitespace-free scripts (Chinese, Japanese) genuinely higher task ambiguity — e.g. the model over-splits adpositions that gold annotation treats as part of the word, and inconsistently handles compound words and proper names that can plausibly be read as ordinary lexical items.

**Rule-based baselines underperform substantially** (~91–92 F1 average vs. ~97–99+ for the learned models), mainly due to differing conventions about what counts as a token boundary (e.g. "won't" → "wo n't" vs. "won't" unsplit) and scripts the rule-based tokenizers weren't designed to handle at all.

**Where in the network is tokenization represented?** Using layer-attention weighting (not probing) on the multi-task model, the authors find tokenization is best represented in the **middle layers (4–8 of 12)** of the encoder — the uncontextualized input-embedding layer has very low weight, indicating the task genuinely requires contextual information rather than being resolvable from token identity alone.

## 6 Conclusion

Supervised tokenization for Latin-script languages can be considered solved, modulo dataset-annotation inconsistencies. For lower-resource languages, and especially scripts without whitespace word boundaries, real challenges remain. Critically, performance degrades in cross-dataset setups **even when training on the target language** — pointing to annotation-guideline inconsistency across datasets (not just raw data scarcity) as a distinct, underappreciated source of remaining error.

## Relevance note (not from the paper)

This paper doesn't address Hebrew specifically and isn't about subword/BPE tokenization quality at all — it's about the word-boundary-identification sense of "tokenization." Its main transferable finding for this project's context is the field-wide pattern it confirms empirically across 122 languages/20 scripts: tasks solved for Latin scripts are measurably, consistently harder for other scripts, and annotation-consistency (not just data volume) is frequently the dominant remaining error source even for languages with training data available — a useful general caution when interpreting any Hebrew-specific tokenizer-quality metric as if data volume alone explains a performance gap.
