## Splintering Nonconcatenative Languages for Better Tokenization

## Bar Gazit, Shaltiel Shmidman, Avi Shmidman, Yuval Pinter

Ben-Gurion University of the Negev; Bar-Ilan University; DICTA, Jerusalem. ACL Findings 2025 (pages 22405–22417), arXiv:2503.14433 (submitted 18 Mar 2025, revised 2 Jun 2025). Code: github.com/MeLeLBGU/Splintering.

## Abstract

Common subword tokenization algorithms like BPE and UnigramLM assume that text can be split into meaningful units by concatenative measures alone. This is not true for languages such as Hebrew and Arabic, where morphology is encoded in root-template patterns, or Malay and Georgian, where split affixes are common. We present SPLINTER, a pre-processing step which rearranges text into a linear form that better represents such nonconcatenative morphologies, enabling meaningful contiguous segments to be found by the tokenizer. We demonstrate SPLINTER's merit using both intrinsic measures evaluating token vocabularies in Hebrew, Arabic, and Malay, as well as on downstream tasks using BERT-architecture models trained for Hebrew.

## 1 Introduction

Subword tokenizers (BPE, WordPiece, UnigramLM) assume linear segmentation of words, but in nonconcatenative languages (NCLs) like Hebrew and Arabic, units of meaning are intertwined within words and cannot be separated linearly — root letters are not adjacent. Example: in Hebrew לעבוד ("to work"), the root letters ע-ב-ד are placed inside an infinitive template realized by the surrounding ל and ו. The same root ע-ב-ד appears as one contiguous substring in a sentence like "עבדתי על המצגת" ("I worked on the presentation") but is broken apart by the templatic ו in "העבודה הקשה השתלמה" ("The hard work paid off"). This forces linear tokenizers to split words into morphologically-incoherent tokens, losing the model's ability to generalize across forms of the same lemma, and reducing performance on tasks like text generation and translation.

SPLINTER is a statistical algorithm that linearizes NCL text by iteratively pruning characters from words to isolate template letters from root letters, producing a rearranged sequence that any ordinary linear tokenizer (BPE etc.) can then process as usual. Design constraints: the transformation must be reversible; it should integrate smoothly with existing tokenizers without requiring implementation changes; it should apply only to the intended language(s), not the whole text; and it should work across vocabulary-size regimes — from large NCL-primary vocabularies (DictaBERT has 128K tokens) to the small NCL allocation inside massively multilingual models (GPT-4o allocates only ~2.3K tokens to Hebrew).

## 2 Method

**Core idea.** In NCLs like Hebrew, many words are root letters embedded in a morphological template. Since there are far fewer templates than roots, template letters appear in more consistent positions across words than root letters do. Empirically, for Hebrew and Arabic, whenever a word is longer than 3 characters, there is always at least one single-letter deletion that transitions it to a different, existing word while preserving the same root (not every deletion works — e.g. removing ד from לעבוד gives the non-word לעבו, which is rejected). Repeating this process iteratively reduces a word down to just its root letters, isolating the root from the template.

**Worked example** (Section 2, Figure 1): לעבוד ("la'avod", "to work") → remove ו (reduction "3:ו") → לעבד → remove ל (reduction "0:ל") → root עבד. Each reduction is encoded as position+letter (e.g. "3:ו" = "the letter ו was at position 3"). The resulting token stream becomes: "3:ו,0:ל" + "עבד" — i.e. two template-letter symbols plus the isolated root, instead of the Vanilla BPE tokenizer's linear split "לע" + "בוד" (which cuts the root ע-ב-ד across two tokens).

**Reduction-map construction (training time, corpus-driven):**
1. Build a unigram frequency dictionary from a target-language corpus: strip diacritics (Hebrew only), split on whitespace/punctuation, discard words appearing <10 times or containing foreign-language letters, and normalize Hebrew final/non-final letter forms both ways (so e.g. הולך "holech" and הולכים "holchim" both clearly retain the root ה-ל-כ after normalization — reversed at output time to keep the transformation lossless).
2. For each word w of length k ≥ 4 (chosen since most Semitic roots are 3 letters), evaluate every possible single-character reduction {r₀...r_{k-1}}; score each reduction by the corpus frequency of the resulting word (0 if it's not a real word). Sum scores per (word-length, reduction) pair across the whole corpus, then rank reductions from most to least frequent per word length.
3. Second pass: for each word, walk its length's ranked reduction list and apply the *first* reduction that yields an existing word (discarding alternatives) — prioritizing the most frequent/template-like reductions.
4. At inference, a beam search (beam width b=3, depth d=3) selects the best-scoring reduction path at each step, repeating until the word reaches length 3 (the Semitic-root floor). Each reduction becomes a new composite symbol added to the alphabet (252 symbols for Hebrew, 400 for Arabic, 460 for Malay in this paper's experiments), which is then fed to a standard subword tokenizer (BPE or UnigramLM) exactly as if it were ordinary text.

**More worked examples** (vocab size 2K, actual tokenizer outputs): חישוב ("xišuv", computation) — Vanilla BPE: "ח" + "ישוב"; BPE+SPLINTER: "1:י,3:ו" (template) + "חשב" (root). הפשוט ("ha-pašut", "the simple.sg.masc") — Vanilla BPE: "הפ" + "ש" + "וט" (3 tokens); BPE+SPLINTER: "0:ה,3:ו" (template) + "פשט" (root).

## 3 Intrinsic Evaluation

Trained BPE and UnigramLM tokenizers (SentencePiece, default settings) on raw text vs. SPLINTER-processed text, across 7 vocabulary sizes (800 to 128K), for Hebrew, Arabic, and Malay, using November 2023 Wikipedia dumps (1.9GB Hebrew, 3.0GB Arabic, 0.4GB Malay) for both corpus statistics and tokenizer training.

**Vocabulary overlap**: across all three languages, even at the maximal 128K vocabulary, the intersection between Vanilla and SPLINTER vocabularies stays below 75% (linear extrapolation suggests 85% overlap would need ~780K vocab — far beyond any real LLM's Hebrew allocation) — confirming SPLINTER produces substantially different vocabularies, not just a cosmetic relabeling.

**Cognitive plausibility** (Beinborn & Pinter 2023 metric, correlation with human lexical-decision response time/accuracy on the HeLP dataset): SPLINTER-enhanced tokenizers correlate better with human lexical processing across all 7 vocabulary sizes, both BPE and UnigramLM.

*Table 2 (Hebrew, vocab=128K, HeDC4 corpus):*

| Tokenizer | Type | Cognitive plausibility | Rényi efficiency | Tokens/word | 4+ token words | 1-char tokens | Distinct neighbors |
|---|---|---|---|---|---|---|---|
| BPE | Vanilla | 0.157 | 0.524 | 1.146 | 0.53% | 6.00% | 2674 |
| BPE | SPLINTER | **0.179** | **0.527** | 1.165 | 0.98% | 6.81% | 2640 |
| UnigramLM | Vanilla | 0.151 | 0.505 | 1.162 | 0.56% | 9.42% | 2440 |
| UnigramLM | SPLINTER | **0.171** | 0.485 | 1.176 | 1.00% | 12.46% | 2308 |

*Table 3 (Hebrew, BPE, across vocab sizes):* SPLINTER improves cognitive plausibility and (mostly) Rényi efficiency at every vocab size tested (800 through 128K), but **consistently costs compression** — Tokens/word is higher for SPLINTER at every single vocab size (e.g. at 128K: 1.165 vs. 1.146; at 2K: 2.270 vs. 2.137; at 800: 2.890 vs. 2.543), and 4+-token-word rate roughly doubles at small vocab sizes (e.g. at 800: 28.70% SPLINTER vs. 16.03% Vanilla). The paper explicitly notes this compression cost matters for generative LMs.

## 4 Downstream (Extrinsic) Evaluation

Splinter-BERT-base was pretrained from scratch — same corpus, same hyperparameters as DictaBERT, only the pre-tokenization changed — then both were fine-tuned per task. The paper describes these as "lower-bound estimates" since no hyperparameter tuning was done, and reports single runs with no variance.

*Table 5 (downstream results, Hebrew):*

| Task | DictaBERT (raw) | Splinter | Delta |
|---|---|---|---|
| QA F1 | 72.9 | 74.4 | +1.5 |
| QA EM | 63.6 | 65.4 | +1.8 |
| Syntax LAS | 89.0 | 89.0 | 0.0 |
| Prefix-segmentation accuracy | 99.1 | 99.3 | +0.2 (paper frames this as "over 20% reduction in errors" given the near-ceiling baseline) |

No gender, number, or construct-state agreement evaluation is included — tasks are QA (HeQ), dependency-parsing LAS, and prefix-segmentation accuracy only. All experiments use BERT-base encoders; the paper's Conclusion lists testing a large multilingual *generative* model as future work, not something done here.

## Limitations (paper's own)

The method is limited to templatic/root-pattern morphology — it does not handle infixes or circumfixes (relevant to Malay/Georgian-style split affixes, which the paper evaluates with a related but distinct mechanism not detailed in the main results above).

## Relevance note (not from the paper)

Splinter requires training a new tokenizer and new embeddings on its output — every experiment in the paper trains a tokenizer and model from scratch on Splinter-processed text; it is not described or shown as a drop-in preprocessing step for an already-trained model's existing vocabulary (e.g. it could not be applied directly to DictaLM's current tokenizer without retraining/continued pretraining on the new alphabet). Its real downstream gains are modest and specific to QA/segmentation, not morphological-agreement accuracy, and its compression cost runs directly counter to the finding in Goldman et al. 2024 ("Unpacking Tokenization") that compression quality correlates most strongly with *generation*-task performance specifically — a genuine, uninvestigated tension between the two papers' findings.
