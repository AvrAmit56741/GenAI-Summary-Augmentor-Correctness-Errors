# Hebrew- and Semitic-specific linguistic angles for MorphEvalHeb, plus tokenizer verification

Scope note (2026-12-08): about 20 tool calls. Tokenizer facts were checked directly against Hugging Face files (tokenizer.json / vocab.json / config.json downloaded and compared in a scratch script). Literature came from web search plus a few page fetches. Items marked "snippet-only" were seen only in search results. "R1" means the first-round report (`reports/Novel research leads for MorphEvalHeb.md`) or its tokenizer notes.

## Q1. Vocalization (niqqud) and unvocalized-text ambiguity

### Takeaway
Strong, open Hebrew diacritizers exist: Dicta's `dictabert-large-char-menaked` (SOTA on modern-Hebrew vocalization benchmarks, according to its card), D-Nikud, and DIVRIT. There is also a human-verified homograph challenge set. No paper was found, in Hebrew or Arabic, that tests diacritization as a preprocessing step or a feature for NLI, QA or factual consistency. "Diacritize then verify" and "homograph ambiguity as a measured cause of errors" are both open. Overlap with R1: none (R1 raised analyzer ambiguity on unvocalized text only as a risk).

### Cited Findings
- `dicta-il/dictabert-large-char-menaked` is a character-level BERT (config vocab_size 1024, architecture `BertForDiacritization`) fine-tuned from DictaBERT-large-char on expert-vocalized modern Hebrew. As of 2025-03 its card claims "SOTA performance on all modern Hebrew vocalization benchmarks" against open-source and commercial LLMs. It can keep or strip matres lectionis (`mark_matres_lectionis`), and it is not meant for Biblical, Rabbinic or poetic text. CC-BY-4.0 — [HF card](https://huggingface.co/dicta-il/dictabert-large-char-menaked)
- Dicta also publishes `dictabert-char` and `dictabert-char-spacefix` (seen in the dicta-il model list via the HF API) — [dicta-il on HF](https://huggingface.co/dicta-il)
- The EACL 2023 Hebrew Homograph Challenge Set evaluates contextual Hebrew models on homograph analyses. Models were about as effective with few-shot setups as with extensive supervised training — [Shmidman et al. 2023](https://aclanthology.org/2023.eacl-main.59); [arXiv 2405.07099](https://arxiv.org/abs/2405.07099)
- Gershuni & Shmidman (LAW XX, July 2026) audited that challenge set with frontier LLMs. On 12 homograph sets (7,241 sentences, 271 confirmed annotation errors), Gemini 3 Pro reached 83.6% recall and 99.1% precision, against 62.4% and 42.8% for two human experts. They release a human-verified gold standard and a corrected challenge set — [ACL Anthology 2026.law-main.4](https://aclanthology.org/2026.law-main.4/)
- DIVRIT (late 2025) treats Hebrew diacritization as zero-shot word-level classification over candidate patterns (snippet-only) — [arXiv 2510.26521](https://arxiv.org/abs/2510.26521v2). D-Nikud combines LSTMs with pretrained models (snippet-only) — [arXiv 2402.00075](https://arxiv.org/pdf/2402.00075)
- The Dicta-LM 3.0 paper includes a nikud (diacritization) task in its Hebrew chat-model benchmark suite (snippet-only) — [arXiv 2602.02104](https://www.arxiv.org/pdf/2602.02104)
- Arabic: partial diacritization (only characters readers would likely misread) is proposed as useful for LMs, MT and POS tagging. No NLI or QA result was found — [ElNokrashy & AlKhamissi, ArabicNLP 2024](https://aclanthology.org/2024.arabicnlp-1.8). A CAMeLBERT tagging paper notes that dropped diacritics increase Arabic morphosyntactic ambiguity — [arXiv 2110.06852](https://arxiv.org/pdf/2110.06852)

### Inferences
- **Lead V1, "Ambiguity-attributed errors" (measurement).** Novelty: high. Effort: 2-4 days. Fit: current paper (one paragraph) or thesis.
  - *Core idea.* Run the menaked model on the source article and on the summary. For each error span, mark whether the original word or the substituted word is a homograph, meaning the same consonantal string has two or more vocalizations with different analyses. Then measure whether error rates in the 14 LLMs are higher on homograph-bearing tokens than on matched non-homographs. Ambiguity can be quantified from the analyzer itself: the number of analyses from DictaBERT-lex/morph, or the diacritizer's entropy.
  - *Prior work.* The homograph challenge sets above (intrinsic disambiguation only). No study links Hebrew homography to generation or factual errors.
  - *Design.* Logistic regression of "error at token" on homograph status, analysis entropy, frequency and length, with generator fixed effects. Also report the detection rate of the MorphEvalHeb verifier per stratum.
  - *Risks.* Diacritizer errors cluster on exactly the ambiguous tokens, so validate on the corrected challenge set. Confounding with frequency.
- **Lead V2, "Diacritize-then-verify" (intervention).** Novelty: high (no Hebrew or Arabic diacritized-NLI work found). Effort: about 1 week. Fit: thesis.
  - *Core idea.* Feed the verifier the vocalized article and summary, or only the vocalized ambiguous words (partial diacritization, following the Arabic idea above).
  - *Design.* NeoDictaBERT's WordPiece vocab has almost no niqqud tokens, so pure vocalized input is out of distribution. Two workable options:
    - Fine-tune with vocalized input on the existing synthetic data, using the char-level DictaBERT as an alternative backbone.
    - Use diacritization only as a feature: flag a mismatch when the summary token's predicted vocalization contradicts the aligned source token's. This would catch binyan swaps (e.g. pi'el vs. pu'al written identically in ktiv male) that are invisible in consonantal text.
  - *Risks.* Diacritizer errors propagate, and the vocalization of the *wrong* summary word is predicted in a wrong context. Ironically, that may make it agree with the error.
- **Lead V3, homograph-pair contrast sets.** Novelty: medium. Effort: low. Fit: current paper or thesis.
  - *Core idea.* Use the menaked model to extend the injection pipeline with a "homograph substitution" family: swap a word for a different reading of the same letters, in contexts where the reading changes meaning.
  - This matches the project's homograph family and pairs with R1's counterfactual margin. It is partial overlap with R1, which uses the injectors as neighbors.

### Gaps
- No Hebrew or Arabic study found that measures NLI, QA or factuality with versus without diacritics. This was checked with one Arabic search and one Hebrew search, so a dedicated ACL Anthology pass is advisable.
- The menaked model's per-word accuracy on news text and its homograph accuracy were not checked (the card gives no numbers in the part read).
- The number of homograph sets in the full EACL 2023 challenge set was not stated on the page read.

## Q2. Canonicalization via morphological analysis, and morphology-informed encoders for NLI

### Takeaway
Dicta ships every component needed to canonicalize both texts: segmentation, lemmas (lex), full morphology (morph), syntax, and a joint model. Prior evidence that *adding* predicted morphological features to BERT-style encoders helps is weak: no practical gain with predicted features in a multi-language study. No study of morphological canonicalization for NLI or factual consistency was found. The novel framing is not "add features to improve accuracy". It is a **dual-channel check**: compare surface-faithful vs. lemma-canonical verification and treat their *disagreement* as the morphological error signal. Overlap with R1: partial (R1's AFC symbolic agreement sub-score and analyzer-tool cascade).

### Cited Findings
- The dicta-il HF organization lists `dictabert-seg`, `dictabert-lex`, `dictabert-morph`, `dictabert-syntax`, `dictabert-parse`, `dictabert-joint`, `dictabert-tiny-joint`, `dictabert-ner`, `dictabert-large-ner`, `dictabert-heq`, `dictabert-large-heq`, `dictabert-sentiment`, `dictabert-splinter`, `dictabert-char*`, `dictabert-large-char-menaked`, `neodictabert`, `neodictabert-bilingual`, `neodictabert-bilingual-embed`, BEREL (Rabbinic) and DictaLM 2.0/3.0 families — [HF API, author=dicta-il](https://huggingface.co/dicta-il)
- Klemen, Krsnik & Robnik-Šikonja added POS tags and UD features to BERT and LSTM models for several morphologically rich languages, on NER, dependency parsing and comment filtering (not NLI). For BERT, features helped only dependency parsing and only when high quality; *predicted* features gave no practical improvement. The authors suggest BERT already captures much morphology — [arXiv 2011.12432 / NLE 2022](https://arxiv.org/abs/2011.12432)
- Gueta, Goldman & Tsarfaty (2023) show morphologically driven tokenization improves Hebrew pretraining (background, R1) — [arXiv 2311.00658](https://export.arxiv.org/pdf/2311.00658)
- SPLINTER gives Hebrew BERT small gains (QA F1 72.9 → 74.4) (R1). Its checkpoint is public as `dicta-il/dictabert-splinter`; see Q5 — [arXiv 2503.14433](https://arxiv.org/html/2503.14433v2)

### Inferences
- **Lead C1, "Surface-vs-canonical disagreement score".** Novelty: medium-high. Effort: about 1 week. Fit: current paper (as an ablation) or thesis.
  - *Core idea.* Verify (A, S) twice: once on the surface text and once on a canonical view (lemmatized, clitics split by dictabert-seg, features stripped).
  - Morphology-driven errors are, by construction, invisible in the canonical view. So "surface says unfaithful, canonical says faithful" localizes and *types* an error as morphological, with no learned weights.
  - *Prior work.* No canonicalize-then-NLI work found. The predicted-features null result above argues against feature *concatenation* but not against a contrastive view.
  - *Design.*
    - Fine-tune a second verifier head on canonicalized pairs, or zero-shot by feeding canonical text.
    - Report the AUC of the disagreement score on the 4,024 pairs, per family, and the 265 real errors.
    - Expected pattern: semantic (entity/number) errors flip both views, while agreement, binyan and prefix errors flip only the surface view.
  - *Risks.* Lemmatization collapses meaningful distinctions (e.g. the binyan is partly lost in the lemma), so the canonical view should keep root and binyan but drop agreement features. Analyzer errors on unvocalized text interact with Q1.
- **Lead C2, "Feature-mismatch alignment" (symbolic).** Novelty: medium. Effort: low.
  - Align source and summary tokens by lemma (dictabert-lex) and compare dictabert-morph features (gender, number, person, tense, binyan, definiteness, construct state).
  - An unweighted count of mismatches on aligned predicate-argument pairs is a training-free baseline. This is the same as R1's AFC lead, extended to binyan and definiteness; use unweighted variants per the project's no-severity rule.
- Do not frame any lead as "morphological tags improve NLI accuracy". The evidence suggests small or no gains.

### Gaps
- No 2023-2026 paper found on morphology-informed transformers specifically for NLI or factuality (one search; Turkish/Finnish NLI work not checked).
- Accuracy of dictabert-morph/lex on LLM-generated (possibly ungrammatical) text is unknown.

## Q3. Linguistic theory: binyan, agreement, smichut, spelling, and semantic roles ("agency-change" metric)

### Takeaway
Hebrew binyanim encode voice and causativity: active/passive pairs such as pa'al/nif'al, pi'el/pu'al and hif'il/huf'al, and reflexive/reciprocal hitpa'el. Binyan swaps and agreement flips therefore often change *who did what to whom* without changing the lemma set. That is exactly the case where bag-of-content NLI fails. English NLI is known to confuse entities and roles. But the only Hebrew SRL resource found is a 2020 projected lexicon from movie subtitles, so an SRL-based "agency-change" metric would need its own lightweight role extraction (e.g. from dictabert-syntax dependencies). No prior work links morphological error families to semantic-role changes. Overlap with R1: none.

### Cited Findings
- Hebrew SRL: Eyal & Elhadad (LREC 2020) built the first Hebrew SRL lexical resource by projecting English FrameNet/PropBank annotation onto Hebrew movie subtitles, with an mBERT baseline. Code and data are at github.com/bgunlp/hebrew_srl. No 2024-2026 Hebrew SRL dataset was found — [ACL Anthology 2020.lrec-1.727](https://aclanthology.org/2020.lrec-1.727); [arXiv 2005.08206](https://arxiv.org/pdf/2005.08206)
- An AAAI-hosted abstract reports that NLI models "do not capture the notion of entity and role well", e.g. inferring "Peter signed a deal" from "John signed a deal". It proposes an attention modification and a benchmark (snippet-only; exact paper not identified) — [AAAI](https://aaai.org/?p=52073)
- HeSum (Paz-Argaman et al., 2024) is a 10K professionally written Hebrew news summarization dataset. Its authors argue that construct-state nouns and flexible word order make Hebrew generation harder. It has no faithfulness annotation — [arXiv 2406.03897](https://arxiv.org/html/2406.03897v3); venue listed as both LoResMT 2024 and Findings of ACL 2024 ([ACL Anthology 2024.loresmt-1.2](https://aclanthology.org/2024.loresmt-1.2.xml), [2024.findings-acl.381](https://aclanthology.org/2024.findings-acl.381))
- A 2026 Hebrew coreference benchmark proposes an evaluation protocol for morphologically complex text. This matters for the pronoun-reference family, because pronominal suffixes are bound morphemes (snippet-only) — [arXiv 2604.17108](https://arxiv.org/pdf/2604.17108)

### Inferences
- **Lead L1, "Agency-change" (role-preservation) metric.** Novelty: high. Effort: 1-2 weeks. Fit: thesis chapter or short paper; one table in the current paper if cheap.
  - *Core idea.* Map each of the 26 families onto a role-level effect:
    - (a) changes argument roles: binyan voice/causative swap, subject-agreement flip that re-attaches the predicate to another noun, ש/ו clitic re-parse, pronoun reference;
    - (b) changes a role's referent features: number, gender, definiteness through smichut or ה;
    - (c) changes the relation between propositions: connectives;
    - (d) role-neutral.
  - Extract shallow (predicate lemma, agent, patient) triples from dictabert-syntax dependencies plus binyan (passive → patient is the subject). Score the role-tuple match between aligned source and summary predicates.
  - *Prior work.* The English NLI role-confusion findings above, and HANS-style subject/object swaps (background, not re-verified). No Semitic or morphology-based work was found.
  - *Design.*
    - On the 4,024 pairs, report (i) the share of each family that changes the role tuple and (ii) verifier recall on role-changing vs. role-preserving errors. Hypothesis: the verifier misses role-changing errors most, because lemmas and entities are unchanged.
    - Add a role-tuple mismatch sub-score and test whether it recovers single-error misses.
    - Present families side by side, with no severity ordering (project rule).
  - *Risks.* Parser accuracy on unvocalized passive forms; binyan-to-voice is not one-to-one (nif'al can be inchoative or reflexive; hitpa'el can be reciprocal). Needs a small native-speaker check of about 100 items.
- **Lead L2, ktiv male/haser and spelling-variant robustness (negative control).** Novelty: medium. Effort: low.
  - Generate *faithful* variants that differ only in plene/defective spelling or orthographic convention, and measure the verifier's false-alarm rate.
  - This tests whether the verifier keys on surface letters, a confound for the gender-ה and prefix families.
  - No source was found on spelling-variant robustness of Hebrew encoders (gap).
- **Lead L3, smichut definiteness.** In construct state the definite article attaches to the last noun, so a misplaced ה changes the referent's definiteness or scope. It is a cheap targeted contrast set inside L1's (b) class. No prior factuality work was found.

### Gaps
- No 2023-2026 Hebrew SRL corpus or Hebrew PropBank was found (one search).
- No source was found quantifying how often binyan alternation maps to voice/causativity in news text.
- The AAAI role-confusion paper's exact citation could not be identified from the snippet.

## Q4. Hebrew resources 2023-2026 (models, NLI/QA, summarization, factuality data)

### Takeaway
Hebrew NLI moved quickly in 2025-2026. HebNLI (machine-translated MNLI), LCHAIM (translated ConTRoL, ACL Findings 2025), AlephBench, and especially **HEntailment** (Keinan & Tsarfaty, Nov/Dec 2026, EACL) are available.
- HEntailment is a *native* 173K-pair Hebrew NLI benchmark built from five native datasets, with HeSum and HebSummaries among its test sources.
- A public NeoDictaBERT checkpoint fine-tuned on it scores only 0.53-0.63 macro-F1 on the summary-derived subsets.
- No Hebrew human-annotated *summary factuality* dataset was found.

HEntailment is now the closest Hebrew competitor and baseline for MorphEvalHeb, and it was not in R1.

### Cited Findings
- **HEntailment.** Keinan & Tsarfaty, "Lost in Translation, Found in Other Benchmarks: Cross-Task Transfer for NLI" (arXiv v1 27 Nov 2026, v2 3 Dec 2026; listed as accepted to EACL).
  - Converts native Hebrew tasks into NLI (premise-hypothesis synthesis, contradiction generation, neutral selection): 173K pairs from five native datasets.
  - Human validation kappa 0.763. Zero-shot LLMs reach 0.874 and 0.740 macro-F1.
  - Translated and native NLI data "are not interchangeable" — [arXiv 2611.37176](https://arxiv.org/abs/2611.37176)
- **HEntailment-NeoDictaBERT checkpoint** (`ronke21/HEntailment-neodictabert`). Test macro-F1 for this checkpoint, with the paper's 3-seed mean in parentheses:
  - HeQ 0.832 (0.893), QASem 0.754 (0.800), **HeSum 0.532 (0.615)**, **HebSummaries 0.631 (0.655)**, Hebrew-Paraphrase 0.773 (0.842).
  - Translated sets: HebNLI 0.383, LCHAIM 0.319.
  - Source: [HF card](https://huggingface.co/ronke21/HEntailment-neodictabert)
- `ronke21/hebnli-neodictabert`: NeoDictaBERT fine-tuned on HebNLI reaches 0.878 test macro-F1. It is used as a relation-extraction denoiser in a "HeRE" paper — [HF card](https://huggingface.co/ronke21/hebnli-neodictabert); HebNLI data — [HF](https://huggingface.co/datasets/HebArabNlpProject/HebNLI/blob/main/README.md) (MNLI translated with Gemini, per search snippet)
- **LCHAIM** (ACL Findings 2025): Hebrew translation of ConTRoL for long-context reasoning NLI. Best few-shot mean accuracy is about 60.12% — [ACL Anthology 2025.findings-acl.413](https://preview.aclanthology.org/anlp-naacl/2025.findings-acl.413.pdf); [HF](https://huggingface.co/datasets/HebArabNlpProject/LCHAIM/blob/main/README.md). AlephBench (Hebrew NLI, no paper details retrieved) — [HF](https://huggingface.co/datasets/HebArabNlpProject/AlephBench)
- **HeQ** QA models are published by Dicta (`dictabert-heq`, `dictabert-large-heq`, `mt5-xl-heq`) — [dicta-il](https://huggingface.co/dicta-il)
- **HeSum**: dataset `biunlp/HeSum` on HF — [arXiv 2406.03897](https://arxiv.org/html/2406.03897v3). A ChatGPT-generated Hebrew summary set also exists (`imvladikon/he_sum_chatgpt`, found via HF API; not inspected)
- **NeoDictaBERT**:
  - NeoBERT architecture (`NeoBERTLMHead`), 4,096-token context.
  - Hebrew-only version trained on 235B tokens (5 epochs) at 1,024 context plus 50B tokens at 4,096. The card recommends the bilingual variant. Technical report "coming soon".
  - Source: [HF card](https://huggingface.co/dicta-il/neodictabert)
- **Hebrew coreference benchmark** with a morphology-aware evaluation protocol (snippet-only) — [arXiv 2604.17108](https://arxiv.org/pdf/2604.17108)

### Inferences
- **Must-do baseline (current paper):** evaluate `ronke21/HEntailment-neodictabert` and `ronke21/hebnli-neodictabert` zero-shot on the MorphEvalHeb benchmark and the 265 real errors. They share MorphEvalHeb's backbone, which makes them the cleanest "generic NLI vs. morphology-targeted training" comparison. Reviewers aware of HEntailment (EACL) will ask for it.
- **Lead R1, "morphological stress test of native Hebrew NLI".** Run MorphEvalHeb's typed minimal pairs through HEntailment-trained models and report per-family recall. HEntailment's contradiction generation is not morphology-typed (as far as the abstract shows), so MorphEvalHeb's families complement it. Novelty: medium-high. Effort: 1-2 days.
- HEntailment's weak HeSum subset score (about 0.53-0.62) supports MorphEvalHeb's claim that Hebrew *summary* entailment is the hard case.

### Gaps
- HEntailment's five source datasets are named only via the HF card's test-set list. The full paper, including its contradiction-generation method and whether it contains morphological edits, was not read.
- No Hebrew human-annotated summary-factuality dataset was found. YAP, HeBERT, AlephBERT and Hebrew UD treebank status were not re-checked this session (AlephBERTGimmel is listed under dicta-il).

## Q5. Tokenizer verification items left open by R1

### Takeaway
Results of direct HF file checks:
- **Dicta-LM 3.0 did NOT extend the vocabulary.** All three 3.0 sizes reuse their base model's tokenizer unchanged except for renamed special tokens.
- **SPLINTER Hebrew BERT weights are public** (`dicta-il/dictabert-splinter`).
- **NeoDictaBERT uses exactly DictaBERT's 128K Hebrew WordPiece vocabulary**, at about 1.30 tokens per Hebrew word on project text.
- Among generator tokenizers, Qwen3 and o200k have the most Hebrew merges. Tekken has fewer, and Gemma-3 the fewest of those checked, despite its 262K vocabulary.

### Cited Findings
Method: tokenizer.json / vocab.json downloaded from HF, vocabularies compared token-by-token, and Hebrew tokens counted after byte-level decoding. Scripts were scratch-only.

- **DictaLM-3.0-24B-Base vs. Mistral-Small-3.1-24B-Base-2503.**
  - Both: byte-level BPE, |V| = 131,072, 1,000 added tokens. 131,064 of 131,072 tokens are identical with identical IDs.
  - The only 8 differences are IDs 20-27: Mistral's `<SPECIAL_20..27>` were renamed to `<|im_start|>`, `<|im_end|>`, `<tool_response>`, `</tool_response>`, `<think>`, `</think>`, `<tool_call>`, `</tool_call>`. Hebrew token inventory is identical (962 Hebrew-bearing tokens).
  - The card states the model was "originally initialized from Mistral-Small-3.1-24B-Base-2503" — [DictaLM-3.0-24B-Base](https://huggingface.co/dicta-il/DictaLM-3.0-24B-Base); [Mistral-Small-3.1-24B-Base-2503](https://huggingface.co/mistralai/Mistral-Small-3.1-24B-Base-2503)
- **DictaLM-3.0-Nemotron-12B-Base vs. NVIDIA-Nemotron-Nano-12B-v2-Base.**
  - Same 131,072 Tekken-style vocabulary. The 18 differences are special-token renames at IDs 10-27 (e.g. `[IMG]`, `[SYSTEM_PROMPT]`, `<think>` replacing `<SPECIAL_n>`).
  - Its vocabulary is identical to DictaLM-3.0-24B's. Mistral-Nemo-Instruct-2407 also has the same 962 Hebrew tokens.
  - Sources: [DictaLM-3.0-Nemotron-12B-Base](https://huggingface.co/dicta-il/DictaLM-3.0-Nemotron-12B-Base); [NVIDIA-Nemotron-Nano-12B-v2-Base](https://huggingface.co/nvidia/NVIDIA-Nemotron-Nano-12B-v2-Base)
- **DictaLM-3.0-1.7B-Base.** Its vocab.json (151,643 entries) is identical to Qwen3-1.7B-Base's. The card says it was initialized from Qwen3-1.7B-Base — [DictaLM-3.0-1.7B-Base](https://huggingface.co/dicta-il/DictaLM-3.0-1.7B-Base); [Qwen3-1.7B-Base](https://huggingface.co/Qwen/Qwen3-1.7B-Base)
- **Contrast with DictaLM 2.0**, which *extended* the Mistral tokenizer with Hebrew tokens (R1) — [arXiv 2407.07080](https://arxiv.org/html/2407.07080v1)
- **SPLINTER weights.**
  - `dicta-il/dictabert-splinter` is public under CC-BY-4.0: BertForMaskedLM, 128K vocab, custom `tokenization_splinter.py` (needs `trust_remote_code=True`). The card cites Gazit, Shmidman, Shmidman & Pinter (arXiv 2503.14433).
  - Its vocabulary shares only 8 tokens with DictaBERT's, because it is built over SPLINTER-encoded strings. This resolves R1's Lead B gap — [HF card](https://huggingface.co/dicta-il/dictabert-splinter)
- **NeoDictaBERT tokenizer.**
  - WordPiece, |V| = 128,000 (6 special tokens). `dicta-il/neodictabert` has a vocabulary identical to `dicta-il/dictabert` (same file size and same token→ID map), and the bilingual variant also has vocab_size 128,000.
  - About 119.9K of 128K entries contain Hebrew letters.
  - On 54,771 Hebrew words from project summaries/articles (one finder JSON, 200 texts): **1.30 tokens/word**.
  - Sources: [neodictabert](https://huggingface.co/dicta-il/neodictabert); [dictabert](https://huggingface.co/dicta-il/dictabert)
- **Generator tokenizers, Hebrew coverage.** Hebrew-bearing vocabulary entries, entries with ≥4 Hebrew letters, and fertility on the same 54,771-word sample:

  | Tokenizer | Total vocab | Hebrew-bearing entries | ≥4-letter entries | Tokens/word |
  |---|---|---|---|---|
  | Tekken (Mistral-Small-3.1 / Nemo / DictaLM 3.0 24B & 12B) | 131K | 962 | 150 | 2.63 |
  | Qwen3 (= DictaLM 3.0 1.7B) | 151.6K | 3,160 | 1,415 | 2.34 |
  | Gemma-3 (`unsloth/gemma-3-4b-it` copy) | 262K | 831 | 76 | 2.72 |
  | o200k (GPT-4o family) | 200K | 2,366 | 660 | not measured (tiktoken unavailable) |

  Sources: [Qwen3](https://huggingface.co/Qwen/Qwen3-1.7B-Base); [Gemma-3 tokenizer copy](https://huggingface.co/unsloth/gemma-3-4b-it); [o200k_base](https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken)
- Example: "הנאשמים נבגדו" splits in Tekken as `Ġנ|ב|ג|דו` and in Gemma-3 as `▁נ|ב|ג…`, but in NeoDictaBERT as `נבגד|##ו`. The ו suffix is an isolated token only in the encoder (from the scratch run).

### Inferences
- **R1's "natural experiment" is confirmed and stronger than R1 assumed.** DictaLM 3.0 24B holds the Mistral-Small-3.1 tokenizer *exactly fixed* (same IDs) while adding about 100B Hebrew tokens of continued pretraining (R1, from arXiv 2602.02104).
  - Hebrew errors that persist in DictaLM-3.0-24B but are absent or rarer in data-matched comparisons implicate segmentation or architecture rather than Hebrew data scarcity.
  - The same holds for the 1.7B/Qwen3 and 12B/Nemotron pairs, giving **three base→Hebrew-CPT pairs with fixed tokenizers**. This supports a clean "fixed tokenizer, more Hebrew" design (R1 Leads D/H) on 3 model pairs.
- Gemma-3's large vocabulary does not translate into Hebrew merges: it has the fewest ≥4-letter Hebrew tokens and the highest fertility. This is a cheap descriptive point for the generator audit (R1 Leads A/F).
- **R1's statement that MorphEvalHeb has "4.30 vs 1.00-1.24 tokens/word" conflicts with this measurement.** NeoDictaBERT is about 1.30 tokens per Hebrew word on project text, while generators are 2.3-2.7. Unless 4.30 refers to something else (e.g. tokens per *morpheme-relevant* unit or a different backbone), that figure should be rechecked before the paper uses it.
- Lead B (metric on SPLINTER backbone) is now feasible: fine-tune `dictabert-splinter` vs. `dictabert` (same corpus, same 128K size) as MorphEvalHeb backbones. This is a clean tokenizer-only ablation on the metric side and strengthens R1's Lead G.

### Gaps
- o200k fertility was not computed (tiktoken not installed).
- Gemma-3 was checked via an ungated mirror (`unsloth/gemma-3-4b-it`), not Google's gated repo.
- "Hebrew-bearing entries" counts any token containing a Hebrew letter. Partial-UTF-8 byte pieces were excluded, so byte-level counts are lower bounds on Hebrew-relevant entries.
- The DictaLM 3.0 technical report's own tokenizer statement was not read; the conclusion rests on direct file comparison.

## Q6. Cross-Semitic transfer: Arabic morphology-aware factuality/NLI

### Takeaway
Arabic has hallucination *evaluation* work (AraHalluEval, ArabicNLP 2025, with a "grammar" indicator; HalluTruthQA for QA), NLI datasets (ArNLI, Al Deen et al. 2023), strong morphology tooling and research (CAMeL tools/CAMeLBERT taggers, Morphemes Without Borders), and tokenizer-expansion LLMs (ALLaM, AraLLaMA, Jais). But no Arabic morphology-typed factual-consistency metric or NLI diagnostic isolating clitics, dual number or root-pattern forms was found. A Hebrew→Arabic "MorphFact-X" extension remains open. Overlap with R1: direct (R1's MorphFact-X wildcard); this round adds concrete Arabic anchors.

### Cited Findings
- **AraHalluEval** (Alansari & Luqman, ArabicNLP 2025):
  - 12 LLMs (4 Arabic, 4 multilingual, 4 reasoning) on generative QA and summarization, with 12 fine-grained indicators annotated by native speakers.
  - Summarization indicators: named-entity, value, grammar, fabrication, inference.
  - Introduces hallucination density.
  - Source: [ACL Anthology 2025.arabicnlp-main.12](https://aclanthology.org/2025.arabicnlp-main.12); [arXiv 2509.04656](https://arxiv.org/pdf/2509.04656)
- **HalluTruthQA** (2026): Arabic QA hallucination benchmark with span-level localization. It notes that AraHalluEval is response-level only (snippet-only) — [HF papers 2607.20219](https://huggingface.co/papers/2607.20219.md)
- A SemEval-2025 Task 3 system paper attributes harder Arabic hallucination detection to morphology and notes that Arabic work has been mostly sentence-level (R1 also cites it) — [arXiv 2504.18639](https://arxiv.org/html/2504.18639v1)
- **Arabic NLI**: Al Deen et al. (2023) built an Arabic NLI/contradiction dataset and found AraBERT competitive when pretrained with linguistic tasks — [arXiv 2307.14666](https://arxiv.org/abs/2307.14666v1). ArNLI (Al Jallad & Ghneim) reports about 75% accuracy (snippet-only) — [paper](https://yadda.icm.edu.pl/baztech/element/bwmeta1.element.baztech-2b454c27-4e81-4d93-a27c-ddd11633550b/c/Jallad.pdf)
- **Arabic morphology tooling**: CAMeLBERT-based morphosyntactic tagging — [arXiv 2110.06852](https://arxiv.org/pdf/2110.06852). LLM-based Arabic morphosyntactic tagging and parsing (2026, snippet-only) — [arXiv 2603.16718](https://arxiv.org/pdf/2603.16718). Root-pattern evaluation of tokenizers and LLMs — [Morphemes Without Borders, arXiv 2603.15773](https://arxiv.org/pdf/2603.15773)
- **Tokenizers**:
  - ALLaM adapted Llama-2 to Arabic via tokenizer/vocabulary expansion, then trained from scratch — [arXiv 2407.15390](https://arxiv.org/html/2407.15390v1).
  - AraLLaMA's progressive vocabulary expansion reports 63.23% word integrity vs. Jais 38.95% and LLaMA2 1.8%, with fertility 1.71 vs. Jais 1.93 (authors' own metrics) — [arXiv 2412.12310](https://arxiv.org/pdf/2412.12310)
- **Multilingual background**: mFACE (2022) multilingual factual-consistency evaluation — [arXiv 2212.10622](https://arxiv.org/pdf/2212.10622)

### Inferences
- **Lead X1, "Semitic morphological factuality transfer".** Novelty: high. Effort: 3-6 weeks. Fit: follow-up paper (= R1 MorphFact-X).
  - Port the injectors to Arabic with CAMeL tools, covering shared phenomena: verb-form (wazn) swaps analogous to binyanim, gender/number agreement including the dual, the idafa construct state analogous to smichut, and proclitics و/ف/ب/ل/ك/ال analogous to ו/ב/ל/כ/ה.
  - Evaluate (i) zero-shot cross-lingual transfer of a multilingual verifier trained on Hebrew MorphEvalHeb data, and (ii) per-family error rates of Jais/ALLaM/AraLLaMA vs. multilingual generators.
  - AraHalluEval's coarse "grammar" indicator is the closest prior work. A family-typed taxonomy is new.
  - Risks: no shared Hebrew-Arabic encoder of NeoDictaBERT's quality (a bilingual or multilingual backbone is needed); diacritic omission in Arabic adds ambiguity (link to Q1).
- **Lead X2, cross-Semitic diacritization angle.** Arabic partial diacritization (Q1) plus Hebrew menaked gives a parallel "diacritize-then-verify" experiment in two scripts. A clean typological comparison; open.

### Gaps
- No Arabic morphology-typed NLI diagnostic or factuality metric was found (two searches; a dedicated ArabicNLP 2024-2026 Anthology pass is advisable).
- Jais and ALLaM tokenizer morphology scores were not obtained from primary sources. Only AraLLaMA's own comparison was found.
- No shared Hebrew-Arabic encoder model was searched for (the HebArabNlpProject HF org hosts both Hebrew NLI sets; its Arabic holdings were not checked).
