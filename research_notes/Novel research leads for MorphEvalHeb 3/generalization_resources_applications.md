# Generalization, resources and applications for MorphEvalHeb

Scope note. Earlier reports already list, as headlines: MorphFact-X (Hebrew to Arabic/Turkish/Finnish, lead #40), a "conjunctive human real-error set" (#41, R-E: 300-500 human-annotated summaries), critique-and-revise + best-of-N Goodhart curve (#31), minimal-pair DPO (#32), metric-as-reward + hacking audit (#33), encoder-first cascade (#36), diacritize-then-verify (V1) and the ktiv male/haser control (L2). These notes do not re-propose them. They add (a) the concrete datasets, numbers and protocols that turn #40/#41/#33 into executable designs, and (b) angles not in earlier reports: HeSum training-data filtering (mFACE-style), numeral gender polarity as a family, code-switching as a family, an Arabic "native vs translated" erasure replication, and a cost/latency claim. Tool budget: ~16 calls; several numbers are single-source and are flagged.

Search budget note: the MORPHOGEN Arabic numbers and LettuceDetect-mmBERT claims came from secondary pages; marked [U] where the primary was not opened.

## Cross-Semitic / cross-morphology transfer

### Takeaway
There is still no native Arabic (or Turkish) summarization-factuality benchmark with injected morphological errors. The nearest resources use semantic categories only (entity/relation/sentence; fabrication/inference). AraHalluEval has "grammar error" only when it causes misunderstanding, and no morphology or gender indicator. "Port the pipeline to Arabic with one prompt change" is credible only if paired with (i) native Arabic summaries from XL-Sum Arabic, (ii) a native-speaker validation slice, and (iii) the translation-erasure replication. A bare port is a weak claim because HalluVerse-M3 already did LLM injection in Arabic and Turkish.

### Cited Findings
- AraHalluEval (Alansari & Luqman, ArabicNLP 2025): 12 LLMs. Summarization uses 100 randomly sampled XL-Sum Arabic test articles. Three native Arabic annotators with NLP/linguistics training; two annotate each output and a third resolves disagreements. 12 indicators: named-entity, value, factual contradiction, knowledge-source conflict, response conflict, generic, grammar error, instruction inconsistency, code-switching, fabrication, inference error, context inconsistency. — [arXiv 2509.04656](https://arxiv.org/html/2509.04656v2); [ACL Anthology](https://aclanthology.org/2025.arabicnlp-main.12)
- AraHalluEval reports no inter-annotator agreement statistic. It counts grammar errors only when they cause misunderstanding ("does not aim to assess fluency"). No morphology or gender indicator. Its stated total (5,600 outputs) does not match its stated summarization design (100 × 12 = 1,200). — [arXiv 2509.04656v2](https://arxiv.org/html/2509.04656v2)
- AraHalluEval summarization hallucination averages: GPT-4o 0.105 (lowest), o3 0.145, Allam 0.215, DeepSeek-R1 0.245, Qwen2.5 0.477, Llama 0.515, Jais 0.638, QwQ 0.730, Noon 0.743, Bloom-7b 0.783, Gemma 0.925, Fanar 1.172. The Arabic-pretrained Allam beat multilingual models. — [arXiv 2509.04656v2](https://arxiv.org/html/2509.04656v2)
- HalluVerse-M3: English, Arabic, Hindi, Turkish. QA plus dialogue summarization. Hallucinations were created by GPT-4o editing correct references by type (entity / relation / sentence). 4,038 items in total: Arabic 1,080 (300 DS), Turkish 1,046 (295 DS). Two native annotators per language; Cohen's κ is 0.79 for Arabic and 0.76 for Turkish. Non-English data was **machine-translated from English** and then checked by native speakers. — [arXiv 2602.06920](https://arxiv.org/html/2602.06920v1)
- HalluVerse-M3 results: GPT-4o reaches 88.6% on English QA and 80.2% on English DS. Sentence-level hallucinations are hardest (GPT-4o on English QA: entity 96.1, relation 86.7, sentence 74.4). Hindi DS is lowest. Hindi QA lost items because injection produced grammatical errors. — [arXiv 2602.06920](https://arxiv.org/html/2602.06920v1)
- A red-teaming faithfulness paper runs Arabic summarization faithfulness experiments on XL-Sum Arabic and a Saudi privacy-policy dataset (snippet only, not opened) [U]. — [arXiv 2606.25476](https://arxiv.org/pdf/2606.25476)
- mFACE measured XL-Sum Arabic reference summaries: only 45.19% were judged entailed by their article (mT5-XXL NLI). The 45-language average is 41.37%. — [mFACE, arXiv 2212.10622](https://arxiv.org/html/2212.10622v2)
- Turkish: Turk-LettuceDetect trains Turkish hallucination detectors (Turkish ModernBERT, TurkEmbed4STS, EuroBERT) on a machine-translated RAGTruth: 17,790 instances across QA, data-to-text and summarization. — [arXiv 2509.17671](https://arxiv.org/html/2509.17671v1)
- MORPHOGEN (NeurIPS 2025 listing) tests gender-conditioned morphology in French, Arabic and Hindi across 15 LLMs (0.5B-70B). Per a secondary review, Arabic CGA is 74.74% for Gemma-27B vs 14.10% for Gemma-2B, with a masculine default, especially in Qwen [U, secondary]. — [NeurIPS listing](https://neurips.cc/virtual/2025/122350); [Moonlight review](https://www.themoonlight.io/review/morphogen-a-multilingual-benchmark-for-evaluating-gender-aware-morphological-generation)
- ArabiGEE proposes a hierarchical Arabic grammatical-error-explanation taxonomy. In it, a gender agreement error is explained at both the morphological and syntactic layers (snippet only) [U]. It could serve as a mapping target for the 17 Hebrew-specific families. — [arXiv 2606.10765](https://arxiv.org/pdf/2606.10765)
- Multilingual encoders: LettuceDetect has EuroBERT-based multilingual detectors and an `lettucedect-v2-mmbert-base` checkpoint. A poster claims mmBERT-small (140M) beats EuroBERT/Ettin, at ~91% accuracy on Danish/German hallucination detection [U, poster]. — [LettuceDetect README](https://cdn.jsdelivr.net/gh/KRLabsOrg/LettuceDetect@main/README.md); [RESOURCEFUL 2026 poster](https://resourceful-workshop.github.io/resourceful-2026/data/materials/thoresen_a_poster.pdf); [MultiWikiQHalluA](https://arxiv.org/pdf/2605.02504)

### Inferences
- **Lead A (rank 2): "MorphEvalAr: the taxonomy transfers, and so does the translation erasure."**
  - **Data:** 300 XL-Sum Arabic test articles, filtered to articles whose reference passes an NLI check, since about 55% of references are not entailed. Generate summaries with 2 LLMs via OpenRouter, then inject with the same pipeline.
  - **Taxonomy mapping:** Map the 17 Hebrew-specific families to Arabic. Most map directly: gender/number agreement, construct state (idafa), binyan/form (wazn), prefixed prepositions and conjunctions, dual, broken plural, and definiteness with the clitic al-. Flag the families that have no counterpart.
  - **Native slice:** 2 native annotators label 200 pairs, the HalluVerse-M3 design (κ ≈ 0.76-0.79 achievable).
  - **Encoders:** Train the verifier on Arabic encoders, CAMeLBERT/AraBERT [U, not verified this round], and on a single multilingual encoder (mmBERT or EuroBERT) that hosts both languages.
  - **Headlines:** (1) Family-level transfer: a Hebrew-trained multilingual verifier, applied zero-shot to Arabic, recovers X% of in-language AUC on the shared families. (2) The 19-27% English-translation erasure replicates (or not) for Arabic.
  - **Cost:** about $30-80 of API time [Derived from pipeline scale, not sourced].
  - **Novelty:** The novelty is the morphological family axis plus native source text. HalluVerse-M3 is translated and semantic-only, and AraHalluEval has no morphology indicator. This makes "native, morphology-typed, and erasure-tested" a defensible gap claim.
- A pure "one prompt change" claim is weak on its own. HalluVerse-M3 already shows LLM-edit injection in Arabic and Turkish, and its injections produced grammatical errors in Hindi. The stronger claim is that the *taxonomy*, not the prompt, transfers, measured by per-family detector AUC and native validity rate.
- Turkish is a good contrast case. It is agglutinative with no grammatical gender, so gender families should be "N/A". That gives a built-in negative control: families that exist only in Semitic languages should show no Turkish analogue.

### Gaps
- No native (non-translated) Arabic or Turkish summarization-factuality dataset with human labels was found beyond AraHalluEval's 100-article slice, which reports no agreement statistic.
- MORPHOGEN Arabic numbers are from secondary summaries; primary not opened.
- Arabic encoder (CAMeLBERT/AraBERT) suitability for NLI-style verification was not checked this round. Amharic and Maltese summarization-factuality resources were not searched (budget).

## Native human-labeled evaluation

### Takeaway
The credible low-cost template is HalluVerse-M3 / AraHalluEval: 2 native annotators per item with expert adjudication, plus a reported κ or α. A target of about 300 native Hebrew LLM summaries gives a 95% AUC CI of about ±0.06 [Derived]. Recent low-resource summary-annotation work shows that consistency is the hardest criterion to agree on (Basque α = 0.44), so use binary or span labels, not Likert. Earlier reports already propose the set (#41/R-E). What follows adds the protocol numbers.

### Cited Findings
- mFACE human evaluation: 100 random test items per language × 45 languages, 3 raters per item. Raters were 388 bilingual native speakers who had to pass a 25-question screener at ≥85% accuracy. Attribution was binary ("fully attributable"). The paper claims "high" agreement but reports no statistic. — [mFACE](https://arxiv.org/html/2212.10622v2)
- Basque/Spanish (Barnes et al., 2025): 45 Basque articles and 1,020 summaries (900 from LLMs), 3 annotators in triple-annotated rounds, 5-point Likert. Ordinal Krippendorff α for consistency was only 0.44 in the final round, against 0.66-0.72 for the other criteria. Guideline refinement raised α from 0.34-0.68 to 0.54-0.75. Among LLM judges, only GPT-4o tracked consistency (ρ = 0.574); open judges and automatic metrics did not. Time and cost are not reported. — [arXiv 2503.17039](https://arxiv.org/html/2503.17039v2)
- HalluVerse-M3 shows that 2 native annotators with bachelor's degrees, plus training and discussion-based adjudication, reach κ = 0.74-0.83 on binary or typed hallucination labels. — [arXiv 2602.06920](https://arxiv.org/html/2602.06920v1)
- AraHalluEval: 2 native annotators plus 1 expert adjudicator; no agreement statistic reported. Reviewers can flag this kind of omission. — [arXiv 2509.04656v2](https://arxiv.org/html/2509.04656v2)
- Other candidates surfaced but not opened: a Bangla QA-based factual-consistency metric with human agreement [U] ([arXiv 2602.16843](https://arxiv.org/pdf/2602.16843)); about 20K human annotations across 8 languages [U] ([arXiv 2507.08342](https://arxiv.org/html/2507.08342v1)); X-Ling-Sum, with 14 languages and human scores, where judge agreement varies by language [U] ([INLG 2026](https://aclanthology.org/2026.inlg-long.59.pdf)).

### Inferences
- **Lead B (rank 1, prerequisite): "HebFaith-300", the first native Hebrew LLM-summary faithfulness gold.**
  - **Sources:** 150 HeSum/HebSummaries articles × 2 generators (DictaLM-3.0 + one frontier model) = 300 summaries.
  - **Labels:** 2 native annotators label each summary with a binary "contains an unsupported or altered fact" plus spans and a family tag, using the paper's taxonomy. A third person adjudicates.
  - **Reporting:** Cohen's κ for the binary label and span-F1 agreement.
  - **Statistical power [Derived, Hanley-McNeil]:** at AUC ≈ 0.8, 150 positive + 150 negative items give SE ≈ 0.026, a 95% CI of about ±0.05. 100/100 gives ±0.06. At a realistic 30% error base rate, 300 items (90/210) give ±0.06.
  - **Enrichment:** If the native error rate is low, enrich the pool with summaries the verifier or LLM jury flags. Then report results with inverse-probability weights, or PPI as already proposed in #36.
  - **Why binary, not Likert:** this follows the Basque α = 0.44 result.
  - **Headline:** MorphEvalHeb (trained only on injected data) vs HEntailment-trained NLI vs GPT-class judge AUC on native errors. This directly answers the paper's "no human labels" limitation.
- **Lead B add-on:** a "family-frequency in the wild" table, i.e. what share of real errors fall in the 17 Hebrew-specific families. This is the single number reviewers will want, and no prior report quantifies it.
- **Workload estimate [Derived, assumption]:** about 3-4 min per summary-article pair × 300 × 2 annotators ≈ 30-40 annotator-hours.

### Gaps
- No source found reporting annotation cost or time per item for a low-resource summary-faithfulness study, so Hebrew annotator rates are unsourced.
- No Hebrew human-annotated summary-faithfulness dataset was found. This is consistent with earlier reports' searches.

## Downstream use: reward, reranker, filter, guard

### Takeaway
The best-documented effect size is mFACE's NLI filtering of XL-Sum. Its human "fully attributable" rate rose only from 0.47 to 0.52 at best-NLI, while ROUGE-L stayed flat (about −0.7 to +0.35). Automatic NLI rose much more (64.4 to 76.5). Expect metric-driven gains to look large on the metric and modest with humans, which is itself a reportable finding. Since HeSum was not in mFACE's 45 languages, **HeSum/HebSummaries filtering with a morphology-aware verifier is open**.

### Cited Findings
- mFACE filter: mT5-XXL NLI (ANLI + XNLI-dev), keep an example if p(entailed) > 0.5. Average over 45 XL-Sum languages: Vanilla ROUGE-L 33.65 / NLI 64.40. Filtered (best-ROUGE) 34.00 / 72.17. Filtered (best-NLI) 32.98 / 76.49. Controlled generation (best-ROUGE) 33.00 / 72.17. A random-subset control gives 33.44 / 69.62, so part of the NLI gain comes from training on less data. — [mFACE](https://arxiv.org/html/2212.10622v2)
- mFACE human attribution: Vanilla 0.44 / 0.47, Filtered 0.46 / 0.52, Controlled 0.49 / 0.47 (best-ROUGE / best-NLI checkpoints). XL-Sum *reference* summaries score only 0.31. Hebrew is not among the 45 languages. — [mFACE](https://arxiv.org/html/2212.10622v2)
- DPO with factuality signals for summarization: preference learning from multiple imperfect factual-consistency metrics [U, snippet only] ([arXiv 2605.26840](https://arxiv.org/pdf/2605.26840)). F-DPO uses binary factuality labels with a factuality-aware margin [U] ([arXiv 2601.03027](https://arxiv.org/pdf/2601.03027v3)). TrueBrief applies DPO on synthetic hallucination pairs for small LMs ([arXiv 2601.04212](https://arxiv.org/html/2601.04212v1)). DeFactoX applies curriculum DPO with a FactScore signal to Hindi veracity explanations, not summarization ([arXiv 2507.05179](https://arxiv.org/html/2507.05179v3)).
- Basque: only GPT-4o tracked consistency among judges, which implies cheap judges are weak reward or rerank signals in low-resource languages. — [arXiv 2503.17039](https://arxiv.org/html/2503.17039v2)

### Inferences
- **Lead C (rank 3): "Filter HeSum with a morphology-aware verifier" (mFACE for Hebrew, plus a family-typed audit).**
  - **Steps:**
    1. Score every HeSum training pair with NeoDictaBERT-MorphEvalHeb and with a HEntailment NLI model.
    2. Report the fraction of non-entailed references. mFACE found 41% entailed on average and 45% for Arabic, and a Hebrew number is new.
    3. Report the family distribution of flagged references, for example how many reference summaries in the training data contain gender or number shifts.
    4. Fine-tune DictaLM-3.0-1.7B (LoRA, MPS) on full, filtered, and random-same-size sets. The random arm is the mFACE control.
  - **Metrics:** ROUGE-L, the verifier score, an *independent* judge (HEntailment-NLI or an LLM jury) to avoid circularity, and human attribution on 100 items/arm from Lead B annotators.
  - **Headline:** "X% of HeSum references are unfaithful; morphology-aware filtering improves human attribution by Y points over random filtering."
  - **Cost:** small. Scoring is encoder-only; 3 LoRA runs at 1.7B on MPS take hours to a day each [Derived].
  - **Overlap check:** this is distinct from #32/#33, which use DPO or RL on generations. This lead uses data curation.
- Metric-as-reward (#33) remains open, but expect a mFACE-size effect: about +5 points human attribution and large metric gains. Pre-register the human metric as primary.
- **Guard use:** already covered by the RAG report and #36. No new evidence gathered here.

### Gaps
- Primary numbers for 2605.26840 and F-DPO were not opened. No published Hebrew or Semitic metric-filtering or metric-reward result was found.
- HeSum license and size were not verified this round [U].

## Hebrew-specific angles not yet exploited

### Takeaway
Earlier reports covered niqqud ambiguity (V1) and plene/defective spelling (L2). Two angles appear unexploited by NLP: **numeral gender polarity** and **code-switching**. Numerals are a classic Hebrew agreement trap where prescriptive and colloquial norms diverge. Code-switching is an indicator in AraHalluEval but absent from Hebrew. Gender-inclusive forms have no standard (no Academy norm), so they serve better as a *false-alarm* control than as an error family. Register (Knesset/legal) and gematria found no NLP precedent in this budget.

### Cited Findings
- Modern Hebrew numerals show gender polarity ("chiastic concord"): the numeral's form runs opposite to the noun's gender. Prescriptive and colloquial norms diverge. — [Wikipedia: Polarity of gender](https://en.wikipedia.org/wiki/Polarity_of_gender)
- Spoken Israeli Hebrew shows gender neutralization in numerals: many speakers default to the feminine-form numeral regardless of noun gender. — [CRIS IUCC, "Gender neutralization in Hebrew: the case of the numerals in colloquial…"](https://cris.iucc.ac.il/en/publications/gender-neutralization-in-hebrew-the-case-of-the-numerals-in-collo/); [Language Variation and Change, 1995](https://www.cambridge.org/core/journals/language-variation-and-change/article/abs/neutralization-of-gender-distinctions-in-modern-hebrew-numerals/658F6A3A318E90D3A0D5FD27328E9729)
- No NLP or LM evaluation of Hebrew numeral gender agreement was found (one search).
- Hebrew agreement attraction: a 2025 psycholinguistics study finds similar attraction rates for gender and number in comprehension [U, abstract-level]. — [TAU poster, Cartner et al.](https://en-humanities.tau.ac.il/node/4968)
- Unvocalized Hebrew masks gender: many words read as masculine or feminine without dots (NAKDIMON). — [arXiv 2105.05209](https://arxiv.org/pdf/2105.05209)
- No dedicated Hebrew gender-inclusive NLP dataset was found, and the Academy of the Hebrew Language has not set standards for gender-inclusive writing (podcast source, weak). — [JWA episode 92](https://cdn.jwa.org/episode-92-beyond-binary-making-hebrew-more-gender-inclusive)
- Counterfactual gender augmentation for Hebrew exists (Zmigrod et al. 2019) and supplies a template for meaning-preserving gender swaps. — [arXiv 1906.04571](https://arxiv.org/pdf/1906.04571)
- AraHalluEval treats code-switching as a hallucination indicator in Arabic LLM output. — [arXiv 2509.04656v2](https://arxiv.org/html/2509.04656v2)

### Inferences
- **Lead D (rank 4): "Numbers that agree wrongly", a numeral family split into two subfamilies.**
  - **(i) Value-preserving agreement flips.** Example: שלושה ילדות vs שלוש ילדות. The meaning is unchanged, so this is a *norm* error, not a faithfulness error. Use it as a false-alarm control, like L2.
  - **(ii) Value-changing edits hidden by morphology.** Examples: dual forms (יומיים → ימים), "שניים/שתיים" vs "שני/שתי", and construct-state numerals.
  - **Data:** About 300 MAFAT/HeSum sentences that contain numerals. Generate both subfamilies with dictabert-joint to verify features.
  - **Metric:** detector score shift for (i), which should be ≈0, and AUC for (ii).
  - **Headline:** "Verifiers punish colloquial-but-faithful numeral forms" or "miss dual-number value changes".
  - **Cost:** under $10.
  - **Novelty:** no Hebrew LM numeral-agreement evaluation was found, and the prescriptive/colloquial split gives the faithful-vs-norm distinction that the taxonomy currently lacks.
- **Lead E (rank 5): code-switching and transliteration as a faithfulness family.**
  - **Edits:**
    - a Latin-script entity replaced by a Hebrew transliteration whose vowels are ambiguous and so changes identity (for example, place names);
    - an English term that silently narrows or broadens the Hebrew source term.
  - **Measure:** injected detector AUC, and the natural rate in Lead B's native set.
  - **Rationale:** AraHalluEval already counts code-switching in Arabic. A Hebrew analogue is cheap, but its novelty is moderate.
- **Gender-inclusive forms:** use them as a **faithful paraphrase control**, not an error. Examples are slash forms (תלמידים/ות), the plural-for-mixed default, and the "גם וגם" doubling. Measure the false-positive rate on edits that preserve meaning. This fits the existing L2-style control and costs almost nothing. The "no norm" finding is what justifies treating these forms as faithful.
- **Register (Knesset/legal) and gematria:** no evidence gathered. Gematria is rare in news summaries and is low value. Legal register would need a new source corpus (not searched).

### Gaps
- No search covered Knesset/legal Hebrew summarization corpora or gematria. The register lead is unsupported here.
- The numeral linguistics sources are descriptive (1995, 2015). Current frequency in news text is unknown.

## Efficiency / deployment

### Takeaway
The literature does value "small encoder at LLM-judge accuracy, far cheaper". MiniCheck's central claim is GPT-4-level accuracy at 400x lower cost with a 770M model, and the LettuceDetect line exists for the same reason. A Hebrew cost/latency table is a cheap, credible add-on but not a standalone contribution. It is strongest when combined with the native-label eval (Lead B), because cost parity matters only if accuracy on real errors is shown.

### Cited Findings
- MiniCheck (Tang, Laban, Durrett, EMNLP 2024): MiniCheck-FT5 (770M) reaches GPT-4-level accuracy on LLM-AggreFact at "400x lower cost". Parity holds in aggregate, not on every dataset. — [arXiv 2404.10774](https://arxiv.org/abs/2404.10774); [ACL Anthology](https://aclanthology.org/2024.emnlp-main.499)
- LettuceDetect positions encoder span detectors against LLM-based detectors on cost and context length. It reports example-level F1 of 79.22% on RAGTruth for the ModernBERT version. Multilingual EuroBERT and mmBERT checkpoints exist. — [arXiv 2502.17125](https://arxiv.org/html/2502.17125v1); [README](https://cdn.jsdelivr.net/gh/KRLabsOrg/LettuceDetect@main/README.md)

### Inferences
- **Lead F (rank 6, paper add-on): cost per 1K summaries.**
  - **Table:** NeoDictaBERT verifier on MPS vs a distilled small variant (for example DictaBERT-small, or mmBERT-small for the cross-lingual story) vs GPT-4.1 / Gemini judges via OpenRouter.
  - **Columns:** latency, $ per 1K, and AUC on Injected, Natural and HebFaith-300 (Lead B).
  - **Cost:** about $5-20 of API time.
  - **Headline:** "encoder matches/loses to LLM judge by Δ AUC on native errors at ~N× lower cost".
  - **Caveat:** overlaps #36 (cascade) and #46 (distillation, "crowded"). Frame it as evidence, not novelty.

### Gaps
- No Hebrew or Arabic cost-latency comparison of encoder vs LLM judges was found. The 400x figure is the authors' own estimate, and no independent replication was found.

## Ranked summary

| Rank | Lead | Data / size | Cost | Primary metric | Headline |
|---|---|---|---|---|---|
| 1 | B: HebFaith-300 native gold | 150 articles × 2 generators; 2 native annotators + adjudicator | ~30-40 annotator-h [Derived]; API <$20 | κ; AUC ±0.05-0.06 | First native Hebrew faithfulness gold; injected-trained verifier vs HEntailment-NLI vs LLM judge; family frequency in the wild |
| 2 | A: MorphEvalAr + erasure replication | 300 XL-Sum Arabic articles; 200-pair native slice | ~$30-80 API [Derived] | per-family zero-shot transfer AUC; erasure % | The taxonomy, not just the prompt, transfers, and translation erasure is cross-Semitic |
| 3 | C: Morphology-aware HeSum filtering | full HeSum train; 3 LoRA arms incl. random control; 100 human items/arm | encoder scoring + ~3 MPS runs | human attribution (primary), indep. NLI, ROUGE-L | X% of HeSum references are unfaithful; filtering beats random-size control (mFACE: +5 pts human) |
| 4 | D: Numeral gender polarity family | ~300 numeral sentences, 2 subfamilies | <$10 | ΔFP on norm-only; AUC on value-changing | Verifiers confuse norm errors with faithfulness errors |
| 5 | E: Code-switch/transliteration family + inclusive-form control | ~300 edits | <$10 | AUC; FP rate | Hebrew analogue of the AraHalluEval indicator; inclusive forms as faithful control |
| 6 | F: Cost/latency table | existing sets + Lead B | $5-20 | $/1K, latency, AUC | MiniCheck-style parity claim for Hebrew |
