# Evidence-grounded verdicts for MorphEvalHeb: claim → source evidence → error span → error type

Scope note: about 18 search/fetch calls (Dec 2026). Sources marked "[bg]" are pre-2024 background. Sources marked "[not re-fetched]" come from model knowledge with a canonical URL but were not opened this session; check them before citing.

## Q1. Evidence retrieval for contradicted and multi-hop claims (and long-document results)

### Takeaway
The field agrees that a single retrieved snippet cannot reliably support or refute a claim. Three 2025–2026 fixes keep appearing: (a) edit or rewrite the claim, then retrieve again (SuCEA); (b) retrieve for the claim and its negation (Contradiction-to-Consensus); (c) train on multi-hop synthetic claims built from a document graph (FactCG). None of these targets summaries, evidence retrieval for fused sentences in long documents, or a morphologically rich language. The project's 35% vs 67% NLI gap (corrupted vs faithful) is a clean, quantified case of the "no entailing sentence for a false claim" problem. Repair-then-retrieve is a principled fix for it.

### Cited Findings
- SuCEA (arXiv Jun 2025, preprint): splits a claim into sub-claims, retrieves, then has an LLM paraphrase each sub-claim *guided by the retrieved evidence* into a "retriever-friendly" form and retrieves again. On FoolMeTwice, accuracy rose from 65.5 to 73.5 (Llama-3.1-70B) and TF-IDF top-10 retrieval from 23.5 to 34.5. Removing claim editing lowered TF-IDF retrieval to 28.5. — [SuCEA](https://arxiv.org/html/2506.04583v1)
- "Contradiction to Consensus" (Biswas & Uzuner, Feb 2026) retrieves evidence for both the claim and its explicit negation, then verifies with LLMs; tested on 4 benchmarks × 5 LLMs (details from search snippet only). — [arXiv 2602.18693](https://arxiv.org/abs/2602.18693)
- DARE (Sep 2026) checks evidence from supporting and refuting perspectives. Per the snippet, its ablation without the dialectical step loses about 25 points on FactKG (not opened). — [alphaXiv 2609.13808](https://www.alphaxiv.org/abs/2609.13808)
- Mask-to-Correct+ (2026): training-free retrieval-augmented factual error correction with diversity-aware masking and an ensemble over retrievers (snippet only). — [arXiv 2605.18776](https://arxiv.org/pdf/2605.18776)
- FactCG (NAACL 2025): builds a context graph from the document and extracts sub-graphs to generate multi-hop claims with no LLM labeling (CG2C). It beats GPT-4o on LLM-AggreFact at a much smaller size. — [ACL Anthology 2025.naacl-long.258](https://aclanthology.org/2025.naacl-long.258); [arXiv 2501.17144](https://arxiv.org/abs/2501.17144v1)
- Stress testing long-document metrics (Nov 2025), on SQuALITY (~5.2k tokens), LexAbSumm (~14k) and ScholarQABench (~16k). Retrieval-based scoring takes the max over top-K snippets, which "assumes a single snippet can support the claim". Evidence spread across distant sections is poorly captured. MiniCheck falls from 0.85 to 0.40 on *Negated* summaries (LexAbSumm). The authors recommend multi-span reasoning. (The fetch flagged inconsistencies between Table 1 and the appendix, so verify the numbers.) — [arXiv 2511.07689](https://arxiv.org/html/2511.07689v1)
- LongDocFACTScore scores each summary sentence against short retrieved source sections, so the whole document is covered without truncation. — [arXiv 2309.12455](https://arxiv.org/html/2309.12455v2) [bg, 2023]
- Discourse-driven evaluation (Zhong & Litman, NAACL 2025) splits long articles into discourse-inspired chunks and aggregates sentence-level alignment scores. A companion Findings ACL 2025 paper unifies long-document datasets with sentence-level fine-grained error labels and finds that systems over-flag and struggle with fine-grained types. — [arXiv 2502.06185](https://arxiv.org/abs/2502.06185); [Findings ACL 2025.648](https://aclanthology.org/2025.findings-acl.648)
- MiniCheck (EMNLP 2024): Flan-T5 770M trained on synthetic multi-sentence-reasoning data matches GPT-4 on LLM-AggreFact. Later work runs it on ~500-token whitespace chunks and takes the max. — [arXiv 2404.10774](https://arxiv.org/html/2404.10774v2)
- I found no paper treating *sentence fusion* (one summary sentence built from several source sentences) as its own evidence-retrieval problem for summary factuality. The closest is SumPhrase (COLING 2022), which built synthetic errors through fusion and compression and jointly localized summary error phrases and source sentences. — [ACL 2022.coling-1.537](https://aclanthology.org/2022.coling-1.537) [bg]

### Inferences
- Lead E1, "repair-then-retrieve" for contradicted claims (novel in this setting; **feasible; moderate novelty**).
  - **Idea:** for a summary sentence flagged as inconsistent, produce a candidate faithful version, retrieve with it, then verify the original against that evidence.
  - **Ways to build the faithful version:** (i) an LLM repair, (ii) masking the attributed span (from the gradient×input localizer) and in-filling it with a Hebrew MLM, (iii) retrieving with lemma-only content words while excluding the attributed span.
  - **Free gold:** the injected edits already give the faithful original sentence, so "oracle repair" retrieval sets the upper bound.
  - **Experiment:** compare source-sentence recall@1/3 for: the original corrupted claim (NLI, 35%), the claim plus its negation, the masked claim, the LLM-repaired claim, the oracle original, and the current reranker plus morphological overlap (92%). The key gap to report is the remaining distance between 92% and the oracle. If masking the attributed span alone closes most of it, the pipeline is fully self-contained, with no LLM and Hebrew-native.
  - **Closest prior work:** SuCEA (claim editing), Contradiction-to-Consensus (negation), ZeroFEC-style correction [bg].
  - **Risk:** the 92% baseline is already high, so the headroom may be small. Frame the contribution as an analysis of *why* NLI fails on contradicted claims plus a cheap fix.
- Lead E2, fusion-aware multi-evidence sets (**open; higher novelty**). Since ~56% of summary sentences fuse several source sentences, and top-3 restriction raises multi-source false alarms to 42%, evidence should be a minimal *set* rather than a top-k list.
  - **Proposed method:** a greedy set-cover/coverage retrieval. Keep adding sentences until every content lemma of the claim is covered, or the verifier's score stops changing.
  - **Evaluation:** set-level evidence recall/precision against the alignments behind the 56% statistic, plus the false-alarm rate on multi-source faithful sentences.
  - **Prior work:** FactCG builds multi-hop training data but does not extract evidence sets; the 2511.07689 stress test explicitly calls for multi-span reasoning.
- **Crowdedness:** generic open-domain fact-checking retrieval is crowded (FEVER line, AVeriTeC). Single-document summary evidence retrieval for *contradicted fused claims in an MRL* is open.

### Gaps
- FIZZ (EMNLP 2024, atomic facts with granularity expansion) did not come up in search, so its chunking and evidence handling are unverified here.
- I found no reported recall numbers for "retrieve with the corrected claim" against an oracle in summarization; this looks like an unmeasured quantity.
- AlignScore chunking details (≈350-token context chunks, max over chunks, average over summary sentences) are from memory: [AlignScore ACL 2023](https://aclanthology.org/2023.acl-long.634) [bg, not re-fetched].

## Q2. Span-level error localization (supervised, weakly supervised, attribution, multilingual)

### Takeaway
Supervised span detection with long-context encoders (LettuceDetect on RAGTruth) is now a commodity, so that direction is crowded. Weakly supervised localization from response-level labels is active, through MIL (HaMI, NeurIPS 2025) and attribution (LAFaCT, ACL 2026). Almost all of it targets LLM hidden states or English RAG, not a fine-tuned source-conditioned encoder metric. The multilingual shared task Mu-SHROOM (SemEval-2025 Task 3) includes Arabic and Farsi but **not Hebrew**.

The project's 73% gradient×input localization without span training, combined with injected edits that give exact gold spans, makes a rigorous "how well does a pair-level metric localize" study cheap. The open, publishable piece is turning that into MIL / attribution-regularized training and evaluating it with Mu-SHROOM-style character IoU on Hebrew.

### Cited Findings
- Mu-SHROOM (SemEval-2025 Task 3) covers 14 languages. Arabic, German, English, Spanish, Finnish, French, Hindi, Italian, Swedish and Mandarin have validation and test data; Catalan, Czech, Basque and Farsi are test-only. It drew 2,618 submissions from 43 teams. Annotator disagreement on spans is high, and hallucination rates vary unevenly across languages. — [Overview arXiv 2504.11975](https://arxiv.org/html/2504.11975v2); [ACL 2025.semeval-1.322](https://aclanthology.org/2025.semeval-1.322)
- Metrics: character-level IoU (hard labels) and Spearman-type correlation with soft span probabilities. — [keepitsimple, arXiv 2505.17485](https://arxiv.org/pdf/2505.17485); [overview](https://arxiv.org/pdf/2504.11975.pdf)
- Top systems relied on weak labels plus LLM ensembles and span mapping. One team reports 1st in Arabic and Basque, using weak labeling, an LLM-ensemble verifier and fuzzy matching. UCSC won 5 languages with retrieval, detection and span mapping. Mu-SHROOM is about free-form QA answers checked against world knowledge, not source-grounded summaries. — [arXiv 2504.18639](https://www.arxiv.org/pdf/2504.18639); [REFIND 2502.13622](https://arxiv.org/pdf/2502.13622); [HalluSearch 2504.10168](https://arxiv.org/pdf/2504.10168)
- LettuceDetect (Feb 2025) is a ModernBERT token classifier over (context, question, answer) with an 8k context. It reaches 79.22 example-level F1 on RAGTruth (large), 14.8% over Luna. Spans are consecutive tokens above 0.5. It has been ported to Turkish. — [arXiv 2502.17125](https://arxiv.org/html/2502.17125v1); [Turk-LettuceDetect 2509.17671](https://arxiv.org/pdf/2509.17671)
- HaMI (NeurIPS 2025) treats hallucination detection as MIL: a response is a bag of tokens with only a bag label, and token scores and the sequence classifier are learned jointly. A 2026 follow-up compares "score then pool" with "pool then score". — [arXiv 2504.07863](https://arxiv.org/html/2504.07863v3); [arXiv 2605.08863](https://arxiv.org/pdf/2605.08863)
- LAFaCT (ACL 2026) proposes a "Factual Criticality" token score derived from feature attribution, then analyzes the hidden states of those tokens; it claims SOTA on 8 benchmarks. The abstract does not say whether localization is evaluated against gold spans. — [ACL 2026.acl-long.312](https://aclanthology.org/2026.acl-long.312/)
- Multi-view attention features (incoming attention, attention entropy) predict per-token hallucination labels, with gains on data-to-text and summarization. — [arXiv 2504.04335](https://arxiv.org/html/2504.04335v2)
- Prompting-based models localize spans poorly under strict boundary matching. A 2026 peer-review hallucination benchmark argues that precise localization needs token-level supervision. — [HalluPeer arXiv 2609.03580](https://arxiv.org/pdf/2609.03580)
- MT hallucination work used Integrated Gradients and, lacking token labels, labeled all tokens of a hallucinated sentence as positive. — [arXiv 2211.09878](https://arxiv.org/pdf/2211.09878) [bg]
- Synthetic phrase-level weak supervision for summary inconsistency: SumPhrase. — [ACL 2022.coling-1.537](https://aclanthology.org/2022.coling-1.537) [bg]. FICLE predicts the inconsistent span and then its type. — [arXiv 2306.08872](https://arxiv.org/pdf/2306.08872) [bg]
- Background, not re-fetched: RAGTruth (word-level hallucination annotations for RAG, including summarization; [ACL 2024.acl-long.585](https://aclanthology.org/2024.acl-long.585)); FAVA (fine-grained hallucination taxonomy plus span editing; [arXiv 2401.06855](https://arxiv.org/abs/2401.06855)); HaluBench/Lynx (passage-level labels only, no spans; [arXiv 2407.08488](https://arxiv.org/abs/2407.08488)).

### Inferences
- Lead L1, a localization audit of a pair-level metric (**very feasible; moderate novelty; a strong analysis section**).
  - **Gold spans:** the injected edits give exact gold spans, so no annotation is needed.
  - **Compare:** gradient×input (73% top-1), Integrated Gradients, attention rollout, occlusion/leave-one-word-out, and the multi-label head's per-family attributions. Report Mu-SHROOM metrics (character IoU, soft-label correlation) plus hit@1.
  - **Morphology-specific analysis:** does attribution land on the prefix letter or on the stem when the edit is a prefix error (e.g., ו vs ה)? That requires measuring at the subword vs morpheme level, which no English work does.
  - **Risk:** reviewers may call attribution post hoc. Add faithfulness checks (deletion/insertion curves).
- Lead L2, MIL / attribution-regularized training with no span labels (**feasible; good novelty**). Add a token-scoring head pooled with max or noisy-OR to the pair label (HaMI-style MIL, but on a source-conditioned *encoder metric*, not LLM hidden states). Optionally add a small amount of span supervision from the injected edits as a *semi-weak* condition, and plot a learning curve over the fraction of span labels (0, 1, 10, 100%).
  - **Key claim:** span localization comes almost for free in a Hebrew metric.
  - **Contrast:** LettuceDetect needs RAGTruth's span labels, while L2 needs none.
- Lead L3, contrastive localization against the source (**novel combination**). Score each summary token by the drop in the consistency logit when it is replaced by its morphologically aligned counterpart in the retrieved evidence sentence: same lemma, swapped prefix or inflection. This is a "minimal-pair" counterfactual that uses Hebrew morphology directly, and it yields the span, the evidence and the error family at once.
- **Crowdedness:** supervised RAG span detection in English is crowded. Weakly supervised span localization for a *summary metric* in a *non-Mu-SHROOM MRL* is open.

### Gaps
- I did not retrieve per-language Mu-SHROOM IoU leaderboards, including the winning Arabic and Farsi scores.
- I found no SemEval-2026 follow-up task on span hallucination; it may exist but did not appear in search.
- No Hebrew span-hallucination dataset came up in search.

## Q3. Attributed / cited verdicts and how to evaluate evidence quality

### Takeaway
Evidence quality is mostly evaluated with ALCE-style citation recall and precision, judged by an NLI model or an LLM, or with human judgment. AttributionBench shows automatic attribution judging is hard even for frontier LLMs. For MorphEvalHeb, gold source alignments (from the injection pipeline and the 92% source-finding study) allow *reference-based* evidence metrics: evidence recall@k, set F1 and minimality. The more novel addition is *sufficiency/comprehensiveness*-style faithfulness of the evidence to the verdict.

### Cited Findings
- ALCE citation recall asks whether a statement is entailed by its cited passages. Citation precision asks whether each citation is needed, i.e., whether removing it breaks entailment. — summarized via [AttributionBench search context](https://ar5iv.labs.arxiv.org/html/2402.15089); original ALCE: [arXiv 2305.14627](https://arxiv.org/abs/2305.14627) [bg, not re-fetched]
- AttributionBench (Findings ACL 2024) unifies several attribution datasets as binary "attributable?" classification, and shows automatic attribution evaluation is hard even for SOTA LLMs. — [ACL 2024.findings-acl.886](https://aclanthology.org/2024.findings-acl.886); [arXiv 2402.15089](https://arxiv.org/abs/2402.15089)
- Fine-grained grounded citations (2024) report ALCE citation-quality dimensions at a finer granularity. — [arXiv 2408.04568](https://arxiv.org/pdf/2408.04568)
- MIRAGE (2024) attributes answers to retrieved documents using model internals (saliency), an alternative to generated citations. — [arXiv 2406.13663](https://arxiv.org/pdf/2406.13663)
- InFi-Check (Jan 2026) has no separate automatic evidence metric; evidence quality is judged by humans. It introduces the Sentence Alignment Ratio, strict accuracy divided by normal accuracy, to test whether localized sentences agree with the verdict. — [arXiv 2601.06666](https://arxiv.org/html/2601.06666v1)
- FineSurE (ACL 2024) has an LLM output per-sentence fact-check labels with an error category and quoted evidence. — [arXiv 2407.00908](https://arxiv.org/pdf/2407.00908)
- FACTS&EVIDENCE (2025) is an interactive tool for fine-grained verification with evidence; per the search snippet it builds on FAVA's span annotations. — [arXiv 2503.14797](https://arxiv.org/pdf/2503.14797)
- Background: AIS (Attributable to Identified Sources), the human evaluation framework — [Rashkin et al., Computational Linguistics 2023](https://direct.mit.edu/coli/article/49/4/777/116438) [bg, not re-fetched]

### Inferences
- **Proposed evaluation protocol** for the paper:
  1. Evidence recall@1/3 and set-F1 against gold alignments.
  2. ALCE-style citation recall and precision using the MorphEvalHeb verifier itself as judge (a Hebrew NLI judge does not otherwise exist).
  3. Sufficiency: the verdict on evidence-only input should match the verdict on the full article.
  4. Comprehensiveness: removing the evidence should flip "inconsistent" to "unverifiable" or change the score.
  5. Span hit@1 and character IoU.
  6. Error-family accuracy conditioned on a correct span.
  7. A small human AIS study, e.g., 100–200 items rated by 2 Hebrew annotators.
- Sufficiency and comprehensiveness come from the ERASER rationale literature [bg; [ERASER ACL 2020](https://aclanthology.org/2020.acl-main.408), not re-fetched]. Applying them to *evidence sets for long-document summary verdicts* is lightly explored.

### Gaps
- I found no Hebrew or Arabic attribution benchmark.
- I found no 2025–2026 paper that reports sufficiency/comprehensiveness for summary-factuality evidence; it was not searched deeply.

## Q4. Joint models (verdict + evidence + span + type) and distillation into a small encoder

### Takeaway
The 2026 state of the art for interpretable checking is a fine-tuned 8B generative checker trained on synthetic injected errors: InFi-Check, which outputs evidence sentences, a FRANK-type label, a justification and a correction, and beats GPT-4o one-shot by about 28 balanced-accuracy points. This is structurally the same recipe as MorphEvalHeb's injected-error pipeline, so the "LLM checker with explanations" direction is now **crowded**. The open niche is a *single 363M encoder* that outputs all four elements in one forward pass, over 4k tokens, in Hebrew: verdict (CLS), error family (multi-label head), span (token head), and evidence (sentence-pointer head over article sentence markers).

### Cited Findings
- InFi-Check: training set of 15,660 samples from 1,263 documents; benchmark of 519 samples from 190 documents; BBC News and Wikipedia sources. Errors are LLM-injected by FRANK type (predicate, entity, circumstance, coreference, discourse link, extrinsic). Each record holds the erroneous sentence, evidence, label, justification and correction.
  - InFi-Checker-Qwen3-8B: 92.34 BAcc vs 64.69 for GPT-4o one-shot. FRANK: 77.20 vs 76.53 for GPT-5. Binary benchmarks: 83.7 macro-F1 vs 85.9 for GPT-5.
  - Ablation: removing evidence, justification and correction drops BAcc from 90.91 to 75.02.

  — [arXiv 2601.06666](https://arxiv.org/html/2601.06666v1)
- Kryściński et al. (FactCCX) trained a BERT checker that jointly predicts consistency and extracts supporting or inconsistent spans in source and summary from weak synthetic labels. This is the direct ancestor of the joint encoder idea. — [EMNLP 2020.emnlp-main.750](https://preview.aclanthology.org/fix_video/2020.emnlp-main.750.pdf) [bg]
- SumPhrase jointly localizes erroneous summary phrases and the corresponding source sentences, trained on synthetic data. — [ACL 2022.coling-1.537](https://aclanthology.org/2022.coling-1.537) [bg]
- FactCG and MiniCheck show small checkers trained on synthetic multi-hop data match or beat GPT-4-class models on LLM-AggreFact. — [FactCG](https://aclanthology.org/2025.naacl-long.258); [MiniCheck](https://arxiv.org/html/2404.10774v2)

### Inferences
- Lead J1, a one-pass multi-task Hebrew encoder (**feasible; good novelty**).
  - **Heads:** verdict (CLS); 20-family multi-label head; token span head; sentence-pointer head. For the pointer head, insert a [SEP]/marker per article sentence and score markers against the summary representation.
  - **Labels at no cost from the injection pipeline:** span (edit offsets), evidence (the source sentence of the original pre-edit summary sentence, from the existing reranker plus morphological overlap at 92%, optionally refined by an LLM judge), and family.
  - **Ablations:** does auxiliary span and evidence supervision improve pair-level accuracy (as InFi-Check's ablation suggests for generative models), and does it reduce the 42% multi-source false alarms?
  - **Comparison:** InFi-Checker-style 8B LLM fine-tuned on the same Hebrew data, reporting latency and parameters.
  - **Risk:** a 4k context limits pointer heads on longer articles; use sliding windows with a cross-window pointer.
- Lead J2, distilling LLM evidence rationales into the encoder (**moderate novelty**). An LLM (e.g., a strong Hebrew-capable model) labels evidence sets for *natural* (non-injected) inconsistent summaries; the encoder learns them as soft pointer targets. Evaluate on human-annotated natural errors to measure the synthetic-to-natural transfer gap. The search did not surface this exact distillation for summary evidence.

### Gaps
- I did not verify whether InFi-Check's code and data are released, or whether it handles long documents (BBC articles are short).
- I found no encoder-only model that outputs verdict, evidence pointer and span together in 2024–2026; absence from a limited search is not proof.

## Q5. Hebrew / Arabic / morphologically rich specifics

### Takeaway
Tools for morphology-aware alignment exist for Hebrew: DictaBERT-seg for prefix segmentation and DictaBERT-lex for lemmas (MRL Parsing Without Tears, 2024). No factuality or attribution work uses them for evidence alignment. Mu-SHROOM is the closest multilingual span benchmark (Arabic and Farsi, no Hebrew). The search surfaced no Hebrew span-level factuality or attribution resource, which is both the gap and the contribution.

### Cited Findings
- DictaBERT-lex maps each word to a lexeme from the BERT vocabulary. It outputs [BLANK] for out-of-vocabulary lexemes, usually names, and sometimes predicts synonyms instead of lemmas, so the card advises edit-distance filtering. Reference: "MRL Parsing Without Tears: The Case of Hebrew" (2024). — [HF dictabert-lex](https://huggingface.co/dicta-il/dictabert-lex); [arXiv 2403.06970](https://arxiv.org/abs/2403.06970)
- DictaBERT-seg labels proclitic prefixes with 8 per-function classifiers, limited to valid combinations given the word's initial letters. — [DictaBERT arXiv 2308.16687](https://arxiv.org/abs/2308.16687v2); [HF dictabert-seg](https://huggingface.co/dicta-il/dictabert-seg/blob/main/README.md)
- Mu-SHROOM includes Arabic (an MRL with clitics) and Farsi, scored with character-level IoU. Character-level scoring sidesteps tokenization differences, which suits Hebrew too. — [arXiv 2504.11975](https://arxiv.org/html/2504.11975v1)
- The LettuceDetect recipe has been ported to Turkish, another morphologically rich language, by swapping in language-specific encoders. — [arXiv 2509.17671](https://arxiv.org/pdf/2509.17671)

### Inferences
- **Morpheme-level span gold:** many of the 20 error families are single-morpheme edits (prefix ו/ה/ב/ל/מ/ש/כ, gender or number agreement). Score span localization at three granularities, character IoU, morpheme hit and word hit, and show that word-level metrics overstate or understate performance for an MRL. This is a small but distinctive methodological point.
- **Lemma-anchored evidence retrieval:** anchor retrieval on lemmas and named entities, and ignore the edited morpheme. It would be robust to the very corruptions being detected, since a prefix or agreement edit does not change the lemma. This explains *why* the morphological overlap works (92%), and that explanation is publishable.
- **Cross-lingual angle (low priority):** evaluate whether the joint model transfers zero-shot to Arabic Mu-SHROOM, with the caveat that the task is QA rather than summarization. This is probably not worth the effort for the main paper.

### Gaps
- I found no Hebrew NLI or attribution model to serve as an independent evidence judge; HeNLI-style resources were not searched.
- The accuracy of DictaBERT-lex on news vocabulary and names (the [BLANK] cases) is unquantified for this use.

## Q6. Most novel and publishable directions for this project (ranked)

### Takeaway
The best novelty-to-effort ratio is a Hebrew "evidence-grounded verdict" layer evaluated rigorously with free gold from injected edits. Combine: (1) repair- or mask-then-retrieve to explain and fix NLI's failure on contradicted claims; (2) fusion-aware evidence *sets*; (3) weakly supervised (MIL) span localization at morpheme granularity. Generic LLM checkers with explanations (InFi-Check, FineSurE) and supervised English span detectors (LettuceDetect, RAGTruth) are crowded and should be cited as baselines, not competed with head-on.

### Cited Findings
- Crowded: generative interpretable checkers trained on injected errors — [InFi-Check](https://arxiv.org/html/2601.06666v1), [FineSurE](https://arxiv.org/pdf/2407.00908). Supervised span encoders — [LettuceDetect](https://arxiv.org/html/2502.17125v1). Multilingual span shared tasks — [Mu-SHROOM](https://arxiv.org/abs/2504.11975v2).
- Open, with explicit calls in prior work: multi-span evidence for long documents — [arXiv 2511.07689](https://arxiv.org/html/2511.07689v1); evidence for refuted claims through claim editing — [SuCEA](https://arxiv.org/html/2506.04583v1); MIL localization outside LLM-internal detectors — [HaMI](https://arxiv.org/html/2504.07863v3).

### Inferences
Ranked leads (effort: S = under 1 week, M = 1–3 weeks, L = more than 3 weeks):

1. **E1 Repair/mask-then-retrieve (S–M).**
   - **Experiment:** retrieval recall@1/3 on corrupted claims, comparing the original claim, its negation, masking the attributed span, an LLM repair, and an oracle faithful sentence.
   - **Expected story:** NLI's 35% rises toward the 67% faithful ceiling or above, matching or beating the 92% reranker with no LLM.
   - **Risk:** limited headroom over 92%.
2. **L1 + L2 Span localization without span labels (S for the audit, M for MIL).**
   - **Experiment:** compare gradient×input, IG, occlusion, and an MIL head. Report character IoU, morpheme hit@1, and a learning curve over the fraction of span labels.
   - **Risk:** the audit alone is incremental; the MIL head plus morpheme-level analysis makes it novel.
3. **E2 Fusion-aware minimal evidence sets (M).**
   - **Experiment:** set-F1 against gold multi-source alignments, and multi-source false alarms compared with top-3 (42%).
   - **Risk:** gold multi-source alignments may be noisy; needs a small human check.
4. **J1 One-pass joint encoder (verdict + family + span + evidence pointer) (M–L).**
   - **Experiment:** multi-task vs single-task accuracy, latency against an 8B InFi-Checker-style baseline on the same data, and the ERASER sufficiency/comprehensiveness of the evidence.
   - **Risk:** engineering effort, the 4k context limit, and possible harm to the main metric from multi-task interference.
5. **L3 Morphological minimal-pair contrastive localization (M).**
   - **Experiment:** swap each candidate word with its lemma-aligned form from the evidence sentence and measure the change in logit. This yields span, evidence and family together.
   - **Risk:** alignment errors from [BLANK] lemmas for names.
6. **J2 LLM-to-encoder evidence distillation on natural errors (M).**
   - **Experiment:** transfer gap from synthetic to natural errors.
   - **Risk:** LLM evidence label quality in Hebrew.

**Evaluation suite recommended for all leads:**
- evidence recall@k and set-F1
- ALCE citation recall and precision, with MorphEvalHeb as judge plus an LLM judge
- ERASER sufficiency and comprehensiveness
- span character IoU (Mu-SHROOM), plus morpheme and word hit@1
- error-family accuracy conditioned on a correct span
- a small AIS human study (Hebrew annotators, Cohen's κ)

Per the project's rule, every error is treated as equally severe, so report no severity weighting.

### Gaps
- The search was limited (about 18 calls). FIZZ, SemEval-2026 tasks, the full Mu-SHROOM leaderboards and InFi-Check's long-document behavior were not verified.
- No sources confirm whether anyone has built Hebrew span-level factuality data; the claim of novelty rests on not finding any.
