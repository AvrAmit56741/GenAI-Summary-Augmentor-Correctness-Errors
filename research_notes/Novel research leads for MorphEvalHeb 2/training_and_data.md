# Training and data methods for fixing MorphEvalHeb's single-error weakness

Scope note: this thread covers *training-time* and *data* changes to the verifier (losses, pooling heads, curricula, distillation, merging, synthetic-to-real). Round 1 (reports/Novel research leads for MorphEvalHeb.md) covered mostly *inference-time* metric changes (counterfactual margin, soft-min/MIL aggregation over sentences with the frozen checkpoint), evidence retrieval, interpretability, steering, RL self-play, and a human real-error set. Overlaps are marked **[R1 overlap]**. Search budget was about 17 calls; many 2025-2026 items were seen only as search snippets or abstracts and are flagged. Absence-of-prior-work claims rest on these limited searches.

Project facts used below (from the assignment, not from web sources): NeoDictaBERT 363M, CLS pooling, 18,238 training pairs, corruption rate 0.9 (usually several injected errors per negative), AUC 0.992 overall, ~12% recall at 5% FPR on single-error summaries, 9.1% recall on 265 real LLM errors, the edited word is encoded but the CLS decision uses it only when errors accumulate, injected negations dominate, and the pipeline yields exact minimal pairs with gold span and family.

## Q1. Minimal-pair / contrastive training objectives (ranking, margin, contrastive, CAD, contrast sets as training signal)

### Takeaway
Contrastive factuality training is crowded in English *for generators* (CLIFF, CO2Sum, CPO) and counterfactual-pair contrastive training exists for generic classifiers (PairCFR, ACL 2024), but no source was found that trains a *summary-level factual-consistency encoder* with a within-pair ranking/margin loss on exact single-edit minimal pairs, let alone morphologically typed ones. This is the single most direct fix for "cross-entropy is satisfied by flagging multi-error negatives" and is cheap on one GPU.

### Cited Findings
- CLIFF (2021) uses contrastive learning with factually inconsistent summaries as negatives to make *summarizers* more factual; CO2Sum treats building negatives with inconsistent facts as a prerequisite for fact-aware contrastive learning — [CLIFF, arXiv 2109.09209](https://arxiv.org/pdf/2109.09209v1); [search summary listing CO2Sum, arXiv 2112.01147](https://arxiv.org/pdf/2112.01147v2.pdf). Both target generators, not verifiers.
- Contrastive Preference Optimization (Findings EACL 2024) disentangles a generator's propensities to produce faithful vs. fake content and comes with a sentence-level consistency dataset (snippet only) — [par.nsf.gov 10518829](https://par.nsf.gov/servlets/purl/10518829).
- Falsesum builds positive and negative summaries that differ only in factual consistency so that style/length cannot be used as shortcuts; it is an NLI-data paper, trained with ordinary classification loss — [Falsesum, arXiv 2205.06009](https://arxiv.org/pdf/2205.06009).
- PairCFR (Qiu et al., ACL 2024): training on counterfactually augmented data (CAD) alone makes models over-focus on the edited features; adding a contrastive loss alongside cross-entropy provably encourages use of a broader range of features; batch size changes how much the edited features dominate; reported SOTA OOD results on two human-edited CAD datasets — [PairCFR, ACL 2024.acl-long.646](https://aclanthology.org/2024.acl-long.646); [arXiv 2406.06633](https://arxiv.org/html/2406.06633v1).
- PACT (Lin, arXiv 2609.35865, Sep 2026, abstract only): argues cross-entropy does not reward moving the decision margin when one edited fact flips the label (0.51 vs. 0.49 satisfies CE nearly as well as a decisive gap); adds a difference-in-differences margin over contrastive pairs (invariant to a shared logit offset) plus an evidence-necessity term on contexts with the decisive sentence ablated. On a 324-item holdout, accuracy was matched (84.6 vs. 85.2), NLL fell 26% vs. a CE-only control, seed spread halved; "no single term improves raw accuracy", gains are in robustness/stability. Task is schema QA, not factual consistency — [PACT, arXiv 2609.35865](https://arxiv.org/abs/2609.35865).
- Pairwise counterfactual generation (2023) reports 18-20% robustness gains with an auxiliary classifier trained on original/counterfactual pairs and 10% human counterfactuals — [arXiv 2305.13535](https://arxiv.org/pdf/2305.13535).
- An older study reports classifier accuracy drops only ~1-4 points when a single token is deleted, i.e., classifiers are often insensitive to single-token edits — cited via search snippet of [arXiv 2110.11929](https://arxiv.org/pdf/2110.11929) (not verified in full text).
- FOF-80M (arXiv 2611.33250, snippet only) trains a factual-sensitive *embedding* model with matched factual hard negatives; factual preference rate rose from 0.42% to 29.37%; graded negatives listed as future work — [arXiv 2611.33250](https://arxiv.org/pdf/2611.33250).

### Inferences
- **Lead T1: Within-pair margin training on morphological minimal pairs ("MorphPair loss").** Loss = CE + λ·max(0, m − [z(A,S) − z(A,S′)]) where S is faithful and S′ is the *same* summary with exactly one injected edit, z = faithful logit. Optionally add PACT-style difference-in-differences across two edits of the same S, and a PairCFR-style in-batch contrastive term so the model does not collapse onto edited tokens only. Closest prior: PairCFR (generic CAD), PACT (QA, 2026), CLIFF (generators). Novelty verdict: **open for verifiers and for MRLs**; method family is known, so frame the contribution as "single-edit morphological minimal pairs as a training signal fix the encoded-but-unused failure", validated by the R1 interpretability probes (does the CLS now attend to/use the edit?).
- Experiment: regenerate negatives with corruption rate tuned so ~50% of negatives have exactly 1 error; build ~18k (S, S′) pairs with gold span. Arms: (a) current CE; (b) CE on re-balanced data only (controls for "just more single-error data"); (c) CE + margin; (d) CE + margin + in-batch contrastive; λ ∈ {0.1, 0.5, 1}, m ∈ {1, 2}. Metrics: TPR@5%FPR stratified by error count (1/2/3+), per-family single-error recall shown unordered, AUC, ECE, 265 real errors, plus the R1 "edit-usage" diagnostic (CLS attention mass to the edit, patching). 3 seeds. Effort: ~1 week; each run is a normal fine-tune at 4,096 tokens (pairs double the batch cost; use gradient checkpointing or truncate articles to the gold source window for the pair term).
- Arm (b) is essential: reviewers will ask whether the gain comes from the loss or just from shifting the error-count distribution.
- **[R1 overlap]** R1 proposed the counterfactual margin as an *inference-time* score; T1 trains on the same pairs. They combine: train with margin, then report the inference margin as well.
- Risk: the margin may teach a "spot the injection artifact" shortcut (unnatural forms produced by the injector). Mitigate by evaluating on real errors and on held-out families.

### Gaps
- PACT seen only as abstract; method details (pair construction, weighting) unverified.
- No source found measuring a ranking loss on a factual-consistency *verifier* (FactCC/AlignScore/MiniCheck-style); one more targeted ACL Anthology search ("pairwise loss factual consistency classifier") is recommended before claiming novelty.

## Q2. Pooling / architecture changes so a single token can drive the decision

### Takeaway
Multiple-instance learning (MIL) with max/top-k pooling over token scores is an established idea for LLM-internal hallucination detection (HaMI 2025; max-pooling follow-up 2026), and token-level span tagging with encoders is standard (PsiloQA, LettuceDetect). What was not found is a *jointly trained* summary-level encoder verifier whose decision is a learned max/top-k over token scores supervised by free gold spans in a morphologically rich language. This directly attacks "CLS uses the edit only when errors accumulate".

### Cited Findings
- HaMI (Niu, Haddadi, Pang, 2025) treats a generated response as a bag of token instances and selects the top-k tokens with the highest hallucination scores during training (adaptive token selection), working on LLM hidden states — [HaMI, arXiv 2504.07863](https://arxiv.org/html/2504.07863v3).
- Fujikawa & Sato (May 2026) revisit max-pooling MIL: project each token's hidden state, take the per-dimension max across tokens, then a linear layer, so a bag representation can combine evidence from different tokens; reported speedups come only from a third-party overview and are unverified — [arXiv 2605.08863](https://arxiv.org/pdf/2605.08863).
- Classic MIL note: with max pooling only the max instance receives gradient; noisy-OR spreads gradient — [Wang et al., arXiv 1804.01146](https://arxiv.org/pdf/1804.01146).
- Encoder-based span detectors gave the strongest performance across languages in PsiloQA (14 languages, Hebrew not confirmed) — [PsiloQA, arXiv 2510.04849](https://arxiv.org/html/2510.04849v1).
- Span supervision subtleties: naive token BCE against annotated spans is problematic when spans are longer than the actual error; one work combines token BCE with a span-max loss and anneals the weighting — search-summary of [arXiv 2512.20949](https://arxiv.org/pdf/2512.20949v1) (snippet only, attribution to this exact paper not verified).
- SpanCalib-VLM uses span loss + calibration loss + an auxiliary error-category loss as a multi-task regularizer (λ1 = 1.0, λ2 = 0.5), vision-language setting — [arXiv 2608.29974](https://huggingface.co/papers/2608.29974.md) (snippet only).

### Inferences
- **Lead T2: "Max-over-tokens verifier" with gold-span auxiliary loss.** Head: per-token score s_t = w·h_t; summary score = LSE_τ(s_t) (log-sum-exp, smooth max) or top-k mean, combined with CLS via a learned gate; losses: summary CE on pooled score + token BCE on gold edited spans (free from pipeline; positives only for injected tokens, all tokens negative in faithful summaries) + optional family head on the max token. Closest prior: HaMI (LLM internals, no span gold), LettuceDetect/PsiloQA (span tagging, no joint summary decision). Novelty: **moderately open** — the combination plus MRL plus morpheme-level gold is new; pieces are known.
- Experiment: arms (a) CLS baseline; (b) CLS + token aux loss (multi-task only, decision still CLS); (c) LSE pooling without span loss (pure MIL); (d) LSE pooling + span loss; (e) gated CLS+LSE. Report single-error TPR@5%FPR, false alarms stratified by summary length (max pooling raises FPR on long summaries), span char-IoU/morpheme hit, real-error recall. Arm (b) vs. (d) separates "auxiliary supervision" from "decision pathway". Effort: ~1 week; trivial head code on the existing model.
- **[R1 overlap]** R1's soft-min/MIL aggregation was *inference-time over sentences* with the frozen checkpoint and its J1 "one-pass verdict+family+span+evidence" build was proposed as thesis-scale. T2 is the training-time version at token granularity; it subsumes the R1 J1 encoder head.
- Late interaction (ColBERT-style token-token max-sim between summary tokens and article tokens) is a natural variant: score each summary token by its max similarity to aligned article tokens, which matches the "find the source word, compare morphology" structure. No source in this search applied ColBERT-style late interaction to factual consistency; treat as unverified/open, higher effort (needs a separate source encoder pass) — gap.
- Chunk+aggregate training (split 4,096-token articles into chunks, max over chunks) is standard in SummaC/AlignScore at inference (R1 cites them); training with it is less needed here because NeoDictaBERT already fits 4,096 tokens.

### Gaps
- No direct evidence found that token-level auxiliary losses improve *sentence/summary-level* classification; the search returned only span-detection papers.
- Late-interaction verifiers for factuality: no source found.

## Q3. Curriculum, hard-negative mining, error-count balancing, negation debiasing

### Takeaway
Curricula over synthetic negatives exist for LLM detectors (Curriculum DPO, "Teaching with Lies", 2025), and negation-as-shortcut is well documented in NLI/FEVER with known fixes (counterfactual augmentation, symmetric test sets, balanced sampling). An *error-count* curriculum (many→one errors, i.e., reverse of a usual easy→hard scheme) and *family-group DRO* to stop negation dominance have not been found for factual-consistency verifiers. These are cheap and should be ablated together with T1.

### Cited Findings
- Curriculum DPO on synthetic negatives (Pandit et al., 2025): orders hallucinated negatives from easy to hard, difficulty = drop in independent fact-checkers' probability; HaluCheck models improved up to 24% on difficult cases (abstract-level) — [Teaching with Lies, arXiv 2505.17558](https://arxiv.org/html/2505.17558v1).
- FRANK notes that the number of errors significantly affects perceived factuality — [FRANK, arXiv 2104.13346](https://arxiv.org/pdf/2104.13346).
- AMRFact: a baseline negative generator produced only 5 discourse-link errors in 1,000 summaries; scarcity of an error type hurts detection of it — [AMRFact, arXiv 2311.09521](https://arxiv.org/pdf/2311.09521).
- Negation words track the contradiction/REFUTES label regardless of evidence in SNLI and FEVER (search summary); Symmetric FEVER removes claim-only cues and is used to evaluate debiasing — [Debiasing Masks, arXiv 2210.16079](https://arxiv.org/pdf/2210.16079); CrossAug generates negation/antonym contrastive claims and reportedly beats a regularization debiasing method by 3.6% on Symmetric FEVER (snippet) — listed in same search, not fetched.
- LLM-synthesized counterfactuals + dynamic balanced sampling for NLI raised consistency from 63.5% to 81.0% while keeping 88.4% in-domain accuracy (snippet) — [arXiv 2512.18462](https://arxiv.org/html/2512.18462v1).
- Style differences between hallucinated and clean text are picked up as shortcuts and hurt generalization — [Controlled synthetic hallucination data, arXiv 2410.12278](https://arxiv.org/pdf/2410.12278).
- "When Hard Negatives Hurt" (2026, retrieval) warns about a generative-discriminative gap in hard-negative synthesis (title only) — [arXiv 2606.01304](https://arxiv.org/pdf/2606.01304).

### Inferences
- **Lead T3: Error-count curriculum + family-group DRO.** Curriculum: epoch 1 on the current multi-error mix, then anneal the share of single-error negatives to ≥50%; or the anti-curriculum (single first). Group DRO with groups = error family (and "contains negation" as its own group) upweights the worst-loss group each step; this is optimization of the worst group, **not** a severity weighting (consistent with the project rule that all families are equal; report per-family numbers unordered). Closest prior: Curriculum DPO (difficulty from fact-checker drops), Group DRO (Sagawa et al. 2020; not re-fetched). Novelty: **low-moderate as method, open as application**; best used as ablation arms in the T1 paper rather than standalone.
- Negation-shortcut test: train with negation family removed from multi-error negatives (or capped at one per summary), measure single-error recall on non-negation families and a "negation-only probe" (does the model flag a summary only because a negation particle is present, e.g., faithful summaries that legitimately contain negation?). This also yields a Hebrew analogue of Symmetric FEVER.
- Verifier-in-the-loop hard-negative mining: each epoch, score candidate single edits with the current model and keep those with highest P(faithful) (missed). Cheap (forward passes only) and the natural non-RL baseline that R1 said reviewers will demand for self-play. **[R1 overlap]** with R1's self-play lead (its baseline). Risk: mining selects injector artifacts or edits that are actually meaning-preserving (false negatives in labels) — require analyzer check that exactly one feature changed and spot-check 100 mined items.

### Gaps
- No source found on error-count curricula for factuality classifiers specifically.
- No source found quantifying negation dominance in *summary* factual-consistency detectors (only NLI/FEVER).

## Q4. Distillation (LLM judge → encoder; encoder → smaller; evidence distillation)

### Takeaway
Distilling LLM labels into small encoders is the standard recipe (MiniCheck, Luna, PsiloQA, judge-supervised probes), so it is crowded as a method; the open angle for this project is distilling *rationale-derived token targets* (span + family from a judge) rather than verdicts, and doing it in Hebrew where the judge itself is weaker. Given the 9.1% real-error recall, the most useful distillation target is *real LLM summaries labeled by a strong judge*, i.e., a synthetic-to-real bridge (see Q6).

### Cited Findings
- MiniCheck generates training data with LLMs and outperforms prior work on LLM-AggreFact — described in [FactCG, arXiv 2501.17144](https://arxiv.org/html/2501.17144v1).
- Luna: 440M DeBERTa-large encoder fine-tuned on curated real-world RAG data outperforms GPT-3.5 and commercial frameworks on hallucination detection (snippet) — [arXiv 2406.00975](https://arxiv.org/pdf/2406.00975v2).
- HalluGuard (4B small reasoning model) gives evidence-grounded justifications and reaches 84.0% balanced accuracy on the RAGTruth subset of LLM-AggreFact, matching MiniCheck-7B's 84.0%; it notes BERT-style classifiers give no justifications — [HalluGuard, arXiv 2510.00880](https://arxiv.org/html/2510.00880).
- Weakly supervised distillation (2026): a 7B instruct judge returns JSON verdict + reason; the verdict is the supervision for a probe on transformer representations; judge outputs cached once per sample (snippet) — [arXiv 2604.06277](https://arxiv.org/pdf/2604.06277).
- Luna-2 reportedly moves from encoders to decoder SLMs, saying encoder stacks needed ~100K training samples (snippet, secondary) — same search, [arXiv 2602.18583](https://www.arxiv.org/pdf/2602.18583) (attribution unverified).
- PsiloQA: small encoders trained on LLM-labeled spans are now the multilingual baseline — [PsiloQA](https://arxiv.org/html/2510.04849v1).

### Inferences
- **Lead T4: Span-and-family distillation from a judge on real Hebrew LLM summaries.** Run a strong judge (with rationales) on several thousand *unlabeled* real summaries from the project's 14 LLMs; convert rationales into span + family targets (string-match the quoted span); train T2's token head on them as soft labels, mixed with injected data. Closest prior: PsiloQA (QA, span labels by LLM), arXiv 2604.06277 (verdict-only). Novelty: **moderate** — the MRL + family-typed span targets on summaries is new, the recipe is not. Effort: 1-2 weeks plus API cost; single GPU for training.
- Risk: judge recall on Hebrew morphology errors is itself low (R1: LLM-judge agreement drops in non-English), so distilled labels inherit judge blind spots; always evaluate on the human set, and report judge-vs-student agreement on injected gold.
- Encoder→smaller distillation (e.g., to a DictaBERT-base) is low novelty; only worth it as a deployment appendix.

### Gaps
- No source found on rationale→token-target distillation for factuality encoders specifically.
- HHEM/LettuceDetect training-data details not retrieved.

## Q5. Model merging, PEFT vs. full FT, morphology auxiliary pretraining

### Takeaway
Merging the binary verifier with the 20-family detector via task arithmetic/TIES is feasible but evidence on encoders is mixed (TIES underperformed task arithmetic on RoBERTa-GLUE in one study), and a simple multi-task model usually beats merging when tasks do not conflict. Morphology auxiliary objectives have helped parsing/NER in MRLs but no evidence was found for NLI/factuality. Both are low-priority relative to T1/T2.

### Cited Findings
- TIES-Merging resolves sign conflicts and redundant parameters among task vectors — [TIES, arXiv 2306.01708](https://arxiv.org/pdf/2306.01708).
- Localize-and-Stitch (RoBERTa-base, 12 GLUE tasks): TIES performed worse than plain task arithmetic in its setting — [arXiv 2408.13656](https://arxiv.org/pdf/2408.13656).
- AdaMerging (ViT-B/16, 8 tasks): TIES 77.0% vs. task arithmetic 73.8% — [arXiv 2310.02575](https://arxiv.org/pdf/2310.02575).
- MergeBench (2025, LLMs): when tasks are non-conflicting and balanced, multi-task training still gives stronger in-domain performance than merging — [MergeBench, arXiv 2505.10833](https://arxiv.org/html/2505.10833v4).
- Turkish hierarchical multi-task learning with morphological signals improved dependency parsing and NER (reported +18.86% F1 parsing, +4.61% NER over a previous multi-task learner) — [arXiv 2004.12247](https://arxiv.org/pdf/2004.12247).
- Adding morphological features to transformers for MRLs had mixed effects depending on feature quality (search summary) — listed in same search, [arXiv 2011.12432](https://web3.arxiv.org/pdf/2011.12432) (not verified).

### Inferences
- **Lead T5 (low priority): Multi-task vs. merge.** Compare (a) separate verifier and family detector, (b) joint multi-task (shared encoder, two heads, which T2 already provides), (c) task-arithmetic and TIES merge of the two fine-tuned checkpoints from the same NeoDictaBERT base. Hypothesis: the family detector's task vector carries token-local morphology sensitivity that the binary verifier lacks; merging may raise single-error recall without new data. Novelty: **low-moderate** (merging is crowded, but merging a detector into a verifier to fix error-count insensitivity is an unusual framing). Effort: 2-3 days (merge is weight arithmetic; requires both checkpoints from the same base).
- **Lead T6 (thesis): Morphology-feature auxiliary objective.** Add a token head predicting gender/number/person/binyan/prefix tags from DictaBERT-morph/YAP-style silver tags during fine-tuning (cheap) or continued pretraining (expensive). Then test whether *agreement-family* single-error recall rises. Novelty: open for factuality but evidence base is parsing/NER only. Risk: the model already encodes the edit (interpretability finding), so more encoding may not help *use*; T1/T2 attack usage directly. Treat T6 as a negative-control-style ablation: if T6 does not help but T1 does, that supports the "encoded but not used" story.
- PEFT vs. full FT: no evidence found here that LoRA helps single-error sensitivity; low priority, skip unless needed for merging hygiene.

### Gaps
- No 2024-2026 benchmark of TIES on BERT-class encoders with separate classifier heads was found.
- No evidence found for morphology auxiliary tasks on NLI/factual consistency.

## Q6. Synthetic-to-real gap: making injected errors look like real LLM errors, and measuring the gap

### Takeaway
The 2024-2026 trend is to perturb the *target system's own outputs* with an LLM or to label real system outputs, rather than rule-based edits of human text; FactCG and CG2C avoid letting LLMs assign labels by removing a known relation and asking an LLM to rewrite. For MorphEvalHeb the gap (9.1% real recall) is the main threat; the most novel, feasible move is to inject errors *into LLM-written summaries at positions where the generator itself was uncertain between morphological alternatives*, which keeps exact minimal pairs while matching the real error distribution.

### Cited Findings
- Zhang et al. (Findings ACL 2024): an LLM perturbs the *target system's own responses* to create negatives; a T5-base detector trained this way significantly surpasses GPT-4-based methods at about 10x speed; they report new error patterns such as "adding attributes"; dialogue domain — [arXiv 2407.05474](https://arxiv.org/html/2407.05474v1); [ACL Findings 2024.789](https://aclanthology.org/2024.findings-acl.789.pdf).
- FactCG (NAACL 2025): CG2C extracts sub-graphs from a document, randomly removes a relation, and asks an LLM to remove it from the text, so labels come from the controlled edit, not an LLM judgment; outperforms GPT-4o on LLM-AggreFact with a much smaller model — [FactCG, ACL 2025.naacl-long.258](https://aclanthology.org/2025.naacl-long.258); [arXiv 2501.17144](https://arxiv.org/html/2501.17144v1).
- A span-level fine-tuning paper argues contrastive learning with synthetic negatives does not cover the diverse errors in LLM summaries; it instead generates summaries with several LLMs and labels hallucinated spans with GPT-4o — [arXiv 2510.09915](https://arxiv.org/pdf/2510.09915).
- PrefixNLI: data drawn from LLM summaries captures naturally occurring hallucinations, while synthetic generation controls types and covers subtler errors — [arXiv 2511.01359](https://arxiv.org/pdf/2511.01359).
- Synthetic data quality varies and stylistic differences become shortcuts — [arXiv 2410.12278](https://arxiv.org/pdf/2410.12278).
- SHROOM-CAP 2025 reports a significant validation-to-test gap attributed to distribution differences (snippet) — [arXiv 2511.18301](https://www.arxiv.org/pdf/2511.18301).
- VeriGray: even GPT-5 hallucinates in ~6% of summary sentences — [arXiv 2510.21118](https://arxiv.org/html/2510.21118v1).
- **[R1]** truthfulness probes trained on synthetic data generalize poorly to model-generated facts — [arXiv 2505.16520](https://arxiv.org/pdf/2505.16520) (cited in R1).

### Inferences
- **Lead T7: Generator-uncertainty injection ("errors where the LLM wavered").** Generate summaries with an open Hebrew LLM (DictaLM via HF transformers, per project constraint), record at each token the top-k alternatives; where the top-2 differ only morphologically (same lemma, different gender/number/binyan/prefix per analyzer) and the chosen one matches the source, swap in the runner-up to make a negative. This yields exact minimal pairs on *LLM-written text* at *LLM-plausible* positions. Closest prior: Zhang et al. 2024 (LLM perturbs own outputs, no token-uncertainty), CG2C (controlled edit), R1 mentioned "top-2 morphological alternatives" in one sentence as a self-play relative. Novelty: **high** — no source found using generator token-level alternatives to synthesize factual-consistency negatives in any language. Effort: 1-2 weeks (generation of ~5k summaries + analyzer filter on one GPU). **[R1 overlap: partial — R1 named the idea in passing; this thread gives the design.]**
- **Lead T8: Measuring the gap.** (i) Train a domain classifier (injected vs. real error sentences) — its AUC is a gap metric; (ii) compare distributions of family, position, error count (real errors are almost always single), and token surprisal of the erroneous token under DictaLM; (iii) importance-weight or filter injected negatives by the domain classifier and retrain. The finding that real errors are single-error by construction makes the corruption-rate-0.9 design an explicit, quantifiable mismatch — a clean story. Effort: 3-5 days.
- Error-count mismatch is likely the cheapest fix: real LLM errors are typically one per summary (assumption based on project's 265-error set; verify counts), whereas training negatives usually carry several.
- Risk for T7: runner-up swaps may be meaning-preserving (synonymous inflection) or ungrammatical; require analyzer + a 200-item native check.

### Gaps
- No head-to-head study of rule-based vs. LLM-generated negatives for summarization faithfulness was found.
- No source found on using generator token alternatives to build negatives.

## Q7. Crowded in English vs. novel for a morphologically rich language

### Takeaway
Crowded (in English): LLM-labeled synthetic training data for encoders (MiniCheck, Luna, PsiloQA), contrastive factuality for generators (CLIFF lineage), curriculum over synthetic negatives, generic merging. Open for an MRL verifier: within-pair margin training on single-edit morphological minimal pairs (T1), token-max pooling supervised by free morpheme-level gold (T2), generator-uncertainty morphological negatives (T7), and quantifying/closing the error-count synthetic-to-real gap (T8).

### Cited Findings
- Encoder span detectors trained on LLM-labeled data are the multilingual baseline — [PsiloQA](https://arxiv.org/html/2510.04849v1).
- Contrastive factuality is established for summarizers — [CLIFF](https://arxiv.org/pdf/2109.09209v1); contrastive CAD for classifiers — [PairCFR](https://aclanthology.org/2024.acl-long.646).
- Curriculum on synthetic negatives exists — [arXiv 2505.17558](https://arxiv.org/html/2505.17558v1).
- Controlled-edit synthetic data beating GPT-4o exists in English — [FactCG](https://aclanthology.org/2025.naacl-long.258).
- MIL top-k for hallucination detection exists on LLM internals — [HaMI](https://arxiv.org/html/2504.07863v3).

### Inferences
Ranked leads (N = novelty, F = feasibility on one GPU with existing data, 1-5):

| Lead | Core idea | N | F | Effort | Main risk | R1 overlap |
|---|---|---|---|---|---|---|
| T1 MorphPair margin loss | CE + within-pair margin (+in-batch contrastive) on single-edit minimal pairs | 4 | 5 | ~1 wk | learns injector artifacts | trains what R1 scored at inference |
| T2 Token-max verifier + gold span aux | LSE/top-k pooling of token scores, span BCE, gated with CLS | 4 | 5 | ~1 wk | FPR on long summaries | training-time version of R1 MIL/J1 |
| T7 Generator-uncertainty negatives | swap in LLM's morphological runner-up token | 5 | 4 | 1-2 wk | meaning-preserving swaps | named in passing in R1 |
| T8 Gap measurement + reweighting | domain classifier, error-count mismatch, importance weights | 3-4 | 5 | 3-5 d | real set small (265) | depends on R1 human set |
| T3 Count curriculum + family group-DRO + mining | single-error annealing, worst-group optimization, verifier-in-loop mining | 3 | 5 | 3-5 d (as ablations) | mining picks label noise | mining = R1 self-play baseline |
| T4 Judge span/family distillation | rationales → token targets on real summaries | 3 | 3 | 1-2 wk + API | judge blind to morphology | none |
| T5 Merge verifier + family detector | TA/TIES vs. multi-task | 2-3 | 5 | 2-3 d | mixed encoder evidence | none |
| T6 Morph-feature auxiliary objective | predict morph tags during FT/CPT | 3 | 3 | 1 wk (FT) / weeks (CPT) | encoding ≠ use | none |

- Recommended single paper-sized package: T1 + T2 with T3 arms as ablations, trained on re-balanced data, evaluated with error-count stratification and the 265 real errors, plus the R1 interpretability probes to show the edit is now *used*. T7 + T8 form a second, data-centric contribution.
- Do not present any family weighting as importance; group DRO is worst-group optimization only.

### Gaps
- Searches did not check whether NeoBERT-specific pooling studies exist.
- No ACL Anthology-wide sweep was done for "factual consistency ranking loss" or "Hebrew factuality training"; absence claims are provisional.
