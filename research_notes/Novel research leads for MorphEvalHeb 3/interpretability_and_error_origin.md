# Interpretability and error origin: turning diagnostics into contributions

Scope: how the paper's verifier-internals results (one shared [CLS] "unfaithful" direction; erasure drops paired accuracy 0.93 → 0.45; edit → middle layers → [CLS] patching path; grad×input localization 73.1% vs 11.5% chance) and generator-side error-origin results (DictaLM-3.0 family directions and steering; post-training/quantization null; root-cause battery v2 on DictaLM-2.0: prior favours the wrong form 68% vs 42% of controls, article pushes toward the wrong form 59% vs 15% with biased controls, near-tie only 15% vs 24%, 28% resample reproduction) can become main-paper contributions. Project numbers come from `paper/overleaf/latex/acl_latex.tex` appendices and `docs/research_leads/causal_tracing_pilot/battery/RESULTS_v2_dictalm2.md`; outside claims are cited. [U] = not verified from the paper body in this session. Prior sessions' notes (`research_notes/Novel research leads for MorphEvalHeb/activation_engineering.md`, `.../MorphEvalHeb 2/interpretability_deep.md`) already cover ReDeEP, SAPLMA critiques, steering and Brinkmann/Ferrando; this file re-uses them only where needed and adds new verification.

## Q1. Can generator-internal signals serve as a reference-free white-box Hebrew error detector or a source of natural hard negatives?

### Takeaway
The strongest candidate is not the near-tie margin (our own battery shows errors are *less* often near-ties than controls, 15% vs 24%), but the **prior-vs-context contrast** Δ = d_full − d_noart, which separates errors from controls far better (59% vs 15%; median −0.60 vs +1.45, p = 2.8e-6). The closest detectors are Lookback Lens and ReDeEP. Lookback Lens reports about 85–91 AUROC in-domain on CNN/DM/NQ. Several 2026 papers show that English-trained probes transfer poorly to other languages. No published detector targets token-level morphological errors in a morphologically rich language, so a Hebrew white-box detector built on the prior-vs-context contrast is open ground. It is also directly motivated by the battery.

### Cited Findings
- Lookback Lens (Chuang et al., EMNLP 2024; LLaMA-2-7B-Chat) uses per-head ratios of attention to the context versus to new tokens. With predefined spans, its in-domain AUROC is 91.2 (QA→Sum) and 88.8 (Sum→QA), and its cross-task transfer is 85.3 and 82.0. Hidden-state probes are slightly better in-domain (layer 28: 91.4 / 83.3; sliding window 97.3 / 95.2) but collapse on sliding-window transfer (57.7 / 58.8, versus 66.1 / 66.0 for Lookback Lens). Our NLI baseline transfers at 55.1 / 71.0 — [arXiv 2407.07071 (Table 2)](https://arxiv.org/html/2407.07071v2)
- Lookback-Lens-guided decoding (chunks of 8 tokens, 8 candidates) raises XSum correctness from 49.0 (greedy) to 58.6, close to SoTA-NLI-guided decoding (59.0). Hallucinated XSum examples fall from 510 to 414. A detector trained on 7B also transfers to 13B, with AUROC 73.5–80.6 on predefined spans — [arXiv 2407.07071 (Tables 3–5)](https://arxiv.org/html/2407.07071v2)
- A third-party study reports that Lookback Lens loses substantial performance on Sum→QA transfer when retrained — [AggTruth, arXiv 2506.18628](https://arxiv.org/pdf/2506.18628)
- ReDeEP (ICLR 2025) decouples copying heads (external context) from knowledge FFNs (parametric knowledge) to detect RAG hallucination, and reports state of the art on RAGTruth and Dolly(AC) — [ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/file/7daf60e805e596c3bd1e843e72ea5560-Paper-Conference.pdf) (carried from prior notes)
- Critique: representation-based detectors generalize poorly out of distribution, and RAGTruth performance is partly driven by a spurious correlation; SAPLMA is the baseline used — [arXiv 2509.19372](https://arxiv.org/html/2509.19372v1) (carried from prior notes)
- Semantic Entropy Probes (Kossen et al., 2024) are linear probes on hidden states that predict semantic entropy without sampling at test time. Their AUROC for predicting semantic entropy is 0.7–0.95 depending on the scenario, they generalize better OOD than accuracy probes, and for long generations they often peak in intermediate layers — [arXiv 2406.15927](https://arxiv.org/html/2406.15927v1)
- Logit-based token signals: one study finds that logit entropy separates *first* hallucinated tokens from later ones, but no single logit feature works at every token position — [arXiv 2507.20836](https://arxiv.org/html/2507.20836). Token-probability variance across samples has been tested on XSum — [arXiv 2507.04137](https://arxiv.org/pdf/2507.04137v2). ShED-HD models the whole token-entropy sequence with a BiLSTM — [arXiv 2503.18242](https://arxiv.org/pdf/2503.18242)
- Prior-vs-context mechanism literature: Ortu et al. (ACL 2024) frame factual recall versus in-context counterfactuals as competing mechanisms, with attention blocks carrying both to the last position — [ACL 2024.acl-long.458](https://aclanthology.org/2024.acl-long.458/). A 2025 reproduction confirms the localization but finds that the head ablation fails in underrepresented domains and that heads are much less specialized in Llama-3.1-8B — [arXiv 2506.22977](https://arxiv.org/html/2506.22977v1). Jin et al. (Findings ACL 2024) prune "memory" or "context" heads (PH3) and shift eight models toward memory by 44.0% or toward context by 38.5% — [arXiv 2402.18154](https://arxiv.org/abs/2402.18154). An ICML 2025 paper argues that memory and context share heads in superposition rather than living in separate heads — [Taming Knowledge Conflicts](https://par.nsf.gov//servlets/purl/10653707) [U: venue from search snippet]
- Multilingual transfer of detectors: zero-shot English-to-target transfer of hallucination detectors is weak, combined multilingual training closes the gap, and internal-signal detectors beat black-box sampling methods in low-resource settings — [arXiv 2601.16766](https://arxiv.org/pdf/2601.16766) [snippet]. English↔Arabic transfer of internal hallucination signals is tested across six LLMs — [CrossHallu, arXiv 2607.04029](https://arxiv.org/pdf/2607.04029) [snippet; results not read]. MultiHaluDet reaches up to 98.55% AUROC on English benchmarks; its cross-lingual numbers are not in the abstract — [ACL 2026.mellm-1.6](https://aclanthology.org/2026.mellm-1.6/)
- Natural vs synthetic negatives: Goyal & Durrett (NAACL 2021) find that simple synthetic errors "do not reflect errors made on abstractive datasets like XSum". Fine-grained human labels train better detectors than synthetic data, and token-level detection enabled training more factual summarizers — [arXiv 2104.04302](https://arxiv.org/abs/2104.04302v1)
- MiniCheck (EMNLP 2024) shows that structured synthetic error generation with GPT-4 lets a 770M Flan-T5 checker reach GPT-4 accuracy on LLM-AggreFact, and that removing the synthetic data hurts substantially. The exact ablation numbers come from a garbled extract and need checking — [arXiv 2404.10774](https://arxiv.org/html/2404.10774v2)
- PrefixNLI (Harary, Hirsch, Slobodkin, Wan, Bansal, Dagan; arXiv Nov 2025) scores entailment on prefixes during decoding. MiniTruePrefixes beats baseline NLI by 5–14 F1 at prefix level. Used to guide decoding, it lets LLaMA-3.2-3B match the 8B model's summary faithfulness with about half the memory — [arXiv 2511.01359](https://arxiv.org/abs/2511.01359)

### Inferences
- **Near-tie margin is the wrong signal.** Our own data show errors are not mainly coin-flips at the token (15% near-tie). The 28% reproduction rate reflects sampling over the *whole path*, not a near-tie at the error token. A margin or entropy detector will mostly fire on harmless alternatives (24% of controls are near-ties).
- **Δ is a cheap, principled signal.** Computing Δ needs one extra forward pass with the article removed: the same contrast that context-aware decoding uses (Shi et al. 2023 [U: not re-verified this session]). It maps onto the competition-of-mechanisms literature. "Article pushes toward wrong form" (C3a) becomes a detector feature, and the C3b carrier sentence becomes an explanation ("copied from sentence k").
- **Lead G1 (top-ranked): "Context-induced, not context-ignored": a prior–context contrast detector for Hebrew morphological errors.**
  - Design:
    1. On all DictaLM-2.0 summaries in the catalog (not only the 34 errors), compute per token: d_full margin, entropy, Δ (article vs empty article), Lookback ratio features (32 layers × 32 heads), and C3b sentence-ablation weights for flagged tokens only.
    2. Labels: verified error tokens (46 located items, with the 12 SUSPECT items reported apart) vs all other content tokens, *plus* the fair controls the battery's "next run" calls for (words with a competing form in the article).
    3. Report token-level AUROC/AUPRC with leave-one-article-out CV, comparing Δ alone, entropy, margin, Lookback Lens (retrained), a hidden-state probe (SAPLMA-style), and the MorphEvalHeb verifier's grad×input word score.
    4. Fuse the generator and verifier signals with logistic regression.
    5. Transfer test: train on DictaLM-2.0, test on DictaLM-3.0 / Qwen3 errors once those are located.
  - Cost: about 2 forward passes per summary on a 7B model on MPS (the battery took 3.9 h including 20 resamples and 48 masks per item; dropping the masks and samples for non-flagged tokens makes a full catalog pass take hours, not days). No API cost.
  - Headline: "In Hebrew summaries, morphological errors are mostly *induced* by the article, not caused by ignoring it. A single no-context forward pass flags them at AUROC X, complementing the trained verifier: AUROC rises from X1 to X2 when fused."
  - Risk: positive-class n is tiny (34–46). Token-level negatives are plentiful, so AUPRC will be low; report precision@k and bootstrap CIs. The Δ statistic was partly selected on these items, so it must be validated on a held-out model or on new items.
- **Lead G2: natural hard negatives from the generator's own competitors** (see Q2 for the verifier side). At content positions where Δ < 0 or the prior favours an alternative form, take the generator's top-ranked *alternative* inflection (same lemma, different gender, number, construct state or tense, checked by DictaBERT-morph) and splice it into the summary. These are "errors the model almost made", and their distribution matches real errors better than rule-based injection, which is the Goyal & Durrett argument. Experiment: train the verifier on (a) current synthetic injections, (b) generator-proposed injections, (c) both, at equal size, and evaluate on the human-verified real-error set. Cost: generation is a by-product of G1; verifier retraining is cheap on MPS (DictaBERT-scale). Headline: "Errors a generator nearly makes are harder and more realistic negatives: the verifier's recall on real errors rises from A to B."

### Gaps
- I did not find any detector of token-level morphological or agreement errors in summaries, in Hebrew or any other morphologically rich language. If it exists, it is not indexed under the searched terms.
- The exact XSum detection AUROC for Lookback Lens is not separated in Table 2: summarization numbers are CNN/DM-trained and XSum is used for decoding. Semantic Entropy Probes' per-dataset hallucination AUROCs were not retrieved.
- Context-aware decoding (Shi et al. 2023) and AdaCAD are background from prior notes; they were not re-verified here.

## Q2. Can the verifier's "single shared direction" motivate a fix, and is there literature linking single-direction shortcuts to poor fine-grained sensitivity?

### Takeaway
I found no paper that directly shows "a factuality/NLI classifier collapses onto one direction, and therefore misses fine-grained error types". This is a genuine gap that our erasure result (0.93 → 0.45) could fill. The adjacent evidence points the same way: NLI-based factuality metrics rely on lexical overlap and miss partial contradictions, fine-tuning compresses representations into class-aligned low-rank subspaces, and shortcuts live in low-rank parts of the update. However, concept erasure as a *fix* has mixed evidence and needs strong placebo controls.

### Cited Findings
- NLI factuality models lean on lexical overlap: FactCC errs mostly with false positives on highly extractive summaries, and Falsesum augmentation reduces this — [Falsesum, arXiv 2205.06009](https://arxiv.org/pdf/2205.06009)
- TRUE: an end-to-end NLI model should predict contradiction when only a small part of the text contradicts the source, but may fail to. Every metric degrades on texts longer than 200 tokens — [arXiv 2204.04991](https://arxiv.org/html/2204.04991v3)
- Coreference and discourse errors are the hardest types for detectors trained on synthetic data — [Findings EACL 2024](https://aclanthology.org/2024.findings-eacl.69.pdf) [snippet]
- Supervised single-domain fine-tuning compresses representations into a "class-aligned low-rank subspace" (Domain-Sensitivity Collapse) — [arXiv 2603.11269](https://arxiv.org/html/2603.11269) [snippet]
- Truncating the SVD tail of ΔW = W_ft − W_base cuts the spurious-group gap by up to 5× on CivilComments at under 2 pp accuracy loss. Rank-constrained training packs task and shortcut into a shared low-rank subspace — [arXiv 2606.07596](https://arxiv.org/pdf/2606.07596) [snippet]
- A lower effective rank of representations accompanies spurious-feature reliance in contrastive learning — [RPTU 2025](https://ml.cs.rptu.de/publications/2025/mitigating.pdf) [snippet]
- Erasure caveats: INLP, RLACE and LEACE can also remove main-task features when the spurious concept correlates with the label — [arXiv 2310.11991](https://arxiv.org/pdf/2310.11991). LEACE pushed gender probes to chance but changed only about 0.4% of occupation-logit energy, with no improvement beyond shuffled-label controls — [AACL 2026 short 21](https://aclanthology.org/2026.aacl-short.21.pdf). LEACE helped a retrieval deconfounding task without OOD harm — [arXiv 2507.01234](https://arxiv.org/pdf/2507.01234)
- Fine-grained error-type supervision as an alternative design: Fine-Grained RLHF uses separate reward models per error category — [arXiv 2306.01693](https://arxiv.org/abs/2306.01693) (from prior notes). QASemConsistency decomposes text into predicate–argument QA pairs to pinpoint unsupported facts, because most methods "fail to precisely pinpoint the errors" — [TACL 2026](https://aclanthology.org/2026.tacl-1.6.pdf) / [arXiv 2410.07473](https://arxiv.org/html/2410.07473)
- Adaptive Activation Steering clusters hallucination types and uses one steering vector per cluster, an existence proof that multi-direction treatment beats a single vector for heterogeneous errors on the generator side — [arXiv 2406.00034](https://arxiv.org/pdf/2406.00034) (from prior notes)

### Inferences
- **Lead V1: "One direction to rule them all, and why it fails on agreement".** The paper already shows that erasing the shared direction collapses paired accuracy, and that type-specific residuals matter for negation and numbers but not agreement. The novel claim is a *mechanistic explanation of a known blind spot*. If agreement errors are detected only through the shared direction, then agreement is the family most exposed to the shortcut.
  - Design:
    1. Measure per-family "shared-direction dependence": accuracy after LEACE-erasing the shared direction, vs after erasing a random direction (placebo), vs after erasing a shuffled-label direction (the AACL 2026 control).
    2. Train three variants on identical data with 3 seeds each: (a) the baseline; (b) a multilabel head with per-family directions plus an orthogonality penalty between family probes; (c) baseline + an auxiliary loss that requires per-family accuracy to survive LEACE erasure of the shared direction (erase in the forward pass during training, as in adversarial or amnesic training).
    3. Evaluate on the real-error set per family, on minimal pairs, and on SVD-tail truncation of ΔW (the 2606.07596 recipe) as a training-free alternative.
  - Cost: DictaBERT-size encoder fine-tunes, about 9 runs on MPS. Hours.
  - Headline: "Fine-tuned faithfulness verifiers collapse onto one 'unfaithful' direction. Families that are only detected through it (agreement) are the ones the verifier misses on real errors. Forcing family-specific directions recovers +X recall on real agreement errors at no cost to paired accuracy."
  - The gain must be shown on *real* errors, not only on injected ones; otherwise reviewers will read it as overfitting the injector.
- **Lead link V1↔G1:** test whether the verifier's projection onto the shared direction correlates, per real error, with the generator's |Δ| or prior strength. A significant negative correlation ("the verifier is least confident exactly where the generator's prior is strongest") would be a novel generator–verifier link: both models share a frequency prior over Hebrew forms. It is cheap: a correlation on existing scores.

### Gaps
- I found no paper that explicitly ties single-direction collapse in NLI/factuality classifiers to per-type insensitivity. Its absence is evidence the claim is novel, but it should be re-checked with an extended search before submission.
- No paper was found that uses LEACE *during training* to force multi-direction detectors for text classifiers. The 2023 paper on multi-layer adversarial probes (in the erasure search results) is the closest, and it was not read.

## Q3. Is "cross-lingual vs language-specific mechanism of morphological agreement errors" open territory in 2025–2026?

### Takeaway
It is largely open for Hebrew and for Semitic languages. Multilingual agreement mechanisms are an active area: Ferrando & Costa-jussà 2024, Brinkmann et al. 2025, Dumas et al. 2025, an ACL 2026 study across 57 languages, and a 2026 typology paper. A search for Hebrew or Semitic gender-agreement mechanistic work returned nothing. The novel contribution would be to connect the mechanism to *naturally occurring summary errors*, not just to minimal-pair accuracy. That is also the hardest part with n = 17 morphological errors.

### Cited Findings
- Ferrando & Costa-jussà (Findings EMNLP 2024), Gemma-2B: English and Spanish subject-verb agreement circuits are highly consistent. A head writes a language-independent subject-number direction that late MLPs read — [ACL 2024.findings-emnlp.591](https://aclanthology.org/2024.findings-emnlp.591.pdf) (from prior notes)
- Brinkmann et al. (NAACL 2025): SAE features for number, gender and tense are shared across typologically diverse languages (up to about 50% overlap). One feature is among the most influential for gender in all 15 gender-inflecting languages studied — [arXiv 2501.06346](https://arxiv.org/html/2501.06346v1) (from prior notes)
- Dumas et al. (ACL 2025), Llama-2-7B: the output language is encoded earlier than the concept, and the two can be patched independently — see `research_notes/Root causes of Hebrew summary errors/morphology_rich_language_mechanisms.md` [U in this session]
- ACL 2026 (long 7): functional localization finds overlapping units for subject-verb, anaphor and determiner-noun agreement in English, Russian and Chinese. Across 57 languages, structurally closer languages share more agreement units — [ACL 2026.acl-long.7](https://aclanthology.org/2026.acl-long.7.pdf) (from prior notes; whether Hebrew is among the 57 was not checked)
- Typologically organized syntactic mechanisms (2026), including pronoun gender agreement in French and Russian — [arXiv 2608.28924](https://arxiv.org/pdf/2608.28924) (abstract-level)
- English-only agreement tracing in Pythia with checks on Gemma-2-2B and Llama-3.1-8B — [arXiv 2611.07283](https://arxiv.org/pdf/2611.07283) [snippet]. Pronoun fidelity mechanism (English) — [arXiv 2606.16407](https://arxiv.org/pdf/2606.16407)
- English-pivot latent: Wendler et al. 2024 decode English in middle layers — [arXiv 2402.10588](https://arxiv.org/pdf/2402.10588.pdf). The "translation barrier" hypothesis attributes poor multilingual generation to the final translation step — [arXiv 2506.22724](https://arxiv.org/html/2506.22724v2). Models trained heavily on non-English data can have other or multiple pivots — [arXiv 2408.10811](https://arxiv.org/pdf/2408.10811) (all from prior notes)
- A search on "Hebrew grammatical gender agreement mechanistic interpretability" returned no Hebrew work (searched 2026-12-18)

### Inferences
- **Lead X1: "Where do Hebrew agreement errors get decided?": a language-specific late-stage failure test.** The battery shows the wrong-form preference settles at a median layer of 24 of 32 in DictaLM-2.0. The translation-barrier hypothesis predicts that errors arise in a late "render into Hebrew" stage whose features English does not mark (verb and adjective gender, construct state). Features English does mark (number) should be more robust.
  - Design:
    1. Build Hebrew minimal pairs for gender agreement (verb/adjective), number agreement, and construct state, from the catalog's error contexts.
    2. In DictaLM-2.0 and Qwen3-7B/8B, find the agreement direction by DAS or diff-of-means plus activation patching (symmetric token replacement corruption, see Q4). Check whether a Brinkmann-style shared gender direction exists, and whether patching it at middle versus late layers repairs the *real* error items. Activation patching is a minimal-pair method, so the outcome is the margin on the real error item after patching the correct-gender subject's representation.
    3. Contrast gender (English-unmarked) with number (English-marked) as a within-language control.
  - Cost: 7B on MPS, a few hundred minimal pairs × layers × positions. About 1–2 days of compute. The fixed cost is building Hebrew minimal pairs, which DictaBERT-morph can automate.
  - Headline: "Hebrew gender errors originate after the cross-lingual agreement mechanism: the shared feature is correct at layer L, and the error is introduced by late language-specific components. Number errors are rarer and decided earlier." Or the null version: "the shared mechanism itself mispredicts", which is also publishable.
  - Risk: the most novel lead but the most fragile. 17 morphological errors split across 8 subtypes cannot carry per-type mechanistic claims, as the battery itself notes. Make minimal pairs the primary evidence and the real errors a case-study validation, using the five stable errors (#87, 137, 164, 211, 219).

### Gaps
- Not verified whether the ACL 2026 57-language study or Brinkmann's 15 languages include Hebrew; a Hebrew result there would reduce the novelty. Check before writing.
- No Semitic-specific circuit paper was found. Arabic appears only in logit-lens and transcoder multilingual studies (prior notes).

## Q4. What would ACL reviewers accept as rigorous interpretability, and what minimal additions get us there?

### Takeaway
Reviewers now expect four things: a causal intervention rather than probing alone, controlled corruptions and metrics (symmetric token replacement, continuous logit-difference metrics), placebo controls for erasure or steering (random or shuffled directions), and replication across seeds and models. MIB (ICML 2025) gives a standard vocabulary for "localization" claims. Our appendices already do patching and erasure. The cheapest additions are placebo controls, seed variance, a second model, and pre-registered statistics; the battery already uses the last.

### Cited Findings
- Zhang & Nanda (ICLR 2024): patching results depend on the corruption method and metric. Gaussian-noise corruption gives inconsistent localization and pushes the model off-distribution, so symmetric token replacement is recommended. Experiments cover decoder models up to 6B — [arXiv 2309.16042](https://arxiv.org/abs/2309.16042v2)
- Heimersheim & Nanda: use several metrics, including at least one continuous one (logit difference or log-prob), because probability metrics produce overly sharp patching plots — [arXiv 2404.15255](https://arxiv.org/pdf/2404.15255)
- MIB (Mueller et al., ICML 2025) defines circuit-localization and causal-variable tracks. Attribution and mask-optimization methods do best on circuits. Supervised DAS does best on causal variables, and SAE features are not better than raw neurons — [arXiv 2504.13151](https://arxiv.org/abs/2504.13151v1); [PMLR v267](https://proceedings.mlr.press/v267/mueller25a.html). In the BlackboxNLP 2025 shared task on MIB, non-linear featurizers improved causal-variable localization — [arXiv 2511.18409](https://arxiv.org/html/2511.18409v1)
- Erasure needs shuffled-label controls: LEACE effects did not exceed shuffled-label baselines in one 2026 study — [AACL 2026 short 21](https://aclanthology.org/2026.aacl-short.21.pdf)
- Replication matters: the competition-of-mechanisms reproduction confirmed localization but not head-ablation generality across domains and models — [arXiv 2506.22977](https://arxiv.org/html/2506.22977v1)
- Hidden-state detectors can exploit dataset spurious correlations, which argues for OOD tests — [arXiv 2509.19372](https://arxiv.org/html/2509.19372v1) (from prior notes)

### Inferences
- **Minimal rigor package** (do this before promoting any appendix result to the main paper):
  1. Verifier erasure (0.93 → 0.45): add random-direction and shuffled-label LEACE baselines, plus 3 fine-tuning seeds, and report mean ± sd. If a random rank-1 erasure drops accuracy by less than 0.02, the claim stands.
  2. Activation patching: state symmetric token replacement (edited word ↔ original), report logit difference plus probability, and add one more model or verifier seed.
  3. Attribution 73.1%: add a deletion/insertion faithfulness check (does removing the top word flip the label more often than removing a random word?) and a random-baseline-matched IG comparison.
  4. Generator battery: run fair controls (already planned), compute article-clustered statistics, and replicate on a second model (Qwen3 after locate/verify).
  5. Steering (DictaLM-3.0 gender): add a random-vector baseline of equal norm and a fluency/perplexity side-effect measure.
- With these, the findings support claims at the level of "causally implicated, robust to seed and placebo", which is what ACL reviewers can accept. Avoid "circuit" language unless MIB-style completeness and minimality are shown.

### Gaps
- No ACL-specific reviewer guideline for interpretability claims was retrieved; the bar above is inferred from methods papers and benchmarks.

## Q5. Is metric-guided decoding-time repair (MorphEvalHeb as reranker / reward) credible and novel?

### Takeaway
Metric-guided reranking and lookahead for summary faithfulness is well established: Wan et al. EACL 2023, Lookback-Lens-guided decoding, PrefixNLI. Plain best-of-n with our verifier would therefore be an incremental contribution. It also carries a known metric-hacking risk, documented in MT for QE reranking and MBR. Two angles would be novel: **localized repair** (use the verifier's word-level attribution, and/or the generator's Δ flag, to resample only the flagged word) and **evaluation on Hebrew morphology with an independent judge**.

### Cited Findings
- Wan, Liu, McKeown, Dreyer, Bansal (EACL 2023): reranking beam candidates by faithfulness metrics and lookahead heuristics both significantly improve faithfulness on two datasets, by four automatic metrics and human evaluation. The gains are distilled into a greedy student. Large-beam search is most faithful and nucleus sampling least — [ACL 2023.eacl-main.210](https://aclanthology.org/2023.eacl-main.210); [arXiv 2303.03278](https://arxiv.org/pdf/2303.03278)
- Lookback-Lens-guided chunk reranking: XSum 49.0 → 58.6 (LLaMA-2-7B), MT-Bench unaffected — [arXiv 2407.07071](https://arxiv.org/html/2407.07071v2)
- PrefixNLI-guided decoding: a 3B model matches 8B faithfulness at half the memory — [arXiv 2511.01359](https://arxiv.org/abs/2511.01359)
- Quality-aware decoding (Fernandes et al., NAACL 2022): reranking and MBR gains are small with lexical metrics and significant with learned metrics, but gains on learned metrics do not always predict human preference — [arXiv 2205.00978](https://ar5iv.labs.arxiv.org/html/2205.00978)
- Metric bias and reward hacking: when the same metric drives decoding and evaluation, gains may be hacking. Neural metrics overestimate output quality relative to humans, and an ensemble utility beats a single metric in human evaluation — [WMT 2024 / arXiv 2411.03524](https://arxiv.org/pdf/2411.03524). Best-of-N with reference-free metrics risks metric hacking — [arXiv 2504.19044](https://www.arxiv.org/pdf/2504.19044). QE-fusion reportedly reduces hallucinations relative to QE reranking and MBR — [arXiv 2401.06688](https://www.arxiv.org/pdf/2401.06688) [snippet]
- Training-time variants (from prior notes): detector-guided DPO for clinical summaries — [arXiv 2605.28910](https://arxiv.org/pdf/2605.28910). Span-level unlikelihood beat alternatives for summary faithfulness — [arXiv 2510.09915](https://arxiv.org/abs/2510.09915). Near-identical DPO pairs cause likelihood displacement — [arXiv 2410.08847](https://arxiv.org/abs/2410.08847)
- DictaLM 2.0/3.0 DPO data targets response language and identity, not faithfulness or morphology — [arXiv 2407.07080](https://arxiv.org/abs/2407.07080); [arXiv 2602.02104](https://arxiv.org/abs/2602.02104) (from prior notes)

### Inferences
- **Lead R1: "Detect with the generator, localize with the verifier, repair one word."**
  - Pipeline:
    1. Generate a summary (DictaLM-2.0/3.0, Qwen3-8B; or API models through OpenRouter when logprobs are unavailable, using verifier-only flags).
    2. Flag candidate tokens: G1's Δ < τ, or the verifier's top grad×input word when its P(unfaithful) > θ.
    3. Resample only from the flagged position: k alternatives restricted to the same lemma (DictaBERT-morph) or free. Then re-score with the verifier and pick the best.
  - Baselines: greedy; full best-of-n reranking by the verifier at matched compute; Lookback-style chunk reranking; context-aware decoding.
  - Evaluation must not use the same verifier. Use (a) human or 3-reviewer verification of morphological errors on about 100 summaries per arm, (b) a different judge (LLM-judge ensemble), and (c) edit distance to greedy, to show the repair is minimal and not a rewrite.
  - Cost: local 7B generation is cheap. Most of the cost is human or 3-reviewer verification. API judges cost a few dollars.
  - Headline: "Single-word repair removes X% of Hebrew morphological errors while changing under Y% of tokens, matching full best-of-n at 1/k the compute and without the length/extractiveness drift of metric-optimized decoding."
  - Novelty argument: prior repair methods rerank whole candidates or chunks (Wan 2023, Lookback Lens, PrefixNLI). Using a *token-localizing* verifier plus a *generator-side origin signal* to choose where to resample is, as far as this search went, not reported. This should be re-checked against "post-hoc correction" and "editing for factuality" work (e.g., FactEdit / CompEdit [U: not searched here]).
- **Lead R2 (lower rank, more expensive):** use the R1 repairs as minimal-pair DPO data (original vs repaired), with a token-weighted or unlikelihood loss to avoid likelihood displacement. Test whether the prior-driven errors (C2) decrease: does post-training *move the prior* that the post-training audit found to be inherited from pretraining? This links directly to the paper's audit null result ("post-training didn't cause errors; can targeted post-training remove them?"). Cost: LoRA DPO on a 1.7B–7B model on MPS is slow but feasible; 1.7B Qwen3/DictaLM-3.0 is realistic.

### Gaps
- I did not search for post-hoc factual-error *correction* models (single-span editors such as FactEdit or CompEdit), which are the closest competitors to R1's "repair one word". This search is required before claiming novelty.
- No Hebrew or morphologically rich language study of metric-guided summary decoding was found.

---

### Ranked lead list (for the report writer)

| Rank | Lead | Links (a) generator origin ↔ (b) verifier internals | Compute | Headline it could produce |
|---|---|---|---|---|
| 1 | **G1 Prior–context contrast detector** (+ fusion with verifier attribution) | Generator Δ / Lookback features vs verifier word attribution on the same tokens | Hours on MPS (2 forward passes per summary) | "Hebrew morphological errors are context-induced; a no-context pass flags them reference-free (AUROC X), complementary to the trained verifier" |
| 2 | **R1 Localized one-word repair** | Generator flag + verifier localization → targeted resample | Local generation; cost dominated by human verification | "Fix X% of errors while editing under Y% of tokens, matching best-of-n at 1/k compute" |
| 3 | **G2 Natural hard negatives** from generator near-alternatives | Generator competitors become verifier training negatives | Cheap (by-product of G1 plus encoder fine-tunes) | "Errors the generator almost made train a better verifier than rule injections: real-error recall A → B" |
| 4 | **V1 Beyond the single direction** (per-family directions, erasure-robust auxiliary loss, SVD-tail truncation; with placebo controls) + V1↔G1 correlation | Verifier shared-direction score vs generator prior strength | About 9 encoder fine-tunes | "Shortcut collapse onto one 'unfaithful' direction explains the agreement blind spot; forcing family directions recovers +X recall" |
| 5 | **X1 Cross-lingual vs Hebrew-specific agreement mechanism** | Generator mechanism; real errors as case studies | 1–2 days on MPS + minimal-pair construction | "Hebrew gender errors arise after a correct shared agreement representation, in late language-specific layers" |
| 6 | **R2 Minimal-pair DPO on repairs** | Closes the loop with the post-training audit | LoRA on 1.7B, days | "Targeted post-training moves the inherited prior that generic post-training leaves untouched" |

The rigor package in Q4 applies to every lead and is the cheapest way to make the existing appendices defensible.
