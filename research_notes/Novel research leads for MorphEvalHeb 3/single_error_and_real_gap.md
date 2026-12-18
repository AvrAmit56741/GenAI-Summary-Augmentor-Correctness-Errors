# Closing MorphEvalHeb's two weaknesses: single-error sensitivity and the synthetic-to-real gap

Scope: training, data and scoring methods with published effect sizes, turned into experiments that fit an ACL revision. Project facts below come from the paper (`paper/overleaf/latex/acl_latex.tex`, Limitations and the appendix "What Does the Verifier Use Internally?"). Those facts are: 12% [8, 19] single-edit recall at 5% FPR (140 articles) against 100% for multi-error versions; 9.1% recall on 265 real errors; negatives built with m = max(1, floor(0.9T)) edits, median 7 families; and 56% of summary sentences fuse several article sentences. Items marked [U] were not verified from the primary source in this pass.

Not repeated from round 2 (`reports/Novel research leads for MorphEvalHeb 2.md`): the MorphPair margin loss, the token-max/MIL head, the 5-arm design with a rebalanced-CE control, generator top-k "hesitation" negatives (T7), and the LLM-jury audit of injected edits. Below I add only new evidence and new arms on top of those.

## Q1. Which published methods improve single-error / fine-grained sensitivity, and by how much?

### Takeaway
Two published sources show that one edit is much harder to catch than several. Neither publishes a training fix measured on single-edit recall. The closest evidence that a fix works comes from fine-grained (arc-level) supervision, which raised real-error balanced accuracy from 65.6 to 78.7 over a sentence-level model on the same data. So a single-edit fix is still open, which makes it a contribution and not a replication.

### Cited Findings
- **Error count drives detectability.** In SummEdits, average balanced accuracy across models rises from 59.2% when a summary has one edit type to 74.1% when it has four. The authors say single-edit-type inconsistencies are harder and would make more challenging benchmarks. — [SummEdits, Laban et al. 2023](https://arxiv.org/html/2305.14540)
- **Per-type difficulty in SummEdits.** Entity modification (61.4%) and antonym swap (62.9%) are the hardest; negation is the easiest (69.7%, and 92.7% for GPT-4). Specialized detectors are near chance on these minimal edits: SummaC 58.8%, DAE 55.7%, QAFactEval 65.7%. GPT-4 reaches 82.4% and humans 90.9%. — [SummEdits](https://arxiv.org/html/2305.14540)
- **SummExecEdit** limits each edit to one localized substring replacement. It argues that broad, multi-change edits make errors easier for LLMs to find. On its single-edit benchmark the best detection accuracy is 0.737 (Claude 3.5 Sonnet, Table 4), AlignScore gets 57.4% and MiniCheck 60.0%. 65 samples were missed by every LLM, and 60 of those were inconsistent summaries labeled consistent. The paper's conclusion names "Claude3.7-Sonnet" where Table 4 says 3.5, so it is internally inconsistent. — [SummExecEdit, arXiv 2412.13378](https://arxiv.org/html/2412.13378)
- **Fine-grained (dependency-arc) supervision beats sentence-level supervision on real errors.** Trained on 2,000 human-annotated XSum examples and tested on 500, sentence-level factuality reaches 65.6 balanced accuracy, DAE with arc-level labels 78.7, and DAE-Weak (localizing, no arc labels) 70.9. "Availability of fine-grained factuality annotations significantly boosts performance." — [Goyal & Durrett, NAACL 2021](https://aclanthology.org/2021.naacl-main.114.pdf)
- DAE-Weak's training objective is the probability of "at least one non-factual arc" (a noisy-OR/MIL-style aggregation). Even without gold arc labels, this localizing decomposition beats the sentence-level model (70.9 vs 65.6). — [Goyal & Durrett 2021](https://aclanthology.org/2021.naacl-main.114.pdf)
- **CLIFF** (contrastive learning for faithfulness) uses references as positives and four negative-construction strategies that mimic BART/PEGASUS errors. It reports more factual summaries than post-hoc correction, entailment reranking and unlikelihood training on XSum and CNN/DM. The abstract gives no numbers, and CLIFF trains the summarizer, not a classifier. — [Cao & Wang, EMNLP 2021](https://arxiv.org/abs/2109.09209) (effect sizes [U])
- **E-Verify** (EMNLP 2025 Findings) trains with GPT-4o-made pairs: a semantically equivalent positive and a minimally edited negative (entity, date or number). It reports higher sensitivity to subtle factual changes than NLI and embedding baselines. — [search snippet, aclanthology 2025.findings-emnlp](https://aclanthology.org/2025.findings-emnlp.308.pdf) [U: snippet only; the paper-to-URL mapping is not confirmed]
- **Hard-example filtering is standard in the strongest compact checkers.** MiniCheck keeps a 21K ANLI subset of examples where entailment models had erred. FactCG removes CG2C samples that RoBERTa-large-MNLI already classifies correctly. — [MiniCheck](https://arxiv.org/html/2404.10774); [FactCG](https://arxiv.org/html/2501.17144)
- Round-2 sources for pairwise/counterfactual losses (PairCFR, PACT, HaMI) were cited in the earlier report from abstracts and snippets. They are not re-verified here. — [PairCFR, ACL 2024](https://aclanthology.org/2024.acl-long.646) [U for effect sizes]

### Inferences
- MorphEvalHeb's 12% vs 100% gap is a much stronger version of the SummEdits pattern (59.2 vs 74.1). Citing SummEdits and SummExecEdit makes the weakness look field-wide rather than particular to this model. The paper already shows FactCG and SummaC-ZS at 6%, consistent with SummExecEdit (MiniCheck 60%, AlignScore 57.4% on single edits).
- **New arm (beyond round 2): verifier-in-the-loop hard single-edit mining.** Generate all single-edit variants of each training summary (the T candidates already enumerated by the augmentor). Score them with the current verifier and keep the ones it calls faithful (or the bottom-k by margin) as extra negatives, as MiniCheck and FactCG do with NLI-filtered data. This is cheap, since the candidates already exist, and it targets exactly the stratum that fails.
- **New arm: change the corruption-rate distribution, not just its value.** Sample ρ per negative (for example, P(m=1)=0.4, P(m=2)=0.2, rest uniform up to 0.9T) instead of a fixed 0.9. This keeps the multi-error AUC while letting cross-entropy reward the single-edit decision. It sits between round 2's "rebalanced CE" control and a curriculum. Run it as a 2x2 with the margin loss to separate data effects from loss effects.
- **DAE-Weak suggests a cheap token/arc head.** Round 2's token-max head is in effect DAE-Weak on a Hebrew encoder. Goyal & Durrett's +5.3 (DAE-Weak vs sentence) and +13.1 (DAE vs sentence) points on real XSum errors are the best published effect sizes to cite when motivating it. Arc labels come free from the augmentor's gold edit spans plus `dictabert-joint` dependency parses, which the project already used in §12h of `docs/experiments.md`.

### Gaps
- I found no paper that reports single-edit recall at a fixed FPR before and after a training change for a classifier-style factuality checker. Effect sizes for margin and contrastive losses on (faithful, one-edit) pairs remain unverified ([U]).
- I did not obtain CLIFF's numeric gains (the abstract has none) or verify E-Verify's numbers.

## Q2. What works for synthetic-to-real transfer?

### Takeaway
Classifiers that fit synthetic corruptions perfectly can sit near chance on real model errors. DAE trained on synthetic corruptions scored over 90% on held-out synthetic data but 51-54% on real XSum errors. The two interventions with the largest measured gains are labeling *real model outputs* with an LLM (TrueTeacher: +5.1 to +7.1 ROC-AUC, and the only method that beat the baseline out of domain) and a *small set of human span labels* (2,000 examples took balanced accuracy from about 54 to 78.7).

### Cited Findings
- **The synthetic-to-real collapse is documented.** Models trained on entity- or generation-centric corruptions get 50.9-54.2 balanced accuracy on 500 human-labeled XSum examples, close to the 50 majority baseline, while scoring "consistently over 90%" on held-out synthetic data. "There is a fundamental difference between the errors that are produced by XSUM summarization models and those introduced by artificial data corruption mechanisms." — [Goyal & Durrett 2021](https://aclanthology.org/2021.naacl-main.114.pdf)
- Constant held-out synthetic performance went with "highly fluctuating" performance on the human-annotated dev set, so synthetic validation sets cannot pick checkpoints for real errors. — [Goyal & Durrett 2021](https://aclanthology.org/2021.naacl-main.114.pdf)
- Models trained on human XSum annotations do not transfer to CNN/DM either: the best gets 55.9 vs 76.7 in-domain. — [Goyal & Durrett 2021](https://aclanthology.org/2021.naacl-main.114.pdf)
- **TrueTeacher setup.** FLAN-PaLM 540B labels, zero-shot, summaries from T5-small through T5-11B fine-tuned on XSum, run on CNN/DM documents. That gives about 1.4M examples (907,899 consistent, 475,563 inconsistent). — [TrueTeacher, Gekhman et al. EMNLP 2023](https://arxiv.org/html/2305.11171v3)
- **TrueTeacher gains.** On TRUE summarization ROC-AUC, T5-11B with ANLI scores 82.7 and with ANLI plus TrueTeacher 87.8 (+5.1), above the 84.9 of its 540B teacher. On T5-base: 74.8 → 81.9 (+7.1). — [TrueTeacher](https://arxiv.org/html/2305.11171v3)
- **Head-to-head at 100k examples** (T5-11B; in-domain / out-of-domain / TRUE): ANLI-only 81.1/85.0/82.0; TrueTeacher+ANLI 87.9/86.0/86.4; FactCC+ANLI 84.2/81.3/82.4; FactEdit+ANLI 83.0/74.0/78.4; Falsesum+ANLI 87.8/75.4/80.8. Perturbation datasets fall *below* ANLI-only out of domain (Falsesum −15.3); TrueTeacher is the only one that beats it. — [TrueTeacher](https://arxiv.org/html/2305.11171v3)
- **Real summaries and LLM labels both help.** Relabeling Falsesum summaries with the LLM gives 85.3. TrueTeacher summaries with label noise injected to Falsesum's level give 85.5. Full TrueTeacher gives 86.4. — [TrueTeacher](https://arxiv.org/html/2305.11171v3)
- **Label quality.** On a 100-example human check, labels were 89% accurate. Inconsistent class: precision 98.0, recall 83.1. Consistent class: precision 80.0, recall 97.6. — [TrueTeacher](https://arxiv.org/html/2305.11171v3)
- **Multilingual.** On mFACE (45 languages), the mT5-XXL baseline gets 73.3 per-language average. Adding 100k English TrueTeacher examples gives 75.7 (32/45 languages improve). Spreading 100k over EN/FR/ES/DE gives 77.2 (35/45 improve). Hebrew-specific numbers are not reported. — [TrueTeacher](https://arxiv.org/html/2305.11171v3)
- **Small, hard, LLM-built data beats large easy data.** MiniCheck's synthetic sets are only 7,076 (C2D) and 7,319 (D2C) examples. Removing both drops LLM-AggreFact balanced accuracy from 74.7 to 59.9 (−14.8); removing D2C alone costs −3.2. D2C makes negatives by *removing a supporting sentence from the document*, so the claim stays fluent and true-sounding but unsupported. — [MiniCheck, Tang et al. EMNLP 2024](https://arxiv.org/html/2404.10774)
- **Synthetic claims are simpler than real ones.** In FactCG's analysis, 71.0% of MiniCheck D2C claims are 1-hop against 42.7% of real RAGTruth summarization claims; real claims have 15.2% 3-hop and 3.4% 4-hop. Multi-hop graph negatives (CG2C, about 14.6K examples) reach 77.2 balanced accuracy (DeBERTa) vs 74.1 for MiniCheck-DBT and 75.9 for GPT-4o. Removing both CG2C sets costs 1.3-3.1 points. — [FactCG, Lei et al. NAACL 2025](https://arxiv.org/html/2501.17144)
- **LLM self-perturbation.** Zhang et al. rewrite *system responses* into faithful and hallucinated versions. A T5-base detector trained on these beats state-of-the-art zero-shot detectors and earlier synthetic-generation methods on accuracy and latency (abstract; numbers not extracted). — [Zhang et al., ACL Findings 2024](https://arxiv.org/abs/2407.05474)
- **Real annotated outputs at scale.** RAGTruth has about 18,000 naturally generated LLM responses with word-level hallucination labels. A fine-tuned relatively small LLM reaches performance "competitive" with GPT-4 prompting (abstract; no number). — [RAGTruth, arXiv 2401.00396](https://arxiv.org/abs/2401.00396)

### Inferences
- MorphEvalHeb's 9.1% on real errors matches the Goyal & Durrett pattern: near-perfect on synthetic data, near chance on real data. Citing it reframes the limitation as a known property of corruption-trained checkers, and it makes **validating on real errors** a requirement for any fix. Never select checkpoints on synthetic validation data.
- **TrueTeacher-He is the most evidence-backed fix for the real gap.** The project already has summaries from 14 models and a catalog of about 525 findings. Scale it with fresh summaries from 4-6 Hebrew-capable models on the MAFAT articles, label each *sentence* with an LLM jury, and train on the result mixed with the existing synthetic data. TrueTeacher's own ablation shows both ingredients matter (real summaries +3.2 over Falsesum, LLM labels +3.0). One caution: about 42% of one model's catalogued findings were false positives, so single-judge labels are too noisy. Use a jury and keep only unanimous labels for training.
- **New negative type grounded in the project's own root-cause battery: cross-sentence copy.** The battery (`docs/research_leads/causal_tracing_pilot/battery/RESULTS_v2_dictalm2.md`) found that wrong words are sometimes copied from another article sentence. Build negatives by replacing a summary word with a morphologically compatible word (same POS, per `dictabert-joint`) taken from a *different* article sentence. This is the Hebrew-morphology analog of MiniCheck's D2C sentence removal: every token of the negative appears in the source, so lexical-overlap shortcuts fail. It differs from round 2's T7 (top-k hesitations) and is cheaper, since it needs no generation.
- **Multi-source claims.** FactCG's hop statistics, together with the paper's 56% multi-source sentences, mean any new negative generator should include multi-sentence-supported claims. Otherwise the new data repeats D2C's 1-hop bias.

### Gaps
- No published Hebrew (or other morphologically rich language) TrueTeacher replication was found.
- No source in this pass gave effect sizes for contrastive or low-probability decoding as a negative generator for classifier training.
- Active learning with LLM juries for factuality data: no primary source with effect sizes was found in this pass.

## Q3. How to build a small, human-validated, native-Hebrew real-error test set cheaply

### Takeaway
SummEdits shows the recipe: a cheap LLM proposes, trained annotators verify. It reached Cohen's kappa 0.82 (0.92 without borderline items) for about USD 3,000 across 6,348 samples, roughly 20x cheaper than FRANK-style annotation. For MorphEvalHeb: 2 native annotators labeling about 300-400 sentence-level items from a jury-pre-screened pool, reporting kappa with a "borderline" label, is publishable and fits within weeks.

### Cited Findings
- **SummEdits protocol and costs.** Seed summaries are verified first, edits generated by GPT-3.5, and annotators label consistent, inconsistent or borderline. Overall inter-annotator agreement is 0.92. Cohen's kappa ranges 0.72-0.90 (mean 0.82) and rises to 0.92 with borderline items removed. Cost was about USD 3,000 (about 150 annotator hours) for 10 domains and 6,348 samples, about USD 300 per domain, against an estimated USD 6,000 for a comparable FRANK-style benchmark in one new domain (about 20x more). — [SummEdits](https://arxiv.org/html/2305.14540)
- **LLM drafts contain errors.** In SummEdits, only 58% of seeds passed verification, and 17.8% of ChatGPT-generated seeds were labeled inconsistent. — [SummEdits](https://arxiv.org/html/2305.14540)
- **Single-edit labels are moderately reliable.** SummExecEdit reports Cohen's kappa 0.76 for "inconsistent" (N=202) and 0.60-0.61 for subtler judgments ("controlled", "interesting"). — [SummExecEdit](https://arxiv.org/html/2412.13378)
- **LLM labels checked by humans are a common reporting pattern.** TrueTeacher reports human-checked accuracy on 100 sampled labels (89%), with per-class precision and recall. — [TrueTeacher](https://arxiv.org/html/2305.11171v3)
- **Juries vs a single judge.** A panel of smaller models from disjoint families outperforms a single large judge across 3 judge settings and 6 datasets. It is over 7x cheaper and shows less intra-model bias (abstract; correlations not extracted). — [Verga et al. 2024, PoLL](https://arxiv.org/abs/2404.18796)
- The earlier report's finding was not re-verified here: LLM-ensemble relabeling of TRUE datasets estimated 6-21% label errors. — [Nahum et al., EMNLP 2025](https://aclanthology.org/2025.emnlp-main.1360) [U, carried over from round 2]

### Inferences
- **Proposed protocol (about 1-2 weeks, low cost):**
  1. Pool: the 265 Gemini-flagged real errors, the 84 audit-verified minimal pairs, plus about 150 *jury-cleared* sentences from the same summaries. The cleared sentences are needed to measure false alarms on real text, which the paper lacks.
  2. Jury: 3 LLMs from different families via OpenRouter label each sentence faithful, unfaithful or borderline, and mark the error span.
  3. Two native annotators label all jury-unfaithful items and a random 25-30% of jury-faithful ones, blind to the jury. Report Cohen's kappa (3-way and binary, following SummEdits), jury-vs-human precision and recall (following TrueTeacher), and a Wilson CI on every rate.
- **Sample-size arithmetic** (my calculation, not from a source): at n=265, a 9.1% recall has a 95% CI of about ±3.5 points. A paired McNemar test detecting a move from 9% to 25% recall on the same items needs well under 200 items. So about 250 human-confirmed real errors plus about 150 real faithful sentences is enough for a headline claim.
- Use the human-confirmed set **only for testing and checkpoint selection, never for training**, since Goyal & Durrett show synthetic validation misleads checkpoint choice. To use real errors in training, do leave-one-summarizer-out splits, since their human-trained XSum models did not transfer across datasets (55.9).

### Gaps
- I found no published native-Hebrew factuality annotation study with agreement statistics to use as a direct precedent.
- Per-item annotation cost for Hebrew annotators is not available from these sources.

## Q4. Sentence-level vs document-level scoring

### Takeaway
SummaC shows that scoring at sentence granularity on the *summary* side helps (MNLI zero-shot: 56.4 full/full → 70.3 sentence/sentence, 71.2 for two-sentence premises). But the paper's own data show that splitting the *premise* side hurts multi-source claims. The right design for MorphEvalHeb is asymmetric: the full article as premise, one summary sentence as hypothesis, and an aggregate that lets one sentence decide.

### Cited Findings
- **SummaC granularity ablation** (balanced accuracy, premise/hypothesis):
  - MNLI zero-shot: Full/Full 56.4 → Sentence/Sentence 70.3; Two-sentence/Sentence 71.2; Paragraph/Sentence 65.2.
  - With MNLI+VitC, the spread is small: Full/Full 72.1, Sentence/Sentence 72.1 (ZS) and 74.4 (Conv), Two-sentence/Sentence 74.7 (Conv).
  - So the benefit of sentence granularity depends on the NLI model's training. — [SummaC, Laban et al. TACL 2022](https://arxiv.org/html/2111.09525)
- **SummaC aggregation** (zero-shot): max over document sentences with mean over summary sentences gives 72.1. Max-doc with *min* over summary sentences gives 68.8, and with max 69.1. Mean over summary sentences was chosen; the paper does not stratify by error count. — [SummaC](https://arxiv.org/html/2111.09525)
- **MiniCheck** checks each claim sentence on its own. Splitting further into atomic facts gave no consistent benefit (73.3 vs 74.7) at 2-4x the cost. — [MiniCheck](https://arxiv.org/html/2404.10774)
- **The paper's own data.** At 80% recall, SummaC-ZS flags 81% of faithful multi-source sentences against 43% of single-source ones. Restricting MorphEvalHeb to the top-3 retrieved sentences raises its multi-source false alarms to 42%, and an NLI retriever ranks a true source first for only 35% of corrupted claims. — `paper/overleaf/latex/acl_latex.tex`, Analysis

### Inferences
- **The cheapest experiment (hours on MPS, no training):** score each summary sentence against the *full article* with the existing binary verifier (and the Setup-2 multilabel detector). Aggregate with min P(faithful), soft-min (log-sum-exp of unfaithful logits at temperature τ) and mean. Report single-edit recall at 5% FPR, multi-error recall and AUC, stratified by summary length.
  - Mechanism: a single edit in a 6-sentence summary is diluted across the whole input in the current [CLS] decision. Scoring one sentence at a time puts the edited sentence alone in the hypothesis. This tests the appendix's "one shared direction" diagnosis directly.
  - Risk: min-aggregation raises false alarms with summary length, and SummaC's min was worse than mean on mixed data. Tune τ on validation and report length-stratified FPR.
  - Training mismatch: the binary verifier never saw single-sentence hypotheses. The multilabel detector (Setup 2) was trained that way, so it is the natural first test.
- Keep the full article as premise: the paper already shows that premise chunking costs about 38 points of false alarms on multi-source claims, consistent with FactCG's multi-hop finding.

### Gaps
- No source reports single-edit recall under sentence-level vs document-level aggregation. The direction and size of the effect for MorphEvalHeb is an empirical question.

## Q5. Ranked experiment menu with publishable headlines

### Takeaway
Run E1 (sentence-level re-scoring, no training) first, since it may move the 12% at no cost. Then E2 and E3, which share one retraining run on the RTX 6000 Ada. E4 (human-validated real test set) is what makes any claim about real errors credible. E5 (TrueTeacher-He) is the most evidence-backed fix for the 9.1% but the most expensive.

### Cited Findings
- The effect-size anchors used below:
  - SummaC Full/Full → Sentence/Sentence: +13.9 points with a weak NLI model, about 0 to +2 with a strong one. — [SummaC](https://arxiv.org/html/2111.09525)
  - Sentence-level → arc-level supervision: +13.1 balanced accuracy on real errors. — [Goyal & Durrett](https://aclanthology.org/2021.naacl-main.114.pdf)
  - Adding LLM-labeled real summaries: +5.1 to +7.1 ROC-AUC, and +3.9 average in multilingual (mFACE). — [TrueTeacher](https://arxiv.org/html/2305.11171v3)
  - Small hard synthetic sets (about 14K): +14.8 balanced accuracy over no synthetic data. — [MiniCheck](https://arxiv.org/html/2404.10774)
  - Single- vs multi-edit gap in the literature: 59.2 vs 74.1. — [SummEdits](https://arxiv.org/html/2305.14540)

### Inferences
Ranked menu. Effects are my projections from the anchors above, not results.

| # | Experiment | Data / size | Change | Metric | Expected effect | Cost | Main risk | Headline if it works |
|---|---|---|---|---|---|---|---|---|
| E1 | Sentence-level re-scoring | Existing 140 single-edit pairs, multi-error set, 265 real errors | Full article vs each summary sentence; aggregate by min, soft-min or mean; binary verifier and Setup-2 detector | Single-edit recall @5% FPR; AUC; FPR by length | Moderate gain on single edits, likely some FPR rise on long summaries | Hours on MPS, no training | FPR inflation; binary verifier never trained on single sentences | "Scoring sentence by sentence raises single-error detection from 12% to X% at the same false-alarm rate, without retraining" |
| E2 | Hard single-edit mining plus ρ-distribution change (adds to round-2 MorphPair) | Single-edit variants of the train summaries (T per summary, already enumerated); keep those the current verifier misses; aim for about 30-50% single-edit negatives | 2x2 design: {fixed ρ=0.9, mixed ρ} × {CE, CE+margin}; 3 seeds | Single-edit recall @5% FPR (headline); overall AUC; leave-one-family-out | Large gain on synthetic single edits; must hold AUC ≥0.98 | About 1 GPU-day per arm × 12 runs | Learns injector artifacts; gains may not reach real errors (Goyal & Durrett) | "From 12% to X% single-error recall with AUC unchanged; mixed corruption rate, not the loss, explains most of the gain" (or the reverse) |
| E3 | Arc/span supervision (DAE-style) | Gold edit spans plus `dictabert-joint` arcs for every negative, free | Add a token or arc BCE head with noisy-OR pooling (DAE-Weak objective) next to the CLS loss | Same as E2, plus top-1 edit localization | DAE's +5 to +13 points on real errors is the precedent | Shares the E2 runs (one extra arm) | Span head improves localization but not the decision | "Supervising where the error is, not only whether, turns encoded-but-unused morphology into decisions" (redo the appendix probes after training) |
| E4 | Human-validated native-Hebrew real-error test set | About 250 real errors plus about 150 real faithful sentences; 3-LLM jury; 2 native annotators | None (evaluation asset) | Cohen's kappa (3-way and binary), jury precision and recall vs humans, Wilson CIs | Target kappa ≥0.7 (SummEdits 0.82, SummExecEdit 0.76) | About 1-2 weeks of annotator time plus small API cost | Low agreement on subtle morphology; borderline items | "The first human-validated set of real errors in Hebrew LLM summaries; all metrics recall ≤X% on it" |
| E5 | TrueTeacher-He | 4-6 Hebrew-capable summarizers × about 300 MAFAT articles × 2-3 samples; sentence-level jury labels; keep unanimous only; about 10-30K sentence pairs | Add to the training mix (optionally weighted); select checkpoints on E4 dev split only | Real-error recall @5% FPR on E4 (headline); Injected AUC | TrueTeacher +5 to +7 AUC suggests real gains; out-of-domain robustness is its strongest result | OpenRouter generation plus jury labels (moderate); 1-2 GPU-days | Jury errors (42% FP precedent); summarizer overlap with the test set | "Training on LLM-labeled real Hebrew summaries lifts real-error recall from 9.1% to X%" |
| E6 | Cross-sentence-copy negatives | For each gold summary, swap words for POS- and morphology-compatible words from other article sentences; about 5-10K | Add as a negative family to E2's best arm | Real-error recall on E4; per-family results | Targets one documented real failure mode (battery) | Cheap | Easily detectable if replacements are ungrammatical, so filter with an LM | Supporting result, not a headline |

- **Ordering logic.** E1 is free and directly tests the mechanism. E2 and E3 share one batch of retraining runs. E4 is a prerequisite for claiming that any change closes the *real* gap. E5 costs the most and should run after E4 exists, so its checkpoints are chosen on real data.
- **Guard rails for all arms:**
  - Report every rate with article-grouped bootstrap CIs.
  - Present per-family results unordered, with no severity ranking (project rule).
  - Always report Injected AUC alongside, so single-error gains are not bought with overall accuracy.

### Gaps
- None of the expected effects is measured on Hebrew. The anchors come from English XSum/CNN-DM and LLM-AggreFact.
- I could not verify any published result showing that hard-negative mining or a varied corruption rate specifically improves *single-edit* recall. E2's mechanism is inferred from MiniCheck and FactCG filtering, not demonstrated.
