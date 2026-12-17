# New metric formulations reusing the MorphEvalHeb verifier: graph, correlation/distribution, information-theoretic, hybrid, and meta-evaluation

Notation used throughout: A = article, S = summary, s_i = summary sentence i (i = 1..m), a_j = article sentence j (j = 1..n), f(X, Y) = MorphEvalHeb P(faithful) for premise X and hypothesis Y (363M NeoDictaBERT, CLS), q_k(A, S) = multi-label head probability for error family k (k = 1..20), ℓ(·) = logit. All formulas are the researcher's own proposals unless a source is attached. Equal-severity rule: no formula below uses per-family or per-feature weights; every mismatch type costs the same.

Overlap with round 1 (reports/Novel research leads for MorphEvalHeb.md), flagged per lead:
- DUPLICATE of round 1: counterfactual margin f(A,S) − max_k f(A,S′_k); rank of S among its morphological neighbours; worst-claim aggregation (mean/min/noisy-OR/soft-min/MIL); EvidenceGap f(A,c) − f(A∖E,c); AFC unweighted agreement-mismatch count; "any-family" score P(faithful)·(1 − max_k P(family_k)); conformal "certified faithful"; FactBLiMP-He generator preference.
- NEW here: verifier-cost unbalanced OT (G2), morphology-attributed graph edit alignment (G1), bipartite claim-evidence graph aggregator (G3, partly generalizes round-1 MIL), paraphrase-normalized margin Z-score and paraphrase-smoothed score (C1), multi-view chunking consistency (C2), head-disagreement as selective-prediction signal (C3, builds on round-1 any-family), system-level distribution tests (C4), domain-conditional verifier PMI (I1, sibling of EvidenceGap), morpheme-contrastive CPMI with DictaLM (I2), evidence-entropy / transport-plan entropy (I3), symbolic-proposed single repair (H2, cheap variant of round-1 margin), equal-weight product-of-experts with abstention gate (H1).

## Graph-based metrics: what exists and what is open

### Takeaway
Graph factuality work for summaries is either AMR-based with a learned graph encoder (FactGraph, 2022), dependency-arc entailment (DAE, 2020), or LLM-extracted entity-relation triples (GraphEval 2024, GraphCheck 2025, HalluGraph 2025, GraphEval+ 2025); none puts morphological features on nodes, none is for Hebrew, and no source was found that uses a trained verifier as the cost function of an optimal-transport alignment between summary and article units. The one 2026 OT-for-summarization paper uses attention geometry and explicitly fails on "content misuse" errors, which is exactly the morphological error type, so OT must be driven by verifier scores, not attention.

### Cited Findings
- DAE scores each dependency arc of a generated sentence for entailment against the input, localizing errors at arc level — [Goyal & Durrett 2020](https://aclanthology.org/2020.findings-emnlp.322); a later benchmark study describes DAE as scoring each arc independently against the article — [Tang et al. 2022](https://arxiv.org/pdf/2205.12854).
- FactGraph encodes document and summary AMR graphs with a structure-aware-adapter graph encoder plus a text encoder; reports up to 15% improvement over prior approaches on factuality benchmarks and better sub-sentence error detection; uses SPRING to parse AMR; argues arc-level methods do not consider the full graph at once — [FactGraph, NAACL 2022](https://aclanthology.org/2022.naacl-main.236); [arXiv](https://arxiv.org/pdf/2204.06508). (No Hebrew AMR parser was found; this blocks direct reuse.)
- GraphEval (Sansford et al. 2024) builds a knowledge graph from the LLM output, then runs an NLI model per triple against the context; claims better localization of where a hallucination occurs; GraphCorrect extends it to correction — [arXiv 2407.10793](https://arxiv.org/abs/2407.10793); published at CEUR Vol-3894 — [CEUR](https://ceur-ws.org/Vol-3894/paper5.pdf). A different paper also named GraphEval (2404.00942) evaluates LLM factuality against DBpedia and is not about summaries — [arXiv 2404.00942](https://arxiv.org/html/2404.00942v1).
- GraphCheck (Feb 2025 preprint): LLM extracts (source, relation, target) triples from both document and claim; a trainable GNN with sum READOUT embeds each graph; a projector feeds both graph embeddings into a frozen Llama3.3-70B / Qwen2.5-72B. Training: ~14K synthetic samples from the MiniCheck training set. Seven-benchmark balanced-accuracy average: GraphCheck-Llama3.3-70B 71.1, MiniCheck 68.1, GraphEval 65.1, base Llama3.3-70B 65.3, Claude-3.5-Sonnet 73.6, o1 72.9. Medical subset: 78.2 vs MiniCheck 70.1. The paper is internally inconsistent about which LLM extracted triples (Claude-3.5-Sonnet vs Qwen2.5-7B) and its abstract's "6.1%" does not match the table — [GraphCheck](https://arxiv.org/html/2502.16514v1).
- HalluGraph (Dec 2025, legal RAG) aligns knowledge graphs of context, query and response with two bounded scores: Entity Grounding (response entities present in source) and Relation Preservation (asserted relations backed by context); triples from spaCy NER plus an 8B instruction model; argues a response graph contained in the source graph is grounded — [HalluGraph](https://arxiv.org/abs/2512.01659) (search snippet; full text not read).
- GraphEval+ / "Graphing the Truth" (Dec 2025) builds entity-relation graphs for source and output, evaluated on SummEval, with visualization — [arXiv 2512.00663](https://arxiv.org/html/2512.00663v1) (snippet only). KEA Explain compares output and reference KGs with graph kernels — [arXiv 2507.03847](https://arxiv.org/html/2507.03847v2) (snippet only); its authors note triple-level alignment (FactAlign) ignores wider graph context.
- Claim-evidence GNNs for fact verification exist outside summarization: GEAR (2019) fully connected evidence graph — [GEAR](https://arxiv.org/pdf/1908.01843); CO-GAT adds node masking to limit noisy propagation, 73.59 FEVER score — [arXiv 2405.10481](https://arxiv.org/pdf/2405.10481); a 2025 framework verifies LLM-decomposed triplets in a guided order — [arXiv 2503.07282](https://arxiv.org/abs/2503.07282v1); a 2026 Findings-EMNLP dual-branch GNN learns language-agnostic evidence representations (GraDuLaEval) — [ACL Anthology](https://aclanthology.org/2026.findings-emnlp.1555.pdf) (snippet only).
- Optimal transport: Layer-resolved OT (June 2026, accepted to a Mechanistic Interpretability Workshop) applies Wasserstein-to-uniform and Wasserstein-to-data on cross-attention distributions. On Fairseq DE-EN NMT hallucinations it reaches AUROC 0.946 (layer 2), but on AggreFact (N = 1,116) the unsupervised OT detector gets 57.2/57.6 balanced accuracy on CNN/XSum vs supervised MiniCheck-Flan-T5-L 69.9/74.3. The authors argue the gap is principled: "unfaithful summaries can attend correctly to source tokens while misrepresenting their content, a failure mode invisible to concentration-based OT metrics by construction" — [arXiv 2606.13216](https://arxiv.org/pdf/2606.13216) (full text read).
- Other OT text metrics are similarity, not factuality: MoverScore / Sentence Mover's Similarity (Word Mover's Distance) and BaryScore (Wasserstein barycenters of contextual embeddings) — [search summary listing arXiv 2108.12463 / 2204.10086](https://arxiv.org/pdf/2108.12463v1). RadOT-Eval (2026) uses entropy-regularized OT to align clinical evidence units between reference and generated radiology reports — [arXiv 2606.08769](https://arxiv.org/pdf/2606.08769) (snippet only).
- Fused sentences: InFusE grows a variable-size premise per summary sentence greedily (add top-ranked document sentence by bidirectional NLI entailment until the neutral probability stops decreasing), then mean-pools; InFusE_sub splits sentences and takes the min. ROC-AUC averaged over DiverSumm: InFusE 65.84, InFusE_sub 66.05, SummaC-ZS 63.78, SummaC-Conv 60.54 — [InFusE, arXiv 2402.17630](https://ar5iv.labs.arxiv.org/html/2402.17630) (venue not confirmed in the fetched page). SummaC takes max over document sentences, then averages over summary sentences — [SummaC](https://arxiv.org/pdf/2111.09525).

### Inferences
Lead G2 — Verifier-cost unbalanced optimal transport (VOT). NEW.
- Formula. Cost C_ij = 1 − f(a_j, s_i) (or −log f). Summary mass μ_i = 1/m (uniform: equal severity per sentence); article mass ν_j = 1/n or proportional to reranker relevance. Solve unbalanced entropic OT: π* = argmin_π ⟨C, π⟩ − ε H(π) + τ·KL(π1 ‖ μ) + τ′·KL(πᵀ1 ‖ ν), with τ′ small (article mass may be destroyed, since summaries omit content) and τ large (summary mass must be explained). Score VOT(A,S) = 1 − [⟨C, π*⟩ + τ·KL(π*1 ‖ μ)] normalized to [0,1]; per-sentence unexplained mass u_i = μ_i − (π*1)_i localizes the unsupported sentence. Second-pass "OT-then-verify": premise P_i = concat of article sentences with π*_ij > θ (ordered by article position), score f(P_i, s_i), aggregate with round-1 worst-claim aggregator. This handles the 56% fusion rate: SummaC's max assumes one premise sentence; OT splits a sentence's mass across several.
- Why it beats InFusE conceptually: InFusE is greedy and per-sentence; OT is global, so two summary sentences cannot both "use" the same single article sentence to explain contradictory facts (a capacity constraint via ν), which is a new inductive bias. Ablate τ′ to test whether the capacity constraint matters.
- Closest prior: InFusE (greedy variable premise), SummaC (max-mean), MoverScore/SMS (embedding cost), Layer-resolved OT (attention cost, fails on content misuse). Novelty verdict: high for "trained verifier as OT ground cost"; not found in searches.
- Validation: 4,024-pair benchmark; AUC, BA, TPR@5%FPR stratified by error count (1/2/3+) and by fusion (sentences with ≥2 aligned article sentences vs 1); baselines whole-summary f(A,S), SummaC-style max-mean with f, InFusE-style greedy with f. Localization: u_i argmax vs gold injected sentence (hit@1). Evidence: π* support vs gold pre-edit source sentence(s) (set-F1).
- Effort: m×n verifier calls per pair; prune to top-k=5 article sentences per summary sentence with the existing reranker; POT library (ot.unbalanced.sinkhorn_unbalanced). ~1-2 weeks. Risk: sentence-pair inputs are a distribution shift for a whole-document verifier (same caveat as round 1); a short-premise f may be poorly calibrated, so calibrate f on pairs from gold pre-edit alignments first. Risk 2: OT is still alignment; if the morphological edit leaves lemma overlap intact, the cost may stay low, so the OT-then-verify second pass is required.

Lead G1 — Morphology-attributed graph alignment (MAGA). PARTLY NEW (extends round-1 AFC from token mismatch counts to structure).
- Graph: for each sentence, DictaBERT-joint gives nodes v = (lemma, POS, gender, number, person, tense, binyan, definiteness, construct-state flag) and dependency edges (head, label). Entities from NER become node attributes; DictaBERT-seg prefixes (ו/ש/ה/ב/כ/ל/מ) become edge attributes or separate function nodes.
- Alignment: node match M ⊆ V_S × V_A restricted to equal lemma (or verifier-scored lemma synonyms), chosen inside the article sentences selected by G2's π*. Cost: GED(G_S, G_A | M) = Σ_{v∈V_S} [1(v unmatched)] + Σ_{(v,u)∈M} Σ_{φ∈Φ} 1(φ(v) ≠ φ(u) ∧ both defined) + Σ_{(v→w,r)∈E_S} 1(no (M(v)→M(w), r) ∈ E_A). Every feature, node and edge mismatch costs 1 (equal severity). Score MAGA = 1 − GED / (|V_S| + |V_S||Φ| + |E_S|). Arc-level variant: for each summary arc, an arc is "attributed-entailed" if its aligned article arc exists with identical features on both endpoints — this is DAE with morphology replacing the learned arc classifier.
- The structural gain over AFC: agreement errors manifest as a feature mismatch between a head and its dependent (subject-verb gender), and as a role swap (who did what to whom: edge reversal), which a bag-of-features count misses.
- Hybrid use: report MAGA alone, and as a node/edge scorer feeding G3.
- Closest prior: DAE (arc entailment, English, learned), FactGraph (AMR, learned), HalluGraph (entity grounding + relation preservation, LLM triples). Novelty: morphological attributes on nodes for factuality; Hebrew; parser-based not LLM-based. Not found in searches.
- Validation: same strata; plus per-family detection rate table (unordered); test MAGA alone vs f alone vs combination at single-error stratum; and on the 265 real errors. Key diagnostic: MAGA should catch gender/number/binyan injections that the verifier misses (complementarity: McNemar on the single-error stratum).
- Effort: 1-2 weeks; graph edit is cheap with a fixed lemma alignment (no NP-hard GED needed). Risks: parser errors on unvocalized text create false alarms (estimate with the parser on faithful summaries: FPR of MAGA on gold-faithful pairs); paraphrase changes structure legitimately (passive/active, binyan alternation with same meaning), so MAGA alone will have high FPR and should be used as a gated expert, not a standalone metric.

Lead G3 — Bipartite claim-evidence graph aggregator. PARTLY DUPLICATE (graph generalization of round-1 MIL aggregator).
- Graph: summary-sentence nodes s_i, article-sentence nodes a_j, edges with features x_ij = [ℓ f(a_j, s_i), π*_ij from G2, lemma-overlap, MAGA mismatch count, positional distance]; node features: CLS embedding of the verifier for s_i in context. A 2-layer GAT, summary-level readout by soft-min over s_i nodes (not mean, per round 1), trained on the benchmark train split with BCE.
- Closest prior: GraphCheck (GNN graph embeddings into a frozen 70B LLM, 71.1 BA), GEAR, CO-GAT. Novelty: moderate; the new part is a small GNN whose edges are verifier scores and morphological mismatches (neuro-symbolic edges), at 363M-encoder cost instead of 70B.
- Validation: article-grouped CV, compare to round-1 MIL aggregator at equal parameters; report cost (ms/pair) beside GraphCheck-style LLM baselines.
- Effort 2-3 weeks. Risk: overfits injected-error artifacts; must be tested on the 265 real errors and on held-out families (leave-one-family-out).

### Gaps
- No Hebrew AMR or Hebrew OpenIE/triple extractor was found; FactGraph/GraphEval-style pipelines would depend on an LLM extractor for Hebrew, whose accuracy was not researched.
- No paper was found that uses a trained NLI/verifier as the ground cost of OT for summary factuality; absence is based on ~3 searches and should be rechecked on ACL Anthology ("optimal transport" + "entailment" + "summarization").
- HalluGraph, GraphEval+, KEA Explain and GraphDuLaEval numbers were not read (snippets only).
- No 2025-2026 dependency-arc factuality paper was found; DAE remains the latest arc-level method found.

## Correlation, distribution and stability metrics

### Takeaway
Paraphrase/perturbation work in 2024-2026 is framed as stress-testing metrics (scores change under meaning-preserving edits), not as turning that instability into a metric or confidence signal. Using the paraphrase distribution to normalize the round-1 counterfactual margin, and using multi-view and multi-head disagreement as abstention signals, are open.

### Cited Findings
- A Nov 2025 stress test applies seven factuality-preserving perturbations (paraphrasing, simplification, synonym replacement, etc.) to long-document summaries; short-form metrics produce inconsistent scores for semantically equivalent summaries and no metric consistently maintains factual alignment under long context — [arXiv 2511.07689](https://arxiv.org/html/2511.07689v1). Round 1 flagged table/appendix inconsistencies in this paper.
- A stress test of factuality metrics (first version Nov 2024, revised Nov 2025) reports some metrics are more sensitive to benign, fact-preserving edits than to factual corrections — [arXiv 2411.16638](https://arxiv.org/abs/2411.16638v4) (search snippet).
- JudgeSense: hand-validated prompt-paraphrase pairs across factuality, coherence, relevance and preference; a consistency below 0.8 means the verdict flips on more than one in five items by rephrasing — [arXiv 2604.23478](https://arxiv.org/html/2604.23478) (search snippet; attribution of this URL to JudgeSense is from the search summary and unverified).
- "Shaking to Reveal" (2025) uses input perturbations and a contrastive distance to separate truthful from hallucinated answers — [arXiv 2506.02696](https://arxiv.org/html/2506.02696v1) (snippet only; QA setting).
- "The Gray Zone of Faithfulness" proposes an AUC-style ranking loss scoring how well a detector preserves the ordering of graded faithfulness labels — [arXiv 2510.21118](https://arxiv.org/pdf/2510.21118) (snippet only).
- FACTOR compares an LM's likelihood for a true statement vs its false alternatives (contrastive ranking) — cited via [robustness survey arXiv 2505.18658](https://arxiv.org/pdf/2505.18658).
- Chunking: SCALE conditions on large source chunks — [arXiv 2310.13189](https://arxiv.org/pdf/2310.13189); a 2024 study tested min/mean/max aggregation and positional bias of faithfulness in long-form summarization — [arXiv 2410.23609](https://arxiv.org/pdf/2410.23609) (snippet only); text-decomposition granularity for NLI factuality scoring was revisited in [arXiv 2211.16853](https://arxiv.org/pdf/2211.16853).
- Across six hallucination-metric families, four datasets and 37 models, significant inter-metric agreement appeared only on Begin WoW — [Mirage of Hallucination Detection, arXiv 2504.18114](https://arxiv.org/html/2504.18114v1) (snippet).

### Inferences
Lead C1 — Paraphrase-normalized counterfactual margin (Z-margin) and paraphrase-smoothed score. NEW composition on top of a round-1 DUPLICATE.
- Round-1 margin: M(S) = f(A,S) − max_k f(A,S′_k). Rank of S among S′_k is round 1 too — do not re-propose.
- New: draw K_p meaning-preserving paraphrases P_r of S (rule-based Hebrew: clause reorder, synonym substitution from lemma lists, prefix-preposition alternations that preserve meaning; or an LLM paraphraser filtered by back-NLI). Define σ_P(S) = std_r ℓ f(A,P_r) (logit space). Z(S) = [ℓ f(A,S) − max_k ℓ f(A,S′_k)] / (σ_P(S) + δ). Interpretation: the margin is only trusted when it exceeds the verifier's own paraphrase noise. Smoothed score: f̄(S) = (1/K_p) Σ_r f(A,P_r) — randomized smoothing for text; a certified-robustness flavour (smoothing is standard in vision; not found applied to factuality verifiers).
- Second statistic: Paraphrase-Perturbation Separation PPS(S) = P_{r,k}[ℓ f(A,P_r) > ℓ f(A,S′_k)] (an AUC computed within one summary's neighbourhood). Faithful S → PPS near 1; unfaithful S → the "repaired" neighbour S′ beats the paraphrases, PPS drops.
- Validation: does Z improve TPR@5%FPR on the single-error stratum over raw M? Also report the meta-metric the stress tests use (score change under benign edits) for f, f̄, M, Z, showing f̄ is more invariant (lower mean |Δ| on paraphrases) while keeping sensitivity on morphological edits — this turns the stress-test literature into a headline robustness table.
- Effort: 1 week if paraphrases are rule-based; cost K_p + K forward passes per summary. Risk: Hebrew paraphrase generation can introduce morphological errors itself (filter with MAGA/analyzer); LLM paraphrases leak style cues.

Lead C2 — Multi-view (chunking) self-consistency. NEW but modest.
- Views V = {full A; A with sentences shuffled; top-k evidence only (from G2/reranker); A with the k least relevant sentences removed; sliding windows if > 4,096 tokens}. Score min-view f_min = min_v f(v(A), S) and dispersion D = std_v ℓ f(v(A), S). Hypothesis: single subtle errors are "noticed" in short focused views (less dilution) and missed in the full view; f_min would then raise single-error recall. D doubles as an abstention signal.
- Closest prior: SCALE (chunks), SummaC, positional-bias study. Novelty: using view disagreement as a metric component; not found.
- Validation: per-view TPR@5%FPR at single-error stratum; risk-coverage curve (AURC) for abstaining on high-D items. Effort: days. Risk: shuffling breaks coreference and can create false alarms; focused views drop context needed for pronouns (relevant to the project's pronoun-reference pilot).

Lead C3 — Head disagreement as selective-prediction signal. Builds on round-1 any-family score (that score itself is DUPLICATE).
- d(A,S) = |(1 − f(A,S)) − max_k q_k(A,S)| (or the symmetric KL between Bernoulli(1−f) and Bernoulli(max_k q_k)). Use as triage: high d → route to expensive scorers (C1/G2/I2) or to abstention. Report AURC and "accuracy at 90% coverage". Novelty: moderate; disagreement-between-heads routing for factuality verifiers was not searched specifically (gap). Effort: hours, no new inference.

Lead C4 — System-level distribution metric. NEW for this project, low novelty overall.
- For generator g with summary set {S_g}, compare its score distribution F_g to the faithful-reference distribution F_0 (gold faithful summaries): energy distance or one-sided KS, or the stochastic-dominance probability P(X_g < X_0). Equivalent rank form: the Mann-Whitney U of g's scores vs faithful references. Use for ranking the 14 LLMs, reported with Kendall τ against human system rankings computed over realistic system pairs per [Deutsch et al.](https://arxiv.org/pdf/2204.10216).
- Risk: depends on the human real-error set (round 1) for any human system ranking.

### Gaps
- No source found that uses a verifier's paraphrase variance to normalize a contrastive margin, or randomized smoothing for factuality verifiers; based on few searches.
- No source found on agreement between a binary verifier head and an error-type head as a confidence signal (not specifically searched).
- 2411.16638, JudgeSense, Shaking-to-Reveal, Gray Zone were seen only as snippets.

## Information-theoretic metrics

### Takeaway
PMI in summarization is almost entirely a decoding intervention (CPMI 2022, PMI_DC 2024, Dynamic-PMI 2026); as an evaluation metric it appears in FFLM (probability change under prefixing, EMNLP 2023) and in dialogue (Nandwani et al. 2023). A morpheme-restricted contrastive PMI (observed inflection vs its feature-flipped alternative, with and without the article) and a domain-conditional verifier-PMI were not found.

### Cited Findings
- CPMI switches decoding to PMI between source and target token when conditional entropy is high; full PMI decoding drops ROUGE-L by 3.13%, conditional only 0.977%, while improving factuality — [van der Poel et al., EMNLP 2022](https://aclanthology.org/2022.emnlp-main.399); [arXiv 2210.13210](https://arxiv.org/pdf/2210.13210).
- PMI_DC (Findings NAACL 2024) conditions the unconditional term on the source domain, because CPMI still favours domain-frequent tokens (their example: "warning" in economy articles) — [Chae et al.](https://aclanthology.org/2024.findings-naacl.117); [arXiv 2404.09480](https://arxiv.org/html/2404.09480v1).
- Dynamic PMI contrastive decoding (Findings ACL 2026) builds background distributions via input transformations targeting context, syntax and semantics — [ACL Anthology 2026.findings-acl.1212](https://aclanthology.org/2026.findings-acl.1212.pdf) (snippet only).
- Nandwani et al. (EMNLP 2023) propose a faithfulness metric for document-grounded dialogue using (conditional) PMI between response and document, conditioned on dialogue history — [ACL Anthology 2023.emnlp-main.639](https://aclanthology.org/2023.emnlp-main.639) (snippet only).
- FFLM (Jia et al., EMNLP 2023): zero-shot with one foundation LM; combines Δprior_pY (summary prior-probability change when conditioned on source), Δprior_pX (source probability change when conditioned on summary) and Δcond_pY (summary probability with summary prefixed before source); weighted sum with weights in [0,1] summing to 1; log transform emphasises low-probability tokens — [FFLM](https://aclanthology.org/2023.emnlp-main.679); [arXiv 2310.11648](https://arxiv.org/html/2310.11648v2).
- Concentration/attention-entropy style signals fail when the model attends correctly but misuses content (57% BA on AggreFact) — [arXiv 2606.13216](https://arxiv.org/pdf/2606.13216).

### Inferences
Lead I2 — Morpheme-contrastive CPMI (MC-PMI) with DictaLM. NEW (adjacent to round-1 Lead H and FactBLiMP-He, which score generators/decision points, not summaries).
- For each morphology-bearing word w_t in S (DictaBERT-joint marks gender/number/person/binyan/tense/definiteness/prefix), generate its feature-flipped alternatives w′ ∈ Alt(w_t) (same lemma, one feature changed; equal-severity: all features, all alternatives treated alike). With LM p (DictaLM via HF transformers), word-level log-probs over all sub-tokens:
  Δ_t = [log p(w_t | A, s_<t) − max_{w′} log p(w′ | A, s_<t)] − [log p(w_t | s_<t) − max_{w′} log p(w′ | s_<t)].
  The first bracket is source-conditioned preference for the observed form; the second is the prior (grammar/frequency) preference. Δ_t < 0 means the article pushes toward an alternative form → likely morphological factual error at t. Summary score MC-PMI(S) = min_t Δ_t (worst morpheme, consistent with round-1 conjunctive aggregation), localization = argmin_t.
- Why the contrast matters: plain log p(w_t | A, ·) is confounded by morphology frequency (the frequency-prior diagnosis from the causal-tracing pilot); subtracting the unconditional preference is the PMI_DC logic applied at the paradigm level.
- Validation: AUC and TPR@5%FPR on the single-error stratum; localization hit@1 vs gold edited word; complementarity with f (McNemar; and logistic combination of ℓ f and MC-PMI with one shared weight). Compare to FFLM implemented with DictaLM as baseline.
- Effort: 1-2 weeks; 2·(1+|Alt|) LM passes per morphology-bearing token, batchable since contexts are shared (compute next-word distribution once per prefix with and without A; alternatives only change the scored word). Risks: alternatives can be ambiguous on unvocalized text (same spelling, different analysis) — drop homographs; article length vs DictaLM context; LM may prefer the source surface form for copy reasons (copy bias is fine here since it is what we want, but it fails on legitimate paraphrase with different inflection, e.g., reported speech changing person).

Lead I1 — Domain-conditional verifier PMI (V-PMI_DC). PARTIAL DUPLICATE of round-1 EvidenceGap.
- V-PMI_DC(S) = ℓ f(A, S) − E_{A′∼D(A)} ℓ f(A′, S), with A′ drawn from same-topic, different-event articles in the corpus (nearest neighbours by embedding, excluding A). EvidenceGap masks evidence within A; V-PMI_DC instead measures how much of the verifier's acceptance is explained by topical plausibility. Sentence-level version ranks unsupported-but-plausible sentences. Effort: days. Risk: summaries contain named entities that make f(A′,S) trivially low; the signal may collapse to entity overlap. Use it as a diagnostic (prior-driven acceptance) more than a headline metric.

Lead I3 — Evidence entropy / transport-plan entropy. NEW, low-moderate expected value.
- e_ij = softmax_j(ℓ f(a_j, s_i)/T); H_i = −Σ_j e_ij log e_ij; or plan-row entropy H(π*_i·/μ_i) from G2. Pair (max_j f(a_j,s_i), H_i) defines four regimes: confident single support, fused support (high H, high joint OT-then-verify score), unsupported (high H, low scores), contradicted (low H, low score). Use H as a feature for routing fused sentences to the multi-premise pass, not as a standalone detector, because the OT-attention paper shows concentration-type signals miss content misuse.

### Gaps
- No 2025-2026 paper found that uses PMI as a summary-level detection metric (searches returned decoding papers); the claim "metric-side PMI is open beyond FFLM/Nandwani" rests on 2 searches.
- InfoLM was not re-fetched; no evidence found about its use for factuality.
- Hebrew DictaLM context length vs article length was not checked.

## Hybrid neuro-symbolic combinations without severity weights

### Takeaway
The literature found combines graph and LLM signals by learned projection (GraphCheck) or by NLI per triple (GraphEval); no equal-weight product-of-experts of a neural verifier with symbolic morphological checks was found. Under the equal-severity rule, the defensible designs share a single weight across all symbolic checks, or use the symbolic layer only to propose candidate repairs that the verifier then judges.

### Cited Findings
- GraphCheck fuses GNN graph embeddings with LLM text embeddings via a trained projector, improving over the base LLM by 5.8 BA points (Llama3.3-70B) — [GraphCheck](https://arxiv.org/html/2502.16514v1).
- GraphEval passes each extracted triple to an NLI model and flags hallucination if any triple is not entailed (structured symbolic decomposition + neural scorer) — [GraphEval](https://arxiv.org/abs/2407.10793).
- HalluGraph's two scores (entity grounding, relation preservation) are bounded symbolic quantities offered as auditable — [HalluGraph](https://arxiv.org/abs/2512.01659) (snippet).

### Inferences
Lead H1 — Equal-weight product-of-experts with abstention gate. NEW composition; low-moderate novelty.
- log Score(A,S) = log f(A,S) + λ · Σ_{c∈C} log(1 − ĝ_c(A,S)), where C = {MAGA feature mismatch, MAGA arc mismatch, MC-PMI < 0, any-family head > τ}, ĝ_c are calibrated (isotonic) probabilities, and a single λ shared by all experts is tuned on dev (equal severity; no per-family weights). Gate: apply the symbolic experts only when f is in the uncertain band [τ_lo, τ_hi] or C3 disagreement is high, which limits the parser false alarms of G1.
- Validation: compare ungated vs gated vs λ=0; report FPR on gold-faithful summaries per length bin.

Lead H2 — Symbolic-proposed single repair (cheap counterfactual). Efficiency variant of round-1 margin (mark as PARTIAL DUPLICATE).
- For each MAGA-flagged site t, the analyzer proposes the article-consistent form w*_t (agree with the aligned article node's features). R(S) = max_t [f(A, S[w_t→w*_t]) − f(A,S)]. Flag if R > δ. Cost: one verifier pass per flagged site instead of K perturbations everywhere; the repair also names the family and span. Validation: same as round-1 margin plus compute (passes per summary) as a second axis.

### Gaps
- Product-of-experts / neuro-symbolic factuality combinations from 2024-2026 were not specifically searched beyond GraphCheck/GraphEval.

## Meta-evaluation: what convinces reviewers in 2025-2026

### Takeaway
Reviewers now expect (1) per-dataset balanced accuracy on LLM-AggreFact-style suites with costs, (2) stress tests showing invariance to meaning-preserving edits and sensitivity to errors, (3) explicit mean-vs-min aggregation analysis against human labels (Averaging Bias), and (4) system-level correlation computed carefully (Kendall τ over realistic system pairs), plus acknowledgement that news-only meta-evaluation is a limitation.

### Cited Findings
- Averaging Bias (2026): mean aggregation tracked human global labels at least as well as min; the mean beat the min for all five judges on AggreFact-Other and HaluEval; simulated labelers show small mean-min gaps can hide biased labels; averaging rule = faithful if ≥ half of sentences faithful — [arXiv 2608.00205](https://arxiv.org/pdf/2608.00205) (search summary). Note: round 1 summarized the same paper as "up to 40% of human-faithful summaries in one AggreFact split were suspicious"; both readings are consistent (humans average; the paper argues this is a bias), but they pull in opposite directions for metric design — a min-aggregated metric will look *worse* against averaging human labels. Validate against both mean- and min-aggregated human labels.
- A position paper notes most summarization metrics are meta-evaluated on news data and describes the system-level protocol (average per system, then correlate) — [arXiv 2409.19507](https://arxiv.org/html/2409.19507v1).
- System-level correlations should use a Kendall τ variant over realistic system pairs — [Deutsch et al., arXiv 2204.10216](https://arxiv.org/pdf/2204.10216).
- A Findings-ACL 2025 benchmark of factual-consistency evaluators asks whether summary-level annotations improve sentence-level detection and reports high correlation between sentence-level and summary-level detection performance — [ACL Anthology 2025.findings-acl.648](https://preview.aclanthology.org/display_plenaries/2025.findings-acl.648.pdf) (snippet only).
- Evaluators were inconsistent with each other and often misestimated system-level performance — [Verify with Caution, arXiv 2501.14883](https://arxiv.org/abs/2501.14883v2) (abstract snippet; already cited in round 1 for strict attribution).
- Low inter-metric agreement across hallucination detectors — [arXiv 2504.18114](https://arxiv.org/html/2504.18114v1).
- Stress-test protocols: seven fact-preserving perturbations — [arXiv 2511.07689](https://arxiv.org/html/2511.07689v1); benign vs factual edits — [arXiv 2411.16638](https://arxiv.org/abs/2411.16638v4).
- Cost framing: GraphCheck needs a frozen 70B LLM plus LLM triple extraction; InFusE needs all document×summary NLI pairs in both directions — [GraphCheck](https://arxiv.org/html/2502.16514v1); [InFusE](https://ar5iv.labs.arxiv.org/html/2402.17630).

### Inferences
- Proposed meta-evaluation package for every new metric above (same table for all, so comparisons are fair):
  1. Benchmark: AUC, BA, TPR@5%FPR, stratified by error count (single-error as headline) and fusion; article-grouped bootstrap CIs; paired DeLong/McNemar vs f(A,S).
  2. Real errors: the 265 real errors and the planned human set, with both mean- and min-aggregated document labels (Averaging Bias).
  3. Invariance/sensitivity table: mean |Δscore| under K fact-preserving Hebrew paraphrases vs mean Δ under each error family (unordered); a "sensitivity-to-invariance ratio".
  4. Localization: hit@1 of argmin unit vs gold edit; evidence set-F1 vs gold pre-edit sentences (free from the injector).
  5. System level: Kendall τ over system pairs for the 14 generators, once human labels exist.
  6. Complementarity: McNemar and error-overlap Venn vs f, to show the metric catches different errors (more convincing than a 1-point AUC gain).
  7. Cost: verifier/LM passes and ms per pair, beside a GraphCheck-style or LLM-judge baseline.
  8. Leakage guard: leave-one-family-out for any trained aggregator (G3, H1's λ).
- Priority for the current paper (inference-only, reuses existing checkpoint): G2 (VOT + OT-then-verify, directly addresses 56% fusion) and C1 Z-margin (one extra normalization on top of round-1 margin, plus the invariance table). Thesis: G1 MAGA, I2 MC-PMI, H1/H2. Low priority: G3 (crowded GNN method, overfitting risk), C4 (needs human set), I3 (diagnostic only).

### Gaps
- LLM-AggreFact leaderboard current numbers (2026) were not fetched.
- The Findings-ACL 2025 "A Tale of Evaluating Factual Consistency" paper was not read beyond the snippet; its exact title and numbers are unverified.
- No Hebrew paraphrase resource for stress testing was searched.
