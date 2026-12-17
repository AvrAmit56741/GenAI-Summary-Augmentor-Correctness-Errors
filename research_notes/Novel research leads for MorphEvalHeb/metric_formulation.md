# Novel metric formulations on top of the MorphEvalHeb verifier

Scope: turning the existing NeoDictaBERT verifier (P(faithful | article, summary)), the 20-family error detector and the claim-to-claim typer into a scoring formula. Work from before 2024 is marked [background]. Notation: A = article, S = summary, c_1..c_n = summary claims (or sentences), a_1..a_m = article chunks or sentences, f(x, y) = verifier P(faithful) with premise x and hypothesis y.

Overall verdict on crowdedness:
- **Crowded (English):** claim decomposition followed by NLI scoring and mean aggregation (FActScore, FENICE, VeriScore, AlignScore, MiniCheck).
- **Medium:** graph-of-triples checking (GraphEval), and invariance/stress testing of metrics.
- **Open:** morphology-feature sub-scores, error-family-weighted or typed multi-dimensional scores for a morphologically rich language, MIL-trained aggregation for "single subtle error" sensitivity, and conformal guarantees for summary-level metric decisions in a non-English language.

## 1. Claim-level aggregation (decompose, score, aggregate)

### Takeaway
The dominant 2023-2025 recipe is "max over source units, then mean over summary units". Mean dilutes a single error, which is exactly MorphEvalHeb's weakness at 12% TPR at 5% FPR. Decomposing summaries into atomic claims gives mixed gains for strong verifiers. The open contribution is therefore not decomposition itself but (a) an aggregator that is sensitive to the worst claim and learned from summary-level labels, and (b) evidence retrieval that spans several article sentences, which helps the 56% of synthesis sentences.

### Cited Findings
- **SummaC [background]:**
  - SummaC-ZS scores each summary sentence by its max entailment over document sentences, then averages over summary sentences — [SummaC, TACL 2022](https://arxiv.org/pdf/2111.09525).
  - SummaC-Conv replaces the max with a histogram of each sentence's entailment scores, passed through a learned 1-D convolution trained end-to-end, and then averages — [SummaC](https://aclanthology.org/2022.tacl-1.10.pdf).
- **AlignScore [background]:** It splits the context into chunks of about 350 tokens at sentence boundaries, takes the max over chunks for each claim sentence, and averages over claim sentences ("mean of max") — [AlignScore, ACL 2023](https://arxiv.org/pdf/2305.16739).
- **FENICE (ACL Findings 2024):**
  - **Claim score:** NLIScore(s, c) = p_ent − p_con, and FENICE_sent(D, c) = max over sentences s in D. A coreference-expanded variant of the aligned sentence is also scored.
  - **Multi-granularity:** For claims whose score falls below T = 0.8, it uses max{best 5-sentence block, whole document}.
  - **Summary score:** The arithmetic mean over claims — [FENICE](https://arxiv.org/html/2403.02270v1).
- **FENICE ablation** (AggreFact-FtSota, balanced accuracy):
  - sentence-level premises: 55.9
  - claim-level: 58.8
  - + coreference: 61.5
  - + multi-granularity: 70.6, the largest gain (+9.1)

  The paper does not ablate max vs. mean aggregation — [FENICE](https://arxiv.org/html/2403.02270v1).
- **FENICE AggreFact results:** 74.0 average balanced accuracy with GPT claims, vs. AlignScore 70.8 and SummaC-Conv 70.5 — [FENICE](https://arxiv.org/html/2403.02270v1).
- **MiniCheck decomposition test (EMNLP 2024):** Decomposing into atomic facts and then aggregating had mixed effects on LLM-AggreFact average balanced accuracy:
  - AlignScore +1.1
  - MiniCheck-FT5 −1.4
  - SummaC-CV −3.3
  - GPT-4 +0.3

  Cost rose 2-4×. The authors conclude decomposition should not be used until it gives a clear accuracy benefit — [MiniCheck](https://arxiv.org/html/2404.10774v2).
- **MiniCheck setup:**
  - It treats each response sentence as a claim. A claim counts as supported if any one grounding document supports it (max over documents).
  - LLM-AggreFact is evaluated with balanced accuracy at a fixed 0.5 threshold, with no per-dataset tuning.
  - Sources: [MiniCheck](https://arxiv.org/html/2404.10774v2); [EMNLP 2024](https://aclanthology.org/2024.emnlp-main.499).
- **Strict aggregation (2025):** "Verify with Caution" counts a response as attributable only if ALL its claims are attributable, which is a min/AND aggregation — [Godbole & Jia 2025](https://arxiv.org/pdf/2501.14883).
- **Claim-level confidence calibration (2026):** Claim scores are aggregated into a response score with mean or min. The paper reports that mean aggregation dilutes the signal from the critical part of the answer — [arXiv 2608.22483](https://arxiv.org/html/2608.22483). (Only seen in a search snippet; details not verified.)
- **Decomposition sensitivity:**
  - FActScore results change with the decomposition method, because the metric credits the generator with errors that the decomposer introduced. The paper proposes DecompScore to measure decomposition quality (atomicity, coverage) — [Wanner et al. 2024](https://arxiv.org/html/2403.11903v1); [*SEM 2024](https://aclanthology.org/2024.starsem-1.13.pdf).
  - "Decomposition Dilemmas" finds an atomicity-vs-verifiability trade-off: decomposition helps weaker verifiers but adds noise for stronger ones — [arXiv 2411.02400](https://arxiv.org/html/2411.02400v2).
  - DecMetrics (2025) argues that decomposers can produce atomic claims that are true but misrepresent the original text — [arXiv 2509.04483](https://arxiv.org/pdf/2509.04483.pdf).
- **Recall-side metrics:**
  - DocLens defines claim recall (reference claims entailed by the output) and claim precision (output claims entailed by the reference) — [DocLens](https://arxiv.org/pdf/2311.09581).
  - FineSurE scores faithfulness, completeness and conciseness at the level of sentences and keyfacts — [FineSurE, ACL 2024](https://aclanthology.org/2024.acl-long.51).

### Inferences
Each lead below gives its formula, closest prior work, why it is new here, validation, effort and risks.

**Lead 1.1: Worst-claim-sensitive aggregation family, with a learned MIL aggregator.**

Formula. Let p_i = f(E_i, c_i), where E_i is the retrieved evidence for claim c_i. Compare these aggregators:
- mean: (1/n) Σ_i p_i, the FENICE/AlignScore default
- min: min_i p_i
- noisy-OR of error probabilities: score = Π_i p_i, i.e. 1 − P(at least one error) under independence
- soft-min: score = −τ · log((1/n) Σ_i exp(−p_i / τ)), which interpolates between mean (τ → ∞) and min (τ → 0)
- length-normalised geometric mean: (Π_i p_i)^(1/n)

Then add a learned version:
- s = σ(w · Σ_i α_i · g(p_i)), with attention weights α_i = softmax(h(c_i))
- train it with multiple-instance learning (MIL) on the existing summary-level labels. A summary is a bag of claims, and the bag is positive for "unfaithful" if any instance is.

Why it matters here:
- It directly targets the "single subtle error is missed" weakness.
- Search found no paper applying MIL to summary factual-inconsistency aggregation. MIL has been used for FEVER-style fact checking, with about +13% accuracy — [Sathe & Park, FEVER 2021, background](https://preview.aclanthology.org/credits/2021.fever-1.11.pdf).
- Novelty is moderate. The aggregator families are known, but no paper systematically compares them for single-error sensitivity, and none does so in Hebrew.

Validation:
- Measure TPR at 5% FPR, AUC and balanced accuracy on the existing benchmark.
- Stratify by number of injected errors (1, 2, 3+), so the single-error stratum is the headline result.
- Use article-grouped bootstrap CIs and a paired bootstrap test of the difference from the current whole-summary P(faithful).

Effort: low to medium. It reuses the verifier and needs only sentence or claim splitting.

Risks:
- min and noisy-OR increase false positives on long summaries, because more claims mean more chances for one false alarm. Report results stratified by summary length.
- The verifier was trained on whole summaries, so scoring single claims is a distribution shift. A light fine-tune on claim-level pairs may be needed.

**Lead 1.2: Synthesis-aware evidence selection ("max over evidence sets", not over sentences).**

For a claim c, score = max over k-subsets K ⊆ top-r retrieved article sentences (k ≤ 3, kept in original order) of f(concat(K), c). The 4,096-token context also allows a "whole article" fallback, as in FENICE's multi-granularity step.

Why it matters here:
- 56% of summary sentences synthesize several article sentences, and FENICE's ablation shows multi-granularity was its largest gain.
- A combinatorial evidence-set max that also returns which article sentences were used appears to be new as a metric output. This is an inference; I found no paper that does exactly this.

Validation:
- Compare AUC on the synthesis vs. single-source sentence subsets.
- Report the evidence set as an interpretable output.

Effort: medium (retrieval plus about r-choose-k verifier calls).

Risks:
- Compute cost.
- Max-over-subsets inflates false negatives, because some subset may spuriously "support" an unfaithful claim.

**Lead 1.3: Decomposition-robust score.**

Average the metric over D decompositions (sentence split, LLM claim split, clause split from the dependency parse), and report the variance as a reliability indicator. This lead directly answers the Wanner et al. critique.

## 2. Graph-based metrics

### Takeaway
AMR-based scoring (FactGraph) is [background] and relies on English AMR parsers, which Hebrew lacks. The recent, practical line is triple/knowledge-graph checking (GraphEval 2024, GraphEval+ 2025), which reduces to scoring each triple with an NLI model. For Hebrew, a dependency and NER graph from DictaBERT-joint can carry morphology on its nodes. The open direction is a morphology-attributed graph alignment score; generic "graph of claims" scoring is already medium-crowded.

### Cited Findings
- **FactGraph [background]:** It encodes AMR graphs of the summary sentence and the top-k most relevant source sentences, together with the text. FactGraph-E scores each edge of the summary AMR and aggregates the edge scores into a sentence label — [FactGraph, NAACL 2022](https://arxiv.org/pdf/2204.06508).
- **Smatch [background]:** Smatch (F-score of matching AMR triples) between summary and source correlates with human factuality judgments better than ROUGE does — as cited in [FactGraph](https://aclanthology.org/2022.naacl-main.236.pdf).
- **AMRFact (NAACL 2024):** It uses AMR only to generate training negatives. Reference summaries are parsed into AMR, errors are injected into the graph, and the graph is converted back to text to train a RoBERTa evaluator. It is not a graph-matching score — [AMRFact](https://aclanthology.org/2024.naacl-long.33.pdf).
- **GraphEval (2024):** It builds a knowledge graph of triples from the LLM output and checks each triple against the context with NLI models. The output is inconsistent if any triple is ungrounded, which is a min/AND aggregation. It returns the ungrounded triples for explainability — [GraphEval, arXiv 2407.10793](https://arxiv.org/pdf/2407.10793).
- **GraphEval+ (2025):** It adds bidirectional triple extraction (from both source and output) and checks each output triple against its semantically closest source triples — [arXiv 2512.00663](https://arxiv.org/pdf/2512.00663).
- **Hebrew tooling:**
  - DictaBERT-joint performs prefix segmentation, morphological disambiguation, lemmatization, dependency parsing and NER in one pass, with UD or IAHLT-UD output. NER is trained on NEMO (9 categories) — [dicta-il/dictabert-joint](https://huggingface.co/dicta-il/dictabert-joint); [MRL Parsing Without Tears, ACL Findings 2024](https://aclanthology.org/2024.findings-acl.269.pdf).

### Inferences
**Lead 2.1: Morphology-attributed predicate-argument graph (MAG) alignment score.**

Graph construction:
- Run DictaBERT-joint on A and on S.
- Nodes are lemma-level content words and NER spans, carrying the attributes {lemma, POS, binyan (for verbs), gender, number, person, tense, definiteness}.
- Edges are UD relations (nsubj, obj, obl, nmod, amod, conj).
- Merge prefix-segmented function words into the edge labels, e.g. ב-, ל-, מ- become case-like edge labels.

Scores:
- Align each summary edge (h, r, d) to its best article edge by lemma/entity match plus embedding similarity.
- Structural score: StructF = triple-level F1 (Smatch-like) between S and the aligned subgraph of A.
- Verifier-edge score: for each summary edge, p_e = f(E_e, verbalized edge), where E_e is the article sentences containing the aligned nodes.
- Combined: MAG = Π_e p_e^(1/|E|) (geometric mean) or min_e p_e.

Why it is novel:
- No Hebrew AMR exists, and dependency/UD graphs plus morphology attributes have not, as far as I found, been used as a factuality metric. FactGraph used AMR, and GraphEval uses untyped LLM-extracted triples.
- Node attributes make role-swap and agreement errors visible. Examples: subject/object swaps (a wrong argument on an nsubj edge), binyan change (active vs. passive, causative), and wrong gender on a pronoun's antecedent.

Validation:
- Per-error-family detection rate vs. the base verifier, on the 20 families.
- AUC and Kendall tau_b of the combined score.
- Ablate the node attributes.

Effort: medium-high (parser pipeline plus an alignment heuristic).

Risks:
- Parser errors on LLM-generated Hebrew.
- Paraphrase and synthesis break lexical alignment. The lemma level helps, but nominalizations, such as a verb rendered as a verbal noun, will misalign.
- Graph metrics historically underperform trained NLI metrics in raw AUC. Position this lead as interpretability plus a complementary signal, not as a replacement.

**Lead 2.2: Claim-dependency graph aggregation (cheaper).**

- Nodes are claims, and edges connect claims that share an entity or coreference.
- Propagate inconsistency, e.g. s_i' = min(p_i, mean_{j ∈ N(i)} p_j) or a personalized-PageRank-weighted error mass.
- Lower novelty. It is close to the "coherent factuality" subgraph filtering in [Conformal LM Reasoning, ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/file/679fcceef65c3d855aa885bd024542c1-Paper-Conference.pdf).

## 3. Correlation-, distribution- and perturbation-based metrics; uncertainty and conformal prediction

### Takeaway
Probability-change ("prefix") metrics exist for generative LMs (FFLM [background]). For an encoder verifier, the natural analogue is a counterfactual or contrastive score: how much P(faithful) drops when the evidence is removed, or when the summary is minimally perturbed. Invariance stress tests of metrics are recent (ACL 2026), and conformal factuality is established for claim filtering (ICML 2024 onward), but not, from what I found, for summary-level metric decisions in non-English summarization. A conformal "certified faithful" decision with a guaranteed miss rate is a clean, open contribution.

### Cited Findings
- **FFLM [background]:** It combines probability changes: P(summary | document) vs. the summary's prior, the reverse direction, and the summary used as a prefix before the document. It is competitive with ChatGPT at 24× fewer parameters — [FFLM, EMNLP 2023](https://aclanthology.org/2023.emnlp-main.679).
- **Stress testing for long documents:** Six reference-free factuality metrics were tested under seven meaning-preserving perturbations (paraphrase, simplification, synonym replacement, etc.). Their stability varies widely, and no metric stays consistent in long-context conditions — [Mujahid, Wright, Augenstein, arXiv 2511.07689](https://arxiv.org/html/2511.07689v1); [ACL 2026](https://aclanthology.org/2026.acl-long.1472/).
- **Sensitivity to benign negation:** MiniCheck and UniEval are highly sensitive to meaning-preserving negation — [arXiv 2411.16638](https://arxiv.org/pdf/2411.16638).
- **Metric biases:** Metrics are biased against heavily paraphrased outputs and against content drawn from distant parts of the source, and they misjudge system rankings — [Verify with Caution, arXiv 2501.14883](https://arxiv.org/abs/2501.14883v1).
- **Conformal factuality** (Mohri & Hashimoto, ICML 2024): filters subclaims with a split-conformal threshold so that the retained claims are factual with high probability — as described in [Conformal Importance Summarization, NeurIPS 2025](https://arxiv.org/html/2509.20461), which extends the idea to recall of important content in extractive summaries.
- **Conformal extensions:**
  - ConfLVLM (EMNLP 2025) gives finite-sample factuality guarantees for vision-language models by treating each detail as a hypothesis test — [EMNLP 2025](https://aclanthology.org/2025.emnlp-main.576/).
  - Coherent factuality reaches 90% factuality while keeping about 80% of claims — [ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/file/679fcceef65c3d855aa885bd024542c1-Paper-Conference.pdf).
  - CARE, a "conformal safety layer for medical summarization", exists as an arXiv title — [arXiv 2606.08969](https://arxiv.org/pdf/2606.08969). Method not verified.

### Inferences
**Lead 3.1: Evidence-ablation contrastive score (EvidenceGap).**

For claim c with best evidence E:
- Δ(c) = f(A, c) − f(A \ E, c), i.e. score the claim against the article with the evidence sentences masked.
- Summary score: combine the per-claim faithfulness score p_c with the evidence gap Δ(c).

Interpretation:
- A faithful claim should depend on specific evidence, so Δ is large.
- An unfaithful claim that the verifier still accepts (a false negative) often has small Δ, because it is accepted on prior plausibility rather than on evidence. Small Δ therefore flags "prior-driven acceptance".

This is the encoder analogue of FFLM's prefix probability change; I found no prior work applying it to a trained encoder verifier. The novelty is moderate-high.

Validation: on the false negatives of the current metric, test whether Δ separates them (AUC of Δ within the high-p subset).

Effort: low (2× inference).

Risk: redundant evidence elsewhere in the article keeps Δ small for faithful claims. Mitigate by masking the top-r supporting sentences.

**Lead 3.2: Morphological-counterfactual margin (contrastive score).**

- Generate minimal Hebrew perturbations S'_k of the summary using the project's own error-family injectors (gender flip, binyan swap, number change, and so on).
- Margin(S) = f(A, S) − max_k f(A, S'_k), or the rank of S among {S, S'_1..S'_K}.

Interpretation:
- A faithful summary should beat all of its corrupted neighbors.
- An unfaithful summary often scores similarly to its neighbors, because the "correct" variant may be among them.
- Additional diagnostic: if some S'_k scores higher than S, the perturbation that "repairs" the summary localizes the error and its type.

Novelty: high. This is a contrastive, likelihood-ratio-style metric built with language-specific morphological perturbations.

Validation:
- Single-error stratum TPR at 5% FPR.
- Localization accuracy: is the top-scoring "repair" the injected error?

Effort: medium (the perturbation code already exists in the project).

Risk: compute grows with K. Cap K by restricting perturbations to aligned spans.

**Lead 3.3: Invariance-calibrated score (consistency under meaning-preserving perturbation).**

- Score = mean_k f(A, P_k(S)) and Instability = std_k f(A, P_k(S)), over Hebrew paraphrases P_k such as clitic re-segmentation, word-order change, and synonym substitution.
- Report Instability as an uncertainty estimate.
- Validation: replicate the Mujahid et al. stress-test protocol for Hebrew. That replication alone is a publishable robustness section.

**Lead 3.4: Conformal "certified faithful" decision.**

Calibrate on an article-grouped calibration split:
- Choose threshold λ̂ so that P(unfaithful summary accepted) ≤ α. Use the conformal risk-control or split-conformal quantile of scores on the unfaithful calibration items.
- Report the acceptance rate at α ∈ {0.05, 0.1}.

Claim-level version: Mohri-Hashimoto filtering on claims, producing a "guaranteed-faithful subset" of the summary.

Why it suits MorphEvalHeb: the ECE of 0.026 shows the verifier is already well calibrated, which makes conformal sets informative rather than trivial.

Novelty: moderate. The method is known, but applying it to a summary-level, non-English factuality metric with article-grouped exchangeability appears open.

Risk: exchangeability is violated across generators and domains. Report the coverage gap on a held-out generator.

## 4. Morphology-aware feature metrics (agreement consistency sub-score)

### Takeaway
I found no prior factuality metric that checks morphosyntactic agreement features between aligned source and summary spans. Multilingual work transfers English metrics (mFACT, multilingual NLI) or builds monolingual NLI metrics (Bangla). This is the most clearly open and Hebrew-specific direction, and DictaBERT-joint provides the needed features.

### Cited Findings
- **mFACT** builds multilingual faithfulness metrics by transferring four English metrics through machine translation — [mFACE/mFACT](https://web3.arxiv.org/pdf/2305.13632v2).
- **Multilingual NLI:** Aharoni et al. train a multilingual NLI model for summary factual consistency — [arXiv 2212.10622](https://arxiv.org/pdf/2212.10622).
- **Bangla:** BanglaSummEval is a reference-free factual consistency metric for Bangla, motivated by rich morphology — [arXiv 2602.16843](https://arxiv.org/pdf/2602.16843).
- **n-gram metrics on fusional languages:** They correlate worse with human judgments for fusional languages, and tokenization can narrow or even reverse that gap — [arXiv 2507.08342](https://arxiv.org/abs/2507.08342).
- **Hebrew features:** DictaBERT-joint outputs the needed UD morphological features (gender, number, person, tense) and lemmas — [dictabert-joint](https://huggingface.co/dicta-il/dictabert-joint).

### Inferences
**Lead 4.1: Agreement Feature Consistency (AFC) sub-score combined with the neural score.**

Alignment: align summary mentions and predicates to article spans by lemma plus entity/coreference match.

Mismatch for each aligned pair (u_S, u_A), over features φ ∈ {Gender, Number, Person, Tense, Binyan(HebBinyan), Definite}:
- m(u) = Σ_φ w_φ · 1[φ(u_S) ≠ φ(u_A)]
- Exclude features that legitimately change under summarization, such as tense shift in reported speech. Learn these exceptions from faithful pairs: set w_φ ∝ log(P(mismatch_φ | unfaithful) / P(mismatch_φ | faithful)), estimated on the training split.

Scores:
- AFC(S) = 1 − max_u σ(m(u) − b), a worst-span design
- Final: logit(score) = β_0 + β_1 · logit(f(A, S)) + β_2 · AFC + β_3 · MAG_struct, a stacked logistic model with only 3-4 parameters so it stays interpretable

Why it is novel:
- It is a symbolic, interpretable, morphology-grounded sub-score for a morphologically rich language, and no such metric exists in the literature I found.
- It targets the families that neural verifiers miss when only one subtle error is present.

Validation:
- Detection rate per error family (AFC alone, verifier alone, combined).
- Single-error TPR at 5% FPR.
- Calibration (ECE) of the stacked score.
- Report how many errors only AFC catches (complementarity).

Effort: medium.

Risks:
- Hebrew morphological ambiguity: unvocalized text, and the parser's disambiguation errors.
- Legitimate paraphrase changes features, e.g. a collective noun changing number or a passive rewrite changing binyan. The learned w_φ mitigates this but must be validated on the faithful set (FPR).
- Covers only agreement-type families, not factual substitution.

## 5. Integrating the error-type detector: typed error profiles and multi-dimensional outputs

### Takeaway
Multi-dimensional outputs are established for content dimensions (FineSurE's faithfulness, completeness and conciseness; DocLens's claim precision and recall). A typed factual-error profile from a multi-label detector, used as the metric output, is less explored. The user's memory rule forbids severity ranking, so any weighting must be learned from data (predictive weight), not from assumed severity.

### Cited Findings
- **FineSurE:** It outputs faithfulness, completeness and conciseness, using sentences and keyfacts — [FineSurE](https://arxiv.org/html/2407.00908v3).
- **DocLens:** It outputs claim recall and claim precision — [DocLens](https://arxiv.org/pdf/2311.09581).
- **FRANK [background]:** It provides an error typology for fine-grained benchmarking of metrics — [FRANK](https://arxiv.org/pdf/2104.13346).
- **GraphEval:** It returns the specific ungrounded triples as its explanation — [GraphEval](https://arxiv.org/pdf/2407.10793).

### Inferences
**Lead 5.1: Typed error profile metric (TEP).**

Output: a vector
- q = (P(faithful), P(family_1), …, P(family_20), per-claim localization)

Scalar for ranking:
- Score = P(faithful) · Π_k (1 − P(family_k))^{w_k}, or a logistic stack.
- Fit the weights w_k to predict human or binary labels. Do not present them as severity, and keep all families equal in the paper's narrative, per project rules.
- Equal-weight alternative: score = P(faithful) · (1 − max_k P(family_k)), the "any-family" detector.

Novelty: moderate. Typed outputs are known, but a Hebrew morphology-typed profile is new.

Validation:
- Macro-F1 per family.
- Whether the scalar combination beats P(faithful) alone in AUC and single-error TPR, using a paired bootstrap.

Risk:
- Double counting, because the detector and the verifier share the encoder and their errors are correlated. Report the correlation between them.

**Lead 5.2: Claim-to-claim typer as localization.**

Run the typer on (aligned article claim, summary claim) pairs to produce a per-claim (score, type) table. This yields the per-claim breakdown that is currently missing.

## 6. Validation practice (2024-2026)

### Takeaway
Current best practice:
- balanced accuracy at a fixed or validation-tuned threshold, per dataset (LLM-AggreFact style)
- summary-level and sentence-level results reported separately
- system-level ranking checks
- robustness and invariance stress tests
- evaluation on outputs of state-of-the-art generators

MorphEvalHeb's AUC, balanced accuracy, Kendall tau_b and article-grouped bootstrap already meet most of this. Additions that would make it stronger: an error-count stratum, a held-out generator split, a perturbation-invariance test, and a system-level ranking test.

### Cited Findings
- **LLM-AggreFact:** Uses balanced accuracy, threshold 0.5 without per-dataset tuning, and keeps responses to the same query out of both splits — [MiniCheck](https://arxiv.org/html/2404.10774v2).
- **AggreFact [background]:** Stratifies by summarizer and recommends evaluating on state-of-the-art model outputs — [arXiv 2205.12854](https://arxiv.org/pdf/2205.12854).
- **"Verify with Caution":** Five metrics across 11 datasets disagree with each other and misjudge system-level rankings — [arXiv 2501.14883](https://arxiv.org/abs/2501.14883v1).
- **Long-document benchmark** (ACL Findings 2025): Compares sentence-level and summary-level prediction, and finds a link between sentence-level detection skill and summary-level performance — [2025.findings-acl.648](https://preview.aclanthology.org/display_plenaries/2025.findings-acl.648.pdf).
- **Meta-evaluation position paper:** Meta-evaluation is mostly on news, and it reviews system-level aggregation protocols — [arXiv 2409.19507](https://arxiv.org/pdf/2409.19507).
- **NeurIPS 2025 critical evaluation:** Calls for metric robustness against superficial manipulation — [NeurIPS 2025 poster](https://neurips.cc/virtual/2025/poster/116764); [arXiv 2411.16638](https://arxiv.org/pdf/2411.16638).
- **Stress-test protocol** for meaning-preserving perturbations, with public code — [arXiv 2511.07689](https://arxiv.org/html/2511.07689v1).

### Inferences
Suggested validation suite for any new formulation:
1. Summary-level: AUC, balanced accuracy, TPR at 5% FPR, with article-grouped bootstrap CIs and a paired test against the current P(faithful).
2. Stratify by number of errors (1, 2, 3+) and by synthesis vs. single-source sentences.
3. Per-family detection rates, reported with no severity ranking.
4. Leave-one-generator-out evaluation.
5. Hebrew invariance stress test (Mujahid et al. protocol).
6. System-level Kendall tau over generators.
7. Optionally, an English sanity check on LLM-AggreFact for the language-agnostic aggregation leads (1.1, 1.2, 3.1, 3.4) to show generality.

Priority ranking by novelty × feasibility:
1. 4.1 AFC sub-score combined with the neural score (most open, Hebrew-specific)
2. 3.2 morphological-counterfactual margin (novel, reuses the perturbation code)
3. 1.1 MIL/soft-min aggregation (directly fixes the single-error weakness; low effort)
4. 3.4 conformal certified decision (cheap, rigorous)
5. 2.1 morphology-attributed graph (interpretability; higher effort and risk)
6. 3.1 evidence-ablation gap

Leads 1.2, 2.2 and 5.1 are useful but more incremental.

### Gaps
- No sources found for max vs. mean vs. soft-min aggregation compared on the same verifier. FENICE and MiniCheck do not ablate it. arXiv 2608.22483 reports mean dilution, but I saw it only in a snippet.
- VeriScore (arXiv 2406.19276) and FActScore (arXiv 2305.14251) were not fetched in this session. Both are known to use claim extraction with precision-style "fraction supported" aggregation, but this is unverified here, so treat any specifics as unconfirmed.
- The current LLM-AggreFact leaderboard top entries for 2026 were not checked.
- No source found for any existing Hebrew AMR, a Hebrew factuality graph metric, or an agreement-feature factuality metric in any language. This absence is the basis of the novelty claims, but the search was not exhaustive.
- The CARE (arXiv 2606.08969) and GraphEval+ methods were seen only through search snippets.
