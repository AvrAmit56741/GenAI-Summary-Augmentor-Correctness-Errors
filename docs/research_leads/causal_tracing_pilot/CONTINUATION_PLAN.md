# Why do LLMs write false facts in Hebrew summaries? Continuation plan

**Status:** design, 2026-12-17; reconciled with the literature report
`reports/Root causes of Hebrew summary errors.md`. Builds on this folder's pilot (`README.md`, 11 single cases), the
diagnostic protocol (`../hebrew_factual_error_diagnostic_protocol.md`), the post-training audit
(`../posttrain_audit/`), and the literature notes in
`research_notes/Root causes of Hebrew summary errors/` (4 files; tags [V] verified / [U] unverified
there must be checked before citing).

## 0. Question and what "explained" means

**Question.** When an LLM summarizes a Hebrew article and writes a claim that contradicts the article
through a morphological change (dropped לא, מ־→ל־, ש־→ו־, "דווח כי"→"הורשע", "עלתה"→"עלו",
fused possessive, root confusion), what made it choose the false form?

**The pilot's weakness, in one line:** 11 errors, one per type, mostly from closed models analysed on
stand-ins, 4 not reproducible. Each case has a story; none is a general result.

**An error counts as explained when three things hold:**
1. **Measured on the model that erred** (open model, logged prefix), not on a proxy.
2. **Assigned to a cause by a pre-registered rule** from a fixed battery of measurements (§3).
3. **Confirmed by intervention:** removing the cause lowers the error rate in *free generation*,
   for that error type more than for others (specificity), with a control arm.

A general claim ("agreement errors are mostly caused by X") needs this on ~50 verified errors per
type (power analysis in the scaling notes: sign test, 70% effect rate, 80% power → n≈47; ≈81 with
Holm over 11 types).

## 1. Candidate causes (the hypotheses everything is tested against)

| Code | Cause | Prediction we can measure | Literature anchor |
|---|---|---|---|
| C1 | **Source under-used**: the model does not pull the relevant span in | low context sensitivity (in-context ≈ zero-context margin); low Lookback ratio / ReDeEP external-context score at the error token | Lookback Lens (EMNLP 2024), ReDeEP (ICLR 2025), retrieval heads (Wu et al. 2024) |
| C2 | **Prior overrides context**: the model reads the span but a learned preference for the wrong form wins | zero-context margin favours the error; context moves toward correct but not enough; late-layer FFN rewrite (ReDeEP PKS) | CAD (Shi et al. 2024), JUICE, PH3, Context-Parametric Inversion |
| C3 | **Misleading source content**: something in the article pushes toward the error (distractor entity of other gender/number, a sentence repeating earlier text) | ContextCite assigns positive weight to a specific non-evidence sentence; removing/replacing it fixes the error | ContextCite, AttriBoT, agreement attraction (Arehalli & Linzen) |
| C4 | **Compression / position**: long input, evidence in the middle, hedges dropped when compressing | error rate rises with article length and mid-article evidence; truncating to the relevant paragraph fixes it | Ravaut et al. ACL 2024 (U-shaped position bias), Epistemic Erosion (AACL 2026: omission = 66% of certainty distortions) |
| C5 | **Form cost: tokenization or frequency**: the correct form is rarer and/or split into more tokens | error probability rises with token-count gap and frequency gap; must separate the two (Iluz et al.: frequency, not token count, drives MT gender errors) | Iluz et al. 2023, SPLINTER (Findings ACL 2025), DictaLM 2.0 vocab extension |
| C7 | **Self-conditioning**: the model copies or follows its own earlier output (pilot case 1: an article sentence duplicating text it had already written) | ContextCite / patching weight on the summary prefix rather than the article; fixing the earlier summary sentence flips the error | Lookback Lens (attention to generated text vs context) |
| C6 | **Pivot loss**: the distinction is not marked in the model's latent (English/Chinese) space and must be re-derived late | correct value not linearly decodable at middle layers on error items; resolves only in final layers | Wendler et al. 2024, Dumas et al. 2025, Brinkmann et al. 2025 (counter-evidence: gender/number are shared features) |

Causes can co-occur; each error gets a primary label plus scores, never a forced single story
(ReDeEP already uses "mixed" labels).

## 1b. Phase 0.5 (do first, cheapest): the battery on the 84 post-training-audit items

> **Status (2026-12-18):** run on DictaLM 2.0 (46 verified errors, 34 analysed, 62 controls). Results and
> conclusions: `battery/RESULTS_v2_dictalm2.md`. Next: a fairer control (article contains a competing form).

The audit's 84 verified real errors already have article, prefix and minimal correction. Running the
§3 battery on them **on the model that made each error** (77 of the 84 are open-weight: DictaLM 2.0,
Qwen3-14B, gpt-oss-20B, Gemma-3-12B) gives the
**first population-level split of causes within days**, before any harvesting. Also measure the
context effect Δ (M2) at all 8 checkpoints: post-training may shift reliance on the source even
though it did not change the margin (Context-Parametric Inversion, ICLR 2025). The context-effect comparison across
checkpoints still uses the 1.7B lineage, the only one with all 8 checkpoints.

## 2. Phase 1: use the catalog's open-weight errors on the model that made them

**We already have the errors.** 418 of the 503 catalog findings (committed
`all_models_all_findings_master.json`) were made by open-weight models, mostly found by the Gemini
error finder: DictaLM 2.0 157, Qwen3-14B 83, gpt-oss-20B 76, Gemma-3-12B 67, GLM-4.7-Flash 16,
Ministral-3-14B 11, Qwen3-32B 7, DictaLM-3.0-1.7B 1. Each has the model's full summary and the
article id, so the diagnosis can run **on the erring model itself**, teacher-forced on its own logged
summary, with no proxy. Only the 85 closed-model findings (GPT-3.5, Qwen3.8-Flash, DeepSeek, Kimi,
GPT-5.6, Claude) stay limited to input-level tests (§5).

**Already prepared:** the post-training audit located the article, summary prefix and erroneous
sentence for 175 findings (158 from open models) and has independently verified minimal
corrections for 84; **77 of those 84 are from open models** (DictaLM 2.0 28, Qwen3-14B 26,
gpt-oss-20B 14, Gemma-3-12B 13). These run first (Phase 0.5, now on their own models rather than
on 1.7B stand-ins).

**Why only 175 were located before, and the fix:** `build_items.py` dropped 275 findings whose
`false_claim` text was not found verbatim in the summary (the finder paraphrases or trims quotes)
and 75 with no finder file. Replace exact matching with fuzzy sentence alignment (character
n-gram / edit distance over summary sentences, then an LLM check of the chosen sentence); most of
the 275 should be recoverable. Realistic yield after locating, local-fix and verification losses
(the audit kept 84 of 175 located): roughly 150–250 open-model minimal pairs, to be confirmed by
running it.

**To extend to all 418:** run the audit's existing pipeline (`posttrain_audit/build_items.py`,
`merge_edits.py`, `apply_verification.py`) on the remaining open-model findings: locate the
erroneous sentence in the summary, write a ≤3-word correction, verify with three reviewers and a
human spot check. Findings with no local fix (invented content, whole-claim reversals) stay out of
the minimal-pair battery but can still get the input-level tests. Re-verify, because 383 of the 418
come from the historical pool that predates the strict protocol.

**Running models on this Mac (M5 Pro, 48 GB): HF transformers or MLX only, never Ollama**
(CrowdStrike kills it; also, the original Ollama runs are only the *source* of the logged summaries).
Checked `~/.cache/huggingface/hub` on 2026-12-17: full weights present only where a size is given.

| Model | Role | On disk | How to run |
|---|---|---|---|
| DictaLM 2.0-Instruct | erring model, 157 catalog errors | 14 GB | HF bf16, full battery incl. lens/patching |
| Qwen3-14B | erring model, 83 | 28 GB | HF bf16 (tight) or MLX 8-bit |
| Gemma-3-12B | erring model, 67 | not downloaded (~24 GB) | HF bf16 |
| gpt-oss-20B | erring model, 76 | config only | MLX 4/8-bit (HF on MPS dequantizes to ~40 GB) |
| GLM-4.7-Flash | erring model, 16 | config only | MLX 4-bit (~17 GB) |
| Ministral-3-14B | erring model, 11 | not downloaded | HF bf16 or MLX 8-bit |
| Qwen3-32B | erring model, 7 | not downloaded | MLX 4-bit (~18 GB) |
| **Qwen3-4B** | new error source (top-up) + **main model for internals**: circuit-tracer supports this size, full patching is cheap | 7.5 GB | HF bf16 |
| **Qwen3.5-4B** | new error source; newer generation, compare with Qwen3-4B | config only (~8 GB to download) | HF; check its attention type first: lens and Lookback/ReDeEP need standard attention maps |
| Qwen3-8B | new error source; pilot proxy | 15 GB | HF bf16 |
| Qwen3-1.7B (+Base), DictaLM-3.0-1.7B Base/Instruct/Thinking | new error sources; post-training comparison; **training interventions (§6)** | 3–4 GB each | HF bf16 / MLX |

The 77 ready audit items come only from DictaLM 2.0, Qwen3-14B, gpt-oss-20B and Gemma-3-12B because
the audit's locating step only succeeded for findings with a finder file and a verbatim match, and
those happened to be from these models; the others (GLM, Ministral, Qwen3-32B) join once locating is
fixed. Precision differs from the original Ollama runs (quantized), which the audit showed matters
little (8/4-bit: p ≥ 0.23). Reconstruct each run's exact prompt from the generation scripts;
log-probs only need the logged summary text. Lens/patching (M7–M8) need HF hooks, so do them on
HF-run models; MLX-run models get M1–M6.

**Per-type counts:** keyword tagging of the catalog (cross_model_root_cause §1) puts roughly
70–150 open-model findings in each of gender agreement, possessive clitics, binyan/voice,
construct state and number agreement, enough for the ~50-per-type target after verification
losses. Map every finding to a taxonomy family first (the `error_type` field is free text).

## 2b. Top-up harvest (only where the catalog is thin)

New generation is still needed for (a) error types with < 50 verified catalog items (likely negation,
hedges/evidentiality, directional prepositions, connectives), (b) reproduction rates (the catalog
logs one summary per article), (c) the small DictaLM-3.0/Qwen3-1.7B models used for training
interventions. Same rules as below.

### Harvest protocol (for the top-up)

**Models** (all cached locally): DictaLM-3.0-1.7B-Instruct, Qwen3-1.7B, Qwen3-4B (the size
circuit-tracer supports), Qwen3-8B, DictaLM 2.0-Instruct. Base vs instruct pairs exist for 1.7B,
which ties in with the post-training audit.

**Articles:** the 303 MAFAT articles (long, native Hebrew) plus the catalog articles where closed
models erred (so we can compare). Hold out 20% of articles for every later "does the fix work"
test.

**Generation:** greedy + K=5 samples (T=0.7) per article per model, the project's summary prompt
and a "thin" prompt (case 9 came from a thin prompt). Log prompt, seed, prefix token IDs.
Cost estimate: 1.7B ≈ 6.5 s/summary on this Mac (pilot: 80 in 8.6 min) → 303×6 ≈ 3.3 h per small
model; 8B ≈ 3–4× longer.

**Detection:** MorphEvalHeb (whole-summary flag) + the existing Gemini error-finder + a word-level
alignment against the source that keeps claims differing by one morpheme
(dictabert-joint lemmas/morph features). **Human verification of every kept error** (detectors are
≈50% on hard cases, FaithBench). Keep organic errors separate from injected ones (probes trained on
synthetic errors do not transfer to real ones, CH-Wang et al. 2024).

**Matched controls:** for each error, the same summary's *correctly* generated tokens of the same
category (other verbs with agreement, other prepositions, other reported claims). These are what
make population statistics possible (§4).

**Reproduction rate** for every error, three numbers with Wilson CIs: teacher-forced error-token
probability; error rate over 20 sampled continuations from the logged prefix; error rate over 20
full summaries. Report non-reproducing errors as "rate < x% at K", not as spurious: 0 errors in 3
retries still allows a true rate up to ~63% (95% upper bound), so the pilot's 4 "not reproduced"
cases need ~30 retries each before they mean anything.

**Gate after a 50-article pilot (top-up only):** the pilot DictaLM run produced 12 errors in 80 summaries and
*zero* agreement errors. If a type yields < 20 verified errors over the full run, that type moves to
counterfactual elicitation only (§5), and the paper says so.

## 3. Phase 2: one fixed diagnostic battery for every error

Pre-registered (committed to git with a timestamp before running): metrics, rules, thresholds.
All numbers at the **divergence token** with **logit difference** (correct − error) as the metric
(Zhang & Nanda ICLR 2024; Heimersheim & Nanda).

| # | Measurement | Feeds cause | Cost on M5 Pro 48 GB |
|---|---|---|---|
| M1 | in-context margin | all | 1 forward |
| M2 | zero-context margin; context effect Δ = M1 − M2 (PECoRe / CAD style) | C1, C2 | 1 forward |
| M3 | ContextCite over article sentences (32 random ablations, Lasso) on the error token; replaces our paragraph deletion | C3 | ~32 forwards |
| M4 | Lookback ratio per head; ReDeEP external-context and parametric-knowledge scores | C1, C2 | 1 forward, eager attention |
| M5 | evidence position, article length, compression ratio | C4 | none |
| M6 | token counts of both forms (model's own tokenizer) + corpus frequency of both forms (Hebrew Wikipedia / HeDC4 counts) + **segmentation-marginalised margin** (score the correct form under its alternative valid tokenizations) | C5 | small |
| M7 | **tuned lens** (train once per model, Belrose et al. 2023) trajectory: layer where correct first leads; linear probe for the correct value at middle layers | C6 | lens training ~1–2 h per 1.7B model |
| M8 | AtP* then exact activation patching (counterfactual = the corrected prefix, not noise) on top heads/MLPs | localisation, not cause | 1.7B/4B full; 8B top candidates |

**Assignment rules (draft, to be frozen):**
- C3 if a non-evidence sentence has a ContextCite weight above threshold toward the error **and**
  replacing it (not deleting: in-distribution swap) flips M1.
- C2 if M2 favours the error and Δ > 0 but M1 still favours the error.
- C1 if |Δ| is small and the Lookback/external-context score is low (ReDeEP caveat: substitutions
  are not copies, so a low copying score alone is not proof).
- C4 if truncating to the evidence paragraph flips M1 and the position/length covariates predict it.
- C5 if the error disappears under segmentation marginalisation, or in the tokenizer-intervention
  model (§6).
- C6 only with the probe result; never from the raw logit lens alone (brittle in early/mid layers).

## 4. Phase 3: population statistics (turning cases into findings)

1. **Error vs matched correct tokens:** mixed-effects logistic model
   `error ~ M2 prior + Δ context + position + length + token_gap + freq_gap + distractor + (1|article) + (1|model)`, per error type and pooled. This answers "what predicts an error" without needing an intervention per item.
2. **Cause distribution per error type** with Wilson CIs and article-clustered bootstrap.
3. **Consistency across models:** same table per model; agreement between DictaLM and Qwen is the
   evidence that a cause is general rather than model-specific.
4. Re-fit the post-training audit as `Δ ~ checkpoint*error_type + (1+checkpoint|item) + (1|article)`
   to connect "base model already prefers the error" with the cause labels.

## 5. Phase 4: input interventions (cheap, and the only valid test for closed models)

Controlled edits of real articles, free generation, n ≥ 50 articles per cell, held-out articles:

| Experiment | Design | Tests |
|---|---|---|
| Distractor | presence × gender/number of a second person × distance from the subject | C3 for agreement (pilot case 2) |
| Compression | article length (pad with **neutral, topic-unrelated** paragraphs of matched length) × position of a hedged/negated claim (start/middle/end) | C4 for hedges and negation. Needed because pilot case 9 is confounded: the full 9-story article added content (other stories mention convictions) as well as length |
| Prior | same claim with frequent vs rare surface form available (fem. sg vs pl verbs, construct state vs generic noun) | C2/C5 |
| Evidence repetition | the key fact stated once vs twice | C1 |

Run the same edited articles through the **closed models via API** (GPT, Gemini, Qwen3.8-Flash,
Ministral): source-text causes transfer to closed models legitimately; internals do not.

## 6. Phase 5: training interventions (the strongest causal test)

Changing the model and showing the error rate moves **for the predicted error type only** is the
cleanest evidence that a cause is real. Every arm has a control trained the same way without the
manipulated factor, because extra Hebrew training alone reduces errors (post-training audit:
Hebrew continued pretraining fixed 14, broke 5).

### 6a. Tokenizer intervention (tests C5)
- **Arms:** (A) Qwen3-1.7B-Base + morphology-aware vocabulary extension (add frequent Hebrew
  morphemes/clitic+stem units, e.g. derived with SPLINTER-style or dictabert-joint segmentation;
  new embeddings initialised as the mean of their old sub-token embeddings), continued pretraining
  on N Hebrew tokens; (B) same base, original tokenizer, same N tokens, same data, same steps.
- **Then** identical instruction tuning (small Hebrew SFT set) for both, harvest errors with Phase 1
  on held-out articles, compare error rate per type (Fisher / mixed logistic, A vs B).
- **Prediction if C5 is real:** A < B specifically for types where the correct form gained tokens
  (fem. forms, fused possessives, ם-final names), not for negation.
- **Compute:** a Mac pilot with MLX full fine-tune at N ≈ 20–50M tokens (hours); the real run
  (N ≈ 0.5–1B tokens) on the GPU server. Track Hebrew perplexity and a general benchmark to rule out
  "the model just got worse/better at everything".
- Note: DictaLM 2.0 already did a vocab extension (5.78→2.76 tokens/word) without morphology;
  compare against it as a third, naturally occurring arm.

### 6b. Frequency/prior intervention (tests C2/C5-frequency, separates it from tokenization)
- LoRA continued pretraining on Hebrew text **re-balanced** so rare forms (fem. singular verbs,
  construct-state subjects, hedged reportive clauses, ש־ relatives) are as frequent as their
  competitors; control LoRA on the same amount of un-rebalanced text.
- Prediction if the prior is causal: zero-context margin (M2) shifts and free-generation errors of
  those types drop vs control; other types unchanged.
- Fits on the Mac (LoRA on 1.7B/4B with MLX).

### 6c. Faithfulness fine-tuning (tests "learnable vs capacity", and is a repair)
- DPO on the summarizer with chosen = faithful summary, rejected = our morphology-aware injected
  negative of the same summary (the augmentation pipeline already produces these; the verifier's
  18,238 training pairs come from it — check how many share an article before building DPO pairs). Control: DPO with generic
  (non-morphological) negatives.
- Prediction: if errors come from missing training signal, morphological-negative DPO reduces them
  more than generic DPO. Measure on organic errors only (held-out articles).
- Later: MorphEvalHeb as a GRPO reward (tasks.md lead 15), watching for reward hacking.

## 7. Phase 6: repairs matched to the diagnosed cause

**Key pre-registered test: repair × cause interaction.** If the cause labels are real, context-
contrastive decoding (CAD/AdaCAD) must *help* prior-driven errors (C2; pilot case 8 is the first
target) and *hurt or not help* misleading-source errors (C3; pilot case 2), because it amplifies
whatever the article says. A significant interaction is stronger evidence for the taxonomy than any
single diagnosis.


Each evaluated in free generation on held-out articles, error rate per type + MorphEvalHeb +
human check of a sample, with side-effect checks (fluency, the existing discourse side-effect
audit):

| Cause | Repair | Evidence |
|---|---|---|
| C2 prior | CAD / AdaCAD (adaptive, avoids over-correction), JUICE head scaling | CAD +14.3% factuality on summarization; AdaCAD +6.19 AlignScore |
| C1 under-use | PASTA on the evidence span; Lookback-Lens-guided decoding | Lookback −9.6% hallucinations on XSum; fits our result that a prompt naming the subject worked |
| C3 misleading source | none at decoding time (context amplification can make it worse) → post-hoc MorphEvalHeb flagging | — |
| C4 compression | evidence-first prompting / chunked summarization | position-bias literature |
| C5 form cost | segmentation-marginalised or length-normalised reranking; morphology-constrained decoding (novel, no paper found) | — |
| parametric fact | DoLa (built for this, not for context conflicts: explains our mixed DoLa results) | DoLa |
| steering | only with vectors from ≥ 50–100 contrast pairs, random and shuffled-label controls (CAA used 290–1000) | explains why our single-example vector failed |

## 8. Order, effort, outputs

| Step | Effort | Output |
|---|---|---|
| P0 pre-registration + tuned lenses + battery code (M1–M7) on the 11 pilot cases (re-run as a regression test) | 3–4 days | `battery.py`, frozen rules |
| P1 extend the audit pipeline to all 418 open-model catalog errors (locate, correct, verify) | 1 week | ~150–250 verified minimal pairs on their own models + matched controls |
| P1b top-up harvest for thin types + reproduction rates | 1 week | ≥50 per type where possible |
| P2+P3 battery + population model | 1 week | cause distribution per type, predictors table (paper table) |
| P4 input interventions (open + closed models) | 1 week | intervention effects with CIs (paper figure) |
| P5b frequency LoRA (Mac) | 1 week | prior-causality test |
| P5a tokenizer CPT (Mac pilot → GPU server) | 2–4 weeks | tokenization-causality test |
| P6 repairs | 1 week | cause-matched repair table |
| P5c DPO | GPU server | repair + learnability |

**Paper framing:** "We harvest N verified morphological factual errors from 5 open Hebrew-capable
LLMs, attribute each to a cause with a fixed, pre-registered battery, and confirm the causes by
input, model-internal and training interventions." First such study for Hebrew or any
morphologically rich language (no prior work found by the literature pass). MorphEvalHeb detects;
this explains, and shows which fix fits which cause.

## 9. Rigor rules (apply everywhere)
- Pre-register at the level of the **cause factor** (pooling harvested errors with designed
  counterfactual articles); per-error-type results are exploratory unless a type reaches ~50 items.
- Report every mechanistic quantity as a distribution over items with bootstrap stability, not a
  single exemplar.
- No proxy-model claims about closed models' internals; closed models get input-level tests only.
- Every forced-choice result is confirmed in sampled free generation (binomial/Fisher).
- In-distribution counterfactuals (swap a sentence), never deletion or Gaussian noise, for causal
  claims.
- Patch one layer at a time first; sliding windows inflate localisation.
- Localisation ≠ repair site (Hase et al. 2023): report diagnosis and repair separately.
- Report every variant tried, including failures (e.g. DoLa worsening case 8).
- Held-out articles for anything trained or tuned.
