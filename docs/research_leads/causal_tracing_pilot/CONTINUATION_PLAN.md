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

The audit's 84 verified real errors already have article, prefix and minimal correction. Running the
§3 battery on them (M1–M6 on DictaLM-3.0-1.7B base/instruct and Qwen3-1.7B base/chat) gives the
**first population-level split of causes within days**, before any harvesting. Also measure the
context effect Δ (M2) at all 8 checkpoints: post-training may shift reliance on the source even
though it did not change the margin (Context-Parametric Inversion, ICLR 2025). Caveat kept from the
audit: these are other models' sentences scored by 1.7B models, so this phase is exploratory and
the organic harvest (Phase 1) is the confirmatory set.

## 2. Phase 1: harvest errors on open models (no proxies)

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

**Gate after a 50-article pilot:** the pilot DictaLM run produced 12 errors in 80 summaries and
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
| P1 pilot harvest (50 articles, 2 models) → go/no-go per type | 2 days | error rates per type |
| P1 full harvest + human verification | 1–2 weeks (verification dominates) | ~300 verified organic errors + matched controls |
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
