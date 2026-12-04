# Hebrew Factual Error in Summarization: Diagnostic and Root-Cause Analysis Protocol

**Status:** v1. Synthesizes two research reports —
[`reports/LLM root cause diagnosis protocols.md`](../../reports/LLM%20root%20cause%20diagnosis%20protocols.md)
(root-cause methodology across training data / tokenizer / training process / architecture) and
[`reports/LLM error reproducibility diagnostics.md`](../../reports/LLM%20error%20reproducibility%20diagnostics.md)
(why a catalogued error can fail to reproduce on retry, and how to verify a closed model's
tokenization) — against this project's own 11-case causal-tracing history
(`causal_tracing_pilot/README.md`). No published framework does this end-to-end for a Hebrew
morphological/factual error; this protocol is this project's own synthesis, built because one
doesn't already exist.

## 0. What problem this solves

A summarization model produces a Hebrew-specific factual/morphological error once, an
error-finder pass catalogues it, and the project wants to know *why* — training data, tokenizer,
training process, or architecture. The project's two structural constraints, confirmed
repeatedly across 11 real cases, drive every rule below:

1. **The real erring model is usually closed-weight** (GPT-3.5-Turbo, Ministral-3-14B,
   Qwen3.8-Flash, gpt-oss-20B, GLM-4.7-Flash — only DictaLM-3.0-1.7B and DictaLM 2.0 have ever
   been the real erring model *and* open-weight). Most diagnosis therefore runs on open-weight
   proxies (DictaLM-3.0-1.7B-Instruct, Qwen/Qwen3-8B) and must be labeled as analogy, not direct
   evidence, unless the real model happens to be accessible.
2. **A single non-reproduction on retry is close to uninformative.** Live retests of four
   "clean negative" cases (3, 5, 7, 11) found none reproduced in 3 trials — including on two real
   erring models queried directly (gpt-oss-20B, Qwen3.8-Flash). This is not evidence the original
   findings were fictional; it is the expected signature of silent model-version drift,
   GPU batch-invariance failures, and (for MoE targets) routing instability riding on top of
   both. **Any protocol that skips a reproducibility gate before diagnosing "why" is diagnosing
   noise.**

## 1. Confidence vocabulary

Every finding in this project must carry one of these five labels — never a bare "confirmed" or
"ruled out":

| Label | Meaning |
|---|---|
| **Confirmed** | Direct causal evidence on the real erring model's own weights/tokenizer, converged across ≥2 independent tiers (§3). |
| **Corroborated** | A real, measured effect exists (on a proxy, or via an indirect probe on the real model), pointing the right direction, but not sufficient alone and/or not on the real model's own weights. |
| **Suggestive** | A single tier's result, untriangulated — the state most findings are in after one experiment. Not to be reported as more than this. |
| **Clean negative** | Every tier tried found nothing, **and** the error cleared the Step 0 reproducibility gate (§2, Step 0) at least once historically with a recorded recurrence rate — i.e., this is a negative about a real, stable phenomenon, not about noise. |
| **Unconfirmed reproducibility** | The error could not be re-elicited at the Step 0 gate (or was only ever observed once, N=1, with no retry). Distinct from "clean negative" — this means *the thing itself* couldn't be re-established, not that its cause was investigated and not found. Cases 3, 5, 7, and 11 (post live-retest) belong here, not in "clean negative," under this protocol's stricter accounting (see §4). |

## 2. The pipeline, in order

Each step is cheaper/weaker than the next; run them in order and stop as soon as a step produces
a defensible answer. Every step records which access tier it used (black-box API / gray-box
logprobs / white-box weights+hooks / training-pipeline access), per
`reports/LLM root cause diagnosis protocols.md`'s access-tier framing.

### Step 0 — Reproducibility gate (run first, always; new in this protocol)

Before asking *why* an error happened, confirm *that* it is a stable property, not a one-off.

- **Trial count: N≥10** identical-condition retries at the original decoding settings (same
  temperature/top-p) before labeling anything "stable." N=1 (the error-finder's original catch)
  is **no evidence on its own**; N=2–3 is a provisional screen only (removes ~83% of
  single-run rank-inversions per Alvarado Gonzalez et al., but is not a stability verdict); N≥10
  is the bar at which a recurrence rate (k/10, with a Wilson/Clopper-Pearson confidence interval)
  becomes defensible. [`reports/LLM error reproducibility diagnostics.md`, §"Two to three
  retries catch most flukes; ten-plus are needed to call an error stable"]
- **Record a model-identity-drift flag on every trial**: the exact API model-ID string, whether
  it is a dated/pinned snapshot or an undated/"latest" alias, and the calendar dates of the
  original catch vs. the retry. A retry against an undated alias is reported as **"inconclusive —
  confounded by possible silent model update,"** never as a clean pass or fail. If the exact
  original model slug is no longer served at all (as happened with `openai/gpt-3.5-turbo` on
  OpenRouter during this project's own retest), the retry is run on a declared substitute and
  reported as "model-family analogy," never as a result for the original model.
- **If the error does not recur in any of the N trials**: label it **Unconfirmed reproducibility**
  (§1), not "clean negative," and do not proceed to Steps 1-6 for causal explanation — there is
  nothing established yet to explain. The one thing still worth doing is comparing variance on the
  error span against a dense-model negative control and matched non-erroring prompts (see Step 6's
  MoE note) purely to log whether the non-reproduction itself looks unusually high-variance.
- **If the error recurs at rate k/N**: proceed to Step 1 with that rate recorded; every downstream
  finding inherits "this explains an error observed at rate k/N," not "this explains THE error."

### Step 1 — Tokenizer-boundary check

Ranked by reliability, per `reports/LLM error reproducibility diagnostics.md`'s tokenizer-access
survey:

1. **Hosted count-tokens endpoint** (OpenAI `/v1/responses/input_tokens`, Gemini `countTokens`,
   Anthropic `/v1/messages/count_tokens`, Zhipu `/paas/v4/tokenizer`, Moonshot
   `/v1/tokenizers/estimate-token-count`) as a **free falsification filter only** — if the probe
   word's count differs sharply from the proxy tokenizer's count, that's real signal; if counts
   match, that does *not* confirm identical boundaries (two different segmentations can share a
   total).
2. **Verbatim-generation + `logprobs.content[].bytes`** (OpenAI chat-completions, and any
   OpenRouter-proxied model that actually returns logprobs for the slug in use — check
   `supported_parameters` first) — force the model to repeat the exact target string verbatim as
   its entire output, then read the real per-token UTF-8 byte boundaries of its own generation.
   This is the new default confirmation step this protocol adds; it was not available to this
   project's earlier case work.
3. **Rando-style streaming-delta capping** (fallback, only when logprobs aren't exposed): cap
   `max_tokens` to 1, then 2, etc., over the streaming API, and read off each boundary from where
   the delta text splits. Labor-intensive (one call per token) and, per its own author, "a close
   approximation," not ground truth — use only when step 2 is unavailable.
4. **Proxy-tokenizer-with-correct-leading-space** (the project's pre-existing method, used in
   cases 1, 3, 5, 6, 7, 11) remains the fallback of last resort when none of the above apply to
   the real model at all — but it must be reported as a proxy assumption, explicitly flagged as
   such, exactly as the corrected case-11 footnote in `cross_model_root_cause/README.md` now
   does, and never as a tokenizer fact about the real model. `logit_bias` binary-search probing
   is theoretically repurposable for boundary verification but is unvalidated for this use case
   by any published source — do not rely on it alone.

### Step 2 — Black-box minimal pairs

TokDrift-style perturbation: vary niqqud, plene/defective spelling, or maqaf placement on the
critical word while holding meaning fixed, and check whether the error rate changes. Requires
only ordinary API access. Natural fit for boundary-fusion candidates (case 11's מ-/ל- clitic);
not a natural fit for pure lexical/root-confusion errors (cases 3, 7) where the two candidates
are unrelated words, not spelling variants — for those, go directly to Step 3.

### Step 3 — Capability-vs-elicitation battery

A generic (never answer-leaking) precision instruction, few-shot priming, or a non-chat
completion-mode framing, checking whether the error rate changes. Distinguishes "never learned
this" from "learned it, something about the default decoding path suppresses it." Run
alongside Step 0's retries, as this project's own `exp45_live_realmodel_probes.py` did — but
note the honest result there: for all four cases tested, there was nothing to elicit, because
the error didn't reproduce under either condition. A real test of this step requires an error that
*did* clear the Step 0 gate.

### Step 4 — Cross-tier + confidence-signature check

Compare the same prompt against the vendor's flagship tier and a smaller/distilled or "Flash"
tier of the same family; a flagship-succeeds/mini-fails split is correlational evidence (not
proof) for a distillation-amplified error. Where logprobs are exposed, also record the
logprob-margin at the real decision point — a near-coin-flip margin (case 8's +0.29) is a
different, more diagnostic signature than a landslide (case 3's root confusion, +17 to +22
across models) even when both "fail" the same binary test.

### Step 5 — Glass-ceiling fine-tuning probe

Where a vendor fine-tuning API is available for the target model: inject a handful of correct
examples and retest. An easy fix indicates a shallow, exposure-weighting gap; persistence after
fine-tuning is evidence (not proof) of something more structural. Rarely available for this
project's actual closed targets — record as "not attempted, no FT API" rather than skip silently.

### Step 6 — Open-proxy mechanistic tier

The project's existing H0–H3 battery (free-generation reproduction, full-phrase teacher-forced
comparison, minimal single-token forced-choice fork, zero-context control, logit-lens trace),
extended where feasible with head-level activation patching (the Ferrando & Costa-jussà template
already cited in the first report, never yet run on Hebrew). This is the only tier that reaches
inside the model, and it is **always an analogy on the two open proxies, never direct evidence**
for the closed real model, unless the real model happens to be one of them (cases 8, 10).

**MoE-awareness, bounded**: if the target (real model or a plausible stand-in) is MoE, do not
attempt to fingerprint routing — a dedicated literature search found **no published black-box
method exists** for this (`reports/LLM error reproducibility diagnostics.md`, §"No black-box
signal isolates MoE routing from its confounds"). The one permitted move is a **controlled
comparison, not a detection method**: run the suspect prompt's output-variance against (a) a
verified-dense model of comparable size/provider as a negative control, and (b) several matched
non-erroring prompts on the same MoE model as an internal baseline. If variance on the error span
is not elevated relative to both, that is reasonable evidence *against* routing instability.
Elevated variance is, at most, **weak circumstantial evidence** — report it as exactly that, never
as "MoE routing caused this."

## 3. Convergence rule

A finding is promoted to **Confirmed** only when **≥2 independent tiers agree**, on the real
model where possible — e.g., a Step 1 tokenizer-fusion finding corroborated by a Step 6 proxy
circuit that specifically reads the fused token, or a Step 0 reproducibility rate corroborated by
a Step 4 confidence-margin signature. A single tier's result is reported as **Suggestive** or
**Corroborated** per §1, never inflated. This directly targets the failure mode this project
caught in itself mid-session: treating one clean H0–H3 run as closed when untested leads were
still named in the write-up (cases 9 and 11's original "clean negative" verdicts, both later
revised after the leads were actually tested).

## 4. Recalibrating the project's own 11 cases against this protocol

Re-reading the existing case history through this protocol's stricter accounting (confidence
labels from §1, reproducibility status from the live retests run via `exp45`/`exp46`):

| Case | Error type | Real model | Step 0 status | Best confidence label | Note |
|---|---|---|---|---|---|
| 1 | Negation deletion | real model tested | not retested | **Suggestive** (partial) | One real contributor found (sentence duplication), full picture doesn't resolve |
| 2 | Number/gender agreement | real model tested | not retested | **Confirmed** | Near-complete content-level account (4 specific paragraphs) |
| 3 | Root-pattern confusion | GPT-3.5-Turbo (now unreachable) | **Unconfirmed reproducibility** (0/3 on gpt-4o-mini substitute) | **Corroborated** (tokenizer only) | Real model's own tokenizer shows correct root MORE fragmented — a real, directional, but correlational lead |
| 4 | Construct-state simplification | proxy only | not retested | **Suggestive** | Confirmed context-independent frequency prior on proxy; not proof for the real model |
| 5 | Noun gender swap | **gpt-oss-20B, queried directly** | **Unconfirmed reproducibility** (0/3, live, on the real model itself) | **Clean negative → now Unconfirmed reproducibility** | Tokenizer ruled out on real model; live retest found nothing to explain |
| 6 | Homographic gender error | GLM-4.7-Flash / Qwen3-14B, both tested | not retested | **Corroborated** (GLM) / **Clean negative** (Qwen3-14B) | GLM has a real tokenizer vocabulary gap (ם); Qwen3-14B's identical tokenizer rules that out, points to frequency bias |
| 7 | Binyan reversal (verb agency) | GPT-3.5-Turbo (now unreachable) | **Unconfirmed reproducibility** (0/3 on gpt-4o-mini substitute) | **Clean negative** (tokenizer) → **Unconfirmed reproducibility** (overall) | Tokenizer ruled out (1 extra token matches 1 extra letter); live retest found nothing to explain |
| 8 | Morphological connective confusion | real model tested | not retested | **Confirmed** | Project's strongest finding: thin (+0.29) real-model margin, late logit-lens resolution |
| 9 | Evidentiality source-attribution collapse | Ministral-3-14B (inaccessible) | not retested | **Corroborated** (proxy only) | Compression-pressure effect reverses Qwen3-8B's preference (+2.56→−11.40) under the real full article |
| 10 | Specificity shift | real model (DictaLM 2.0) tested | not retested | **Confirmed** | Direct positive confirmation, context flips the real model's own preference |
| 11 | Directional preposition swap | **Qwen3.8-Flash, queried directly** | **Unconfirmed reproducibility** (0/3 error, 2/3 correct, 1/3 avoidance, live, on the real model) | **Corroborated** (two partial leads) | Tokenizer fusion corrected + real endpoint fragments more than proxy (exp46); "בעתיד" entanglement effect on proxy; none sufficient alone |

**Net under this protocol's stricter accounting: 3 Confirmed (2, 8, 10), 4 Corroborated (3, 6-GLM,
9, 11), 2 Suggestive (1, 4), 1 split Corroborated/Clean-negative (6), and 3 cases (3, 5, 7)
reclassified from "clean negative" to the weaker "Unconfirmed reproducibility" once live-retested
— a materially different, more honest state than "7 clean negatives" implied before this
protocol's reproducibility gate existed.**

## 5. Open problems this protocol does not solve

State these plainly rather than let the protocol imply they're solved:

- **No black-box method exists to fingerprint MoE routing.** §2 Step 6's bounded comparison is the
  ceiling, not a path to confirmation.
- **No published work root-causes a Hebrew construct-state or agreement error mechanistically** —
  the causal/circuit literature (Finlayson et al., Ferrando & Costa-jussà, Kryvosheieva et al.)
  has never been run on Hebrew or any Semitic language. Running it (Step 6, extended) on this
  project's own proxies would be a first, not a replication.
- **Proxy-target agreement overstates mechanistic similarity** — the surrogate-fidelity warning
  from the first report applies to every Step 6 finding reported here; none should be read as
  more than analogy unless the real model is one of the two proxies.
- **Zhipu/GLM and Moonshot/Kimi have no located public model-pinning policy**, unlike OpenAI,
  Google, and Alibaba — Step 0's drift flag cannot be fully resolved for errors on those vendors'
  models; report this as a documented gap, not a clean pass.

## 6. Reporting template for a new case

```
Case N — <error type>, <real model>, doc <id>
Real error: <source phrase> -> <error phrase>

Step 0 (reproducibility):  k/N trials recurred (model-ID: <slug>, pinned: Y/N, dates: <orig> / <retry>)
  -> verdict: [recurs at rate k/N | Unconfirmed reproducibility]

[If recurred, continue:]
Step 1 (tokenizer):   [falsified by count endpoint | confirmed via logprobs.bytes | Rando fallback | proxy-only, flagged]
Step 2 (minimal pair): [run/not applicable] -> result
Step 3 (elicitation):  [run] -> result
Step 4 (cross-tier):   [run/not available] -> result
Step 5 (glass-ceiling): [run/no FT API] -> result
Step 6 (proxy circuit): [DictaLM-3.0 / Qwen3-8B / real model] -> result
  MoE note (if applicable): [dense-control comparison result, labeled weak circumstantial only]

Confidence label (per §1): [Confirmed | Corroborated | Suggestive | Clean negative | Unconfirmed reproducibility]
Convergence: [N tiers agree: list them]
```
