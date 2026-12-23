# Research guideline center: why Hebrew summarization models err, and how to fix it

> **Family count (23 Dec 2026).** The paper now counts 25 families: `verb_template_agency_reversal` is treated as a sub-case of `hebrew_root_pattern_confusion`. The code, the data files and the analyses in this folder keep the original 26 names; nothing here was renamed.


**This is the central index for this research thread.** It consolidates every conclusion, every
research lead, and every paper read so far into one place, so a reader doesn't have to reconstruct
the history from six separate READMEs and a chat log.

## The goal, in order (do not reorder)

1. **Diagnose**: find out *why* Hebrew summarization models generate specific morphological/factual
   errors — via direct intervention on the model's internals (causal tracing, activation patching,
   content-level isolation, token-boundary splicing), not just correlation.
2. **Repair**: *only once a cause is diagnosed*, suggest and test a fix matched to that cause's
   category — a BPE tokenization change if the cause is tokenization, activation patching/steering if
   the cause is in activation space, a decoding-time change if the cause is distributed-across-layers,
   or a prompt-side change if the cause is in how the source content is presented.

Sub-goal 2 is conditional on sub-goal 1, not parallel to it — a repair is only meaningful once it is
aimed at a diagnosed cause, which is why the write-up below is ordered diagnosis-first, case by case,
before any repair result.

## TL;DR — where things actually stand

- **No single universal *cause*** has been found, and chasing one would overclaim (see §1.6). What
  *is* universal: a repeatable diagnostic method (causal tracing → content isolation → tokenization
  splicing) that routes any new error into one of a small number of causal categories.
- **Two real errors have been fully diagnosed** (case 1: negation deletion, partially explained;
  case 2: gender/number agreement, nearly completely explained for one article) — and the case 2
  explanation was explicitly tested and found **not** to generalize to 4 new articles.
- **Tokenization fragmentation is a real, causally-confirmed, but not sufficient, contributing
  factor** — proven with a token-ID splicing test that holds the surface text 100% fixed (2 of 4 real
  word pairs showed a real effect; 2 did not).
- **The first repair candidate that touched both diagnosed cases at once**: DoLa-style contrastive
  decoding flipped both case 1 and case 2 from wrong to correct in a forced-candidate scoring test —
  the first intervention in this whole project not scoped to one case. Not yet confirmed in free
  generation or on unseen cases (see §2.2).
- **Activation-space evidence for sub-goal 2's other branch**: a separate pilot found that
  error-family-specific directions exist in hidden-state space (statistically significant,
  permutation p=0.0021) and are *causally steerable* — adding the direction back in reliably induces
  the matching error. The repair direction has now been tested too (§2.1): the opposite-direction
  vector repairs 75% of held-out real gender errors at the clean scale, a +15–25 point lift over both
  baseline and a random control — the second repair candidate in the project, after DoLa, with a
  positive result.
- **Third repair candidate, cheapest and most surprising: prompting works, but only if specific**
  (§2.3). For case 2, a vague "pay attention to gender" instruction does nothing; naming the subject
  and the correct word form gives the single largest effect tested on case 2 so far — a
  non-model-touching, non-content-touching fix. In free generation it sidesteps the risky verb
  rather than resolving it correctly — still zero errors in the output, but a different mechanism
  than the score measures.
- **A third diagnosed case (root-pattern confusion, §2.4) came back a clean negative on both
  accessible models** — reinforcing, not contradicting, the "no shared mechanism" conclusion (this
  replaced an earlier mistaken entity-swap framing, corrected explicitly after the user caught that
  entity-swap isn't Hebrew-specific).
- **A fourth case breaks that negative streak**: construct-state subject simplification (§2.4b) is
  the first case with a mechanism that plausibly generalizes — a real, confirmed frequency prior
  toward generic subjects, only barely overcome by context, with one model (Qwen3-8B) still
  favoring the wrong option at the actual token-level decision point even though its full-phrase
  score looks fine.
- **A fifth case (§2.4c, noun gender swap) is the cleanest negative in the project** — every
  measurement, in-context, zero-context, and at the final-layer token level in both models, favors
  the correct form with no competing signal anywhere.
- **A sixth case (§2.4d, homographic gender error) sits between cases 4 and 5**: a real,
  confirmed, context-free frequency bias toward the error forms exists (like case 4), but it is
  fully overridden once article context and the real single-token decision point are considered
  (like case 5) — and directly rules out a tokenizer-boundary explanation for this specific error.
- **A seventh case (§2.4e, verb-template/בניין agency reversal) is a fourth clean negative**,
  closest in shape to case 5's — no confirmed context-free bias, correct wins at the real
  single-token decision point in both models — but with a longer, more pronounced mid-network
  "wrong option temporarily ahead" wobble in Qwen3-8B than any earlier case showed, though it still
  fully resolves by the final layers.
- **An eighth and final case (§2.4f, morphological connective confusion) is the project's
  strongest direct vulnerability finding**, because — uniquely among all 8 cases — the model
  tested is the one that actually produced the real error, not a proxy for a closed-weight model.
  DictaLM-3.0's real single-token decision point is a near-coin-flip (+0.29 log-prob points, the
  thinnest margin in the project), a genuine context-free bias toward the error is confirmed in
  both models, and Qwen3-8B's logit-lens trace shows the wrong option ahead for almost the entire
  network. **All 7 known Hebrew-morphology error families have now been causally traced at least
  once** (§2.4's inventory table): four clean negatives (cases 3, 5, 6, 7), and two cases with a
  real, confirmed, generalizing-looking bias toward the error (cases 4 and 8 — case 8 confirmed
  directly on the erring model itself).
- **Per explicit direction: before any repair work, push the diagnosis further on the 4
  clean-negative cases, accepting per-category (not universal) causes as a valid outcome (§2.4g).**
  Checked the real erring models' own tokenizers directly (downloadable without running the full
  models) for cases 3, 5, 6, and 7. Case 5 is now confirmed clean on the real model's own
  tokenizer, not just a proxy; case 7 remains clean of a tokenizer explanation too. **Case 3's
  original tokenizer finding was re-verified and sharpened**: GPT-3.5-Turbo's own tokenizer really
  does fragment the correct root (גיבוש) more than the wrong one (גיוס) — a real, directional
  candidate, not just "poor Hebrew coverage in general." **Case 6 splits into two different root
  causes for its two real erring models**: GLM-4.7-Flash's tokenizer has a genuine, newly-found
  systematic gap for the Hebrew letter ם that makes the correct spelling the most fragmented of the
  three candidates (the same directional shape as case 3's finding); Qwen3-14B's tokenizer — now
  confirmed byte-identical to the proxy already tested, not just same-family — rules that
  explanation out, pointing instead to the already-documented frequency bias. This is the clearest
  demonstration yet that "no universal cause" does not mean "no cause" — the same surface error, in
  two different models, can have two genuinely different, individually identifiable causes. **Case
  4's frequency-bias finding was also checked this way, and the honest answer is it can't be
  verified by this method**: its correct/error forms aren't a minimal pair (3 words vs. 1), so a
  tokenizer-level proxy is uninformative about its distributional-frequency mechanism — and this
  environment has no OpenAI API key configured (confirmed directly), so the real check on
  GPT-3.5-Turbo itself isn't currently possible without the user providing API access.
- **A Qwen3-family scaling check (§2.4h)**, run on Qwen3-4B after a direct Qwen3-14B run proved
  impractical (too slow on this environment's network — abandoned by explicit instruction, not a
  dead end). Not a direct confirmation of the real erring model, but a genuine measured trend: on
  case 6's example, the in-context margin shrinks and the zero-context bias grows going from 8B to
  4B; on a new real Qwen3-14B verb-template example (`qwen14b_singers`), Qwen3-4B is the first
  model tested in this category to show a real zero-context bias toward the error at all. Real
  article context still fully overrides it in both cases at 4B, so neither verdict changes — but
  the direction (smaller size, bigger latent bias) is exactly what a real Qwen3-14B run would
  extend further if resumed later.
- **First repair attempt on any of cases 3-8 (§2.2b): DoLa fails on case 8, actively making it
  worse, not just failing to help.** Case 8 was the natural first repair target (the one case
  confirmed directly on the real erring model), and DoLa was the natural first method to try (it
  already flipped both cases 1 and 2). On case 8's real single-token decision point, DoLa flips
  DictaLM-3.0's thin +0.29 correct margin to -1.12 (wrong) and makes Qwen3-8B's +2.19 correct margin
  wrong or degenerate too — the opposite of its effect on cases 1/2. This is a direct,
  generalization-test-shaped negative for the repair side of the project, matching case 2's own
  diagnosis-generalization negative in shape: **a repair method validated on two cases does not
  automatically transfer to a third, even one with a superficially similar "thin-margin,
  late-resolving" signature** — repair, like cause, may need to be matched per-category, not applied
  uniformly once validated anywhere.
- **Second repair attempt on case 8 (§2.2c): activation steering also fails, for a different,
  more diagnostic reason than DoLa.** Steering's own prerequisite causality check (does the vector
  selectively induce the target error on a fresh sentence, the way §2.1's gender vector did?) fails
  outright — at usable scale the vector does nothing, at higher scale it just breaks fluency, and a
  norm-matched random vector behaves identically. In the real behavioral test (repeat an
  already-erroneous sentence, see if steering flips it back), neither the targeted vector nor the
  random control ever repairs the error, at any scale. Root cause: unlike `verb_gender_swap`'s
  vector (averaged over 10 real examples), `morphological_connective_confusion` has only **one**
  cataloged real example — case 8 itself — so there is no averaging to cancel per-sentence
  idiosyncrasy out of the vector; it isn't validated as causal at all, let alone as a repair. **Case
  8 has now had two repair attempts, both clean negatives, each failing for a different, identified
  reason** — not yet a working repair for the project's strongest-confirmed diagnosis.
- **First causal trace of a previously-untraced error category (case 9, full writeup in
  `causal_tracing_pilot/README.md`): evidentiality source-attribution collapse.** Of the 17
  Hebrew-specific `CorrectnessErrorTypes`, only 7 had ever been causally traced before this; this
  closes an 8th. Real error: Ministral-3-14B turned a reported, uncharged allegation ("דווח כי
  איים", it was reported that he threatened) into a flat, escalated false claim ("הורשע באיומים",
  he was convicted of threats). The initial test (on a trimmed, single-story premise) came back a
  clean negative: both proxies preferred the correct, hedged form in context, and context actively
  corrected a context-free bias toward the error rather than merely failing to cause it — leaving a
  named but untested lead, that this might be a document-compression/attention failure specific to
  the real article's length (9 unrelated stories compressed to 1-2 sentences, not the single-story
  trimmed version tested). **Follow-up (prompted by the same "don't move on from an unresolved
  case" pushback as case 11): re-ran the identical fork under the real, full, untrimmed 9-story
  article instead of the trimmed stand-in.** On Qwen3-8B this produced a complete reversal — from
  +2.56 (correct) on the trimmed premise to **−11.40 (error)** under the real compression load, a
  13.96-point swing, with the asymmetry itself diagnostic (the correct form's logprob collapses
  under the longer context while the error's actually improves). DictaLM-3.0 shows the same
  direction but a far smaller magnitude. **The compression hypothesis is no longer speculation — it's
  a measured, reproduced causal effect on one of the two proxies**, even though it isn't a
  confirmation on Ministral-3-14B's own weights (unavailable).
- **A second previously-untraced category closed (case 10, full writeup in
  `causal_tracing_pilot/README.md`): specificity_shift_errors, and this one is a genuine positive
  causal confirmation, directly on the real erring model.** Real error: `dicta-il/dictalm2.0-
  instruct` (open-weight, tested directly — no proxy caveat needed) turned Eyal Golan's hoped-for
  general "the character" (את האופי) into a specific, possessive-fused "his character" (אופיו),
  asserting Gefen presently has a trait he doesn't. On the real erring model, article context
  measurably *flips* the model's preference from the correct general form (context-free) to the
  erroneous fused form (in-context) — a genuine, directly-confirmed cause, only the 4th case (after
  1, 2, 8) with this kind of direct positive confirmation on the model that actually made the
  mistake. The effect doesn't transfer to Qwen3-8B, which prefers the correct form throughout —
  another instance of this project's recurring "not a shared mechanism" finding.
- **A third previously-untraced category closed (case 11, full writeup in
  `causal_tracing_pilot/README.md`): directional_preposition_swap.** Real error: Qwen3.8-Flash
  reversed a single bound preposition letter (מ-/ל-) in a Jerusalem-neighborhood article, turning
  "destined to be subtracted **from** the city" into "destined to be subtracted **to** the city" —
  the same single-bound-letter shape as cases 6 and 8. First pass looked like the cleanest negative
  of the session: both proxies prefer the correct direction strongly and monotonically, context-free
  and in-context. **A follow-up deep-dive changed that** (user pushback on moving to a new category
  before the current one was actually resolved — fair, since a clean negative on two substitute
  models isn't the same as explaining the real model's mistake): (1) re-tokenizing with the leading
  space the word actually has in real text (the original bare-word check lacked one) shows the ל
  clitic is **fused**, not isolated as previously logged in `cross_model_root_cause/README.md` — a
  real correction to that document's tokenizer-fragmentation table, reopening fragmentation as a live
  candidate; (2) conditioning on the real model's own extra inserted word ("בעתיד") measurably shifts
  Qwen3-8B's preference toward the error (−1.07), though not far enough to flip it, and has no effect
  on DictaLM-3.0. Neither lead is a confirmed cause on its own — that would need Qwen3.8-Flash's own
  weights — but "two partial, real leads" is a materially different, and more honest, place to leave
  this than the original clean-negative verdict. **10 Hebrew-specific categories now diagnosed, 7 of
  17 remain untraced.**
- **A dedicated research pass on root-cause methodology itself** (full report:
  `../../reports/LLM root cause diagnosis protocols.md`) surveyed the published state of the art for
  tracing an LLM error to training data, tokenizer, training process, or architecture, split by
  what access level each technique needs (black-box API vs. gray-box logprobs vs. full white-box
  weights/hooks). Headline finding: the field's own go-to localization methods (causal tracing,
  influence functions, MoE expert-routing analysis) are now shown by the literature itself to be
  unstable or uncorrelated with true cause, so single-method "clean negatives" should not be read
  as confirmed innocence. No published work root-causes a Hebrew morphological/agreement error at
  all. The report proposes a 7-tier decision tree (decoding-noise control → tokenizer gold-alignment
  → black-box minimal pairs → capability-vs-elicitation → cross-tier confidence signature →
  fine-tuning glass-ceiling probe → open-proxy circuit tracing), requiring convergence across ≥2
  tiers before calling anything confirmed, plus four concrete original-contribution proposals this
  project is positioned to make (a Hebrew ARETA-style error classifier; the first causal circuit
  study of Hebrew/Semitic agreement; the first morphosyntax application of capability-vs-elicitation
  testing; a formalized multi-tier triangulation protocol).
- **Applying the new protocol's cheapest tiers directly to cases 3, 5, 7, 11** (full writeup in
  `causal_tracing_pilot/README.md`'s new section): live-queried the real/closest-available models
  via OpenRouter for the first time in this project (an API key previously wasn't configured).
  Tier 0 (decoding-noise control) and Tier 3 (capability-vs-elicitation) both came back negative for
  all four — **none of the four errors reproduced today**, under the original prompt or a generic
  precision instruction, including on gpt-oss-20B and Qwen3.8-Flash themselves (the real erring
  models for cases 5 and 11, queried directly rather than via proxy). A redone, properly-calibrated
  tokenizer check for case 11 (the first attempt's wrapper overhead had swamped the signal) finds the
  real Qwen3.8-Flash endpoint fragments the critical Hebrew phrase *more* than the Qwen3-8B proxy
  already showed it to — an indirect but genuine corroboration, not a resolution, of the open
  proxy-tokenizer question flagged in `cross_model_root_cause/README.md`. Read together: these four
  errors look like low-probability, non-sticky failures rather than stable per-model defects.

---

## Part 0 — Next leads for the paper (novelty round 3, 2026-12-18)

Full report: [`reports/Novel research leads for MorphEvalHeb 3.md`](../../reports/Novel%20research%20leads%20for%20MorphEvalHeb%203.md);
notes in `research_notes/Novel research leads for MorphEvalHeb 3/` (novelty landscape 2025–2026, single-error and
real-error gap, interpretability and error origin, generalization and applications). Builds on rounds 1–2
(`reports/Novel research leads for MorphEvalHeb.md`, `... 2.md`); leads already done in the paper are not repeated.

**Main finding.** No 2025–2026 work found that scoops the paper. The defensible claim is "to our knowledge, the first
automatic, trained, morphology-typed summary-factuality verifier for a Semitic language". The remaining novelty is to
measure the two admitted weaknesses (12% recall on one wrong word; 7.5% on 333 real erroneous summaries from 15 models; 9.1% on the older 265) **per error family**, then fix
them, judged on real errors only.

| Rank | Lead | Effort | Status |
|---|---|---|---|
| 1 | Per-family synthetic-to-real gap table (injected vs 265 real errors, Wilson CIs) | hours | **done** (`docs/experiments.md` §25): gap is uniform across families and tracks errors per summary (1 error 4.8%, 2 → 12%, 3 → 20%) |
| 2 | "MorphBUMP": per-family one-wrong-word recall at 5% FPR + faithful-rewrite false alarms, adding the GPT-5.4-mini judge; 1→2→4→8 error curve | 1–3 days, small API cost | **done** (`docs/experiments.md` §26): at 5% gold false alarms, one wrong word: MorphEvalHeb 13%, Jev 22% (numbers/entities), FactCG/SummaC ≈ chance, judge has no 5% operating point; MorphEvalHeb 13→16→47→95% with edit count and 0.5% false alarms on rewrites |
| 3 | Value Zeroing (94.7% top-1 localization, `docs/experiments.md` §12j) into the paper, checked on real errors | 1 day | run on synthetic only |
| 4 | Root-cause battery with fair controls (`battery/controls_fair.py`) + a second model | 1–2 days | scaffolded |
| 5 | Native human real-error set (~250 errors + ~150 jury-cleared faithful sentences, 2 annotators, κ) | 1–2 weeks | not started; start first |
| 6 | Prior-vs-context Δ white-box detector, fused with the verifier (validate on held-out items/model) | hours–1 day | not started |
| 7 | Single-error training study: 2×2 {ρ=0.9, mixed ρ} × {CE, CE+margin}, span head, hard single-edit mining, 3 seeds | ~1 GPU-day/arm | not started |
| 8 | Natural hard negatives (generator runner-up forms; words copied from another article sentence) as arms of 7 | cheap after 6 | not started |
| 9 | Rigor for the internals appendix: shuffled-label erasure, LEACE, 3 seeds, deletion check | 2–3 days | not started |
| 10 | TrueTeacher-He: jury-labeled real Hebrew summaries in training | 1–2 weeks | follow-up |

**Follow-up papers (not this one):** MorphEvalAr (XL-Sum Arabic, filter first), morphology-aware HeSum filtering,
numeral gender-polarity family, localized one-word repair, Hebrew gender-agreement mechanism study.

**Claims to keep out of the paper:** "first minimal-pair benchmark" (BUMP), "first synthetic-negative checker"
(FactCC…FactCG), "first low-resource faithfulness evaluation" (ParaWeave, AraHalluEval), "small checkers beat LLM
judges" in general, "errors are context-induced" before the fair-control run, any Δ AUROC on the discovery items,
"circuit" language, severity rankings.

**Related work to add:** AraHalluEval (2509.04656), Halluscoring 2026 (2609.38355), ParaWeave (2611.35264),
FaithBench (2410.13210), SummEdits (2305.14540), SummExecEdit (2412.13378), Ramprasad & Wallace (2411.16638),
BUMP (2212.09955). Several 2026 numbers come from abstracts only; verify against the PDFs before citing.

### Part 0b — Triage of seven external leads (round 4, 2026-12-20)

Full report: [`reports/Novel research leads for MorphEvalHeb 4.md`](../../reports/Novel%20research%20leads%20for%20MorphEvalHeb%204.md).
Input: an external review proposing seven directions and a reframing of the paper around "morphological blind
spots". Round 3's order stands; this round inserts two new experiments and two arms.

| # | Proposed direction | Verdict | Where it lands |
|---|---|---|---|
| 1 | Morphological information density (same wrong fact as entity / free pronoun / suffix / suffix + entity) | **New, run now** | "MorphDense" factorial, with #4 |
| 2 | Generator × judge blind-spot matrix | **New, blocked**: all 525 catalog findings were found by an LLM judge, so errors judges cannot see are missing | Pilot now: forced choice on the 84 verified audit pairs; full matrix after the human set |
| 3 | Counterfactual contrastive training (4-term loss) | Same as round-3 lead 7 | Adds one arm: **document-side counterfactuals** (edit the article so the same summary flips label) |
| 4 | Grammatical vs factual 2×2 with human judgments | **New, run now** | MorphDense factorial; run the summary-only shortcut audit first |
| 5 | Translation information loss | Mostly done (`docs/experiments.md` §15, §17, paper appendix) | One addition: morphology-preserving translation recovery test. Collisions (9.4%) cap paired accuracy at ~95%, so they do not explain the 0.80 AUC |
| 6 | Mechanistic study across training regimes | Same as round-3 leads 7 + 9 | Adds regime arms: single-error only / multi-error only / mixed, then re-run erasure and patching |
| 7 | Hebrew → Arabic transfer | Follow-up paper (MorphEvalAr), unchanged | — |

**Updated order.** (1) Native human set, now also labeling grammaticality separately and reading some summaries in
full; (2) summary-only shortcut audit of the verifier (hours; proposed in the post-training report, never run);
(3) MorphDense factorial on short sources, scored by paired accuracy, about 300 item sets, native-validated, with
KibutzR's subword coreference chains (ACL 2026, 2026.acl-long.488) as a source of natural items; (4) judge
forced-choice pilot on the 84 pairs; (5) round-3 lead 7 with the two new arms; (6) translation recovery test.

**Design constraint from our own results.** One-word edits inside full summaries are at the floor for every metric
(`docs/experiments.md` §26), and sentence-level scoring makes it worse (§27: 6% vs 13%). MorphDense must use short
sources and one-sentence claims, or all encodings will tie at the floor.

**Reframing.** The "blind spot shared by every evaluator" half is supported today (§25–§27). "Shared by summarizers
and judges" and "mitigated by counterfactual learning" are not shown yet; keep the current title until the human set
and the training study report.

**Results of the first three experiments (2026-12-20, `docs/experiments.md` §28–§30).**

| Experiment | Result |
|---|---|
| Summary-only audit (§28) | On the Injected part the verifier does not use the article: with a wrong article AUC is 0.96 and 99% of faithful summaries are accepted; unrelated article sentences are accepted 94%. On the Natural part it is source-grounded (AUC 0.69 without the right article). |
| MorphDense pilot (§29) | Scorers that are perfect on a wrong name lose 9–34 points when the same fact is in a pronoun or suffix. LLM judges reject 36–97% of faithful claims with broken agreement. MorphEvalHeb rejects nearly all short-source items, so it cannot be scored here. |
| Judge pilot (§30) | Five LLM judges jointly miss 22 of 79 verified real errors (5.5 expected if independent). Self-judging effect only for gpt-oss-20B (11/12 vs 39/67, p = 0.047). |

Consequence for the order of work: the source-grounding retrain arm (mismatched-article negatives, document-side
counterfactuals) moves up next to round-3 lead 7, with §28 as its acceptance test.

**Status change in the round-3 table:** sentence-level (worst-sentence) scoring as a single-error fix was tested and
is negative (§27); the fix has to be learned (lead 7).

---

## Part 1 — Diagnosis: what causes the errors

### 1.1 The cross-model pattern (correlational starting point)

**[`cross_model_root_cause/README.md`](cross_model_root_cause/README.md)** — analysis of 501 confirmed
findings across 14 models (2023–2026 generations, every major lab). Gender/number agreement and
possessive-clitic errors are the #1 or #2 error category for **every** model with enough findings to
rank (11/11), regardless of lab, scale, or Hebrew-specialization. No model studied has a
morphology-aware Hebrew tokenizer; even DictaLM 2.0's Hebrew-extended vocabulary only cuts
tokens/Hebrew-word from 5.78→2.76, still far from a 1-token ideal. This motivated tokenization as the
first suspect, and the targeted causal test in §1.4.

### 1.2 Case 1 — negation deletion (DictaLM-3.0-1.7B)

Real article: source says Hawkins **had not** beaten O'Sullivan in 10 matches over 14 years; the
model's generated summary drops the negation. Diagnostic path (full detail in
[`causal_tracing_pilot/README.md`](causal_tracing_pilot/README.md)):

- Ruled out: a cascading error from an unrelated mistake earlier in the same summary; a single
  dominant layer (the effect is distributed, layers accumulate it gradually).
- Logit-lens classification: an "enrichment-type" error (the model never retrieves-then-loses the
  right answer; it never represents it as dominant at any layer) — not an "extraction-type" failure.
- **Content-level isolation (sentence removal)**: one source sentence — which duplicates text the
  model had *already generated itself* earlier in the same summary — is the single biggest
  contributor (removing it alone: baseline diff −0.38 → +0.49, correct). But unlike case 2, this does
  **not** resolve into a clean additive account: removing *additional* sentences on top of that one
  sometimes makes the result **worse** (e.g. removing a semantically-irrelevant boilerplate line hurts,
  not helps). Isolating just the one target sentence alone gives the strongest result (+1.45).
- **Conclusion: a real, partial causal account.** One major, identified contributor; real
  sentence-to-sentence interaction effects that were not further decomposed.

### 1.3 Case 2 — gender/number agreement (Qwen3-8B, Sarah Kafri biography)

Model prefers "**they** immigrated" (plural, wrong) over "**she** immigrated" (feminine singular,
correct — matches the source). Full diagnostic path in
[`causal_tracing_pilot/README.md`](causal_tracing_pilot/README.md):

- Ruled out: a context-independent frequency weakness of the feminine form (falsified — it *wins* in
  a zero-context test); a competing morphological reading of the subject's surname (falsified, after
  catching and fixing one real methodological bug — a comparison that had accidentally dropped the
  article from context); a pure article-length/distance effect (falsified — the bias appears sharply
  at one specific paragraph, not gradually).
- **Content-level isolation (paragraph removal)**: four specific paragraphs — all sharing one semantic
  property (each mentions another person or group alongside the subject) — together account for
  essentially the entire effect. One paragraph is dominant and *necessary* (removing it alone: 58% of
  the bias gone, −3.16 → −1.32); the other three are smaller and mutually interchangeable (any one of
  them, removed in addition, finishes the job); removing all four together gives the strongest correct
  result (+4.87).
- **Conclusion: a nearly complete causal account — for this one article.** This is the most complete
  diagnosis in the project.
- **Generalization test (explicitly requested, run on 4 new real articles)**: the mechanism does
  **not** reproduce — all 4 new articles (including two structurally very similar to Kafri's, e.g. a
  founder "with a group of women") produced the **correct** form. The Kafri control reproduced its own
  known bias exactly in the same test, confirming this is a real negative result, not a measurement
  artifact.

  | Article | Structural similarity to Kafri | diff (fem − plural) | Result |
  |---|---|---|---|
  | Sarah Kafri (control) | — | −3.01 | **plural (wrong)** |
  | Olivia Wilde | family of journalists/writers | +0.45 | correct |
  | Aida Touma-Sliman | founded org "with a group of women" | +8.04 | correct |
  | Linor Abargil | weak similarity | +14.48 | correct |
  | Yael Sharir | weak similarity | +6.01 | correct |

### 1.4 Direct causal test of tokenization (not just correlation)

**[`cross_model_root_cause/README.md`, §"2a-verify-causal-2"](cross_model_root_cause/README.md)** —
the earlier cross-model pattern (§1.1) only *correlated* tokenizer fragmentation with error rate. This
test makes it causal: since BPE models process token **IDs**, a different, equally-valid sequence of
real vocabulary token IDs can be hand-built that decodes to the **exact same string** — holding the
text 100% fixed while changing only where the internal segmentation boundary falls.

| Word | Natural segmentation | Forced segmentation | Effect size |
|---|---|---|---|
| ציירת (tzayeret, "painter," fused) | preference diff −6.02 | −0.03 | **large (≈6.0)** |
| עובדת (ovedet, "worker," reverse test: isolated→forced-fused) | +10.52 | −0.24 | **large (≈10.8)** |
| זמרת (zameret, "singer," fused) | +4.25 | +2.08 | small, wrong direction |
| מנהלת (menahelet, "manager," fused) | +13.82 | +12.77 | negligible |
| טלפון (telephone, neutral control) | −17.535 | −20.430 | **≈2.9** (generic retokenization cost) |

**Conclusion**: 2 of 4 real fused words showed an effect clearly exceeding the ≈2.9-point generic
cost of forcing any alternate tokenization (the neutral control) — the first genuinely causal
demonstration in this project that tokenization fragmentation can tip an agreement decision. The
other 2 did not. **Tokenization is a real, confirmed contributing factor, not a sufficient one on its
own** — consistent with, and now strengthening, the earlier correlational finding.

### 1.5 Activation-space evidence: do error types live in distinguishable directions?

**[`representation_geometry_pilot/README.md`](representation_geometry_pilot/README.md)** (N=27
real, previously-confirmed errors across 7 taxonomy families, DictaLM-3.0-1.7B). A simple linear
probe for "is this sentence wrong" is weak (~65% best layer) — there is **no** single generic "this is
wrong" direction cleanly decodable from pooled hidden states. But the *shift vector*
`d = h(erroneous) − h(faithful)` reliably points in a more similar direction for two sentences sharing
an error **family** than for two sentences from different families, even on completely unrelated
topics — within/between-family cosine-similarity gap = +0.096 (all 7 families, permutation p=0.0021),
peaking at **layer 24 of 28**. A dedicated robustness check ruled out "this is just topic/genre
overlap" as the explanation. **Conclusion: morphological error types have their own distinguishable
geometric signature**, not just a shared "something is off" signal — direct support for the
activation-space branch of the goal's parenthetical ("if it's activation space we can do activation
patching").

### 1.6 Cross-case synthesis and the reframe: "diagnose, then repair," not "one universal cause"

Eleven specific hypotheses were tested across the cases above. What's genuinely common to both: the
causal signal **accumulates gradually across many mid-to-late layers in both cases** — no single
dominant layer, in either case. What's genuinely *not* common: case 2's complete content-level
explanation does not transfer to case 1, nor to 4 new articles for case 2 itself.

This matches a known result in the broader model-editing literature: Hase et al. (2023) found that
the layer causal tracing localizes a fact to is **not correlated with** the layer that successfully
edits it — a single universal mechanism is not the normal finding in this field. Accordingly, the
goal is **not** "find one universal cause" but: a universal *diagnostic method*, applied case by case,
feeding a repair matched to whatever category each case's diagnosis lands in.

---

## Part 2 — Repair: what actually removes the error, once diagnosed

### 2.1 Activation steering — induces the error, and now confirmed to repair it too

**[`activation_steering_pilot/README.md`](activation_steering_pilot/README.md)**. Built directly on
§1.5's finding: the `verb_gender_swap` family's mean difference vector, added back into the model at
layer 24 during generation, **causally and selectively induces exactly that error** — e.g. בדק (he
checked) → בדקה (she checked) — while a norm-matched random vector at the same scale has no effect at
all (ruling out "any big perturbation breaks grammar"). A later, quantitative, balanced-training-data
version confirmed this is bidirectional and bidirection-selective (masc→fem and fem→masc vectors each
only flip their own direction, never the other; random vector never flips gender; f2m vs. random
p=0.011). One caveat found honestly: the flip is not always a single-word edit — it often re-genders
the whole referent (pronoun + verb + adjectives together), suggesting the vector behaves more like "the
subject is male/female" than a narrow agreement-only signal.

**Repair direction, now run (`steer_repair_test.py`)**: the same vectors, applied in the *opposite*
direction to 20 held-out sentences that already contain a real injected gender error, repair the error
75% of the time at scale x4 (vs. 55% baseline self-correction and 55% for a norm-matched random
control at the same scale) — a genuine, direction-specific +15–25 point lift, not an artifact of
perturbation size (ruled out the same way as the inducing-direction test: the random control doesn't
reproduce the lift, and collapses at higher scale exactly like the repair vector eventually does too).
Full table and honest caveats (chief one: the model already self-corrects over half these errors with
no intervention at all, so this tests *added lift*, not whether steering can fix errors the model
can't already fix on its own) in `activation_steering_pilot/README.md`'s "Repair-direction test"
section. §2.5 item 1 is accordingly no longer open.

### 2.2 DoLa decoding repair test — the first intervention to touch both cases (`causal_tracing_pilot/exp27`, `exp28`)

Matched directly to §1.6's one cross-case finding (gradual, distributed-across-layers signal in both
cases): DoLa (Chuang et al. 2024) contrasts an early/middle layer's next-token distribution against the
final layer's, per token, training-free.

Tested on the exact same forced-candidate comparisons already used for each case's baseline, no
content editing:

| | Case 1 (negation) | Case 2 (agreement) |
|---|---|---|
| Plain model | **wrong** (diff −0.53) | **wrong** (diff −0.30) |
| DoLa core mechanism (plausibility filter off) | **correct** (diff +1.27, shift +1.80) | **correct** (diff +3.83, shift +4.13) |

**This is the first repair signal in the project to flip more than one case.** Important honest
caveats, not smoothed over:
- The paper's own plausibility filter (which discards candidate tokens the final layer considers
  implausible), run as published, produced `-inf` for the correct continuation in **both** cases —
  because this project's method scores a pre-fixed forced continuation, and DoLa's filter is designed
  for free generation where it only ever has to consider its own top candidates. The positive result
  above is the core contrastive mechanism with that filter switched off, not the full paper recipe
  verbatim.
- Not yet confirmed on **free generation** of the actual summary text (only on forced two-candidate
  scoring) — the confirmation step (using HF's official `dola_layers` implementation) was paused
  because it requires `trust_remote_code=True` to fetch code from an external Hugging Face repo at
  call time; this was flagged as a real security decision rather than run silently, and the user chose
  to defer it.
- n=2 cases, no generalization test yet (unlike case 2's diagnosis, which *was* generalization-tested
  and found wanting) — this repair's own generalization status is unknown, not negative.

**Update — generalization now tested, and found wanting (§2.2b).** Run directly on case 8 (the one
case confirmed on the actual erring model), matched deliberately because case 8's own diagnosis has
the same "thin margin, late-resolving across layers" shape DoLa exploited in cases 1/2. Result: a
clean negative, and a sharper one than a simple "didn't help" — DoLa actively flips DictaLM-3.0's
correct (if thin, +0.29) preference to wrong (-1.12) at the real single-token decision point, and
does the same or worse to Qwen3-8B. Full detail, including why the mechanism works in the opposite
direction here (case 8's bias is persistent and early-forming, not a shared surface heuristic DoLa
can contrast away), in [`causal_tracing_pilot/README.md`, §"Repair attempt, case
8"](causal_tracing_pilot/README.md). §2.5 item 5 ("any repair test's own generalization check") is
accordingly no longer fully open — DoLa specifically has now been checked, and failed.

### 2.2c Activation steering, also tried on case 8 — a second clean negative, for a different reason

The next-best-matched candidate after DoLa (§2.1's steering vectors are already confirmed causal and
repair-capable for `verb_gender_swap`) — but it fails too, and the *why* is itself informative. Full
detail in [`causal_tracing_pilot/README.md`, §"Repair attempt, case 8 (continued): activation
steering"](causal_tracing_pilot/README.md). `morphological_connective_confusion` has only one real
example in this project's taxonomy (case 8 itself), so the "family vector" here degenerates to one
real sentence's own hidden-state difference — and it fails its own prerequisite causality check
(§2.1's induce-direction sanity test): it does nothing at usable scale and breaks fluency at higher
scale, indistinguishable from a norm-matched random vector. In the real repair-direction behavioral
test (repeat an already-erroneous sentence; does steering flip it back correct?), neither the
targeted vector nor the random control repairs the error at any scale tested. **Case 8 — the
project's strongest-confirmed diagnosis — has now had two repair attempts, both clean negatives, each
failing for a different, explained reason**: DoLa because it contrasts away part of a real late-layer
correction; steering because the instrument itself was never validated as causal, since it can't be
averaged from more than one real example. This is a direct, concrete illustration of this project's
own §1.5 finding: the error-family direction result is a *statistical* regularity over several
examples, not a guarantee for any single raw difference vector on its own.

### 2.3 What the published literature offers for each repair category (verified against full papers, not snippets, and updated against the full 68-paper pull in Part 4 — not just the original 6)

Full detail on the original 6-paper pass, including two corrections to earlier search-snippet-based
claims, lives in [`causal_tracing_pilot/README.md`, §"What the published literature offers for each
repair category"](causal_tracing_pilot/README.md). The broader Part 4 literature read surfaced several
more directly relevant methods that pass should be read together with — folded in below rather than
left sitting in the catalog:

- **Tokenizer-side** (if the cause is fragmentation, §1.4): MorphBPE and SPLINTER both require
  training a new tokenizer *and* model from scratch — neither is a drop-in fix for an already-trained
  model, and neither reports gender/number agreement accuracy. The one strong piece of real evidence
  is a Spanish morphology-aware-tokenization paper (EMNLP 2025): a genuine **+6.2-point** agreement-accuracy
  gain from tokenizer-only changes — but it's concatenative-only, which breaks for Hebrew's
  non-concatenative (root-and-template) morphology without an extra linearization step.
  **From the broader pull**: "Explicit Morphological Knowledge Improves Hebrew PLMs" and "Getting the
  ##life out of living" both independently confirm, specifically for Hebrew, that standard
  tokenization misaligns with morphemes — supporting evidence, but both measure per-token feature
  tagging, not cross-token agreement, same gap as the original 6. "Beyond N-Grams" adds a sharper,
  Hebrew-specific warning: tokenization choice alone can flip a measurement from negative to positive
  correlation with human judgment (ROUGE-L: −0.23→+0.08), meaning any steering/repair signal derived
  from a poorly-tokenized representation risks being unreliable on its own terms, independent of
  whether the repair "works." "One Tokenizer To Rule Them All" is a genuine counter-consideration
  against the working assumption that a narrower Hebrew-specific vocabulary is strictly better — a
  broader multilingual tokenizer measurably improved Hebrew adaptation quality (~4× continued-pretraining
  win-rate) in its own tests, though not on agreement accuracy specifically. "Parsing Morphologically
  Rich Languages" and "What's Wrong with Hebrew NLP" are historical (pre-neural) precedent for exactly
  this project's own §1.4 conclusion: single-axis tokenization fixes are real but insufficient alone for
  Hebrew, consistently, across three decades of work.
- **Activation-side** (if the cause is distributed-across-layers or geometry, §1.5/1.6): DoLa (used
  directly above), Inference-Time Intervention (ITI — never tested below ~300 examples, so no direct
  evidence it works at this project's scale of 2–10 cases), and a subject-verb-agreement circuits paper
  whose method *shape* (locate a causal head → extract a direction → inject it) transfers as a recipe,
  but whose own claims are English/Spanish-only, number-only (no gender), and purely diagnostic (never
  tested as an accuracy-improving repair) — this was initially overclaimed from a thin search snippet
  and corrected after reading the full paper.
  **From the broader pull**: "Adaptive Activation Steering" (ACT) is a direct, concrete upgrade path
  for §2.1's pilot — it replaces one static mean-difference vector with *multiple*, per-category
  directions plus a trained probe that adaptively scales steering intensity per token, and reports this
  beats single-vector ITI/RepE baselines; worth building once more than one Hebrew error family has
  its own labeled data. The Tuned Lens paper is a direct methodological correction to watch for: it
  shows the naive logit lens (used throughout this project's case 1/case 2 layer tracing) carries
  measurable systematic bias on some architectures, and recommends validating any apparent layer
  trajectory with a causal check — which this project does via activation patching, but the paper is
  worth citing explicitly as the reason that step isn't optional. "CCL-XCoT" gives a sharp, falsifiable
  layer-localization prediction — language-specific morphology/syntax should live in *early* layers
  (0–8 of 27 in its own tested model), cross-lingual/factual transfer in *mid* layers — directly
  testable against this project's own case 1/case 2 patching sweeps (which so far found effects
  accumulating from the *mid-to-late* layers onward, a potential tension worth checking explicitly
  rather than leaving unexamined).
- **Prompt-side** (if the cause is in how source content is presented, as in case 2): now tested
  (`causal_tracing_pilot/exp30_prompt_repair_case2.py`) — a vague "pay attention to gender"
  instruction does nothing (+0.01 shift); naming the actual subject and giving the correct word form
  gives the largest single-lever effect tested on case 2 so far (+1.77 shift, flips wrong→correct).
  Specificity, not just mentioning gender, is what matters. In free generation the model sidesteps
  the risky verb rather than resolving it correctly — zero errors either way, but a different
  mechanism than the forced-choice score measures.
  **From the broader pull**: "Faithfulness-Aware Decoding Strategies" is a relevant confound to rule
  out before any of the above — it shows decoding strategy alone (beam search vs. nucleus sampling)
  measurably changes faithfulness with identical weights, so a cheap check (does switching decoding
  strategy alone already fix a given cataloged error?) belongs before attributing that error to a
  representational or tokenization cause.

### 2.4 A third error category, diagnosed — corrected to stay Hebrew-morphology-specific

**Correction, recorded rather than silently fixed**: this section originally proposed
entity-swap/retrieval-binding failures (e.g. a model confusing "the Metropolitan Police" with
"Manchester Metropolitan Police") as the third category. The user correctly caught that this is
**not Hebrew-specific** — generic entity-attractor confusion happens identically in any language
and doesn't engage Hebrew morphology at all, the actual subject of this research thread. That line
was dropped before any model was run on it. Induction Heads, "Do I Know This Entity?", and ReDeEP
(the three papers proposed for it) remain genuinely useful methods for a *separate*,
entity-swap-focused investigation — just not this one.

**What replaces it**: `hebrew_root_pattern_confusion` — a category already named in this project's
own taxonomy (`representation_geometry_pilot/dataset.py`) but never causally traced until now.
Full write-up: [`causal_tracing_pilot/README.md`, §"Case 3"](causal_tracing_pilot/README.md). A
real GPT-3.5-Turbo error confuses two unrelated triliteral roots — לגבש (ג-ב-ש, "to formulate") and
גיוס (ג-י-ס, "recruitment") — same בניין, same pattern, confused purely because they share letters
and sound similar. No analog in a concatenative language; genuinely about Hebrew's root-and-template
morphology.

**Result: a clean negative, the same shape as case 2's generalization test.** GPT-3.5-Turbo is
closed-weight, so this was tested on the two open-weight models this project can inspect
(DictaLM-3.0, Qwen3-8B): neither reproduces the error, and both strongly prefer the correct root at
every stage tested — in the article's context (+7 to +10 log-prob points), with zero context at all
(+8.6 to +13.5 points), and at every single layer of a logit-lens trace (correct out-ranks wrong from
layer 1 onward in both models). A correlational check (GPT-3.5-Turbo's own `cl100k_base` tokenizer,
inspected directly via `tiktoken` since weights aren't accessible) found it fragments both roots far
more severely than either open model's tokenizer (6–5 raw pieces vs. 3 clean subword tokens) — a
plausible explanation, not a proof, for why this looks like a model-specific quirk rather than a
shared Hebrew-LLM vulnerability. This adds a third data point to §1.6's standing conclusion: no
single mechanism recurs across cases or models.

**Coverage inventory, since case 2/case 3 alone only touched 2 of 7 known Hebrew-morphology error
families** (`representation_geometry_pilot/dataset.py`'s own taxonomy) — note case 1 (negation
deletion) isn't actually morphological either (dropping a free particle is a semantic/factual
omission, not word-internal structure), so strictly only case 2 and case 4 below are in-scope
diagnoses so far:

| Category | Real examples available | Status |
|---|---|---|
| verb_gender_swap | 10 | Diagnosed once (case 2) — complete for one article, doesn't generalize |
| noun_gender_swap | 7 | Diagnosed once (case 5) — clean negative, strongest "no shared vulnerability" result so far |
| homographic_gender_errors | 3 | Diagnosed once (case 6) — negative, but a real latent frequency bias is overridden by context |
| hebrew_root_pattern_confusion | 2 | Diagnosed once (case 3) — negative, doesn't reproduce |
| verb_template_agency_reversal | 2 | Diagnosed once (case 7) — negative, but Qwen3-8B shows a sustained mid-network wobble |
| construct_state_confusion | 2 | Diagnosed once (case 4, below) |
| morphological_connective_confusion | 1 | Diagnosed once (case 8) — confirmed on the actual erring model, a near-coin-flip |

**All 7 known Hebrew-morphology error families have now been causally traced at least once.**

### 2.4b A fourth case, with the most complete mechanism found so far: construct-state (סמיכות) simplification

Full write-up: [`causal_tracing_pilot/README.md`, §"Case 4"](causal_tracing_pilot/README.md). Same
article as case 3 (GPT-3.5-Turbo, doc_id `business-11034367`), so no new screening was needed. The
premise's agent is a construct-state compound, "ועדי העובדים וההסתדרות" ("the workers' committees
and the Histadrut"); the generated summary simplifies it to the generic "העובדים" ("the workers").

**Result: unlike cases 2 and 3, this produced an actual generalizable-looking mechanism, not just
another negative.** Neither accessible model reproduces the error (both omit the risky sentence
rather than commit to either phrasing — the same avoidance seen in case 2's prompt-repair
free-generation check). But the zero-context test, unlike case 2's falsified frequency hypothesis,
**confirms** a real, large, context-independent prior favoring the generic subject (Qwen3-8B: −45.2
points with no article at all) that full-article context only barely overcomes (+3.5 final margin
for Qwen3-8B — a 48.7-point swing to a thin win). More strikingly, a logit-lens trace at the actual
token-level decision point (not the aggregate full-phrase score) shows Qwen3-8B's wrong option
outranking the correct one at **every single layer, including the final one** — the opposite of
what its own full-phrase score says, and a genuine risk the full-phrase measurement alone would
have missed. This is the first case in the project whose mechanism (a frequency prior vs. a
context-driven correction, and whether that correction survives all the way to the token-level
decision) looks like it could plausibly generalize to other construct-state subjects — not proven
for GPT-3.5-Turbo specifically, but a real step up from "one-off, non-generalizing" (case 2) or "no
error to explain" (case 3).

### 2.4c A fifth case: the cleanest negative yet (noun gender swap)

Full write-up: [`causal_tracing_pilot/README.md`, §"Case 5"](causal_tracing_pilot/README.md). A
gpt-oss-20B error on a real Holocaust-survivor feature article: the premise says she met "her
husband" (בעלה); the generated summary says he "became her wife" (בעלתה) — a single inserted letter
(ת) reversing a real person's gender identity. The cleanest minimal pair in the project: one word,
one consonant, possessive suffix held fixed on both sides.

**Result: the strongest "not a shared vulnerability" finding so far.** Unlike case 4, there is no
competing frequency bias anywhere — the correct form wins in the article's context (DictaLM +17.4,
Qwen3-8B +12.1), with **no article content at all** (+16.1, +8.5), and — after a brief,
fully-resolved wobble in mid-network layers — at the token-level decision point in the final layer
of **both** models (rank 0 vs. 6, both models; unlike case 4, where Qwen3-8B's wrong option was
still ahead even at its final layer). gpt-oss-20B's real error looks like an idiosyncratic mistake
specific to that one model, not a risk either accessible model carries at any stage tested.

### 2.4d A sixth case: homographic gender error (שהם → שה / הם), a real bias that context overrides

Full write-up: [`causal_tracing_pilot/README.md`, §"Case 6"](causal_tracing_pilot/README.md). Two
different closed-weight models (GLM-4.7-Flash and Qwen3-14B) corrupt the identical author name,
"שהם סמיט" (Shoham Smith, a real author), on the identical article — each dropping a different
single letter and landing on a real, unrelated, grammatically-masculine word ("שה"/"lamb" or
"הם"/"they"). First checked directly, not assumed: this is **not** a tokenizer-boundary artifact
like case 1 — " שהם" is a single, dedicated vocabulary token in both open models, not a forced
split.

**Result: a third negative, but with a genuine nuance distinct from cases 4 and 5.** Neither open
model reproduces either error. A real, context-independent frequency prior toward the two error
forms does exist in both models (confirmed by the zero-context control, like case 4) — but unlike
case 4, it is fully overridden by real article context at every measurement that includes it,
including the actual single-token decision point real decoding faces (unlike case 5, where no such
competing bias existed at all). Also a concrete negative for the repair literature: since this
error is not tokenizer-boundary-driven, a SPLINTER-style tokenizer-side fix would not obviously
help here even though a related mechanism worked for case 1.

### 2.4e A seventh case: verb-template (בניין) agency reversal (חשף → נחשף)

Full write-up: [`causal_tracing_pilot/README.md`, §"Case 7"](causal_tracing_pilot/README.md). A
GPT-3.5-Turbo error on a celebrity-scandal roundup: the source says Schechter "חשף את ישבנו"
(exposed his own backside, active בניין פָּעַל); the generated summary says he "נחשף בפרובוקציה"
(was exposed, passive בניין נפעל) — same root, different verb template, reversing him from
provocateur to victim. The project's first *binyan*-level case (distinct from case 3's
different-root confusion).

**Result: a fourth clean negative, structurally closest to case 5's.** Neither model commits to
either voice in free generation (both sidestep the risky verb). Unlike cases 4 and 6, there is no
confirmed context-free bias toward the error form in either model (zero-context control: both
models slightly favor correct). The real single-token decision point (a clean verb-only minimal
pair, not just the confounded full-phrase comparison) favors correct in both models. The one
notable wrinkle: Qwen3-8B's logit-lens trace shows the wrong (passive) option decisively ahead for
a sustained ~16-layer mid-network stretch before correct pulls ahead for good — a longer-lived
version of case 5/6's brief wobble, though unlike case 4 it still fully resolves by the final
layers.

### 2.4f An eighth case, and the last: morphological connective confusion (שהואשמו → והואשמו)

Full write-up: [`causal_tracing_pilot/README.md`, §"Case 8"](causal_tracing_pilot/README.md). This
is the one case in the entire project found directly in this project's own pipeline's real
output — **DictaLM-3.0-1.7B-Instruct**, one of the two standard open-weight models used throughout
this investigation, actually produced the error on a real Wikipedia article about incitement law.
The source relative clause "...ארבעה יהודים מהימין **שהואשמו** בהסתה..." (four Jews **who had
been** accused of incitement) became "...ארבעה יהודים מהימין **והואשמו** בהסתה..." (were
acquitted **and** [were] accused) — the ש- relativizer swapped for the ו- conjunction on the
identical verb, reversing the sentence's causal structure.

**Result: the strongest direct vulnerability evidence in the project, because there is no proxy
model involved.** A real, confirmed, context-free bias toward the wrong (conjunction) reading
exists in both models (zero-context control: error wins in both). At the real single-token
decision point, DictaLM-3.0 — the model that actually made this mistake — prefers the correct form
by only **+0.29 log-prob points**, the thinnest margin found anywhere in this project; Qwen3-8B's
logit-lens trace shows the wrong option ahead for almost the entire network, resolving only in the
final three layers. This sits with case 4 in the "real, generalizing-looking mechanism" bucket,
but goes one step further: it is directly confirmed on the model that erred, not inferred from a
proxy.

### 2.4g Tokenizer checks directly on the real erring models — upgrading cases 3, 4, 5, 6, 7

Full write-up: [`causal_tracing_pilot/README.md`, §"Tokenizer-level checks directly on the real
erring models"](causal_tracing_pilot/README.md). Cases 3-7's diagnoses were all established on
accessible **proxies** (DictaLM-3.0, Qwen3-8B), not the actual closed/large models that produced
the real errors. For cases 3/5/6/7 that only rules out a *universal* defect, not the real model's
actual mechanism; for case 4 it means the confirmed frequency-bias finding was never checked on
GPT-3.5-Turbo itself. One piece of that gap closes without running the real models at all: their
**tokenizers** are downloadable and inspectable even when the full weights aren't.

- **Case 3 re-verified** (GPT-3.5-Turbo's real `cl100k_base` tokenizer, גיבוש/גיוס): the original
  6-vs-5-token numbers hold up exactly, and the re-check makes explicit something the original
  write-up didn't state — the **direction** of the asymmetry. The correct root (גיבוש, 6 tokens)
  is actually *more* fragmented than the wrong root (גיוס, 5 tokens), the same shape as the GLM
  finding below. This sharpens case 3 from "the tokenizer handles Hebrew poorly in general" into a
  real, directional, model-specific candidate cause.
- **Case 7** (GPT-3.5-Turbo's real `cl100k_base` tokenizer, חשף/נחשף): no fragmentation asymmetry —
  the error costs exactly 1 extra token, matching the 1 extra letter added. Still not a tokenizer
  story, now confirmed on the real model's own tokenizer.
- **Case 5** (gpt-oss-20B's own real tokenizer, downloaded without the 20B weights, בעלה/בעלתה): no
  asymmetry either — both forms are 2 tokens, sharing an identical first token. **Directly
  confirms** case 5's clean-negative on the real erring model, not just a proxy.
- **Case 6, Qwen3-14B**: its tokenizer turns out to be **byte-for-byte identical** to the Qwen3-8B
  proxy already used. Case 6's "not a tokenizer-boundary artifact" finding therefore applies
  **directly** to this real erring model, not merely by family resemblance.
- **Case 6, GLM-4.7-Flash — the new headline finding**: GLM's own real tokenizer has a
  **systematic vocabulary gap for the Hebrew letter ם** (always 2 raw byte fragments, confirmed
  across 7 different contexts). This makes the *correct* spelling the **most fragmented** of the
  three candidates in the real phrase (9 tokens vs. 8 for GLM's own real error vs. 7 for
  Qwen3-14B's error, which avoids ם entirely). A genuine, model-specific tokenizer-fragmentation
  candidate mechanism for GLM's real error — and the first case where two models' identical
  surface error plausibly has **two different root causes**: tokenizer fragmentation for GLM,
  ruled out entirely (and pointing instead to the already-confirmed frequency bias) for Qwen3-14B.
- **Case 4 — an honest negative, worth keeping.** Attempted the same proxy-check on GPT-3.5-Turbo
  for the construct-state subject vs. its simplification. It doesn't work as a proxy here, and why
  is informative: unlike cases 3/6 (true minimal pairs), case 4's correct/error forms differ by
  construction (3 words vs. 1), so some token-count gap is expected regardless of tokenizer
  quality — and indeed GPT-3.5-Turbo's tokenizer and the open-model proxy give essentially
  identical ratios (3.14x vs. 3.00x). Case 4's real mechanism is a distributional/embedding
  frequency effect, not a tokenizer-fragmentation one, so checking it directly needs real
  inference on GPT-3.5-Turbo (logprobs) — and **checked directly, not assumed**: this environment
  has no OpenAI API key configured (a credential-free API call fails cleanly on "missing
  credentials"), so that direct check isn't currently possible without the user supplying access.

**Why this matters for the "per-category, not universal" framing just agreed on**: this is the
clearest demonstration in the project that "no universal cause" does not mean "no cause" — two
models can produce the exact same surface error for two genuinely different, individually
identifiable reasons, and tokenizer access alone (without running the full model) can sometimes
tell them apart.

### 2.4h A Qwen3-family scaling check (Qwen3-4B, not the real erring model)

Full write-up: [`causal_tracing_pilot/README.md`, §"A Qwen3-family scaling check — cases 6 and
7"](causal_tracing_pilot/README.md). A direct Qwen3-14B run (the actual model behind case 6's and
a second real `qwen14b_singers` error) was attempted but abandoned — the ~28GB download was
impractically slow on this environment's shared network (user decision; the partial download is
left cached). Qwen3-4B was run instead as a fast, same-family **scaling check, not a direct
confirmation**: does the vulnerability get stronger or weaker as model size decreases?

**Result: a real, measured trend, not just a plausible one.** On case 6's exact example, the
in-context margin shrinks and the zero-context bias grows as size decreases from 8B to 4B; the
final-layer logit-lens resolution is messier than either larger model showed. On a brand-new real
Qwen3-14B example (`qwen14b_singers`, a different verb-template agency reversal than case 7's own
example), Qwen3-4B is the *first* model tested in this category to show a real, substantial
zero-context bias toward the error — something neither DictaLM-3.0 nor Qwen3-8B showed on case 7's
own example. In both cases, real article context still fully overrides the bias at 4B — so neither
case's verdict changes — but the direction of the trend (smaller size, bigger latent bias) is
exactly what a genuine Qwen3-14B run would be positioned to extend one step further, onto the
actual erring model, if resumed later.

### 2.5 Open repair experiments (designed, not yet run)

1. ~~Apply the activation-steering vector (§2.1) in the *repair* direction, on an existing erroneous
   generation, instead of only the error-inducing direction on a clean one.~~ **Done (§2.1)** — repairs
   75% of held-out real errors at the clean scale, a +15–25 point lift over baseline and a random
   control. Not yet tested on a real generation task (only "repeat verbatim") or on case 1/case 2's own
   specific errors (this used the broader `verb_gender_swap`-family vectors) — open follow-ons, not
   blocking.
2. Confirm the DoLa result (§2.2) in actual free generation, not just forced-candidate scoring — paused
   pending a decision on running external/remote code.
3. A real (not hand-forced) morphology-aware tokenizer repair test, e.g. adapting SPLINTER's
   linearization step to the real fused words found in §1.4.
4. ~~A prompt-side repair test for case 2's content-density cause specifically.~~ **Done (§2.3)** —
   specific, named, example-grounded prompting gives the largest single-lever effect tested on case 2
   so far (+1.77 shift); a vague version of the same idea does nothing. Not yet checked against the
   cheaper decoding-strategy confound (§2.3, Faithfulness-Aware Decoding) as a baseline to beat.
5. ~~Any repair test's own generalization check~~ **Partially done (§2.2b)** — DoLa tested on case 8,
   a clean negative (actively worse, not just unhelpful). Steering and prompt-side repairs still
   untested on any case beyond 1/2.
5b. A repair for case 8 itself, matched to its actual diagnosed cause (a persistent, early-forming,
    context-free bias only narrowly overridden by context) rather than DoLa's shared-surface-heuristic
    assumption — activation steering (§2.1) or specific prompting (§2.3) are the better-matched next
    candidates, since both already worked on other context/content-driven causes.
5c. Repair work remains untested on cases 3, 4, 5, 6, and 7 entirely — case 4 (the other case with a
    real, confirmed, generalizing-looking mechanism) is the next-highest-value target after case 8.
6. Upgrade §2.1's single mean-difference steering vector into an ACT-style adaptively-scaled,
   per-category set, once more than one error family has labeled data (§2.3).
7. ~~Diagnose a real cataloged Hebrew-morphology-specific third error type.~~ **Done (§2.4)** —
   root-pattern confusion, a clean negative on both open-weight models (model-specific, not a shared
   vulnerability).
8. Test CCL-XCoT's early-vs-mid-layer localization prediction directly against this project's own
   case 1/case 2 activation-patching sweeps (§2.3) — the two don't obviously agree and that tension is
   unexamined.

---

## Part 3 — Adjacent research leads (not part of this causal/repair investigation)

Two other research leads live in this folder but answer a different question — **detecting/scoring**
factual-consistency errors as an evaluation-metric problem, not diagnosing or repairing *why* a model
makes them:

- [`jev_judge_pilot/README.md`](jev_judge_pilot/README.md) — benchmarks a commercial "decision model"
  (TypeSafe's Jev, via OpenRouter's Decisions API) as a Hebrew factuality judge against this project's
  existing metrics, on the full 4,024-pair benchmark. Useful for the paper's evaluation-metrics
  chapter; not load-bearing for this document's goal.
- [`current_model_check/README.md`](current_model_check/README.md) — checks whether newer, more
  popular models (Qwen3.8 Flash, DeepSeek V4 Pro) still exhibit the same morphology-error pattern as
  the original evaluated roster. Supports §1.1's "every model" claim being current, but does not add a
  new causal mechanism.

---

## Part 4 — Literature survey (68 papers read and parsed in full)

Every paper below was fetched and read in full (not just an abstract or search snippet) — raw PDFs in
`docs/parsed_papers/pdf/`, detailed per-paper notes (including each paper's own stated limitations and
a relevance note tying it to this project) in `docs/parsed_papers/docling/`. Grouped by theme; within
each group, papers are in the same order as `ls docs/parsed_papers/docling/`.

### A. Mechanistic interpretability, causal tracing, activation steering & decoding-time fixes (14 papers)

Directly load-bearing for the repair strand — the same family of methods this project has already
piloted (causal tracing, activation patching, content isolation, DoLa decoding).

### Locating and Editing Factual Associations in GPT (ROME, NeurIPS 2022, arXiv:2202.05262)
- **What it found:** Using a three-run causal-tracing protocol (clean / corrupted-subject /
  corrupted-with-single-state-restored) on GPT-2 XL, factual recall is causally localized to
  middle-layer MLP modules acting on the subject's last token (AIE peaking at 8.7% at layer 15,
  MLP-dominated), plus a late attention-driven site at the final token; Rank-One Model Editing (ROME),
  a closed-form weight edit exploiting this localization, achieves both specificity and generalization
  simultaneously where prior editing methods trade one off against the other.
- **Relevance here:** The literal three-run clean/corrupted/patched recipe this project has already
  used on real Hebrew morphological/negation errors; its headline finding that MLPs specifically (not
  attention) drive the causal middle-layer effect gives a concrete, falsifiable prediction to test
  against this project's own patching results.

### Eliciting Latent Predictions from Transformers with the Tuned Lens (arXiv:2303.08112)
- **What it found:** Replacing the naive "logit lens" (which fails outright on GPT-Neo/BLOOM/OPT and
  carries 4–5 bits of systematic bias on GPT-Neo-2.7B) with a per-layer trained affine "translator"
  (tuned lens) gives uniformly lower perplexity at every layer, and causal "Causal Basis Extraction"
  ablations confirm the lens tracks directions the model itself actually uses, not spurious correlates.
- **Relevance here:** Directly relevant to this project's layer-by-layer tracing of when a wrong
  Hebrew form starts "winning" — the paper explicitly warns against trusting the naive logit lens for
  this and recommends validating any observed trajectory with a causal check (activation patching)
  before trusting it, exactly the two-step method this project already follows.

### DoLa: Decoding by Contrasting Layers Improves Factuality in Large Language Models (arXiv:2309.03883)
- **What it found:** DoLa contrasts a dynamically-selected early ("premature") layer's logits against
  the final layer's logits at each decoding step, improving LLaMA-family truthfulness on open-ended
  TruthfulQA by 12–17 absolute points (%Truth×Info) and improving MC2/MC3/FACTOR across all tested
  model sizes (7B–65B), entirely at inference time with no fine-tuning or retrieval.
- **Relevance here:** Already run directly on both diagnosed cases in this project (§2.2) — the first
  repair to flip both. The paper's own "sharp two-stage jump" framing is a nontrivial fit for this
  project's smoother, multi-layer-distributed finding, which is exactly the mismatch that produced the
  `-inf` plausibility-filter issue documented in §2.2.

### Inference-Time Intervention: Eliciting Truthful Answers from a Language Model (arXiv:2306.03341)
- **What it found:** ITI trains a linear probe per attention head to find "truthful" directions, then
  additively shifts activations of only the top-K most truth-predictive heads at every decoding step;
  on Alpaca this raises TruthfulQA True×Info from 32.5% to 65.1% using ~40 questions (~300 labeled QA
  pairs) of supervision, and the direction transfers (with smaller gains) to other QA benchmarks
  without retuning.
- **Relevance here:** The natural next experiment after this project's finding that correct-vs-wrong
  Hebrew output is causally distributed across many layers — a concrete per-head-probe-and-steer
  recipe for turning that into an inference-time fix. Its data-efficiency claims were never validated
  below ~40 questions, well above the 2–10 hand-verified Hebrew cases actually available here, so a
  pilot should expect a noisier vector than the paper's own results.

### Adaptive Activation Steering: A Tuning-Free LLM Truthfulness Improvement Method (arXiv:2406.00034)
- **What it found:** ACT improves TruthfulQA True×Info by up to 83% over baseline by (a) clustering
  truthful-minus-untruthful activation-difference vectors into multiple per-category steering
  directions instead of one single vector, and (b) adaptively scaling each vector's intensity per-token
  via a trained probe — both components help individually, and together beat single-vector ITI/RepE
  across model families and sizes 7B–65B.
- **Relevance here:** A concrete, working template for extending this project's own §2.1 steering
  pilot (currently one mean-difference vector per error family) into *multiple*, adaptively-scaled
  per-category vectors — directly applicable if more Hebrew morphological-error categories get their
  own probe-training data.

### On the Similarity of Circuits across Languages: a Case Study on the Subject-verb Agreement Task (2024.findings-emnlp.591)
- **What it found:** In Gemma 2B, English and Spanish subject-verb-agreement circuits are highly
  similar, both driven by attention head L13H7 writing a language-independent "subject number" signal
  (a PCA-derived direction) that downstream MLP neurons read to select singular/plural verb forms;
  injecting the English-derived direction into a Spanish forward pass at L13H7 causally flips the
  predicted Spanish verb number.
- **Relevance here:** Initially overclaimed from a thin search snippet as "a near-exact template for
  repairing case 2" — corrected after full read (§2.3): only the method *shape* (locate causal head →
  PCA direction → inject) transfers; the paper covers number only (never gender), English/Spanish only
  (never Hebrew/Semitic, with the authors explicitly declining to guarantee more distant-language
  generalization), and is purely diagnostic — never tested as an accuracy-improving repair.

### Mechanistic Understanding and Mitigation of Language Model Non-Factual Hallucinations (arXiv:2403.18167)
- **What it found:** Using logit-lens rank-tracking across layers, splits non-factual hallucinations
  into two mechanistically distinct causes — "knowledge enrichment" failures (correct attribute never
  ranks well at any layer) vs. "answer extraction" failures (correct attribute is retrieved at some
  layer but a different, attention-favored competitor wins at output) — with the dominant type varying
  sharply by model (Llama-2: 77.9% extraction-type; GPT-J: 67.3% enrichment-type); a targeted
  mitigation (MHM) injecting true-answer information into the identified layers beats standard
  fine-tuning and MEND-style editing.
- **Relevance here:** The classification scheme already used in this project's own case 1/case 2
  diagnosis (§1.2, §1.3 — both were classified as "enrichment-type," not "extraction-type," via this
  exact logit-lens method) — a cheap pre-filter before spending activation-patching budget on any new
  cataloged error.

### ReDeEP: Detecting Hallucination in Retrieval-Augmented Generation via Mechanistic Interpretability (ICLR 2025, arXiv:2410.11414)
- **What it found:** In RAG, hallucination occurs when "Knowledge FFNs" (later-layer feed-forward
  modules storing parametric knowledge) inject an outsized shift into the residual stream while
  "Copying Heads" fail to retain the correct retrieved content; a detector decoupling these two signals
  beats prior baselines, and a gated per-token intervention (amplify Copying Heads / dampen Knowledge
  FFNs only above a threshold) measurably improves truthfulness without retraining.
- **Relevance here:** Not directly applicable to this project's Hebrew-morphology focus — its target
  phenomenon (retrieval vs. parametric-default failures on entities/facts) is the cross-lingual
  entity-attractor category this project explicitly excluded (§2.4). Would be directly useful for a
  separate, non-morphology factual-error investigation.

### Do I Know This Entity? Knowledge Awareness and Hallucinations in Language Models (ICLR 2025, arXiv:2411.14257)
- **What it found:** Using sparse autoencoders on Gemma 2, finds dedicated "known-entity" and
  "unknown-entity" latents (best-separating in middle layers) that are causally load-bearing: steering
  toward the unknown-entity direction converts confident hallucination into correct refusal (and vice
  versa); activation-patching a known entity's middle-layer representation into an unknown-entity's
  forward pass recovers correct behavior.
- **Relevance here:** Same exclusion as ReDeEP above — its "known/unknown entity" framing is the
  cross-lingual entity-attractor category this project's Hebrew-morphology focus explicitly excludes
  (§2.4), not a tool for diagnosing gender/number/root-pattern errors.

### Interpretability of LLM Deception: Universal Motif (ICLR 2025)
- **What it found:** Across 20 chat models, lying capability is mediated by a universal three-stage
  latent process in which honest- and lying-persona truth directions rotate from aligned to
  anti-parallel; activation patching localizes this to a sparse set of stage-3 layers/heads, and
  steering only those layers reliably restores honest answers in every lying-capable model tested.
- **Relevance here:** Same toolkit class (contrastive steering, difference-in-means direction
  extraction, contrastive activation patching) this project already uses for Hebrew morphological
  errors — a different target behavior, but a template for how to find a *sparse* causal layer/head
  set rather than accepting "distributed across many layers" as a final answer.

### In-context Learning and Induction Heads (arXiv:2209.11895)
- **What it found:** "Induction heads" — a two-attention-head circuit implementing
  `[A][B]...[A]→[B]` pattern completion — form at the same training step as a sharp jump in
  in-context-learning ability, with evidence they underlie most in-context learning generally.
- **Relevance here:** Partially applicable — a generalized induction head attending to a
  similar-but-wrong earlier mention could in principle explain the *filler* half of a construct-state
  morphological error (see case 3, `causal_tracing_pilot/README.md`), separable from frequency-bias or
  parametric-default accounts. Its most direct application (entity/pronoun-swap errors specifically)
  is the cross-lingual category this project's Hebrew-morphology focus excludes (§2.4).

### Do Llamas Work in English? On the Latent Language of Multilingual Transformers (arXiv:2402.10588)
- **What it found:** Tracking Llama-2's intermediate representations with the logit lens across
  layers in non-English prompts reveals three phases — input space, "concept space" (middle layers,
  correct answer decodable but biased toward its English token form), output space (final layers,
  correct target-language token promoted).
- **Relevance here:** The mechanistic precedent this project's own §1.3 "language-pivot" finding
  extended (Qwen's middle layers pivoting through Chinese, not English) — confirms the phenomenon is
  real and model-specific, though neither paper tests whether this bias causes morphological agreement
  errors specifically, a gap this project's own work fills.

### CCL-XCoT: An Efficient Cross-Lingual Knowledge Transfer Method for Mitigating Hallucination Generation (arXiv:2507.14239)
- **What it found:** Combining cross-lingual contrastive alignment with cross-lingual Chain-of-Thought
  cuts hallucination by up to 62%; a layer-wise ablation on Gemma-7B shows fine-tuning only mid-level
  layers (9–19 of 27) gives the best cross-lingual transfer, while perturbing low-level layers (0–8,
  where language-specific syntax/morphology live) hurts performance.
- **Relevance here:** The single most relevant mechanistic data point for predicting *where* in a
  multilingual model's depth Hebrew-morphology errors should localize — it explicitly separates
  early layers (language-specific morphology/syntax) from mid layers (cross-lingual factual transfer),
  a falsifiable prediction against this project's own activation-patching sweeps.

### Faithfulness-Aware Decoding Strategies for Abstractive Summarization (arXiv:2303.03278)
- **What it found:** With identical weights, larger beam search consistently produces more faithful
  summaries while nucleus sampling consistently produces less faithful ones; a post-hoc re-ranker or
  lookahead heuristic improves faithfulness further, and a distilled student model matches that
  faithfulness with cheap greedy decoding at up to 6× less cost.
- **Relevance here:** Clean evidence that decoding strategy alone is a genuine causal lever on
  faithfulness, independent of weights — raises a concrete confound for this project's mechanistic
  explanations: before attributing a cataloged error to a representational cause, it's worth checking
  whether a different decoding strategy on the same context would have avoided it anyway.

---

### B. Tokenization & morphology-aware subword methods (11 papers)

Directly load-bearing for the tokenizer-side repair strand — the same question this project's own
token-ID-splicing causal test (§1.4) addresses directly.

### Splintering Nonconcatenative Languages for Better Tokenization (SPLINTER, arXiv:2503.14433)
- **What it found:** A reversible pre-tokenization step isolating Hebrew/Arabic root letters from
  templatic morphology improves cognitive-plausibility correlation and gives modest encoder-task gains
  (+1.5 F1 QA), but consistently *costs* compression at every vocabulary size, and was evaluated only
  on encoder tasks (QA, parsing, segmentation) — never generation, never gender/number agreement.
- **Relevance here:** The clearest existing tokenization-side fix attempt for Hebrew's nonconcatenative
  morphology — and exactly the gap this project's §1.4 causal splicing test and §2.3/§2.4 repair plan
  are positioned to fill: no generative-task or agreement evaluation exists yet for this method, and it
  requires full tokenizer+embedding retraining rather than a retrofit.

### MorphBPE: A Morpho-Aware Tokenizer Bridging Linguistic Complexity for Efficient LLM Training Across Morphologies (arXiv:2502.00894)
- **What it found:** Blocks any BPE merge crossing a morpheme boundary (requires morphologically
  segmented training data); across English/Russian/Hungarian/Arabic, yields lower training
  cross-entropy and better morphological-consistency scores than vanilla BPE, with gains largest for
  Hungarian and Arabic — but reports zero downstream/extrinsic task accuracy at all.
- **Relevance here:** Same family as this project's own tokenization-boundary causal test, but not
  Hebrew-tested (Arabic is the closest proxy), reports no agreement-accuracy numbers, and requires
  training a tokenizer+model from scratch — cannot be retrofitted the way this project's hand-forced
  splice experiments can.

### Exploring morphology-aware tokenization: A case study on Spanish language modeling (2025.emnlp-main.1552)
- **What it found:** Training BPE on MorphAGram-presegmented Spanish text, then pretraining an
  otherwise-identical RoBERTa, raises SyntaxGym-ES gender/number/person agreement accuracy from 86.4%
  to **92.6%** (+6.2 points, the paper's largest reported gain) with the right masking strategy — the
  single largest gain reported anywhere in that paper.
- **Relevance here:** The strongest real evidence in this entire set that morphology-aware tokenization
  specifically improves *agreement* accuracy, not just general metrics — but concatenative-only; the
  paper only speculates forward to agglutinative languages, never Hebrew's non-concatenative
  root-and-template structure, so it needs a SPLINTER-style linearization bridge before any attempt on
  Hebrew.

### Explicit Morphological Knowledge Improves Pre-training of Language Models for Hebrew (arXiv:2311.00658)
- **What it found:** Pre-training Hebrew BERT with morphologically-driven tokenization instead of
  standard WordPiece improves NER, POS, morphological-feature F1, and dependency parsing (e.g. NER
  morpheme-F1 78.87→81.54), though results are mixed/reversed on QA and some gains shrink at larger
  vocabulary size.
- **Relevance here:** Directly relevant and Hebrew-specific — but it measures per-token morphological
  *feature-tagging* accuracy, not cross-token *agreement*, so it is one-step-removed, indirect support
  rather than direct evidence for an agreement-error fix.

### Getting the ##life out of living: How Adequate Are Word-Pieces for Modelling Complex Morphology? (2020.sigmorphon-1.24)
- **What it found:** On Hebrew multi-tagging with mBERT, naively assigning one POS tag per word-piece
  dramatically hurts accuracy (69.47% vs. 94.44% for a gold-pre-segmented oracle), but explicitly
  informing each word-piece of its own actual internal function before fine-tuning recovers most of the
  gap (86.66%).
- **Relevance here:** Early (pre-LLM, encoder-only) evidence that standard word-pieces misalign with
  Hebrew morphemes, and that morphology-informed sub-word labeling — not just segmentation — can partly
  recover performance, supporting the logic behind this project's tokenizer-side interventions.

### Unpacking Tokenization: Evaluating Text Compression and its Correlation with Model Performance (arXiv:2403.06265)
- **What it found:** Frames BPE compression as "0-gram language modeling"; tokenizer compression
  quality correlates with downstream LM performance, with the correlation strongest for generation
  tasks (XSum, QG-QA) and smaller models, replicated on English and Turkish.
- **Relevance here:** The key lens for interpreting SPLINTER's tradeoff above: SPLINTER sacrifices
  compression for morphological transparency but was never tested on generation — this paper predicts
  that exact tradeoff should hurt Hebrew generative summarization the most, an open question this
  project's causal test is positioned to answer directly.

### One Tokenizer To Rule Them All: Emergent Language Plasticity via Multilingual Tokenizers (arXiv:2506.10766)
- **What it found:** A "universal" 62-language BPE tokenizer (trained on more languages than the
  model's primary pretraining mix) enables far better later adaptation to new languages than a
  narrowly-scoped tokenizer — up to 20.2% higher win-rate, 8× faster adaptation; for Hebrew specifically
  (a non-primary language), continued-pretraining win-rate improves ~4× (6.1→24.5) with the universal
  tokenizer.
- **Relevance here:** A useful counterpoint to the assumption that a narrower Hebrew-specific vocabulary
  is strictly better — broader multilingual tokenizer coverage demonstrably helps *adaptation* quality,
  even though this win-rate metric is general generation quality, not morphological-agreement accuracy
  specifically.

### Where are we Still Split on Tokenization? (2024.findings-eacl.9)
- **What it found:** A multi-task multilingual tokenizer (word-boundary identification, the Universal
  Dependencies sense — not BPE/subword) performs on par with single-task SOTA across 122
  languages/20 scripts, but drops to 80.1 F1 on entirely unseen scripts, with downstream parsing
  collapsing far more severely.
- **Relevance here:** Despite the title's apparent match, not directly comparable to SPLINTER/MorphBPE
  — a different task (word-boundary identification, not BPE vocabulary construction) and no Hebrew
  coverage. Useful general background only: non-Latin-script tasks measurably lag, and annotation
  consistency, not just data volume, is often the dominant remaining error source.

### Beyond N-Grams: Rethinking Evaluation Metrics and Strategies for Multilingual Abstractive Summarization (2025.acl-long.932)
- **What it found:** Across 8 languages/4 morphological typologies (Hebrew is the sole low-resource
  high-fusional language), n-gram metrics correlate *negatively* with human judgment for high-fusional
  languages (ROUGE-L: -0.23 for coherence) while neural metrics correlate positively; swapping in an
  mBERT/monolingual tokenizer before computing ROUGE can reverse a negative correlation to positive
  (-0.23 → +0.08), and BLEU on lemmatized Hebrew/Arabic improves correlation from -0.10 to +0.40.
- **Relevance here:** A directly load-bearing exception to its own evaluation-metrics framing —
  establishes, specifically for Hebrew, that tokenization/word-boundary choice has a first-order effect
  on whether a measurement signal is even usable, reinforcing that tokenizer-side handling of Hebrew's
  morphology determines whether downstream measurement (and any steering signal derived from it) is
  meaningful at all.

### Parsing Morphologically Rich Languages: Introduction to the Special Issue (Computational Linguistics 39(1), J13-1003)
- **What it found:** Surveying six parsing studies (German, Czech, Hungarian, Hebrew, Arabic, French),
  establishes morphologically rich languages are inherently harder to parse regardless of technique,
  and the Hebrew-specific study (Goldberg & Elhadad) shows addressing all three challenge axes
  (segmentation ambiguity, morphology representation, lexical sparseness) simultaneously is necessary —
  no single intervention alone reaches competitive accuracy.
- **Relevance here:** A directly relevant historical, pre-neural precedent — its Hebrew finding that
  single-axis fixes are each necessary but insufficient alone is cited as precedent for why this
  project's own tokenization-boundary-only intervention is a real but insufficient fix on its own
  (§1.4's own conclusion), echoing this project's morphology-vs-semantics error taxonomy.

### What's Wrong with Hebrew NLP? And How to Make it Right (arXiv:1908.05453)
- **What it found:** Describes the ONLP/YAP joint morpho-syntactic parser, which resolves
  morphological disambiguation and dependency parsing jointly over a lattice of all possible
  segmentations, substantially reducing errors versus pipeline tools that commit early to one
  morphological reading.
- **Relevance here:** A structural analogy, not direct evidence (pre-LLM classical parsing) — its core
  argument (early, irrecoverable morphological commitments propagate into incoherent downstream output)
  motivates a hypothesis worth testing on generative LLMs: that an early, wrong implicit morphological
  "commitment" during decoding may be unrevisable by later correct context.

---

### C. Hebrew-specific models, datasets & resources (8 papers)

Background on the Hebrew NLP landscape — model/tokenizer choices and dataset resources relevant to
designing any experiment in this project, not causal-mechanism findings themselves.

### AlephBERT: A Hebrew Large Pre-trained Language Model to Start-off your Hebrew NLP Application With (arXiv:2104.04052v1)
- **What it found:** A larger-vocabulary (52K), larger-corpus (1.9B words, 72% Twitter) Hebrew BERT
  than any prior Hebrew PLM sets new SOTA across segmentation, POS, full morphological tagging, NER,
  and sentiment, beating mBERT and HeBERT, with the biggest gains on morpheme-level NER (83.94% vs.
  77.75% prior SOTA).
- **Relevance here:** Establishes that even a well-resourced Hebrew encoder does not natively output
  morphological segment boundaries — foundational evidence for why Hebrew tokenization/morphology
  handling needs a dedicated extraction step.

### AlephBERT: Language Model Pre-training and Evaluation from Sub-Word to Sentence Level (2022.acl-long.4)
- **What it found:** The ACL-long follow-up; adds a neural "morphological extraction" architecture
  (BiLSTM seq2seq over character sequences) recovering true morphological segment boundaries from a
  PLM's sub-word output without changing its tokenization, enabling parsing/morpheme-NER evaluation;
  again sets new Hebrew SOTA across the board.
- **Relevance here:** The clearest demonstration that Hebrew word-piece tokenization and true
  morphological segmentation are distinct granularities requiring a dedicated bridging model — a core
  design consideration for any tokenizer-side intervention this project attempts.

### Dicta-LM 3.0: Advancing The Frontier of Hebrew Sovereign LLMs (arXiv:2602.02104)
- **What it found:** Continued pretraining of Mistral-Small-3.1-24B/Nemotron-Nano-12B/Qwen3-1.7B on
  ~100B Hebrew + 30B English tokens, with an RL reward built explicitly from Hebrew diacritization
  (nikud) accuracy and full dependency-parse accuracy, produces new Hebrew SOTA at each size class
  while retaining ~98% of original English performance.
- **Relevance here:** The model card for the DictaLM-3.0 family this project runs its own causal-tracing
  experiments on (case 1, §1.2); notably treats Hebrew morphological correctness as a trainable/
  verifiable RL target, not an emergent byproduct — relevant context for why the model might still get
  morphology wrong despite this.

### NeoDictaBERT: Pushing the Frontier of BERT models for Hebrew (arXiv:2510.20386v1)
- **What it found:** A NeoBERT-architecture Hebrew encoder (28 layers, 4,096-token context) outperforms
  all prior Hebrew encoders on QA, parsing, sentiment, and NER, with the largest gains on QA (82.30 EM
  vs. 70.35 for DictaBERT).
- **Relevance here:** Background on the current Hebrew-encoder state of the art and tokenizer/vocabulary
  design choices; an encoder, not a generative summarizer, so not itself a candidate base model for this
  project's generation-error investigation.

### HalleluBERT: Let Every Token That Has Meaning Bear Its Weight (2026.lrec-1.236)
- **What it found:** A RoBERTa-style Hebrew encoder with a Hebrew-specific byte-level BPE tokenizer
  achieves the best or near-best scores among Hebrew encoders on NER and sentiment.
- **Relevance here:** Documents another available Hebrew tokenizer/encoder resource; evaluates only
  discriminative tasks with no agreement or generation-error analysis — background infrastructure.

### HeQ: a Large and Diverse Hebrew Reading Comprehension Benchmark (arXiv:2508.01812v1)
- **What it found:** A 30,147-question Hebrew extractive-QA benchmark with a new evaluation metric
  (TLNLS) tolerant of Hebrew's affixation-driven span-boundary ambiguity; mBERT surprisingly
  outperforms Hebrew-monolingual models.
- **Relevance here:** Its discussion of Hebrew affixation obscuring span boundaries (e.g. בבית vs. בית)
  is relevant background for why naive string/token matching misjudges Hebrew morphological variants —
  not itself about generation-time agreement errors.

### TafBERTa: Learning Grammatical Rules from Small-Scale Language Acquisition Data in Hebrew (2025.babylm-main.6)
- **What it found:** A 3.3M-parameter RoBERTa trained on only 233K words of Hebrew child-directed
  speech reaches 69.4% on a new Hebrew determiner-noun agreement benchmark (HeCLiMP); specifically
  underperforms on gender agreement (58.2) vs. number agreement (80.5); WordPiece-based DictaBERT scores
  highest overall (87.1).
- **Relevance here:** The most directly relevant Hebrew-grammar paper in this set for the project's
  target error classes — introduces HeCLiMP, a minimal-pairs benchmark isolating Hebrew gender/number
  agreement, and its finding that BPE-tokenized models are consistently weaker on gender agreement than
  WordPiece-tokenized models is suggestive, model-architecture-level evidence for the
  tokenization-agreement link this project's own causal splicing test (§1.4) probes directly.

### Semi-Synthetic Parallel Data for Translation Quality Estimation: Hebrew (arXiv:2603.11743)
- **What it found:** Built a semi-synthetic English-Hebrew MT quality-estimation corpus using
  controlled gender/number-agreement error injection; large-scale random sampling (Pearson 0.92)
  substantially beats naive normal-distribution sampling (0.65) for training a BERT-based QE model.
- **Relevance here:** Documents that Hebrew gender/number-agreement errors are frequent, systematic, and
  lexicon-trackable enough to synthesize and inject at scale — reinforcing these are the right error
  classes to target, and that controlled synthetic-error injection is a viable methodology (for MT QE,
  not yet applied here to LLM summarization or causal analysis).

---

### D. Multilingual factuality, hallucination & LLM-as-judge (9 papers)

Adjacent, cross-lingual evaluation-metrics strand — mostly background, with one striking independent
data point about Hebrew specifically (mFAVA, below).

### How Much Do LLMs Hallucinate across Languages? (mFAVA, 2025.emnlp-main.1481)
- **What it found:** Across 30 languages and 11 open-source LLMs in open-domain long-form QA,
  hallucination rate shows no correlation with a language's "resourceness," and **Hebrew has the
  single highest hallucination rate (16.81%) of all 30 languages tested** (Sindhi lowest, 5.83%).
- **Relevance here:** An independent data point corroborating that Hebrew LLM generation is unusually
  error-prone — though the paper offers no mechanism for why, making it motivation rather than evidence
  for any specific cause.

### Detecting and Mitigating Hallucinations in Multilingual Summarisation (mFACT, arXiv:2305.13632v2)
- **What it found:** Cross-lingual transfer methods (MAD-X) both improve summarization performance and
  amplify hallucination relative to monolingual training; multilingual LLMs hallucinate far more in
  non-English languages, correlating with how little target-language data they saw in training; a
  simple loss-weighting-by-faithfulness training method reduces hallucination better than
  expert/anti-expert baselines.
- **Relevance here:** The clear empirical link between a language's training-data share and its
  cross-lingual hallucination rate reinforces the motivation for Hebrew-specific mitigation rather than
  assuming English-trained fixes transfer for free.

### Multilingual Summarization with Factual Consistency Evaluation (mFACE, arXiv:2212.10622v2)
- **What it found:** Using a finetuned multilingual NLI model to score XLSum training data across 45
  languages, finds up to 70% of training summary-document pairs are NOT entailed in many languages;
  training only on NLI-filtered data substantially improves faithfulness without hurting ROUGE.
- **Relevance here:** A relevant cautionary data point: most multilingual summarization training data is
  itself unfaithful, a plausible contributing factor to error rates in non-English training generally,
  though not demonstrated specifically for Hebrew or for morphological error types.

### Multi-FAct: Assessing Factuality of Multilingual LLMs using FActScore (arXiv:2402.18045v3)
- **What it found:** Extended to 9 languages via translation, GPT-4/3.5 show lower factual accuracy for
  non-English (especially low-resource) languages, with a pronounced American/European geographic bias.
- **Relevance here:** Background for the evaluation-metrics strand; Hebrew is not among the 9 languages
  tested.

### Multilingual Self-Taught Faithfulness Evaluators (STEMF, arXiv:2507.20752v1)
- **What it found:** Trains multilingual faithfulness evaluators purely from self-generated synthetic
  data; best models (trained on English only) beat strong baselines and approach GPT-4 across several
  benchmarks, with English-only training generalizing best regardless of test language.
- **Relevance here:** Background for the evaluation-metrics strand; no Hebrew coverage.

### Evaluating the Evaluator: Summarization Metrics and LLM-Judges beyond English (BASSE, arXiv:2503.17039)
- **What it found:** On a Basque/Spanish meta-evaluation benchmark, proprietary LLM judges (GPT-4o)
  correlate best with human judgment; consistency (factual alignment) was the hardest criterion for
  every method in both languages.
- **Relevance here:** Background for the evaluation-metrics strand; no Hebrew, morphology, or mechanistic
  content.

### Challenges and Recommendations for LLM-as-a-Judge in Multilingual Settings (arXiv:2607.02235)
- **What it found:** Surveying 33 papers using LLM-as-Judge in multilingual settings, finds judge
  validation is systematically skewed toward languages where it's least needed, and judge reliability is
  empirically language-conditional (bias most pronounced in low-resource/non-Latin-script languages).
- **Relevance here:** A methodological caution relevant to any part of the broader project using
  LLM-as-judge on Hebrew outputs — judge reliability on Hebrew specifically cannot be assumed without
  direct validation.

### How Reliable is Multilingual LLM-as-a-Judge? (2025.findings-emnlp.587)
- **What it found:** Across 5 judges, 5 tasks, 25 languages, LLM-as-Judge shows poor cross-language
  consistency (Fleiss' κ ≈0.3), performs worst on low-resource languages; neither scale nor
  multilingual-specific training helps.
- **Relevance here:** Background for the evaluation-metrics strand; Hebrew appears only incidentally as a
  WMT23 translation-target language.

### M-Prometheus: A Suite of Open Multilingual LLM Judges (arXiv:2504.04953)
- **What it found:** M-PROMETHEUS, fine-tuned on synthetic (not translated) multilingual data across 6
  training languages (Hebrew not among them), outperforms open judges and even GPT-4o on multilingual
  judging benchmarks; synthetic data beats translated data, and backbone choice matters more than scale.
- **Relevance here:** Background for the evaluation-metrics strand; Hebrew appears only as a
  general-capability benchmark language, not a training or morphology-focused one.

---

### E. Summarization factuality evaluation metrics & benchmarks (21 papers)

Background for the separate evaluation-metrics strand of the broader project (detecting/scoring
factual-consistency errors) — not directly load-bearing for this document's causal/repair goal, listed
here for completeness since the user asked for all papers read.

- **ALIGNSCORE** (arXiv:2305.16739) — a single 355M RoBERTa "alignment" function trained by unifying
  4.7M examples across 7 tasks outperforms prior factual-consistency metrics across 22 benchmarks and
  matches larger LLM judges.
- **AMRFact** (arXiv:2311.09521) — generates synthetic non-factual training summaries by perturbing AMR
  graphs across 5 error types, yielding a classifier reaching 72.3%/64.1% balanced accuracy on
  AggreFact-CNN/XSUM; its predicate/entity/circumstance/discourse-link/out-of-article typology
  structurally parallels this project's own error categories, but applied to detector training data, not
  causal mechanism.
- **A Closer Look at Claim Decomposition** (2024.starsem-1.13) — FACTSCORE's measured factual-precision
  score changes substantially depending on which claim-decomposition method is used; the paper's own
  DR-ND decomposition yields far more supported subclaims than prior methods.
- **Annotating and Modeling Fine-grained Factuality in Summarization** (2021.naacl-main.114) — synthetic
  factuality-training data targets a different error distribution than real model errors; a small
  human-annotated, dependency-arc-level dataset trains a much better detector (DAE, 78.7% balanced
  accuracy) that can also mask non-factual tokens during summarizer training.
- **BARTScore** (arXiv:2106.11520) — reframing evaluation as conditional generation probability (via
  pretrained BART) beats existing unsupervised metrics in 16/22 settings across MT, summarization, and
  data-to-text.
- **Evaluating the Factual Consistency of Abstractive Text Summarization / FactCC** (arXiv:1910.12840v1) —
  FactCC, trained on cheap rule-based transformations (paraphrase, entity/number/pronoun swap, negation,
  noise), outperforms NLI/fact-checking-trained baselines (74.15% vs. ~52%); its perturbation taxonomy
  names the same error families (entity swap, negation deletion) this project studies, as detector
  training inputs rather than a causal account.
- **FactCG** (2025.naacl-long.258) — a graph-based multi-hop synthetic data method (CG2C) for fact-checker
  training beats MiniCheck/AlignScore/GPT-4o on the 11-dataset LLM-AggreFact benchmark.
- **FAVA** (arXiv:2401.06855) — a 6-category hallucination taxonomy and FAVABENCH find ChatGPT/Llama2
  include ≥1 hallucination in 59.8–70.2% of responses; a trained retrieval-augmented model beats
  ChatGPT/GPT-4 by 23.7% on fine-grained detection.
- **FineSurE** (2024.acl-long.51) — splits LLM-based evaluation into sentence-level fact-checking plus
  keyfact alignment, reaching 86.4% balanced accuracy with GPT-4, beating NLI/QA-based baselines.
- **JUDGE-BENCH** (arXiv:2406.18403) — across 11 LLMs and 20 datasets, LLM-judge agreement with humans is
  highly inconsistent (avg. Cohen's κ 0.10–0.28); CoT prompting gives no reliable improvement.
- **Localizing Factual Inconsistencies (QASemConsistency)** (arXiv:2410.07473v3) — decomposing text into
  atomic predicate-argument QA pairs achieves higher inter-annotator agreement and correlates much better
  with human preference than token- or claim-level alternatives.
- **On Faithfulness and Factuality in Abstractive Summarization** (arXiv:2005.00661) — large-scale XSum
  annotation finds hallucinated content in >70% of single-sentence summaries across every system
  including human references; entailment-based metrics correlate far better with human judgment than
  ROUGE/BERTScore.
- **QAFactEval** (arXiv:2112.08542v2) — a systematic component-level ablation of QA-based metrics beats
  prior QA-based metrics by 14% average balanced accuracy and outperforms entailment-based metrics.
- **SEAHORSE** (2023.emnlp-main.584) — a 96K-summary, 6-language, 6-quality-dimension human-rated dataset;
  metrics trained on it generalize zero-shot to TRUE/mFACE, reaching up to 0.94 ROC-AUC.
- **SummaC** (2111.09525v1) — shows NLI models fail at document-level inconsistency detection only from a
  granularity mismatch; sentence-level splitting + aggregation (SummaC-Conv) raises balanced accuracy to
  74.4%, 5 points over prior SOTA.
- **Stress Testing Factual Consistency Metrics for Long-Document Summarization** (2026.acl-long.1472) —
  all 6 tested metrics give inconsistent scores under meaning-preserving perturbations and degrade on
  high-information-density claims with dispersed evidence.
- **TRUE** (2204.04991v3) — standardizes 11 datasets into one binary benchmark; large-scale NLI and QG-QA
  are the strongest individual metrics and are complementary; all methods degrade sharply past ~200
  tokens.
- **TrueTeacher** (2023.emnlp-main.127) — synthetic training data labeled by a 540B LLM on real
  model-generated (not perturbed human-written) summaries improves a consistency model from 82.7 to 87.8
  ROC-AUC, outperforming its own 50×-larger teacher.
- **Truth or Mirage? (LLM-Oasis)** (2026.cl-1.1) — an 81K-passage end-to-end factuality benchmark; even
  the strongest LLMs reach only ~60–69% balanced accuracy; a small fine-tuned modular pipeline matches
  GPT-4o with far fewer parameters.
- **Understanding Factual Errors in Summarization (AggreFact)** (2023.acl-long.650) — aggregating 9
  datasets by summarizer era shows most reported metric gains are actually gains on easier errors from
  outdated summarizers; balanced accuracy drops ~10 points from old to frontier summarizer outputs.
- **Understanding Factuality in Abstractive Summarization with FRANK** (2021.naacl-main.383) — a
  linguistically grounded factual-error typology (semantic-frame, discourse, content-verifiability) and
  2,250 human-annotated summaries; entailment-based metrics correlate best overall, but all only weakly
  (ρ≈0.16–0.20).

---

### F. Statistical & evaluation methodology (5 papers)

General methodology background, applicable to comparing any of this project's own experimental
conditions (e.g. repair method A vs. B across seeds), not about Hebrew or causal mechanism themselves.

- **Deep Dominance** (P19-1266) — the Almost Stochastic Dominance (ASO) test can make a confident
  decision between two models' score distributions in 100% of 510 real comparisons tested, vs. 49% for
  comparing means and <1% for strict stochastic-order tests.
- **A Statistical Analysis of Summarization Evaluation Metrics using Resampling Methods** (arXiv:2104.00054) —
  bootstrap/permutation resampling shows metric-vs-human correlations have very wide, often-overlapping
  confidence intervals; recommends BOOT-BOTH/PERM-BOTH as the statistically soundest choices.
- **The Hitchhiker's Guide to Testing Statistical Significance in NLP** (P18-1128) — most ACL/TACL 2017
  papers (117/180) report no significance test at all, and many that do use an inappropriate one;
  proposes a decision-tree protocol for choosing the right test.
- **The Human Evaluation Datasheet (HEDS)** (2103.09710) — a standardized questionnaire for documenting
  human-evaluation experiments in NLP, intended to make evaluations comparable and reproducible.
- **Ties Matter: Meta-Evaluating Modern Metrics with Pairwise Accuracy and Tie Calibration** (2305.14324) —
  existing Kendall's τ variants mishandle ties (up to 53% of pairs tied in WMT'22 data); a pairwise
  accuracy with tie calibration re-ranks metrics substantially differently and more fairly.

---

## File manifest

| Research lead | Folder | What it covers |
|---|---|---|
| Cross-model root cause | `cross_model_root_cause/` | §1.1, §1.4 — correlational + causal tokenization analysis across 14 models |
| Causal tracing pilot | `causal_tracing_pilot/` | §1.2, §1.3, §1.6, §2.2, §2.3, §2.4, §2.4b, §2.4c, §2.4d, §2.4e, §2.4f, §2.4g, §2.4h — cases 1-8 diagnosis, real-erring-model tokenizer checks, Qwen3-family scaling check, generalization test, DoLa + prompt-side repair tests |
| Representation geometry pilot | `representation_geometry_pilot/` | §1.5 — error-family directions in activation space |
| Activation steering pilot | `activation_steering_pilot/` | §2.1 — causal steerability of the gender-error direction |
| Jev judge pilot | `jev_judge_pilot/` | §Part 3 — evaluation-metrics strand, not causal/repair |
| Post-training audit | `posttrain_audit/` (data in `paper/results/eval/posttrain_audit/`) | Does instruction tuning, reasoning training or 8/4-bit quantization create the errors? Minimal-pair margins on 90 real errors, Qwen3/DictaLM-3.0 1.7B (no effect; errors already in base models) |
| Current-model check | `current_model_check/` | §Part 3 — confirms the error pattern still holds on newer models |
| Parsed papers | `../parsed_papers/{pdf,docling}/` | §Part 4 — 68 full papers read and summarized |
| Novelty round 3 | `../../reports/Novel research leads for MorphEvalHeb 3.md`, `../../research_notes/Novel research leads for MorphEvalHeb 3/` | Part 0 — ranked leads and run plan for the paper (2026-12-18) |
| Novelty round 4 (triage of external leads) | `../../reports/Novel research leads for MorphEvalHeb 4.md` | Part 0b — verdict per proposed direction, MorphDense design, updated order |
| Root-cause battery | `causal_tracing_pilot/battery/` | Pre-registered cause battery on 34 DictaLM 2.0 errors vs 62 controls (`RESULTS_v2_dictalm2.md`) |
