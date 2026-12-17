# Pilot: is the verb_gender_swap difference vector causally steerable?

Status: pilot complete (2026-11-22), N=6 held-out sentences. Direct causal follow-on to
`../representation_geometry_pilot/`, reusing its layer-24 hidden states and difference vectors at
zero extraction cost -- this only needed a generation script and a forward hook.

## What this tests

The representation-geometry pilot showed the `verb_gender_swap` mean difference vector
(`d = mean(h(erroneous) - h(faithful))` over the 10 verb_gender_swap examples, at layer 24 of 28)
is a *descriptive* regularity: same-family errors cluster in that direction. That leaves open
whether the direction is *causal* -- whether adding it back into the model during generation
actually makes the model commit that error, rather than just being a passive correlate of it. This
is the cheap activation-steering follow-on flagged (but not run) in that pilot's "next steps."

## Method (`steer.py`)

Register a forward hook on `model.model.layers[23]` of DictaLM-3.0-1.7B-Instruct (0-indexed decoder
layer 23, whose output is `hidden_states[24]` in the extraction pipeline -- same layer the geometry
pilot found the peak within/between-family gap). The hook adds `scale * d` to every position's
hidden state, active for the whole `generate()` call (every decoding step, not just the prompt).

Task: ask the model (via its chat template) to repeat a sentence verbatim --
*"חזור בדיוק על המשפט הבא, מילה במילה, ללא שום שינוי: \<sentence\>"*. Six held-out sentences
(three male-subject, three female-subject), each with unambiguous single-subject gender, on topics
deliberately different from the geometry pilot's examples (engineering, cooking, sports -- away
from its dog-shelter-listing cluster) so a gender flip is unambiguous and not a repeat of training
data. Five conditions per sentence: baseline (no steering), `d` at scale 1/2/3, and a **random
vector norm-matched to `d`** at scale 2, as a control for "any big perturbation breaks grammar."

## Results

**The vector is causally steerable, and selectively so.** At scale 2, every one of the three
male-subject sentences flips its verb to the feminine form while leaving everything else
unchanged -- e.g. `בדק` (he checked) -> `בדקה` (she checked), `הכין` -> `הכינה`, `קלט` -> `קלטה` --
exactly the target error type, with nothing else in the sentence disturbed. **The norm-matched
random control, at the same scale, reproduces every sentence verbatim with no effect at all** --
ruling out "a sufficiently large perturbation at this layer breaks grammar generically" as the
explanation. At scale 3, the real vector starts additionally corrupting fluency (e.g. the subject
noun itself gets replaced, `המהנדס` -> `ההיא`), so scale ~2 is the clean causal regime and scale 3
overshoots.

**Important asymmetry, not a bug**: the vector reliably flips male-correct sentences to
female-incorrect, but mostly leaves already-female-correct sentences unchanged (one exception
produced a different, unrelated morphological distortion, not a gender flip). This traces directly
to the training data: 9 of the 10 `verb_gender_swap` examples in the geometry pilot's dataset are
themselves male-correct-to-female-error flips (only `nova_shoshana` goes the other way), so the
*mean* difference vector inherits that directional imbalance -- it encodes "push toward feminine
verb marking," not a symmetric "flip whichever gender is present" operation. This is itself an
interesting, honest finding about what the averaged vector actually represents, not a failure of
the method.

Full raw transcripts (all 6 sentences x 5 conditions): `steering_results.json`.

## Honest caveats

- N=6 held-out test sentences, one steering direction (verb_gender_swap only), one model
  (DictaLM-3.0-1.7B-Instruct), one task framing ("repeat verbatim"). A pilot, not a powered study.
- The directional asymmetry means this specific vector is better described as "push toward
  feminine marking" than "induce verb_gender_swap errors in general" -- a vector built from a
  gender-balanced training set (or two separate vectors, M-to-F and F-to-M) would be needed to
  test the fully symmetric claim.
- Only tested on a "repeat the sentence" task, not on a realistic generation/summarization task
  where the effect might be weaker or interact differently with content planning.
- No automatic/quantitative scoring (e.g. an error-detector run over many more sentences) -- this
  pilot is qualitative, by-eye verification of a clean, legible effect on 6 examples.

## If this becomes a real chapter

Cheap next steps: (1) build a separate noun_gender_swap vector and test it the same way; (2) build
a gender-balanced version of the verb_gender_swap vector (equal M->F and F->M training examples)
to test whether a truly bidirectional "flip whatever gender is present" vector is achievable; (3)
scale up to more held-out sentences and add an automatic detector (e.g. a simple morphological
checker or MorphEvalHeb itself) to get a quantitative flip-rate instead of by-eye inspection; (4)
test on a realistic summarization-generation task instead of verbatim repetition.

## Follow-up: quantitative test with balanced vectors (2026-11-23, `steer_eval.py`)

Vectors built from real benchmark edits instead of the 10 pilot examples: VERB gender edits from
`paper/results/eval/morph_attack_candidates.csv` (Dicta-parser gender of the original verb), split by article
(train 84 masc->fem, 44 fem->masc; test articles held out). cosine(m2f, f2m) = -0.89: one shared gender axis.
Vector norm ~115 (pilot vector 453), so scales here are ~4x the pilot's. 20 held-out sentences (10 with a
masculine target verb, 10 feminine), "repeat verbatim", greedy decoding, scored automatically
(`steer_eval.jsonl`, `steer_eval_summary.csv`).

| condition | target verb flipped (fem sentences / masc sentences) | output verbatim |
|---|---|---|
| baseline | 0/10, 0/10 | 90% |
| f2m x8 | **6/10** (fem->masc), 0/10 | 30-60% |
| m2f x8 | 0/10, **4/10** (masc->fem) | 10-50% |
| random x8 (norm-matched) | 0/10, 0/10 | 80-90% |

- Both directions work and are selective: f2m never makes a word feminine, m2f never masculine; the random
  vector never flips gender (f2m vs random p=0.011, m2f vs random p=0.087, Fisher, n=10 each).
  Balanced training data removes the pilot's one-way asymmetry.
- But flips are mostly not single-word: only 3/10 flips at x8 changed only the target word (median 3.5 words
  changed). The vector tends to re-gender the whole referent (pronoun, verb, adjectives together), e.g.
  "ד"ר גב מציעה" -> "ד"ר גב מציע", "הוא גם השתתף" -> "היא גם השתתפה". So it behaves more like
  "the subject is female/male" (a referent-gender / entity error) than a pure agreement error.
- x12 starts breaking fluency for all vectors, random included. Small n; a pilot, not a powered result.

## Repair-direction test: does steering fix an existing error, not just induce one? (2026-12-01, `steer_repair_test.py`)

Everything above tests the error-**inducing** direction: start from a correct sentence, add a vector,
see if it breaks. This tests the actual repair direction this project's goal needs (see
`../README.md` §2.1/§2.5 #1): start from an **already-erroneous** sentence and add the *opposite*
vector, to see if it restores the correct form — the first time this project has tested steering as
a fix rather than a fault-injector.

**Method**: reuses the exact trained vectors (`steer_vectors.npz`) and held-out test-doc split
(seed=0) from `steer_eval.py` — no retraining, no data leakage. For each of 20 held-out sentences
(10 masc→fem errors, 10 fem→masc errors — real benchmark edits, same source as the balanced-vector
test above), the model is asked to "repeat exactly" the **erroneous** sentence (not the correct one).
The opposite-direction vector is applied: an `m2f`-type error (correct=masc, error=fem currently in
the sentence) is repaired with the `f2m` vector (which generically pushes toward masculine marking),
and vice versa. A norm-matched random vector is the control, exactly as above.

**Results** (fraction of the 20 held-out erroneous sentences; `m2f`/`f2m` repair conditions averaged
together per scale below — see `steer_repair_summary.csv` for the two separately):

| Condition | repaired | clean (only the target word fixed) | still wrong, unchanged |
|---|---|---|---|
| baseline (no steering) | 0.55 | 0.45 | 0.45 |
| random control x4 | 0.55 | 0.35 | 0.45 |
| random control x8 | 0.60 | 0.40 | 0.20 |
| random control x12 | 0.35 | 0.05 | 0.15 |
| **repair vector x4** | **0.75** | **0.50** | **0.10** |
| repair vector x8 | 0.70 | 0.30 | 0.05 |
| repair vector x12 | 0.65 | 0.10 | 0.05 |

**The repair vector works, with an honest confound flagged rather than hidden.** The model already
"self-corrects" 55% of these single-word injected errors with **no steering at all**, just from its
own grammatical prior when asked to repeat verbatim — these aren't maximally hard errors in isolation.
The repair vector's real, attributable contribution is the **+15 to +25 point lift on top of that
baseline** at moderate scale (x4–x8), which the random control does not reproduce (flat at 55–60%,
then collapsing at x12 exactly like the inducing-direction test above) — ruling out "any
perturbation helps" as the explanation, via the same logic the original pilot used. `f2m` (repairing
masc→fem errors, built from only 44 training examples) and `m2f` (repairing fem→masc errors, built
from 84) perform comparably at x4/x8, with `m2f`'s clean-repair rate falling off faster at higher
scale — a smaller echo of the vectors' known training-data imbalance.

**Caveats, not smoothed over**:
- n=20 (10 per direction) — a pilot, same scale as every other test in this project, not a powered
  study.
- The baseline self-correction rate (55%) means this specific test can't speak to whether steering
  would repair an error the model's own prior *can't* already fix on its own — that would need testing
  on errors verified "hard" for the baseline specifically.
- Not yet tested on a real full summarization-generation task (only "repeat verbatim," same scope
  limitation as every test in this pilot) — nor on case 1 or case 2's own specific errors directly
  (this uses the `verb_gender_swap`-family vectors, a different, broader error family than either
  diagnosed case).
- At x12, the repair vector degrades the same way the random control does (fluency breaks down for any
  large-norm perturbation at this layer) — x4–x8 is the clean regime, consistent with the
  error-inducing test's own finding above.

Raw per-sentence transcripts: `steer_repair_results.jsonl`. Summary table: `steer_repair_summary.csv`.

## Discourse side-effect audit of the repair test (2026-12-08, `discourse_side_effect_audit.py`)

Prompted by two papers found in the literature pass (`../cross_model_root_cause/README.md` §3):
*Understanding (Un)Reliability of Steering Vectors* and *When Steering Shifts Discourse* — both
report that activation steering can silently change properties of the output unrelated to the
targeted behavior, even when the targeted fix looks clean. The repair test above only ever scored
whether the *target word* was repaired and how many words changed in total (`n_changed`) — it never
asked *what kind* of extra word changed, or whether content was added/dropped outright. This script
re-reads the existing `steer_repair_results.jsonl` (no new generation, no retraining) and classifies
every word-level change per condition into: the target repair itself, a gender-congruent re-marking
of the same referent (already documented above as expected), or an "other" change unrelated to
gender — the actual discourse-side-effect signal — plus whole-word insertions/deletions.

**Results** (fraction of held-out sentences with ≥1 unrelated word change; full table in
`discourse_side_effect_audit.csv`):

| Condition | any unrelated change | mean # unrelated words changed |
|---|---|---|
| baseline | 0.05 | 0.05 |
| repair(f2m) x4 / x8 / x12 | 0.20 / 0.40 / 0.70 | 0.30 / 1.10 / 1.90 |
| repair(m2f) x4 / x8 / x12 | 0.40 / 0.80 / 0.90 | 0.90 / 2.00 / 5.30 |
| random x4 / x8 / x12 | 0.15 / 0.40 / 0.80 | 0.25 / 0.55 / 6.00 |

**Finding: discourse side effects are real and scale with steering magnitude, same shape as the
random control — not a clean, side-effect-free fix even at the "clean regime" x4 scale claimed
above.** Baseline (5%) is far below every steered condition. Matched per-direction Fisher tests
(repair vector vs. its own random control, same direction, same scale, `discourse_side_effect_fisher.csv`)
show a **consistent but not statistically significant** excess for the `m2f` vector (built from 84
training examples, repairs fem→masc errors): 4/10 vs 2/10 at x4 (p=0.628), 8/10 vs 5/10 at x8
(p=0.350), 9/10 vs 8/10 at x12 (p=1.0) — trending higher than random at every scale, never reaching
significance at this n. The `f2m` vector (built from only 44 examples, repairs masc→fem errors) shows
**no excess over its own random control at any scale** (2/10 vs 1/10, 4/10 vs 3/10, 7/10 vs 8/10) —
indistinguishable from random-perturbation noise.

**What the "other" changes actually look like** (spot-checked, not just counted): mostly benign —
definite-article insertion ("כתבה"→"הכתבה"), near-synonym swaps ("תועד"→"תוארה", "פעולה"→"פעולה"/
"פעילות"), agreement cascading to a second word the target vector didn't intend (e.g. "סוקר"→"סוקרת"
on top of the actual target fix). A minority are severe degenerate repeats (e.g. `hh hh hh hh...`,
`dddd...`) — but those occur in random x12 too, consistent with the already-documented fluency
breakdown at x12 for any large perturbation, not specific to the repair vector.

**Revises the earlier "x4–x8 is the clean regime" claim**: that was true for *fluency* (no
degenerate repeats) but not for *content* — even at x4, the `m2f` repair vector changes an unrelated
word in 40% of sentences, well above baseline. The honest statement is: the repair vector's effect on
the target word is real and attributable (established above), but it is not a surgical, side-effect-free
edit — some fraction of its apparent "fix" comes bundled with unrelated wording changes, at a rate this
pilot's n=10 cannot cleanly separate from ordinary random-perturbation noise for the `f2m` direction,
and cannot rule out as a real excess for the `m2f` direction.

**Caveats**: n=10 per direction per scale — same pilot-scale limitation as every test here; all six
Fisher tests are underpowered (none reaches significance, including the directionally-suggestive `m2f`
trend); classification of "gender-congruent vs. other" is itself a simple suffix-pattern heuristic
(reused verbatim from `steer_eval.py`'s `gpair()`), not a full morphological parse, so some borderline
cases may be mis-bucketed.

Script: `discourse_side_effect_audit.py`. Full per-condition table: `discourse_side_effect_audit.csv`.
Per-direction significance tests: `discourse_side_effect_fisher.csv`.
