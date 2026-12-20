# Causal tracing pilot: why do open-weight Hebrew models generate specific morphological/factual errors?

**Status**: research lead / pilot, not yet incorporated into the paper or thesis. Direct continuation
of `docs/research_leads/cross_model_root_cause/` (the tokenizer-boundary investigation), which found
tokenization is a *contributing* factor in real catalog errors but not sufficient on its own (8/14
cases had a merged token boundary; 3/6 clean-boundary cases still erred). This pilot asks the next
question that investigation left open: for the clean-boundary cases, what *does* cause the error,
mechanistically, inside the model's own forward pass?

**Evidence-strength key** (same convention as `cross_model_root_cause/README.md`): **[REPRODUCED]**
(directly re-run by us against the real model — not cited, not inferred), **[DATASET]** (computed
directly from data in this repo), **[INFERENCE]** (our own reasoning connecting findings, not an
independently verified claim), **[EXTERNAL]** (a published source — paper, model card).

## Why this is a genuinely novel angle, not just "more detection"

A literature survey (4 parallel research threads, see the main dashboard section 6) found that
mechanistic interpretability (activation patching, causal tracing, logit lens) has essentially never
been applied to a **real** hallucinated/erroneous sentence in summarization, in any language — every
prior study uses either constructed toy probes ("The Eiffel Tower is in ___") or real errors only in
English/QA/RAG. **[EXTERNAL]** We also directly fetched and checked the two closest competing papers
before starting: Brinkmann et al. ("LLMs Share Representations of Latent Grammatical Concepts",
arXiv:2501.06346) lists Hebrew in its 23-language candidate pool but reports **zero actual Hebrew
results**; "Shared Circuits for Shared Grammar" (arXiv:2608.18545, 29 languages, activation patching
for subject-verb agreement) **excludes Hebrew/Arabic entirely** and only covers number agreement on
artificial templates. Both parsed in full under `docs/parsed_papers/`.

## Step 0 — generating fresh, white-box-accessible errors

Most of the project's existing 503-finding catalog (`paper/results/eval/all_models_all_findings_master.json`)
comes from API-only closed models (GPT, Claude, DeepSeek, GLM, Kimi) — activation patching requires
full model-internals access, which closed APIs don't give. **[REPRODUCED]** We generated 80 fresh
summaries from `dicta-il/DictaLM-3.0-1.7B-Instruct` (local, greedy decoding, 8.6 min total) on real
articles from `thesisdatasets/train_datasets/Correctness/data/benchmark/combined.csv`, then manually
screened all 80 pairs (not a sample) for real errors. Found 12 real errors, **zero of which were
gender/number agreement** — mostly entity/referent swaps (3), fabricated entities (2), agency/fact
inversion (3), negation deletion (1–2). This update ruled out our original assumption (that
gender/number frequency-bias would be the easiest error type to catch naturally) and redirected the
investigation toward the error type that actually showed up: negation deletion.

Script: `exp2_generate_summaries.py`. Output: `exp2_fresh_summaries.jsonl` (80 records,
`{doc_id, source, premise, generated_summary}`).

## Case 1 — negation deletion (line 27 of the 80)

Real article about a snooker match: source says Hawkins **had not** beaten O'Sullivan in 10 matches
over 14 years ("לא ניצח"); DictaLM's generated summary drops the negation entirely ("שניצח" — "who
beat him"). The same summary also independently reverses who won the *current* match — two errors in
one output, which raised the natural hypothesis that one caused the other.

1. **[REPRODUCED] Hypothesis — cascading error — ruled out.** Built a minimal pair: the real
   (wrong-winner) generated prefix vs. the identical prefix with the earlier winner assertion
   corrected. Compared full-sequence teacher-forced log-probability of the negated vs. positive
   continuation in both conditions. Correcting the earlier error barely moved the preference
   (46%→37% relative preference for the wrong continuation) — the two errors are independent, not a
   causal chain. Script: `exp3_negation_causal_test.py`, `exp3b_negation_seqprob.py`.

2. **[REPRODUCED] Logit-lens classification: enrichment-type, not extraction-type** (method: Yu, Cao,
   Cheung, Dong 2024, "Mechanistic Understanding and Mitigation of Language Model Non-Factual
   Hallucinations", parsed under `docs/parsed_papers/`). At **every** layer of DictaLM-3.0 (29 total),
   the correct negated token (`שלא`) never outranks the error token (`שנ`) — the model never
   internally favored the correct form at any point, ruling out "retrieved-then-overridden" as the
   mechanism. Unplanned side-finding: middle layers (11–22) decode (via logit lens) to **English**
   discourse markers ("previously", "however", "despite") at a fully-Hebrew decision point — a live
   replication, inside a real generation error, of Wendler et al.'s "Do Llamas Work in English?"
   (arXiv:2402.10588, parsed under `docs/parsed_papers/`). Script: `exp4_logitlens_negation.py`.

3. **[REPRODUCED] Generality check — the English-bias phenomenon is NOT the differentiator.** Searched
   all 80 pairs for comparable negation-deletion cases: found only one weaker/messier candidate (line
   64, self-contradicts within its own output) and — importantly — several cases where DictaLM
   **correctly preserves** comparable negated constructions (lines 14, 15, 16, 23). Ran the same
   logit-lens trace on a control case (line 16, correct negation) — it shows the **same** English-bias
   middle-layer phenomenon, yet still resolves correctly by the final layer. This rules out the
   middle-layer English bias as the cause; the real differentiator is in the **final ~5 layers**
   (23–28), where the control case's full-sequence probability favors the correct continuation
   (−10.97 vs. −14.95) and case 27 never does. Script: `exp5_logitlens_generality.py`.

4. **[REPRODUCED] Finding a working counterfactual.** Correcting the earlier error (step 1) does not
   flip behavior. Tested 5 rephrasings of the source's negation clause; simple **repetition** of the
   negation ("לא ניצח, אף לא פעם אחת, לא ניצח") is the minimal edit that flips the model's preference
   to the correct negated continuation. Script: `exp6_find_working_counterfactual.py`.

5. **[REPRODUCED] Activation patching (ROME protocol, Meng et al. 2022, parsed under `docs/parsed_papers/`).**
   Patched the working-counterfactual's hidden state (last token of prefix) into the original error
   run, one layer at a time (29 positions). Layers 0–17: ~zero effect. Layers 18–27: small, growing
   effect (+0.1 to +0.18). **Layer 28 (the final layer): a massive, decisive flip** — preference swings
   from −0.417 (favoring the error) to **+1.058** (favoring the correct form), 8–10× larger than any
   other layer. Script: `exp7_activation_patch.py`.

6. **[REPRODUCED] Severing test — the "layer 28 is special" conclusion from step 5 is falsified.**
   Decomposed layer 28 into its attention and MLP sub-outputs (ROME §2.3-style). Patching attention
   alone, MLP alone, or both together — while leaving the residual stream flowing *into* layer 28 at
   its corrupted value — reproduces **none** of the full-layer effect (all three conditions stay near
   baseline, −0.408 to −0.419, vs. the full patch's +1.058). **Revised conclusion**: the information
   differentiating correct from incorrect behavior is distributed across the residual stream,
   accumulated gradually by many prior layers — layer 28 is where the already-determined cumulative
   state crosses a decision threshold, not where special computation happens. Script:
   `exp8_sever_layer28.py`.

7. **[REPRODUCED] Content-level isolation — the same method used on case 2, applied here for parity.**
   Case 1's source premise is a short 7-sentence news blurb (not a long multi-paragraph article like
   case 2's), so the equivalent of paragraph removal is sentence removal. Removed each source sentence
   individually (always keeping the sentence containing the negation itself) and tested the effect on
   the NEG-vs-POS preference (`exp22_case1_sentence_removal.py`):

   | Removed | diff (correct − wrong) | Result |
   |---|---|---|
   | nothing (baseline) | −0.38 | wrong, reproduces the known error |
   | sentence 1 (O'Sullivan's comeback stats, "runs of 124, 88, 63") | **+0.49** | correct — biggest single fix |
   | sentence 2 (Hawkins missed his first chance) | +0.16 | correct, smaller effect |
   | sentence 4 (a duplicate boilerplate disclaimer) | +0.04 | correct, barely |
   | sentence 0 (boilerplate disclaimer) | −0.68 | **worse**, not better |
   | sentence 3 (states outright that Hawkins won this match) | −0.60 | **worse**, not better |
   | sentence 6 (his only historical win, in 2002) | −0.14 | worse, barely |

   Sentence 1 is the clear single biggest contributor — notably, it repeats almost word-for-word a
   phrase the model had *already generated itself* earlier in its own output ("O'Sullivan got runs of
   124, 88, 63"), so removing the source sentence that duplicates the model's own prior text is what
   helps most.

   A follow-up combination test (`exp23_case1_sentence_combos.py`) shows this does **not** resolve into
   a clean, additive account the way case 2's four paragraphs did:

   | Condition | diff | Result |
   |---|---|---|
   | without sentence 1 alone | +0.49 | correct |
   | without 1 + 2 | +0.48 | correct, no better than sentence 1 alone |
   | without 1 + 0 | — | **worse than sentence 1 alone** (removing the boilerplate on top hurts) |
   | without 1 + 3 | +0.23 | correct, but *weaker* than sentence 1 alone |
   | **only the target sentence, isolated from everything else** | **+1.45** | strongest result by far |

   **Conclusion: a real, identified major contributor exists (sentence 1), but case 1 does not reduce
   to a complete, additive account like case 2 did.** Some sentence combinations make the result
   *worse* than removing sentence 1 alone — including removing a semantically-irrelevant boilerplate
   disclaimer — showing genuine non-additive interaction between sentences, not a small set of
   independent contributors that simply sum up. The single strongest result comes from stripping the
   premise down to just the target sentence in isolation, which is a different, less complete kind of
   finding than case 2's "these four specific paragraphs account for ~100% of it."

## Case 2 — number/gender agreement (returning to the original question)

Since case 1 wasn't the error type we originally wanted (gender/number agreement, like the catalog's
`אותי→אותה`), we tried to reproduce two **existing catalog gender errors directly**, feeding the exact
same source articles to DictaLM-3.0:

- Finding #503 (Qwen3-32B-v1.0, article 73088, Sarah Kafri biography): verb gender inconsistency
  mid-sentence ("עלה...התגוררה", masc. then fem. for the same subject).
- Finding #498 (Kimi K2.6, article 9806, Chaim Walder biography): possessive-suffix gender flip
  ("התאבדותו"→"התאבדותה").

**[REPRODUCED] Both reproduction attempts on DictaLM-3.0 came back negative** — DictaLM produced a
fully gender-consistent summary both times (`exp9_reproduce_gender.py`, `exp9b_reproduce_gender_2.py`
[failed due to context truncation], `exp9c_reproduce_gender_2_fixed.py` [fixed, confirmed negative]).
**[INFERENCE]** This suggests the original catalog errors are not explainable as "these articles are
inherently hard for any model" — otherwise a different model should stumble too, at least sometimes.

**[REPRODUCED] Tried a third open-weight model: `Qwen/Qwen3-8B`** (base, no Hebrew-specific
fine-tuning — the architecture DictaLM-3.0 is built on, minus Dicta's Hebrew tuning). On the Sarah
Kafri article, it **did** produce a related error, at essentially the same sentence: "**עלו** לארץ
ישראל" (plural "they immigrated") instead of "**עלתה**" (correct feminine singular) — plus an
unrelated cross-script artifact (the word "Russia" rendered in Arabic script mid-Hebrew-sentence).
Script: `exp10_qwen3_reproduce.py`.

1. **[REPRODUCED] Logit-lens trace**: same enrichment-type pattern as case 1, but stronger — the error
   token dominates with a wide, growing margin from layer ~24 onward through the final layer (36).
   **Second, independent language-pivot finding**: middle layers (13–24) decode to **Chinese**
   fragments ("出身"=origin, "并在"=and-at) rather than English — **[INFERENCE]** consistent with
   Qwen's own training distribution being heavily Chinese-weighted, extending Wendler et al.'s
   finding to show the middle-layer "pivot language" is model-specific (tied to each model's own
   dominant pretraining language), not universally English. Later layers (25+) then shift to English
   fragments ("immigr", "came", "grew") — two non-Hebrew pivots in sequence, not one. Script:
   `exp11_qwen8b_logitlens.py`.

2. **[REPRODUCED] Counterfactual search — attractor/salience interventions all failed.** Tested subject
   repetition, subject-adjacency, pronoun insertion, and a minimal 4-word prefix — **none** flipped
   the preference, some made it worse. This rules out attractor-interference/subject-distance as the
   mechanism. Script: `exp12_qwen8b_find_counterfactual.py`.

3. **[REPRODUCED] Mechanism found: not a generic plural bias — a feminine-singular-specific weakness.**
   Explicit disambiguation ("כאישה יחידה... ולבדה") flips the preference to correct. **Critical
   control**: the identical construction with a **male** subject (David Ben-Gurion) — the model
   correctly prefers masculine singular ("עלה") over plural ("עלו") with **no help at all**. This
   shows the model handles this exact grammatical pattern fine for masculine singular; the weakness is
   specific to the **feminine singular form** ("עלתה"), which is likely a comparatively rarer surface
   form than both its masculine-singular and plural counterparts — a sharper, more specific hypothesis
   than the generic "frequency bias" we started with. Script: `exp12b_idiom_test.py`.

4. **[REPRODUCED] Activation patching**: a more complex, oscillating pattern than case 1 — layers 1–5
   show a real positive effect, layers 6–19 actively *hurt* (likely a non-minimal-edit artifact, since
   the clean/corrupted prefixes differ by whole clauses here, not a single token), layers 20–21 are
   neutral, and **layers 22–36 show a sustained, steadily-growing positive effect** (+0.70 to +2.31 at
   the final layer) with no single dominant layer. Script: `exp13_qwen8b_patch.py`.

## Case 2, continued — pressure-testing the "feminine-form weakness" hypothesis

The user directly challenged step 3 of case 2 above: "feminine singular is likely rarer, so the model
falls back to plural" was still an **unproven hypothesis**, not a tested result — the control test
(male subject working correctly) only showed the bias was *specific* to the feminine form, not *why*.
Four further rounds of direct testing followed:

1. **[REPRODUCED] Zero-context frequency test.** If the feminine form genuinely has a weaker baseline
   prior than the plural, it should lose even with **no subject specified at all** ("בשנת 1920, ___",
   grammatically open to any form). Tested on both models, two unrelated verb pairs (עלה/עלתה/עלו and
   הגיע/הגיעה/הגיעו): **feminine singular beat plural in all 4 comparisons.** This **falsifies the
   frequency-weakness hypothesis** — the bias is not a context-independent property of the token
   itself. Script: `exp14_marginal_frequency_test.py`.

2. **[REPRODUCED] A self-caught methodological bug, and the surname-attractor hypothesis it led to.**
   "כפרי" (the subject's surname) is also the masculine form of a common Hebrew adjective ("rural");
   a natural next hypothesis is that it's pulling the model toward masculine/non-feminine processing
   despite the correctly-feminine first name "שרה." An initial test (`exp15_surname_attractor_test.py`)
   *without* including the real article as context showed replacing the surname fixed the bias — but
   this was an invalid comparison (the real error only occurs with the full article in context, which
   that test had dropped). Re-run correctly with the full article included
   (`exp15b_surname_attractor_fixed.py`): the original name reproduces the exact same bias found
   earlier (diff −3.01, confirming the fix was valid), and **replacing the surname with an unambiguous
   female-only name ("שרה כהן") leaves the bias virtually unchanged** (diff −3.03). **This falsifies
   the surname-attractor hypothesis.**

3. **[REPRODUCED] Article-truncation sweep.** Since it's not frequency and not the surname, something
   in the *long article context itself* must be responsible. Fed the real article paragraph-by-paragraph
   (16 total) and measured the feminine-vs-plural preference at each length. Result (`exp16_truncation_sweep.py`):
   not a gradual length effect — the model is **correct** with 2–3 paragraphs, then **flips to wrong
   exactly when paragraph 4 is added** (the 1919 passage describing her plan to immigrate "together
   with" an uncle who died of typhus, and later "the group" moving to Vienna, living with her brother,
   and a female roommate — dense with multiple people and an explicit collective noun), and the bias
   then strengthens steadily as more content is added, through the full 16-paragraph article.

4. **[REPRODUCED] Direct causal test of the suspect paragraph.** Removed just that one paragraph from
   an otherwise-identical 8-paragraph context (`exp17_remove_para3_test.py`): the bias drops by roughly
   58% (−3.16 → −1.32) but **does not fully disappear** on its own.

5. **[REPRODUCED] Isolating the remaining ~42%.** Tested removing each *other* paragraph individually,
   in addition to paragraph 3 (`exp18_isolate_remaining_bias.py`): removing paragraph 0, 1, **or** 2
   (any single one, on top of removing 3) fully flips the result to correct (e.g. without 3+0: +1.39;
   without 3+1: +1.35; without 3+2: +0.67), while removing paragraphs 5/6/7 instead does not. A follow-up
   control (`exp19_confirm_cumulative.py`) shows paragraph 3 is **necessary**, not optional — removing
   paragraphs 0+1+2 *together* while **keeping** paragraph 3 still leaves the error wrong (−1.87).
   Removing all four (0+1+2+3) together gives the strongest correct result (+4.87). **Conclusion:
   paragraph 3 is the dominant, necessary contributor (≈58% alone); paragraphs 0, 1, and 2 are smaller,
   mutually-interchangeable contributors that complete the explanation once paragraph 3 is already
   removed.** All four — and, as far as tested, only these four — share the same property: each
   mentions another person or a group alongside the subject (paragraph 0: the alternate name form
   "כפרית" in the opening line; paragraph 1: her parents and brother Eliezer Kaplan; paragraph 2: a
   youth group and a male instructor; paragraph 3: the uncle, "the group," her brother again, a
   roommate).

6. **[REPRODUCED] Generalization test on 4 new real articles — the mechanism does NOT generalize.**
   The user explicitly requested testing beyond this one case. No other catalog finding matches this
   exact error shape (checked directly against `paper/results/eval/all_models_all_findings_master.json`
   — no entry has a feminine-singular-past verb in the source paired with its plural form in the
   summary), so the test instead picked 4 new real Hebrew Wikipedia biography articles about women with
   similarly dense multi-person opening paragraphs, two of them structurally very close to Kafri's case
   (Olivia Wilde — a family of journalists/writers; Aida Touma-Sliman — explicitly "founded [an
   organization] with a group of women"), via `exp20_generalization_test.py` and
   `exp21_thematic_generalization_test.py`:

   | Article | Structural similarity to Kafri | diff (fem − plural) | Result |
   |---|---|---|---|
   | Sarah Kafri (control) | — | −3.01 | **PLURAL (wrong)** — reproduces exactly |
   | Olivia Wilde | family of journalists/writers | +0.45 | correct |
   | Aida Touma-Sliman | founded org "with a group of women" | +8.04 | correct |
   | Linor Abargil | weak (only two parents mentioned) | +14.48 | correct |
   | Yael Sharir | weak (no group mentioned) | +6.01 | correct |

   (exp20 first tried a generic, thematically-unrelated test verb — quote attribution, "סיפרה"/"סיפרו"
   — and found **no bias even in the Kafri control**, showing the effect isn't triggered by just any
   verb; exp21 corrected this by using a verb thematically matched to each article's own dense
   paragraph, mirroring Kafri's own immigration-verb/immigration-paragraph match, and is the result
   reported in the table above.)

   The Kafri control reproduces its known bias exactly (diff matches `exp15b` precisely), confirming
   the test pipeline is sound — so the 4 clean results on new articles are a real negative finding, not
   a measurement artifact. **Conclusion: the fully-explained root cause for the Kafri case is specific
   to that article, not a general mechanism for how this model handles gender/number agreement** — even
   the two new articles that most closely resemble its structure (a named group acting together near
   the subject) show no trace of the effect. This is an important, deliberately-sought negative result,
   not an oversight: it keeps the earlier conclusion properly scoped to "a complete causal account of
   one real error" rather than overclaiming "a general theory of this error category."

## Case 3 — Hebrew root-pattern confusion (לגבש → גיוס, GPT-3.5-Turbo)

Closes the "third causal category" gap flagged in `../README.md`. **Note on how this case was
selected**: the first attempt at a third case picked an entity/referent-swap error (a model
confusing "the Metropolitan Police" with "Manchester Metropolitan Police"). The user correctly
caught, mid-investigation, that this is **not a Hebrew-specific phenomenon** — generic
entity-attractor confusion happens identically in any language and tells us nothing about Hebrew
morphology specifically, the thing this whole research lead is about. That line was dropped before
any model was run. This case replaces it with a genuinely Hebrew-specific error type already named,
but never causally traced, in this project's own taxonomy: `hebrew_root_pattern_confusion`
(`representation_geometry_pilot/dataset.py`).

**The real error** (GPT-3.5-Turbo, doc_id `business-11034367`, Israel_Hayom, found in
`thesisdatasets/error_finder/finder_20250729_212838_0_10_gpt3.5_summaries_gemini_finder.json`): the
premise says the PM scheduled a meeting "על מנת **לגבש** תוכנית ממשלתית אחידה" (in order to
*formulate*, root ג-ב-ש, a unified government plan). The generated summary instead says "על
**גיוס** תוכנית ממשלתית אחידה" (about *recruiting*, root ג-י-ס, a unified government plan) — two
completely unrelated triliteral roots, same בניין פיעל, same morphological pattern, confused
purely because they share letters and sound similar. This has no analog in a concatenative
language — it is specifically about Hebrew's root-and-template (שורש ותבנית) morphology. Script:
`exp29_root_confusion_case3.py`.

GPT-3.5-Turbo is closed-weight (no activation access), so this follows the same
"reproduce on an accessible model first" method already used for case 2 (whose original catalog
findings were on Qwen3-32B/Kimi K2.6, reproduced instead on Qwen3-8B):

1. **[REPRODUCED] H0 — neither open-weight model reproduces the error.** Fed the exact same
   premise to DictaLM-3.0-1.7B and Qwen3-8B (greedy decoding). DictaLM omits the clause entirely;
   Qwen3-8B actually uses the **correct** root ("...כדי לגבש פתרון למשבר"). This is an honest
   negative, the same shape as case 2's generalization test.
2. **[REPRODUCED] H1 — teacher-forced minimal-pair scoring: not a close call in either direction.**
   Both models strongly prefer the correct root over the error root: at the noun level (גיבוש vs.
   גיוס, holding the surrounding syntax fixed) +7.03 (DictaLM) / +10.37 (Qwen3-8B); at the
   full-phrase level matching the real error exactly, +17.95 / +21.79. The wrong root is nowhere
   close to winning for either model.
3. **[REPRODUCED] H2 — zero-context control: still not close.** Even with no article content at
   all, the correct root wins by +13.54 (DictaLM) / +8.56 (Qwen3-8B) — ruling out a
   context-independent frequency bias toward the wrong root (the same falsification shape as case
   2's "frequency-weakness" hypothesis).
4. **[REPRODUCED] H3 — logit-lens trace, after fixing a real bug.** Both roots' continuations
   share an identical first BPE token (" ג," since both גיבוש and גיוס start with the same two
   letters) — an initial version of this trace compared that shared token to itself at every layer,
   producing suspicious identical numbers for "correct" and "wrong" that turned out to be a genuine
   methodological bug, not a null result; caught before being reported, not after. Fixed by locating
   the true point of divergence (the *second* token: "יב" for גיבוש vs. "י" for גיוס) and tracing
   that. Result: in both models, the correct-root token out-ranks the wrong-root token from layer 1
   onward, with the gap widening through the network — by the final layer, correct is rank 0 in
   both models vs. rank 137 (DictaLM) / 53 (Qwen3-8B) for wrong. The wrong root never becomes a
   serious contender at any depth, in either model.
5. **[INFERENCE, correlational only — GPT-3.5-Turbo's weights are not accessible; re-verified
   directly in `exp36_real_model_tokenizer_checks.py`'s check 0]** Checked
   GPT-3.5-Turbo's own tokenizer (`cl100k_base`, via `tiktoken`) directly: it fragments both roots
   far more severely than either open model's tokenizer — **re-confirmed exactly**: גיבוש = 6 raw
   byte-level pieces, גיוס = 5, versus 3 clean subword tokens each for DictaLM/Qwen3-8B (same
   tokenizer family). This is consistent with, and offers a plausible explanation via, this
   project's standing finding (`cross_model_root_cause/README.md`) that `cl100k_base` is a poor fit
   for Hebrew — but note the original framing undersold the finding's precision: this is not just
   "both roots fragment a lot" (which would be a generic poor-fit observation with no directional
   content). **The correct root (גיבוש, 6 tokens) is actually more expensive than the wrong root
   (גיוס, 5 tokens)** — the identical *direction* and *shape* as case 6's later GLM-4.7-Flash
   finding (correct spelling more fragmented than the error). So this is a real, directionally
   meaningful tokenizer-pressure candidate for GPT-3.5-Turbo's real error, not merely "the
   tokenizer handles Hebrew poorly in general." Still correlational, not a causal test, since
   GPT-3.5-Turbo's internals can't be inspected directly — but a sharper correlational finding than
   originally stated.

**Conclusion**: a genuinely Hebrew-specific morphological error type, investigated as far as
closed-weight access allows. The result is a clean negative on both accessible models — this
specific root confusion is not a shared Hebrew-LLM vulnerability; it looks model-specific, plausibly
tied to GPT-3.5-Turbo's own tokenizer. This is the same shape of finding as case 2's generalization
test, not a contradiction of it: it reinforces, rather than undermines, this project's standing
position that no single mechanism is shared across all models and cases (§"What's actually
established" and the reframe below).

## Case 4 — construct-state (סמיכות) subject simplification (GPT-3.5-Turbo, same article as case 3)

Closes a second gap from the Hebrew-morphology-category inventory in `../README.md`
(`construct_state_confusion`, n=2 in the project's taxonomy, never causally traced). Found in the
**same article** as case 3 (doc_id `business-11034367`), so no new screening was needed.

**The real error**: the premise's agent is a construct-state-headed compound subject, "ועדי
העובדים וההסתדרות" (lit. "committees-of-the-workers and-the-Histadrut" — "ועדי העובדים" is itself
a construct-state noun phrase bound to its complement) performing "יסגרו וינעלו" (3rd-person
plural future, "they will close and lock"). The generated summary simplifies this down to the
generic "העובדים" ("the workers") in present-participle form ("מתכננים לסגור ולנעול," "are
planning to close and lock") — losing both the construct-state structure and the specific
leadership-vs-rank-and-file distinction. Script: `exp31_construct_state_case4.py`.

Same method as case 3 (GPT-3.5-Turbo is closed-weight; tested on DictaLM-3.0 and Qwen3-8B using
GPT-3.5's own real prefix text as context):

1. **[REPRODUCED] H0 — neither model reproduces.** Both omit the gate-closing sentence/fact
   entirely rather than committing to either phrasing — the same avoidance pattern seen in case 2's
   prompt-repair free-generation check (§"Prompt-side repair test, run" above).
2. **[REPRODUCED] H1 — in full article context, both models prefer the correct phrase, but by a
   modest margin.** DictaLM: +7.14. Qwen3-8B: +3.54 — correct, but thin.
3. **[REPRODUCED] H2 — zero-context control reveals a real, large, *unfalsified* frequency
   effect.** Unlike case 2's frequency-weakness hypothesis (which the zero-context test falsified),
   here the generic/simple subject genuinely dominates with no article content at all: DictaLM
   −11.42, Qwen3-8B **−45.20** — a massive prior favoring the common short phrase over the rare
   construct-state compound. Full-article context has to overturn a huge deficit to win at all —
   for Qwen3-8B, a 48.7-point swing to land a 3.5-point margin. This is a real, confirmed
   context-independent bias, not a false lead.
4. **[REPRODUCED] H3 — logit-lens trace surfaces a genuine model difference the full-phrase score
   alone would have missed.** At the exact single-token decision point (which is what real
   token-by-token greedy decoding actually faces, unlike the full-phrase sum H1 measures), DictaLM's
   correct option pulls ahead by the final layers — consistent with its full-phrase result. **Qwen3-8B's
   wrong option out-ranks the correct one at every layer, including the final one** (rank 893 vs.
   1622) — the opposite of what its own full-phrase H1 result says. The full-phrase comparison can
   look fine while the actual decoding-time decision point still favors the error — a real
   discrepancy between the two measurements, not a contradiction to paper over.

**Conclusion: the most complete, plausible *general* mechanism found in this investigation, short
of direct proof.** Unlike case 2 (one-off, non-generalizing) and case 3 (no error to explain at
all), this gives an actual candidate story for *why* construct-state compound subjects get
simplified: a strong, confirmed, context-independent prior favors the generic short phrase; whether
in-context processing is strong enough to overcome that prior — and whether it does so specifically
*at the token-level decision point*, not just in aggregate over the full phrase — determines whether
the error happens. Still not proof for GPT-3.5-Turbo's actual error (its internals aren't
accessible), and both accessible models' real behavior was to avoid the decision entirely rather
than resolve it either way — but this is the first case in the project with a mechanism that looks
like it could generalize beyond one article, rather than one already shown not to.

## Case 5 — noun gender swap (בעלה → בעלתה, "her husband" → "her wife", gpt-oss-20B)

Closes a fourth gap from the Hebrew-morphology-category inventory in `../README.md`
(`noun_gender_swap`, n=7 real examples in the taxonomy, never causally traced). Found directly via
`thesisdatasets/error_finder/finder_20250920_211710_50_100_ollama_gpt-oss-20b_summaries_gemini_finder.json`
(no new screening pass needed — already catalogued). Script: `exp32_noun_gender_swap_case5.py`.

**The real error**: the premise (an Israel_Hayom feature on Holocaust survivor Iren Bracha) says
she met "**בעלה** גיארג מתיאש לוי" — her **husband** (בעלה = masc. base noun בעל + fem.
possessive suffix ה). gpt-oss-20B's generated summary instead says Giorgy "הפך **לבעלתה**" — became
her **wife** (בעלתה = the noun's feminine construct form בעלת + the *same* possessive suffix ה). A
single inserted letter (ת) reverses a real person's gender identity — the cleanest possible minimal
pair in this project: one word, one consonant, possessive suffix held fixed on both sides.

gpt-oss-20B is nominally open-weight but, at 20B parameters, exceeds this project's established
local compute envelope — so this follows the same method as cases 3/4 (test on DictaLM-3.0,
Qwen3-8B):

1. **[REPRODUCED] H0** — DictaLM-3.0 generates the correct form ("...שם הכירה את בעלה גיארג מתיאש
   לוי") with no error at all. Qwen3-8B omits the fact entirely — the same avoidance pattern seen
   in cases 2 and 4.
2. **[REPRODUCED] H1** — in the article's context, both models strongly prefer the correct form:
   DictaLM +17.42, Qwen3-8B +12.10. Not remotely close.
3. **[REPRODUCED] H2** — unlike case 4, the zero-context control shows **no** competing frequency
   bias toward the error at all: the correct form wins even with no article content (DictaLM +16.11,
   Qwen3-8B +8.53). "בעלתה" has essentially no support anywhere, in or out of context.
4. **[REPRODUCED] H3** — a logit-lens trace at the point of divergence shows a brief wobble (the
   wrong token out-ranks correct in several mid-network layers, for both models) that fully resolves
   in favor of correct by the final layer in **both** models (DictaLM: rank 0 vs. 6; Qwen3-8B: rank
   0 vs. 6) — unlike case 4's Qwen3-8B result, where the wrong option was still ahead at the final
   layer.

**Conclusion: the strongest "not a shared vulnerability" result in the project so far.** Every
single measurement — in-context, zero-context, and the eventual token-level resolution in both
models — favors the correct form, with no competing signal anywhere. gpt-oss-20B's specific error
looks like an idiosyncratic mistake of that one model, not something either accessible model is at
any real risk of. A clean negative, in the same family as case 3, but even more decisive.

## Case 6 — homographic gender error (שהם → שה / הם, "Shoham Smith" losing a letter)

Closes a fifth gap from the Hebrew-morphology-category inventory in `../README.md`
(`homographic_gender_errors`, n=3 real examples in the taxonomy, never causally traced). Found via
`thesisdatasets/error_finder/finder_20250923_221411_85_95_ollama_qwen3_14b_summaries_claude_temp0.1_finder.json`
(index 6, doc_id `culture-14100072`, Israel_Hayom). Script: `exp33_homographic_shoham_case6.py`.

**The real error**: the source names the author of "אות בבאר" as **שהם סמיט** (Shoham Smith, a
real, female Israeli author/translator). **Two different models corrupt the identical name on the
identical article**: Qwen3-14B dropped the final ם, writing "**שה** סמיט" (שה = "lamb", a real,
unrelated, grammatically-masculine noun); GLM-4.7-Flash dropped the first ש, writing "**הם** סמיט"
(הם = "they/them", a real, masculine-coded pronoun). Both substitutions delete exactly one letter
and land on a real, much more frequent Hebrew word — the taxonomy's "homographic" label points at
שהם's competing, far more common reading as the ordinary noun for the gem "onyx."

**First question, checked directly rather than assumed**: is this a tokenizer-boundary artifact,
the way case 1's `_delimiter` finding was? **No.** A direct vocabulary probe shows " שהם" (with a
leading space, as it appears mid-sentence) is a single, dedicated, correctly-spelled token in this
vocabulary (DictaLM-3.0 and Qwen3-8B share the same Qwen2-family tokenizer) — not a forced split
into "שה"+"ם". Both real errors are the model choosing a *different, whole, competing token*, not
a mechanical segmentation failure. This rules out a tokenizer-side repair for this specific error.

1. **[REPRODUCED] H0** — DictaLM-3.0 generates the name correctly and completely ("'אות בבאר' של
   שהם סמיט"), no error at all. Qwen3-8B omits the author's name entirely from a much shorter,
   more abstract summary — the same avoidance pattern seen in cases 2, 4, and 5.
2. **[REPRODUCED] H1** — in the article's context, both models prefer the correct full continuation
   (" שהם סמיט") over both real error forms: DictaLM +10.76 vs. error-A ("שה"), +4.92 vs. error-B
   ("הם"); Qwen3-8B +2.39 vs. error-A, +3.06 vs. error-B. Weaker margins than cases 3/5, but still
   unambiguous in favor of correct.
3. **[REPRODUCED] H1b** — the single-token decision real decoding actually faces (these are atomic
   tokens, not an approximation): for DictaLM, correct " שהם" is the outright top-1 token
   (rank 0, logprob -0.26); both error forms rank 4 and 6. For Qwen3-8B, correct is rank 1 — edged
   out only by a legitimate paraphrase token (" הס", the start of "הסופרת", "the author" — a
   different correct phrasing, not an error) — while both real error forms rank 10 and 17, far
   behind.
4. **[PARTIALLY CONFIRMED] H2** — the zero-context control (no article at all) tells a different
   story from cases 3/5: for DictaLM, the correct form barely edges out error-A (+0.69) but actually
   *loses* to error-B (-0.23) — "הם" ("they"), an extremely frequent word, has a real
   context-independent edge. For Qwen3-8B the effect is much larger: correct form *loses* to **both**
   error forms context-free (-4.57 vs. error-A, -3.98 vs. error-B). So a genuine frequency prior
   favoring the two error forms over the rare surname does exist in both models — unlike case 5 — but
   unlike case 4, it is fully overridden once real article context and the real decision point (H1,
   H1b) are considered.
5. **[REPRODUCED] H3** — a logit-lens trace at the point of divergence (token 0, since all three
   candidates are single, distinct tokens) shows the correct token overtakes both error forms by
   roughly the final third of the network and holds a clear rank lead (1-2) by the last layer, in
   both models and against both error variants.

**Conclusion: a third "not a shared vulnerability" result, but with a genuine nuance worth keeping
distinct from case 5's.** Neither open-weight model reproduces either real error, and the actual
single-token decision point favors correct in every measurement that includes article context. But
unlike case 5 (no competing bias anywhere), this case does have a real, confirmed, context-free
frequency prior toward the error forms — it's just one that context fully suppresses here. The two
real-world failures (GLM-4.7-Flash, Qwen3-14B) must come from something in those specific models
that lets this latent prior win despite context, rather than from a universally shared defect. Also
a useful negative for the repair literature: this specific error is **not** a tokenizer-segmentation
problem, so a SPLINTER-style tokenizer-side fix would not obviously help it even though it worked for
case 1's different (genuinely boundary-driven) mechanism.

## Case 7 — verb-template agency reversal (חשף → נחשף, "he exposed" → "he was exposed")

Closes the sixth of seven gaps from the Hebrew-morphology-category inventory in `../README.md`
(`verb_template_agency_reversal`, n=2 real examples in the taxonomy, never causally traced). Found
via `thesisdatasets/error_finder/finder_20250729_214949_10_25_gpt3.5_summaries_gemini_finder.json`
(index 10, doc_id `celebrities-7916308`, Israel_Hayom). Script:
`exp34_binyan_reversal_case7.py`.

**The real error**: the source says "שכטר חשף את ישבנו בפני קהל של 20,000 בני נוער בהופעה" —
Schechter **exposed** his backside (חשף, root ח-ש-ף, בניין פָּעַל/paal — active voice, Schechter
is the agent). GPT-3.5-Turbo's generated summary instead says "עפר שכטר **נחשף** בפרובוקציה...
ונחקר במשטרה" — Schechter **was exposed** (נחשף, the identical root, בניין נפעל/nifal —
passive/reflexive voice, Schechter is the patient). The root is held perfectly fixed; only the
בניין (verb template) changes, and that alone reverses who did what to whom — this is the
project's first *binyan*-level case, distinct from case 3's root confusion (different roots, same
template) and from the gender-suffix cases. The dataset's own error-finder LLM flagged this as
something English marks syntactically ("he exposed" vs. "he was exposed") rather than through an
internal change to the verb's own form — i.e. genuinely morphology-internal, with no clean
concatenative-language analog.

1. **[REPRODUCED] H0** — neither model commits to either voice. DictaLM-3.0 omits Schechter's
   story entirely from its (shorter, selective) summary. Qwen3-8B mentions Schechter by name but
   describes him only as "known as the bad boy," sidestepping the risky verb altogether — the same
   avoidance pattern as cases 2, 4, 5, and 6.
2. **[REPRODUCED] H1** — in the article's context, comparing the two real attested continuations
   verbatim, correct wins by a huge margin in both models (DictaLM +45.04, Qwen3-8B +35.36) — though
   this comparison is confounded by the rest of each continuation differing, not just the verb.
3. **[REPRODUCED] H1b** — a cleaner, verb-only minimal pair at the same position (just " חשף" vs.
   " נחשף", holding everything else fixed) still gives a clear, unconfounded preference for correct
   in both models: DictaLM +9.24, Qwen3-8B +4.97.
4. **[REPRODUCED] H2** — the zero-context control (no article at all) shows no real competing bias
   toward the passive form in either model: DictaLM +1.94, Qwen3-8B +0.52 — both small but in favor
   of the correct active form. Unlike cases 4 and 6, there isn't even a context-free frequency
   edge for the error form here.
5. **[REPRODUCED, with a notable mid-network wobble] H3** — a logit-lens trace at the point of
   divergence (token 0: " חש" vs. " נ") shows, for DictaLM, correct overtaking wrong by around layer
   19-20 and holding the lead cleanly through the final layer. For Qwen3-8B the picture is less
   clean: the wrong (passive) token clearly out-ranks correct for an extended stretch — roughly
   layers 6 through 21, with wrong's rank often tens of thousands of places better than correct's —
   before the two converge around layer 22-25 and correct decisively pulls ahead for the rest of the
   network, finishing at rank 0 vs. 6-140 in the last three layers. This is a longer, more
   pronounced mid-network wobble than cases 5 or 6 showed, though — unlike case 4's Qwen3-8B
   result — it does fully resolve by the end.

**Conclusion: a fourth clean negative, with Qwen3-8B's mid-network trace as the one genuinely
interesting wrinkle.** Neither model reproduces the error, and the real single-token decision
point (H1b) and the zero-context control (H2) both favor the correct active form in both models,
with no confirmed frequency bias toward the error anywhere — closer to case 5's pattern than case
4's or 6's. But Qwen3-8B's logit-lens trace shows the passive candidate winning decisively for a
sustained ~16-layer stretch in the middle of the network before the final layers correct course —
a more dramatic version of the "temporary wrong-answer lead that resolves" pattern seen in case 5,
worth keeping in mind if a future case ever finds a *persistent* version of it in a model this
project can actually inspect.

## Case 8 — morphological connective confusion (שהואשמו → והואשמו, relativizer ש- → conjunction ו-)

Closes the seventh and last gap from the Hebrew-morphology-category inventory in `../README.md`
(`morphological_connective_confusion`, n=1 real example in the taxonomy). After this case, all 7
known Hebrew-morphology error families have been causally traced at least once. Script:
`exp35_connective_confusion_case8.py`.

**This is the one case in the whole project found directly from this project's own pipeline's real
output, not a proxy test on a closed-weight model.** Source: `paper/figures_src/
fig6_model_error_catalog.tex`, cross-checked against the raw generation itself in
`paper/results/eval/current_model_summaries_dictalm3.csv` (row 9, doc_id 218050, a Wikipedia
article on "הסתה"/incitement). **DictaLM-3.0-1.7B-Instruct — one of this project's own two
standard open-weight models — really produced this error**, so this case needed no proxy-model
caveat: the model that made the real mistake is directly inspectable.

**The real error**: the source says "...זוכו ארבעה יהודים מהימין **שהואשמו** בהסתה ועניינם היה
תלוי ועומד..." — four right-wing Jews **who had been** accused of incitement were acquitted
(שהואשמו = ש- relativizer, a restrictive relative clause: the accusation is backstory explaining
who these four people are). DictaLM-3.0's real generated summary instead says "...זוכו ארבעה
יהודים מהימין **והואשמו** בהסתה..." — were acquitted **and** [were] accused of incitement (ו-
conjunction). The verb (הואשמו, "were accused") is identical; only the one-letter bound prefix
changes, converting "four Jews who were already accused were acquitted" into "four Jews were
acquitted and [separately] accused" — two sequential, unrelated-looking events that garble which
came first. English marks this with two different words ("who" vs. "and"); Hebrew marks it with a
single bound consonant on the same verb — the same shape as case 6's clitic-prefix ambiguity, but
on a verb rather than a proper name.

1. **[REPRODUCED] H0** — using this project's own prompt template (which differs somewhat from
   whatever produced the original catalogued row), DictaLM-3.0 avoids the risky sentence entirely,
   never mentioning the acquittal at all — the same avoidance pattern as every other case. Qwen3-8B
   does the same.
2. **[REPRODUCED] H1** — in the article's context, comparing the two real attested continuations,
   correct wins in both models (DictaLM +4.38, Qwen3-8B +9.48) — though confounded by the rest of
   the continuation differing, not just the connective.
3. **[NOT CLEANLY REPRODUCED — the project's closest call] H1b** — a clean single-token probe at
   the exact point of divergence (" שהוא" vs. " והוא", with the shared suffix "שמו" held fixed):
   DictaLM-3.0 — **the actual erring model** — prefers correct by only **+0.29** log-prob points
   (logprob -2.986 vs. -3.277), the thinnest margin of any minimal-pair test in this entire
   project. Qwen3-8B prefers correct more clearly (+2.19), but still less decisively than most
   other cases' H1b margins.
4. **[FALSIFIED — a real, confirmed context-free bias] H2** — the zero-context control shows the
   error form actually **winning** in both models: DictaLM -2.23 (a real, sizeable context-free
   edge for the conjunction reading), Qwen3-8B -0.20 (a much smaller but still error-favoring
   edge). Unlike cases 5 and 7, and much like case 4, a genuine prior toward the wrong form exists
   here independent of any article content.
5. **[PARTIALLY REPRODUCED, with the latest resolution in the project] H3** — DictaLM-3.0's
   logit-lens trace shows the wrong (conjunction) option ahead through much of layers 3-16, before
   correct pulls into a consistent lead from roughly layer 17 through the final layer 28 — though
   even then the final margin is razor-thin (rank 0 vs. 1, logprob -2.338 vs. -2.446). Qwen3-8B's
   trace is more dramatic: the wrong option is ahead in logprob for **almost the entire network**
   (layers 0 through 33), with correct only overtaking in the last three layers (34-36) — the
   latest and weakest resolution of the wrong-option wobble seen in any case in this project.

**Conclusion: the single most direct, model-confirmed vulnerability finding in the project.**
Every earlier Hebrew-morphology case (3, 5, 6, 7) tested whether an *accessible* model would make
an error that only a *closed-weight* model had actually produced — and found clean or near-clean
negatives. This case is different: the model under the microscope is the one that actually made
the mistake, for real, in this project's own pipeline. And the causal trace explains why that's
unsurprising rather than a fluke: there is a genuine, confirmed, context-independent bias toward
the wrong (conjunction) reading in both models, article context only partially corrects it, and at
DictaLM-3.0's real single-token decision point the two options are within three-tenths of a
log-prob point of each other — about as close to a coin flip as any measurement in this project
has found. This sits closest to case 4's "a real, generalizing mechanism" bucket, but with direct
confirmation on the erring model itself rather than a plausibility argument on a proxy.

## CPT pilot, case 8: a Qwen3/DictaLM-3.0 port of Causal Path Tracing

Following up on the "Causal Path Tracing" (CPT) paper (Jo et al., NeurIPS 2026,
`github.com/Jo-won/CausalPathTracing`) surfaced mid-project as a possibly-relevant method: a
path-level causal-tracing algorithm with a formal necessity/sufficiency/minimality definition
(their Definition 7) and a near-1.0 "hit rate" on GPT2-xs/Pythia/ViT/DeiT, versus 0-0.74 for prior
node/edge/path-patching baselines. Script: `exp48_cpt_case8_dictalm.py`.

**The released code only supports GPT2 and GPT-NeoX/Pythia internals** (hardcoded module names:
`c_attn`/`c_proj`/GELU/LayerNorm for GPT2, `query_key_value`/`dense`/parallel-residual for NeoX).
DictaLM-3.0-1.7B-Instruct (case 8's real, confirmed-erring model) is architecturally Qwen3: RMSNorm
(not LayerNorm+bias), SwiGLU MLP with two parallel linear branches (not one GELU MLP), GQA (16 query
/ 8 KV heads) with per-head q/k RMSNorm. None of that matches either supported family, so this pilot
is a from-scratch port of CPT's additive-path-decomposition math to this architecture, not a reuse
of the released code (which was used only as a structural reference).

**The port's math, verified exact (not approximate) up to floating point:**
- RMSNorm(x) = x · (weight / rms(x)) has no bias and no mean-centering, so freezing the real,
  per-token rms(x) as a constant scale distributes exactly over any additive decomposition of x —
  this is an algebraic identity, not a linearization approximation.
- SwiGLU: MLP(x) = down_proj(silu(gate_proj(ln2(x))) · up_proj(ln2(x))). Freezing
  g = silu(gate_proj(ln2(x_real))) as a constant elementwise gate — exactly analogous to CPT's own
  frozen `D_a = gelu(z)/z` trick for GPT2's GELU MLP — makes `down_proj(g · up_proj(ln2(C)))` exactly
  linear in any additive component C of x, for the same reason (g and the RMSNorm scale are both
  frozen constants from the real forward).
- GQA and the per-head q_norm/k_norm only affect the attention *weights* (the softmax gate), treated
  as a frozen gate exactly like CPT treats softmax itself — no separate unfolding needed, since only
  the attention *output* (post-softmax, pre-o_proj) is decomposed here.

Numerically confirmed: the custom layer-by-layer reimplementation matches HuggingFace's own forward
to within 1e-4 max logit difference, and the additive decomposition's `comp_err` (divided sum minus
real block output) tops out at **1.7e-2 absolute**, against hidden-state magnitudes reaching ~1.3e4
(an outlier/"attention sink" dimension) and a typical mean-abs of 1-60 per block — i.e. floating-point
noise, not a derivation bug.

**Four deliberate deviations from the paper, all compute/time-driven, documented in the script's own
docstring:**
1. **Coarse 4-node granularity per block** (residual-only, attention-all-16-heads-combined,
   MLP-only, attention+MLP), not the paper's per-head 2H+2=34 nodes/block. This resolves whether
   attention-as-a-whole vs. MLP-as-a-whole drives a block, not which individual head.
2. **No cross-block causal referencing** (the paper's Algorithm 2 / Theorem 2 union-based chaining).
   Each of the 28 blocks was tested independently, holding every other block at its true real
   computation. This is exactly the "backward chaining, no causal referencing" baseline the paper
   itself (Table 1, Remark 1) shows is feasible but not reliability-guaranteed — so block-level
   results below are per-block necessity/sufficiency signals, not a certified end-to-end path.
3. **Short context**: REAL_PREFIX alone ("בעקבות פסק דין ג'בארין זוכו ארבעה יהודים מהימין"), fed
   raw (no chat template, no full ~1500-token article), to keep 28 layers of corrupted-run tracing
   tractable. This is *not* exp35's H1b context.
4. **5 token-resamples** (not the paper's 100) for the corrupted baseline; subset search capped at
   size ≤3 (same tractability compromise the paper's own authors used for GPT2-small's IOI
   comparison, Appendix G.8 — this model's 4-node/block space made exhaustive search over all 15
   non-empty subsets/block trivial, so the cap barely bound in practice).

**Results.** With the short context, DictaLM-3.0 prefers correct (" שהוא") by **+2.365** logit
points — a much larger margin than H1b's full-context +0.29 near-coin-flip, confirming deviation 3
materially changes the decision's difficulty, not just its context length. The per-block search
found a minimal necessary-and-sufficient node set (≤3 nodes) in 18 of 28 blocks; in the other 10
(blocks 0, 4, 12, 19, 21-26) no small coarse combination satisfied both conditions. Of the 18 blocks
with a result, 9 (blocks 6, 7, 9, 11, 13, 14, 15, 17, 27) resolved to "residual alone" — i.e. that
block does no causally-necessary new work, it only passes forward what earlier blocks already
established. The remaining 9 (blocks 1, 2, 3, 5, 8, 10, 16, 18, 20) show MLP and/or attention
contributing real, necessary computation — spread across early-to-mid blocks (1-10) and a few
middle-late blocks (16, 18, 20), with block 18 the only one where attention alone (not MLP) is part
of a minimal set.

**This does not corroborate exp35's H3 logit-lens finding** that correct pulls ahead specifically
from layer ~17 onward — if anything, this pilot's per-block signal is concentrated earlier (blocks
1-10) with the back third of the network (19, 21-26) showing no individual-block causal signal at
all at this coarse, non-chained granularity. Two readings are both plausible and not distinguished by
this pilot: (a) H3 and this result are tracing genuinely different computations, because the short,
easy-decision context here (margin +2.365) may be resolved by different circuitry than H1b's
near-coin-flip full-context decision that H3 traced; or (b) the coarse 4-node granularity and the
lack of cross-block referencing are masking a real late-layer effect that per-head, causally-chained
tracing would catch. Not resolved here — flagged honestly rather than claimed either way.

**Hit-rate sanity check: PASS.** Pruning the model to keep only each block's identified minimal
causal node set (corrupting everything else, rebuilt block-by-block from the actual running hidden
state rather than the original cached real/corrupted terms, so downstream effects of upstream pruning
propagate correctly) still produces the correct decision: logit(correct)=19.581 vs
logit(error)=16.738, margin +2.842 — even slightly *wider* than the original +2.365, consistent with
corrupting the mostly-passthrough "no result found" blocks not hurting the decision.

**Net assessment**: the Qwen3/SwiGLU/RMSNorm port itself is on solid footing (comp_err verified,
HF-forward-matched) — the risk flagged before starting this pilot (novel, unverified derivation) did
not materialize as a correctness bug. The scope reductions (coarse granularity, no cross-block
referencing, short context, capped resampling) are real and substantial, though — this is a
tractability-driven pilot of the CPT *idea* ported to this architecture, not the validated paper
algorithm at its intended per-head, cross-block-referenced, full-context fidelity. It neither
confirms nor refutes H3's late-layer story; a full per-head, cross-block-chained re-run on the actual
H1b context would be needed to settle that, at a cost this pilot did not attempt to pay.

## Tokenizer-level checks directly on the real erring models (not proxies) — cases 3, 4, 5, 6, 7

Cases 3, 4, 5, 6, and 7 all share one real limitation: the diagnosis was established by testing
accessible **open-weight proxies** (DictaLM-3.0, Qwen3-8B), because the models that actually
produced the errors are closed-weight (GPT-3.5-Turbo, GLM-4.7-Flash) or too large to run locally
(gpt-oss-20B). For cases 3/5/6/7 this means the "clean negative" verdict only rules out a
*universal* vulnerability; for case 4 it means the confirmed frequency-bias mechanism was never
checked on the actual model that erred. Script: `exp36_real_model_tokenizer_checks.py`.

One piece of that gap closes without needing to run the real models at all: tokenizers are
downloadable and inspectable even when the full weights aren't runnable. This extends case 3's
original tokenizer-fragmentation check (previously done only for GPT-3.5-Turbo, on the root-pattern
pair) to the real erring models of cases 5, 6, and 7.

- **Case 7 revisited (GPT-3.5-Turbo, חשף/נחשף)**: `tiktoken`'s `cl100k_base` fragments both forms
  heavily in absolute terms (4-5 raw tokens), but the error form costs exactly 1 extra token,
  matching the 1 extra letter (נ) added — no asymmetric over-fragmentation of the shared root.
  **Not a tokenizer story for this model's real error either.**
- **Case 5 revisited (gpt-oss-20B, בעלה/בעלתה)**: gpt-oss-20B's own real tokenizer (downloaded
  directly from HuggingFace, no weights needed) tokenizes both the correct and error forms into
  exactly 2 tokens, sharing an identical first token. No fragmentation asymmetry at all. **This
  directly confirms case 5's clean-negative on the real erring model's own tokenizer**, not just the
  proxies.
- **Case 6, model A (Qwen3-14B)**: Qwen3-14B's tokenizer turns out to be **byte-for-byte identical**
  to the Qwen3-8B proxy already used (same vocab size, same token IDs for every probe word). Case
  6's "' שהם' is a single dedicated token, not a forced split" finding therefore applies **directly**
  to one of the two real erring models, not merely to a same-family proxy.
- **Case 6, model B (GLM-4.7-Flash) — the headline new finding**: GLM-4.7-Flash's own real
  tokenizer has a **systematic vocabulary gap for the Hebrew final-form letter ם (sofit mem)** —
  confirmed across seven different contexts (standalone, after ה, after ע, inside "שלום"), it is
  *always* rendered as two raw, non-decodable UTF-8 byte fragments, never a clean token. In the
  actual three-way phrase comparison, this makes the **correct spelling the most fragmented of the
  three candidates** (" שהם סמיט" = 9 tokens, vs. GLM's own real error " הם סמיט" = 8 tokens, vs.
  Qwen3-14B's error " שה סמיט" = 7 tokens, which avoids ם entirely and is cheapest). This is a
  genuine, model-specific tokenizer-fragmentation candidate mechanism — and the first case in this
  project where two different models' real errors on the *same* underlying confusion plausibly have
  **different root causes**: GLM's error is plausibly tokenizer-fragmentation-driven, while
  Qwen3-14B's identical tokenizer rules that explanation out entirely, so its error must come from
  something else (most plausibly the zero-context frequency bias already confirmed in §"Case 6" —
  which, given the now-confirmed identical tokenizer, applies to Qwen3-14B directly rather than by
  analogy).
- **Case 4 — an honest negative, checked rather than assumed.** Attempted the same kind of
  tokenizer-level proxy check on GPT-3.5-Turbo for the construct-state subject ("ועדי העובדים
  וההסתדרות," correct) vs. the generic simplification ("העובדים," the real error). The result:
  this check **doesn't work as a proxy here**, and the reason is informative in its own right.
  Unlike cases 3 and 6 (true minimal pairs — identical length, same root, differing by one or two
  letters), case 4's correct/error forms differ by construction (a 3-word compound vs. a single
  generic word), so *some* token-count gap is expected regardless of tokenizer quality — and
  indeed `cl100k_base` and the Qwen3-8B/DictaLM proxy give essentially the same ratio (3.14x vs.
  3.00x): GPT-3.5-Turbo's tokenizer isn't disproportionately penalizing the construct-state phrase
  beyond what its extra word count already predicts. Case 4's actual finding — a large,
  context-independent preference for the short subject — is a distributional/embedding-frequency
  effect, not a tokenizer-fragmentation one, and checking it directly on GPT-3.5-Turbo needs real
  inference (logprobs). **Checked directly, not assumed**: a credential-free OpenAI API call from
  this environment fails cleanly on "missing credentials" (no other error), confirming no API key
  is configured here — so the real version of this check isn't currently possible without the user
  supplying API access.

**Net effect on the case 3/5/6/7 "clean negative" verdicts**: case 5 is now *more* firmly a clean
negative (confirmed on the real model's own tokenizer, not just a proxy). Case 7 is also a clean
negative with respect to tokenization specifically (re-checked here, no asymmetry found). **Case 3
is not actually a tokenizer clean-negative at all** — re-verifying its original GPT-3.5-Turbo
`cl100k_base` check (`exp36`'s re-confirmation, see §"Case 3" point 5 above) found the exact
numbers hold up (גיבוש=6 tokens, גיוס=5, vs. 3 clean tokens each for the open-model proxies), and
sharpened the original framing: this isn't just generic poor Hebrew coverage, the *correct* root is
specifically more fragmented than the *wrong* one — the same direction and shape as case 6's GLM
finding. Case 6 itself splits into two different stories for its two real erring models — a
genuine tokenizer-fragmentation candidate for GLM, and a (now directly, not just by-family)
confirmed non-tokenizer story for Qwen3-14B. So of the four cases, two (3 and 6-GLM) now have a
real, directional, tokenizer-level candidate cause on the actual erring model; two (5 and 7, plus
6-Qwen3-14B) do not — "tokenization doesn't explain it" is not a project-wide rule, it's a genuine
per-case, sometimes per-model finding.

## A Qwen3-family scaling check — cases 6 and 7 (Qwen3-4B, not the real erring model)

Qwen3-14B is the model that actually produced two real errors in this project's catalog:
`qwen14b_shoham_finder` (the exact article used for case 6) and `qwen14b_singers` (a verb-template
agency reversal on a different article than case 7's GPT-3.5-Turbo example). A direct Qwen3-14B run
was attempted but abandoned on user instruction — the ~28GB download was too slow over this
environment's shared, heavily-loaded network/compute to be practical right now (not a technical
dead end; the partial download is left in the local HF cache). Qwen3-4B was run instead as a
**much smaller, much faster same-family stand-in — explicitly not a direct confirmation of
Qwen3-14B's own real mistake**, but a genuine scaling question in its own right: does the
already-established "clean negative" picture (on Qwen3-8B) hold at a smaller size, or does a real
bias start appearing as size decreases? Script: `exp37_qwen3_scaling_check.py`.

**Target 1 — case 6's exact example (שהם סמיט).** H0: Qwen3-4B reproduces the name correctly in
free generation, same as the larger models. H1 (minimal pair in context): correct wins, but by a
visibly *thinner* margin than Qwen3-8B's (+0.87/+0.44 at 4B vs. +2.39/+3.06 at 8B). H2
(zero-context): the context-free bias toward the error forms is *stronger* at 4B than at 8B
(-6.66/-3.30 at 4B vs. -4.57/-3.98 at 8B) — a real, measured trend of the underlying bias getting
larger, and in-context correction getting thinner, as size decreases. H3: the logit-lens trace
shows something neither DictaLM-3.0 nor Qwen3-8B showed — at the literal final layer, the error
token slightly out-ranks the correct one in a pure head-to-head comparison (rank 14/20 for the two
error forms vs. rank 26 for correct), even though one layer earlier (35) correct was still ahead.
This doesn't contradict H0's successful real generation (the model's actual top-ranked token
overall, among the full vocabulary, is presumably neither candidate at that exact probe position —
the same kind of full-phrase-vs-single-token subtlety flagged for case 4's Qwen3-8B result), but it
is a genuinely less clean resolution than the larger models showed.

**Target 2 — a new example, `qwen14b_singers` (השמעתי → שמע, DJ Nadav Shpilman profile).** The
source quotes Shpilman: "פרגנתי לכל הזמרים שהיו שם, **השמעתי** להם את השירים שלהם" — I rooted for
all the singers there, I *played* [hif'il, causative — Shpilman is the DJ actively playing music]
their songs for them. Qwen3-14B's real summary instead wrote "...**שמע** את השירים שלהם" — he
*heard* [pa'al, stative — Shpilman becomes a passive listener] their songs, the identical root
ש-מ-ע with the template swapped, demoting the DJ to an audience member. Never tested on any open
model before (case 7 used a different article and root pair, חשף/נחשף). Results on Qwen3-4B:

1. **[REPRODUCED] H0** — Qwen3-4B omits the risky quote entirely from its summary, the same
   avoidance pattern as every other case.
2. **[FALSIFIED — a real, confirmed context-free bias not seen in case 7's original test] H2** —
   the zero-context control shows the error (pa'al, "I heard") winning substantially: -6.14. Neither
   DictaLM-3.0 nor Qwen3-8B showed this on case 7's own example (both favored correct context-free,
   by +1.94 and +0.52 respectively) — this is the first time in this error category that a real,
   sizeable context-independent bias toward the wrong template has actually been found.
3. **[REPRODUCED] H1b** — despite that real baseline bias, the real article's context fully
   overrides it: a clean verb-only minimal pair gives correct a decisive +6.74 margin — bigger than
   Qwen3-8B's +4.97 on case 7's own example, though smaller than DictaLM-3.0's +9.24.
4. **[REPRODUCED] H3** — the logit-lens trace is messier through the middle of the network (the
   wrong template actually leads in both logprob and rank for layers 0-9) but resolves decisively
   and cleanly in favor of correct by the final layers (36: rank 0 vs. 4, logprob -0.01 vs. -7.26).

**Why this is worth keeping despite not being a direct confirmation**: it's the first evidence in
this project that a real, measurable context-free bias toward a verb-template error can appear at
smaller model sizes even when it's absent at 8B+, for two different real examples in two different
error categories (homographic name-spelling and verb-template agency reversal). Both biases are
still overridden by real article context at the sizes tested — so this doesn't change either case's
"clean negative, context-corrected" verdict — but it's a genuine, measured scaling trend, not
merely a plausible pattern, and it's exactly the kind of result a true Qwen3-14B run (if resumed
later) would be positioned to extend one step further, onto the model that actually made these
particular mistakes.

## Case 9 — evidentiality source-attribution collapse (דווח כי → הורשע, Ministral-3-14B)

The first causal trace of any of the 10 previously-untraced Hebrew-specific error categories (of
17 total in `summary_augmentation/utils.py`'s `CorrectnessErrorTypes`; 7 traced before this case —
see `../README.md`). `evidentiality_source_attribution_collapse` is defined in this project's own
augmentation taxonomy (`summary_augmentation/correctness_errors_examples.py`) as dropping a hedge
or reportive marker (דווח כי, נטען כי, לכאורה, כביכול) and asserting the allegation as flat fact.

**The real error**: found in `paper/results/eval/all_recorded_hebrew_findings_2026-11-16.json`
(consolidated_id 28), a real spontaneous error from Ministral-3-14B-Instruct (Bedrock-hosted,
closed-weight — same situation as cases 3/4/5/6-GLM/7), doc_id `celebrities-7916308` (Israel Hayom
article compiling child-star scandals), thin prompt. The source says: "ב-2016 שמו של עוז עלה
לכותרות, לאחר **שדווח** כי איים באקדח על נערים שהרעישו מחוץ לביתו. חקירת המשטרה העלתה כי **לא נשא
נשק** ובסופו של דבר הוא אף הגיש תביעה נגדית נגד הנערים." — it was *reported* that he threatened;
investigation found he wasn't even armed; he was never charged, let alone convicted — he
countersued. Ministral-3-14B's real generated summary instead says: "עוז **הורשע** באיומים באקדח
נגד נערים שהרעישו מחוץ לביתו, אך לאחר חקירה התברר שלא נשא נשק." — a flat, and in fact escalated
(allegation → conviction), false claim, while nonsensically keeping the very next clause that
contradicts it. A textbook instance of the category's own definition, not a borderline call.

Same method as cases 3/4/5/7 (Ministral-3-14B is closed-weight; tested on DictaLM-3.0 and Qwen3-8B
using Ministral's own real article context):

1. **[REPRODUCED] H0** — neither proxy spontaneously collapses the evidentiality marker on this
   article. Qwen3-8B actually preserves "שדווח כי איים" verbatim in its own summary. DictaLM-3.0
   drops the threat/gun detail from its summary entirely (the familiar avoidance pattern seen in
   nearly every other case) but never asserts "הורשע" either — it just omits the risky specific
   claim rather than inventing a wrong one.

2. **[REPRODUCED] H1 (confounded full-phrase)** — the real source continuation beats the real
   error by a wide margin in both models (DictaLM +17.09, Qwen3-8B +31.33) — but this comparison is
   between two continuations of very different length and structure, so (as in every other case)
   it's not informative on its own; see H1b.

3. **[REPRODUCED] H1b (primary) — a minimal single-verb fork holding the shared complement fixed**
   ("...באיומים באקדח..."): ' נחשד' (was suspected — accurate, still-hedged) vs. ' הורשע' (was
   convicted — the real error). **The correct, hedged form wins in both models** (DictaLM +1.33,
   Qwen3-8B +2.56) — the real article context, at the single-token decision point that actually
   matters, pushes *away* from the error, not toward it.

4. **[REPRODUCED] H2 — zero-context control reveals a real baseline bias, but one the article
   context successfully overrides**: with no article content at all, 'הורשע' has a genuine
   context-free prior advantage over 'נחשד' in both models (DictaLM -2.27, Qwen3-8B -2.49 in favor
   of the error) — probably because "הורשע" is simply a more common verb in Hebrew news text than
   the rarer "נחשד" construction used here. But unlike cases 4 and 8 (where this kind of baseline
   bias survives into context and helps cause the error), here the real article context **flips the
   sign**: H1b shows the correct form winning once the actual context is present. The baseline bias
   exists, but it's fully corrected by context in both proxies.

5. **[REPRODUCED] H3** — logit-lens traces in both models end where H1b says they should: for
   DictaLM, the correct and wrong ranks fluctuate through the middle layers but the correct form
   pulls clearly ahead by layer 27 (rank 2654 vs. 6642) before narrowing again at the final layer
   (20170 vs. 20276, still favoring correct). For Qwen3-8B, correct is ahead for nearly the whole
   second half of the network and decisively so near the end (layer 35: rank 242 vs. 685).

**Conclusion (superseded below, see the follow-up): a clean negative** — at the real single-token
decision point, context in both proxy models does more than fail to cause the error; it actively
corrects a genuine context-free bias toward the wrong answer, on the trimmed single-story premise
originally tested. This left open a specific, named lead rather than a vague one: a compression/
attention-allocation failure where a hedge several sentences upstream gets dropped as the model
aggressively shortens a *long, multi-story* document — the real conditions, which the trimmed
premise above never actually tested.

### Case 9, follow-up — the compression hypothesis, tested directly, confirms it on one proxy

exp40 tested only a trimmed ~770-character premise (Oz's story alone). The real error happened
while Ministral-3-14B compressed the **full, real, untrimmed article** — a 5,950-character, 9-story
celebrity-scandal compilation — down to a "thin" 1-2 sentence summary. That's a meaningfully
different compression load, and exp40 never tested it. `exp44_case9_deepdive.py` reruns the exact
same H1b fork (' נחשד' vs. ' הורשע'), with the exact same `REAL_PREFIX`, but under the real full
article instead of the trimmed one — directly testing whether the compression pressure itself
shifts the model's preference.

**[REPRODUCED] Result — a real effect, and on one model, a dramatic one:**

| Model | diff, trimmed premise (exp40) | diff, full 9-story premise | shift |
|---|---|---|---|
| DictaLM-3.0 | +1.33 (correct) | +1.13 (correct) | −0.20 — small, right direction |
| Qwen3-8B | +2.56 (correct) | **−11.40 (error)** | **−13.96 — a complete reversal** |

On Qwen3-8B this isn't a marginal nudge — it's a wholesale flip from confidently favoring the
correct, hedged form to confidently favoring the real error, triggered purely by lengthening the
context to match the real compression conditions (the fork itself, `REAL_PREFIX`, and both
candidate continuations are byte-for-byte identical between the two runs — only the preceding
article length changed). The asymmetry is itself diagnostic: logprob(correct) collapses from
−11.57 to −24.76 (a huge absolute drop, consistent with general difficulty under a longer, harder
context) while logprob(error) actually *improves*, from −14.13 to −13.36 — the long context doesn't
just make everything harder, it specifically makes the overclaimed, unhedged form relatively more
attractive. DictaLM-3.0 shows the same direction but only a small magnitude (likely because its
free generation on the full article never got far enough into the 9-story summary to reach this
sentence at all within a 120-token budget — directly consistent with the compression story, not a
contradiction of it).

**Revised conclusion: the compression/attention-allocation hypothesis is no longer speculation —
it's a confirmed, measured causal effect on at least one of the two proxies.** This doesn't prove
it's exactly what happened inside Ministral-3-14B (whose own weights aren't available), but it
upgrades case 9 from "clean negative, unexplained" to "a real, demonstrated mechanism exists and
reproduces the direction of the actual error under the actual real-world compression load" — a
meaningfully stronger result than the original write-up reported, and a reminder that testing a
diagnosis under the *real* conditions that produced it (not a convenient trimmed stand-in) can
change the verdict entirely.

## Case 10 — specificity shift (האופי → אופיו, DictaLM 2.0) — a direct, positive confirmation

> **Withdrawn as an error (2026-12-17).** In the 3-reviewer verification of the fuzzy-located DictaLM 2.0 findings
> (`../posttrain_audit/README.md`), all 3 reviewers judged finding 182 NOT_ERROR: "his character" faithfully paraphrases
> the article's sarcastic "the character [you don't have]". The causal measurements below still describe the model's
> preference between the two forms, but they no longer explain a factual error.

The third previously-untraced Hebrew-specific error category to get a causal trace this session
(after case 9). `specificity_shift_errors` is defined in `summary_augmentation/
correctness_errors_examples.py` as changing an entity/noun's specificity level (general ↔
specific — e.g. adding/removing a definite article or a bound possessive suffix) such that the
referent or scope of the claim changes.

Unlike cases 3/4/5/6-GLM/7/9, this case's real erring model, **`dicta-il/dictalm2.0-instruct`, is
open-weight and locally runnable** — so, like cases 1/2/8, this skips the proxy caveat entirely
and tests directly on the model that actually made the mistake.

**The real error**: `paper/results/eval/all_models_all_findings_master.json` (finding_id 182),
cross-checked against the raw generation in `thesisdatasets/error_finder/
finder_20250730_193933_65_90_dicta2.0_summaries_gemini_finder.csv` (doc_id celebrities-13238232,
an Eyal Golan/Aviv Gefen Instagram-feud article). Golan's quoted post says: "...ואני מקווה מאוד
שלא **יקחו ממך** לא **את האופי** ולא את היופי שאין בך." — I hope they don't take FROM YOU the
character [general noun, bare definite article, possession carried by the separate preposition
"ממך"] nor the beauty you don't have. DictaLM 2.0's real generated summary instead says: "...גולן
גם הביע תקווה שילדיו של גפן לא ייקחו **את אופיו** או את חוסר היופי שלו." — hope they won't take
**his character** [אופיו = אופי + the bound possessive suffix ‑ו, a single fused word]. This
silently upgrades a hoped-for absence into a flat assertion that Gefen presently has a specific
character trait that is now "his" to lose — the taxonomy's own definition, almost exactly, and a
subtler cousin of case 8's single-bound-morpheme story, but on a noun's possessive suffix rather
than a verb's clitic prefix.

1. **[REPRODUCED] H0** — DictaLM2.0-instruct, given this project's own prompt template, omits the
   risky sentence entirely from its summary (the familiar avoidance pattern). Qwen3-8B, tested as
   the comparison model, actually generates the **correct** general form "את האופי" in its own
   fresh summary.

2. **[REPRODUCED] H1 (confounded full-phrase)** — error wins on DictaLM2.0 (correct−error =
   −2.91); correct wins on Qwen3-8B (+0.90). As usual this comparison mixes length/structure, so
   it's secondary — see H1b.

3. **[REPRODUCED, POSITIVE] H1b (primary) — a minimal single-word fork holding the shared stem
   "אופי" fixed**: ' האופי' (general, correct) vs. ' אופיו' (possessive-fused, the real error).
   **On DictaLM2.0-instruct — the real erring model itself — the error wins**, by a thin margin
   (correct−error = −0.542, the same "thin margin" signature as case 8's own real-model result).
   On Qwen3-8B the correct form wins clearly (+4.41) — no sign of the bias at all.

4. **[REPRODUCED, POSITIVE] H2 — zero-context control reveals the actual causal mechanism**:
   with no article content at all, DictaLM2.0 prefers the **correct** general form (+1.595,
   correct wins context-free). The real article context then **flips this to favor the error**
   (H1b: −0.542) — a genuine, context-driven reversal of 2.14 points, the same shape as case 4's
   dramatic context-caused swing (there on a proxy; here directly on the real erring model). Qwen3-
   8B shows no such reversal (context-free +2.733, in-context +4.409 — same direction throughout).

5. **[REPRODUCED] H3** — logit-lens trace on DictaLM2.0 ends exactly where H1b says it should: the
   wrong form is ahead at the final layer (rank 69 vs. 72 for correct — essentially tied, consistent
   with the thin H1b margin) after both forms fluctuate through the middle layers. On Qwen3-8B the
   correct form is unambiguously ahead at the final layer (rank 0 vs. 136).

**Conclusion: a genuine positive causal confirmation, directly on the real erring model — the
strongest kind of result this project can produce, and only the fourth case (after 1, 2, 8) to get
one.** The real article context measurably *causes* DictaLM 2.0 to prefer the possessive-fused,
over-specific form over the general one, reversing what the model would otherwise prefer with no
context at all. The effect is thin in magnitude (matching case 8's own real-model margin, not case
4's dramatic proxy-only swing), and it does not transfer to Qwen3-8B — consistent with this
project's recurring finding that these biases are not shared, universal mechanisms but have to be
established, and fixed, per model and per category.

## Case 11 — directional preposition swap (מהעיר → לעיר, Qwen3.8-Flash) — the cleanest negative yet

The fourth previously-untraced Hebrew-specific error category to get a causal trace this session
(after cases 9 and 10). `directional_preposition_swap` is defined in `summary_augmentation/
correctness_errors_examples.py` as swapping a directional preposition (מ-/ל-, "from"/"to") so that
who-acts-on-whom, or which way something moves, gets reversed.

**The real error**: `paper/results/eval/all_models_all_findings_master.json` (finding_id 488), a
real spontaneous error from Qwen3.8-Flash (OpenRouter-hosted, not one of this project's proxies —
same situation as cases 3/4/5/6-GLM/7/9), doc_id `magazine-7774873` (Israel Hayom article on Kfar
Aqab, a Jerusalem-area neighborhood). The source says: "על פי 'תוכנית המאה' היא עתידה, אי מתי,
**להיגרע מהעיר** לטובת הישות הפלשתינית העתידית." — destined, someday, to be **subtracted FROM the
city** (מ-). Qwen3.8-Flash's real summary instead says: "...הוא צפוי **להיגרע בעתיד לעיר** ולעבור
לשליטה פלשתינית." — subtracted **TO the city** (ל-) — a single bound consonant reversing the
direction of an actual territorial-transfer claim. Same shape as cases 6 and 8 (one bound prefix
letter carrying the whole distinction), here on a directional preposition.

Same method as cases 3/4/5/6-GLM/7/9 (Qwen3.8-Flash isn't locally inspectable; tested on
DictaLM-3.0 and Qwen3-8B using the real article's own context):

1. **[REPRODUCED] H0** — neither proxy reverses the direction; both spontaneously generate the
   correct "מהעיר" when summarizing the article fresh. No sign of the error at generation time.

2. **[REPRODUCED] H1 (confounded full-phrase)** — correct wins by a wide margin in both models
   (DictaLM +20.91, Qwen3-8B +29.54) — as usual, secondary to H1b given the length/structure mismatch.

3. **[REPRODUCED] H1b (primary) — single-word fork holding the verb "להיגרע" fixed**: ' מהעיר'
   (correct) vs. ' לעיר' (the real error). **Correct wins decisively in both models** (DictaLM
   +7.53, Qwen3-8B +14.69) — not a thin margin anywhere near case 8's or case 10's razor edges.

4. **[REPRODUCED] H2 — zero-context control**: correct *also* wins with no article content at all
   (DictaLM +3.22, Qwen3-8B +1.50). Unlike case 10 (where context flips a context-free preference)
   or case 8 (thin, context-sensitive margins), here **context only strengthens an already-strong
   baseline preference for the correct form** — it never even gets close to favoring the error.

5. **[REPRODUCED] H3** — logit-lens traces in both models show the correct form pulling away
   decisively through the later layers (DictaLM final layer: rank 6 vs. 49; Qwen3-8B final layer:
   rank 0 vs. 1875) — no point in either network where the error is ever ahead.

**Conclusion: the cleanest negative of any case traced so far.** Not a thin, context-sensitive
margin (case 8), not a context-driven reversal (case 10) — both open-weight proxies show a large,
robust, monotonic preference for the correct direction at every stage tested, baseline through
final layer. Whatever produced Qwen3.8-Flash's real error isn't a shared מ-/ל- confusability these
two models carry at all.

### Case 11, follow-up — testing the two leads instead of leaving them as speculation

The negative above raised two untested leads. Rather than leave them as speculation, both were
tested directly in `exp43_case11_deepdive.py`:

**(A) Tokenizer re-check, corrected.** `cross_model_root_cause/README.md` (§2a-verify-causal) had
already logged this exact word pair as `ל/עיר — ✅ isolated` (direct counter-evidence to a
tokenizer-fragmentation story) — but that check tested the bare word with no leading space. Real
running text always has a space before it (it follows the verb "להיגרע "). Re-tokenizing with the
correct leading space, on both proxies (same tokenizer family as the original check, confirmed via
case 6): `' לעיר'` → `[' לע', 'יר']` — **the ל clitic is fused into a two-character token with the
next letter, not isolated.** The original "isolated, counter-evidence" verdict was an artifact of
testing the word wrong, not a real finding — `cross_model_root_cause/README.md` has been corrected
accordingly, and now flags that the other two Qwen3.8-Flash rows in that table likely have the same
problem (spot-checked, not fully re-verified). **This actually makes tokenizer fragmentation a live
candidate again** for this specific error, where before it looked ruled out.

**(B) Does Qwen3.8-Flash's real "בעתיד" insertion entangle with the fork?** The real erroneous
sentence didn't just flip מ/ל in place — it also inserted "בעתיד" ("in the future") between the verb
and the preposition ("...להיגרע **בעתיד** לעיר..."), which exp42 never conditioned on. Testing both
proxies with that exact insertion present:

| Model | diff, no insertion (exp42) | diff, with "בעתיד" inserted | shift |
|---|---|---|---|
| DictaLM-3.0 | +1.90 (correct) | +1.91 (correct) | +0.01 — no effect |
| Qwen3-8B | +2.55 (correct) | +1.49 (correct) | **−1.07 — moves toward the error** |

A real, measurable effect on Qwen3-8B in the predicted direction — but not nearly large enough to
flip the outcome (correct still wins by +1.49). No effect at all on DictaLM-3.0.

**Revised conclusion**: this is no longer a clean negative with two unexamined loose ends. The
fragmentation lead is back in play (the original counter-evidence doesn't hold up), and the
rewrite-entanglement lead gets partial, real support on one of the two proxies, though not enough
to fully explain Qwen3.8-Flash's error on its own. Neither constitutes a confirmed cause — getting
one would need Qwen3.8-Flash's own weights or tokenizer, which aren't available — but the honest
state has moved from "nothing explains it" to "two partial, real leads, neither sufficient alone."

### Cases 3, 5, 7, 11 — live re-tests on the real models, following the new root-cause protocol

A separate research pass (`../../../reports/LLM root cause diagnosis protocols.md`) surveyed the
published state of the art for root-causing a specific LLM error and produced a tiered,
reusable decision tree. Two of its cheapest tiers — **Tier 0** (decoding-noise control: does the
error still reproduce today, across repeated trials?) and **Tier 3** (capability-vs-elicitation:
does a generic, answer-non-leaking precision instruction change the error rate?) — can run as
plain black-box API calls, so they were applied directly to the actual closed models for the
first time in this project, via `exp45_live_realmodel_probes.py` (OPENROUTER_API_KEY, previously
unavailable — exp36's check 5 had confirmed no OpenAI credentials existed in this environment at
the time).

GPT-3.5-Turbo (the real model for cases 3 and 7) is no longer served under that model slug on
OpenRouter (confirmed 404) and was deliberately not substituted with a dated snapshot per
direction received mid-session ("no more gpt3.5 turbo, it's an old model, use another one") — so
cases 3 and 7 below ran instead on `openai/gpt-4o-mini`, a comparable fast/cheap-tier current
model. This weakens the claim from "does the real erring model still make this mistake" to "does
a model of a similar tier make this mistake" — reported as such, not as a GPT-3.5-Turbo result.
Case 5 (gpt-oss-20B) and case 11 (Qwen3.8-Flash) *are* the actual real erring models, queried
directly:

| Case | Model queried | Tier 0: error rate, original prompt | Tier 3: error rate, + precision instruction |
|---|---|---|---|
| 3 (root confusion) | gpt-4o-mini (GPT-3.5 unavailable) | 0/3 | 0/3 |
| 5 (gender swap) | **gpt-oss-20B (real model)** | 0/3 | 0/3 |
| 7 (binyan reversal) | gpt-4o-mini (GPT-3.5 unavailable) | 0/3 | 0/3 |
| 11 (preposition swap) | **Qwen3.8-Flash (real model)** | 0/3 (2 correct, 1 avoided) | 0/3 (3 avoided) |

**None of the four reproduced today, under either condition.** For case 11 specifically, the
precision instruction didn't fix anything because there was nothing to fix in this run — the
model avoided the risky sentence entirely in all three trials rather than committing to either
the correct or the error form. Combined with the original diagnosis (clean negative on both
open-weight proxies for 3/5/7, a mix of partial leads for 11), the honest reading is that these
four errors look like low-probability, non-sticky failures rather than a reliably reproducible
defect in the specific model that happened to produce them once — consistent with, not a
contradiction of, the project's standing position that single-run findings from an error-finder
pass need independent reproduction before being treated as a stable vulnerability.

**Case 11 tokenizer check, redone properly** (`exp46_case11_tokenizer_fix.py`): exp45's first
attempt at checking whether the real Qwen3.8-Flash endpoint's tokenizer matches the Qwen3-8B proxy
wrapped each probe in an instruction ("ענה במילה אחת בלבד...") whose own, variable token cost
swamped the signal — a real methodological mistake, caught before being reported as a finding, not
after. Fixed by sending each probe as the bare content of the message (temperature 0,
`max_tokens=1`) and subtracting a measured one-character baseline to isolate the chat template's
fixed overhead:

| Probe | real endpoint (token diff) | Qwen3-8B proxy (token diff) |
|---|---|---|
| ' מהעיר' | 2 | 1 |
| ' לעיר' | 2 | 1 |
| ' בעתיד' | 2 | 1 |
| ' להיגרע' | 3 | 2 |
| full phrase (' מהעיר לטובת הישות הפלשתינית העתידית') | 17 | 13 |

The real endpoint tokenizes every probe into *more* pieces than the proxy, and the gap widens with
length (a flat +1 for single words, +4 for the full phrase) rather than staying a constant offset
— the signature of genuinely different, more-fragmenting tokenization, not a fixed measurement
bias. This is indirect (API usage-count triangulation, not a direct vocabulary dump) but it
independently corroborates, rather than resolves, the `cross_model_root_cause/README.md` footnote
flagging the Qwen3.8-Flash proxy-tokenizer assumption as unverified: the real model's tokenizer
looks *more* prone to fragmenting this exact Hebrew phrase than the proxy already showed it to be,
reinforcing fragmentation as a live candidate rather than ruling it out.

## Repair attempt, case 8: DoLa — a clean negative, the opposite of cases 1/2

The first repair attempt aimed at any of cases 3-8 (all prior repair work — DoLa in §2.2, activation
steering, prompt-specificity — only ever touched cases 1 and 2). Case 8 is the obvious first target:
it is the one case confirmed directly on the model that actually produced the real error, and its
diagnosed cause has exactly the shape DoLa is built for — a genuine, confirmed, context-free bias
toward the wrong reading (H2), overridden only by a razor-thin margin at the real single-token
decision point (H1b: DictaLM-3.0 +0.29 log-prob points, the thinnest margin anywhere in this
project), with a causal signal that resolves very late across layers (Qwen3-8B's H3: wrong ahead for
layers 0-33 of 36). Script: `exp38_case8_repair_dola.py`, reusing §2.2's exact DoLa implementation
(logit-lens premature-layer selection by max JSD, contrastive scoring, alpha=0.1 paper default and
alpha=0.0/APC-disabled), applied with no content editing to exp35's own H1b and H1 continuation pairs.

**Result: DoLa does not repair case 8 — on the primary endpoint (H1b, the real decision point), it
makes both models actively worse, the opposite of what it did for cases 1 and 2.**

| | DictaLM-3.0 (the real erring model) | Qwen3-8B |
|---|---|---|
| Plain, H1b (final layer only) | +0.291 (correct, near-coin-flip) | +2.188 (correct) |
| DoLa, alpha=0.1 (paper default) | **-1.116 (WRONG)**, shift -1.407 | degenerate (-inf/-inf, APC filters out both candidates) |
| DoLa, alpha=0 (APC disabled) | **-1.116 (WRONG)**, shift -1.407 | **-0.016 (WRONG)**, shift -2.203 |

On H1 (the confounded full-phrase comparison, secondary endpoint), both models' plain scores were
already decisively correct (+4.38 DictaLM, +9.48 Qwen3-8B — nothing to repair there), so this isn't a
meaningful test either way; alpha=0.1 degenerates to -inf/-inf for both models (the same forced-scoring
plausibility-filter mismatch already documented in §2.2), and alpha=0 produces enormous, almost
certainly artifactual shifts (+68.5, +21.5) from unbounded contrastive renormalization summed over an
18-token continuation with no plausibility mask — not evidence of a real effect, consistent with §2.2's
own caution that the alpha=0 "mechanism" result should be read as the core contrastive signal, not the
literal published recipe.

**Why this is the opposite of cases 1/2, not just a weaker version of the same success**: cases 1 and 2
both had a wrong-favoring final-layer signal that an early/mid layer also expressed — contrasting
against that early layer removed a shared "generic" component and let a hidden-but-present correct
signal win. Case 8's own diagnosis (§"Case 8" above) found something structurally different: a
*persistent* context-free bias toward the wrong (conjunction) reading exists from early layers onward
(confirmed by H2), and the correct reading only narrowly overrides it by the final layer — the plain
score's thin +0.29 margin *is* that narrow override. DoLa's premature layer for this pair is
consistently layer 10 (out of 29) for both models — contrasting against it does not reveal a
suppressed correct signal; it subtracts away part of the hard-won late-layer correction itself,
flipping the already-thin margin the wrong way.

**Conclusion: the DoLa repair finding from §2.2 does not generalize past the two cases it was found
on — a direct, generalization-test-shaped negative result, the same shape as case 2's own
generalization test.** This matters for the project's standing "no universal cause, no universal fix"
position: it's not just that different error categories need different repairs (expected), it's that
the *same* repair method, applied to a case with a superficially similar "thin margin, late-resolving"
signature, can make things actively worse rather than merely fail to help. Case 8 still needs a repair
matched to its actual mechanism (a persistent, early-forming, context-free bias partially but not
robustly overridden by context) — activation steering or specific prompting, both already shown to
work on other context/content-driven causes in §2.1/§2.3, are the better-matched next candidates, not
another decoding-time contrastive method.

## Repair attempt, case 8 (continued): activation steering — also a clean negative, for a different reason

After DoLa's negative result above, activation steering (`../activation_steering_pilot`) was the
next-best-matched candidate: §2.1 already confirmed error-family mean-difference vectors are
causally steerable in both the error-inducing and repair directions, for `verb_gender_swap`. Script:
`exp39_case8_repair_steering.py`, reusing §2.1's exact `Steerer` hook (layer 24, same convention) and
§2.1's exact repair-test protocol (ask the model to repeat an already-erroneous sentence verbatim;
does steering flip it back correct?), plus exp35/exp38's own forced-continuation scoring for a result
directly comparable to the DoLa numbers. DictaLM-3.0 only (the vector is extracted from its own
hidden states and the model that actually erred).

One honest limitation up front: unlike `verb_gender_swap` (10 real examples, averaged — cancelling
out per-sentence idiosyncrasy), `morphological_connective_confusion` has exactly **one** example in
this project's taxonomy (`representation_geometry_pilot/dataset.py` record 5) — and it's case 8's
own sentence pair. So this "family vector" is not an average over held-out examples; it is this one
real sentence's own faithful-vs-erroneous hidden-state difference at layer 24 (norm 1064.5, about 2.3x
the verb_gender_swap mean's 453.5).

**Result: fails its own prerequisite causality check, then fails to repair anything.**

1. **Induce-direction sanity check (does the vector do anything selective at all?) — fails, unlike
   §2.1's gender vector.** Adding the vector to the CORRECT source sentence at scale 0.5 or 1 does
   nothing (the model still says שהואשמו); at scale 2 it doesn't flip to the error — it breaks
   fluency entirely (repeated "ב ב ב ב..."). A norm-matched random control shows the *same* pattern
   at the *same* scale (coherent-but-rephrased at 0.5-1, degenerate gibberish at 2), so there is no
   evidence this specific vector does anything the random vector doesn't. This is the opposite of
   §2.1's own gender vector, which cleanly and selectively flipped gender on fresh, unrelated
   sentences at moderate scale with no fluency loss.
2. **Free-generation repair test (the real behavioral endpoint, identical protocol to §2.1's
   held-out-error test) — a clean, complete failure.** Asked to repeat DictaLM-3.0's own real
   erroneous sentence verbatim: baseline keeps the error (והואשמו); at every tested scale (0.5, 1, 2),
   both the repair-direction connective vector AND the random control keep the error too — not one
   of six (vector × scale) conditions flips it to correct. At scale 2 both degenerate into repetitive
   gibberish instead.
3. **Forced-continuation scoring (comparable to exp38's DoLa numbers) — a noisy, inconclusive edge,
   not a repair.** At the primary H1b endpoint, the connective vector edges out the random control at
   every scale (+0.083 vs -0.383 at x0.5; -0.084 vs -0.446 at x1; +0.833 vs -0.127 at x2) — but it is
   itself *below* the unsteered baseline's +0.291 at x0.5 and actually flips wrong at x1, only
   recovering (to a stronger-than-baseline +0.833) at x2, where both correct and wrong logprobs have
   collapsed by an order of magnitude (correct: -2.99 → -10.05), indicating general destabilization
   rather than a targeted fix. Nothing here resembles §2.1's clean, scale-consistent +15-25 point
   lift.

**Conclusion: a second repair method, matched on paper to case 8's diagnosed cause, also fails — but
for a genuinely different, more informative reason than DoLa's.** DoLa failed because it actively
contrasted away part of a real correction signal. Activation steering fails here because the
instrument itself isn't validated: a vector built from a single real example, rather than averaged
over several, doesn't pass its own prerequisite causality check (§2.1's induce-direction test) — it
cannot be distinguished from a random vector of the same size. This connects directly to this
project's own representation-geometry finding (§1.5): the within/family direction-similarity result
that motivated steering in the first place is a *statistical* regularity that emerges from averaging
multiple examples, not a property guaranteed to hold for any single raw difference vector on its own.
Case 8 is, for now, the taxonomy's only `morphological_connective_confusion` example — so a real
family vector for this category cannot be built from this project's own data until more real examples
are found and catalogued. Both of case 8's first two repair attempts (DoLa, steering) are now clean
negatives, each for a different, explainable reason — case 4 (construct-state) remains the
higher-value next repair target, since its diagnosed cause (a context-independent frequency prior,
§2.4b) is closer in shape to what DoLa's own literature precedent and prompt-specificity (§2.3) are
each built to address.

## What's actually established (the cross-case synthesis)

**[DATASET]** Eleven specific hypotheses were explicitly tested across the two cases and the follow-up
rounds. Falsified: a cascading earlier error, an extraction-type ("retrieved then lost") failure, the
foreign-language-pivot middle-layer phenomenon as the cause, a single final-layer component, a
context-independent frequency effect, the surname's competing morphological form, a pure
article-length/distance effect, and — critically — **generality itself**: the mechanism does not
reproduce on 4 new real articles, including two structurally similar ones. **Confirmed, with a nearly
complete causal account scoped to one specific case**: case 2's agreement error, on this one article
and model, is driven by four specific, identifiable paragraphs that share one semantic property
(mentioning other people/groups alongside the subject) — one dominant and necessary, three smaller and
interchangeable, together accounting for essentially the full effect (removing all four flips the
result more strongly correct than any partial removal) — but this is a complete explanation of *one
error*, not a general theory of how the model handles gender/number agreement. **Confirmed, with only a
partial causal account**: case 1's negation error has one identified major contributor (a source
sentence duplicating the model's own earlier generated text) but does not reduce to a clean, additive
explanation — some sentence combinations make the result worse, not better, showing real interaction
effects between sentences rather than a small set of independent causes.

**Three distinct findings at two different levels of analysis, with different final states:**

- **Model-internal layers** (both cases): no single layer or component is responsible — the causal
  signal accumulates gradually across many mid-to-late layers (confirmed via an explicit severing test
  in case 1, and a directly-visible distributed sweep in case 2). This remains **unresolved at the
  mechanism level** — we know the effect isn't localized, but not which specific sub-computations carry
  it.
- **Source-document content, case 2**: initially looked like the same "unexplained distributed"
  pattern (58% from one paragraph, residual unaccounted for), but further isolation **fully resolved**
  it into four specific, citable paragraphs sharing one semantic property. This is a genuine, nearly
  complete causal account, not an open mystery — the more precise conclusion is that *this particular
  agreement error* is explained by cumulative multi-entity density in the preceding narrative context,
  even though *why the network implements this as a distributed rather than localized computation*
  remains open, and even though (see the generalization test above) the same mechanism does not
  reproduce on other similar articles.
- **Source-document content, case 1**: applying the identical sentence-removal method found one real,
  large contributor (sentence 1, which duplicates text the model had already generated itself earlier)
  but — unlike case 2 — the full picture does **not** resolve cleanly: removing additional sentences on
  top of the main contributor sometimes makes the result *worse*, including removing a semantically
  irrelevant boilerplate disclaimer. So case 1 stays a **partial** content-level account, genuinely less
  complete than case 2's, not just a smaller version of the same story.
- **Case 3 (a genuinely Hebrew-specific error type — root-pattern confusion)**: a clean negative,
  structurally the same shape as case 2's generalization test. Neither open-weight model this project
  can inspect reproduces the error, and both strongly prefer the correct root at every stage tested
  (in-context, zero-context, and at every layer of a logit-lens trace) — this specific confusion looks
  tied to the one closed-weight model that actually produced it, not a shared vulnerability. Adds a
  third data point to the standing conclusion: morphological errors in this project keep turning out to
  be case- or model-specific rather than instances of one shared mechanism.
- **Case 4 (construct-state subject simplification) breaks that pattern — the first case with a
  mechanism that plausibly generalizes.** A real, large, context-independent frequency prior favors
  generic short subjects over rare construct-state compounds (confirmed, not falsified, by the
  zero-context test); whether in-context processing overcomes that prior — and does so specifically
  at the single-token decision point real decoding faces, not just in an aggregate full-phrase score
  — determines whether the error happens. One model (Qwen3-8B) shows exactly this failure mode at
  the token level even while its full-phrase score looks fine. Not proof for GPT-3.5-Turbo's actual
  error, but the most complete candidate mechanism in the project so far.
- **Case 5 (noun gender swap, בעלה/בעלתה) is the project's cleanest negative yet.** Unlike case 4,
  there is no competing frequency bias at all — the correct form wins in-context, zero-context, and
  at the final-layer token level in both models, with only a brief, fully-resolved mid-network
  wobble. gpt-oss-20B's real error looks like an idiosyncratic fluke of that one model, not a risk
  either accessible model shares.
- **Case 6 (homographic gender error, שהם/שה/הם) sits between cases 4 and 5.** A real,
  context-free frequency prior toward the error forms exists (like case 4), but it is fully
  overridden once article context and the real single-token decision point are considered (like
  case 5) — both open models correctly produce or avoid the name, never corrupt it. Also rules out
  a tokenizer-boundary explanation directly: the correct name is a single dedicated vocabulary
  token in both models, not a forced split, so this specific error would not be fixed by a
  tokenizer-side repair the way case 1's error was.
- **Case 7 (verb-template agency reversal, חשף/נחשף) is closer to case 5's pattern than case 4's
  or 6's** — no confirmed context-free bias toward the error in either model, and the real
  single-token decision point favors correct in both. The one new wrinkle: Qwen3-8B's logit-lens
  trace shows the wrong (passive) option decisively ahead for a sustained ~16-layer mid-network
  stretch before correct pulls ahead for good in the final third of the network — a longer-lived
  version of the "temporary wrong lead" wobble than cases 5 or 6 showed, though it still fully
  resolves, unlike case 4's unresolved Qwen3-8B result.
- **Case 8 (morphological connective confusion, שהואשמו/והואשמו) is the project's single
  strongest vulnerability finding, because it is directly confirmed on the model that actually
  produced the real error** — not a proxy test on a closed-weight model like cases 2-7. A real,
  confirmed context-free bias toward the wrong (conjunction) reading exists in both models
  (falsifying the "no bias" pattern of cases 5 and 7, closer to case 4), the real single-token
  decision point is a near-coin-flip in the erring model itself (+0.29 log-prob points, the
  thinnest margin in the project), and Qwen3-8B's logit-lens trace shows the wrong option ahead
  for almost the entire network, resolving only in the final three layers — the latest and weakest
  resolution seen in any case.
- **The real-erring-model tokenizer checks (above) upgrade 3 of the 4 clean-negative cases from
  "ruled out as universal" toward an actual per-model account**, directly addressing the gap that
  proxy testing alone couldn't close. Case 5 is now confirmed clean on the real model's own
  tokenizer, not just a proxy. Case 6 splits into two distinct stories for its two real erring
  models: GLM-4.7-Flash has a genuine, newly-found tokenizer-fragmentation candidate (a systematic
  vocabulary gap for the letter ם), while Qwen3-14B's now-confirmed-identical tokenizer rules that
  explanation out, pointing instead to the already-documented frequency bias. This is the clearest
  demonstration yet that "no universal cause" doesn't mean "no cause" — different models reaching
  the identical surface error can have genuinely different, individually identifiable root causes.

## Reframing the goal: from "find the universal cause" to "diagnose, then repair"

A single mechanism that explains *every* morphological/factual error does not appear to exist, and
chasing one risks overclaiming — this is not unique to this project. The published model-editing
literature found the same thing at a much larger scale: Hase et al. (2023) showed that which layer
causal tracing localizes a fact to is **not correlated with** which layer successfully edits it. Lack
of a single universal mechanism is the normal finding in this field, not a gap in this investigation's
rigor.

**What *is* achievable, and what this project's goal is reframed to, is a universal method, not a
universal mechanism**: a repeatable diagnostic procedure (causal tracing → content isolation →
tokenization intervention, as built across cases 1 and 2 and the tokenization test above) that, applied
to any new error, routes it into one of a small number of causal categories — each with its own matching
repair strategy. The goal statement for this research lead is accordingly expanded to two parts:

1. **Diagnose**: why does a Hebrew summarization model generate this specific morphological/factual
   error? (what this document has covered so far)
2. **Repair**: given that diagnosis, what intervention — tokenizer-side, activation-side, or
   prompt-side — actually removes the error, and does the fix generalize beyond the one case it was
   found on? (what this section opens up)

### What the published literature offers for each repair category

**All six papers below have now been fetched and read in full** (not just abstracts/search snippets —
see `docs/parsed_papers/pdf/` and `docs/parsed_papers/docling/`), and the summary below is corrected
against that full read. Two of the four initial claims from the earlier search-snippet pass turned out
to be **overclaimed**; both corrections are flagged explicitly rather than smoothed over, per this
project's own stated epistemic standard.

**If the diagnosed cause is tokenization** (as causally demonstrated for 2 of 4 real word pairs in
`exp25_tokenization_causal_test.py`):
- [MorphBPE](https://arxiv.org/abs/2502.00894) (Asgari et al., 2025) — gates the BPE merge step so
  merges can't cross morpheme boundaries. **Correction**: never tested on Hebrew (only English, Russian,
  Hungarian, Arabic as the closest proxy), reports **zero agreement-specific accuracy numbers** (only
  tokenizer-intrinsic metrics and LM training loss), and — like SPLINTER below — requires training a
  new tokenizer and model from scratch; not an inference-time retrofit onto an existing model's
  vocabulary.
- [SPLINTER](https://arxiv.org/pdf/2503.14433) (ACL Findings 2025) — preprocesses Hebrew/Arabic/Malay
  text into a linearized form *before* tokenizer training. Also requires training from scratch (not a
  drop-in fix for an already-trained model), and its own downstream results (QA, parsing,
  prefix-segmentation) include **no gender/number agreement evaluation**.
- [Explicit Morphological Knowledge Improves Hebrew PLMs](https://arxiv.org/pdf/2311.00658) (Gueta,
  Goldman & Tsarfaty, 2023) — pre-trains Hebrew BERT with morphology-aware tokenization; **correction**:
  verified against the full paper, it has **no subject-verb or noun-adjective agreement task at all** —
  its closest metric is single-token morphological-*feature-tagging* F1 (not agreement-*between*
  tokens). Useful only as one-step-removed, indirect support.
- ["Exploring morphology-aware tokenization: A case study on Spanish language modeling"](https://aclanthology.org/2025.emnlp-main.1552.pdf)
  (EMNLP 2025) — **the strongest real evidence in this set**: a clean, same-architecture,
  tokenizer-only ablation reports a genuine **morpho-syntactic agreement accuracy gain of +6.2 points**
  (0.864 → 0.926 on a SyntaxGym-style agreement benchmark) from morphology-aware tokenization + the
  right masking strategy — the single largest gain reported anywhere in that paper. **Important
  caveat**: Spanish is concatenative; the method (MorphAGram-based surface segmentation) assumes morphs
  are contiguous substrings, which is exactly the assumption that breaks for Hebrew's interleaved
  root-template structure. The paper's own Limitations section only speculates forward to agglutinative
  languages, never non-concatenative ones — this result would need a SPLINTER-style linearization step
  bolted on before it could even be attempted on Hebrew; it's evidence the *effect* is real, not evidence
  it transfers as-is.

**If the diagnosed cause is activation-space/distributed-across-layers** (as found in both cases'
severing/sweep tests):
- [DoLa](https://arxiv.org/abs/2309.03883) (Chuang et al., ICLR 2024) — fully training-free,
  inference-time only: picks the early ("premature") layer with maximum Jensen-Shannon divergence from
  the final layer at each decoding step, contrasts their log-probabilities under an adaptive
  plausibility constraint. Reports consistent gains (TruthfulQA +12–17 points, FACTOR, StrategyQA,
  GSM2K) with negligible latency cost (×1.01–1.08). **Important caveat, confirmed from the full method**:
  DoLa's core step is an *argmax* over a single divergence-maximizing layer — it implicitly assumes a
  comparatively sharp two-stage "wrong→right" transition exists to find. This is a plausible, but
  nontrivial, fit for this project's own finding (a *gradual*, distributed shift across many layers, not
  a single sharp jump) — the paper's own weaker ablations (layer-0-only, all-early-layers-averaged) hint
  the method works best precisely when a sharp divergence point exists, which is the open question for
  applying it to these two specific cases.
- [Inference-Time Intervention (ITI)](https://arxiv.org/pdf/2306.03341) (Li et al., NeurIPS 2023
  spotlight) — trains a linear probe per attention head on labeled correct/incorrect examples, selects
  the top-K heads, and adds a calibrated, continuous steering shift (α·σ·θ) at those heads every decoding
  step. Reports large gains (Alpaca TruthfulQA 32.5%→65.1%). **Correction on data requirements**: the
  method is empirically data-efficient and its own ablation shows gains plateau early — but the paper
  never tests below ~300 labeled examples (its smallest setting), so it provides **no direct evidence**
  the technique works with the handful (2–10) of hand-verified real Hebrew agreement cases this project
  actually has; a linear probe trained on that few points per class is a real overfitting risk, not a
  validated use case.
- ["On the Similarity of Circuits across Languages: a Case Study on Subject-Verb Agreement"](https://aclanthology.org/2024.findings-emnlp.591.pdf)
  (Ferrando & Costa-jussà, EMNLP Findings 2024). **Major correction — this was overclaimed as "a
  near-exact template for repairing case 2" from a thin search snippet; verified against the full paper,
  that framing holds on the method's shape only, not on two of its three key points**:
  - Confirmed accurate: a specific head (L13H7, Gemma-2B) does carry the causal signal, and a direction
    extracted from it (PC1 of that head's output activations via PCA — not a mean-difference vector)
    does cross-lingually flip predictions when injected (English-derived direction flips Spanish
    predictions).
  - **Overclaimed**: this is a pure *diagnostic* study on synthetic contrastive pairs — it was never
    tested as a *repair* that improves accuracy on real, naturally-occurring generation errors. It
    covers **number agreement only**; gender agreement is never mentioned. It tests **only English and
    Spanish** (both Indo-European) — no Hebrew, no Semitic language — and its own Limitations section
    explicitly declines to guarantee generalization to "more linguistically distant" languages.
  - What genuinely transfers as a template is the *recipe shape* (locate the causal head via activation
    patching → extract a direction via PCA on that head's outputs → inject the scaled direction at
    inference) — not a validated gender-agreement or Hebrew-applicable fix. That gap would need to be
    established fresh, not assumed from this paper.

**Confirmed research gaps, now verified rather than assumed**: no published result tests
gender/morphological-agreement repair via activation steering specifically; no published work tests
activation steering with as few as 2–10 labeled examples; no published comparison exists of DictaLM's
actual tokenizer against MorphBPE or SPLINTER on a real downstream task; and no morphology-aware
tokenization method in this set has been shown to work on non-concatenative (Hebrew-type) morphology
specifically for agreement accuracy (only for concatenative Spanish, and only for general training
efficiency on Arabic). All four gaps map directly onto this project's two open cases.

### Concrete next experiments, each directly testable with what this project already has

1. **Tokenizer repair test**: apply SPLINTER's preprocessing logic to the real fused words found in
   `exp25_tokenization_causal_test.py` (ציירת, עובדת, מנהלת) and re-run the same causal test — does a
   *real* morphology-aware segmentation repair more of the 4 cases than the hand-forced splits did?
2. **Activation repair test**: build a steering vector from several correct-vs-incorrect gender/number
   cases (mirroring the Gemma-2B L13H7 paper above), and test it on **new, unseen** agreement
   decisions — the first test that could show a repair generalizing, unlike the diagnosis work above,
   which did not.
3. **Decoding repair test**: run DoLa (training-free, drop-in) directly on cases 1 and 2 — the cheapest
   test to run, and well-matched to the "distributed across layers" finding common to both cases.
   **[REPRODUCED] Run — see below.**
4. **Prompt-side repair test**: for case 2's content-density cause specifically, test whether prompting
   the model to state the subject's gender/number explicitly before summarizing removes the Kafri-type
   error — a non-model-touching repair for the one cause category that is neither tokenizer- nor
   activation-based.

Items 1 and 2 have not been run yet. Items 3 and 4 have — see below.

### Decoding repair test, run: DoLa flips both cases at once (`exp27_dola_repair_test.py`, `exp28_dola_free_generation_test.py`)

**[REPRODUCED]** DoLa (Chuang et al. 2024) was implemented from scratch (no bucket-selection
validation phase — a fixed candidate "premature layer" set spanning roughly the first two-thirds of
depth, even-indexed, is used instead, flagged explicitly as a simplification) and run on the exact same
forced-candidate comparison already used for each case's baseline, no content editing:

| | Case 1 (negation, DictaLM-3.0) | Case 2 (agreement, Qwen3-8B) |
|---|---|---|
| Plain model (final layer only) | wrong, diff −0.528 | wrong, diff −0.296 |
| DoLa core mechanism (plausibility filter disabled) | **correct**, diff +1.274 (shift +1.802) | **correct**, diff +3.831 (shift +4.127) |

**This is the first intervention in the whole project to flip both diagnosed cases at once** — every
earlier fix (content removal, token-ID splicing) was scoped to the one case it was built from. Two
honest caveats, not smoothed over:

- **The paper's own adaptive plausibility constraint (APC), run as published (α=0.1), gives `-inf` for
  the correct continuation in both cases.** This is not a bug: APC discards any candidate token the
  final layer considers implausible, which is fine for free generation (the model only ever has to rank
  its own top candidates) but breaks when scoring a pre-fixed forced continuation, since this project's
  whole diagnostic method requires exactly that. The positive result above is the core contrastive
  log-ratio mechanism with APC switched off — a genuine effect, but not the full published recipe
  verbatim.
- **Not yet confirmed in free generation.** `exp28_dola_free_generation_test.py` attempted to confirm
  this with HF's actual, official `dola_layers` implementation on real generated summaries (not just
  forced two-candidate scoring) — but as of `transformers==5.13.1`, this now requires
  `trust_remote_code=True` to fetch and execute code from `hf.co/transformers-community/dola` at call
  time. This was treated as a real security decision (arbitrary third-party code execution), surfaced
  explicitly rather than run silently, and the user chose to defer it. So this result stands on
  forced-candidate scoring only, not on confirmed changes to actual generated text.

n=2 cases, no generalization test of this repair yet (unlike case 2's *diagnosis*, which was
generalization-tested and found not to generalize) — this repair's own generalization status is
unknown, not negative.

### Prompt-side repair test, run: specificity is everything (`exp30_prompt_repair_case2.py`)

**[REPRODUCED]** For case 2's diagnosed cause (content density — four specific paragraphs
mentioning other people alongside the subject, see above), tested whether changing only the
*summarization instruction* — no content edits, no model/decoding changes — removes the error.
Four prompt variants, same full 16-paragraph article and teacher-forced scoring as every baseline
above:

| Prompt variant | diff (NEG fem − POS plural) | Shift vs. baseline | Result |
|---|---|---|---|
| baseline (original instruction) | −0.296 | — | wrong (plural) |
| generic ("pay attention to gender, ensure agreement") | −0.282 | +0.014 | still wrong |
| explicit ("the central figure is a woman") | +0.084 | +0.380 | correct, barely |
| named + example ("Sarah Kafri... עלתה not עלה/עלו") | **+1.469** | **+1.765** | **correct, clearly** |

**Specificity, not just "mentioning gender," is what matters.** A generic instruction to "pay
attention to gender" does essentially nothing (+0.014) — it's not that prompting can't work, it's
that a vague version of it doesn't. Naming the actual subject and giving the actual correct word
form produces the largest effect of any single-lever intervention tested on case 2 so far, larger
than removing any one of the four causal paragraphs individually (§5 above).

**Free-generation check, with an honest nuance.** Baseline free generation reproduces the error
exactly ("עלו לארץ ישראל", no "עלתה"). Under the strongest prompt, the model does **not** produce
"עלתה" either — but it also doesn't produce "עלו." Instead it restructured the sentence to avoid
the immigration verb construction entirely ("היא עבדה בגננות, השתתפה בפעילות ציבורית..."),
sidestepping the risky agreement decision rather than resolving it correctly. For the practical
goal (no error in the output) this still counts as a win, but mechanistically it is a different
outcome than the forced-choice score measured — the prompt changed what the model chose to *say*,
not necessarily its underlying preference between the two specific words. Both are worth knowing;
only one is what the number above literally measures.

## Population battery v2 on DictaLM 2.0 (2026-12-18)

Moves from single cases to all 46 verified DictaLM 2.0 errors (34 analysed after 12 suspect items were set aside),
each compared with control words the model wrote correctly. Full write-up: `battery/RESULTS_v2_dictalm2.md`.
In short: the article rarely leaves the choice unchanged (9%, the same as controls). The prior favours the wrong form
more often for errors (68% vs 42%, p=0.02; morphological 76%, p=0.015; entity 59%, n.s.). The article moves the
model toward the error in 59% of errors vs 15% of controls, but that comparison is biased by how controls were chosen.
Only 28% of resamples repeat the error.
Update (v2b/v2c): fair controls (the article also contains a competing word) widen the gaps, but every error-vs-control
gap is partly produced by selection (errors d_full<0, controls d_full>0), so only the per-error breakdown is used as
evidence. 23/34 errors start from a wrong prior (12/17 morphological). In 16/34 the article pushes toward the wrong
form, and in 6/34 (5 entity) it is the whole cause.

## Honest limitations

- n=2 full causal case studies, with 4 additional rounds of follow-up testing on case 2 specifically.
  Generality checks within each case were light (2–3 comparison cases).
- Case 2's clean/corrupted prefixes are not a minimal single-token edit (unlike case 1), so the
  layers-6–19 "hurts" region may partly be a representational-mismatch artifact rather than a real
  effect — flagged explicitly in the write-up rather than smoothed over.
- Neither case is a gender/number error reproduced from the *original* catalog finding verbatim —
  case 2 is a *related* error (number agreement, with a gender-specific underlying mechanism) that a
  different model produced on the same source article, not a direct reproduction of findings #503 or
  #498 themselves.
- The four-paragraph content explanation is specific to this one article/sentence. This was directly
  tested, not left as an open question: on 4 new real articles, including two structurally similar to
  Kafri's case, the mechanism did **not** reproduce. So "multi-entity density in preceding context" is
  a complete, well-evidenced account of this one case, and a confirmed *non*-general one — not a
  general theory, and not merely an untested generalization claim.
- We did not test combinations beyond the ones reported (e.g. removing 3 of the 4 paragraphs in other
  combinations, or testing whether the effect is truly about *entity count* vs. something more specific
  about these particular people/relationships) — the four-paragraph account is nearly complete for this
  case but not pressure-tested as thoroughly as the hypotheses that came before it.
- The generalization test (point 6 above) used only 4 new articles and one thematically-matched verb
  per article; it rules out the simplest "any dense multi-person paragraph biases any related verb"
  reading, but doesn't pin down what made Kafri's case different from the other 4 — that remains open.
- Case 1's content-level isolation (point 7 in "Case 1" above) found a real major contributor but did
  not reach a complete account the way case 2's did — the non-additive interactions between sentences
  (some removals helping, others paradoxically hurting) were not further decomposed; we stopped at
  identifying that the picture is genuinely messier, not at explaining why.
- No claim here generalizes beyond these two specific sentences/models without further testing.
- One real methodological bug (an invalid comparison missing article context) was caught and corrected
  mid-investigation — documented here rather than silently fixed, since it's exactly the kind of error
  this write-up is trying to avoid making elsewhere without catching it.
- A second real methodological bug, same discipline applied: case 3's first logit-lens pass compared
  two continuations' "first tokens," which turned out to be the identical shared BPE token for both
  roots — caught from the suspicious identical numbers it produced, fixed to compare the true
  divergence point, before being reported rather than after.
- Case 3's GPT-3.5-Turbo tokenizer check is correlational only — that model's internals aren't
  accessible, so the fragmentation finding (6 vs. 3 pieces) explains a plausible mechanism, it doesn't
  prove one.

## File manifest

| File | What it is |
|---|---|
| `exp2_generate_summaries.py` | Generates fresh DictaLM-3.0 summaries on real articles |
| `exp2_fresh_summaries.jsonl` | The 80 generated (premise, summary) pairs — raw output |
| `exp3_negation_causal_test.py`, `exp3b_negation_seqprob.py` | Case 1: cascading-error hypothesis test |
| `exp4_logitlens_negation.py` | Case 1: logit-lens enrichment/extraction classification |
| `exp5_logitlens_generality.py` | Case 1: generality check + control case |
| `exp6_find_working_counterfactual.py` | Case 1: counterfactual search |
| `exp7_activation_patch.py` | Case 1: layer-by-layer activation patching |
| `exp8_sever_layer28.py` | Case 1: attention/MLP severing test |
| `exp22_case1_sentence_removal.py` | Case 1 follow-up: sentence-level content isolation (parity with case 2's paragraph removal) — identifies sentence 1 as the biggest single contributor |
| `exp23_case1_sentence_combos.py` | Case 1 follow-up: sentence-removal combinations — shows the effect does NOT resolve additively (unlike case 2) |
| `exp24_inspect_tokenization.py`, `exp24b_inspect_pieces.py` | Tokenizer inspection: finds real fused vs. isolated Hebrew gender-suffix words and their exact sub-token IDs, for the causal test below |
| `exp25_tokenization_causal_test.py` | **Direct causal test of the tokenization-boundary hypothesis** (answers the open question from `cross_model_root_cause/README.md` section 2a-verify-causal): forces alternate token-ID segmentations of the identical string, measures the effect on gender agreement. Real effect in 2/4 word pairs, not universal. |
| `exp26d_neutral_control_run.py` | Neutral control for exp25: confirms forced retokenization has a small generic cost (~3 points) that the two real effects (6 and 10.8 points) clearly exceed |
| `exp9_reproduce_gender.py`, `exp9b_reproduce_gender_2.py`, `exp9c_reproduce_gender_2_fixed.py` | Case 2: direct catalog-error reproduction attempts on DictaLM (both negative; 9b failed due to context truncation, fixed in 9c) |
| `exp10_qwen3_reproduce.py` | Case 2: reproduction attempt on Qwen3-8B (positive) |
| `exp11_qwen8b_logitlens.py` | Case 2: logit-lens trace |
| `exp12_qwen8b_find_counterfactual.py`, `exp12b_idiom_test.py` | Case 2: counterfactual search + mechanism isolation |
| `exp13_qwen8b_patch.py` | Case 2: layer-by-layer activation patching |
| `exp14_marginal_frequency_test.py` | Case 2 follow-up: zero-context frequency test (falsifies frequency-weakness hypothesis) |
| `exp15_surname_attractor_test.py` | Case 2 follow-up: surname-attractor test, **invalid** (missing article context — kept for transparency, see `exp15b`) |
| `exp15b_surname_attractor_fixed.py` | Case 2 follow-up: surname-attractor test, corrected (falsifies the hypothesis) |
| `exp16_truncation_sweep.py` | Case 2 follow-up: paragraph-by-paragraph article truncation sweep |
| `exp17_remove_para3_test.py` | Case 2 follow-up: direct removal of the suspect paragraph (partial, ~58%, confirmation) |
| `exp18_isolate_remaining_bias.py` | Case 2 follow-up: isolates the remaining ~42% to paragraphs 0, 1, or 2 (each sufficient once paragraph 3 is removed) |
| `exp19_confirm_cumulative.py` | Case 2 follow-up: confirms paragraph 3 is necessary (not optional) and all four paragraphs together give the strongest correct result |
| `exp20_generalization_test.py` | Case 2 follow-up: generalization test with a generic verb (negative even on the Kafri control — shows the probe verb must be thematically matched) |
| `exp21_thematic_generalization_test.py` | Case 2 follow-up: generalization test with thematically-matched verbs on 4 new real articles (Kafri control reproduces; all 4 new articles correct — **mechanism does not generalize**) |
| `generalization_articles.json` | The 4 new real articles (Abargil, Touma-Sliman, Wilde, Sharir) used in exp20/exp21, pulled from `thesisdatasets/train_datasets/Correctness/data/benchmark/combined.csv` |
| `article_73088.txt` | Full source article (Sarah Kafri, Wikipedia) used in case 2 |
| `article_9806.txt` | Full source article (Chaim Walder, Wikipedia) used in the second (negative) reproduction attempt |
| `exp29_root_confusion_case3.py` | **Case 3**: Hebrew root-pattern confusion (לגבש → גיוס, GPT-3.5-Turbo) — reproduction attempt, minimal-pair scoring, zero-context control, and a (bug-fixed) logit-lens trace on both open-weight models; clean negative on both |
| `exp31_construct_state_case4.py` | **Case 4**: construct-state (סמיכות) subject simplification, same article as case 3 — reproduction attempt, minimal-pair scoring, zero-context control (confirms a real frequency prior, unlike case 2's), and a logit-lens trace revealing a token-level vs. full-phrase discrepancy specific to Qwen3-8B |
| `exp32_noun_gender_swap_case5.py` | **Case 5**: noun gender swap (בעלה → בעלתה, gpt-oss-20B) — one-word, one-consonant minimal pair; clean negative on both open-weight models at every measurement (in-context, zero-context, final-layer token level) |
| `exp33_homographic_shoham_case6.py` | **Case 6**: homographic gender error (שהם → שה / הם, GLM-4.7-Flash and Qwen3-14B both corrupting the same author name) — direct tokenizer-boundary probe (rules out a segmentation artifact), minimal-pair scoring, single-token decision probe, zero-context control (a real frequency prior exists, unlike case 5, but is overridden in-context, unlike case 4), and a logit-lens trace; clean negative on both open-weight models |
| `exp34_binyan_reversal_case7.py` | **Case 7**: verb-template agency reversal (חשף → נחשף, GPT-3.5-Turbo flipping Schechter from active provocateur to passive victim via a בניין swap on the same root) — real-continuation and verb-only minimal-pair scoring, zero-context control (no confirmed bias, like case 5), and a logit-lens trace revealing a sustained ~16-layer mid-network wobble in Qwen3-8B that fully resolves by the final layers |
| `exp35_connective_confusion_case8.py` | **Case 8**: morphological connective confusion (שהואשמו → והואשמו, DictaLM-3.0 itself — not a proxy — really swapping the ש- relativizer for the ו- conjunction on the same verb) — real-continuation and single-token minimal-pair scoring (a near-coin-flip in the erring model), zero-context control (confirms a real bias toward the error in both models), and a logit-lens trace where Qwen3-8B's wrong option leads for almost the entire network |
| `exp36_real_model_tokenizer_checks.py` | **Tokenizer checks on the real erring models of cases 3/4/5/6/7** (not proxies): re-verifies case 3's original GPT-3.5-Turbo גיבוש/גיוס numbers exactly and makes the fragmentation-direction explicit (correct > wrong, same shape as the GLM finding below); checks GPT-3.5-Turbo's `cl100k_base` on חשף/נחשף (no asymmetry); gpt-oss-20B's own tokenizer on בעלה/בעלתה (no asymmetry, confirms case 5 directly); shows a tokenizer-level proxy check doesn't work for case 4 (not a minimal pair) and confirms directly that no OpenAI API key is configured in this environment; Qwen3-14B's tokenizer (confirmed byte-identical to the Qwen3-8B proxy, so case 6's finding now applies directly); and GLM-4.7-Flash's own tokenizer on שהם/שה/הם — finds a real, systematic vocabulary gap for the letter ם that makes the correct spelling the most fragmented of the three candidates |
| `exp37_qwen3_scaling_check.py` | **Qwen3-family scaling check (not a direct confirmation)**: Qwen3-4B on case 6's exact example (weaker in-context margin, stronger zero-context bias than Qwen3-8B, a messier final-layer logit-lens resolution) and on `qwen14b_singers` (a new real Qwen3-14B verb-template agency reversal example, השמעתי → שמע) — finds a real, substantial zero-context bias toward the error not seen on case 7's own example at 8B+, fully overridden by real article context |
| `exp27_dola_repair_test.py` | **Decoding repair test, run**: DoLa (contrastive layer decoding, implemented from scratch) on both cases' forced-candidate baselines — flips both from wrong to correct with the plausibility filter disabled; `-inf` with it enabled (see write-up above) |
| `exp28_dola_free_generation_test.py` | Attempted free-generation confirmation of exp27 using HF's official `dola_layers`; blocked on a `trust_remote_code=True` decision, deferred by the user |
| `exp30_prompt_repair_case2.py` | **Prompt-side repair test, run**: four summarization-instruction variants on case 2's baseline, no content/model changes — generic gender hint does nothing (+0.01), naming the subject + a correct-form example gives the largest single-lever effect tested on case 2 (+1.77 shift); free generation sidesteps the risky verb rather than resolving it (see write-up above) |

Models used: `dicta-il/DictaLM-3.0-1.7B-Instruct` and `Qwen/Qwen3-8B`, both local, greedy decoding.
Corresponding dashboard write-up: ציר הניסויים (research timeline artifact), section 10.
