# Triage of the seven external leads against what the repo already knows

*Written 2026-12-20. Input: an external review of the updated paper proposing seven research directions and a reframing ("When One Letter Changes the Facts: Morphological Blind Spots in LLM Summarization and Factuality Evaluation"). This report checks each direction against `docs/experiments.md` (§1–§27), novelty rounds 1–3 and the paper, and says what is new, what is already done, and what to run first. It does not repeat round 3; read it together with `reports/Novel research leads for MorphEvalHeb 3.md`.*

Of the seven proposed directions, **two are new and worth running now** (matched "information density" pairs and the grammatical-versus-factual factorial, best run as one benchmark), **one is new but blocked on human labels** (generator–judge blind spots), **two are already round-3 lead 7 under another name** (the contrastive objective and the training-regime mechanism study; each adds one new arm), **one is mostly done** (translation loss), and **one stays a follow-up paper** (Arabic). The proposal's scores (novelty 9–9.5) assume every experiment succeeds; the repo's own results say two of them will hit a floor unless the design changes, as explained below. The reframing toward "blind spots shared by every evaluator" is consistent with what the project has measured (§26: no metric detects one wrong word). The second half of the proposed thesis, "mitigated through morphology-aware counterfactual learning", has no evidence yet.

## Verdict per direction

| # | Proposed direction | Already in the repo | What is new | Verdict |
|---|---|---|---|---|
| 1 | Morphological information density: the same wrong fact as a named entity, a free pronoun, a suffix, or suffix + entity | Only confounded hints. §26: Jev's single-edit lead comes from numbers (86%) and entities (50%), other kinds 0–19%; MorphEvalHeb pronoun suffix 12%, prefix 0%, entity 24%. §21 attacker: suffix and prefix edits missed 93–99%, but most were not factual errors | The matched design: same fact, same context, only the encoding changes. Nothing in the repo or in rounds 1–3 controls this | **New. Run now**, merged with #4 |
| 2 | Shared blind spots between generators and judges (generator × evaluator matrix) | Cross-model catalog (525 findings, 15 LLMs; three models make the same *sh-* misparse); post-training audit (base models prefer 26–35 of 84 verified errors); judge weaknesses (§23 Gemini finder false positives, §24/§26 judge harsh on references) | The matrix itself, and the link "a model that makes error X detects X worse" | **New, but blocked** on labels that were not found by a judge (see below) |
| 3 | Counterfactual contrastive training (2×2 documents × summaries; classification + ranking + invariance + localization losses) | Round-3 lead 7 already has ranking (within-pair margin), localization (span head), invariance (faithful rewrites are in the training data) and hard single-edit mining. §11 argued against a contrastive retrain, but only for the multi-error benchmark | **Document-side counterfactuals**: editing the article so that the same summary flips label | **Not a separate lead.** Add one arm to round-3 lead 7 |
| 4 | Separate grammatical from factual errors (2×2 factorial with human judgments) | §16 label-fidelity audit (84.8%, lexical families only); §21 manual reading: 0 of 8 missed gender edits changed meaning; Limitations admit the pipeline does not check grammaticality. The **summary-only shortcut audit** was proposed in `reports/Post training leads for MorphEvalHeb.md` (lead 2) and never run | The factorial benchmark with independent grammaticality and factuality labels | **New. Run now**, merged with #1; run the summary-only audit first |
| 5 | Limits of translation-based evaluation (preservation, collisions, upper bound, morphology-preserving translation) | §15: per-family share of edited sentences whose translation is *identical* to the faithful one (9.4% overall; 3.6–12.3% by family) and near-identical (16.9%); §17/17b translate-then-check; paper Appendix "Translation Experiments" (negation lost in 37% [31, 44] of 212 edits) | The explicit upper bound, errors *introduced* by translation, and the morphology-preserving-prompt recovery test | **Mostly done.** One cheap addition, low priority |
| 6 | Mechanistic interpretability across training regimes | §20–21 probing, erasure, patching (in the paper as Appendix "What Does the Verifier Use Internally?"); round-3 lead 7 guard rail 3 (re-run erasure and patching after retraining) and lead 9 (seeds, LEACE, shuffled-label control); §25–§27 count dependence | Naming the regimes as arms: single-error only, multi-error only, mixed | **Same as round-3 leads 7 + 9.** Add the regime arms |
| 7 | Hebrew → Arabic transfer | Round 3 lists MorphEvalAr as a follow-up paper and cites ARR guidance that single-language papers are protected | Nothing | **Follow-up paper**, unchanged |

## The two leads to run now, as one benchmark

Directions 1 and 4 need the same thing: short, controlled items where one property varies and everything else is fixed. Build them together as one factorial set ("MorphDense", working name).

**Design.** Each item is a short Hebrew source (2–4 sentences introducing two referents) and a set of one-sentence claims:

- **Encoding axis (direction 1), for the same wrong fact:** named entity (של יואב), free pronoun (שלו), bound suffix (הצעתו), redundant suffix + entity (הצעתו של יואב), and the matching faithful claim in each encoding.
- **Grammaticality axis (direction 4):** grammatical + faithful, ungrammatical + faithful (agreement broken, referent still clear), grammatical + unfaithful, ungrammatical + unfaithful.

**Why short sources, not full summaries.** On full summaries every metric is at the floor for one wrong word (§26: AUC 0.49–0.64; §27: sentence-level scoring is worse, 6% vs 13%). If the new items are placed inside 140-word summaries, all four encodings will sit at 5–15% for MorphEvalHeb and the hypothesis cannot be tested. With a short source and a one-sentence claim, report **paired accuracy** (does the metric score the faithful claim above its unfaithful twin?) per encoding, with a paired bootstrap over items. Recall at a fixed false-alarm rate is a secondary number.

**Controls the proposal does not mention.**

1. **Disambiguation needs a feature contrast.** A suffix identifies the referent only if the two referents differ in gender or number (הצעתו vs הצעתה). So the suffix condition is also an agreement condition, and the entity condition is not. Include same-gender referent pairs as a control where the suffix cannot carry the error, and report them separately.
2. **Register.** Bound possessives (הצעתו) are formal; free forms (ההצעה שלו) are colloquial. A metric may react to register, not to encoding. Collect a naturalness rating per claim and check that the result holds within naturalness bands.
3. **Order and recency.** Counterbalance which referent is mentioned last in the source.
4. **Human validation.** A native speaker checks every item for grammaticality and faithfulness; these are the "independent human judgments" direction 4 asks for, and they double as the first human-labeled data in the project.

**Source of natural items.** KibutzR annotates coreference mentions *inside* Hebrew words (possessive suffixes, clitics) on 351 documents ([Greenfeld & Tsarfaty, ACL 2026](https://aclanthology.org/2026.acl-long.488/)). Its chains give real sentences where a suffix refers to a known antecedent, so the suffix can be flipped to the other referent in the same document. This avoids fully templated text. The paper also reports that LLMs do worse on Hebrew coreference than on English, and worse on unsegmented text, which is direct motivation for the hypothesis.

**Run the summary-only audit first (hours).** Train or score NeoDictaBERT on the summary alone, with the article removed or replaced by another article, on the existing benchmark. If Injected AUC stays high without the right article, the verifier is using summary-internal cues (ungrammaticality, odd collocations), and direction 4's question is answered before any new data exists. This audit was proposed in the post-training report and never run. §21's patching result is a warning sign, not proof: restoring article-token states never recovers the decision.

**Evaluators.** MorphEvalHeb, the GPT-5.4-mini zero-shot judge, Jev, HEntailment/HebNLI, FactCG, and two or three more judges (Claude, Gemini). About 300 item sets cost little: local scoring is minutes, API cost a few dollars.

**What each outcome supports.**

- Paired accuracy falls from entity → pronoun → suffix for most evaluators: the central finding the proposal hopes for, and a result about LLM judges, not only about our metric.
- Flat across encodings: the single-edit weakness is not about where the fact is encoded. This agrees with §25–§27 (the miss tracks the number of errors, not the family) and is still reportable.
- MorphEvalHeb fires on ungrammatical-but-faithful claims: the taxonomy's agreement families teach a grammar shortcut, and the paper must say so and relabel or filter those negatives.

**Prior work to cite and to stay clear of.** FIZZ decomposes summaries into atomic facts and checks them with adaptive granularity ([Yang et al., EMNLP 2024](https://aclanthology.org/2024.emnlp-main.3)); the review's claim that it "demonstrated difficulties with pronouns versus explicit entities" was not confirmed by our search, so read the paper before citing it that way. Ramprasad and Wallace show that factuality metrics can be gamed and drop on hard cases ([arXiv 2411.16638](https://arxiv.org/abs/2411.16638)); the review gives its venue as NeurIPS 2025, which we could not confirm (arXiv v4 is dated November 2025).

## Generator–judge blind spots: new, but the current catalog cannot test it

The matrix (which model generated the error × which model judges it) is a real gap. Kim et al. show that LLM errors are correlated across providers and that this affects LLM-as-judge setups ([ICML 2025](https://proceedings.mlr.press/v267/kim25e.html)); nobody has typed that correlation by linguistic mechanism.

The obstacle is selection. **Every one of the 525 catalog findings was found by an LLM judge** (Gemini or Claude) and then verified. Errors that judges cannot see are absent from the catalog by construction. A matrix built on it would measure detection only on errors already known to be detectable, and would understate shared blind spots; it could even show the opposite of the truth.

Two ways around this:

1. **Use labels that did not come from a judge.** The native human set (round-3 lead 5) must include summaries read in full by annotators, not only judge-flagged ones. Then the matrix can condition on "errors no judge flagged".
2. **A judge-free proxy, available now.** The post-training audit already has 84 verified (erroneous, corrected) sentence pairs with source context. Ask each judge a forced choice (which sentence does the article support?) and compare with each generator-family's own preference margin from the audit. This tests "does a model that prefers the wrong form also fail to reject it?" on the same items. Limits: n = 84, corrections written by LLMs, small per-generator cells, and the audit margins exist only for 1.7B checkpoints.

Run option 2 as a pilot (hours, small API cost). Hold the full matrix until the human set exists. Keep generator identity hidden from judges and report agreement between judges, not only accuracy.

## What the proposal adds to round-3 lead 7 (training study)

Directions 3 and 6 describe the single-error training study that round 3 already ranks as the experiment that decides whether MorphEvalHeb becomes a usable verifier. §27 strengthens the case: the miss is not dilution, since even the isolated edited sentence crosses p < 0.5 in only 8% of pairs, so the fix has to be learned. Two additions are worth taking:

- **Document-side counterfactuals (from direction 3).** For a (document, faithful summary) pair, edit the *document* so the same summary becomes unfaithful, and vice versa. A model that reads only the summary cannot solve this 2×2. VitaminC did this for fact verification with contrastive evidence ([Schuster et al., NAACL 2021](https://aclanthology.org/2021.naacl-main.52/)); AMRFact perturbs the summary side only. The injector already edits claims; applying it to the article sentence that supports a claim is a small change. This arm matters most if the summary-only audit above finds a shortcut.
- **Regime arms (from direction 6).** Train otherwise identical models on single-error-only, multi-error-only (today's ρ = 0.9), and mixed negatives, then re-run the erasure and patching analyses on each. The claim to test: dense corruption teaches a decision along one shared direction that a single edit barely moves (§20–21). Three seeds per arm, as round-3 lead 9 already requires.

The proposal's four-term loss (classification + ranking + invariance + localization) is round-3 lead 7's 2×2 plus span head under different names. Do not present it as a new objective; present the ablation of its terms.

## Translation: one cheap addition

§15 already has the "collision" measurement the proposal asks for: 9.4% of edited sentences translate to exactly the faithful English, by family 3.6–12.3%. The implied ceiling is weak. If a collided pair can only be guessed, paired accuracy is capped at 1 − 0.094/2 ≈ 95% (our arithmetic), far above the 0.80–0.81 AUC that translate-then-check reaches. So collisions do not explain most of the translation gap, and the paper should not suggest they do. The gap must come from surviving-but-weakened edits and from checker errors on translated text. The one test worth adding is the recovery experiment: translate with an instruction to keep gender, number and negation explicit (for example "I (female) am ready"), and re-score. If AUC rises, translation loss is the cause; if not, the English checker is. Low priority.

## Corrections to the proposal

- **"MorphEvalHeb uses conventional losses, so add a new objective."** True, but §11 and §27 say the bottleneck is what the training data contains, not the loss. Round 3's 2×2 separates the two; run that before designing a loss.
- **"Translation collisions give an upper bound."** They give a bound of about 95%, which does not bind (above).
- **"Your 525 findings provide a starting point" for the judge matrix.** Not as they stand, because of the selection effect above.
- **Scores and the paper ranking** (9 / 9 / 9 after the extensions) assume success on every experiment and cannot be checked. Treat the order as a guess about potential, not as evidence.
- **Arabic transfer** needs Arabic injection operators, native validation and a new benchmark. It is a second paper, as round 3 concluded.

## Updated order of work

Round 3's order stands. The changes are insertions:

1. **Native human set** (round-3 lead 5). Still first; now with two extra requirements: annotators read some summaries in full (for the judge matrix), and they label grammaticality separately from faithfulness.
2. **Summary-only shortcut audit** (hours; promoted from the post-training report).
3. **MorphDense factorial** (directions 1 + 4): about 300 item sets, short sources, paired accuracy, native validation. One to two weeks including validation.
4. **Judge forced-choice pilot on the 84 verified pairs** (direction 2, option 2).
5. **Single-error training study** (round-3 lead 7) with the two new arms: document-side counterfactuals and the three corruption regimes.
6. **Translation recovery test** (direction 5), if time remains.
7. **Follow-up papers:** full generator × judge matrix; MorphEvalAr.

## On the proposed reframing

The proposed title and thesis shift the paper from "a Hebrew metric" to "a measured blind spot". The measured half is supportable today: one wrong word is missed by every metric tested (§26), the miss is uniform across families (§25), and it is not an aggregation effect (§27). Three cautions:

- "One letter changes the facts" is the paper's existing motivation, and it is true of the errors, but the metric does not detect single-letter errors either. A title built on it invites the question the Limitations already answer with "12%".
- "Shared by summarizers and evaluators" is not shown until the judge matrix runs on judge-independent labels.
- "Mitigated through counterfactual learning" needs the training study to succeed.

A safe intermediate step is to keep the current title and add the MorphDense result as the main analysis, then decide on the reframing when lead 5 and the training study report.

## Results added after this triage (2026-12-20)

The first three experiments were run the same day; full write-ups are in `docs/experiments.md` §28–§30.

- **Summary-only audit (§28).** The shortcut exists. On the Injected part the verifier keeps AUC 0.96 with a wrong article and accepts 99% of faithful summaries against it. On the Natural part it is source-grounded. The Injected AUC therefore measures corruption detection, and document-side counterfactuals move from optional arm to requirement.
- **MorphDense pilot (§29).** Encoding matters for LLM judges, FactCG and SummaC (name 1.00; pronoun or suffix 0.63–0.93), pronoun and suffix are about equally hard, and judges reject faithful claims with broken agreement. MorphEvalHeb cannot be evaluated on short sources.
- **Judge pilot (§30).** Judges share misses four times more often than independence predicts; the self-judging effect is weak (one model of three).

## Sources

Checked for this report (search results and abstracts, not full PDFs; verify before citing):

- [Greenfeld & Tsarfaty, "Beyond Word Boundaries: A Hebrew Coreference Benchmark and an Evaluation Protocol for Morphologically Complex Text" (KibutzR), ACL 2026](https://aclanthology.org/2026.acl-long.488/)
- [Kim, Garg, Peng & Garg, "Correlated Errors in Large Language Models", ICML 2025](https://proceedings.mlr.press/v267/kim25e.html)
- [Yang, Yoon, Kim & Lee, "FIZZ: Factual Inconsistency Detection by Zoom-in Summary and Zoom-out Document", EMNLP 2024](https://aclanthology.org/2024.emnlp-main.3)
- [Ramprasad & Wallace, "Do Automatic Factuality Metrics Measure Factuality? A Critical Evaluation", arXiv 2411.16638](https://arxiv.org/abs/2411.16638)
- VitaminC (Schuster et al., NAACL 2021) and AMRFact (already cited in the paper) are quoted from memory of the papers; the VitaminC link above was not opened in this pass.
