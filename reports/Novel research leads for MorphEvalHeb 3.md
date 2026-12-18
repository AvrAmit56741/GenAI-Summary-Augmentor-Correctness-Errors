# Measure the real gap before closing it

MorphEvalHeb's remaining novelty no longer lies in new baselines or more appendices. Those are mostly done: the HEntailment and HebNLI baselines, the zero-shot GPT-5.4-mini judge, the verifier-internals appendix, per-family attribution and the post-training audit are all in the paper. What remains is to turn the paper's two admitted weaknesses into measured, typed findings and then into a fix. The two weaknesses are **12% [8, 19] recall on summaries with exactly one wrong word** and **9.1% recall on 265 real errors**. The best novelty per hour comes from four steps. First, re-analyze data already on disk: a per-family synthetic-to-real gap table, a single-edit-plus-benign-rewrite "MorphBUMP" table that adds the missing LLM judge, Value Zeroing (94.7% top-1 localization, already run), and the root-cause battery with fair controls. Second, build a small native-speaker real-error set, the paper's largest exposure under ARR's rules on LLM evaluators and synthetic data. Third, use the battery's strongest signal, the **prior-versus-context contrast Δ (median −0.60 for errors vs +1.45 for controls, p = 2.8e-6)**, as a white-box Hebrew error detector fused with the verifier. Fourth, run one training study of the single-error fix, with real errors as the only test that counts. Our searches found no automatic, morphology-typed summary-factuality metric for any Semitic language. That absence claim survives, but it must be worded as "to our knowledge". "First minimal-pair benchmark", "first synthetic-negative checker" and "first low-resource faithfulness evaluation" are all taken.

## What is done, and what the paper still cannot claim

The paper (`paper/overleaf/latex/acl_latex.tex`) already contains most of the "current paper" items that the two earlier reports recommended. Table 1 now has **HEntailment (AUC 0.546) and HebNLI (0.556)** on the same NeoDictaBERT backbone, plus the **GPT-5.4-mini zero-shot judge (0.895)**, Jev (0.963) and FineSurE. The appendices cover translation erasure (19–27% of injected negations lost), robustness to faithful rewrites (the benign-edit control), per-family gradient×input attribution, family-logit attribution on the multilabel detector, a "What does the verifier use internally?" appendix, a representation-geometry pilot, a current-model check, and the **post-training audit on 84 verified real errors**. That audit found that base models already prefer 26–35 of the errors and that only Hebrew pretraining moves the margins (p = 0.021 uncorrected). The internals appendix covers probing, rank-1 erasure (0.93 → 0.45) with a random-direction control, and patching. The experiment log adds a lexical label-fidelity audit (84.8% on 6 families, §16) and an inference-time token-max probe that did not significantly fix single errors (AUC +0.04 [−0.00, +0.08], §21) (`docs/experiments.md`). None of these should be re-proposed.

Three results exist in the repository but not in the paper, and they are the cheapest novelty available. **Value Zeroing localizes the injected edit at 94.7% top-1 (AUC 0.824), against 73.1% for the published gradient×input method**, on the same n = 171 sample (`docs/experiments.md` §12j). The **root-cause battery v2 on DictaLM-2.0** (34 analyzed errors, 62 controls) finds that the article pushes the model toward the wrong form in 59% of errors versus 15% of controls. The prior favours the wrong form in 68% versus 42%. Only 15% of errors are near-ties, versus 24% of controls (`docs/research_leads/causal_tracing_pilot/battery/RESULTS_v2_dictalm2.md`). Finally, the single-edit test was never run with the GPT-5.4-mini judge, because Bedrock credentials had expired at the time (§21).

Four gaps define the remaining work. There are **no human faithfulness labels** anywhere; the 265 real errors were found by Gemini. The single-error weakness is diagnosed but unfixed. The battery's article-effect comparison is **biased in favour of the effect**, because its controls were words copied from the article. And the internals appendix rests on **one checkpoint, one seed and rank-1 erasure**. Two stale lines also need fixing in the same pass. The Limitations still say "a single LLM-judge model (GPT-4o-mini)", although GPT-5.4-mini is now in Table 1. And the intro's ROUGE/BERTScore example carries an unresolved CHECK comment.

## The field has made the real-error gap respectable, if it is typed

The 9.1% figure reads as a project failure only if it stands alone. The literature shows that corruption-trained checkers collapse on real errors as a rule. Goyal and Durrett found that detectors trained on synthetic corruptions scored "consistently over 90%" on held-out synthetic data but **50.9–54.2 balanced accuracy on human-labeled XSum errors**. Their synthetic validation scores also failed to track real-error performance when picking checkpoints ([Goyal & Durrett, NAACL 2021](https://aclanthology.org/2021.naacl-main.114.pdf)). On FaithBench, built from summaries by 10 modern LLMs, the best detector reached only **58% balanced accuracy** ([FaithBench](https://arxiv.org/pdf/2410.13210)). Representation-based detectors also fail out of distribution, partly because they exploit dataset artifacts ([arXiv 2509.19372](https://arxiv.org/pdf/2509.19372)).

The same holds for single edits. In SummEdits, balanced accuracy rises from **59.2% with one edit type to 74.1% with four**, and specialized detectors sit near chance on minimal edits (SummaC 58.8%) ([SummEdits](https://arxiv.org/html/2305.14540)). SummExecEdit restricts each edit to one substring and finds **AlignScore at 57.4% and MiniCheck at 60.0%** ([SummExecEdit](https://arxiv.org/html/2412.13378)). Ramprasad and Wallace show that several metrics react more to benign, fact-preserving edits than to real factual corrections ([arXiv 2411.16638](https://arxiv.org/abs/2411.16638)). Gharsallah et al. find that pipeline metrics track graded corruption better than LLM judges do ([arXiv 2609.15561](https://arxiv.org/abs/2609.15561)).

All of this is English and untyped. **No 2025–2026 study was found that reports the synthetic-to-real gap broken down by error family, or single-edit sensitivity broken down by grammatical feature, in any language.** That is the opening. MorphEvalHeb can report, for each of its families, three numbers: injected recall, real-error recall, and one-wrong-word recall, with benign-rewrite false alarms alongside. That makes the weakness a typed measurement rather than a confession. Present families side by side and unordered: all families are treated as equally severe, so the table must not imply a ranking.

The Semitic neighbourhood also shapes the claim. AraHalluEval evaluates 12 LLMs on Arabic summarization with 12 human-annotated indicators. It counts grammar errors only when they cause misunderstanding, has no morphology or gender indicator, and reports no inter-annotator agreement ([arXiv 2509.04656](https://arxiv.org/html/2509.04656v2)). Halluscoring 2026, the first Arabic hallucination shared task, covers **QA only** ([arXiv 2609.38355](https://arxiv.org/abs/2609.38355)). ParaWeave builds low-resource summarization faithfulness benchmarks with native-speaker-validated judges, but it is not morphology-typed and trains no metric; its language list is unverified ([arXiv 2611.35264](https://arxiv.org/abs/2611.35264)). Cite all three. Together they turn "first Semitic factuality evaluation" (false) into "first **automatic, trained, morphology-typed** summary verifier for a Semitic language" (defensible). Morphological minimal-pair suites such as TurBLiMP and IMPACT test grammaticality, not faithfulness ([TurBLiMP](https://arxiv.org/html/2506.13487v2); [IMPACT](https://arxiv.org/abs/2506.23929v1)).

## Ranked leads: novelty gained per unit of effort

The table ranks the open leads; done work is excluded. "Effort" assumes the project's MPS laptop and one RTX 6000 Ada. Novelty is judged against the 2025–2026 literature above. The "Claim it supports" column gives the strongest sentence each lead would allow if it succeeds.

| Rank | Lead | Effort | Novelty | What it needs | Claim it supports |
|---|---|---|---|---|---|
| 1 | **Typed synthetic-to-real gap table**: per family, injected vs real (265) recall with Wilson CIs | Hours, no new compute | High (no per-family gap reported anywhere) | Family tags on the 265 real errors (already in the catalog) | "The gap is concentrated in families X, Y; families A, B transfer" |
| 2 | **MorphBUMP table**: one-wrong-word recall at 5% FPR and benign-rewrite false alarms, per family, for MorphEvalHeb, the GPT-5.4-mini judge, Jev, HEntailment, FactCG; plus a graded 1→2→4→8 error curve | 1–3 days; small API cost | High (first typed single-edit study in an MRL) | Score the 63 unscored items; run the zero-shot judge on all 203 | "No metric, including an LLM judge, detects one morphological error; detection is monotone in error count" (or a surprise if the judge succeeds) |
| 3 | **Value Zeroing into the paper**, plus a real-error check | 1 day (run on real errors) | Moderate (method known, first on a Hebrew verifier) | Existing script `exp_value_zeroing.py` | "Ablation-based attribution localizes the edit 94.7% of the time, where gradient methods are limited by the RMSNorm/CLS architecture" |
| 4 | **Battery with fair controls**, plus a second model | 1–2 days of MPS compute, plus locate/verify for Qwen3-14B | High (no Hebrew error-origin study) | `controls_fair.py` already scaffolded | "Hebrew summary errors are context-induced more than context-ignored" |
| 5 | **Native human real-error set** (~250 real errors + ~150 jury-cleared sentences, 2 annotators) | 1–2 weeks of annotator time | Moderate novelty, highest acceptance value | Annotators; 3-LLM jury pre-screen | "First human-validated Hebrew summary-faithfulness labels; all metrics reach ≤X% on them" |
| 6 | **Prior–context Δ white-box detector**, fused with the verifier | Hours to a day on MPS | High (no token-level morphological-error detector found) | Lead 4's runs; all DictaLM-2.0 summaries | "A no-article forward pass flags Hebrew morphological errors reference-free; fusion lifts real-error AUROC" |
| 7 | **Single-error training study**: 2×2 {fixed ρ = 0.9, mixed ρ} × {CE, CE + margin}, plus a span head and verifier-in-the-loop hard single-edit mining | ~1 GPU-day per arm, 3 seeds | Moderate to high (no single-edit-recall training result found) | Single-edit variants per training summary | "Single-error recall rises from 12% to X% at unchanged AUC; the data distribution, not the loss, explains it" (or the reverse) |
| 8 | **Natural hard negatives**: generator near-alternatives and cross-sentence copies, as arms of lead 7 | Cheap once lead 6 runs | High (no source uses generator top-k alternatives as checker negatives) | Lead 6 logits; `dictabert-joint` POS filter | "Errors a generator almost made, or copied from the wrong sentence, transfer to real errors better than rule injections" |
| 9 | **Rigor package for internals**: shuffled-label erasure control, LEACE, 3 seeds, deletion-faithfulness check | 2–3 days | Low novelty, defensive | Existing scripts | Upgrades "one shared direction" to a seed- and placebo-robust claim |
| 10 | **TrueTeacher-He**: LLM-jury-labeled real Hebrew summaries in training | 1–2 weeks | Moderate (replication, but first in an MRL) | Lead 5 for checkpoint selection | "Real summaries with jury labels lift real-error recall from 9.1% to X%" |

Leads 1–4 cost under a week together and need no new data. Lead 5 is the only acceptance-critical item that is slow, so it should start immediately and in parallel. Leads 6–8 are the genuinely new science. Leads 9–10 are defensive or follow-up work.

### Why the cheap re-analyses rank first

**Lead 1** costs nothing because the per-family tags already exist in the catalog and in the injected benchmark. It is novel because every published gap measurement is pooled. With n = 265, a 9.1% recall has a 95% CI of about ±3.5 points (our calculation). Per-family cells will be small, so report counts and intervals, not a ranking.

**Lead 2** fills the hole that most weakens the single-error limitation as written. The Limitations already report FactCG at 6%, SummaC-ZS at 6% and Jev at 15%, but **the strongest literature-style baseline, the GPT-5.4-mini judge, is missing**. SummEdits reports GPT-4 at 82.4% on minimal edits, against near-chance for specialized detectors ([SummEdits](https://arxiv.org/html/2305.14540)). An LLM judge could therefore succeed where every encoder fails. If it does, the paper gains an honest, important result ("judges catch single errors that trained checkers miss"). If it fails, the "no metric does better" sentence becomes airtight. The faithful-rewrite control already exists (§13), and it is exactly the benign-edit axis of Ramprasad and Wallace, so cite it as such. The graded 1→k curve was listed as open item (b) in §21 and follows the Gharsallah et al. design.

**Lead 3** is already run. Its caveats are that it is single-token only and synthetic only. Running it on the real errors where gradient×input regressed (§12d) tells whether it survives the real-data shift. Present it as an attribution result, not a new method: Value Zeroing is published (Mohebbi et al., EACL 2023, as cited in `docs/experiments.md` §12j; confirm the Anthology ID before citing).

**Lead 4** matters because the battery's headline comparison is biased by construction: the controls were words the model copied from the article. The pre-registered fair control is words the model got right where the article also contains a competing form. That run is scaffolded (`controls_fair.py`), so it is the cheapest route to a claim reviewers will accept. A second model needs the locate-and-verify process first, since about 42% of DictaLM's catalog findings were not errors.

## The battery's Δ signal is the most original new lead

Near-tie and entropy detectors are the wrong tool here. The battery shows that errors are *less* often near-ties than controls (15% vs 24%), so a margin detector would mostly fire on harmless alternatives. The signal that separates errors is **Δ = d_full − d_noart**: how much the article itself moves the model toward the produced form. Computing it costs one extra forward pass with the article removed. That is the same contrast context-aware decoding uses, and it maps onto the "competition of mechanisms" literature on factual recall versus in-context information ([Ortu et al., ACL 2024](https://aclanthology.org/2024.acl-long.458/)).

The closest detectors are Lookback Lens and ReDeEP. Lookback Lens uses attention ratios to context versus new tokens and reaches **91.2 AUROC in-domain** on LLaMA-2-7B. Hidden-state probes collapse on transfer (57.7 vs 66.1 for Lookback Lens) ([arXiv 2407.07071](https://arxiv.org/html/2407.07071v2)). ReDeEP separates copying heads from knowledge FFNs for RAG ([ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/file/7daf60e805e596c3bd1e843e72ea5560-Paper-Conference.pdf)). Neither targets token-level morphological errors, and English-trained internal detectors transfer poorly across languages ([arXiv 2601.16766](https://arxiv.org/pdf/2601.16766), snippet-level).

The design follows directly from the battery code:

- **Features.** For every content token in all DictaLM-2.0 summaries, compute d_full, d_noart, Δ, entropy and Lookback-style attention ratios.
- **Labels.** The 34 analyzed errors are the positives; report the 12 SUSPECT items apart.
- **Comparison.** Compare Δ alone, entropy, margin, a retrained Lookback Lens, a SAPLMA-style probe and the verifier's word attribution, using leave-one-article-out cross-validation.
- **Fusion.** Fuse generator and verifier signals with logistic regression.

The risks are serious. The positive class is tiny, so report precision@k and bootstrap CIs. And because the battery helped select Δ, it **must be validated on held-out items or a second model** before any AUROC is claimed. A cheap side result is to correlate the verifier's shared-direction score with the generator's |Δ| on the same real errors. A significant link would show that generator and verifier share a frequency prior over Hebrew forms. No paper connecting the two sides was found.

Δ also yields **natural hard negatives** (lead 8). At positions where the prior favours another inflection of the same lemma, splice in the generator's runner-up form. And where the battery finds a C3b "carrier", swap in a POS-compatible word from a different article sentence. The battery found 7 of 34 errors copied this way. The second recipe is the Hebrew analogue of MiniCheck's D2C negatives, which keep every token source-supported, so lexical overlap cannot give the label away. Removing MiniCheck's synthetic sets cut LLM-AggreFact balanced accuracy from **74.7 to 59.9** ([MiniCheck](https://arxiv.org/html/2404.10774)). Both recipes slot into lead 7 as extra data arms.

## One training study, judged only on real errors

The token-max probe failed at inference time (§21), so the single-error fix must be learned. Lead 7 tests two candidate causes: what the training data contains and what the loss rewards. The data side is the corruption rate. Training negatives use m = max(1, ⌊0.9T⌋) edits, a median of seven families, so cross-entropy is satisfied by flagging multi-error summaries. A mixed ρ distribution (for example P(m=1) = 0.4) puts single-edit negatives into training without dropping multi-error ones. The loss side is a within-pair margin on (faithful, one-edit) pairs.

The 2×2 design separates the two causes. Adding a token-level span head with a noisy-OR objective gives the DAE-Weak recipe on a Hebrew encoder. In Goyal and Durrett's experiments, that localizing objective beat sentence-level training on real errors (**70.9 vs 65.6**), and arc-level labels reached **78.7** ([Goyal & Durrett](https://aclanthology.org/2021.naacl-main.114.pdf)). Gold spans come free from the injector. Hard single-edit mining is the third ingredient. Enumerate the single-edit variants of each training summary and keep those the current verifier calls faithful, the same filtering MiniCheck and FactCG use ([FactCG](https://arxiv.org/html/2501.17144)).

Three guard rails decide whether the result is publishable:

- **Select checkpoints on real errors only.** Synthetic validation misleads checkpoint choice (Goyal & Durrett). This is why lead 5 should exist first.
- **Report Injected AUC alongside.** Single-error gains must not be bought with overall accuracy.
- **Re-run the internals appendix's erasure and patching after training.** The diagnosis says the verifier encodes the edit but does not use it. A before-and-after figure showing the edit now moving the decision joins mechanism and fix in one result.

No published training result was found that measures single-edit recall at a fixed FPR before and after the change. A null result is therefore still informative. It would strengthen the "encoded but not used" reading and point to natural negatives as the next step.

The human set (lead 5) follows the SummEdits recipe. An LLM proposes and trained annotators verify. That design reached **κ = 0.82 for about USD 3,000 across 6,348 samples** ([SummEdits](https://arxiv.org/html/2305.14540)). HalluVerse-M3 reached **κ = 0.76–0.79** with two native annotators per language on Arabic and Turkish ([arXiv 2602.06920](https://arxiv.org/html/2602.06920v1)). Use binary or span labels, not Likert scales: Basque summary annotation reached only **α = 0.44 for consistency** ([arXiv 2503.17039](https://arxiv.org/html/2503.17039v2)). The jury-cleared faithful sentences matter as much as the errors, because the paper has no false-alarm rate on real text. ARR reviewers are explicitly told to check whether LLM evaluators are validated and to weigh purely synthetic evaluations critically. The same guidelines protect single-language, non-English papers from "too niche" objections ([ARR reviewer guidelines](https://aclrollingreview.org/reviewerguidelines)). Spend effort on human validation, not on adding English or Arabic experiments.

## Run plan and the claims to keep off the page

**Week 1 (re-analysis, no training):**
- Leads 1–3.
- Fix the stale GPT-4o-mini Limitations line and the intro CHECK.
- Add the AraHalluEval, Halluscoring, ParaWeave, FaithBench, SummEdits, SummExecEdit and Ramprasad & Wallace citations.
- Launch the jury pre-screen and the annotator guidelines for lead 5.

**Week 2:**
- Lead 4 (fair controls), then lead 6 on DictaLM-2.0.
- Begin locate-and-verify on the Qwen3-14B findings, for the held-out-model test.
- Lead 9's shuffled-label and seed controls can run on the GPU in parallel.

**Weeks 3–4:**
- Lead 7, plus lead 8's arms, on the RTX 6000 Ada.
- Pick checkpoints on the human dev split as soon as lead 5 delivers it.

**Follow-up papers, not this one:**
- Lead 10 (TrueTeacher-He).
- MorphEvalAr: XL-Sum Arabic with native validation and a translation-erasure replication. Only about 45% of XL-Sum Arabic references were judged entailed by their articles ([mFACE](https://arxiv.org/html/2212.10622v2)), so filter first.
- Morphology-aware HeSum filtering, mFACE-style.
- A numeral gender-polarity family, with value-preserving flips as a false-alarm control.
- Localized one-word repair, guided by Δ and verifier attribution.
- A Hebrew gender-agreement mechanism study. Gidi et al. exclude Hebrew, Arabic and gender ([arXiv 2608.18545](https://arxiv.org/html/2608.18545)).

Several claims must stay out of the paper:

- **"First minimal-pair factuality benchmark."** BUMP exists ([arXiv 2212.09955](https://arxiv.org/pdf/2212.09955)).
- **"First synthetic-negative checker."** FactCC through FactCG precede it.
- **"First low-resource summary-faithfulness evaluation."** ParaWeave and AraHalluEval precede it.
- **"Small checkers beat LLM judges" as a general claim.** That is MiniCheck's claim, and the single-edit result may contradict it here.
- **"Errors are context-induced"**, until the fair-control run and a second model confirm it.
- **Any Δ AUROC on the items used to discover Δ.**
- **"Circuit" language**, without completeness and minimality evidence ([MIB](https://arxiv.org/abs/2504.13151v1)).
- **Severity weights, or per-family results presented as a ranking.**
- **Single-error sensitivity from the 93% single-family figure.** Those negatives still contain several edited sentences, as the Limitations already state.

Several 2026 numbers above come from abstracts or snippets: FaithJudge, ParaWeave's language coverage, and the cross-lingual transfer study. Verify each against its PDF before citing.

## Conclusion

Round one looked for new methods. Round two showed that the methods were known and that the targets were open. This round finds that the targets are now partly measured. What is left is the gap between synthetic and real, single and multiple, and encoded and used. Each of these is a weakness the paper already admits. Each becomes a contribution once it is typed by morphological family and tested on real errors. The battery adds something the earlier rounds lacked: evidence from the generator side that Hebrew errors are often pushed by the article and pulled by the model's prior, not produced by ignoring the source. That links the metric to its error origin in a way no faithfulness paper has done.

The practical consequence is an ordering constraint. The human real-error set is not one lead among many. Without it, every fix can only be judged on synthetic data, which this literature shows is the wrong yardstick. Start it on day one. Run the cheap typed re-analyses while it builds. Treat the single-error training study as the result that decides whether MorphEvalHeb becomes a usable verifier or a well-documented negative finding; either outcome is publishable.
