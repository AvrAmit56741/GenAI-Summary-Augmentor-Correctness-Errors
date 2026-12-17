# Mechanisms behind single-morpheme factual errors in morphologically rich languages (Hebrew/Arabic)

Verification legend: **[V-fetched]** = primary page fetched and read in this session; **[V-abstract]** = existence, authors and venue confirmed via search results pointing at arXiv/ACL Anthology abstract pages, but claims are taken from the abstract/search summary, not the full text; **[UNVERIFIED]** = snippet-only or secondary summary, check before citing. Session: about 20 tool calls, 2026-12-17.

## Q1. Latent pivot language: does processing through an English (or Chinese) latent lose Hebrew-specific distinctions (ש-/ו-, gender)?

### Takeaway
There is strong evidence that the middle layers of multilingual LLMs sit in a concept space biased toward the dominant training language. The best interpretability evidence, however, shows that grammatical features such as gender, number and tense are encoded in shared, language-general directions rather than dropped. No primary study shows directly that features unmarked in English are lost in the pivot. The "loss through the English bridge" claim has behavioural support from MT only. So the pivot is a plausible contributor to these errors, not an established mechanism.

### Cited Findings
- Wendler et al. (ACL 2024) studied Llama-2 with single-token-answer prompts. They found three phases ("input space", "concept space", "output space"). Middle layers decode the correct concept but give its English version higher probability than the input-language version. The authors attribute this to an English bias in concept space, not to literal translate-then-restart. [V-abstract] — [ACL Anthology 2024.acl-long.820](https://aclanthology.org/2024.acl-long.820); [arXiv 2402.10588](https://arxiv.org/abs/2402.10588)
- Schut, Gal and Farquhar (2025) argue that LLMs make "key decisions" in a space nearest to English, using the logit lens on French, German, Dutch and Mandarin. Semantically loaded words appear first in English-like form. Steering vectors computed in English work better than vectors computed in the input or output language. [V-abstract] — [arXiv 2502.15603](https://arxiv.org/abs/2502.15603)
- Wu et al., "Semantic Hub Hypothesis" (ICLR 2025): semantically equivalent inputs across languages and modalities converge in intermediate layers. Through the logit lens this space maps to the dominant pretraining language. Interventions in the hub change outputs causally. [V-abstract] — [arXiv 2411.04986](https://arxiv.org/abs/2411.04986)
- Dumas et al. (ACL 2025) used activation patching on Llama-2-7B. The output language is encoded at an earlier layer than the concept. Concept and language can be swapped independently. Patching the cross-language mean representation of a concept improves translation, which they read as evidence for language-agnostic concepts. [V-abstract] — [ACL Anthology 2025.acl-long.1536](https://aclanthology.org/2025.acl-long.1536); [arXiv 2411.08745](https://arxiv.org/abs/2411.08745)
- Brinkmann et al. (NAACL 2025) trained SAEs on Llama-3-8B and Aya-23-8B. Grammatical number, gender and tense are often encoded in feature directions shared across typologically diverse languages. Ablating the multilingual features drops classifier performance to near chance across languages. The features can also steer MT output. [V-abstract] — [ACL Anthology 2025.naacl-long.312](https://aclanthology.org/2025.naacl-long.312); [arXiv 2501.06346](https://arxiv.org/abs/2501.06346). Note: ACL lists "Aya-23-8B", arXiv HTML says "Aya-3-8B".
- Harrasse et al. (arXiv 2511.10840, cross-layer transcoders) report shared pivot-like representations with language-specific decoding in late layers. They say these structures emerge even without English or another dominant language, so the pivot is "an architectural property rather than a consequence of language dominance". [UNVERIFIED, search summary only] — [arXiv 2511.10840](https://arxiv.org/abs/2511.10840)
- Behavioural MT evidence: zero-shot multilingual translation that bridges through English loses gender information when the target language has richer gender inflection than English. [UNVERIFIED, snippet] — [arXiv 2305.16935, "Gender Lost In Translation"](https://arxiv.org/pdf/2305.16935)

### Inferences
- The project's observation of English (DictaLM) and Chinese (Qwen) middle-layer fragments fits Wendler, Schut and Wu: the pivot tracks the dominant pretraining language. Harrasse et al. suggest the pivot is architectural, which fits Qwen pivoting through Chinese.
- Brinkmann et al. undercut a naive "gender is lost in English" story, because gender and number have shared features even in English-dominant models. A more defensible hypothesis is narrower. Distinctions that English expresses lexically or not at all are the ones at risk: ש- relativizer vs ו- conjunction (clause linkage), and fused possessive vs definite article. They may lack a strong shared feature and must be re-derived in the late "output space" phase. That is where a frequency prior can win.
- Experiment: use Brinkmann's released SAEs and code (github jannik-brinkmann/multilingual-features), or train SAEs or linear probes on DictaLM/Qwen. Probe whether the correct value (fem.sg vs pl; ש vs ו; active vs passive binyan) is linearly decodable at middle layers on the error items. If it is decodable mid-stack but lost at the output, the failure is in late decoding (output-space competition). If it is never decodable, the information was not carried through the pivot.
- Experiment: in the style of Dumas et al., patch middle-layer activations from a correct-form context (e.g., an English paraphrase that makes the fact explicit) into the Hebrew run. Check whether the error flips. Also test English-computed steering vectors (Schut) against Hebrew-computed ones for gender or negation.

### Gaps
- I found no paper that directly measures loss of a feature unmarked in English (e.g., Hebrew clause-linkage morphemes) inside the latent pivot. This is open and could be a contribution.
- None of the pivot papers test Hebrew or Arabic. Their languages are mostly European plus Chinese.

## Q2. Tokenization and morphology: does non-morphological BPE drive generation errors?

### Takeaway
Tokenizers fragment Hebrew and Arabic in morphologically incoherent ways. Rarer forms (e.g., feminine) get split into more tokens. But the controlled evidence says that training-data frequency, not token count itself, is the main driver of errors. Large-scale studies find morphological alignment explains little downstream variance. Tokenization cost is therefore best treated as a proxy for, or amplifier of, frequency, not an independent cause.

### Cited Findings
- SPLINTER (Gazit, Shmidman, Shmidman and Pinter, Findings ACL 2025): BPE and UnigramLM assume concatenative morphology. Hebrew and Arabic roots are non-adjacent, so words get split into morphologically incoherent tokens. A reversible pre-tokenization that linearizes templates improves intrinsic and extrinsic measures for Hebrew, Arabic and Malay. The downstream tests use BERT-style Hebrew models, not generative LLMs. [V-abstract] — [ACL Anthology 2025.findings-acl.1151](https://aclanthology.org/2025.findings-acl.1151); [arXiv 2503.14433](https://arxiv.org/abs/2503.14433)
- Iluz, Limisiewicz, Stanovsky and Mareček (arXiv 2309.12491; the search tool rendered the first author as "Eluz"; check the spelling) studied EN→Hebrew, German and Spanish MT. Female and anti-stereotypical forms are split into more tokens. Token count appears to predict accuracy, but token count and accuracy are conditionally independent once training-corpus word frequency is controlled. Data imbalance has a greater impact than subword splitting. Fine-tuning only the embedding layer narrows the female/male accuracy gap. [V-abstract] — [arXiv 2309.12491](https://arxiv.org/abs/2309.12491)
- Petrov et al. (NeurIPS 2023) evaluated 17 tokenizers. The same content can take up to 15x more tokens across languages. They define the "tokenization premium" as the ratio of encoded lengths. [V-abstract] — [NeurIPS 2023 proceedings](https://proceedings.neurips.cc/paper_files/paper/2023/hash/74bb24dca8334adce292883b4b651eda-Abstract.html); [arXiv 2305.15425](https://arxiv.org/abs/2305.15425)
- Arnett, Hudspeth and O'Connor (ICML 2025 TokShop, MorphScore expanded to 70 languages) found that morphological alignment explains little variance in model performance. The correlation is small and negative. [UNVERIFIED, search summary] — [arXiv 2507.06378](https://arxiv.org/abs/2507.06378)
- Vemula et al. (Telugu, Hindi, English) found moderate positive correlations of alignment with syntactic tasks (POS, NER, parsing). The algorithm (BPE vs Unigram) mattered more than alignment. [UNVERIFIED, search summary] — [arXiv 2508.08424](https://arxiv.org/abs/2508.08424)
- DictaLM 2.0 (Shmidman et al., 2024) is Mistral-7B extended with 1,000 Hebrew tokens. Tokens per word fell from 5.78 to 2.76 (model card). Training used embedding distillation, then LM-head calibration, then continued pretraining on more than 190B tokens split 50/50 Hebrew/English. [V-abstract] — [arXiv 2407.07080](https://arxiv.org/abs/2407.07080); [HF model card](https://huggingface.co/dicta-il/dictalm2.0)

### Inferences
- Iluz et al. give the cleanest template for the project's "tokenization makes the correct form costlier" finding. Regress per-item error (or log-prob margin) on both the token-count difference and the corpus-frequency difference of the correct vs wrong form. If token count loses significance once frequency is included, report tokenization as a proxy.
- DictaLM's 1,000-token extension added whole frequent words or affixed forms. That plausibly makes frequent forms single tokens and leaves rarer inflections (fem.sg, construct state, passive binyanim) fragmented, which widens the cost gap. This can be tested directly with the existing tokenizer-probe script.
- Experiment: a counterfactual "token-cost equalization" test. Score the minimal pair with the correct form forced to an alternate segmentation, or compare models with different Hebrew tokenizers (Qwen vs DictaLM 2.0 vs DictaLM-3.0). The aim is to separate the cost of multi-token sequences from lexical prior.

### Gaps
- Bostrom & Durrett (2020, "BPE is suboptimal for LM pretraining") was not re-verified in this session.
- I found no study that links tokenization to generation errors (as opposed to classification or MT accuracy) in Hebrew LLMs specifically.

## Q3. Agreement mechanisms, circuits, default masculine and attraction

### Takeaway
Agreement is implemented by compact circuits that are largely shared across languages. In Gemma, one attention head writes a subject-number direction and late MLP neurons read it. Those circuits are subject to frequency priors and to interference from distractor nouns. The masculine and plural defaults that cause errors like "she immigrated" → "they immigrated" fit frequency-driven priors documented in BERT and in MT gender-bias work.

### Cited Findings
- Ferrando and Costa-jussà (Findings EMNLP 2024) studied Gemma 2B on English and Spanish. The subject-verb agreement circuits are highly similar. One attention head writes a "subject number" signal to the residual stream and a few final-MLP neurons read it. The direction is language-independent: patching the English direction flips Spanish verb number. [V-abstract] — [ACL Anthology 2024.findings-emnlp.591](https://aclanthology.org/2024.findings-emnlp.591/); [arXiv 2410.06496](https://arxiv.org/abs/2410.06496)
- Gidi et al., "Shared Circuits for Shared Grammar" (arXiv Aug 2026; accepted to COLM 2026 per the arXiv page), cover 29 languages and 5 model families. Languages with overt person/number inflection share more agreement circuitry. Many heads show similar attention patterns across languages. The abstract covers person/number only, not gender, and does not say whether Hebrew or Arabic are among the 29. [V-fetched] — [arXiv 2608.18545](https://arxiv.org/abs/2608.18545)
- Brinkmann et al. (see Q1): gender and number have shared multilingual SAE features that work for steering. [V-abstract] — [arXiv 2501.06346](https://arxiv.org/abs/2501.06346)
- Wei, Garrette, Linzen and Pavlick (EMNLP 2021) used BERT on subject-verb agreement. Predictions are shaped by a verb form's absolute frequency and its frequency relative to the alternate inflection. The model applies the rule but struggles to override strong frequency priors for infrequent verbs. Google's blog says about 100 exposures are needed for reliable rule use. [V-abstract] — [ACL Anthology 2021.emnlp-main.72](https://aclanthology.org/2021.emnlp-main.72); [Google Research blog](https://research.google/blog/evaluating-syntactic-abilities-of-language-models/)
- Arehalli and Linzen (CogSci 2020): LSTM LMs reproduced the human agreement-attraction pattern in 3 of 6 psycholinguistic experiments. [V-abstract] — [CogSci 2020](https://www.cognitivesciencesociety.org/cogsci20/papers/0069). Follow-up in Open Mind 2024: [PMC11093404](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11093404/) (results not read in detail).
- Masculine default: Manna et al. (arXiv 2603.17952, 2026) define a "Prior Bias" for the gender a decoder-only LLM produces when no cue is present. They report that post-training reduces masculine prior bias. [UNVERIFIED, search summary] — [arXiv 2603.17952](https://arxiv.org/abs/2603.17952). Kappl et al. (GeBNLP 2026, DEval-MT) include Hebrew as one of 7 target languages. [UNVERIFIED] — [ACL Anthology 2026.gebnlp-1.13](https://aclanthology.org/2026.gebnlp-1.13.pdf)
- CLAMS (cross-lingual agreement minimal pairs) is reported to include Hebrew. [UNVERIFIED, search snippet; not fetched]

### Inferences
- "Fem.sg → plural" and "his character" errors may be number/gender-direction failures at the head→MLP read-out. Ferrando's single-direction finding makes this testable. Compute the number (and gender) direction from Hebrew minimal pairs (diff-of-means at the head output), then check whether its projection on the error items is weak or flipped. Also check whether adding the direction fixes the error.
- Manna et al. report that post-training reduces masculine prior. The project finds base models already prefer many of the errors. Together these predict that gender errors should be at least as frequent in base models. A small replication on the project's gender items would be cheap.
- Attraction: a distractor noun with the wrong gender or number between subject and verb (common in news syntax) is a candidate per-item cause. Code each error item for the presence of an attractor and compare margins.

### Gaps
- I found no circuit-level study of Hebrew or Arabic gender agreement.
- I could not confirm Hebrew coverage in MultiBLiMP 1.0 (TACL 2026; 101 languages, 128k pairs; [arXiv 2504.02768](https://arxiv.org/abs/2504.02768)). Check the HF dataset jumelet/multiblimp for "heb".
- Arehalli and Linzen (2024) results not read.

## Q4. Negation and hedge loss; frequency effects

### Takeaway
Dropping hedges is a documented, dominant distortion in LLM summarization. Omission is the most common form, and surviving claims shift toward more certainty. Negation insensitivity is long-documented for LMs and may scale inversely with model size. Both point to a "default to the assertive, positive, frequent form" prior. That matches the project's finding that base models already prefer these errors.

### Cited Findings
- Nnamdi et al., "Epistemic Erosion" (AACL 2026), define epistemic erosion as any change in source certainty, with six types: escalation, attenuation, omission, fabrication, scope shift and severity warp. Omission is 66% of detected distortions. Surviving claims become more certain. Scale and medical adaptation give no consistent improvement. Seven prompting strategies give at most modest gains. ROUGE-L and BERTScore correlate with the metric at only |r|≈0.1. [V-fetched] — [ACL Anthology 2026.aacl-long.223](https://aclanthology.org/2026.aacl-long.223/)
- ACL 2026, "Narrative License and Model Sycophancy" (6 models, 100 social-science papers): basic summarization prompts make summaries more assertive than the abstracts, and guardrail prompts reduce this. [UNVERIFIED, snippet] — [ACL Anthology 2026.acl-long.746](https://aclanthology.org/2026.acl-long.746.pdf)
- Summarizing Japanese medical transcripts removed conversational hedges more than it added formal ones. [UNVERIFIED, snippet] — [arXiv 2609.30882](https://arxiv.org/pdf/2609.30882)
- Truong et al. (*SEM 2023) evaluated GPT-neo, GPT-3 and InstructGPT on negation benchmarks. They report insensitivity to negation, failure to capture its lexical semantics, and failure to reason under negation. A secondary source says the scaling is flat or inverse and only instruction tuning helps. [V-abstract for existence; findings UNVERIFIED, from a secondary summary] — [ACL Anthology 2023.starsem-1.10](https://aclanthology.org/2023.starsem-1.10)
- Frequency priors resist override (Wei et al. 2021, see Q3), and data imbalance beats tokenization (Iluz et al., see Q2).

### Inferences
- Hedge-dropping ("it was reported that") and לא-dropping are best framed as one class: dropping a scope operator. Both remove a token whose presence reverses or weakens the claim. The project could cite Epistemic Erosion's omission statistic as cross-lingual precedent.
- Experiment: for negation items, measure attention from the generated predicate back to the source לא (or its absence) and compare the logit margin with and without the source negation. This separates "ignored the source" from "prior overrode it".

### Gaps
- I found no Hebrew- or Arabic-specific study of negation or hedge loss in summarization.
- I found no direct study of construct state (smichut) or feminine singular frequency effects in LLM generation. The Wei et al. and Iluz et al. results are indirect support.

## Q5. Hebrew- and Arabic-specific LLM generation and interpretability studies

### Takeaway
Hebrew work is mostly on models and tokenizers (DictaLM, SPLINTER). Arabic has emerging hallucination and morphological-generation benchmarks. I found no Hebrew or Arabic interpretability study of factual errors at the morpheme level, so the project appears to fill a gap.

### Cited Findings
- DictaLM 2.0 technical report (see Q2). [V-abstract] — [arXiv 2407.07080](https://arxiv.org/abs/2407.07080)
- SPLINTER (Dicta and Pinter, see Q2). [V-abstract] — [arXiv 2503.14433](https://arxiv.org/abs/2503.14433)
- AraHalluEval (Alansari and Luqman, ArabicNLP 2025) covers Arabic generative QA and summarization with 12 hallucination indicators. Factual hallucinations outnumber faithfulness errors. The Arabic-pretrained Allam hallucinates less than multilingual models. [UNVERIFIED, search summary] — [arXiv 2509.04656](https://arxiv.org/abs/2509.04656); [ACL Anthology 2025.arabicnlp-main.12](https://aclanthology.org/2025.arabicnlp-main.12) (the link between this anthology ID and AraHalluEval is not confirmed)
- LREC-COLING 2024: an Arabic study of ChatGPT and GPT-4 factuality and linguistic errors found about 25% of generated sentences factually incorrect. [UNVERIFIED, snippet] — [ACL Anthology 2024.lrec-main.705](https://aclanthology.org/2024.lrec-main.705.pdf)
- YallaMorph (arXiv 2609.10153) is a benchmark of Arabic morphological generation by LLMs, with errors broken down by feature group. [UNVERIFIED, snippet] — [arXiv 2609.10153](https://arxiv.org/pdf/2609.10153)

### Inferences
- The Allam result, if it holds, fits the frequency/data-share story: language-specific pretraining reduces errors. For Hebrew, compare DictaLM against a same-base multilingual model on the error items.

### Gaps
- HeQ, Hebrew LLM leaderboards and MultiBLiMP Hebrew scores were not checked in this session (tool budget).
- I found no root-confusion study (similar-sounding triliteral roots) for LLMs. SPLINTER's motivation (non-adjacent roots) is the closest related work.
