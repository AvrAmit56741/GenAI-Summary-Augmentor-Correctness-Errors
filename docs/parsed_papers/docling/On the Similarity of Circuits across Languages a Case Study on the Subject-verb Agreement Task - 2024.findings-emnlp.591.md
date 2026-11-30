## On the Similarity of Circuits across Languages: a Case Study on the Subject-verb Agreement Task

## Javier Ferrando, Marta R. Costa-jussà

Universitat Politècnica de Catalunya; FAIR, Meta. Findings of the Association for Computational Linguistics: EMNLP 2024, pages 10115–10125. Anthology ID: 2024.findings-emnlp.591.

## Abstract

The paper studies the circuits implemented by **Gemma 2B** for solving the subject-verb agreement (SVA) task across **two languages, English and Spanish**. It finds both circuits are highly consistent, mainly driven by a particular attention head writing a "subject number" signal to the last residual stream, which is read by a small set of neurons in the final MLPs. This subject-number signal is represented as a direction in residual-stream space and is language-independent. The authors demonstrate this direction has a causal effect on model predictions, flipping the Spanish predicted verb number by intervening with the direction found in English.

## 1 Introduction

Mechanistic interpretability (MI) aims to reverse-engineer algorithms implemented by language models, with circuit analysis locating subsets of components responsible for a behavior. Prior circuit work (indirect object identification in GPT-2 small, Python docstring circuits, arithmetic reasoning, greater-than comparison, factual-recall dissection) has stayed within single tasks/models, leaving open whether circuits transfer across settings — e.g., whether different models learn similar circuits for the same task, or whether a single model finds different solutions for the same task in two languages. This paper studies the latter question via the SVA task (Linzen et al. 2016; Goldberg 2019), examining the main components in Gemma 2B responsible for SVA in both English and Spanish.

## 2 Experimental Setup

**Model**: Gemma 2B (Gemma Team et al., 2024) — the only model tested. Chosen specifically because its large vocabulary (256k tokens) gives it a large set of non-English words with their own reserved single token, which is useful for activation patching in a multilingual setting.

**English dataset**: the SVA dataset from Arora et al. (2024) (`aryaman/causalgym`, subset `agr_sv_num_subj-relc`), built on SyntaxGym (Gauthier et al., 2020). It consists of contrastive pairs differing only in subject number, which agrees with the verb-form continuation, giving natural clean/corrupted pairs, e.g.:
- Clean: "The executive that embarrassed the manager has" (singular)
- Corrupted: "The executives that embarrassed the manager have" (plural)

**Spanish dataset**: built by the authors in the same style — first prompting GPT-4 to generate verbs and nouns, removing multi-subword-tokenized words, then constructing analogous contrastive examples, e.g.:
- Clean: "El ingeniero que ayudó al cantante era" (singular)
- Corrupted: "Los ingenieros que ayudaron al cantante eran" (plural)

The verbs used in both datasets are present/past-tense forms of "to be" and "to have" — i.e., this is purely a **number**-agreement task; gender agreement is never addressed anywhere in the paper.

## 3 Methods

Three standard circuit-analysis techniques, all applied via the clean/corrupted contrastive-pair design above:

- **Direct Logit Attribution (DLA)**: every component adds a vector f_c(x) to the residual stream; since the residual stream is linear, a component's direct effect on the logits is found by projecting its output onto the unembedding matrix. Direct Logit Difference Attribution (DLDA) is computed as the difference between the logit attribution for the "good" verb form vs. the "bad" one: DLDA_c = f_c(x̃)·W_U[:,g] − f_c(x̃)·W_U[:,b].
- **Activation Patching**: treating the transformer as a causal DAG (nodes = components, edges = representations), the model is run on the corrupted input while a node/residual-stream state is forced ("do-operator") to its value from the clean run (denoising patching). The patching metric m used throughout is the logit difference between the clean and corrupted verb logits; the paper looks for components whose patched value most increases this metric, i.e., the components that would restore the correct (clean) verb when fed the clean activation during a corrupted run.
- **Attention pattern analysis** on identified heads.

## 4 English Subject-Verb Agreement Circuit

**Locating components.** Residual-stream activation patching (Fig. 1a) shows the subject noun's position strongly impacts the prediction; patching it at early layers aggressively flips the predicted verb number. Information from the subject flows to the last residual-stream position via the **attention block at layer 13** (Fig. 1b), followed by action from downstream MLPs at the last position, especially **MLP13** (Fig. 1c). ('that' and the following verb also pick up subject information at middle layers.)

**Head-level patching.** Patching the output of every individual attention head at the last position (Fig. 1d) identifies **attention head 7 in layer 13 ("L13H7") as having the single largest effect** on the logit difference, followed by L17H4. A third head, **L17H7, contributes negatively**. Attention-pattern analysis (Appendix F) shows L13H7 attends broadly across the context with a slight focus on "what," while L17H4 focuses specifically on the subject noun. Although the attention blocks at layers 13 and 17 also have large *direct* effects on the logits (Fig. 2), most of the direct contribution to the logit difference is actually carried downstream, by MLP14, MLP15, MLP16, and especially **MLP13**.

**Neuron-level analysis.** MLP13's contribution to the logit difference is dominated by a single neuron, **neuron 2069** (Fig. 3). Gemma's MLPs are *gated* MLPs (GMLP): GMLP(x) = (g(xW_gate) ⊙ xW_in) · W_out, where neuron values (unlike standard MLPs) can take arbitrarily large positive or negative values. For neuron 2069: when it activates positively, its row of W_out writes toward plural verb forms (and suppresses singular forms); on negative activation it writes toward singular forms (suppressing plural). This holds for both English and Spanish verb forms used in the datasets (present/past tense of "to be"/"to have"), and the neuron also promotes less-common non-English plural forms on negative activation — i.e., the neuron encodes a language-agnostic "subject number" read-out.

**Where does the signal come from?** The paper computes the dot product between L13H7's output at the last token position and column 2069 of W_in (the weight neuron 2069 reads from) across the whole dataset (Fig. 4): singular subjects → negative dot product → singular-form promotion; plural subjects → positive dot product → plural-form promotion. The same pattern holds for other influential MLP neurons (Appendix C). As further evidence, PCA is applied to L13H7's outputs in the last residual-stream position (Fig. 5): **PC1 cleanly separates singular vs. plural examples**. The conclusion: L13H7 writes into a 1-dimensional subspace that encodes the subject-number signal, which downstream MLP neurons then read to promote the correct verb form.

## 5 Spanish Subject-Verb Agreement Circuit

Built with the same methodology on the Spanish dataset. The results closely mirror English: activation patching (Fig. 6) again shows subject information flowing to the last residual stream at **layer 13**, where the attention block has a large effect, and downstream MLPs are again relevant, with **MLP13 showing the highest total effect**; MLP15, MLP16, MLP17 have large direct effects (MLP17's contribution is notably larger than in English, driven by non-English-specific neurons, Appendix D). Head-level patching again singles out **L13H7 and L17H4 with positive influence and L17H7 with negative influence** — the identical head set as in English.

## Activation Steering (the causal cross-lingual test)

Because the same head (L13H7) composes with the same kind of downstream-MLP neurons in both languages, the authors test whether the "subject number" direction found in **English** has a causal effect on **Spanish** predictions.

**How the steering vector is constructed** (this is the key methodological detail): it is **not** a mean-difference-of-activations vector, and **not** a linear-probe weight vector. It is the **first principal component (PC1) of a PCA run on the outputs of attention head L13H7** (at the last token position), computed over **50 English examples** — called **PC1_English**. PCA on this head's outputs across the English dataset shows PC1 separates singular vs. plural subject examples (Fig. 5), so PC1_English is treated as the "subject number" direction.

**The steering intervention** is applied directly on the Spanish forward pass, at the output of attention head L13H7 at the last position (n):

Attn13,7_n = Attn13,7_n ± α · PC1_English

where PC1_English is unit-normalized and α scales it to match the norm of the actual Attn13,7_n activation being intervened on. Adding the vector pushes toward "plural," subtracting pushes toward "singular."

**Results** (Fig. 7a/b, Table 3): adding PC1_English to Spanish examples with a singular subject successfully flips the predicted verb to plural number; subtracting PC1_English from Spanish examples with a plural subject flips the prediction to singular. This is a genuine **cross-lingual transfer of a causal direction**: a direction extracted purely from English activations is injected into a Spanish forward pass and flips the Spanish model's grammatical-number prediction. The paper also spot-checks side effects qualitatively (Appendix G, one example): before steering, the top-10 predicted next tokens for a Spanish prompt include singular "era" ('was'); after steering, plural forms ("son", "eran") appear among the top predictions while other, non-verb top tokens ("se", "de", "en", "y", "del", ",") are largely unchanged — i.e., the intervention is reported as fairly surgical for this one illustrative example, but no quantitative measurement of side effects (e.g., perplexity, broader token-distribution shift, or a flip-rate/accuracy metric over the full Spanish test set) is reported — Figure 7 reports *average logit difference* before/after steering, not a flip accuracy percentage, and no numeric values from Figure 7 are given in the text itself.

## 6 Related Work

Causal-probing work (Finlayson et al. 2021; De Cao et al. 2022; Lakretz et al. 2019) found evidence of syntactic-agreement neurons in LMs; Lasri et al. (2022) showed BERT relies on a linear encoding of grammatical number for the number-agreement task — but these studies are monolingual. Chi et al. (2020) used a structural probe to find a shared syntactic subspace across languages in multilingual BERT. Mueller et al. (2022) performed causal analysis of syntactic-agreement neurons in multilingual LMs via counterfactual interventions, finding significant cross-lingual overlap in the neurons that causally influence agreement. This paper's contribution relative to that line is identifying a *specific, shared attention head* (not just neurons) as the signal's origin, representing it as a continuous 1-D PCA direction, and causally demonstrating cross-lingual transfer of that exact direction via activation steering (rather than only neuron-overlap analysis).

## 7 Conclusion

Gemma 2B's SVA circuits in English and Spanish are highly consistent, both driven by attention head **L13H7** writing a "subject number" signal as a direction, read out by downstream MLP neurons to produce the correct verb-number continuation. This direction has a causal effect and can flip predicted verb number across languages.

## Limitations (paper's own)

The paper states exactly two limitations:
1. It focused solely on **Gemma 2B** — chosen for its large vocabulary (useful for multilingual activation patching) — and results on Gemma 2B are not guaranteed to generalize to other models.
2. The study is limited to **two languages, English and Spanish**. While a language-agnostic subject-number direction was identified and shown to generalize across these two languages, the authors explicitly state they **cannot conclude this applies to all other languages, particularly those that are more linguistically distant.**

No mention of gender agreement, Hebrew, or any Semitic language appears anywhere in the paper — the task studied throughout is number agreement only (singular vs. plural), using "to be"/"to have" verb forms.

## Note on a related (but distinct) 2026 follow-up paper

A separate paper, "Shared Circuits for Shared Grammar: Tracing Subject-Verb Agreement Across Languages" (arXiv:2608.18545, accepted COLM 2026), by a **different author team** (Isabella Gidi, Antonio Almudévar, Core Francisco Park, Naomi Saphra, Ricard Marxer — not Ferrando/Costa-jussà), extends the same general question (cross-lingual SVA circuit similarity) to **29 languages and five open-source model families**, finding that languages with overt person/number inflection share more similar agreement circuitry, and that many of the same attention heads recur across languages. Based on its abstract, it still covers only **present-tense, person/number** agreement (not gender), and it is not confirmed (from the abstract alone) whether Hebrew or other Semitic languages are among the 29 languages tested. This is not a direct sequel by the same authors to the EMNLP 2024 paper reviewed above, but independent, related work in the same niche.

## Relevance note (not from the paper)

This paper has reportedly been cited elsewhere as "a near-exact template" for a steering-vector repair of Hebrew gender/number agreement errors in Qwen3-8B/DictaLM-3.0 summaries. That framing **overclaims on two of its three load-bearing points and is accurate on the methodology shape**. First, the paper covers **only number agreement** (singular/plural, via "to be"/"to have" verb forms) — gender agreement is never studied, so any claimed coverage of gender is not supported by this paper and would need separate validation. Second, the paper tests **only English and Spanish**, both Indo-European languages with relatively simple number marking; it was never run on Hebrew or any Semitic/morphologically-rich language, and the authors' own Limitations section explicitly disclaims generalization to "more linguistically distant" languages. Third, and most importantly for a "repair" framing: this paper is purely a **diagnostic + causal-demonstration** study on a constructed, synthetic contrastive-pair dataset (SyntaxGym-style minimal pairs) — it shows a found direction can *flip* a controlled prediction, but it is never evaluated as a *fix* that improves accuracy on naturally occurring errors in real model generations (no baseline-vs-repaired accuracy numbers, no application to genuine summarization mistakes, no held-out error benchmark). What *does* transfer cleanly as a template is the recipe shape — locate the causal head via activation patching, extract its "number" direction via PCA on head outputs (not a mean-difference vector, not a probe weight vector), and inject that scaled direction at inference to steer the output — but every substantive claim (gender coverage, Hebrew/Semitic applicability, and "fixes" rather than "flips in a controlled setting") would need to be established fresh, not assumed from this paper.
