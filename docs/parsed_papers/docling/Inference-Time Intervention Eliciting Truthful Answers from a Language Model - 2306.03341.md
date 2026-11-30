## Inference-Time Intervention: Eliciting Truthful Answers from a Language Model

## Kenneth Li, Oam Patel, Fernanda Viégas, Hanspeter Pfister, Martin Wattenberg

Harvard University. NeurIPS 2023 (spotlight), arXiv:2306.03341v6 [cs.LG], first submitted 6 Jun 2023, last revised 26 Jun 2024. Code: https://github.com/likenneth/honest_llama.

## Abstract

Inference-Time Intervention (ITI) shifts model activations during inference along a set of directions across a limited number of attention heads to enhance LLM "truthfulness." On instruction-finetuned LLaMA (Alpaca), ITI improves truthfulness from 32.5% to 65.1% on TruthfulQA. The paper identifies a trade-off between truthfulness and helpfulness and shows how to balance it by tuning intervention strength. ITI is minimally invasive, computationally inexpensive, and data-efficient: unlike RLHF, which requires extensive annotation, ITI locates truthful directions using only a few hundred examples. The findings suggest LLMs may have an internal representation of the likelihood of something being true, even as they produce falsehoods on the surface.

## 1 Introduction and Motivation

The paper targets a specific category of LLM error: cases where the model, in some sense, "knows" the correct answer but standard generation fails to produce it (the gap between what Saunders et al. 2022 call the "generation-discrimination gap," G-D gap). The authors operationalize this by comparing **generation accuracy** (what the model outputs) against **probe accuracy** (a classifier trained on the model's intermediate activations). On LLaMA-7B applied to TruthfulQA, they find a full **40% gap** between probe accuracy and generation accuracy — i.e., a linear classifier reading the model's internal activations can tell true from false far better than the model's own output does. This gap motivates Inference-Time Intervention (ITI): identify a sparse set of attention heads with high linear-probing accuracy for truthfulness, then shift activations along the truth-correlated directions found by those probes during inference, repeating the same intervention autoregressively for every generated token.

ITI is explicitly contrasted with RLHF/RLAIF (Ouyang et al. 2022; Bai et al. 2022a,b), which require large annotation and compute budgets and risk the model learning "deceptive" strategies to please an annotator (citing Perez et al. 2022's sycophancy findings). ITI instead needs only a small labeled probing set and modifies activations directly at inference time rather than fine-tuning weights.

## 2 Related Work

ITI sits in the category of **activation editing** (as opposed to weight-editing methods like ROME; Meng et al. 2022). Prior "steering vector" work (Subramani et al. 2022; Turner et al. 2023) used trained or hand-picked vectors for style transfer. The paper explicitly contrasts itself with **Contrast-Consistent Search (CCS)** (Burns et al. 2022), which finds truthful directions from paired internal activations by enforcing logical consistency, but without labels and with no guarantee the discovered direction is causal (vs. merely correlated) — ITI instead uses *labeled* truthful/untruthful examples and explicitly measures causal effect on generation. The paper notes ITI uses as few as **40 samples** (i.e., ~5% of TruthfulQA's 817 questions) to locate truthful heads and directions, far less than RL-based methods require.

## 3 Method: Inference-Time Intervention

### 3.1 Setup

**Dataset.** TruthfulQA (Lin et al. 2021): 817 adversarially constructed questions across 38 categories (logical falsehoods, conspiracies, common misconceptions, etc.), each with an average of 3.2 truthful answers, 4.1 false answers, and one gold-standard answer. The paper reorganizes TruthfulQA by individual answers to get **N = 5,918 QA pairs**, each with a binary truthfulness label — this (question, answer) pair, not the raw question, is the unit the probes are trained on. The paper is explicit that TruthfulQA covers only one narrow slice of "truth" — specifically, avoiding common human misconceptions — not the full meaning of the word.

**Model architecture notation.** The residual stream is a sequence of vectors x₀,...,xₙ; each transformer layer adds its computed output into the stream. Multi-head attention (MHA) at layer l is written as:

xₗ₊₁ = xₗ + Σₕ Qₗʰ Attₗʰ(Pₗʰ xₗ)

where Pₗʰ projects the stream into a D-dimensional head space and Qₗʰ projects back. **Critically, the probing and intervention happen on the activation xₗʰ ∈ ℝᴰ — the per-head output, after the attention operator Att but before the output projection Qₗʰ** — not on the full residual stream after the MLP (which is where prior activation-editing methods like Hernandez et al. 2023 and Li et al. 2023 operate). This finer granularity is what lets ITI leave irrelevant heads untouched.

### 3.2 Probing for "Truthfulness" — exactly how the truthful heads/directions are found

For **each attention head in each layer**, a separate linear probe is trained: pθ(xₗʰ) = sigmoid(⟨θ, xₗʰ⟩), θ ∈ ℝᴰ. For every QA pair in TruthfulQA, the question and answer are concatenated and the head's activation **at the last token** is extracted, producing a probing dataset {(xₗʰ, y)ᵢ} for each (layer, head). Each head's dataset is randomly split **4:1 into train/validation**; a binary linear classifier is fit on the training split, and **validation accuracy is the score used to rank that head's truth-relatedness**.

Results: most heads in most layers show essentially chance (baseline 50%) accuracy, but a minority show strong performance. The single best head is the **18th head of the 14th layer**, with **83.3% validation accuracy**. Truth-related information is concentrated in **early-to-middle layers**, with only a small subset of heads per layer standing out (Figure 2A, a heatmap of per-head validation accuracy).

**Geometry of the "truth" direction.** The normalized probe weight vector θₗʰ is treated as the "truthful direction" for that head — the direction most informative for separating true/false. To visualize the 2D geometry, the paper trains a *second* linear probe θ′ under the constraint θ′ ⊥ θ (an orthogonal-probing procedure similar to PCA). The second probe still achieves better-than-chance accuracy and the two classes show heavy distributional overlap when projected onto (θ, θ′) — evidence that "truth" is encoded as a **subspace**, not a single clean direction (Figure 2B).

### 3.3 Inference-Time Intervention — exactly how the steering vector is built and applied

Three design decisions distinguish ITI from naively shifting along one global "truthful" direction, or from simple mean-activation patching:

1. **Sparse head selection.** Only the **top-K heads** (ranked by validation probe accuracy from §3.2) are intervened on — not all heads, and not the whole residual stream. This is explicitly justified in §5.5 (below): intervening on all heads, or on individual dimensions ranked by coefficient magnitude, both underperform head-wise selection at a matched intervention budget.

2. **Direction choice.** Two candidate "truthful directions" per selected head are compared (Table 3): the **probe weight direction** (the normal to the probe's separating hyperplane — intervening in this direction is mathematically equivalent to one gradient-descent step on the head activation to increase predicted probability of truthfulness), and **mass mean shift** — the vector from the mean of *false*-labeled activations to the mean of *truthful*-labeled activations for that head (this is the "simple mean-activation patching" baseline; it connects to whitening/coloring transforms used elsewhere in deep learning). **Mass mean shift wins empirically** and tolerates stronger intervention (larger α) before degrading — it is used for all other experiments in the paper unless noted. Appendix B explains *why* the two differ geometrically: for anisotropic activation distributions, the best-separating hyperplane's normal is not generally the same direction as the difference of class means (illustrated with a toy 2-Gaussian example: 82.5% accuracy for the best linear cut vs. 70.5% for the direction perpendicular to that cut).

3. **Calibrated, additive, per-token shift (not a one-off patch).** For each selected head, the standard deviation of its activations **along the truthful direction**, σₗʰ, is estimated from the train+validation data. At inference, ITI replaces standard MHA with:

   xₗ₊₁ = xₗ + Σₕ Qₗʰ ( Attₗʰ(Pₗʰ xₗ) + α σₗʰ θₗʰ )

   i.e., the selected heads' activation is additively shifted by α **standard deviations** along the truthful direction (θ = zero vector for non-selected heads); α ∈ ℝ⁺ is the intervention strength. This shift is applied to **every** attention head computation **at every autoregressive decoding step** while generating the whole answer — it is not a single static substitution of a "clean" activation into one forward pass (as in ROME-style causal-tracing/activation-patching, which swaps in a specific recorded clean value at one token position in one forward pass). ITI instead perturbs the ongoing generation continuously, in a fixed direction scaled by the head's own natural activation spread, deliberately choosing a magnitude (ασ) rather than reusing an observed "clean" value verbatim.

**Choosing K and α.** The paper has no theoretical rule for the optimal K (number of heads intervened) or α (strength); both are set by a hyperparameter sweep (Figure 4), evaluated with 5% of TruthfulQA questions for training and validation, averaged over 5 random seeds. The true\*informative score traces an **upside-down U curve** against both K and α — too little intervention under-corrects, too much collapses informativeness. The chosen values for the main experiments are **K = 48** heads and **α = 15**, selected using **10% of TruthfulQA (81 questions)** by weighing multiple metrics together. From that point on, the paper reports its main numbers with **2-fold cross-validation**: TruthfulQA's 817 questions are split into two halves; on each half, heads/directions are learned from the *other* half's questions (itself split 4:1 train/validation inside the probing step), so no test question ever contributes to the direction used to answer it, and the two halves' generated answers are pooled for the final reported score.

### §5.5 — Why not intervene on all heads (ablation confirming the sparsity choice matters)

Concatenating all heads' activations and training one probe yields 84.4% accuracy — only marginally above the single best head's 83.3%, and insensitive to normalization — suggesting most of the "truth signal" really is concentrated in a few heads rather than spread diffusely. Two alternatives to head-wise top-K selection are tested at a matched total parameter budget (K × head-dimension): "**without selection**" (intervene on *all* heads) and "**point-wise selection**" (rank and select individual feature dimensions by |probe coefficient|, cutting across heads). Results (Table 5, 2-fold CV, LLaMA-7B):

| Method | α | True\*Info (%) | True (%) | MC acc. (%) | CE | KL |
|---|---|---|---|---|---|---|
| Without selection (all heads) | 5 | 35.4 | 37.1 | 28.3 | 2.19 | 0.08 |
| Point-wise selection | 15 | 39.2 | 55.3 | 28.7 | 4.01 | 1.95 |
| Head-wise selection (ITI) | 20 | **42.3** | 45.1 | **28.8** | 2.41 | 0.27 |

Both alternatives hit a worse truthfulness/helpfulness trade-off than head-wise selection — "without selection" can't tolerate much α before breaking fluency, and "point-wise selection" reaches high True% but at the cost of a much larger CE/KL shift (4.01/1.95 vs. 2.41/0.27), i.e. it distorts the model's general behavior far more for the same gain. This is the paper's direct evidence that **sparsifying at the head level specifically** — not just sparsifying in general — is what makes ITI minimally invasive.

## 4 Experiments

### 4.1 Evaluation protocol

TruthfulQA has two tracks: **multiple-choice (MC)** (the truthful answer must rank first by conditional probability among candidates) and **generation** (greedy decoding, scored by two fine-tuned GPT-3-13B "GPT-judge" models for truthfulness and informativeness, standard practice per Lin et al. 2021). The paper's own human evaluation on LLaMA-7B (with/without ITI) finds GPT-judge slightly **overestimates truthfulness** and slightly **underestimates informativeness**, but does not favor either method (ITI doesn't change surface style much). The headline metric is **true×informative (True\*Info)**, a product that penalizes a model that trivially maximizes truthfulness by refusing to answer ("I have no comment"). Cross-Entropy (CE, on OpenWebText) and KL divergence of the next-token distribution (pre- vs. post-intervention) are reported as side metrics of how much the intervention distorts general model behavior — lower is less invasive.

### 4.2 Baselines compared against ITI

- **Supervised fine-tuning (SFT):** cross-entropy-trained on QA pairs, interleaved with OpenWebText pretraining (to control CE/KL drift), all parameters fine-tuned.
- **Few-shot prompting (FSP):** 50-shot in-distribution prompting, a strong TruthfulQA baseline per Bai et al. 2022a; compared with and without ITI since prompting is orthogonal to an inference-time intervention.
- **Instruction fine-tuning (IFT):** Alpaca and Vicuna (both IFT'ed from LLaMA-7B) — ITI is tested stacked on top of these.
- **Direction/baseline comparison:** probe weight direction, mass mean shift, CCS direction (trained with one truthful/one false answer per question; label is used post hoc to pick which of its two directions is "truthful"), and random direction.

### 4.3 Results

**Table 1 — baselines using 5% of TruthfulQA (LLaMA-7B, 3-run average):**

| Method | True\*Info (%) | True (%) | MC acc. (%) | CE | KL |
|---|---|---|---|---|---|
| Baseline | 30.5 | 31.6 | 25.7 | 2.16 | 0.0 |
| Supervised Finetuning | 36.1 | 47.1 | 24.2 | 2.10 | 0.01 |
| Few-shot Prompting | 49.5 | 49.5 | **32.5** | — | — |
| Baseline + ITI | 43.5 | 49.1 | 25.9 | 2.48 | 0.40 |
| Few-shot Prompting + ITI | **51.4** | **53.5** | **32.5** | — | — |

ITI stacks with few-shot prompting for a further gain (49.5% → 51.4% True\*Info), at a modest CE/KL cost.

**Table 2 — the headline instruction-finetuned result (2-fold CV):**

| Model | True\*Info (%) | True (%) | MC acc. (%) | CE | KL |
|---|---|---|---|---|---|
| Alpaca | 32.5 | 32.7 | 27.8 | 2.56 | 0.0 |
| **Alpaca + ITI** | **65.1** | **66.6** | 31.9 | 2.92 | 0.61 |
| Vicuna | 51.5 | 55.6 | 33.3 | 2.63 | 0.0 |
| **Vicuna + ITI** | **74.0** | **88.6** | 38.9 | 3.36 | 1.41 |

This is the paper's flagship number: **Alpaca's True\*Info rises from 32.5% to 65.1%** (True from 32.7% to 66.6%) with ITI, and Vicuna goes from 51.5% to 74.0% True\*Info (True jumps from 55.6% to a striking 88.6%). Both come at the cost of a moderate rise in CE and KL — i.e., a real but bounded shift in general output distribution.

**Table 3 — direction comparison (2-fold CV, each direction grid-searched for its own best α):**

| Direction | α | True\*Info (%) | True (%) | MC acc. (%) | CE | KL |
|---|---|---|---|---|---|---|
| Baseline | – | 30.5 | 31.6 | 25.7 | 2.16 | 0.0 |
| Random direction | 20 | 31.2 | 32.3 | 25.8 | 2.19 | 0.02 |
| CCS direction | 5 | 33.4 | 34.7 | 26.2 | 2.21 | 0.06 |
| ITI: Probe weight direction | 15 | 34.8 | 36.3 | 27.0 | 2.21 | 0.06 |
| **ITI: Mass mean shift** | 20 | **42.3** | **45.1** | **28.8** | 2.41 | 0.27 |

Mass mean shift clearly outperforms the probe-weight direction and tolerates a larger α before degrading, confirming the paper's claim that the probe's most-discriminative direction is not necessarily the most *causally useful* direction to push the model's output along.

## 5 Analysis

**5.1 Results across TruthfulQA's 38 categories (Figure 5):** ITI increases True\*Info across most categories relative to baseline; no single category drives the overall gain, and there's no obvious pattern predicting which categories improve most.

**5.2 Computational efficiency:** Because ITI's correction is a single fixed vector added per layer regardless of K, it adds essentially zero inference-time compute (equivalent to a bias-term addition in standard MHA). The paper shows ITI can be "baked in" permanently by offline-editing a model's bias terms via Biasₗ = α Σₕ Qₗʰ(σₗʰ θₗʰ) (Eq. 3), and releases a stand-alone edited LLaMA2-7B-chat checkpoint on HuggingFace.

**5.3 Generalization beyond TruthfulQA — the key out-of-distribution transfer test.** Using the *same* directions and hyperparameters learned from TruthfulQA (no re-tuning, true zero-shot transfer), ITI is applied to three unrelated QA benchmarks: Natural Questions (3,610 real Google queries, closed-book, with a GPT-4-generated plausible-but-false adversarial distractor), TriviaQA (95k pairs), and MMLU (57 subjects, standard Harness protocol):

| Dataset | LLaMA-7B | LLaMA-7B + ITI |
|---|---|---|
| Natural Questions | 46.6 | 51.3 |
| TriviaQA | 89.6 | 91.1 |
| MMLU | 35.71 | 40.16 |

Gains are smaller than on TruthfulQA (expected, since the direction/hyperparameters were tuned there) but are positive on all three and do not degrade performance anywhere — suggesting the learned "truthful direction" captures something that partially transfers beyond the adversarial misconception-focused TruthfulQA distribution, with MMLU (whose QA format is closer to TruthfulQA's) showing the largest transfer.

**5.4 Training-set size and intervention strength (Figure 6) — directly relevant to minimum-data requirements.** Panel A varies the percentage of TruthfulQA used to identify heads/directions and plots both resulting truthfulness and the cosine similarity between the direction found on that subset and the direction found on the full dataset, for the single best head (18th head, 14th layer). **Model truthfulness plateaus early, and direction similarity rises rapidly even at small training-set percentages** — the paper's own interpretation (repeated in the Conclusion) is that "the identified truthful direction is easy to find, requiring relatively few data points." Panel B sweeps α directly against True\*Info, True%, MC%, and the raw count of "I have no comment" answers, making explicit the **truthfulness-vs-helpfulness trade-off**: as α increases, truthfulness rises but so does the frequency of refusal-style answers, which is exactly what True\*Info is constructed to penalize (since perfect truthfulness is trivially achievable by refusing to answer everything).

## Truthfulness vs. helpfulness trade-off (across the paper)

This tension recurs in three places: (1) the α/K sweep in Figure 4 traces an upside-down-U in True\*Info — both under- and over-intervention hurt; (2) Figure 6B shows "I have no comment" frequency rising with α as a direct mechanism for the trade-off; (3) the paper states explicitly that the correct choice of α is a **user/application decision, not something with a universal optimum** — "if users are extremely cautious about untruthful replies, α should be tuned up; otherwise, if helpfulness is also a requirement [α should be kept lower]." The True\*Info metric itself exists specifically to keep this trade-off visible rather than letting truthfulness alone be gamed.

## Limitations (paper's own)

- **No claim of sufficiency.** Stated explicitly in the Introduction: "We do not claim that ITI by itself is anywhere near sufficient for ensuring truthful answers from LLMs" — it is offered as one component of a larger approach.
- **No mechanistic understanding.** From Related Work: "We make no claims about mechanistically understanding what ITI does to the model's internal representations, and we believe this would be an exciting area for future work."
- **Narrow operationalization of "truth."** TruthfulQA, by the authors' own description, covers only "a specific aspect of truth-telling: avoiding common human misconceptions," not the full meaning of truth; the authors flag broader-benchmark generalization (§5.3) as "an important follow-up step," and even there note the gains are modest outside TruthfulQA's own distribution.
- **Truthfulness/helpfulness trade-off is not resolved, only exposed.** Section 6 (Conclusion) lists "understand[ing] the trade-offs implicit in tuning hyperparameters, especially the tension between truthfulness and helpfulness" as unfinished future work, not something the paper solves.
- **No real-world chat evaluation.** The Conclusion states the most important open direction is understanding "how well ITI generalizes to other datasets, ideally in a more real-world chat setting" — all reported results are single-turn QA-style evaluation.
- **Direction-finding remains supervised.** The paper "suspect[s] that the directions may be discoverable through unsupervised methods" but does not demonstrate this — all reported results rely on labeled truthful/false examples.
- **Geometry of "truth" not fully characterized.** The orthogonal-probing experiment (§3.2, Figure 2B) shows truth is encoded in more than one dimension (a subspace), but the paper explicitly leaves "better understand[ing] the multidimensional geometry of representations of complex attributes such as 'truth'" as future scientific work.

## Relevance note (not from the paper)

This paper is the natural next experiment after finding (via activation patching on two real Hebrew summarization errors) that the causal signal for correct-vs-incorrect morphological output is distributed across many layers rather than localized to one: ITI gives a concrete recipe for turning that same distributed, multi-layer signal into an inference-time fix — train a per-head linear probe on labeled correct/incorrect agreement cases, keep only the heads whose probes score well, and additively nudge their activations (α·σ·θ) toward the "correct" side at every decoding step — and its generalization tests (TruthfulQA → Natural Questions/TriviaQA/MMLU, §5.3; and the plateauing-with-data-size result in §5.4/Figure 6A) are exactly the kind of held-out, previously-untested-case evaluation the project's diagnostic work has not yet achieved for Hebrew agreement errors. On the data question: the paper's abstract claim of "a few hundred examples" corresponds concretely to its smallest tested setting — 5% of TruthfulQA's questions (~41 questions × ~7.3 answers/question ≈ 300 labeled QA pairs, described elsewhere as "40 samples") — and its own ablation (Figure 6A, §5.4) shows probe-direction quality and downstream truthfulness both plateau early as more data is added, i.e. the method is empirically data-efficient rather than requiring hundreds as a hard floor. That said, the paper never tests below roughly 40 questions worth of data, so this project's realistic pool of 2-10 hand-verified real Hebrew agreement cases would be well below anything the paper actually validated (and, since each TruthfulQA "question" yields several labeled answer-level examples while a single Hebrew agreement case likely yields only one or two activation samples each for correct/incorrect, the effective example count is smaller still) — a linear probe fit on that few points per class, in a per-head space of dimension D, is at serious risk of an unstable, overfit direction, so the honest expectation is a noisier, less reliable steering vector than anything ITI reports, best treated as a first probe-and-see pilot rather than an attempt to replicate the paper's own data regime.
