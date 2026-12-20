## Transformer Interpretability Beyond Attention Visualization

## Hila Chefer, Shir Gur, Lior Wolf

Tel Aviv University; Facebook AI Research. CVPR 2021 (pages 782–791), arXiv:2012.09838 (v2, Apr 2021). Code: github.com/hila-chefer/Transformer-Explainability.

## Abstract

Existing Transformer visualization methods either use the attention maps directly or apply heuristic propagation along the attention graph. The paper proposes a relevancy method that assigns local relevance with the Deep Taylor Decomposition (DTD) principle and propagates it through all layers, including attention layers and skip connections, with a normalization that keeps total relevance constant across layers. Evaluated on Vision Transformers (ImageNet perturbation and segmentation) and on BERT text classification (ERASER Movie Reviews rationales), it beats rollout, raw attention, GradCAM, LRP and partial LRP.

## 1 Motivation

- Attention scores alone ignore most of the computation (values, MLPs, skip connections); rollout (Abnar & Zuidema 2020) assumes attention combines linearly, over-weights irrelevant tokens, and cannot separate positive from negative contributions.
- **Key observation for this project:** gradient methods (Gradient×Input, Integrated Gradients, SmoothGrad, FullGrad) and most LRP variants are **class-agnostic in practice** — they produce near-identical maps regardless of which class's output is backpropagated. Only GradCAM (coarse, last layer only) and contrastive LRP variants (CLRP, SGLRP, which subtract other classes) are class-specific. The proposed method is class-specific by construction.

## 2 Method (Sec. 3)

1. **Relevance propagation (LRP / DTD).** Start from a one-hot at the target class t; propagate relevance R backwards layer by layer: R_j = Σ_i x_j ∂L_i/∂x_j · R_i / L_i (conservation: Σ R stays constant). For non-ReLU activations (GELU) only index pairs with positive x_j·w_ji are kept.
2. **Binary operators.** Skip connections (u+v) conserve relevance but can explode numerically; matrix multiplications in attention (uv) do not conserve it (Lemma 1). Fix: renormalize the two operands' relevance so each is bounded and the sum is conserved (Lemma 2).
3. **Gradient-weighted attention relevance.** For each block b: Ā(b) = I + E_h[(∇A(b) ⊙ R(A(b)))⁺] — the head-mean of the positive part of attention-gradient × attention-relevance, plus identity for the skip connection. Multiply across blocks: C = Ā(1)·…·Ā(B) (rollout-style, but class-specific and sign-aware). The [CLS] row of C is the per-token relevance map.

## 3 Experiments (Sec. 4)

- **Vision (ViT-Base, ImageNet val 50K):** perturbation AUC — positive (lower better) 17.03 vs. best baseline 19.64 (partial LRP); negative (higher better) 54.16 vs. 53.1 (rollout). With the target (not predicted) class, only class-specific methods change; the method improves further (16.04 / 55.04).
- **Segmentation (ImageNet-Segmentation, 4,276 images):** pixel acc 79.70, mAP 86.03, mIoU 61.95 — best on all three (partial LRP 76.31 / 84.67 / 57.94).
- **Text (BERT fine-tuned on ERASER Movie Reviews):** token-F1 against human rationales for top-k tokens, k=10…80; the method is best at every k. QA/entailment ERASER tasks were not run (inputs > 512 tokens).
- **Ablation:** dropping the multi-block product (using only the last block) hurts the most; replacing ∇A with A also hurts.
- **Qualitative:** on two-object images (dog/cat, elephant/zebra), all methods except GradCAM give the same map for both classes; this method gives two distinct, correct maps.

## Relevance to MorphEvalHeb

- **Per-category attribution (docs/experiments.md §12i).** We attribute each error family's own logit in the multilabel detector with |gradient×input|. Heads of non-injected families point at the edited words as often as injected ones (37.1% vs. 36.5% top-1), i.e. gradient×input is largely **class-agnostic** here — exactly the behavior this paper reports for gradient methods. Only heads that fire (p>0.5) give usable, partly different maps. Cite when explaining that result; their relevance-propagation method (or a contrastive variant) is the natural next step for family-specific maps.
- **Binary verifier localization (paper appendix "Error Localization by Attribution").** Our gradient×input choice is a baseline in this paper; it is cheap and needs no per-layer rules, which matters for NeoBERT (RMSNorm/SwiGLU, no off-the-shelf LRP rules). See also `reports/Transformer explainability methods survey.md` for AttnLRP/AttCAT, which extend this line.
- **Caveat:** evaluated on sentiment (short inputs ≤512 tokens) and images; our inputs are article+summary pairs up to 3,072 tokens.
