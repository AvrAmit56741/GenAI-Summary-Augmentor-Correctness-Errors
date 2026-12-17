# Transformer Attribution Methods — Technical Reference

Companion document to `Transformer explainability methods survey.md` (the narrative report). That report gives the recommendation; this one gives the math, the exact benchmark numbers, and the full citation trail behind it, organized method-by-method so it can be used as a standing reference during implementation — not just read once.

Source: 4 research-note files in `research_notes/Transformer explainability methods survey/` (gradient_free_methods.md, lrp_relevance_propagation.md, relational_multitoken_attribution.md, faithfulness_critiques.md), each with full inline citations. Every claim below is tagged **[Cited]** (directly sourced, with link) or **[Inference]** (our own reasoning connecting cited facts, not stated by any source) — keep this distinction when using this document; do not silently upgrade an inference to a cited fact later.

---

## 0. The problem this reference exists to solve

Our model: NeoBERT-style, 28-layer, **CLS-pooled**, **pre-norm RMSNorm** encoder, fine-tuned for binary NLI-style faithfulness classification (Hebrew). We already proved analytically and confirmed empirically that **AttCAT** (attention-received × gradient·activation at the last layer) is exactly degenerate here: RMSNorm's scale-invariance (`N(αx) = N(x)`) forces `x·∇f(x) ≡ 0` for every non-CLS token at every layer, by Euler's homogeneous-function theorem (`degree-0 homogeneous ⟹ x·∇f(x) = 0`, as opposed to `degree-1 homogeneous ⟹ x·∇f(x) = f(x)`, which is why *linear* ops like Q/K/V projections don't have this problem). This is the yardstick every method below gets checked against: **does its math route around this specific zero, or does it recompute the same zero in a different costume?**

Confirmed working baseline (our own result, n=171 MAFAT-Aug injected negatives): gradient×input absolute value (Captum `InputXGradient`, `abs`), **73.1% top-1 hit rate, AUC 0.724** (chance 11.5%). Signed version much weaker (55.0%/0.523). Integrated Gradients (16-step), run at full scale: **51.5%/AUC 0.597** — worse than `abs`, worse than even signed `gxi`. Our own ablation-based pairwise interaction method, run on the synthetic benchmark (n=121): candidate recall **95.9%**, top-1 ranking accuracy **3.3%** (≈ chance).

---

## 1. Gradient-free / forward-pass-only methods

### 1.1 NormXLogit (Abbasi, Modarres & Pilehvar, EMNLP 2025)

**arXiv:** [2411.16252](https://arxiv.org/html/2411.16252v2)

**Mechanism:**
- `Att_LogAt(x_i) = HoT_clas(x_i^L)[p̂]` (Eq. 2) — the predicted class's logit, computed from token *i*'s **final-layer** representation `x_i^L`, through the classification head. For regression: `Att_LogAt(x_i) = |HoT_reg(x_i^L) − HoT_reg([CLS]^L)|` (Eq. 3).
- `Att_NormXLogit(x_i) = ‖x_i^0‖_2 × Att_LogAt(x_i)` (Eq. 4) — **layer-0 input embedding norm** (pre-transformer-block, not an internal-normalization-layer quantity) times the logit term above.
- **One forward pass, zero backward passes.**

**Degeneracy exposure: [Inference]** Neither factor is a derivative taken through a scale-invariant normalizer — the embedding norm is pre-norm-block and the logit term is just a forward value — so NormXLogit is mechanically immune to AttCAT's specific "zero gradient along the radial direction" identity. **Not proven empirically** — the paper never discusses LayerNorm vs. RMSNorm at all.

**Benchmarks [Cited]** (AOPC, higher better except STS-B accuracy-under-perturbation, lower better):
| Setting | NormXLogit | Competitor | Winner |
|---|---|---|---|
| SST-2 / Llama2 (RMSNorm) | 0.341 | LogAt 0.341 (tie) / IG 0.220 | tie vs. LogAt, beats IG |
| SST-2 / BERT | 0.423 | DecompX 0.574 | DecompX |
| MNLI / DeBERTa | 0.566 | IG 0.571 | IG |
| QNLI / BERT | 0.402 | DecompX 0.460 | DecompX |
| STS-B / Llama2 (RMSNorm) | 0.233 | LogAt 0.167 | LogAt (lower is better here) |

Only tested on one pre-norm RMSNorm model (Llama 2-7B, LoRA rank 4), and loses or ties there. Efficiency: up to 6× faster, 750× more memory-efficient than IG/DecompX on 360+ token BERT inputs. Comprehensiveness/sufficiency not reported — only AOPC and accuracy-under-perturbation.

**Verdict:** cheap, structurally plausible, but empirically weak even on its own one RMSNorm test. Deprioritize unless cost is the binding constraint.

---

### 1.2 GlobEnc (Modarressi, Fayyaz, Yaghoobzadeh & Pilehvar, NAACL 2022)

**arXiv:** [2205.03286](https://ar5iv.labs.arxiv.org/html/2205.03286)

**Mechanism [Cited]:**
- LN#1 (after attention+residual), Eq. 6–7: `LN(z⁺_i) = Σ_j g_{z⁺_i}(z_{i←j}) + β`, where `g(z) = (z − m(z)) / s(z⁺_i) ⊙ γ`, `m(a) = (1/d)Σ_k a^(k)` the **explicit mean**, `s(·)` the standard deviation of the **full post-residual vector** `z⁺_i` (shared across every contribution term).
- LN#2 (after FFN+residual), Eq. 9–11: `x̃_{i←j} ≈ g_{z̃⁺_i}(z̃_{i←j}) = (z̃_{i←j} − m(z̃_{i←j})) / s(z̃⁺_i) ⊙ γ` (FFN nonlinearity approximated, bias dropped, following Kobayashi et al. 2021).
- Cross-layer aggregation: modified attention rollout over the per-layer 𝒩Enc vectors.
- **Written strictly for post-norm (LN after residual), never discusses pre-norm or RMSNorm.**

**Degeneracy exposure [Inference]:** dropping `m(·)` (RMSNorm has no mean-subtraction) would *simplify* the equations, not break them — but this simplification has never been written out or validated. The actually hard part, present in **both** LayerNorm and RMSNorm, is the shared denominator `s(z⁺_i)` — a quantity that depends on the *whole vector's own scale* and couples every token's contribution through it. This is structurally the same kind of term that produces AttCAT's degeneracy. **GlobEnc's RMSNorm compatibility is untested, not proven safe.**

**Benchmark [Cited]** (Spearman ρ vs. gradient×input saliency, BERT-base; SST-2/MNLI/HateXplain):
| Method | SST-2 | MNLI | HateXplain |
|---|---|---|---|
| Attention rollout (weight-based) | −0.11 | −0.06 | 0.12 |
| Attention rollout (residual) | 0.19 | 0.27 | 0.53 |
| Norm+residual only (no LN) | 0.73 | 0.75 | 0.66 |
| Norm+residual+LN1 only | −0.21 | −0.06 | 0.08 |
| **GlobEnc (full)** | **0.77** | **0.78** | **0.72** |

Tested only on BERT-base, BERT-large, ELECTRA-base — all post-norm. Criticism (lower-confidence, secondary source): GlobEnc "overlooked the impact of the feed-forward network" — only approximated, not exactly decomposed.

**Verdict:** strong on its own (post-norm) turf; would need a from-scratch re-derivation for pre-norm RMSNorm with no guarantee of success. Deprioritize.

---

### 1.3 ALTI / ALTI-Logit (Ferrando, Gállego & Costa-jussà, EMNLP 2022 / ACL 2023)

**arXiv:** [2203.04212](https://ar5iv.labs.arxiv.org/html/2203.04212) (ALTI) / [2305.12535](https://arxiv.org/pdf/2305.12535v1.pdf) (ALTI-Logit)

**Mechanism [Cited]:**
- Attention-block output: `y_i = LN(x̂_i + x_i)`, `x̂_i = Σ_j Σ_h W_O^h A^h_{i,j} W_V^h x_j + b_O`. Writing `LN(u) = (1/σ(u)) L u + β` (`L` = `diag(γ)` × centering matrix), splits as `y_i = Σ_j T_i(x_j) + (1/σ(x̂_i+x_i)) L b_O + β`, with `T_i(x_j) = (1/σ(x̂_i+x_i)) L Σ_h W_O^h A^h_{i,j} W_V^h x_j`.
- Score: `d_{i,j} = ‖y_i − T_i(x_j)‖_1` (Eq. 9, ℓ1 not ℓ2 — chosen to avoid anisotropy/outlier-dimension overweighting), normalized: `c_{i,j} = max(0, −d_{i,j} + ‖y_i‖_1) / Σ_k max(0, −d_{i,k} + ‖y_i‖_1)` (Eq. 10).
- Cross-layer rollout: `R^l = C^l · C^{l−1} · … · C^1` (Eq. 11), with per-layer matrix `Â = 0.5A + 0.5I` (Eq. 8 — equal-weighting assumption between skip connection and value-mixing).
- **Explicitly post-norm** (`y = LN(x̂+x)`). The original paper has zero pre-norm or RMSNorm discussion.

**ALTI-Logit** extends to decoder-only autoregressive models (logit-lens-style layer-wise contribution + ALTI mixing weights). A 2025 benchmark paper (Arras et al.) states the official ALTI-Logit code "was originally derived only for Pre-LayerNorm autoregressive models" and had to be **explicitly extended** (grouped-query attention + RMSNorm handling) to run on Llama — confirming this is not an automatic port.

**Degeneracy exposure — the one method here with a direct empirical data point [Cited]:** Arras et al. 2025 found ALTI-Logit's MRR on a subject-verb-agreement attribution task **drops** from GPT2-small 0.808 / GPT2-XL 0.852 (pre-norm, **LayerNorm**) to **0.623** on Llama-3.2-1B (pre-norm, **RMSNorm**) — while a gradient-based competitor (AttnLRP) *overtakes* it there, scoring 0.814. The paper states outright: "We are not yet able to understand why the results are so different across model families." (Same paper also found/fixed a benchmark bug: a prior version used "the sentence's first subject" as ground truth regardless of correctness, which had moved GPT2-small's MRR from a buggy 0.60 to the corrected 0.81 — a reproducibility caution about this whole benchmark's own numbers.)

**Benchmark [Cited]** (comprehensiveness↑/sufficiency↓, BERT/SST-2):
| Method | Comprehensiveness | Sufficiency |
|---|---|---|
| Attention Rollout | 0.074 | 0.270 |
| Gradient×Input (ℓ2) | 0.199 | 0.080 |
| Gradient×Input (mean) | 0.207 | 0.073 |
| Integrated Gradients (ℓ2) | 0.223 | 0.084 |
| Integrated Gradients (mean) | 0.211 | 0.112 |
| **ALTI** | **0.317** | **0.044** |

**Verdict [Inference]:** the one concrete apples-to-apples RMSNorm-vs-LayerNorm data point we have for any norm-decomposition method, and it's a **negative** signal — ALTI-family methods may become *less*, not more, reliable under the pre-norm RMSNorm shift. Deprioritize relative to Value Zeroing / AttnLRP.

---

### 1.4 Value Zeroing (Mohebbi, Zuidema, Chrupała & Alishahi, EACL 2023)

**arXiv:** [2301.12971](https://ar5iv.labs.arxiv.org/html/2301.12971)

**Mechanism [Cited]:**
- Zero context token *j*'s value vector in every head (`v_j^h ← 0 ∀h`), **leave Q/K and attention weights `α_{i,j}` untouched**, rerun the rest of the block.
- Post-LN block equations as published: `z_i^{¬j} = Concat(heads)·W_O`, `z_i = LN_MHA(z_i + x_i)`, `x̃_i^{¬j} = LN_FFN(FFN(z_i) + z_i)` (LN after the residual add, in both sublayers).
- Score: `C_{i,j} = distance(x̃_i^{¬j}, x̃_i)`, **cosine distance** (Euclidean/Spearman give the same qualitative pattern per Appendix A.1).
- The residual input `x_i` itself is never ablated (only cross-token value-mixing) — ablating it would also change Q/K and confound the measurement.
- Architectures tested: BERT-base, RoBERTa, ELECTRA-generator — all post-norm. No RMSNorm, no pre-norm, no decoder-only model tested anywhere.

**Degeneracy exposure [Inference]:** the score is an **empirical distance between two real forward passes**, not a derivative or a ratio against the residual stream's own scale — so it does not carry the mechanical ingredients (a vanishing-on-the-radial-direction Jacobian) that cause AttCAT's degeneracy. This is the strongest structural case of any method surveyed for *not* repeating AttCAT's specific failure. **Unvalidated risk [Inference, not tested anywhere]:** cosine distance discards magnitude, keeping only direction — if a pre-norm model's final normalization aggressively re-projects everything near the unit sphere regardless of the perturbation, the directional signal could shrink for a different, architecture-specific reason. Porting to pre-norm ordering is an **engineering rewrite** (which ops rerun, in what order), not a deep re-derivation — meaningfully lower bar than GlobEnc/ALTI's full re-derivation.

**Benchmarks [Cited]:**

Spearman ρ vs. blank-out (leave-one-out) scores, BERT, pretrained (PT) / fine-tuned (FT):
| Method | PT | FT |
|---|---|---|
| Random | −0.01 | 0.00 |
| Attention (rollout) | −0.10 | −0.07 |
| Attn-norm | 0.19 | 0.14 |
| GlobEnc | −0.01 | −0.09 |
| ALTI | 0.17 | 0.19 |
| Gradient×Input | 0.11 | 0.16 |
| Integrated Gradients | 0.07 | 0.21 |
| DeepLIFT | 0.20 | 0.29 |
| **Value Zeroing** | **0.26** | **0.31** |

Spearman ρ, layer-wise score alignment vs. probing-compression, PT/FT (note the gradient-based rows are strongly *negative*):
| Method | PT | FT |
|---|---|---|
| Gradient×Input | −0.96 | −0.99 |
| Integrated Gradients | −0.86 | −0.77 |
| DeepLIFT | −0.97 | −1.00 |
| **Value Zeroing** | **0.65** | **0.64** |

Best of every method tested on both metrics. Known weakness **[Cited, secondary source]:** "requires many forward passes, making it computationally heavy" — a real deployment/latency concern, separate from faithfulness.

**Verdict:** **Top recommendation.** Strongest post-norm benchmark numbers of any gradient-free method here, structurally the best fit for the degeneracy problem, lowest engineering cost to port.

---

## 2. LRP / relevance-propagation methods

### 2.1 The core mathematical split: why LRP avoids applying its usual rule at normalization

**[Inference, built from cited formulas below — not stated explicitly by any source in these terms]:** Euler's homogeneous-function theorem. A linear/bilinear map `f` is degree-1 homogeneous (`f(αx) = αf(x)`), so `x·∇f(x) = f(x)` exactly — this is *why* LRP's proportional "z-rule" redistribution (`R_i ∝ x_i·∂f/∂x_i`) is an exact, conservative decomposition for matmuls, projections, and the classifier head. A scale-invariant normalizer (`N(αx) = N(x)`, degree-0 homogeneous) has `x·∇N(x) ≡ 0` by the same theorem — **the identical structural zero that collapses AttCAT.** Every LRP variant that treats normalization explicitly avoids this by **never applying the gradient-weighted redistribution rule through the normalizer** — substituting a hand-designed, detach-based rule instead.

### 2.2 Ali et al. 2022 ("XAI for Transformers: Better Explanations through Conservative Propagation")

**arXiv:** [2202.07304](https://ar5iv.labs.arxiv.org/html/2202.07304)

**Mechanism [Cited]:**
- LayerNorm's scale factor `α = (ε + Var[x])^(−1/2)` is **detached** ("treated as constant"): `y_i = (x_i − E[x]) / sqrt(ε + Var[x]).detach()`. This turns LayerNorm into a linear map `αCx`, `C = I_N − (1/N)·1` (centering matrix).
- LN-rule: `R(x_i) = Σ_j [x_i(δ_ij − 1/N)] / [Σ_i' x_i'(δ_i'j − 1/N)] · R(y_j)` (`α` cancels between numerator and denominator).
- **Proposition 3.2** proves keeping the true nonlinear rescaling (not detaching) causes a "relevance collapse" factor of `1 − Var[x]/(ε+Var[x])` — i.e., they prove analytically *why* the naive rule fails, motivating the detach.
- Attention-head rule: `y_j = Σ_i x_i·p_ij` with softmax gating `p_ij` also treated as constant/detached: `R(x_i) = Σ_j [x_i·p_ij / Σ_i' x_i'·p_i'j]·R(y_j)`. Queries are explicitly reported "disconnected" (`R=0`) under this rule.

### 2.3 AttnLRP (Achtibat et al., 2024)

**arXiv:** [2402.05602](https://ar5iv.labs.arxiv.org/html/2402.05602)

**Mechanism — the method with the most deliberate RMSNorm fix found anywhere [Cited]:**
- **RMSNorm rule (Eq. 17, Proposition 3.4) — the one explicitly designed for our exact problem:** pure **identity propagation**, `R_i^{(l-1)} = R_i^{(l)}`, derived because a naive linearization would let the bias term absorb **~99% of relevance** (citing Ali et al.'s collapse result). "A linearization at x is not meaningful."
- **LayerNorm rule (Eq. 16):** parallel treatment for the mean-subtracting case.
- **Softmax rule (Eq. 13, Proposition 3.1):** `R_i^{(l-1)} = x_i·(R_i^{(l)} − s_i·Σ_j R_j^{(l)})`, `s_i` = softmax output. Keeps a bias term here deliberately (unlike normalization), because softmax outputs a nonzero uniform value (`1/N`) even at zero input.
- **Bilinear attention product (Q·Kᵀ, A·V):** Proposition 3.2 gives a uniform N-way product rule `R_ji^{(l-1)} = (1/N)·R_j^{(l)}`; Proposition 3.3 combines with an ε-rule: `R_ji^{(l-1)} = Σ_p A_ji·V_ip·R_jp^{(l)} / (2·O_jp + ε)`.
- **No explicit residual/skip-connection rule found in retrieved text** — only Chefer et al. give one (different framework).

**Degeneracy exposure [Cited + Inference]:** AttnLRP's RMSNorm rule is a *designed workaround*, built specifically to avoid the collapse Ali et al. proved — this is the most deliberate, theoretically grounded attempt in the whole survey to solve exactly the problem that killed AttCAT. **But [Gap, critical]:** no source applies AttnLRP (or any LRP variant) to a **CLS-pooled encoder**. Every RMSNorm application found (AttnLRP on LLaMA-2/Mixtral/Flan-T5/ViT; "Revisiting LRP" on LLaMA-2/3) is decoder-only generation or ViT — never a CLS-pooled classification readout. **This is the single biggest open empirical question for our project.**

**Faithfulness benchmark [Cited]** — Arras et al. 2025, subject-verb-agreement ground truth (MRR, higher better; also see §4.5 below for full metric table):
| Model | Gradient | Gradient×Input | LRP | AttnLRP | ALTI-Logit |
|---|---|---|---|---|---|
| BERT-base | **0.718** (best) | 0.316 | 0.637 | 0.705 | — |
| GPT2-small | 0.551 | 0.353 | 0.706 | 0.634 | **0.808** (best) |
| Llama-3.2-1B (RMSNorm) | 0.366 | 0.407 | 0.533 | **0.814** (best) | 0.623 |

Note: AttnLRP's **only** clear win is on the one RMSNorm model tested — a modest point in its favor, but it's a single decoder data point, not a CLS-pooled encoder. Authors state outright they "cannot yet explain why rankings differ across model families."

### 2.4 Chefer et al. 2021 ("Transformer Interpretability Beyond Attention Visualization", CVPR)

**arXiv:** [2012.09838](https://ar5iv.labs.arxiv.org/html/2012.09838)

**Mechanism [Cited]:**
- Matmul rule for `L(u,v) = uv`: `R^u_{k,m} = Σ_l [u_{k,m}v_{m,l} / Σ_{m'}u_{k,m'}v_{m',l}]·R^{(n-1)}_{k,l}` (symmetric for v). Proven **not** conservative on its own (sums to 2×ΣR, not ΣR) — fixed with an explicit renormalization step.
- Residual/skip: standard DTD addition rule, exactly conservative (Lemma 1(i)), though can produce large unstable magnitudes.
- **Headline combination rule:** `Ā^(b) = I + E_h(∇A^(b) ⊙ R^(n_b))⁺` — gradient of the **post-softmax attention map** `∇A^(b)` w.r.t. the class logit, Hadamard-multiplied with DTD relevance `R^(n_b)`, averaged over heads, positive part only. Blocks chained: `C = Ā^(1)·Ā^(2)·…·Ā^(B)`; explanation is row `C_[CLS]`.
- **No LayerNorm rule given at all** — the paper is simply silent on normalization.

**Degeneracy exposure [Inference]:** the signal is `∇A` (gradient of attention *probabilities*), not `∇(hidden state)·(hidden state)` at a normalized position — a structurally different quantity from AttCAT's, so it isn't forced to compute the exact degenerate term. But the *reason* is more incidental than AttnLRP's: attention probabilities derive from Q/K that are themselves downstream of the normalized hidden state, so Chefer et al.'s signal never depended on the residual stream's *scale* direction to begin with — benign avoidance, not a designed fix. **Known independent criticism:** "does not follow a layer-wise conservation principle within the MHA layer" and "observed to lead to numerical instabilities" (per Arras et al. 2025); AttnLRP's own paper criticizes it for "limited input resolution and checkerboard artifacts" and inability to "attribute hidden latent features beyond the softmax output" (competing-paper framing, discount accordingly).

### 2.5 "Revisiting LRP: Positional Attribution as the Missing Ingredient" (Bakish, Zimerman, Chefer, Wolf; NeurIPS 2025)

**arXiv:** [2506.02138](https://arxiv.org/html/2506.02138v1)

**What it actually fixes [Cited]:** argues *all* existing LRP-for-Transformers methods (including AttnLRP) ignore positional encoding, breaking conservation; derives position-aware rules (PA-LRP) for RoPE, ALiBi, learned, and sinusoidal encodings. **Does NOT address normalization degeneracy** — reuses AttnLRP's normalization rules unchanged, never discusses scale-invariance. Benchmarked against AttnLRP only (no rollout/gradient×input comparison): LLaMA-2 7B generation AUAC 0.796 vs. 0.779 (PA-LRP wins); DeiT-Tiny segmentation mIoU 52.85 vs. 55.92 (PA-LRP **loses**). Tested on LLaMA-2/3 (pre-norm RMSNorm decoders, implicitly using AttnLRP's RMSNorm identity rule already) and DeiT — never a CLS-pooled encoder.

### 2.6 Known critiques of AttnLRP specifically (relevant before implementing it)

**"When LRP Diverges from Leave-One-Out in Transformers"** (You et al., BlackboxNLP 2025), [arXiv:2510.18810](https://arxiv.org/abs/2510.18810):
- AttnLRP's bilinear attention rule **violates implementation invariance** — mathematically equivalent factorizations of the same product get different scores.
- Softmax rule has two failure modes: structural bias (near-uniform logits still get a nonzero uniform output LRP spreads evenly) and linearization error.
- **CP-LRP** (skips softmax propagation entirely) correlates *better* with leave-one-out ground truth in middle-to-late layers, even though AttnLRP scores *higher* on insertion/deletion metrics — **a direct, documented case of ranking reversal depending purely on which faithfulness metric you pick.**

**"Conserving Relevance in Explaining Transformers with LRP"**, [arXiv:2612.05029](https://arxiv.org/pdf/2612.05029) (PDF only, lower-confidence source):
- Frames a **three-way impossibility**: no existing LRP variant achieves numerical stability + full conservation + non-zero query/key attribution simultaneously. Early split-relevance methods conserve but are unstable; CP-LRP is stable but gives zero relevance to Q/K; AttnLRP is stable and attributes to Q/K but gives up full conservation within attention.

---

## 3. Relational / multi-token / pairwise interaction attribution

**Context:** single-token gradient×input gets 73.1% top-1 on which-word-was-corrupted, but near-chance (~12%) on real morphological/agreement errors, where the error is a *mismatch between two words*, not one word's own wrong content. Our own ablation-based pairwise method solves candidate recall (95.9%) but not ranking (3.3%). This section is what the literature offers for the ranking sub-problem specifically.

### 3.1 Integrated Hessians (Janizek, Sturmfels & Lee, JMLR 2021)

**arXiv:** [2002.04138](https://ar5iv.labs.arxiv.org/html/2002.04138)

**Mechanism [Cited]:** `Γ_{i,j}(x) = φ_j(φ_i(x))` — double Integrated Gradients, expanding (i≠j) to `(x_i−x'_i)(x_j−x'_j) × ∫₀¹∫₀¹ αβ·∂²f(x'+αβ(x−x'))/∂x_i∂x_j dα dβ` — a **path-integrated, baseline-scaled second mixed partial derivative**. Satisfies interaction completeness, self-completeness, symmetry, sensitivity, implementation invariance, interaction linearity; does NOT satisfy recursive axioms, no >2-way interactions. Authors had to substitute softplus for ReLU because ReLU's zero second derivative broke the method outright — i.e., this method family has its *own* known architecture-induced degeneracy class (distinct from RMSNorm's), requiring a dedicated fix each time one is found.

**Degeneracy exposure [Inference, not directly tested]:** fundamentally a gradient/Hessian quantity (just integrated along a path, not evaluated at one point). We already proved analytically that gradient-based pair-interaction scores of the form `x_A^T H_AB x_B` are degenerate on our architecture for the same root cause as AttCAT. IH would **very plausibly inherit this** — integration-along-a-path neutralizes IH's *own* motivating failure mode (zero point-Hessian under ReLU saturation), which is a different problem than RMSNorm's scale-invariance, with no guarantee the fix transfers. **Supporting circumstantial evidence:** LibraGrad ([arXiv:2411.16760](https://arxiv.org/pdf/2411.16760)) proves Integrated Gradients with a zero baseline provably goes to zero under LayerNorm-without-affine-parameters as step size shrinks — direct confirmation that IG-family methods degenerate specifically from normalization structure, not just activation saturation.

**Verdict:** likely inherits our degeneracy. Deprioritize without a dedicated RMSNorm-specific fix (none published).

### 3.2 Archipelago (Tsang, Rambhatla & Liu, NeurIPS 2020)

**arXiv:** [2006.10965](https://arxiv.org/abs/2006.10965)

**Mechanism [Cited]:** two components. **ArchDetect** (interaction detection): non-additivity test over masked corner points, `δ ∝ (f(a)−f(b)) − (f(c)−f(d))` — **a discrete finite-difference test over an O(p²) screening grid**, structurally identical in form to our own `interaction(A,B) = (margin_full − margin_noA) − (margin_noB − margin_noAB)`. **ArchAttribute** (scoring/attribution stage): assigns magnitude via an IG-style path from baseline to full input, restricted to the detected feature set — exact formula not independently retrieved (PDF not text-parseable).

**Key negative finding [Inference]:** ArchDetect is not a different detection signal than what we already built by hand — **we've essentially already implemented the published SOTA detector.** Any improvement would have to come from ArchAttribute's scoring stage specifically, which is unverified territory (no NLP ranking-accuracy numbers were ever reported for it — only generic benchmarks).

**Verdict:** confirms our detector choice was reasonable; offers no validated alternative scorer. Worth reading ArchAttribute's exact formula directly (requires OCR/manual PDF read) before dismissing it as a scorer.

### 3.3 Shapley-Taylor Interaction Index (Singhvi et al., arXiv 2403.13106)

**arXiv:** [2403.13106](https://arxiv.org/html/2403.13106v2)

**Mechanism [Cited]:** `STII_{A,B} = ‖φ(∅) − φ(A) − φ(B) + φ(A,B)‖₂ / ‖φ(∅)‖₂`, each `φ` a Shapley value (weighted sum of marginal contributions over subsets of remaining tokens). Computed via Monte Carlo permutation sampling (exact computation is O(2^n), "prohibitively expensive"). **Ablation-based, not gradient-based.**

**Scale limitation [Cited]:** the cited NLP application **truncates inputs to 20 tokens** — 5–15× smaller than our 100–300 word documents. Correlates STII with dependency-parse distance (syntactically closer pairs interact more, for autoregressive models), but **this is aggregate/distributional correlation, never top-1 "did it pick the true partner" accuracy.** No Shapley-interaction paper anywhere reports that specific metric — **it doesn't exist in this literature**, a notable gap in its own right.

**Verdict:** infeasible at our document length without aggressive approximation, and even approximated, the one metric we actually need (top-1 ranking accuracy) has never been reported by anyone using this method family.

### 3.4 Why ranking is harder than detection — the ANOVA-family literature

**ORACLE** ([arXiv:2509.10825](https://arxiv.org/html/2509.10825v4)) and **Meta-ANOVA** ([arXiv:2408.00973](https://arxiv.org/html/2408.00973)): independently treat "interaction *ranking* is unstable/noisy" as a distinct, harder problem than "interaction *detection*" — motivated by observations that rankings vary even across identically-trained backbones with different random seeds. Fixes: ANOVA-surrogate fitting (ORACLE) or pre-ranking screening (Meta-ANOVA). **Neither tested on NLP/token data** — only tabular/synthetic/image. Hooker's generalized functional ANOVA decomposition further notes that for *dependent* features (the normal case for words in a sentence — not statistically independent), the decomposition is only well-defined via a relaxed condition, and becomes complicated exactly when interactions are present.

**Takeaway [Inference]:** our empirical detection-vs-ranking split (95.9% vs. 3.3%) is a recognized, general phenomenon in the wider ML-interpretability literature, not an artifact of our specific setup. A plausible untested fix: fit a lightweight ANOVA-style surrogate over the already-narrowed candidate set, rather than reading the raw ablation-margin difference directly.

### 3.5 Arras et al. 2025 — the single most directly relevant benchmark found

**"A Close Look at Decomposition-based XAI-Methods for Transformer Language Models"**, [arXiv:2502.15886](https://arxiv.org/abs/2502.15886)

Built and released a benchmark scoring whether attribution lands on the **true subject** of a verb, across BERT/GPT-2/LLaMA-3 — structurally the closest published analogue to our error-localization problem. Four metrics: PG2 (top-2 pointing game), MRR, RMA (relevance mass accuracy), PTA (per-token accuracy — flagged by the authors themselves as a poor metric for this task).

Full Table 2 (PG2/MRR/RMA/PTA):
| Model | Gradient | Gradient×Input | LRP | AttnLRP | ALTI-Logit |
|---|---|---|---|---|---|
| BERT-base | 0.775/**0.718**/0.245/0.041 | 0.292/0.316/0.095/0.497 | — | 0.775/0.705/0.260/0.376 | — |
| GPT2-small | 0.592/0.551/0.255/0.153 | 0.262/0.353/0.152/0.565 | 0.738/0.706/0.367/0.445 | 0.634 MRR | **0.867/0.808/0.342/0.330** |
| Llama-3.2-1B (RMSNorm) | 0.283/0.366/0.151/0.127 | 0.407 MRR | 0.533 MRR | **0.884/0.814/0.387/0.382** | 0.623 MRR |
| Random baseline | ~0.08–0.28 / ~0.15–0.36 / ~0.04–0.15 / ~0.50 | | | | |

**Headline:** Gradient×Input scores **near or below random** on multiple model/metric combinations. No single method wins across all three architectures (Gradient wins BERT, ALTI-Logit wins GPT-2, AttnLRP wins Llama). Authors cannot explain the cross-architecture flip.

**Gap, explicitly flagged:** this benchmark scores attribution quality on *correctly predicted* agreement, not *localizing injected/corrupted* agreement errors — unclear whether it directly maps to our corrupted-pair localization task. No coreference-error-specific attribution-to-token-pair benchmark exists anywhere in the literature found.

**Actionable gap [Inference]:** no published method combines dependency-parse candidate narrowing (what we already do) with a decomposition-based scorer (AttnLRP/ALTI-Logit) instead of raw ablation-margin differencing. Since decomposition methods beat gradient×input specifically on this closely analogous task, **scoring our already-parse-narrowed candidate pairs with AttnLRP or ALTI-Logit, instead of ablation margins, is the single most concrete untried next step** for the ranking half of our problem. Nobody has published a recipe for adapting a single-token relevance method into a genuinely pairwise score — this is open implementation work, not a drop-in.

---

## 4. Faithfulness metrics — what to trust, what not to

### 4.1 Metric-by-metric critique table

| Metric | Documented problem | Source |
|---|---|---|
| AOPC / comprehensiveness / sufficiency | Achievable min/max range varies drastically across models on the *same* dataset (0.3 vs 0.8 upper bound) — invalidates **cross-model** comparisons; 11 top-venue papers made this error. Within-model rankings more trustworthy. | [Edin et al., ACL 2025 (NAOPC)](https://arxiv.org/html/2408.08137v1) |
| ROAR (RemOve-And-Retrain) | Information leakage from the retraining step; documented bias toward rewarding **diffuse/blurry** attributions over sharp ones — a direct risk for a precise localization goal. | [arXiv:2304.13836](https://arxiv.org/html/2304.13836v4) |
| Diagnosticity frameworks | Diagnostic power varies sharply across tasks/models, no metric reliably dominant; a 2026 follow-up found most tested metrics score ≈0.5 discriminative ability — **functionally random**. | [arXiv:2502.18848](https://arxiv.org/abs/2502.18848v2), [arXiv:2605.25052](https://arxiv.org/pdf/2605.25052) |
| Axioms in general | Satisfying completeness/sensitivity/implementation-invariance does not imply the result is human-interpretable or causally correct — a well-recognized, if not singularly-named, gap. Shapley-value axioms specifically shown to "mislead decision makers" about relative importance despite satisfying their own game-theoretic axioms. | [arXiv:2302.08160](https://arxiv.org/pdf/2302.08160), [arXiv:2309.03041](https://arxiv.org/pdf/2309.03041) |

### 4.2 Implementation-detail sensitivity (reproducibility risk)

- **IG baseline choice** demonstrably changes attribution direction/credibility — a black-image baseline literally never highlights black pixels even when they're the real object of interest (Distill). "Remains ambiguous in the selection of baseline, which may seriously impair the credibility of the explanations" ([arXiv:2204.05948](https://arxiv.org/pdf/2204.05948)).
- **Subword-to-word aggregation** is documented to **reverse** comparative conclusions in morphologically rich languages: "the first-sub-token penalty can be large enough to reverse the direction of tokenizer comparisons" ([Amharic/Hausa, arXiv:2611.14818](https://arxiv.org/pdf/2611.14818)).
- **LRP-variant ranking flips by metric alone:** CP-LRP beats AttnLRP on leave-one-out correlation, loses on insertion/deletion ([arXiv:2510.18810](https://arxiv.org/html/2510.18810v1)).
- **Documented encoder-classification-specific failure:** gradient×input, tested on BERT with a *planted, known* shortcut token, ranked the true shortcut **lowest** while a simpler method (Grad-L2) and LIME ranked it highest ([Bastings et al., arXiv:2111.07367](https://arxiv.org/pdf/2111.07367)).

### 4.3 Hebrew / morphologically rich language risk — a mandatory validation step, not a detail

**No source benchmarks any attribution method's faithfulness on Hebrew text specifically — this is the single biggest gap relative to our actual use case.** What is documented, on adjacent morphologically rich languages:
- Subword tokenization fragments semantic units into "statistical artifacts"; naive subword-score averaging can **break the completeness axiom** the attribution method satisfied at the token level ([SIGTURK 2026 / MAFEX](https://aclanthology.org/2026.sigturk-1.19.pdf)).
- A Feb 2026 paper on Hebrew verb-paradigm tokenization specifically: character-level multilingual tokenization fails on Hebrew's non-concatenative root-and-pattern morphology; monolingual morpheme-aware segmentation works well ([arXiv:2602.05648](https://arxiv.org/html/2602.05648v1)) — a tokenization-quality finding, not attribution-faithfulness, but it establishes the token↔morpheme misalignment any word-level attribution will inherit.

**Action item:** whatever method is chosen, validate its subword-aggregation rule empirically against Hebrew morpheme boundaries (ו-/ה-/ב- prefixes, construct-state) before trusting word-level output — do not assume a literature default transfers.

### 4.4 Best anchor citation for "this field is not settled"

**Lyu, Apidianaki & Callison-Burch, "Towards Faithful Model Explanation in NLP," Computational Linguistics 50(2), 2024** — [aclanthology.org/2024.cl-2.6](https://aclanthology.org/2024.cl-2.6.pdf). Peer-reviewed, reviews 110+ methods, states explicitly: faithfulness evaluation results across studies are "mutually incompatible," no universally accepted standard exists. Use this as the single citable reference whenever a report needs to justify treating any "method X beats method Y" claim as provisional.

---

## 5. Master verdict table

| Method | Type | Degeneracy exposure | Relational capability | Engineering cost | Empirical RMSNorm evidence |
|---|---|---|---|---|---|
| **Value Zeroing** | forward-pass ablation | structurally immune (inference) | natural extension: joint-zero a pair, compare to sum of individual zeroings | low–medium (rewrite block eqns for pre-norm order) | none yet — untested anywhere on pre-norm/RMSNorm |
| **AttnLRP** | relevance propagation | explicit designed workaround (Proposition 3.4) | possible via ALTI-Logit/Chefer-style aggregation, unvalidated | high (custom backward rules, 28 layers, never done on CLS-pooled encoder) | one decoder data point only (its best win, on Llama) — none on an encoder |
| NormXLogit | forward-pass, no backward | immune by construction (inference) | none — single-token only | very low | mixed/losing on its one Llama test |
| GlobEnc / ALTI | norm decomposition | untested; shares the suspect scale-coupling term | none validated | high (full re-derivation) | one port attempt (ALTI-Logit→Llama) underperformed |
| Integrated Gradients | gradient, path-integrated | fails empirically (our own n=171 result: worse than plain `abs`) | n/a | already implemented | we tested it directly — worse, not better |
| AttCAT | gradient × activation | **proven degenerate** (our own result) | n/a | n/a | exact 0.0 everywhere but CLS |
| Integrated Hessians | gradient/Hessian, path-integrated | likely inherits degeneracy (inference) | yes, by design, but likely broken here | high, unvalidated | none |
| Archipelago | ablation, pairwise | immune (ablation-based) | yes — but structurally same as our own detector | we've basically already built the detector half | none |
| Shapley-Taylor Interaction | ablation, exact game-theoretic | immune, but infeasible at our scale | yes, but no top-1 ranking metric ever reported | prohibitive at 100-300 tokens | none |

---

## 6. Full bibliography

- NormXLogit: Abbasi, Modarres & Pilehvar, EMNLP 2025 — [arXiv:2411.16252](https://arxiv.org/html/2411.16252v2)
- GlobEnc: Modarressi, Fayyaz, Yaghoobzadeh & Pilehvar, NAACL 2022 — [arXiv:2205.03286](https://ar5iv.labs.arxiv.org/html/2205.03286)
- ALTI: Ferrando, Gállego & Costa-jussà, EMNLP 2022 — [arXiv:2203.04212](https://ar5iv.labs.arxiv.org/html/2203.04212)
- ALTI-Logit: Ferrando et al., ACL 2023 — [arXiv:2305.12535](https://arxiv.org/pdf/2305.12535v1.pdf)
- Value Zeroing: Mohebbi, Zuidema, Chrupała & Alishahi, EACL 2023 — [arXiv:2301.12971](https://ar5iv.labs.arxiv.org/html/2301.12971)
- Ali et al., "XAI for Transformers: Better Explanations through Conservative Propagation," 2022 — [arXiv:2202.07304](https://ar5iv.labs.arxiv.org/html/2202.07304)
- AttnLRP: Achtibat et al., 2024 — [arXiv:2402.05602](https://ar5iv.labs.arxiv.org/html/2402.05602)
- Chefer, Gur & Wolf, "Transformer Interpretability Beyond Attention Visualization," CVPR 2021 — [arXiv:2012.09838](https://ar5iv.labs.arxiv.org/html/2012.09838)
- "Revisiting LRP: Positional Attribution as the Missing Ingredient," Bakish, Zimerman, Chefer, Wolf, NeurIPS 2025 — [arXiv:2506.02138](https://arxiv.org/html/2506.02138v1)
- "When LRP Diverges from Leave-One-Out in Transformers," You et al., BlackboxNLP 2025 — [arXiv:2510.18810](https://arxiv.org/abs/2510.18810)
- "Conserving Relevance in Explaining Transformers with LRP" — [arXiv:2612.05029](https://arxiv.org/pdf/2612.05029)
- "A Close Look at Decomposition-based XAI-Methods for Transformer Language Models," Arras, Puri, Kahardipraja, Lapuschkin & Samek, 2025 — [arXiv:2502.15886](https://arxiv.org/abs/2502.15886)
- Integrated Hessians: Janizek, Sturmfels & Lee, JMLR 2021 — [arXiv:2002.04138](https://ar5iv.labs.arxiv.org/html/2002.04138)
- LibraGrad (IG-under-LayerNorm degeneracy proof): Rezaei et al., 2024 — [arXiv:2411.16760](https://arxiv.org/pdf/2411.16760)
- HETA (Hessian-Enhanced Token Attribution): Pramanik et al., 2026 — [arXiv:2604.13258](https://arxiv.org/pdf/2604.13258)
- Archipelago: Tsang, Rambhatla & Liu, NeurIPS 2020 — [arXiv:2006.10965](https://arxiv.org/abs/2006.10965)
- Shapley-Taylor Interaction Index for NLP: Singhvi et al., 2024 — [arXiv:2403.13106](https://arxiv.org/html/2403.13106v2)
- ORACLE: 2025 — [arXiv:2509.10825](https://arxiv.org/html/2509.10825v4)
- Meta-ANOVA: 2024 — [arXiv:2408.00973](https://arxiv.org/html/2408.00973)
- Normalized AOPC: Edin et al., ACL 2025 — [arXiv:2408.08137](https://arxiv.org/html/2408.08137v1)
- ROAR pitfalls: "On Pitfalls of RemOve-And-Retrain" — [arXiv:2304.13836](https://arxiv.org/html/2304.13836v4)
- Causal Diagnosticity, 2025 — [arXiv:2502.18848](https://arxiv.org/abs/2502.18848v2)
- "Faithfulness Metrics Don't Measure Faithfulness," 2026 — [arXiv:2605.25052](https://arxiv.org/pdf/2605.25052)
- Lyu, Apidianaki & Callison-Burch, "Towards Faithful Model Explanation in NLP," Computational Linguistics 2024 — [aclanthology.org/2024.cl-2.6](https://aclanthology.org/2024.cl-2.6.pdf)
- Bastings et al., "Will You Find These Shortcuts?" — [arXiv:2111.07367](https://arxiv.org/pdf/2111.07367)
- Amharic/Hausa tokenizer aggregation reversal, 2026 — [arXiv:2611.14818](https://arxiv.org/pdf/2611.14818)
- MAFEX / "Beyond the Token," SIGTURK 2026 — [aclanthology.org/2026.sigturk-1.19](https://aclanthology.org/2026.sigturk-1.19.pdf)
- Hebrew verb-paradigm tokenization: Samo & Merlo, 2026 — [arXiv:2602.05648](https://arxiv.org/html/2602.05648v1)

---

## 7. Open questions this reference does NOT resolve (do not treat as settled)

1. **Does Value Zeroing or AttnLRP actually avoid AttCAT-style degeneracy on OUR specific architecture (CLS-pooled, pre-norm RMSNorm, 28 layers)?** No source tests either on this exact configuration. Structural reasoning says probably yes for both, by different mechanisms — this needs direct empirical testing, not literature trust.
2. **Does AttnLRP's RMSNorm identity rule interact safely with CLS-pooling?** Never tested — only decoder/ViT applications exist.
3. **Is there a validated way to turn AttnLRP or ALTI-Logit into a genuinely pairwise (not single-token) score?** No published recipe exists; this is open implementation work suggested by §3.5, not a known method.
4. **Does any of this transfer to Hebrew without degradation?** No benchmark exists on Hebrew text at all — budget for a dedicated validation pass on subword-aggregation choice before trusting any word-level output.
5. **A handful of lower-confidence citations are flagged inline above** (e.g. the exact arXiv ID behind the general RMSNorm forward+backward invariance claim, PA-LRP's exact venue, the "gradients can be adversarially manipulated on BERT" paper's precise identity) — re-verify before citing any of these by name in a publication.
