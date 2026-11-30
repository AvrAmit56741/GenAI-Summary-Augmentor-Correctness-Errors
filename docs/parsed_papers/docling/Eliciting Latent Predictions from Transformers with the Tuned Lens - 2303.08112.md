## Eliciting Latent Predictions from Transformers with the Tuned Lens

## Nora Belrose, Igor Ostrovsky, Lev McKinney, Zach Furman, Logan Smith, Danny Halawi, Stella Biderman, Jacob Steinhardt

EleutherAI; FAR AI; University of Toronto; Boston University; UC Berkeley. arXiv:2303.08112. Code: github.com/AlignmentResearch/tuned-lens.

## Abstract

This paper analyzes transformers from the perspective of iterative inference — understanding how model predictions are refined layer by layer — by training an affine probe for each transformer block in a frozen pretrained model, making it possible to decode *every* hidden state into a distribution over the vocabulary. This "tuned lens" refines the earlier "logit lens" technique, which gave useful insights but is often brittle. Tested on autoregressive LMs up to 20B parameters, the tuned lens is more predictive, reliable, and unbiased than the logit lens. Causal experiments show the tuned lens uses similar features to the model itself (not spurious correlates), and the trajectory of latent predictions across layers can detect malicious/adversarial inputs with high accuracy.

## 1 The Logit Lens and its problems

**The logit lens** (nostalgebraist, 2020): for a pre-LayerNorm transformer, decompose the model into layers up to l (M≤ℓ, mapping input to hidden state h_ℓ) and layers after l (M>ℓ, mapping h_ℓ to logits). The actual output logits are M>ℓ(h_ℓ) = LayerNorm[h_ℓ + Σ(residual updates from layer ℓ to L)] · W_U. The logit lens simply **sets all future residual updates to zero**: LogitLens(h_ℓ) = LayerNorm[h_ℓ]·W_U — i.e. apply the model's own final unembedding matrix directly to an intermediate hidden state, pretending no more layers will run.

**Why this is unreliable**: this works reasonably on GPT-2, but fails outright on GPT-Neo, BLOOM, and OPT 125M. For BLOOM and OPT 125M, the logit lens's top-1 prediction is literally just the *input token itself* (not any plausible continuation) in more than half of all layers. An extension that keeps the final transformer layer's contribution helps GPT-Neo only partially.

**Why it's also biased, even when it "works"**: the logit lens systematically puts more probability mass on certain vocabulary items than the model's real final-layer output does — the paper formalizes this as a mismatch between the logit lens's marginal distribution q_ℓ(v) and the true marginal p(v), measured via KL divergence. For GPT-Neo-2.7B this bias is **4–5 bits** at most layers — enormous compared to, e.g., the 0.0068-bit difference between two *separately trained* models of different sizes (Pythia 160M vs. 12B). A systematic, predictable bias like this means the "prediction trajectory across layers" can't be read as genuine belief-updating — it would be exploitable (a predictable update is a free bet, a "Dutch book," against a rational-agent interpretation).

## 2 The Tuned Lens

**Core fix**: instead of assuming future residual updates are zero (the logit lens's arbitrary and wrong assumption), train a **separate learned affine transformation ("translator") per layer** — a small per-layer linear probe, distilled to match the real final-layer output distribution as closely as possible — then apply the model's real unembedding matrix to the translator's output. This directly addresses the out-of-distribution problem: a raw intermediate hidden state is not what the real final layers expect as input, so naively unembedding it is nonsensical; the trained translator instead learns the correction needed to make that hidden state "look like" something the final layers would actually produce.

**Results**: across Pythia models (70M to 12B) and GPT-NeoX-20B, tuned-lens predictions have uniformly lower perplexity than logit-lens predictions at every layer, and lower variance across independently trained models of the same size — holding whether or not the final transformer layer is included in the probe, confirming the improvement isn't just an artifact of the same fix the GPT-Neo-specific logit-lens extension already attempted.

## 3 Causal Validation: Causal Basis Extraction (CBE)

A probe (even one with low perplexity) could in principle rely on spurious features unrelated to what the model itself actually uses — a known failure mode for probing methods generally. To test whether the tuned lens's important directions are *actually* causally used by the model (not just correlated with its output), the paper introduces **Causal Basis Extraction (CBE)**: iteratively search for unit-vector directions v in the residual stream that, when mean-ablated (erased), maximally change the tuned lens's own output (measured via KL divergence, "influence" σ(v)), subject to each new direction being orthogonal to all previously-found ones — essentially a PCA-like procedure but ranking directions by causal influence on the probe rather than by variance. The paper then verifies two properties: (1) directions important to the tuned lens are *also* important to the real model's final output when ablated (not just important to the probe in isolation); (2) manipulating a hidden state in a way that shifts the tuned lens's prediction in a specific direction (e.g. "increase probability of 'dog'") shifts the *actual model's* output in the same direction ("stimulus-response alignment") — i.e. the tuned lens isn't just a well-fit side-channel, it tracks features the model itself is actually using.

## 4 Practical application: detecting malicious/anomalous inputs

Because the tuned lens gives a reliable, unbiased per-layer prediction trajectory, the paper shows this trajectory's shape (e.g. how much it fluctuates, how late in the network the correct answer "locks in") can be used to detect adversarial or malicious inputs with high accuracy, and separately that data points requiring many training steps to learn tend to be "resolved" (correctly classified by the lens) in later layers than easy data points.

## Relevance note (not from the paper)

This is the exact tool proposed for tracking, layer by layer, exactly when a wrong Hebrew morpheme/entity token starts "winning" over the correct one in a real generation trace — e.g. does `אותה`'s probability overtake `אותי`'s early (suggesting a strong, early-committed bias — consistent with H1/frequency-bias or H6/early-commitment) or only very late (suggesting a late-stage retrieval/copying failure instead)? Two cautions carried over directly from this paper: (1) do **not** use the naive logit lens for this — it is documented to be unreliable and biased on several model families, and a tuned lens (trained per layer on the actual model being studied, e.g. DictaLM) should be used instead; (2) any observed layer-wise trajectory should ideally be validated with a causal-basis-extraction-style check (or simpler activation patching, as in ROME) before being trusted as the model's real internal signal, not an artifact of the probe itself.
