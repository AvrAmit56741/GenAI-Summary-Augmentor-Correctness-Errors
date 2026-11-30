## Locating and Editing Factual Associations in GPT

## Kevin Meng, David Bau, Alex Andonian, Yonatan Belinkov

MIT CSAIL; Northeastern University; Technion. NeurIPS 2022, arXiv:2202.05262 (v5, 13 Jan 2023). Code/demo: rome.baulab.info.

## Abstract

This paper analyzes how autoregressive transformer LMs store and recall factual associations, finding they correspond to localized, directly-editable computations. A causal intervention identifies neuron activations decisive for a model's factual predictions, revealing a distinct set of steps in **middle-layer feed-forward (MLP) modules** that mediate factual recall while processing subject tokens. To test the hypothesis that these computations are the actual recall mechanism (not just correlated with it), the authors introduce Rank-One Model Editing (ROME), which directly edits feed-forward weights to update specific facts. ROME performs comparably to prior editing methods on zero-shot relation extraction (zsRE) and, uniquely, maintains both specificity and generalization simultaneously on a new counterfactual-assertion dataset, where prior methods sacrifice one for the other.

## 1 Method: Causal Tracing

**Setup**: represent a fact as a knowledge tuple t = (subject s, relation r, object o); provide a natural-language prompt describing (s, r) and examine the model's predicted completion o. In the autoregressive transformer, each token i at layer l has hidden state h_i^(l) = h_i^(l-1) + a_i^(l) + m_i^(l), where a is the attention contribution and m is the MLP contribution.

**The three-run causal-tracing protocol** (this is the exact method directly reusable for diagnosing a real generation error):
1. **Clean run**: pass the real factual prompt x into the model, collect *all* hidden activations {h_i^(l)} across every token i and layer l. Example: "The Space Needle is in downtown ___" → correctly completes "Seattle."
2. **Corrupted run**: before the forward pass, add Gaussian noise (ε ~ N(0, ν), with ν set to 3× the empirical embedding standard deviation) to the embeddings of the *subject* tokens only, then let the network run normally. This obfuscates the subject, and the model now usually gives a wrong answer.
3. **Corrupted-with-restoration run**: run the corrupted condition as in (2), but at one specific token position î and layer l̂, force the hidden state back to its *clean* value from run (1); all other computation stays corrupted. The degree to which this single clean "patch" recovers the correct answer measures that exact (token, layer) location's causal importance.

**Metrics**: Total Effect (TE) = P[o] − P*[o] (clean minus corrupted probability of the correct object). Indirect Effect (IE) of a specific mediating state = P*^(clean h_i^(l))[o] − P*[o] (how much restoring just that one state recovers the correct answer, while everything else stays corrupted). Averaged over 1,000 factual statements → Average Total Effect (ATE) and Average Indirect Effect (AIE) per hidden-state location.

## 2 Results: Two Causal Sites

On GPT-2 XL (1.5B params), ATE = 18.6%. Two distinct sites show strong causal effect:
- **A "late site"**: the last token of the prompt, in the last layers — attention-driven (AIE 1.6% for attention at the last subject token, but attention matters much more at the final prompt token specifically). Unsurprising — this is just before the output.
- **An "early site"** (the paper's novel finding): the **last token of the subject name**, at **middle layers** — AIE peaks at 8.7% at layer 15, and this site is dominated by **MLP contributions** (AIE 6.6%), not attention.

**Isolating MLPs causally**: a modified causal graph experiment severs MLP computation at a token and freezes it at its corrupted-baseline value while still testing restoration of the attention path — comparing AIE with vs. without this severing shows the early-site causal effect **disappears** when MLP activity is cut, while an equivalent severing of attention produces no comparable drop. This confirms MLPs (not attention) are responsible for the effect at the early/middle-layer site. The paper also directly checks that causal tracing is more informative than gradient-based attribution methods like Integrated Gradients for this purpose, and is robust across different noise configurations.

**Resulting hypothesis** ("Localized Factual Association Hypothesis"): each middle-layer MLP module takes an input encoding a subject and outputs recalled properties about it; middle-layer MLP outputs accumulate this information, which is then copied to the final token by high-layer attention. The paper argues (citing Zhao et al. 2021's finding that transformer layer order can be swapped with minimal behavioral change) that there's no further special significance to *which* middle layer specifically — any layer in that range can store any given fact, not a fixed, fact-specific layer assignment.

## 3 Rank-One Model Editing (ROME)

Having localized *where* a fact lives (a middle-layer MLP, at the subject's last token), the paper tests this causally by *editing* it: treats the MLP's down-projection weight matrix as a linear associative memory of (key, value) pairs, where the key k* is derived from the subject representation and the value v* is optimized to encode a new target object. A closed-form rank-one update to the weight matrix inserts this new (k*, v*) association. Evaluated on the standard zsRE relation-extraction editing benchmark (competitive with prior methods) and on a new, harder counterfactual-assertion dataset — where ROME uniquely achieves both specificity (doesn't corrupt unrelated facts) and generalization (the edit holds across paraphrases) simultaneously, while prior fine-tuning, interpretability-based, and meta-learning editing methods each sacrifice one of the two.

## Relevance note (not from the paper)

This is the exact three-run causal-tracing recipe proposed for the MorphEvalHeb root-cause experiment, transplanted from factual-recall QA to a real generation error: run a real Hebrew article+summary pair up to the point a model produced a wrong morpheme/entity (clean run), corrupt the relevant source span (e.g. the antecedent noun or entity mention), then patch clean activations back in layer-by-layer and token-by-token to find which (layer, token) location causally restores the correct output — directly analogous to this paper's (token, layer) localization grid, but applied to a real cataloged error (e.g. `אותי→אותה`) instead of a constructed "Space Needle" probe. The paper's own finding that **MLP contributions specifically**, not attention, drive the early/middle-layer causal effect gives a concrete, falsifiable prediction to test: if our morphological/entity errors are mediated the same way, severing MLP activity (not attention) at the relevant layer should similarly collapse any patching-based recovery.
