## One Tokenizer To Rule Them All: Emergent Language Plasticity via Multilingual Tokenizers

## Diana Abagyan, Alejandro R. Salamanca, Andres Felipe Cruz-Salinas, Kris Cao, Hangyu Lin, Acyr Locatelli, Marzieh Fadaee, Ahmet Üstün, Sara Hooker

Cohere Labs; Cohere. arXiv:2506.10766 (preprint 12–13 Jun 2025); accepted ACL 2026, Volume 1: Long Papers, pp. 3118–3136 (camera-ready numbers differ slightly from the v1 preprint, noted below where relevant).

## Abstract

Pretraining massively multilingual LLMs for many languages at once is challenging due to limited model capacity, scarce high-quality data, and compute constraints, and lack of tokenizer language coverage makes it harder to close gaps for new languages purely post-hoc. This work studies cheap early-training interventions that improve "language plasticity" — a model's post-training adaptation capability to new languages. The authors propose a **universal tokenizer**, trained for more languages than the primary pretraining set, to enable efficient later adaptation. Systematic experiments across diverse language groups and training strategies show the universal tokenizer enables significantly higher language adaptation — up to 20.2% higher win rates vs. tokenizers specific to the pretraining languages (ACL camera-ready figure; v1 preprint reported 19%/14.6% for the two settings below) — and up to 5% win-rate gain even for languages completely unseen in both tokenizer and pretraining, with minimal compromise on primary-language performance.

## 1 Introduction

Most researchers/practitioners can't pretrain frontier-scale LLMs themselves and must choose among existing pretrained models, a tension most acute in the multilingual setting where pretraining investment is skewed toward high-resource languages. Once pretrained, steering a model toward new behavior via post-training alone is hard; unless the tokenizer was calibrated to a new language during pretraining, adapting to it later needs far more data and more intricate optimization. This paper asks: can tokenizers with broad language coverage improve a model's later adaptability ("plasticity") without hurting pretraining performance on its primary languages? The hypothesis: a **universal tokenizer** — trained on more languages than the model is actually pretrained on — introduced from the start, enables faster, more effective later adaptation, diverging from costlier post-hoc techniques like vocabulary extension or embedding-layer retraining.

## 2 Methodology

**Language coverage**: 62 typologically/lexicographically diverse languages split into 3 geographic clusters — European, Asian, and Middle-Eastern & Indic (ME-Indic). For each cluster, a model is pretrained primarily on that cluster's languages (**primary subset**); the remaining languages serve as the **expanded subset** for adaptation experiments. 7 additional languages (e.g. Sinhala, Kazakh) are **fully unseen** — absent from both tokenizer and pretraining data entirely.

**Three adaptation strategies tested**:
1. **Continued pretraining** with a mix of both primary and expanded languages (instruction-tuning data + a standard high-quality cooldown mix) — tests general coverage expansion.
2. **Targeted adaptation (expanded languages)**: supervised fine-tuning using *only* expanded-language instruction data — isolates the effect of a language being in the tokenizer but not the pretraining mix.
3. **Targeted adaptation (fully unseen languages)**: fine-tuning on one entirely new language at a time, using only 14,800 instructions per language (from the translated Dolly/Aya Collection set) — the most extreme, lowest-resource adaptation test.

**Tokenizer variants**: a **Universal** tokenizer trained on all 62 languages, vs. per-cluster **Cluster** tokenizers trained only on each cluster's primary-language subset. Both are BPE, 250K vocabulary in the main experiments (100K/175K/250K ablated separately). A specialized language-weighting scheme balances natural per-language data volume against "language buckets" (shared family/script groups get uniform internal weighting) rather than naive uniform-across-all-languages sampling, which the paper shows gives better compression and downstream performance than either naive alternative.

**Training scale**: 3.3B-parameter decoder-only transformers (Parallel Attention Blocks, Grouped Query Attention, SwiGLU, RoPE), 100B tokens / 25,000 steps per base model — the paper notes this is "at the edge of what is computationally feasible" given the number of ablations run, and explicitly frames the goal as relative signal across conditions, not a full production-scale pretraining run. Pretraining mix: 55% English, 15% code, 30% multilingual (for Universal-tokenizer runs, 5% is reallocated from English and spread uniformly across expanded languages to avoid undertrained vocabulary entries).

**Evaluation**: open-ended generation quality via LLM-as-judge win-rate (Command-A as judge, on Aya Evaluation Dataset's Dolly splits, against original Dolly references), plus task-specific multilingual benchmarks (Belebele reading comprehension, 122 language variants; M-MMLU) and 11 English-only reasoning/commonsense benchmarks as a sanity check that nothing regresses catastrophically in English.

## 3 Results

**Primary-language cost is negligible** (Table 1, pretraining-time comparison across the 3 clusters): Universal vs. Cluster tokenizer performance on each cluster's own primary languages differs by at most ~1.6 points on Belebele/M-MMLU and ≤0.9 on the English-task suite — e.g. European cluster: Belebele 41.4 (Cluster) vs. 41.9 (Universal); ME-Indic: Belebele 38.1 (Cluster) vs. 36.5 (Universal), M-MMLU 29.2 vs. 28.6. The paper summarizes this as "no more than 2% difference."

**Expanded-language adaptation gains are large.** Continued-pretraining win rates for expanded languages (full breakdown in Appendix Table 5) — Asian cluster, averaged examples: Arabic (arb) 16.0→27.0, German (deu) 18.0→35.5, Greek (ell) 10.6→29.5, French (fra) 28.0→43.0, Chinese (zho) 35.5→54.0 (Cluster→Universal). ME-Indic cluster: German 25.5→27.5, Greek 9.0→29.0, French 31.5→35.5, Russian 17.5→38.0, Turkish 13.0→27.5. **Hebrew (heb) specifically** (ME-Indic cluster's expanded set): continued-pretraining win rate **6.1 (Cluster) → 24.5 (Universal)** — roughly a 4× improvement. In the separate targeted-adaptation-only setting (Appendix, a different results table), Hebrew goes **12.1 (Cluster) → 32.0 (Universal)** — roughly 2.6×.

**Fully-unseen-language adaptation**: average +2% improvement (up to 5% for specific languages) across 7 heavily under-resourced languages with zero tokenizer or pretraining exposure, using only ~14.8K fine-tuning instructions per language.

**Speed**: the Universal tokenizer achieves "+2x higher plasticity with +8x faster adaptation" compared to the cluster-specific baseline (Figure 1) — i.e. it reaches a given win-rate level using roughly 8× fewer continued-pretraining steps.

## 4 Conclusion & Limitations

Across all three adaptation strategies and 70 languages, a universal tokenizer with broad language coverage adapts to out-of-primary-set languages far better than a tokenizer specialized to the pretraining set, at negligible cost to primary-language performance. The authors frame this as: "investing in a massively multilingual tokenizer up-front pays off in language adaptation down the line." Stated limitations: only BPE was tested (not UnigramLM, byte-, or character-level tokenization — though the authors expect similar findings to hold); only one model scale (3.3B params, 100B tokens) was tested, though prior scaling literature is cited as supporting evidence the finding should generalize upward; and the 62-language set, while diverse, is not exhaustive of all world languages.

## Relevance note (not from the paper)

Hebrew is used here as an **expanded** (not primary) language in the ME-Indic cluster — i.e. this paper measures how well a tokenizer that *did* include Hebrew during tokenizer training, but did *not* include it in the primary pretraining mix, adapts to it later, not how well a Hebrew-dedicated tokenizer performs natively. The ~2.6–4× Hebrew win-rate gain from broader tokenizer coverage is a genuinely useful, citable data point for interpreting the MorphEvalHeb project's own earlier finding that DictaLM 3.0 dropped its predecessor's dedicated Hebrew vocabulary in favor of Qwen3's generic multilingual tokenizer: this paper's results complicate the assumption that a narrower, Hebrew-specific vocabulary is strictly better, since broader multilingual coverage demonstrably helps *adaptation* quality, even if it doesn't test morphological-agreement accuracy directly (the win-rate metric here is a general LLM-judged generation-quality score, not a morphology-specific one).
