# RAG is a summarization pipeline in disguise: where MorphEvalHeb fits

**Verdict.** RAG is a good *extension target* for MorphEvalHeb, but a poor *new section* for the current
paper. The reason it fits: almost every RAG pipeline contains one or more hidden summarization steps
(chunk headers at index time, context compression, multi-chunk answer synthesis), and each of those steps
is exactly the task MorphEvalHeb already scores, "is this Hebrew text faithful to its source?". The reason
it is not a section: English RAG faithfulness *methods* are crowded (RAGTruth, LettuceDetect, MiniCheck,
RAGAS, HHEM), and the current paper's contribution is a summary metric, not a RAG system. The same pattern
as in the earlier reports holds: **methods are crowded, the Hebrew-morphology target is open.** No Hebrew
RAG faithfulness benchmark was found, the multilingual span benchmark Mu-SHROOM has no Hebrew, and no work
was found that uses morphological perturbations to test RAG faithfulness.

Recommended plan: one cheap transfer experiment plus a "downstream use" paragraph in the current paper
(lead 1 below), and a follow-up paper built on leads 2–4.

Status of sources: all findings below come from web-search result snippets (December 2026), not full-paper
reads. Verify numbers against the PDFs before citing, as with the earlier reports. Leads already in the
project are cross-referenced by their number in `Novel research leads for MorphEvalHeb 2.md` (R2 #N).

## What the project already has that RAG needs

- **A retrieval-based verifier.** The evidence-to-claim multilabel model and `evidence_engine.py` already
  retrieve source sentences for each summary claim (92% source-sentence finding with reranker +
  morphological overlap). That is the retrieve-then-verify half of a RAG faithfulness checker.
- **Free counterfactuals.** The injection pipeline can corrupt *any* Hebrew text with a typed, single-edit
  morphological error, including a source document, not only a summary.
- **Known multi-source behaviour.** 56% of summary sentences fuse several source sentences, and top-3
  evidence restriction causes 42% multi-source false alarms. Multi-chunk RAG answers will hit the same
  wall, so this is a known weakness to fix, not a surprise.
- **An existing RAG lead.** R2 #38 (CHARM-style stage gate in RAG → summarize → answer), ranked low
  priority. The leads below make it concrete and add several new angles.

## Where morphological errors can enter a Hebrew RAG pipeline

| Stage | What can go wrong in Hebrew | Evidence found | Gap |
|---|---|---|---|
| Query rewriting | The LLM rewriter changes binyan, gender, or a negation prefix, so retrieval targets a different fact | Rewriting can cut dense retrieval (−9% nDCG@10 on FiQA); a Korean multilingual RAG study saw entity drift in 11.5% of rewrites; formality/grammar rewrites cost RAG 22.5% on PopQA | No morphology-typed rewrite study |
| Chunking | Hebrew is pro-drop and verbs carry gender, so a chunk that starts with "הודיעה כי..." has lost its subject; the generator must guess the referent | Coreference resolution before chunking measurably helps RAG QA (Jang et al., 2025, English); citation attribution fails when chunking separates a subject from its relation | **No study of gender-marked, pro-drop chunk boundaries** |
| Index-time summarization | Contextual Retrieval headers, GraphRAG community summaries and RECOMP-style abstractive compressors are LLM summaries of chunks; an error here poisons the index for every later query | Contextual Retrieval cuts top-20 retrieval failures 35–49%; Snowflake flags hallucination risk in chunk-level LLM metadata; prompt compression costs 30–50 points of groundedness | **No measurement of how faithful index-time summaries are, in any language** |
| Retrieval | Surface-form matching misses lemma variants; a corrupted claim shares most surface tokens with its source | Morphological preprocessing moves Arabic BM25 top-5 by >10 points; the project's own 35% vs 67% NLI evidence-finding gap on corrupted vs faithful claims | Hebrew retrieval benchmarks exist (Hebrew Semantic Retrieval challenge, NeoDictaBERT-bilingual-embed), but none for faithfulness |
| Multi-chunk synthesis | Fusing two chunks whose subjects differ in gender/number creates "agreement bleed": the right verb attached to the wrong entity | Multi-document summaries are up to 45–75% hallucinated (Belem et al., NAACL 2025 Findings); "interpretation conflation" across retrieved evidence (MRAG-Suite) | No morphology-typed fusion errors |
| Cross-lingual pivot | Hebrew query, English (or English-translated) evidence, Hebrew answer; gender, binyan and construct state must be re-created from English, which lacks them | CrossRAG translates evidence to English and improves accuracy; QTT-RAG documents errors from LLM rewriting of translated documents; low-resource summaries are less faithful | Matches R2 #27 ("gender decided after the English pivot"); untested in RAG |
| Knowledge conflict | The model follows its prior instead of a context that says something unexpected | FaithEval and ConFiQA: models revert to parametric knowledge under counterfactual context; context-faithfulness can fall with model size | **No morphological counterfactual contexts** (e.g. context says נחשף, prior says חשף) |
| Citation | The answer cites a chunk that does not support the claim | Citations are often post-rationalized; paragraph-level granularity attributes best; CiteEval, CITE-CONTROL | Evidence-to-claim model could score Hebrew citations directly |
| Agentic chains | An early-stage error propagates to a confident final answer | CHARM: stage-level checks catch cascades that output-only checks miss | R2 #38 |

Detectors also have the same blind spot the paper documents. One 2026 grounding detector caught speaker
swaps 97.9% of the time but number changes only 78.6%, mostly single-digit edits. A surface-signal RAG
evaluation agent caught 0% of in-place entity swaps. Neither tested morphology. These results support the
paper's own framing: single small edits are where faithfulness checkers fail, and a Hebrew morphological
edit is the extreme case of a single small edit.

## Seven RAG leads, ranked

N = novelty, F = feasibility with the project's existing models and data, P = how directly it strengthens
*this* paper (1–5 each, same convention as the post-training report). All family results are reported
side by side, unweighted, per the project rule that all error families have equal severity.

| Rank | Lead | N | F | P | Home |
|---|---|---|---|---|---|
| 1 | **Index-time summary audit**: score LLM-written chunk headers / compressed contexts with MorphEvalHeb unchanged | 4 | 5 | 4 | **Current paper** (downstream-use paragraph + appendix table) |
| 2 | **Morphological counterfactual contexts** ("Hebrew FaithEval"): inject errors into the *document*, test whether RAG answers follow the context | 5 | 4 | 3 | Follow-up paper (strongest) |
| 3 | **Pro-drop chunk-boundary study**: does losing the antecedent cause agreement/agency errors? | 5 | 4 | 3 | Follow-up paper / thesis chapter |
| 4 | **HebRAGTruth**: native Hebrew RAG answers with span + family labels, verified by the evidence-to-claim model | 4 | 3 | 3 | Follow-up data paper (shares annotation with R2 #41) |
| 5 | **Cross-lingual pivot RAG**: Hebrew vs English evidence, same questions, compare error families | 4 | 4 | 2 | Follow-up; pairs with R2 #27 |
| 6 | **Stage gate** (concretizes R2 #38): MorphEvalHeb after compression and after synthesis | 3 | 3 | 2 | Follow-up, after leads 1 and 4 |
| 7 | **Query-rewrite morphological drift** | 3 | 4 | 1 | Thesis appendix or skip |

### Lead 1: index-time summaries are summaries, so the metric transfers unchanged

Contextual Retrieval prepends a 50–100-token LLM-written context to each chunk before embedding and BM25
indexing. GraphRAG writes community summaries. RECOMP's abstractive compressor writes a cross-document
summary of retrieved passages. In each case the input is a source (document or chunk set) and the output is
a short Hebrew text that must be faithful to it, which is MorphEvalHeb's exact contract. No retraining and
no new labels are needed for a first measurement.

Experiment: take ~200 held-out Hebrew news articles (not in the benchmark or training data), chunk them,
generate contextual headers and compressed contexts with 3–4 of the project's generators (e.g. DictaLM,
Qwen3, Gemma-3), score each with the binary verifier and the multilabel detector, and hand-check a sample.
Report the per-family error rate side by side. A secondary measurement: re-run retrieval with the erroneous
headers corrected, and report how many top-k results change. This shows that a single morphological error
at index time changes what the system retrieves.

Why it belongs in the current paper: it answers "who needs a Hebrew summary metric?" with a concrete,
under-measured use (index-time summarization), and it is inference-only. Keep it to one paragraph plus an
appendix table. Risk: headers are much shorter than the benchmark summaries, which is a distribution shift,
so report the hand-checked precision.

### Lead 2: reverse the injector and corrupt the context, not the answer

FaithEval and ConFiQA test context-faithfulness with counterfactual passages, but their counterfactuals are
entity or fact substitutions in English. The project's injector can produce **morphological counterfactual
contexts** for free: flip the binyan in the source (חשף → נחשף), the gender of a verb, or a construct state,
then ask the RAG system a question whose correct answer depends on that form. A context-faithful system
answers from the modified context. A prior-driven system "repairs" the context back to the common form and
is unfaithful *to the context* even though its answer reads like the more plausible fact.

This is the most novel lead. It is FaithEval for morphology, and it reuses the paper's minimal-pair asset in
a new direction. It also connects to the causal-tracing findings: cases 4, 6 and 8 have a confirmed
context-free bias toward one form, so those exact forms are natural probes. Measure the follow-context rate
per family, per model, and per size (ConFiQA reports that context-faithfulness can fall as models grow).
MorphEvalHeb scores the answer against the *modified* context, so it doubles as the automatic judge.

### Lead 3: Hebrew chunk boundaries remove the subject but keep its gender

In Hebrew, a verb such as הודיעה ("[she] announced") carries gender and number while the subject can be
dropped or sit in an earlier sentence. Fixed-size chunking often cuts there. The generator then sees a
gendered verb with no named subject and must pick a referent from whatever chunks were retrieved. The
hypothesis is that chunking *creates* the agreement and agency families the paper studies. English
coreference work shows the general effect but cannot test this, because English verbs carry no gender.

Experiment: for real articles, generate summaries/answers from (a) the full article, (b) chunks cut at
sentence boundaries that keep the antecedent, and (c) chunks cut so the antecedent falls in another chunk.
Compare per-family error rates. Then test the fix: LLM coreference rewriting before chunking (as in Jang et
al.) or late chunking. A positive result is a Hebrew-specific RAG engineering finding with a clear mechanism.

### Lead 4: a native Hebrew RAG faithfulness set

No Hebrew RAG faithfulness benchmark was found. The closest precedent, Turk-LettuceDetect, *translated*
RAGTruth into Turkish, which the paper argues against because translation hides authentic morphological
errors. A native set can be built from existing Hebrew resources: HeQ passages and questions (30K QA pairs
over Wikipedia and tech news) as retrieval targets, NeoDictaBERT-bilingual-embed as the retriever, and the
project's 14 generators as answerers. Label spans and families with the existing pipeline as
pre-annotation plus native verification, sharing the annotation effort with R2 #41 (the human real-error
set). Then evaluate MorphEvalHeb's evidence-to-claim model, LettuceDetect-style span detectors, and LLM
judges on it. Expect the multi-source false-alarm problem (42% under top-3) to dominate, so this set is
also the training signal for fixing it.

### Lead 5: the cross-lingual pivot

Many Hebrew RAG deployments retrieve English documents, or translate Hebrew documents to English first
(CrossRAG reports that this helps accuracy). The answer must then re-create Hebrew morphology that the
evidence does not contain. Ask the same questions with Hebrew evidence and with English evidence, and compare
per-family error rates. The prediction from R2 #27 is more agreement errors with English evidence. This is
cheap once lead 4's questions exist.

### Leads 6–7: the stage gate and query rewriting

The stage gate (R2 #38) becomes concrete once leads 1 and 4 exist: run MorphEvalHeb after compression and
after synthesis, and measure how many cascaded errors it intercepts against an output-only check, with
latency. Query-rewrite drift is real (11.5% entity drift in one Korean study) but affects retrieval quality
more than faithfulness, so it adds least to this paper.

## Risks

- **Task shift.** RAG answers are short, question-focused and multi-source. The verifier was trained on
  single-article summaries, so expect lower precision. The evidence-to-claim model is the right component to
  adapt, not the whole-summary verifier.
- **Crowded methods.** "A small encoder detects RAG hallucinations" is not novel (LettuceDetect, HHEM,
  MiniCheck). Novelty has to come from Hebrew morphology, the morphological counterfactuals of lead 2, and
  the pro-drop chunking mechanism of lead 3.
- **Scope creep.** The current paper is about a summary metric. One paragraph and one appendix table
  (lead 1) is the right amount of RAG for it; the rest is a separate paper.
- **Labels.** Leads 3–5 need human-verified real errors to be convincing, which ties them to R2 #41.

## Conclusion

RAG does not need a new method from MorphEvalHeb. It needs the existing metric pointed at the summarization
steps hidden inside RAG, and the existing injector pointed at the *context* instead of the summary. The
cheapest step (lead 1) strengthens the current paper's motivation. The most novel step (lead 2, morphological
counterfactual contexts) and the most Hebrew-specific one (lead 3, pro-drop chunk boundaries) are the core of
a follow-up paper on Hebrew RAG faithfulness.

## Sources

- [RECOMP (arXiv 2310.04408)](https://arxiv.org/abs/2310.04408)
- [Information preservation in prompt compression (arXiv 2503.19114)](https://arxiv.org/pdf/2503.19114)
- [Contextual compression survey (arXiv 2409.13385)](https://arxiv.org/pdf/2409.13385)
- [Anthropic: Contextual Retrieval](https://anthropic.com/research/contextual-retrieval)
- [Snowflake: retrieval and chunking in finance RAG](https://www.snowflake.com/en/engineering-blog/impact-retrieval-chunking-finance-rag/)
- [Document structure and dense retrieval ablation (arXiv 2610.10170)](https://arxiv.org/pdf/2610.10170)
- [RAG vs GraphRAG (arXiv 2502.11371)](https://arxiv.org/html/2502.11371v2)
- [Coreference in RAG (Jang et al., arXiv 2507.07847)](https://arxiv.org/abs/2507.07847)
- [Citation granularity (arXiv 2604.01432)](https://arxiv.org/html/2604.01432v2)
- [CiteEval (arXiv 2506.01829)](https://arxiv.org/html/2506.01829v1)
- [CITE-CONTROL (arXiv 2510.20303)](https://arxiv.org/pdf/2510.20303v2)
- [From Single to Multi: hallucination in multi-document summarization (arXiv 2410.13961)](https://arxiv.org/abs/2410.13961v2)
- [MRAG-Suite (arXiv 2509.24253)](https://arxiv.org/html/2509.24253)
- [EvidentialRAG (arXiv 2607.10491)](https://arxiv.org/html/2607.10491v1)
- [MSRS multi-source RAG (arXiv 2508.20867)](https://arxiv.org/html/2508.20867v1)
- [FaithEval (arXiv 2410.03727)](https://arxiv.org/html/2410.03727v3)
- [Context-DPO / ConFiQA (arXiv 2412.15280)](https://arxiv.org/html/2412.15280v1)
- [Faithfulness-QA (arXiv 2604.25313)](https://arxiv.org/pdf/2604.25313)
- [Out of Style: RAG fragility to linguistic variation (arXiv 2504.08231)](https://arxiv.org/html/2504.08231v2)
- [Query rewriting and dense retrieval (arXiv 2603.13301)](https://arxiv.org/pdf/2603.13301)
- [QTT-RAG: quality-aware translation tagging (MRL 2025)](https://aclanthology.org/2025.mrl-main.12.pdf)
- [Multilingual RAG / CrossRAG (arXiv 2504.03616)](https://arxiv.org/html/2504.03616v1)
- [Language drift in multilingual RAG (arXiv 2511.09984)](https://arxiv.org/pdf/2511.09984)
- [Faithfulness of low-resource summarization (arXiv 2611.35264)](https://arxiv.org/html/2611.35264)
- [Ragas for Romanian (LoResLM 2026)](https://aclanthology.org/2026.loreslm-1.15.pdf)
- [Retrieval or Representation? multilingual RAG gaps (arXiv 2603.04238)](https://arxiv.org/html/2603.04238v1)
- [NeoDictaBERT (arXiv 2510.20386)](https://arxiv.org/pdf/2510.20386)
- [dicta-il/neodictabert-bilingual-embed](https://huggingface.co/dicta-il/neodictabert-bilingual-embed)
- [Hebrew AI benchmarks list](https://github.com/danielrosehill/Hebrew-AI-Benchmarks)
- [LettuceDetect (arXiv 2502.17125)](https://arxiv.org/html/2502.17125v1)
- [Turk-LettuceDetect (arXiv 2509.17671)](https://arxiv.org/html/2509.17671)
- [Mu-SHROOM, SemEval-2025 Task 3 (arXiv 2504.11975)](https://arxiv.org/html/2504.11975v2)
- [AM-RAGBench (Arabic–Malay)](https://github.com/Akramtaha98/AM-RAGBench-benchmark)
- [HalluTruthQA (arXiv 2607.20219)](https://arxiv.org/html/2607.20219v2)
- [AraHalluEval (arXiv 2509.04656)](https://arxiv.org/pdf/2509.04656)
- [Poly-FEVER](https://openreview.net/forum?id=l9jJYx9tnl)
- [MetaRAG metamorphic testing (arXiv 2509.09360)](https://www.arxiv.org/pdf/2509.09360)
- [Evaluation-as-Search, meeting assistants (arXiv 2608.20392)](https://arxiv.org/pdf/2608.20392)
- [Trustworthy RAG evaluation agent (arXiv 2608.21095)](https://arxiv.org/html/2608.21095v1)
- [Post-retrieval context tampering (arXiv 2609.09243)](https://arxiv.org/html/2609.09243v2)
- [Disentangling faithfulness hallucinations in RAG (Machine Learning, 2026)](https://link.springer.com/article/10.1007/s10994-026-07121-y)
- [CHARM: cascading hallucination in agentic RAG (arXiv 2606.04435)](https://arxiv.org/html/2606.04435)
